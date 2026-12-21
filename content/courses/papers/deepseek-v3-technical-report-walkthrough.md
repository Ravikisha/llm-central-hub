---
title: "DeepSeek-V3 Technical Report: MLA, Auxiliary-Loss-Free MoE and FP8 Training"
summary: "DeepSeek-AI (2024) trained a 671B-parameter mixture-of-experts model with 37B active parameters using latent KV compression, bias-based balancing and FP8 training."
---

DeepSeek-AI, "DeepSeek-V3 Technical Report" (2024). Training and serving frontier-scale language models runs into two tight walls: KV-cache memory during long-context generation and the compute cost of updating dense weights on every token. DeepSeek-V3 combines low-rank attention compression, sparse routing without an interfering balancing loss, multi-token prediction and native FP8 training to push efficiency far beyond standard dense baselines.

## The problem

Standard multi-head attention (MHA) stores full key and value vectors for every past token in every layer. At long contexts and high concurrency, that KV cache quickly exceeds the memory needed for the model weights themselves. Meanwhile, conventional Mixture-of-Experts (MoE) training adds an auxiliary load-balancing loss to stop tokens from piling onto a few favored experts. Make that penalty too small and experts collapse; make it too large and the balancing gradient pulls weights away from next-token prediction.

## The contribution

DeepSeek-V3 is a 671B-parameter MoE transformer activating 37B parameters per token across 61 layers (3 dense, 58 MoE), pretrained on 14.8 trillion tokens up to 128K context in 2.788 million H800 GPU hours (2.664M pretraining, 0.119M context extension, 0.005M post-training).

Four design choices carry the load:

- **Multi-head Latent Attention (MLA)** compresses keys and values into a compact latent vector before caching, with a separate small vector carrying Rotary Position Embeddings (RoPE).
- **DeepSeekMoE with auxiliary-loss-free balancing** uses 1 shared always-on expert plus 256 routed experts (activating 8 per token), balancing traffic with dynamic routing biases rather than a large penalty loss.
- **Multi-Token Prediction (MTP)** trains one extra sequential prediction head (depth 1) to predict the next-plus-one token, densifying pretraining gradients and enabling optional speculative decoding.
- **Fine-grained FP8 training** quantizes activations in 1×128 tiles and weights in 128×128 blocks with high-precision accumulation to prevent outliers from clipping dynamic range.

Post-training combined supervised fine-tuning (including reasoning data distilled from an internal DeepSeek-R1 checkpoint) with reinforcement learning.

## The method

Follow one DeepSeek-V3 block from the top. MLA compresses the hidden state before caching, and the MoE block runs the shared expert alongside the top-8 routed experts picked with a dynamic bias.

```mermaid
flowchart TB
    X["Hidden state h_t (d=7168)"] --> N1["RMSNorm"]
    N1 --> C["MLA latent c_t^KV (512) + RoPE key k_t^R (64)"]
    C --> ATT["Attention (up-projections absorbed at inference)"]
    X --> A1["Residual add"]
    ATT --> A1
    A1 --> N2["RMSNorm"]
    N2 --> SH["1 shared expert (always on)"]
    N2 --> RT["256 routed experts: top-8 of (s_i + b_i)"]
    SH --> SUM["Sum with unbiased weights"]
    RT --> SUM
    A1 --> A2["Residual add"]
    SUM --> A2
```

For MLA, each token's hidden state $\mathbf{h}_t$ is projected into a low-rank KV latent $\mathbf{c}_t^{KV}$ and a decoupled positional key $\mathbf{k}_t^R$:

$$
\mathbf{c}_t^{KV} = W^{DKV} \mathbf{h}_t, \qquad \mathbf{k}_t^R = \operatorname{RoPE}(W^{KR} \mathbf{h}_t)
$$

Here $W^{DKV}$ compresses width $d = 7{,}168$ down to latent dimension $d_c = 512$, and $W^{KR}$ emits a single shared RoPE key of width $d_h^R = 64$. During inference, the up-projection matrices that recover full keys and values are mathematically absorbed into the query and output projections, so the cache stores only $\mathbf{c}_t^{KV}$ and $\mathbf{k}_t^R$.

For auxiliary-loss-free routing, token $t$ computes sigmoid affinity scores $s_{i,t} = \sigma(\mathbf{u}_t^\top \mathbf{e}_i)$ against each routed expert centroid $\mathbf{e}_i$. Top-$K$ selection adds a bias $b_i$:

$$
\text{selected} = \operatorname{TopK}_i(s_{i,t} + b_i), \qquad g_{i,t} = \frac{s_{i,t}}{\sum_{j \in \text{selected}} s_{j,t}}
$$

Here $g_{i,t}$ is the normalized gating weight applied to expert $i$'s output. The bias $b_i$ influences **only selection**, never $g_{i,t}$. After each step, an overloaded expert's bias drops by $\gamma$ and an underloaded expert's bias rises by $\gamma$.

## The worked example

First, compute KV-cache memory in BF16 (2 bytes per scalar) across all 61 layers at sequence length 32,768. DeepSeek-V3 sets $n_h = 128$ heads, non-RoPE/value head width $d_h = 128$, latent width $d_c = 512$ and decoupled RoPE width $d_h^R = 64$.

| Attention cache | Scalars / token / layer | KiB / token (61 layers) | Cache @ 32,768 tokens |
|---|---|---|---|
| MHA (128 KV heads) | 32,768 | 3,904.00 | 122.000 GiB |
| GQA-8 (8 KV heads) | 2,048 | 244.00 | 7.625 GiB |
| MLA ($d_c = 512, d_h^R = 64$) | 576 | 68.62 | 2.145 GiB |

MLA cuts KV-cache size by **56.89×** versus standard MHA (122.000 GiB down to 2.145 GiB) and by **3.56×** versus an 8-KV-head GQA baseline, with each token costing only 68.62 KiB across the entire 61-layer network.

Second, trace an **illustrative** bias-based balancing loop with 6 tokens, 4 routed experts, top-2 selection (target load = 3 assignments per expert) and step size $\gamma = 0.03$. At step 0 with zero bias, experts 0 and 1 capture every token: counts are `[6, 6, 0, 0]`. Subtracting 0.03 from overloaded experts and adding 0.03 to underloaded ones yields bias `[-0.03, -0.03, 0.03, 0.03]` and counts `[6, 2, 2, 2]` at step 1. One more update produces bias `[-0.06, 0.0, 0.06, 0.06]` and exact balance `[3, 3, 3, 3]`, where it stays. Token 3 shifts from experts `[0, 1]` (unbiased weights `[0.524, 0.476]`) to `[2, 3]` (unbiased weights `[0.516, 0.484]`).

## Try it in Python

This script reproduces the KV-cache table and the illustrative bias-update simulation.

```python
import numpy as np

n_layers, n_heads, d_h, d_c, d_r = 61, 128, 128, 512, 64
seq_len, bytes_bf16 = 32768, 2

configs = [
    ("MHA (128 KV heads)", 2 * n_heads * d_h),
    ("GQA-8 (8 KV heads)", 2 * 8 * d_h),
    ("MLA (512 + 64)", d_c + d_r),
]
for name, sc in configs:
    kib_tok = n_layers * sc * bytes_bf16 / 1024
    gib = n_layers * seq_len * sc * bytes_bf16 / (1024 ** 3)
    print(f"{name:19s} | scalars={sc:5d} | {kib_tok:7.2f} KiB/tok | {gib:7.3f} GiB")

print("MHA / MLA ratio:", round(configs[0][1] / configs[2][1], 2))
print("GQA-8 / MLA ratio:", round(configs[1][1] / configs[2][1], 2))

# Illustrative auxiliary-loss-free balancing (6 tokens, 4 experts, top-2)
scores = np.array([
    [0.64, 0.56, 0.45, 0.42],
    [0.62, 0.54, 0.48, 0.43],
    [0.58, 0.52, 0.50, 0.44],
    [0.55, 0.50, 0.49, 0.46],
    [0.59, 0.55, 0.43, 0.51],
    [0.56, 0.51, 0.47, 0.49],
])
b, gamma, target = np.zeros(4), 0.03, 3
for step in range(4):
    top2 = np.argsort(-(scores + b), axis=1)[:, :2]
    counts = np.bincount(top2.ravel(), minlength=4)
    print(f"step {step} | bias={np.round(b, 3).tolist()} | counts={counts.tolist()}")
    if step in (0, 2):
        w = scores[3, top2[3]] / scores[3, top2[3]].sum()
        print(f"  token 3 top2={top2[3].tolist()} | unbiased weights={np.round(w, 3).tolist()}")
    b = b + np.where(counts > target, -gamma, np.where(counts < target, gamma, 0.0))
```

## What to reproduce

1. **Benchmark latent compression.** Replace a small transformer's KV projections with a low-rank bottleneck plus decoupled RoPE key and verify output equivalence before and after matrix absorption.
2. **Compare balancing schemes.** Train a 4-expert toy MoE once with a standard auxiliary loss and once with bias updates ($\gamma$ tuned to avoid oscillation), logging both validation loss and token balance.
3. **Inspect MTP gain.** Add a single depth-1 next-next-token head and measure whether main-head loss drops faster per step.

## Where the paper stops

Running a 671B total-parameter checkpoint still requires large multi-GPU memory pools and high-bandwidth interconnects for all-to-all expert communication, even though active FLOPs match a 37B model. DeepSeek-V3 also keeps a tiny complementary sequence-wise balance loss ($\alpha = 0.0001$) to prevent single-sequence collapse, and leaves sensitive modules (embeddings, output head, gating, norms and attention) in higher precision rather than pure FP8.

### Where this shows up in LLMs

MLA and fine-grained shared-plus-routed MoE architectures have become major blueprints for cost-efficient open-weight models. Compressing KV caches mathematically rather than only dropping KV heads lets serving engines fit much longer contexts and larger batch sizes on the same memory budget.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In auxiliary-loss-free load balancing, where is the dynamic bias b_i applied?",
      "options": [
        "Only inside the final expert output sum",
        "Only when choosing the top-K experts, not inside the normalized gating weights",
        "To every embedding vector in the vocabulary",
        "To replace the softmax inside self-attention"
      ],
      "answer": 1,
      "explain": "Adding b_i only to routing selection shifts overloaded tokens toward idle experts without polluting the gating weights that scale each active expert's output."
    },
    {
      "q": "In the worked example at 32,768 tokens across 61 BF16 layers, roughly how large is DeepSeek-V3's MLA cache compared to standard 128-head MHA?",
      "options": [
        "122.000 GiB versus 122.000 GiB (no savings)",
        "61.000 GiB versus 122.000 GiB (2x smaller)",
        "7.625 GiB versus 122.000 GiB (16x smaller)",
        "2.145 GiB versus 122.000 GiB (56.89x smaller)"
      ],
      "answer": 3,
      "explain": "MLA caches only 576 scalars per token per layer (512 latent + 64 RoPE) instead of 32,768, cutting a 32K cache to 2.145 GiB (56.89x smaller)."
    },
    {
      "q": "Why does DeepSeek-V3 separate positional information into a decoupled RoPE key k_t^R?",
      "options": [
        "Because applying RoPE inside the compressed KV projection prevents absorbing the up-projection matrix into the query weights at inference",
        "Because RoPE cannot operate on BF16 tensors",
        "To increase the size of the KV cache intentionally",
        "To turn causal attention into bidirectional attention"
      ],
      "answer": 0,
      "explain": "Position-dependent rotations sit between the query and key matrices, blocking matrix absorption. Keeping RoPE in a separate 64-dim vector preserves absorption for the 512-dim latent."
    },
    {
      "q": "How many experts run for each token in a DeepSeek-V3 MoE layer?",
      "options": [
        "1 routed expert and no shared expert",
        "All 256 routed experts",
        "8 routed experts plus 1 always-on shared expert (9 total)",
        "2 routed experts plus 4 shared experts"
      ],
      "answer": 2,
      "explain": "Each of the 58 MoE layers routes every token to 8 of 256 routed experts while always executing 1 shared expert, keeping active compute near a 37B model."
    }
  ]
}
```
