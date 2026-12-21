---
title: "LLaMA: Open and Efficient Foundation Language Models"
summary: "Touvron et al. (2023) trained compact decoder-only transformers on more public tokens, pairing RMSNorm, SwiGLU and rotary positions for efficient inference."
---

Touvron et al., "LLaMA: Open and Efficient Foundation Language Models" (2023), showed that smaller language models trained on larger volumes of public text can compete with much larger models while costing far less to serve. The paper released a family of four foundation models at 7B, 13B, 33B and 65B parameters.

## The problem

Early scaling recipes often matched a fixed compute budget by making the model bigger and stopping training relatively early. That tradeoff favours training efficiency, yet inference cost depends primarily on model size. Once a model is deployed, a smaller model trained on more data serves every prompt faster and fits on fewer accelerators.

At the same time, many strong foundation models relied on proprietary datasets and closed weights, which made reproducibility hard for researchers outside a few large labs.

## The contribution

Building on compute-optimal scaling findings from Hoffmann et al., "Training Compute-Optimal Large Language Models" (2022), the paper trained models beyond the compute-optimal token point so they stay small and cheap at inference time. It trained exclusively on publicly available text corpora, including web crawls, code, books, encyclopedia articles and scientific papers.

Rather than inventing a brand-new architecture, LLaMA combined three targeted updates to the standard decoder-only transformer:

- **Pre-normalization with RMSNorm** (Zhang and Sennrich, 2019), normalizing each sublayer's input without subtracting the mean.
- **SwiGLU feed-forward blocks** (Shazeer, 2020), replacing ReLU with a gated linear unit using the SiLU activation.
- **Rotary positional embeddings (RoPE)** (Su et al., 2021), encoding relative token positions by rotating query and key vectors.

The 7B and 13B models were trained on roughly 1.0 trillion tokens, while the 33B and 65B models were trained on roughly 1.4 trillion tokens.

## The method

Follow one LLaMA transformer block from the top. Each sublayer normalizes its input before transforming it, and adds the result back to the residual stream. Rotary embeddings modify the queries and keys right inside causal self-attention.

```mermaid
flowchart TB
    X["Input x (n x d)"] --> N1["RMSNorm"]
    X --> A1["Residual add"]
    N1 --> QK["Q, K with RoPE and V"]
    QK --> ATT["Causal self-attention"]
    ATT --> A1
    A1 --> N2["RMSNorm"]
    A1 --> A2["Residual add"]
    N2 --> G["SwiGLU gate and up projections"]
    G --> D["Down projection"]
    D --> A2
    A2 --> Y["Output (n x d)"]
```

RMSNorm rescales an input vector $x \in \mathbb{R}^{d}$ by its root mean square instead of subtracting its mean first:

$$
\operatorname{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}, \qquad \bar{x}_i = \frac{x_i}{\operatorname{RMS}(x)}\, g_i
$$

Here $d$ is the vector width, $x_i$ is coordinate $i$, $\epsilon$ is a tiny constant that prevents division by zero, and $g_i$ is a learned per-coordinate scale parameter. Dropping the mean subtraction removes one reduction pass and eliminates the offset parameter used in LayerNorm.

In the feed-forward block, SwiGLU replaces the standard two-matrix ReLU network with three projection matrices:

$$
\operatorname{SwiGLU}(x) = \bigl(\operatorname{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\bigr)\, W_{\text{down}}, \qquad \operatorname{SiLU}(z) = z \cdot \sigma(z)
$$

Here $W_{\text{gate}}$ and $W_{\text{up}}$ map from width $d$ to hidden width $d_{\text{ff}}$, $\odot$ denotes elementwise multiplication, $\sigma(z) = 1 / (1 + e^{-z})$ is the sigmoid function, and $W_{\text{down}}$ projects back to width $d$. Because three matrices hold $50\%$ more parameters than two matrices of the same width, LLaMA sets $d_{\text{ff}} = \frac{2}{3}(4d)$ and rounds up to a multiple of 256 for hardware efficiency.

## The worked example

Compare the model sizes and feed-forward widths across the four LLaMA variants. Every size fixes the per-head dimension at $d_{\text{head}} = 128$.

| Size | Layers | Width $d$ | Heads | Standard $4d$ | SwiGLU $d_{\text{ff}}$ | Standard FFN (M) | SwiGLU FFN (M) |
|---|---|---|---|---|---|---|---|
| 7B | 32 | 4096 | 32 | 16384 | 11008 | 134.22 | 135.27 |
| 13B | 40 | 5120 | 40 | 20480 | 13824 | 209.72 | 212.34 |
| 33B | 60 | 6656 | 52 | 26624 | 17920 | 354.42 | 357.83 |
| 65B | 80 | 8192 | 64 | 32768 | 22016 | 536.87 | 541.07 |

Check the 7B row step by step. Two-thirds of $4 \times 4096 = 16384$ is $10922.67$. Rounding up to the next multiple of 256 yields $d_{\text{ff}} = 11008$. Three weight matrices of size $4096 \times 11008$ give $135{,}266{,}304$ parameters (135.27 million), nearly matching a standard two-matrix $4d$ FFN at 134.22 million. Adding attention weights ($4 \times 4096^2 = 67{,}108{,}864$) and two RMSNorm vectors ($8{,}192$) gives $202{,}383{,}360$ parameters per layer. Across 32 layers, plus untied input and output embedding matrices for a 32,000-token vocabulary and one final norm, total size reaches `6.738` billion parameters.

Next, compare RMSNorm and LayerNorm on $x = [1.0, 2.0, 3.0, 4.0]$ with unit scale $g = [1, 1, 1, 1]$ and $\epsilon = 10^{-5}$. The mean of squares is $(1 + 4 + 9 + 16)/4 = 7.5$, so $\operatorname{RMS}(x) = \sqrt{7.5 + 10^{-5}} = 2.7386$. Dividing yields `[0.365, 0.73, 1.095, 1.461]`, preserving the positive signs. By contrast, LayerNorm subtracts the mean `2.5` and divides by standard deviation `1.118`, producing `[-1.342, -0.447, 0.447, 1.342]`.

Finally, trace a tiny 2D SwiGLU layer on $x_2 = [1.0, -0.5]$ with $W_{\text{gate}} = \begin{bmatrix} 1 & -1 \\ 0.5 & 2 \end{bmatrix}$, $W_{\text{up}} = \begin{bmatrix} 0.5 & 1 \\ 1 & -0.5 \end{bmatrix}$ and $W_{\text{down}} = \begin{bmatrix} 1 & 0.5 \\ -0.5 & 1 \end{bmatrix}$. The gate pre-activation is `[0.75, -2.0]`, and applying SiLU gives `[0.509, -0.238]`. The up projection is `[0.0, 1.25]`. Multiplying elementwise gives `[0.0, -0.298]`, and projecting through $W_{\text{down}}$ returns `[0.149, -0.298]`.

## Try it in Python

This script reproduces the model table, exact 7B parameter total, RMSNorm versus LayerNorm comparison and the SwiGLU calculation.

```python
import numpy as np

configs = [
    ("7B", 32, 4096, 32),
    ("13B", 40, 5120, 40),
    ("33B", 60, 6656, 52),
    ("65B", 80, 8192, 64),
]

def swiglu_hidden(d, multiple_of=256):
    h = int(2 * (4 * d) / 3)
    return multiple_of * ((h + multiple_of - 1) // multiple_of)

print("Size | Layers |  d   | Heads | d_head | std 4d | SwiGLU d_ff | std FFN (M) | SwiGLU FFN (M)")
for name, n_layers, d, n_heads in configs:
    d_head = d // n_heads
    d_ff = swiglu_hidden(d)
    std_ffn = 2 * d * (4 * d)
    swiglu_ffn = 3 * d * d_ff
    print(
        f"{name:4s} | {n_layers:6d} | {d:4d} | {n_heads:5d} | {d_head:6d} | "
        f"{4*d:6d} | {d_ff:11d} | {std_ffn/1e6:11.2f} | {swiglu_ffn/1e6:14.2f}"
    )

vocab, d, n_layers = 32000, 4096, 32
d_ff = swiglu_hidden(d)
attn_per_layer = 4 * d * d
ffn_per_layer = 3 * d * d_ff
per_layer = attn_per_layer + ffn_per_layer + 2 * d
total_7b = n_layers * per_layer + 2 * vocab * d + d
print("\n7B per-layer attn params:", attn_per_layer)
print("7B per-layer SwiGLU params:", ffn_per_layer)
print("7B per-layer total params:", per_layer)
print("7B total params (B, vocab=32000):", round(total_7b / 1e9, 3))

x = np.array([1.0, 2.0, 3.0, 4.0])
eps = 1e-5
rms = np.sqrt(np.mean(x ** 2) + eps)
mu = np.mean(x)
std = np.sqrt(np.mean((x - mu) ** 2) + eps)
print("\nRMS:", round(float(rms), 4), "RMSNorm(x):", np.round(x / rms, 3).tolist())
print("mean:", round(float(mu), 4), "std:", round(float(std), 4), "LayerNorm(x):", np.round((x - mu) / std, 3).tolist())

def silu(z):
    return z / (1.0 + np.exp(-z))

x2 = np.array([1.0, -0.5])
W_gate = np.array([[1.0, -1.0], [0.5, 2.0]])
W_up = np.array([[0.5, 1.0], [1.0, -0.5]])
W_down = np.array([[1.0, 0.5], [-0.5, 1.0]])
gate_pre = x2 @ W_gate
gate_act = silu(gate_pre)
up_val = x2 @ W_up
gated = gate_act * up_val
print("\ngate_pre:", np.round(gate_pre, 3).tolist())
print("SiLU(gate_pre):", np.round(gate_act, 3).tolist())
print("up:", np.round(up_val, 3).tolist())
print("gated:", np.round(gated, 3).tolist())
print("SwiGLU output:", np.round(gated @ W_down, 3).tolist())
```

## What to reproduce

Reproducing the pretraining run takes vast compute, yet you can test every architectural choice on a small transformer:

1. **Build a baseline block.** Train a small decoder-only model with post-LayerNorm, ReLU FFN ($4d$) and absolute position embeddings on a compact text corpus.
2. **Swap components one at a time.** Switch to pre-RMSNorm, then replace ReLU with SwiGLU using $d_{\text{ff}} = \frac{8}{3}d$ rounded to a multiple of 64 or 256, and then replace absolute positions with RoPE.
3. **Compare loss and speed.** Track validation perplexity and tokens per second at matched parameter counts.
4. **Test overtraining.** Train a smaller model for twice as many tokens as a larger baseline at the same total FLOP budget, then compare inference latency per token.

## Where the paper stops

LLaMA releases pretrained base models without instruction tuning or safety alignment, so they complete text rather than acting directly as chat assistants. The paper also focuses on English-heavy public web corpora, leaving multilingual balance and domain specialization open. Finally, training uses a fixed standard multi-head attention design, so KV cache memory grows quickly at long context lengths.

### Where this shows up in LLMs

The pre-RMSNorm, SwiGLU and RoPE block popularized by LLaMA became the default blueprint for modern open-weight decoder-only LLMs. Later models kept this core skeleton while adding grouped-query attention, longer context schedules and post-training alignment pipelines.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why did Touvron et al. (2023) train smaller models on far more tokens than compute-optimal training recipes suggested?",
      "options": [
        "Smaller models always reach lower loss than larger models on the same dataset",
        "Smaller models are cheaper and faster to run at inference time once trained",
        "RMSNorm only works when training exceeds one trillion tokens",
        "SwiGLU prevents models larger than 65B parameters from converging"
      ],
      "answer": 1,
      "explain": "Inference cost scales with model size. Training a smaller model longer spends more compute once upfront so every future generation costs less. The first option is false because larger models still win at matched token budgets."
    },
    {
      "q": "Why does LLaMA shrink the SwiGLU hidden width to roughly (2/3) * 4d before rounding?",
      "options": [
        "SwiGLU requires three weight matrices instead of two, so shrinking the width keeps parameter count close to a standard 4d FFN",
        "The SiLU function is undefined when the width exceeds 12,000",
        "Rotary embeddings occupy the remaining one third of the width",
        "To eliminate the need for residual connections"
      ],
      "answer": 0,
      "explain": "A standard ReLU FFN has 2 * d * 4d = 8d^2 weights. A three-matrix SwiGLU FFN with width (8/3)d has 3 * d * (8/3)d = 8d^2 weights, matching the budget before rounding to a multiple of 256."
    },
    {
      "q": "In the worked example for x = [1.0, 2.0, 3.0, 4.0], how does RMSNorm differ from LayerNorm?",
      "options": [
        "RMSNorm clips every coordinate to the range [-1, 1]",
        "RMSNorm sorts the vector before dividing by its length",
        "RMSNorm sets negative entries to zero",
        "RMSNorm skips mean subtraction, leaving all four outputs positive"
      ],
      "answer": 3,
      "explain": "RMSNorm divides directly by the root mean square (2.7386), giving [0.365, 0.73, 1.095, 1.461]. LayerNorm subtracts the mean (2.5) first, so half the entries turn negative."
    },
    {
      "q": "In the LLaMA-7B parameter count from the worked example, which component accounts for roughly two thirds of each transformer layer?",
      "options": [
        "The two RMSNorm vectors",
        "The attention Q, K, V and O projections",
        "The SwiGLU feed-forward network",
        "The rotary angle lookup table"
      ],
      "answer": 2,
      "explain": "Each layer has 135.27 million SwiGLU weights versus 67.11 million attention weights, so the feed-forward block holds roughly two thirds of per-layer parameters."
    }
  ]
}
```
