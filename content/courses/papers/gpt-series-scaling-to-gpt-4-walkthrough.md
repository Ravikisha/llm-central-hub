---
title: "From GPT-2 to GPT-4: Scaling, In-Context Learning and Technical Opacity"
summary: "A walkthrough of GPT-2, GPT-3 and the GPT-4 Technical Report, tracing public architectural scaling and noting what remains undisclosed."
---

Three OpenAI publications mark the jump from task-specific fine-tuning to general frontier models: Radford, Wu, Child, Luan, Amodei and Sutskever, "Language Models are Unsupervised Multitask Learners" (2019), Brown, Mann, Ryder and colleagues, "Language Models are Few-Shot Learners" (2020), and OpenAI, "GPT-4 Technical Report" (2023). Together they show how far scaling a single next-token predictor went, and how engineering disclosure shrank once models became commercial products.

## The problem

Early pretrained transformers still expected a separate labeled dataset and fine-tuning run for each downstream task. That process multiplied engineering work and invited models to overfit narrow dataset quirks. The GPT-2 paper asked whether a larger decoder trained only on web text could read task instructions directly inside the prompt and answer zero-shot.

GPT-3 pushed the same question two orders of magnitude further, testing whether examples placed in the context window could replace gradient updates. By GPT-4, the engineering problem expanded beyond next-token loss to multimodal inputs, alignment through human feedback and forecasting large training runs before committing full compute.

## The contribution

Each release changed either scale, evaluation or transparency, using strictly public facts:

- **GPT-2 (2019)** trained decoder-only transformers up to 1.5B parameters (48 layers, width 1,600, 1,024-token context, byte-level BPE vocabulary of 50,257) on WebText, filtered outbound links from Reddit. It shifted LayerNorm to the input of each sub-block, added a final LayerNorm, and scaled residual output projections by $1/\sqrt{N}$ at initialization, where $N$ is the number of residual layers.
- **GPT-3 (2020)** scaled the same decoder-only family across eight sizes from 125M to 175B parameters. The largest model used 96 layers, width 12,288, 96 attention heads, a 2,048-token context window, alternating dense and locally banded sparse attention layers, and 300B training tokens from filtered Common Crawl, WebText2, Books1, Books2 and Wikipedia.
- **GPT-4 (2023)** introduced a multimodal model accepting image and text inputs and emitting text outputs, pretrained for next-token prediction and post-trained with reinforcement learning from human feedback (RLHF). OpenAI reported predictable scaling: fitting curves on smaller runs (some using $1/1{,}000$ to $1/10{,}000$ of final compute) accurately predicted final loss on an internal codebase task and downstream coding pass rates.

Just as notable is what the GPT-4 Technical Report **did not disclose**. Citing competitive pressure and safety concerns, it withheld the architecture (dense or sparse, layer count, hidden width, head count), total parameter count, training hardware, total compute, dataset composition, token count and detailed training or RLHF recipes.

## The method

Read the diagram from left to right. GPT-2 and GPT-3 published full model shapes and training mixes, while GPT-4 disclosed capabilities, alignment steps and predictable scaling methodology behind an explicit disclosure boundary.

```mermaid
flowchart LR
    G2["GPT-2 (2019): 1.5B, 1024 ctx, zero-shot"] --> G3["GPT-3 (2020): 175B, 2048 ctx, few-shot"]
    G3 --> G4["GPT-4 (2023): multimodal, RLHF, predictable scaling"]
    G4 --> U["Undisclosed: arch, params, data, compute"]
```

Predictable scaling relies on fitting a power-law curve to validation loss across smaller compute budgets before launching the target run:

$$
L(C) = a C^{-b} + c
$$

Here $C$ is training compute in relative units (or FLOPs), $L(C)$ is the expected next-token cross-entropy loss, $c$ is the irreducible entropy floor of the text, $a$ sets the vertical scale and $b$ is the scaling exponent controlling how quickly loss drops as compute multiplies.

## The worked example

First, compute parameter counts for the public GPT-2 family and GPT-3 175B using a standard dense decoder formula: tied token embeddings ($V \times d$), learned positional embeddings ($n_{\text{ctx}} \times d$), LayerNorm scales and biases ($4d$ per layer plus $2d$ final), fused QKV and output attention projections ($4d^2 + 4d$), and a $4d$ two-layer MLP ($8d^2 + 5d$).

| Model | Layers | Width $d$ | Context | Per layer (M) | Total params |
|---|---|---|---|---|---|
| GPT-2 Small | 12 | 768 | 1,024 | 7.09 | 124.44M |
| GPT-2 Medium | 24 | 1,024 | 1,024 | 12.60 | 354.82M |
| GPT-2 Large | 36 | 1,280 | 1,024 | 19.68 | 774.03M |
| GPT-2 XL | 48 | 1,600 | 1,024 | 30.74 | 1557.61M |
| GPT-3 175B | 96 | 12,288 | 2,048 | 1812.10 | 174.604B |

Going from GPT-2 XL to GPT-3 175B doubles depth from 48 to 96 layers and multiplies width by 7.68. Because attention and MLP matrices scale with $d^2$, total parameters jump by **112.1×**. (GPT-3's alternating sparse layers change attention connectivity, not parameter count.)

Second, illustrate GPT-4's predictable scaling workflow with **illustrative** loss numbers (not OpenAI's private measurements). Suppose five small runs at relative compute $C = [1, 4, 16, 64, 256]$ achieve losses $[3.80, 3.09, 2.61, 2.29, 2.06]$ with an assumed floor $c = 1.60$. Linear regression on $\log(L - c)$ against $\log(C)$ recovers $a = 2.203$ and $b = 0.281$. Extrapolating $1{,}000\times$ beyond the smallest run forecasts loss `1.916`, and $10{,}000\times$ forecasts `1.765`.

## Try it in Python

This script reproduces the exact GPT-2 and GPT-3 parameter table and the illustrative power-law extrapolation.

```python
import numpy as np

def gpt_params(n_layers, d_model, vocab=50257, n_ctx=1024):
    emb = vocab * d_model + n_ctx * d_model
    per_layer = (4 * d_model) + (4 * d_model**2 + 4 * d_model) + (8 * d_model**2 + 5 * d_model)
    return emb + n_layers * per_layer + 2 * d_model, per_layer

for name, L, d in [("GPT-2 Small", 12, 768), ("GPT-2 Medium", 24, 1024),
                   ("GPT-2 Large", 36, 1280), ("GPT-2 XL", 48, 1600)]:
    total, pl = gpt_params(L, d, vocab=50257, n_ctx=1024)
    print(f"{name:12s} | per_layer={pl/1e6:6.2f}M | total={total/1e6:7.2f}M")

gpt2_xl, _ = gpt_params(48, 1600, vocab=50257, n_ctx=1024)
gpt3, gpt3_pl = gpt_params(96, 12288, vocab=50257, n_ctx=2048)
print(f"GPT-3 175B   | per_layer={gpt3_pl/1e6:7.2f}M | total={gpt3/1e9:.3f}B")
print("GPT-3 / GPT-2 XL ratio:", round(gpt3 / gpt2_xl, 1))

# Illustrative power-law fit (NOT OpenAI's private loss data)
C_small = np.array([1.0, 4.0, 16.0, 64.0, 256.0])
L_obs = np.array([3.80, 3.09, 2.61, 2.29, 2.06])
c_floor = 1.60
slope, intercept = np.polyfit(np.log(C_small), np.log(L_obs - c_floor), 1)
a_fit, b_fit = float(np.exp(intercept)), float(-slope)
print("illustrative fit: a =", round(a_fit, 3), "b =", round(b_fit, 3), "c =", c_floor)
for c_target in [1.0, 256.0, 1000.0, 10000.0]:
    print(f"C={int(c_target):5d}x -> predicted loss {a_fit * c_target**(-b_fit) + c_floor:.3f}")
```

## What to reproduce

1. **Verify architecture counts.** Write a parameter counter matching any released open decoder config and confirm it reproduces the published weight count.
2. **Test scaling predictions.** Train three small models spanning $1\times$, $4\times$ and $16\times$ compute on a fixed corpus, fit $L(C) = a C^{-b} + c$, and check how closely the curve predicts a $64\times$ run.
3. **Log evaluation transparency.** When reviewing a new model report, separate verified architectural disclosures from unverified marketing claims.

## Where the papers stop

GPT-2 was still too small to match fine-tuned baselines reliably across hard benchmarks. GPT-3 showed strong few-shot behavior, yet struggled with prompt sensitivity, non-trivial comparisons across sentences and potential web-data contamination. The GPT-4 Technical Report stops short of scientific reproducibility: external researchers cannot verify its architecture, verify data overlap, or isolate whether gains came from parameter count, mixture-of-experts sparsity, data curation or RLHF tuning.

### Where this shows up in LLMs

The pre-LayerNorm residual scaling from GPT-2 and the in-context prompting interface from GPT-3 remain standard across modern decoders. GPT-4's predictable scaling discipline is now standard engineering practice inside frontier labs, letting teams debug optimization instability on small runs before paying for massive final training jobs.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which design detail did the GPT-4 Technical Report (2023) explicitly keep undisclosed?",
      "options": [
        "That it accepts both image and text inputs",
        "That it uses reinforcement learning from human feedback",
        "Its exact architecture, parameter count, hardware, dataset and training compute",
        "That OpenAI used smaller runs to predict final loss"
      ],
      "answer": 2,
      "explain": "OpenAI disclosed multimodality, RLHF post-training and predictable scaling, but withheld architecture, parameter count, hardware, dataset construction and compute details."
    },
    {
      "q": "In the worked example, why does GPT-3 175B have 112.1x as many parameters as GPT-2 XL even though depth only doubles from 48 to 96?",
      "options": [
        "Layer weight matrices grow with the square of hidden width d, which increased 7.68x",
        "GPT-3 uses a vocabulary 100 times larger than GPT-2",
        "Learned positional embeddings account for most of the parameters",
        "GPT-3 stores 100 copies of every attention head"
      ],
      "answer": 0,
      "explain": "Each transformer layer has 12d^2 matrix parameters. Doubling depth (2x) and scaling width by 7.68x (7.68^2 = 59.0x) multiplies layer weights by roughly 118x, yielding 112.1x total after smaller embeddings."
    },
    {
      "q": "What architectural change did GPT-2 introduce compared to the original post-norm transformer block?",
      "options": [
        "Removing all residual connections",
        "Replacing self-attention with a recurrent layer",
        "Switching from next-token prediction to masked prediction",
        "Moving LayerNorm to the input of each sub-block and scaling residual projections by 1/sqrt(N)"
      ],
      "answer": 3,
      "explain": "Pre-normalization and residual projection scaling stabilized gradient flow as GPT-2 grew deeper, up to 48 layers."
    },
    {
      "q": "Why does the predictable scaling fit in the worked example run multiple small training jobs first?",
      "options": [
        "To eliminate the need for any validation set",
        "To fit a power law that forecasts loss at orders-of-magnitude higher compute before launching the full run",
        "Because power laws only hold for models under 100M parameters",
        "To guarantee zero data contamination"
      ],
      "answer": 1,
      "explain": "Fitting L(C) = a C^(-b) + c across small compute budgets lets teams estimate performance and catch instability before committing to an expensive frontier training run."
    }
  ]
}
```
