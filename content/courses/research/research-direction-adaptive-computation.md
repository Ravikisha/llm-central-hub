---
title: "Research direction: adaptive computation"
summary: "Standard transformers spend the same compute on every token. Adaptive computation allocates extra layers, experts, or thinking steps only where inputs need them."
---

A language model spends the same number of matrix multiplications predicting an obvious word like "the" as it spends computing a multi-step arithmetic step. That uniformity wastes hardware budget on easy tokens while leaving hard tokens under-served. **Adaptive computation** asks how a model can decide, on the fly, how much work each input deserves.

Drag the horizontal blue threshold line up or down in the sketch below. Each bar shows an illustrative 6-layer model processing one token. Signal orange blocks run, and light grey blocks are skipped once the token's cumulative confidence crosses the halting threshold $\tau$.

```p5
// @title Early-exit depth across eight tokens
// @height 340
// @caption Drag up and down to move the halting threshold tau (0.60 to 0.99). Watch mean depth and compute saved change.
function sketch(p, size) {
  var tau = 0.85;
  var tokens = ["the", "cat", "is", "on", "prime", "17", "plus", "42"];
  var conf = [
    [0.76, 0.91, 0.95, 0.97, 0.98, 0.99],
    [0.62, 0.78, 0.89, 0.94, 0.96, 0.98],
    [0.81, 0.93, 0.96, 0.98, 0.99, 0.99],
    [0.72, 0.88, 0.94, 0.96, 0.98, 0.99],
    [0.35, 0.52, 0.68, 0.80, 0.88, 0.95],
    [0.30, 0.45, 0.61, 0.74, 0.83, 0.91],
    [0.42, 0.60, 0.75, 0.86, 0.92, 0.96],
    [0.25, 0.40, 0.55, 0.69, 0.79, 0.88]
  ];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseY >= 0 && p.mouseY <= p.height) {
      tau = p.constrain(p.map(p.mouseY, 50, p.height - 56, 0.99, 0.60), 0.60, 0.99);
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var left = 54;
    var right = p.width - 28;
    var top = 54;
    var bottom = p.height - 56;
    var nTok = tokens.length;
    var colW = (right - left) / nTok;
    var totalLayers = 0;
    var maxH = 0;
    var rowH = (bottom - top) / 6;
    for (var i = 0; i < nTok; i++) {
      var exitL = 6;
      for (var l = 0; l < 6; l++) {
        if (conf[i][l] >= tau) { exitL = l + 1; break; }
      }
      totalLayers += exitL;
      if (exitL > maxH) maxH = exitL;
      var bx = left + i * colW + colW * 0.14;
      var bw = colW * 0.72;
      for (l = 0; l < 6; l++) {
        var by = bottom - (l + 1) * rowH + 2;
        if (l < exitL) {
          p.fill(255, 79, 31);
        } else {
          p.fill(20, 24, 31, 30);
        }
        p.noStroke();
        p.rect(bx, by, bw, rowH - 4, 3);
      }
      p.fill(20, 24, 31);
      p.textSize(13);
      p.textAlign(p.CENTER, p.TOP);
      p.text(tokens[i], bx + bw / 2, bottom + 8);
      p.fill(110, 118, 129);
      p.text("L" + exitL, bx + bw / 2, bottom + 26);
    }
    var ty = p.map(tau, 0.99, 0.60, top, bottom);
    p.stroke(36, 70, 216);
    p.strokeWeight(2);
    p.line(left, ty, right, ty);
    var meanL = totalLayers / nTok;
    var saved = (1 - meanL / 6) * 100;
    var util = (totalLayers / (nTok * maxH)) * 100;
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("tau = " + tau.toFixed(2) + "   mean depth: " + meanL.toFixed(2) + " / 6", left, 14);
    p.fill(14, 140, 122);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("ideal saved: " + saved.toFixed(1) + "%   padded util: " + util.toFixed(1) + "%", right, 14);
    p.fill(36, 70, 216);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text(tau.toFixed(2), left - 8, ty);
  };
}
```

## The idea

Adaptive computation spans three complementary research axes:

1. **Adaptive depth (early exiting).** The model attaches lightweight exit classifiers to intermediate layers. A token stops once its confidence exceeds a halting threshold $\tau$. Graves ("Adaptive Computation Time for Recurrent Neural Networks", 2016) introduced differentiable halting for sequence models, and Dehghani et al. ("Universal Transformers", 2019) applied it to shared-weight transformer layers.
2. **Conditional routing.** Instead of changing depth, a router picks a sparse subset of parameters per token. Mixture-of-Experts models route each token to a few feed-forward experts out of many (Shazeer et al., "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer", 2017). Other designs drop tokens from selected attention or MLP blocks to fit a fixed compute cap.
3. **Adaptive test-time compute.** Rather than stopping inside one forward pass, a model spends a variable number of generated reasoning steps or candidate branches before emitting a final answer.

Three open research problems make adaptive depth tricky in practice:

- **Halting calibration.** A confident early prediction is sometimes wrong on subtle traps. Training a reliable halting signal without dropping accuracy on rare hard tokens remains difficult.
- **Ragged batching on GPUs.** In a batch of tokens, some exit at layer 2 while one hard token needs layer 6. If the batch stays rectangular and waits for the slowest token, saved work turns into idle GPU time.
- **Missing KV cache entries.** If a token exits at layer 2, layers 3 to 6 never compute its keys and values. Later tokens that attend to those layers need a fallback, such as copying lower-layer states or projecting cheaply.

## The formula

Consider a batch of $T$ tokens processed by a model with $N$ layers, where token $i$ exits at layer $h_i \in \{1, \dots, N\}$. The mean depth $\bar{L}$ and ideal speedup over running all $N$ layers are:

$$
\bar{L} = \frac{1}{T} \sum_{i=1}^{T} h_i, \qquad \text{speedup}_{\text{ideal}} = \frac{N}{\bar{L}}
$$

Here $\bar{L}$ is the average number of layers executed per token, $T$ is the batch size, and $N$ is the maximum layer count. If the hardware executes all tokens together until the slowest token finishes at $\max_i h_i$, the fraction of useful (non-idle) layer steps is the **padded utilization**:

$$
\text{util} = \frac{\sum_{i=1}^{T} h_i}{T \cdot \max_i h_i}
$$

## The worked example

The numbers below are illustrative for a 6-layer model ($N = 6$) running 8 tokens ($T = 8$). The first four are easy function or common words; the last four represent a harder arithmetic span:

| Token | L1 | L2 | L3 | L4 | L5 | L6 | Exit ($\tau = 0.85$) |
|---|---|---|---|---|---|---|---|
| the | 0.76 | 0.91 | 0.95 | 0.97 | 0.98 | 0.99 | 2 |
| cat | 0.62 | 0.78 | 0.89 | 0.94 | 0.96 | 0.98 | 3 |
| is | 0.81 | 0.93 | 0.96 | 0.98 | 0.99 | 0.99 | 2 |
| on | 0.72 | 0.88 | 0.94 | 0.96 | 0.98 | 0.99 | 2 |
| prime | 0.35 | 0.52 | 0.68 | 0.80 | 0.88 | 0.95 | 5 |
| 17 | 0.30 | 0.45 | 0.61 | 0.74 | 0.83 | 0.91 | 6 |
| plus | 0.42 | 0.60 | 0.75 | 0.86 | 0.92 | 0.96 | 4 |
| 42 | 0.25 | 0.40 | 0.55 | 0.69 | 0.79 | 0.88 | 6 |

At $\tau = 0.85$, total layer steps are $2 + 3 + 2 + 2 + 5 + 6 + 4 + 6 = 30$ out of $48$. Mean depth is $\bar{L} = 30 / 8 = 3.750$, ideal compute saved is $1 - 3.750 / 6 = 37.5\%$, and ideal speedup is $6 / 3.750 = 1.60\times$.

Now check the batching penalty. Because tokens `17` and `42` both run to layer 6 ($\max_i h_i = 6$), a naive synchronous batch still executes 6 layer steps and achieves only $30 / 48 = 62.5\%$ utilization. Comparing three thresholds makes the trade-off explicit:

- **$\tau = 0.70$:** sum = 21, $\bar{L} = 2.625$, ideal saved = 56.2% (2.29x), $\max_i h_i = 5$, padded utilization = 52.5%.
- **$\tau = 0.85$:** sum = 30, $\bar{L} = 3.750$, ideal saved = 37.5% (1.60x), $\max_i h_i = 6$, padded utilization = 62.5%.
- **$\tau = 0.95$:** sum = 39, $\bar{L} = 4.875$, ideal saved = 18.8% (1.23x), $\max_i h_i = 6$, padded utilization = 81.2%.

Lowering $\tau$ saves more theoretical FLOPs, yet it also widens the gap between the fastest and slowest tokens, driving padded utilization down. Real speedups require either compacting active tokens into smaller batches between layers or running fixed-capacity routing so every layer stays full.

## Code

This script reproduces the exit depths, mean layers, ideal savings and padded utilization for all three thresholds.

```python
import numpy as np

tokens = ["the", "cat", "is", "on", "prime", "17", "plus", "42"]
conf = np.array([
    [0.76, 0.91, 0.95, 0.97, 0.98, 0.99],
    [0.62, 0.78, 0.89, 0.94, 0.96, 0.98],
    [0.81, 0.93, 0.96, 0.98, 0.99, 0.99],
    [0.72, 0.88, 0.94, 0.96, 0.98, 0.99],
    [0.35, 0.52, 0.68, 0.80, 0.88, 0.95],
    [0.30, 0.45, 0.61, 0.74, 0.83, 0.91],
    [0.42, 0.60, 0.75, 0.86, 0.92, 0.96],
    [0.25, 0.40, 0.55, 0.69, 0.79, 0.88],
])
N = conf.shape[1]

for tau in [0.70, 0.85, 0.95]:
    exits = np.array([
        int(np.where(row >= tau)[0][0]) + 1 if np.any(row >= tau) else N
        for row in conf
    ])
    mean_l = float(exits.mean())
    saved = (1.0 - mean_l / N) * 100.0
    speedup = N / mean_l
    util = float(exits.sum() / (len(exits) * exits.max())) * 100.0
    print(f"tau={tau:.2f}: exits={dict(zip(tokens, exits.tolist()))}")
    print(f"  sum={int(exits.sum())}, mean_L={mean_l:.3f}, saved={saved:.1f}%, "
          f"speedup={speedup:.2f}x, max_h={int(exits.max())}, util={util:.1f}%")
```

## Where this shows up in LLMs

Sparse Mixture-of-Experts models already deploy token-level conditional compute at massive scale, letting a model hold huge parameter counts while activating only a small fraction per token. Speculative decoding acts like a cousin of early exiting by letting a small draft model propose easy tokens while the large model verifies them in parallel. Meanwhile, reasoning models spend extra generation tokens on harder prompts, turning adaptive test-time compute into one of the fastest-moving research areas in LLM capability and efficiency.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does early exiting sometimes fail to speed up a GPU batch even when mean depth drops sharply?",
      "options": [
        "If the batch waits for the slowest token without compacting, the GPU stays occupied through max_i h_i layers",
        "Exit classifiers always have more parameters than the full model",
        "GPUs cannot run fewer than 6 layers",
        "Soft confidence scores always equal 1.0"
      ],
      "answer": 0,
      "explain": "Synchronous rectangular batches execute as many steps as the hardest token requires. Unless exited tokens are compacted out, the theoretical savings turn into idle padding."
    },
    {
      "q": "Which systems headache arises specifically when a token exits before the final layer in a causal transformer?",
      "options": [
        "The tokenizer forgets the token string",
        "The model weights get overwritten",
        "Upper layers are missing KV cache entries for that token, affecting later tokens that attend to it",
        "The cross-entropy loss becomes negative"
      ],
      "answer": 2,
      "explain": "Later tokens compute attention over all earlier positions in every layer. Skipping upper layers leaves holes in the KV cache that need a fallback or recomputation."
    },
    {
      "q": "In the worked example at tau = 0.85, what are the mean depth and ideal compute savings?",
      "options": [
        "Mean depth 2.625 and 56.2% saved",
        "Mean depth 3.750 and 37.5% saved",
        "Mean depth 4.875 and 18.8% saved",
        "Mean depth 6.000 and 0.0% saved"
      ],
      "answer": 1,
      "explain": "The eight exit depths sum to 30, giving 30 / 8 = 3.750 layers on average and (1 - 3.750 / 6) = 37.5% saved. 2.625 and 4.875 correspond to tau = 0.70 and 0.95."
    },
    {
      "q": "How does a Mixture-of-Experts layer apply adaptive computation differently from early exiting?",
      "options": [
        "It forces every token through every expert",
        "It removes the attention mechanism completely",
        "It trains without backpropagation",
        "It routes each token to a sparse subset of feed-forward experts rather than stopping at an earlier layer"
      ],
      "answer": 3,
      "explain": "MoE keeps the layer depth fixed and varies *which* expert weights run for each token, avoiding missing upper-layer KV cache entries."
    }
  ]
}
```
