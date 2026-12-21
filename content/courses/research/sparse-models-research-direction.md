---
title: "Research direction: sparse models and conditional computation"
summary: "Mixture-of-experts models activate a subset of weights per token, trading routing skew and communication overhead for higher total capacity."
---

Dense transformers run every parameter on every token. Doubling parameter count therefore roughly doubles training and inference compute. **Sparse models** break that link through conditional computation: a lightweight router sends each token to only a few specialised feed-forward blocks called **experts**. The total weight count grows large, yet the floating-point work per token stays small.

Drag left and right across the chart below to vary the **routing skew** across eight experts (top-$2$ routing over $1{,}024$ tokens, illustrative simulation). The orange bars show experts that exceed the capacity limit (dashed teal line) and drop excess tokens, while the cobalt bars stay within budget.

```p5
// @title Expert load skew and capacity drops (8 experts, top-2)
// @height 340
// @caption Drag left and right to increase router bias from 0.0 (balanced) to 1.6 (heavily skewed).
function sketch(p, size) {
  var skew = 1.2;
  var nExperts = 8;
  var totalAssign = 2048;
  var ideal = totalAssign / nExperts;
  var cap = Math.ceil(1.25 * ideal);
  function computeLoads(b) {
    var ws = [];
    var sumW = 0;
    var i;
    for (i = 0; i < nExperts; i++) {
      var offset = b * (1 - (2 * i) / (nExperts - 1));
      var w = Math.exp(offset);
      ws.push(w);
      sumW += w;
    }
    var loads = [];
    for (i = 0; i < nExperts; i++) {
      loads.push(totalAssign * (ws[i] / sumW));
    }
    return loads;
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width) {
      skew = p.constrain(p.map(p.mouseX, 30, p.width - 30, 0.0, 1.6), 0.0, 1.6);
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var loads = computeLoads(skew);
    var maxLoad = 900;
    var left = 56, right = p.width - 24, top = 48, bottom = p.height - 52;
    function yFor(v) { return bottom - (Math.min(v, maxLoad) / maxLoad) * (bottom - top); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 800; g += 200) { p.line(left, yFor(g), right, yFor(g)); }
    var slotW = (right - left) / nExperts;
    var barW = slotW * 0.62;
    var dropped = 0;
    var peak = 0;
    for (var i = 0; i < nExperts; i++) {
      var l = loads[i];
      if (l > peak) peak = l;
      if (l > cap) dropped += (l - cap);
      var cx = left + slotW * (i + 0.5);
      p.noStroke();
      p.fill(l > cap ? p.color(255, 79, 31) : p.color(36, 70, 216));
      p.rect(cx - barW / 2, yFor(l), barW, bottom - yFor(l));
      p.fill(110, 118, 129);
      p.textSize(13);
      p.textAlign(p.CENTER, p.TOP);
      p.text("E" + i, cx, bottom + 6);
    }
    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    for (var x = left; x < right; x += 12) {
      p.line(x, yFor(cap), Math.min(x + 7, right), yFor(cap));
    }
    p.stroke(20, 24, 31);
    p.strokeWeight(1);
    p.line(left, bottom, right, bottom);
    p.line(left, top, left, bottom);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 800; g += 200) { p.text(g, left - 8, yFor(g)); }
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Bias: " + skew.toFixed(2) + "   Max/mean: " + (peak / ideal).toFixed(2) + "x", left, 14);
    p.fill(255, 79, 31);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("Dropped: " + ((dropped / totalAssign) * 100).toFixed(1) + "%", right, 14);
    p.fill(14, 140, 122);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("capacity = " + cap, right, yFor(cap) - 4);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    p.text("Illustrative token assignments per expert (ideal = 256)", (left + right) / 2, bottom + 28);
  };
}
```

## Existing work and established algorithms

This section distinguishes **published results** from **proposed ideas** and **unverified hypotheses**.

**Published results.** Sparsely-gated mixture-of-experts (MoE) layers were introduced at scale by Shazeer et al., "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer" (2017), showing that noisy top-$k$ gating with load-balancing penalties expands capacity far beyond dense compute budgets. Fedus, Zoph, and Shazeer, "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity" (2022), simplified routing to top-$1$ assignment, added an explicit auxiliary balance loss, and demonstrated stable training with capacity-factor token dropping. Jiang et al., "Mixtral of Experts" (2024), showed that an open-weights top-$2$ router over eight experts matches or beats much larger dense baselines in quality per active parameter.

Three core mechanisms appear across these systems:

- **Top-$k$ softmax routing**, which picks the $k$ highest-scoring experts per token.
- **Capacity factors**, which cap tokens per expert to keep matrix shapes static across accelerators.
- **All-to-all dispatch**, which exchanges token activations between devices holding different experts.

## Open problems and hypotheses

Routing collapse remains an unsolved systems-and-learning trade-off. Hard capacity limits prevent out-of-memory errors, yet dropping tokens corrupts rare phrases and code blocks. Removing the auxiliary loss improves specialisation in some settings, yet invites severe hardware imbalance.

- **Proposed idea (unverified hypothesis):** Adaptive capacity budgets that shift spare slots toward high-entropy tokens could lower perplexity loss from token drops without increasing peak accelerator memory.
- **Proposed idea (unverified hypothesis):** Routing decisions driven by both semantic affinity and current device queue depth could cut tail latency in distributed serving while preserving top-$2$ quality.
- **Open problem:** Fine-grained expert splitting (many small experts with shared always-on blocks) improves modularity, but how memory bandwidth scales on small-batch decode remains poorly characterised across hardware generations.

## The formula

Let $E$ be the number of experts, $k$ the number of active experts per token, and $C$ the capacity factor. The Switch Transformers auxiliary load-balancing loss (published in Fedus, Zoph, and Shazeer, 2022) is:

$$
\mathcal{L}_{\text{bal}} = \alpha \, E \sum_{i=1}^{E} f_i \, P_i, \qquad \text{cap} = \left\lceil C \cdot \frac{N k}{E} \right\rceil
$$

Here $\alpha$ is a small loss weight, $f_i$ is the fraction of token assignments actually routed to expert $i$, $P_i$ is the mean router probability assigned to expert $i$ across the batch, $N$ is the batch token count, and $\text{cap}$ is the maximum slots reserved on each expert. Under uniform routing, $f_i = P_i = 1/E$, so $\mathcal{L}_{\text{bal}}$ hits its minimum value of $\alpha$.

## The worked example

The numbers below are illustrative. Simulate $N = 1{,}024$ tokens routed with top-$k = 2$ across $E = 8$ experts, capacity factor $C = 1.25$, and $\alpha = 0.01$. That creates $2{,}048$ total assignments, so the ideal load is $256.0$ tokens per expert and $\text{cap} = 320$. The active FLOP ratio relative to an equivalent 8-expert dense layer is $2 / 8 = 0.25$.

| Regime | Max/mean load | Dropped assignments | Drop rate | Balance loss ($\alpha = 0.01$) |
|---|---|---|---|---|
| Uniform logits (bias 0.0) | 1.078 | 0 | 0.0% | 0.01001 |
| Skewed logits (bias 1.2) | 2.574 | 567 | 27.69% | 0.01557 |

Under uniform random logits, expert loads stay between $227$ and $276$, zero assignments drop, and $\mathcal{L}_{\text{bal}} = 0.01001$ sits right at its theoretical floor ($0.01$). Adding a linear router bias of $1.2$ drives expert $0$ to $659$ tokens ($2.574\times$ average), pushes the balance loss up to $0.01557$, and drops $567$ assignments ($27.69\%$) because three experts overflow the cap of $320$.

## Code

This script reproduces every number in the table above using NumPy with a fixed seed.

```python
import numpy as np

rng = np.random.default_rng(0)
n_tokens = 1024
n_experts = 8
top_k = 2
capacity_factor = 1.25
alpha = 0.01

ideal_load = n_tokens * top_k / n_experts
capacity = int(np.ceil(capacity_factor * ideal_load))

def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)

def simulate(bias_strength):
    logits = rng.standard_normal((n_tokens, n_experts))
    # Add skew favoring lower-indexed experts when bias_strength > 0
    skew = np.linspace(bias_strength, -bias_strength, n_experts)
    probs = softmax(logits + skew)
    top_idx = np.argsort(probs, axis=-1)[:, -top_k:]
    loads = np.bincount(top_idx.ravel(), minlength=n_experts)
    f = loads / (n_tokens * top_k)   # fraction of routing assignments per expert
    P = probs.mean(axis=0)           # mean router probability per expert
    bal_loss = alpha * n_experts * np.sum(f * P)
    dropped = int(np.sum(np.maximum(0, loads - capacity)))
    drop_rate = dropped / (n_tokens * top_k)
    max_mean = loads.max() / ideal_load
    return loads, f, P, bal_loss, dropped, drop_rate, max_mean

u_loads, u_f, u_P, u_loss, u_drop, u_rate, u_mm = simulate(0.0)
s_loads, s_f, s_P, s_loss, s_drop, s_rate, s_mm = simulate(1.2)

print("ideal_load:", round(ideal_load, 1), "capacity:", capacity)
print("uniform loads:", u_loads.tolist())
print("uniform max_to_mean:", round(float(u_mm), 3), "dropped:", u_drop, "drop_rate:", round(float(u_rate), 4), "bal_loss:", round(float(u_loss), 5))
print("skewed loads:", s_loads.tolist())
print("skewed max_to_mean:", round(float(s_mm), 3), "dropped:", s_drop, "drop_rate:", round(float(s_rate), 4), "bal_loss:", round(float(s_loss), 5))
print("active_flop_ratio:", round(top_k / n_experts, 3))
```

## Implementation, benchmarks, and reproducibility

To test a new routing idea fairly, implement the baseline top-$k$ router and the candidate router inside identical transformer blocks with matching active parameters per token. Track **validation loss per FLOP**, **tokens per second**, **max-to-mean load ratio**, **token drop rate**, and **p99 step latency** across batch sizes. Report exact random seeds, token order, capacity factor, auxiliary weight $\alpha$, and hardware interconnect bandwidth so another lab can reproduce both quality and systems curves. Potential publishable contributions include drop-free dynamic dispatching kernels, hardware-aware router training losses, and controlled ablations separating routing entropy from downstream accuracy.

## Where this shows up in LLMs

Production frontier models use sparse MoE layers to keep total parameter capacity huge while bounding decode latency and training FLOPs per token. The central bottleneck shifts from raw matrix compute to HBM weight streaming and all-to-all network synchronization whenever routing skews toward a few popular experts.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the minimum possible value of the auxiliary load-balancing loss alpha * E * sum(f_i * P_i) when routing is uniform?",
      "options": ["0", "alpha", "E * alpha", "1 / E"],
      "answer": 1,
      "explain": "When f_i = P_i = 1/E for every expert, the sum equals E * (1/E^2) = 1/E, which cancels E and leaves alpha."
    },
    {
      "q": "In the worked example with 1,024 tokens, top-2 routing, 8 experts, and capacity factor 1.25, why did the skewed run drop 567 assignments?",
      "options": [
        "Total assignments exceeded 8 times 320",
        "The softmax outputs summed to more than one",
        "Three heavily favored experts each exceeded the per-expert cap of 320",
        "Top-2 routing always drops 25 percent of tokens"
      ],
      "answer": 2,
      "explain": "Total capacity across all 8 experts is 2,560, which easily covers 2,048 assignments. Drops occur because experts 0, 1, and 2 received 659, 524, and 344 assignments, overflowing their individual caps of 320."
    },
    {
      "q": "Which claim in this lesson is an unverified hypothesis rather than a published result?",
      "options": [
        "Routing decisions combining semantic affinity and queue depth could cut tail latency while preserving top-2 quality",
        "Top-2 routing over 8 experts activates one quarter of expert weights per token",
        "Switch Transformers introduced a simplified top-1 router with an auxiliary balance loss",
        "Uniform routing keeps max-to-mean load ratio near 1.0"
      ],
      "answer": 0,
      "explain": "Queue-depth-aware routing is framed explicitly as an untested research idea. The other statements describe published systems or direct arithmetic."
    },
    {
      "q": "Which metric pair best distinguishes hardware imbalance from raw model quality in an MoE benchmark?",
      "options": [
        "Vocabulary size and prompt length",
        "Weight file size and learning rate",
        "Training epochs and gradient clipping norm",
        "Max-to-mean load ratio alongside validation loss per FLOP"
      ],
      "answer": 3,
      "explain": "Load ratio directly measures routing skew and straggler risk, while validation loss per FLOP captures whether sparsity preserves learning efficiency."
    }
  ]
}
```
