---
title: "Research direction: MoE routing"
summary: "MoE routing trades load balance, token drops, and routing fidelity across token-choice, expert-choice, and bias-adjusted assignment rules."
---

Every token in a mixture-of-experts (MoE) layer needs a router to pick a few active experts out of many. That tiny routing step decides both model quality and cluster speed: skewed choices overflow hardware buffers and drop tokens, while aggressive balancing forces tokens onto weak experts. **MoE routing** research asks how to keep every expert evenly utilized without corrupting token specialization.

Drag left and right in the sketch below to dial **bias correction** from $0.0$ (raw skewed token-choice routing) to $1.0$ (fully balanced dynamic bias) across eight experts ($1{,}024$ tokens, top-$2$, illustrative simulation). Orange bars overflow the dashed teal capacity cap of $320$ and drop assignments; cobalt bars stay inside budget.

```p5
// @title Expert loads as dynamic bias balancing increases
// @height 340
// @caption Drag left and right to blend router bias correction from 0.0 (uncorrected) to 1.0 (balanced).
function sketch(p, size) {
  var alpha = 0.0;
  var raw = [653, 488, 352, 250, 165, 76, 45, 19];
  var ideal = 256;
  var cap = 320;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width) {
      alpha = p.constrain(p.map(p.mouseX, 36, p.width - 30, 0.0, 1.0), 0.0, 1.0);
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var left = 56, right = p.width - 24, top = 50, bottom = p.height - 54;
    var maxLoad = 740;
    function yFor(v) { return bottom - (Math.min(v, maxLoad) / maxLoad) * (bottom - top); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    var g;
    for (g = 0; g <= 600; g += 200) { p.line(left, yFor(g), right, yFor(g)); }
    var slotW = (right - left) / raw.length;
    var barW = slotW * 0.62;
    var dropped = 0;
    var peak = 0;
    var i;
    for (i = 0; i < raw.length; i++) {
      var l = raw[i] * (1 - alpha) + ideal * alpha;
      if (l > peak) peak = l;
      if (l > cap) dropped += (l - cap);
      var cx = left + slotW * (i + 0.5);
      p.noStroke();
      p.fill(l > cap ? p.color(255, 79, 31) : p.color(36, 70, 216));
      p.rect(cx - barW / 2, yFor(l), barW, bottom - yFor(l), 2);
      p.fill(110, 118, 129);
      p.textSize(13);
      p.textAlign(p.CENTER, p.TOP);
      p.text("E" + i, cx, bottom + 6);
    }
    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    var x;
    for (x = left; x < right; x += 12) {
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
    for (g = 0; g <= 600; g += 200) { p.text(g, left - 8, yFor(g)); }
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Correction: " + Math.round(alpha * 100) + "%   Max/mean: " + (peak / ideal).toFixed(2) + "x", left, 14);
    p.fill(255, 79, 31);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("Dropped: " + Math.round(dropped) + " (" + ((dropped / 2048) * 100).toFixed(1) + "%)", right, 14);
    p.fill(14, 140, 122);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("cap = " + cap, right, yFor(cap) - 4);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    p.text("Illustrative assignments per expert (ideal = 256, interpolation)", (left + right) / 2, bottom + 28);
  };
}
```

## Existing work and established algorithms

This section distinguishes **published results** from **proposed ideas** and **unverified hypotheses**.

**Published results.** Sparsely-gated MoE routing began at scale with Shazeer et al., "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer" (2017), using noisy top-$k$ token choice with balance penalties. Fedus, Zoph, and Shazeer, "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity" (2022), simplified dispatch to top-$1$ token choice with a capacity factor and an auxiliary load-balancing loss. Zhou et al., "Mixture-of-Experts with Expert Choice Routing" (2022), flipped the direction: instead of each token picking experts, each expert selects its top-$c$ tokens from the batch, guaranteeing perfect balance with zero overflow drops.

Three core mechanisms define the design space:

- **Token-choice routing**, where every token picks its top-$k$ experts, risking overflow and dropped tokens.
- **Expert-choice routing**, where every expert picks its top-$c$ tokens, risking variable coverage (some tokens get zero experts while others get three or more).
- **Auxiliary-loss-free bias adjustment**, which updates a per-expert scalar offset between steps to equalize loads without injecting competing balance gradients into the router weights.

## Open problems and hypotheses

Routing creates a tension between batch-level hardware efficiency and token-level fairness. Under expert-choice routing, autoregressive decoding cannot easily peek ahead across future tokens in a sequence, making causal inference awkward. Under token-choice routing, static auxiliary penalties trade language-modeling loss against load variance.

- **Proposed idea (unverified hypothesis):** Combining dynamic per-expert bias offsets with a lightweight guaranteed-fallback path for rare tokens could cut routing interference while keeping decode strictly causal.
- **Proposed idea (unverified hypothesis):** Monitoring token-level entropy across routing layers to route uncertain tokens to higher-$k$ experts while keeping easy tokens at $k = 1$ could improve accuracy per active FLOP without raising average dispatch traffic.
- **Open problem:** When routing runs across dozens of GPUs via all-to-all collectives, optimal routing decisions depend on live network congestion and co-located expert replicas, yet most routers ignore placement topology during training.

## The formula

Let $S \in \mathbb{R}^{N \times E}$ be the router logit matrix for $N$ tokens and $E$ experts, with target $k$ active experts per token and ideal load $\bar{\ell} = Nk / E$. Under **bias-adjusted token-choice routing**, routing decisions add a non-differentiable scalar offset $b_e$ per expert before taking top-$k$, while the gating weights still come from the unadjusted logits or softmax probabilities $P_{t,e}$:

$$
\text{top}_k(t) = \operatorname{arg\,topk}_{e \in \{1,\dots,E\}} \big(S_{t,e} + b_e\big), \qquad b_e \leftarrow b_e + \eta \, \frac{\bar{\ell} - \ell_e}{\bar{\ell}}
$$

Here $\ell_e$ is the observed token load on expert $e$ and $\eta$ is the bias step size. Overloaded experts ($\ell_e > \bar{\ell}$) receive a negative shift to shed traffic; underloaded experts receive a positive shift. In **expert-choice routing**, each expert selects the $c = \lfloor \bar{\ell} \rfloor$ tokens with the highest $P_{t,e}$ directly, enforcing $\ell_e = c$ without a bias term.

## The worked example

The numbers below are illustrative. Fix one skewed logit matrix with $N = 1{,}024$ tokens, $E = 8$ experts, $k = 2$ ($\bar{\ell} = 256$), hard token-choice cap $320$ ($C = 1.25$), and a linear router bias favoring lower-indexed experts ($+1.2$ on `E0` down to $-1.2$ on `E7`). Compare all three routers on that identical input:

| Strategy | Max/mean load | Dropped | Tokens with 0 experts | Tokens with 2 experts | Tokens with 3+ | Mean orig prob |
|---|---|---|---|---|---|---|
| Token-choice top-2 (cap 320) | 2.551 | 533 (26.03%) | 22 | 513 | 0 | 0.3577 |
| Expert-choice top-256 | 1.000 | 0 (0.00%) | 5 (0.49%) | 472 | 252 (max 5) | 0.2771 |
| Bias-adjusted token-choice | 1.000 | 0 (0.00%) | 0 | 1,024 | 0 | 0.2682 |

Hard-capped token-choice drops $533$ assignments ($26.03\%$) and leaves $22$ tokens with zero experts, because `E0`, `E1`, and `E2` receive raw loads of `653`, `488`, and `352`. Its higher mean original probability (`0.3577`) reflects that skewed environment: experts `0` through `2` hold the largest probability mass before balancing. Expert-choice hits perfect `1.000` balance with zero drops, yet leaves $5$ tokens completely unserved while giving $252$ tokens three or more experts (up to $5$). After $25$ bias updates ($\eta = 0.25$), the learned offsets converge to `[-1.211, -0.824, -0.501, -0.183, 0.122, 0.483, 0.855, 1.258]`, canceling the environment bias, achieving perfect `1.000` balance, dropping zero assignments, and serving all $1{,}024$ tokens with exactly two experts each.

## Code

This script reproduces every value in the table above using NumPy with a fixed seed.

```python
import numpy as np

rng = np.random.default_rng(0)
n_tokens, n_experts, top_k, cap_factor = 1024, 8, 2, 1.25
ideal = n_tokens * top_k / n_experts
cap_tc = int(np.ceil(cap_factor * ideal))
cap_ec = int(ideal)

def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)

logits = rng.standard_normal((n_tokens, n_experts))
biased_logits = logits + np.linspace(1.2, -1.2, n_experts)
probs = softmax(biased_logits, axis=-1)

# 1. Token-choice top-2 with hard capacity cap (keep highest-prob tokens per expert)
top_idx = np.argsort(probs, axis=-1)[:, -top_k:]
raw_loads = np.bincount(top_idx.ravel(), minlength=n_experts)
kept = np.zeros((n_tokens, top_k), dtype=bool)
for e in range(n_experts):
    toks, slots = np.where(top_idx == e)
    order = np.argsort(-probs[toks, e])[:cap_tc]
    kept[toks[order], slots[order]] = True
kept_pt = kept.sum(axis=1)
print("TC raw loads:", raw_loads.tolist(), "max/mean:", round(float(raw_loads.max() / ideal), 3))
print("TC dropped:", int((~kept).sum()), "0-exp:", int((kept_pt == 0).sum()),
      "2-exp:", int((kept_pt == 2).sum()),
      "mean_prob:", round(float(probs[np.arange(n_tokens)[:, None], top_idx][kept].mean()), 4))

# 2. Expert-choice top-256
ec = np.zeros((n_tokens, n_experts), dtype=bool)
for e in range(n_experts):
    ec[np.argsort(-probs[:, e])[:cap_ec], e] = True
ec_pt = ec.sum(axis=1)
print("EC max/mean:", round(float(ec.sum(axis=0).max() / ideal), 3),
      "0-exp:", int((ec_pt == 0).sum()), "2-exp:", int((ec_pt == 2).sum()),
      "3+:", int((ec_pt >= 3).sum()), "max:", int(ec_pt.max()),
      "mean_prob:", round(float(probs[ec].mean()), 4))

# 3. Bias-adjusted token-choice (25 updates, eta=0.25)
b = np.zeros(n_experts)
for _ in range(25):
    adj_idx = np.argsort(biased_logits + b, axis=-1)[:, -top_k:]
    adj_loads = np.bincount(adj_idx.ravel(), minlength=n_experts)
    b += 0.25 * (ideal - adj_loads) / ideal
adj_mean_p = float(probs[np.arange(n_tokens)[:, None], adj_idx].mean())
print("Bias final:", np.round(b, 3).tolist())
print("Bias max/mean:", round(float(adj_loads.max() / ideal), 3),
      "dropped:", int(np.sum(np.maximum(0, adj_loads - cap_tc))),
      "mean_prob:", round(adj_mean_p, 4))
```

## Implementation, benchmarks, and reproducibility

Fair routing evaluations hold total parameters, active experts per token, batch size, and token order identical across routers. Report **validation loss per FLOP**, **max-to-mean load ratio**, **dropped-token rate**, **zero-expert token fraction**, **expert-assignment entropy**, and **p99 all-to-all dispatch latency**. Measure decode separately from prefill, because non-causal expert-choice buffers behave differently when tokens arrive one step at a time.

## Where this shows up in LLMs

Large sparse language models depend on routing stability to train cleanly across hundreds or thousands of accelerators without wasting capacity on idle experts or losing rare symbols to buffer drops. Shifting from blunt auxiliary losses to decoupled bias updates or expert-choice designs illustrates how small algorithmic tweaks in the gating rule directly govern both representation quality and cluster utilization.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which structural guarantee does expert-choice routing provide without an auxiliary balance loss?",
      "options": [
        "Every token receives exactly two experts",
        "Every expert processes the exact same number of tokens with zero overflow drops",
        "Decoder-only autoregressive inference needs no KV cache",
        "Routing logits always equal zero"
      ],
      "answer": 1,
      "explain": "Because each expert picks its top-c tokens, load balance is exact by construction. The trade-off is uneven token coverage: some tokens get zero experts while others get three or more."
    },
    {
      "q": "In the worked example, how many tokens received zero experts under token-choice (cap 320) versus expert-choice (top-256)?",
      "options": [
        "0 under token-choice and 22 under expert-choice",
        "22 under token-choice and 0 under expert-choice",
        "22 under token-choice and 5 under expert-choice",
        "252 under token-choice and 513 under expert-choice"
      ],
      "answer": 2,
      "explain": "Hard-capped token-choice left 22 tokens with no surviving expert because 533 overflow assignments were dropped. Expert-choice dropped zero overflow slots, yet 5 tokens were never selected by any expert."
    },
    {
      "q": "Why does bias-adjusted routing update the offset b_e outside the backpropagation gradient?",
      "options": [
        "To balance expert loads without adding competing penalty gradients that distort the router's semantic weights",
        "Because PyTorch cannot add vectors",
        "To make expert weights stay frozen forever",
        "To guarantee every token visits all 8 experts"
      ],
      "answer": 0,
      "explain": "Decoupling the load-balancing offset from the main loss avoids pulling router weights away from token specialization just to appease an auxiliary penalty."
    },
    {
      "q": "Which idea in this lesson is framed as an unverified hypothesis rather than an established result?",
      "options": [
        "Switch Transformers introduced top-1 routing with a balance loss",
        "Expert-choice routing can leave a few tokens unselected",
        "Token-choice routing with hard caps can drop assignments under skew",
        "Using routing entropy to grant uncertain tokens higher k while keeping easy tokens at k = 1 improves accuracy per active FLOP"
      ],
      "answer": 3,
      "explain": "Entropy-driven dynamic k is listed explicitly as a proposed, unverified hypothesis. The other three statements describe published designs or direct properties shown in the simulation."
    }
  ]
}
```
