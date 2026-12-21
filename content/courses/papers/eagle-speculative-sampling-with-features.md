---
title: "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty"
summary: "Li et al. (2024) draft future hidden-state features instead of tokens, feeding each shifted token embedding back to cut uncertainty and accelerate lossless decoding."
---

Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang, "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty" (2024). Speculative decoding lets a fast draft step propose several tokens that the target LLM verifies in one parallel pass, keeping the output distribution exact. EAGLE shows that drafting works much better when you extrapolate **hidden-state features** rather than discrete tokens, while explicitly feeding back the already-sampled token to remove sampling uncertainty.

## The problem

Parallel multi-head drafters like Medusa predict future tokens independently from one static hidden state, so later heads cannot see which token earlier steps picked. A natural alternative is an autoregressive drafter that predicts the next hidden-state feature vector $\mathbf{f}_{t+1}$ from $\mathbf{f}_t$, then passes $\hat{\mathbf{f}}_{t+1}$ through the target model's frozen language-model head $W_{\text{lm}}$.

That hits a subtle snag: **feature uncertainty**. At step $t$, the target model has not yet committed to a single next token $x_{t+1}$. If two plausible tokens lead to very different future hidden states, predicting $\mathbf{f}_{t+1}$ from $\mathbf{f}_t$ alone forces the drafter to average between them, producing a blurry feature that matches neither branch.

## The contribution

EAGLE rests on two insights:

1. **Autoregress at the feature level.** Predicting the target model's second-to-top-layer feature vector $\mathbf{f}$ (right before the frozen `lm_head`) is smoother and more regular than predicting high-dimensional token distributions directly.
2. **Shift the token sequence forward by one step.** Instead of feeding only $\mathbf{f}_t$, the lightweight draft module receives the concatenation of $\mathbf{f}_t$ and the embedding $\mathbf{e}_{t+1}$ of the **already-sampled** next token. That single extra input resolves the sampling ambiguity and collapses the variance of $\mathbf{f}_{t+1}$.

The draft module is tiny: one linear projection mapping $[\mathbf{f}_t; \mathbf{e}_{t+1}]$ back to the hidden width, followed by one transformer decoder layer, feeding into the target model's frozen `lm_head`. Training freezes the entire target model and optimizes only the draft module with a regression loss on features plus a classification loss on logits. At inference time, EAGLE drafts a tree of tokens and verifies them with exact **speculative sampling** (Leviathan et al., 2023; Chen et al., 2023).

## The method

Drag left and right to blend the draft distribution $q$ from EAGLE (aligned with target $p$ via the shifted token embedding) toward an ambiguous drafter that omits the shifted token. Teal shows the overlapping accepted mass $\min(p, q)$ that passes verification without falling back to the residual.

```p5
// @title Speculative acceptance overlap: EAGLE vs ambiguous draft
// @height 330
// @caption Drag left (EAGLE) to right (ambiguous draft) and watch accepted probability mass drop.
function sketch(p, size) {
  var blend = 0.0;
  var pTarget = [0.752, 0.199, 0.049];
  var qEagle = [0.702, 0.221, 0.076];
  var qAmbig = [0.323, 0.497, 0.180];
  var labels = ["Token 1", "Token 2", "Token 3"];

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      blend = p.constrain(p.map(p.mouseX, 56, p.width - 28, 0.0, 1.0), 0.0, 1.0);
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 60, R = p.width - 28, T = 58, B = p.height - 54;
    var yMax = 0.9;
    function Y(v) { return B - (v / yMax) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 0.81; g += 0.2) { p.line(L, Y(g), R, Y(g)); }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    var slotW = (R - L) / 3;
    var barW = slotW * 0.28;
    var acceptRate = 0.0;
    for (var i = 0; i < 3; i++) {
      var qv = (1.0 - blend) * qEagle[i] + blend * qAmbig[i];
      var pv = pTarget[i];
      var ov = Math.min(pv, qv);
      acceptRate += ov;
      var cx = L + i * slotW + slotW / 2;

      p.noStroke();
      p.fill(36, 70, 216);
      p.rect(cx - barW - 4, Y(pv), barW, B - Y(pv), 4);
      p.fill(255, 79, 31);
      p.rect(cx + 4, Y(qv), barW, B - Y(qv), 4);
      p.fill(14, 140, 122);
      p.rect(cx + 4, Y(ov), barW, B - Y(ov), 4);

      p.fill(20, 24, 31);
      p.textSize(13);
      p.textAlign(p.CENTER, p.BOTTOM);
      p.text(pv.toFixed(2), cx - barW / 2 - 4, Y(pv) - 4);
      p.text(qv.toFixed(2), cx + barW / 2 + 4, Y(qv) - 4);
      p.textAlign(p.CENTER, p.TOP);
      p.text(labels[i], cx, B + 8);
    }

    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 0.81; g += 0.2) { p.text(g.toFixed(1), L - 8, Y(g)); }
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("blend = " + blend.toFixed(2) + " | expected acceptance = " + acceptRate.toFixed(3), L + 4, 14);
    p.fill(36, 70, 216);
    p.text("target p", L + 4, 34);
    p.fill(255, 79, 31);
    p.text("draft q (excess)", L + 80, 34);
    p.fill(14, 140, 122);
    p.text("accepted min(p, q)", L + 205, 34);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    p.text("drag left (EAGLE shifted token) to right (ambiguous)", (L + R) / 2, B + 30);
  };
}
```

The draft module trains with a combined loss pairing Smooth L1 feature regression with classification alignment on the logits emitted by the frozen head $W_{\text{lm}}$:

$$
\mathcal{L} = \mathcal{L}_{\text{reg}}(\hat{\mathbf{f}},\, \mathbf{f}) + w_{\text{cls}}\, \mathcal{L}_{\text{cls}}\!\big(\operatorname{softmax}(W_{\text{lm}}\hat{\mathbf{f}}),\, \operatorname{softmax}(W_{\text{lm}}\mathbf{f})\big)
$$

Here $\mathbf{f}$ is the target model's true second-to-top-layer feature, $\hat{\mathbf{f}}$ is the draft module's prediction, $W_{\text{lm}}$ is the frozen output projection, and $w_{\text{cls}}$ balances regression against distribution alignment.

During inference, EAGLE uses exact speculative sampling. When a drafted token $x$ has draft probability $q(x)$ and target probability $p(x)$, it is accepted with probability:

$$
\alpha(x) = \min\!\left(1,\, \frac{p(x)}{q(x)}\right)
$$

If rejected, the verifier draws a replacement token from the normalized residual distribution:

$$
p'(x) = \frac{\max(0,\, p(x) - q(x))}{\sum_v \max(0,\, p(v) - q(v))}
$$

The total acceptance probability is $\sum_v \min(p(v), q(v))$, and combining accepted draws with residual draws recovers $p$ identically.

## The worked example

Use an illustrative model with hidden width `d = 4`, vocabulary size `V = 3`, and a frozen `lm_head` matrix $W_{\text{lm}}$. After conditioning on the sampled token $\mathbf{e}_{t+1}$, suppose the target feature is $\mathbf{f}_{\text{target}} = [1.2, 0.5, 0.3, -0.4]$, producing target distribution $p = [0.752, 0.199, 0.049]$.

Compare two illustrative draft predictions:

- **EAGLE (with shifted token)**: $\hat{\mathbf{f}}_{\text{eagle}} = [1.05, 0.45, 0.20, -0.25]$
- **Ambiguous (no shifted token)**: $\hat{\mathbf{f}}_{\text{ambig}} = [0.45, 0.85, 0.10, 0.30]$

| Drafter | Draft probs $q$ | Smooth L1 | $D_{\text{KL}}(p \| q)$ | Acceptance $\sum \min(p, q)$ | Residual $p'$ | Max $\|P_{\text{out}} - p\|$ |
|---|---|---|---|---|---|---|
| EAGLE (shifted token) | [0.702, 0.221, 0.076] | 0.0072 | 0.0087 | 0.950 | [1, 0, 0] | 0.00e+00 |
| Ambiguous (no shift) | [0.323, 0.497, 0.180] | 0.1519 | 0.3902 | 0.571 | [1, 0, 0] | 1.11e-16 |

Trace EAGLE's exact acceptance step:

1. Per-token acceptance probabilities are $\alpha = [\min(1, 0.752/0.702),\, \min(1, 0.199/0.221),\, \min(1, 0.049/0.076)] = [1.000, 0.899, 0.637]$ (computed from unrounded values).
2. Overall acceptance rate is $\min(0.752, 0.702) + \min(0.199, 0.221) + \min(0.049, 0.076) = 0.95$ (95%).
3. Only token 1 has $p > q$, so the residual puts all remaining probability mass on token 1: $p' = [1, 0, 0]$.
4. Combining $q \cdot \alpha + (1 - 0.95) \cdot p'$ returns $[0.752, 0.199, 0.049]$, matching $p$ to machine precision.

Without the shifted token, the ambiguous drafter still recovers $p$ exactly, but its acceptance rate drops from `0.95` to `0.571`, triggering far more rejections.

## Try it in Python

This script reproduces the feature losses, KL divergences, acceptance rates, and exact distribution-preservation check for both drafters.

```python
import numpy as np

def softmax(x):
    z = x - np.max(x)
    e = np.exp(z)
    return e / np.sum(e)

def smooth_l1(pred, target, beta=1.0):
    diff = np.abs(pred - target)
    loss = np.where(diff < beta, 0.5 * diff ** 2 / beta, diff - 0.5 * beta)
    return float(np.mean(loss))

def kl_div(p, q):
    return float(np.sum(p * np.log(p / q)))

# Frozen target lm_head mapping d=4 hidden features to V=3 token logits
W_lm = np.array([
    [1.4, -0.3, 0.5, 0.1],
    [-0.4, 1.3, 0.2, -0.2],
    [-0.2, -0.4, -0.6, 1.2],
])

f_target = np.array([1.2, 0.5, 0.3, -0.4])
f_eagle = np.array([1.05, 0.45, 0.20, -0.25])
f_ambig = np.array([0.45, 0.85, 0.10, 0.30])

p = softmax(W_lm @ f_target)
q_eagle = softmax(W_lm @ f_eagle)
q_ambig = softmax(W_lm @ f_ambig)

print("Target probs p:      ", np.round(p, 3))
print("EAGLE probs q_eagle: ", np.round(q_eagle, 3))
print("Ambig probs q_ambig: ", np.round(q_ambig, 3))
print("Smooth L1 (EAGLE):   ", round(smooth_l1(f_eagle, f_target), 4))
print("Smooth L1 (Ambig):   ", round(smooth_l1(f_ambig, f_target), 4))
print("KL(p || q_eagle):    ", round(kl_div(p, q_eagle), 4))
print("KL(p || q_ambig):    ", round(kl_div(p, q_ambig), 4))

def verify_speculative(name, p, q):
    alpha = np.minimum(1.0, p / q)
    accept_rate = float(np.sum(np.minimum(p, q)))
    resid_unnorm = np.maximum(0.0, p - q)
    p_resid = resid_unnorm / np.sum(resid_unnorm)
    p_out = q * alpha + (1.0 - accept_rate) * p_resid
    print(f"\n=== Speculative verification: {name} ===")
    print("alpha = min(1, p/q): ", np.round(alpha, 3))
    print("acceptance rate:     ", round(accept_rate, 3))
    print("residual p':         ", np.round(p_resid, 3))
    print("output dist P_out:   ", np.round(p_out, 3))
    print("max |P_out - p|:     ", f"{float(np.max(np.abs(p_out - p))):.2e}")

verify_speculative("EAGLE (with shifted token)", p, q_eagle)
verify_speculative("Ambiguous (no shifted token)", p, q_ambig)
```

## What to reproduce

To build a miniature EAGLE experiment:

1. **Collect target features.** Run a frozen base model over a text sample and store pairs of second-to-top-layer features $(\mathbf{f}_t, \mathbf{f}_{t+1})$ alongside the shifted token embedding $\mathbf{e}_{t+1}$.
2. **Ablate the shifted token.** Train two identical one-layer drafters: one receiving $[\mathbf{f}_t; \mathbf{e}_{t+1}]$ and one receiving $\mathbf{f}_t$ alone. Compare their Smooth L1 error and validation acceptance rate.
3. **Verify losslessness.** Check empirically that exact speculative sampling matches the target model's token probabilities while accepting drafted branches in tree order.

## Where the paper stops

Because EAGLE runs an autoregressive draft layer step by step to grow each tree level, drafting itself is slightly heavier than parallel Medusa heads. In addition, the draft head is trained specifically for one target model's hidden-state space, so swapping base models requires retraining the draft layer.

Errors in drafted features can still accumulate across deeper tree levels, limiting how many tokens ahead remain worth verifying.

### Where this shows up in LLMs

Feature-level speculative drafting is widely supported in modern open-source inference engines as a lossless accelerator for chat and code serving. It preserves exact output distributions while cutting decode latency when paired with tree attention and CUDA-graph execution.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does EAGLE concatenate the shifted token embedding e_{t+1} with the previous feature f_t?",
      "options": [
        "To eliminate the need for a language-model head",
        "To resolve sampling uncertainty so the draft layer predicts a single branch instead of averaging possible next states",
        "To avoid storing a KV cache during verification",
        "To train the target model's weights end to end"
      ],
      "answer": 1,
      "explain": "Without knowing which token was actually sampled at step t+1, predicting f_{t+1} from f_t forces the drafter to blur across competing possibilities. Adding e_{t+1} collapses that ambiguity."
    },
    {
      "q": "In the worked example, what is the expected speculative acceptance rate for the EAGLE draft distribution q_eagle?",
      "options": [
        "0.571",
        "0.752",
        "0.95",
        "0.0087"
      ],
      "answer": 2,
      "explain": "Summing min(p, q_eagle) across the three tokens gives 0.95 (95%). The value 0.571 belongs to the ambiguous draft without the shifted token, 0.752 is p(token 1), and 0.0087 is the KL divergence."
    },
    {
      "q": "What happens to the output distribution of speculative sampling when the draft model is very inaccurate?",
      "options": [
        "It stays identical to the target distribution p, though acceptance drops and speedup falls",
        "It drifts linearly toward the draft distribution q",
        "It collapses to greedy decoding",
        "The residual distribution stops summing to one"
      ],
      "answer": 0,
      "explain": "Acceptance rate min(1, p/q) combined with resampling from the normalized residual max(0, p - q) always recovers p identically. Poor drafts hurt speed, not correctness."
    },
    {
      "q": "Which layer's output does EAGLE pass into the target model's frozen lm_head during drafting?",
      "options": [
        "The raw token embedding layer",
        "The middle attention layer's query matrix",
        "The softmax probability vector from the previous step",
        "The predicted second-to-top-layer hidden-state feature vector"
      ],
      "answer": 3,
      "explain": "EAGLE extrapolates the second-to-top-layer feature vector f and projects it through the target model's frozen lm_head to obtain draft token logits."
    }
  ]
}
```
