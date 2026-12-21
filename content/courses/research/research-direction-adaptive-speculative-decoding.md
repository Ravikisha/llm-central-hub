---
title: "Research direction: adaptive speculative decoding"
summary: "Adaptive speculative decoding adjusts draft length to live acceptance rates, trading extra draft steps against wasted verification work."
---

Speculative decoding speeds up language model generation by pairing a small draft model with a larger target model. The draft model proposes several tokens sequentially, and the target model verifies them together in one parallel forward pass. Fixing the draft length across every step wastes compute: easy spans leave parallel verification underused, while hard spans pay for draft tokens that get rejected immediately. **Adaptive speculative decoding** adjusts the draft length on the fly as predictability shifts.

Drag left and right across the chart below to vary the per-token acceptance probability $\alpha$ from $0.30$ to $0.95$ at an illustrative draft-to-target cost ratio of $c = 0.08$. The bars show expected speedup across draft lengths $\gamma = 1$ to $10$. Signal orange marks the optimal $\gamma^*$, cobalt marks a fixed baseline of $\gamma = 4$, and the dashed teal line marks the $1.0\times$ break-even speed.

```p5
// @title Expected speedup versus draft length gamma
// @height 340
// @caption Drag left and right to change acceptance rate alpha (0.30 to 0.95). Watch the optimal draft length shift.
function sketch(p, size) {
  var alpha = 0.70;
  var c = 0.08;
  var maxG = 10;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width) {
      alpha = p.constrain(p.map(p.mouseX, 40, p.width - 30, 0.30, 0.95), 0.30, 0.95);
    }
  };
  function speed(g, a) {
    var acc = (1 - Math.pow(a, g + 1)) / (1 - a);
    return acc / (1 + c * g);
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var left = 54, right = p.width - 24, top = 54, bottom = p.height - 54;
    var yMax = 4.6;
    function yFor(v) {
      return bottom - (Math.min(v, yMax) / yMax) * (bottom - top);
    }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    var gv;
    for (gv = 0; gv <= 4; gv++) {
      p.line(left, yFor(gv), right, yFor(gv));
    }
    var bestG = 1, bestS = 0;
    var vals = [];
    var g;
    for (g = 1; g <= maxG; g++) {
      var sp = speed(g, alpha);
      vals.push(sp);
      if (sp > bestS) { bestS = sp; bestG = g; }
    }
    var slotW = (right - left) / maxG;
    var barW = slotW * 0.62;
    for (g = 1; g <= maxG; g++) {
      var cx = left + slotW * (g - 0.5);
      var v = vals[g - 1];
      p.noStroke();
      if (g === bestG) {
        p.fill(255, 79, 31);
      } else if (g === 4) {
        p.fill(36, 70, 216);
      } else {
        p.fill(20, 24, 31, 30);
      }
      p.rect(cx - barW / 2, yFor(v), barW, bottom - yFor(v), 2);
      p.fill(110, 118, 129);
      p.textSize(13);
      p.textAlign(p.CENTER, p.TOP);
      p.text(g, cx, bottom + 6);
      if (g === bestG || g === 4) {
        p.fill(20, 24, 31);
        p.textAlign(p.CENTER, p.BOTTOM);
        p.text(v.toFixed(2) + "x", cx, yFor(v) - 4);
      }
    }
    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    var x;
    for (x = left; x < right; x += 12) {
      p.line(x, yFor(1.0), Math.min(x + 7, right), yFor(1.0));
    }
    p.stroke(20, 24, 31);
    p.strokeWeight(1);
    p.line(left, bottom, right, bottom);
    p.line(left, top, left, bottom);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (gv = 0; gv <= 4; gv++) {
      p.text(gv + "x", left - 8, yFor(gv));
    }
    p.textAlign(p.CENTER, p.TOP);
    p.text("Draft length gamma (orange = optimal, blue = fixed 4)", (left + right) / 2, bottom + 28);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("alpha = " + alpha.toFixed(2) + "   c = " + c.toFixed(2), left, 14);
    p.fill(255, 79, 31);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("best gamma* = " + bestG + " (" + bestS.toFixed(2) + "x)", right, 14);
  };
}
```

## Existing work and established algorithms

This section separates **published results** from **proposed ideas** and **unverified hypotheses**.

**Published results.** Exact speculative decoding was introduced independently by Leviathan, Kalman, and Matias, "Fast Inference from Transformers via Speculative Decoding" (2023), and Chen et al., "Accelerating Large Language Model Decoding with Speculative Sampling" (2023). Both showed that a rejection-sampling acceptance rule guarantees the output distribution matches the target model exactly, without retraining either model. For memory-bandwidth-bound decoding at small batch sizes, verifying $\gamma$ draft tokens in parallel costs nearly the same time as generating a single target token, so each accepted token saves a full target pass.

Two main control axes extend that fixed-$\gamma$ baseline:

- **Dynamic draft length.** Stop drafting early when the draft model's own confidence drops, or adjust $\gamma$ across rounds using a running estimate of the acceptance rate.
- **Load-aware verification.** Shrink $\gamma$ when a serving batch grows large enough that the target model turns compute-bound, so extra verification tokens no longer ride for free.

## Open problems and hypotheses

Real text shifts predictability continuously across code boilerplate, prose, and hard reasoning tokens. A single static $\gamma$ tuned on an average benchmark cannot suit all three regimes at once.

- **Proposed idea (unverified hypothesis):** Combining a per-step draft confidence exit with a sliding-window acceptance estimator could keep average draft length below a static baseline while capturing most of the oracle speedup on mixed workloads.
- **Proposed idea (unverified hypothesis):** Scheduling heterogeneous $\gamma_i$ per request inside a shared verification batch could prioritize predictable requests without starving hard requests when GPU compute headroom is tight.
- **Open problem:** Acceptance probability depends on both token position and draft-target mismatch patterns. Simple independent-trial models miss correlated bursts of errors, where one wrong token ruins the rest of the drafted span.

## The formula

Under independent token acceptance probability $\alpha \in (0, 1)$ and draft length $\gamma \ge 1$, a verification round produces $\gamma$ draft proposals plus one guaranteed target token (either a resampled correction or a bonus token if all $\gamma$ are accepted). The expected tokens produced per round and the expected speedup over plain target decoding are:

$$
E[T_{\text{acc}}(\gamma, \alpha)] = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}, \qquad S(\gamma, \alpha, c) = \frac{1 - \alpha^{\gamma + 1}}{(1 - \alpha)(1 + c\gamma)}
$$

Here $\alpha$ is the probability that a single draft token is accepted, $\gamma$ is the number of proposed draft tokens, $c = t_{\text{draft}} / t_{\text{target}}$ is the relative cost of one draft step compared with one target verification pass, and $S$ is the expected wall-time speedup. This model assumes verification cost stays constant as $\gamma$ increases, which breaks down once large batches saturate GPU compute.

## The worked example

The numbers below are illustrative, using relative draft cost $c = 0.08$ (one draft step takes 8% of a target pass). Evaluating the formula over $\gamma \in \{1, \dots, 12\}$ across three regimes yields:

| Regime ($\alpha$) | $\gamma = 2$ | $\gamma = 4$ | $\gamma = 8$ | Optimal $\gamma^*$ | Peak speedup |
|---|---|---|---|---|---|
| Hard ($\alpha = 0.45$) | 1.425x | 1.352x | 1.108x | 2 | 1.425x |
| Medium ($\alpha = 0.70$) | 1.888x | 2.101x | 1.951x | 5 | 2.101x |
| Easy ($\alpha = 0.90$) | 2.336x | 3.102x | 3.735x | 11 | 3.817x |

At $\alpha = 0.45$, drafting 8 tokens wastes work because expected accepted tokens barely clear 1.8, dropping speedup to $1.108\times$. At $\alpha = 0.70$, $\gamma = 4$ and $\gamma = 5$ essentially tie at $2.101\times$ (differing by less than $0.0001$). At $\alpha = 0.90$, optimal $\gamma^* = 11$ yields $7.176$ expected tokens per round and reaches $3.817\times$.

Now simulate a 300-round mixed trace spending 100 rounds in each regime (hard, then medium, then easy) with seed `0`. Compare fixed policies against a simple exponential moving average (EMA) controller that updates $\hat{\alpha}$ after every round and picks $\gamma \in \{1, \dots, 12\}$ maximizing $S(\gamma, \hat{\alpha}, c)$:

- **Fixed $\gamma = 2$:** 633 tokens, cost 348.00, speedup **1.819x**.
- **Fixed $\gamma = 4$:** 847 tokens, cost 396.00, speedup **2.139x**.
- **Fixed $\gamma = 8$:** 1,161 tokens, cost 492.00, speedup **2.360x**.
- **EMA adaptive (mean $\gamma = 3.89$):** 981 tokens, cost 393.28, speedup **2.494x**.
- **Oracle adaptive (mean $\gamma = 6.00$):** 1,227 tokens, cost 444.00, speedup **2.764x**.

The EMA controller beats fixed $\gamma = 8$ while using less than half the average draft length ($3.89$ versus $8.00$), and stays within about 10% of the oracle speedup without peeking at the true $\alpha$.

## Code

This script reproduces the analytical table and the 300-round mixed-trace simulation.

```python
import numpy as np

def expected_tokens(gamma, alpha):
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)

def speedup(gamma, alpha, c):
    return expected_tokens(gamma, alpha) / (1.0 + c * gamma)

c = 0.08
print(f"Relative draft cost c = {c}")
for name, alpha in [("hard", 0.45), ("medium", 0.70), ("easy", 0.90)]:
    scores = [speedup(g, alpha, c) for g in range(1, 13)]
    best_g = int(np.argmax(scores)) + 1
    print(
        f"{name:6s} (alpha={alpha:.2f}): "
        f"g=2->{speedup(2, alpha, c):.3f}x, g=4->{speedup(4, alpha, c):.3f}x, "
        f"g=8->{speedup(8, alpha, c):.3f}x, opt g*={best_g}->{scores[best_g - 1]:.3f}x "
        f"(E[acc]={expected_tokens(best_g, alpha):.3f})"
    )

rng = np.random.default_rng(0)
alpha_trace = np.array([0.45] * 100 + [0.70] * 100 + [0.90] * 100)

def simulate(mode, fixed_g=4):
    total_tokens, total_cost, alpha_hat, chosen = 0, 0.0, 0.70, []
    for alpha in alpha_trace:
        if mode == "fixed":
            g = fixed_g
        elif mode == "oracle":
            g = int(np.argmax([speedup(k, alpha, c) for k in range(1, 13)])) + 1
        else:
            g = int(np.argmax([speedup(k, alpha_hat, c) for k in range(1, 13)])) + 1
        chosen.append(g)
        draws = rng.random(g) < alpha
        acc = g if np.all(draws) else int(np.argmax(~draws))
        total_tokens += acc + 1
        total_cost += 1.0 + c * g
        attempted = min(acc + 1, g)
        alpha_hat = 0.85 * alpha_hat + 0.15 * (acc / attempted)
    return total_tokens, total_cost, total_tokens / total_cost, float(np.mean(chosen))

for label, mode, fg in [
    ("fixed g=2", "fixed", 2),
    ("fixed g=4", "fixed", 4),
    ("fixed g=8", "fixed", 8),
    ("ema adaptive", "ema", None),
    ("oracle adaptive", "oracle", None),
]:
    toks, cost, sp, mg = simulate(mode, fg if fg is not None else 4)
    print(f"{label:16s}: tokens={toks:4d}, cost={cost:6.2f}, speedup={sp:.3f}x, mean_g={mg:.2f}")
```

## Implementation, benchmarks, and reproducibility

Fair comparisons keep the draft model, target model, sampling temperature, and prompt mix fixed across static and adaptive policies. Report **wall-clock tokens per second**, **mean accepted tokens per verification pass**, **controller overhead**, and **tail latency (p99)** across at least three batch sizes. Confirm output distributions match the target baseline so speedups never come from silent quality drift.

## Where this shows up in LLMs

Production serving engines use speculative decoding to cut per-token latency on interactive chat and code completion, where long predictable stretches mix with sudden reasoning jumps. Adapting draft length to both acceptance rate and batch congestion matters most under live multi-tenant traffic, where a static $\gamma$ tuned for batch size 1 can slow down busy queues.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does a long fixed draft length hurt speedup when acceptance probability alpha is low?",
      "options": [
        "It changes the target model weights permanently",
        "It spends extra sequential draft steps on tokens that are rejected early, raising round cost 1 + c*gamma without adding accepted tokens",
        "It prevents the target model from using causal masking",
        "It forces every output token to be identical"
      ],
      "answer": 1,
      "explain": "At low alpha, the expected accepted span saturates quickly while draft cost 1 + c*gamma keeps growing linearly with gamma. That pulls the ratio down toward or below 1.0x."
    },
    {
      "q": "In the worked example with c = 0.08, which fixed draft length performed best on the hard regime (alpha = 0.45)?",
      "options": [
        "gamma = 11",
        "gamma = 8",
        "gamma = 4",
        "gamma = 2"
      ],
      "answer": 3,
      "explain": "At alpha = 0.45, gamma = 2 reaches 1.425x, beating gamma = 4 (1.352x) and gamma = 8 (1.108x). Longer drafts waste cost on rejected proposals."
    },
    {
      "q": "How did the EMA adaptive controller compare against fixed gamma = 8 on the 300-round mixed trace?",
      "options": [
        "It achieved a higher speedup (2.494x vs 2.360x) with a much shorter average draft length (3.89 vs 8.00)",
        "It ran slower because it drafted 8 tokens every round",
        "It matched the oracle speedup exactly at 2.764x",
        "It produced fewer tokens than fixed gamma = 2"
      ],
      "answer": 0,
      "explain": "By shrinking gamma on the hard segment and growing it on the easy segment, EMA adaptive beat fixed gamma = 8 in speedup while averaging only 3.89 drafted tokens per round."
    },
    {
      "q": "Which assumption in the speedup formula breaks down first when serving batch sizes grow very large?",
      "options": [
        "That gamma must be a positive integer",
        "That draft tokens are sampled from a vocabulary",
        "That target verification cost stays constant as gamma increases",
        "That alpha lies between 0 and 1"
      ],
      "answer": 2,
      "explain": "At small batches decoding is memory-bandwidth-bound so extra verification tokens are nearly free. At large batches the GPU becomes compute-bound, and verifying more tokens lengthens the target pass."
    }
  ]
}
```
