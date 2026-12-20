---
title: "Speculative decoding math"
summary: "Deriving the exactness proof, total variation link and optimal draft length shows when speculative decoding speeds up inference and when extra guesses hurt."
---

Drafting more tokens per round sounds like free speed. In practice, every extra draft token carries two costs: the chance it gets accepted shrinks rapidly, and the draft model itself takes time to run. Understanding the exact math lets you prove the output distribution never changes and pick the draft length that actually maximizes throughput.

Drag across the canvas to change the per-token acceptance rate $\alpha$. Watch the speedup curve across draft lengths $k = 1$ to $8$ when each draft step costs 10 percent of a target pass ($c = 0.1$). Notice that the peak shifts right as the draft improves.

```p5
// @title Speedup by draft length k
// @height 340
// @caption Drag left and right to change the acceptance rate alpha from 0.2 to 0.95.
function sketch(p, size) {
  var alpha = 0.7;
  var c = 0.1;
  var maxK = 8;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateAlpha() {
    var f = p.constrain((p.mouseX - 48) / (p.width - 76), 0, 1);
    alpha = 0.2 + f * 0.75;
  }
  p.mousePressed = updateAlpha;
  p.mouseDragged = updateAlpha;
  function speedup(k) {
    var expected = (1 - Math.pow(alpha, k + 1)) / (1 - alpha);
    return expected / (1 + k * c);
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 54, R = p.width - 28, T = 52, B = p.height - 52;
    var yMax = 5.0;
    function X(k) { return L + ((k - 1) / (maxK - 1)) * (R - L); }
    function Y(s) { return B - (Math.min(s, yMax) / yMax) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 1; g <= 5; g++) { p.line(L, Y(g), R, Y(g)); }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    // Baseline 1x line
    p.stroke(110, 118, 129);
    p.strokeWeight(1.5);
    p.line(L, Y(1), R, Y(1));

    var bestK = 1, bestS = speedup(1);
    for (var k = 1; k <= maxK; k++) {
      var s = speedup(k);
      if (s > bestS) { bestS = s; bestK = k; }
    }

    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    for (k = 1; k < maxK; k++) {
      p.line(X(k), Y(speedup(k)), X(k + 1), Y(speedup(k + 1)));
    }
    for (k = 1; k <= maxK; k++) {
      var val = speedup(k);
      p.noStroke();
      if (k === bestK) {
        p.fill(255, 79, 31);
        p.circle(X(k), Y(val), 12);
      } else {
        p.fill(36, 70, 216);
        p.circle(X(k), Y(val), 7);
      }
      p.fill(110, 118, 129);
      p.textSize(13);
      p.textAlign(p.CENTER, p.TOP);
      p.text(k, X(k), B + 8);
    }

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 1; g <= 5; g++) { p.text(g + "x", L - 8, Y(g)); }
    p.textAlign(p.CENTER, p.TOP);
    p.text("draft length k (c = 0.1)", (L + R) / 2, B + 28);

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("alpha = " + alpha.toFixed(2) + "   best k = " + bestK + "   peak speedup = " + bestS.toFixed(2) + "x", L, 18);
  };
}
```

## Why the output distribution stays exact

Speculative decoding, formalized in Leviathan, Kalman and Matias, *Fast Inference from Transformers via Speculative Decoding* (2023), uses a draft distribution $q$ and a target distribution $p$. A proposed token $x$ is accepted with probability $\min(1, p(x)/q(x))$. If rejected, a replacement is drawn from the normalized positive part of $p - q$.

To see why the final emitted token has probability exactly $p(x)$, add the two ways token $x$ can appear:

$$
\Pr[\text{emit } x] = q(x)\min\!\left(1, \frac{p(x)}{q(x)}\right) + (1 - \alpha)\, r(x)
$$

Here $q(x)$ is the chance the draft proposed $x$, $\alpha$ is the overall acceptance probability, and $r(x) = \max(0, p(x) - q(x)) / (1 - \alpha)$ is the residual distribution. Notice that $q(x)\min(1, p(x)/q(x)) = \min(p(x), q(x))$. Also, the normalizing constant of the residual equals $1 - \alpha$:

$$
\sum_y \max(0, p(y) - q(y)) = 1 - \sum_y \min(p(y), q(y)) = 1 - \alpha
$$

Substituting both identities cancels $(1 - \alpha)$:

$$
\Pr[\text{emit } x] = \min(p(x), q(x)) + \max(0, p(x) - q(x)) = p(x)
$$

If $p(x) \ge q(x)$, this gives $q(x) + (p(x) - q(x)) = p(x)$. If $p(x) < q(x)$, it gives $p(x) + 0 = p(x)$. Every token matches $p$ identically.

## Acceptance rate and total variation

The overall acceptance probability $\alpha$ measures how closely $q$ overlaps $p$. It links directly to the **total variation distance** $\operatorname{TV}(p, q) = \frac{1}{2}\sum_x |p(x) - q(x)|$:

$$
\alpha = \sum_x \min(p(x), q(x)) = 1 - \operatorname{TV}(p, q)
$$

When $p$ and $q$ are identical, $\operatorname{TV}(p, q) = 0$ and $\alpha = 1$. Every draft token survives. When their supports do not overlap, $\alpha = 0$ and the draft helps not at all.

## Expected tokens and net speedup

With constant per-token acceptance rate $\alpha$ and draft length $k$, the round stops at the first rejection or emits $k + 1$ tokens (including the bonus token from $p$). The expected count forms a truncated geometric sum:

$$
E[N] = \sum_{i=0}^{k} \alpha^i = \frac{1 - \alpha^{k+1}}{1 - \alpha}
$$

If running one draft step takes time $c$ relative to one target verification pass (and the target pass checks all $k + 1$ positions in time 1), one round costs $1 + k c$ target-pass equivalents. Net speedup is:

$$
S(k) = \frac{1 - \alpha^{k+1}}{(1 - \alpha)(1 + k c)}
$$

Here $k$ is the draft length and $c$ is the draft-to-target cost ratio. Because the numerator flattens toward $1/(1 - \alpha)$ while the denominator grows linearly with $k$, speedup always peaks at a finite $k$ and then falls.

## The worked example

Take a three-token vocabulary (`a`, `b`, `c`) with illustrative distributions $p = (0.50, 0.30, 0.20)$ and $q = (0.25, 0.60, 0.15)$.

- **Per-token acceptance chances:** $\min(1, 0.50/0.25) = 1.0$ for `a`, $\min(1, 0.30/0.60) = 0.5$ for `b`, and $\min(1, 0.20/0.15) = 1.0$ for `c`.
- **Overall $\alpha$ and TV:** $\min(p, q) = (0.25, 0.30, 0.15)$, summing to $\alpha = 0.70$. Total variation is $\frac{1}{2}(0.25 + 0.30 + 0.05) = 0.30$, confirming $1 - 0.30 = 0.70$.
- **Residual distribution:** $\max(0, p - q) = (0.25, 0.00, 0.05)$, summing to $0.30$. Dividing by $0.30$ gives $r = (5/6, 0, 1/6) \approx (0.833, 0, 0.167)$.
- **Exactness check:** for `a`, $0.25 \times 1.0 + 0.30 \times (5/6) = 0.50$; for `b`, $0.60 \times 0.5 + 0 = 0.30$; for `c`, $0.15 \times 1.0 + 0.30 \times (1/6) = 0.20$.

Now compute net speedup across $k$ for $\alpha = 0.70$ and draft cost ratio $c = 0.1$:

| Draft length $k$ | Expected tokens $E[N]$ | Round cost $1 + 0.1 k$ | Net speedup $S(k)$ |
|---|---|---|---|
| 1 | 1.700 | 1.1 | 1.545 |
| 2 | 2.190 | 1.2 | 1.825 |
| 3 | 2.533 | 1.3 | 1.948 |
| 4 | 2.773 | 1.4 | 1.981 |
| 5 | 2.941 | 1.5 | 1.961 |
| 6 | 3.059 | 1.6 | 1.912 |

Speedup peaks at $k = 4$ with 1.981x. Going from $k = 4$ to $k = 5$ only adds 0.168 expected tokens while adding 0.10 to round cost, pulling net speedup down to 1.961x.

## Code

The code reproduces the exact probabilities, the speedup table and a seeded Monte Carlo simulation of 20,000 rounds. Because random draws fluctuate slightly around the exact math, compare the printed simulation frequencies with the analytical values above.

```python
import numpy as np

vocab = ["a", "b", "c"]
p = np.array([0.50, 0.30, 0.20])
q = np.array([0.25, 0.60, 0.15])

accept_prob = np.minimum(1.0, p / q)
alpha = float(np.minimum(p, q).sum())
tv = float(0.5 * np.abs(p - q).sum())
resid = np.maximum(0.0, p - q) / (1.0 - alpha)

print("per-token accept chance:", [round(float(x), 3) for x in accept_prob])
print("alpha:", round(alpha, 3), "TV:", round(tv, 3), "1 - TV:", round(1 - tv, 3))
print("residual:", [round(float(x), 3) for x in resid])

emitted_exact = q * accept_prob + (1.0 - alpha) * resid
print("exact emitted probs:", [round(float(x), 3) for x in emitted_exact])

c = 0.1
print("\nk | E[N]  | cost | speedup")
for k in range(1, 7):
    en = (1.0 - alpha ** (k + 1)) / (1.0 - alpha)
    cost = 1.0 + k * c
    print(f"{k} | {en:.3f} | {cost:.1f}  | {en / cost:.3f}")

# Seeded simulation verifying first-token distribution and E[N] at k = 4
rng = np.random.default_rng(0)
k_sim, trials = 4, 20000
counts = np.zeros(3)
total_tokens = 0
for _ in range(trials):
    emitted = []
    for x in rng.choice(3, size=k_sim, p=q):
        if rng.random() < accept_prob[x]:
            emitted.append(x)
        else:
            emitted.append(int(rng.choice(3, p=resid)))
            break
    else:
        emitted.append(int(rng.choice(3, p=p)))
    total_tokens += len(emitted)
    counts[emitted[0]] += 1

print("\nsimulated first-token freqs (k=4):", [round(float(x), 3) for x in counts / trials])
print("simulated E[N] (k=4):", round(total_tokens / trials, 3))
```

## Where this shows up in LLMs

Serving engines pick draft lengths dynamically using rolling estimates of $\alpha$ and the measured latency ratio $c$. Under high batch sizes, the target verification pass can become compute-bound instead of memory-bound, raising $c$ and shrinking the optimal $k$ down to 1 or 0. That is why speculative decoding delivers its largest gains on low-batch, latency-sensitive decoding.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "If the target distribution is p = (0.50, 0.30, 0.20) and the draft is q = (0.25, 0.60, 0.15), what is the total variation distance TV(p, q)?",
      "options": ["0.15", "0.30", "0.60", "0.70"],
      "answer": 1,
      "explain": "TV is half the sum of absolute differences: 0.5 times (0.25 + 0.30 + 0.05) = 0.30. The value 0.70 is alpha = 1 - TV, and 0.60 omits the factor of one half."
    },
    {
      "q": "In the worked example with alpha = 0.70 and c = 0.1, which draft length k gives the highest net speedup?",
      "options": ["k = 2", "k = 3", "k = 4", "k = 6"],
      "answer": 2,
      "explain": "At k = 4, net speedup peaks at 1.981x. At k = 5 and k = 6, the extra drafting cost grows faster than the expected tokens, so speedup declines."
    },
    {
      "q": "What happens to the acceptance probability alpha when the draft distribution matches the target distribution identically?",
      "options": ["It equals 0", "It equals 0.5", "It equals 1", "It depends on the draft cost c"],
      "answer": 2,
      "explain": "When p equals q, the total variation distance is 0, so alpha = 1 - TV = 1 and every drafted token is accepted."
    },
    {
      "q": "Why does raising the batch size often reduce the benefit of speculative decoding?",
      "options": [
        "Batching makes the target pass heavier, increasing the relative cost of verifying extra tokens",
        "Batching changes the residual formula to favour the draft model",
        "Large batches prevent random sampling",
        "Speculative decoding violates the exactness proof when batch size exceeds 1"
      ],
      "answer": 0,
      "explain": "Speculative decoding relies on spare compute during memory-bound target passes. Large batches use that compute already, so verifying k extra positions per request becomes expensive."
    }
  ]
}
```
