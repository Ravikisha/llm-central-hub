---
title: "Adaptive optimisers and stochastic gradients"
summary: "Mini-batch gradients trade exactness for speed and introduce noise whose variance shrinks inversely with batch size, setting up adaptive step scaling."
---

Modern datasets hold millions or billions of examples, so computing the exact gradient over the entire dataset before taking a single step is far too slow. Sampling a small random batch gives a fast, unbiased estimate at the cost of noise. This lesson analyses full-batch, stochastic and mini-batch gradient descent and how gradient variance scales with batch size; [AdaGrad and RMSProp](/courses/math/adagrad-and-rmsprop) builds on this by rescaling each parameter using its history of squared gradients, leading directly to [Adam and AdamW](/courses/math/adam-and-adamw-derivation).

Drag left and right in the sketch below to change the mini-batch size $B$ from $1$ to $32$. Each orange dot is the average gradient of one random batch sampled with replacement from the dataset $[-1, -2, \dots, -8]$, whose true mean gradient is $-4.5$ (teal dashed line). The cobalt curves trace $-4.5 \pm \sigma / \sqrt{B}$, showing how quadrupling $B$ halves the spread. Click "Resample" at top right to draw fresh batches.

```p5
// @title Mini-batch gradient noise vs batch size
// @height 340
// @caption Drag left and right to vary batch size B from 1 to 32. Click "Resample" for fresh batches.
function sketch(p, size) {
  var B = 4;
  var nSamples = 40;
  var maxB = 32;
  var grads = [-1, -2, -3, -4, -5, -6, -7, -8];
  var trueMean = -4.5;
  var sigma = Math.sqrt(5.25);
  var picks = [];
  var seed = 23;
  function nextRand() {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  }
  function resample(s) {
    seed = s;
    picks = [];
    for (var i = 0; i < nSamples; i++) {
      var row = [];
      for (var j = 0; j < maxB; j++) {
        row.push(grads[Math.floor(nextRand() * grads.length)]);
      }
      picks.push(row);
    }
  }
  resample(23);
  function inside() {
    return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height;
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () {
    if (!inside()) return;
    if (p.mouseX >= p.width - 110 && p.mouseY <= 38) {
      resample(Math.floor(Math.random() * 100000) + 1);
      return;
    }
    B = Math.round(p.constrain(p.map(p.mouseX, 52, p.width - 24, 1, maxB), 1, maxB));
  };
  p.mouseDragged = function () {
    if (!inside()) return;
    B = Math.round(p.constrain(p.map(p.mouseX, 52, p.width - 24, 1, maxB), 1, maxB));
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 52, R = p.width - 24, Top = 48, Bot = p.height - 42;
    var yMin = -8.5, yMax = -0.5;
    function X(b) { return L + ((b - 1) / (maxB - 1)) * (R - L); }
    function Y(val) { return Bot - ((val - yMin) / (yMax - yMin)) * (Bot - Top); }

    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    for (var gy = -8; gy <= -1; gy += 2) p.line(L, Y(gy), R, Y(gy));
    p.stroke(20, 24, 31); p.line(L, Bot, R, Bot); p.line(L, Top, L, Bot);

    // True mean line (teal dashed) and +- sigma / sqrt(B) envelope (cobalt)
    p.stroke(14, 140, 122); p.strokeWeight(1.5);
    for (var sx = L; sx < R - 6; sx += 12) p.line(sx, Y(trueMean), Math.min(sx + 6, R), Y(trueMean));
    p.stroke(36, 70, 216); p.strokeWeight(2); p.noFill();
    p.beginShape();
    for (var b = 1; b <= maxB; b++) p.vertex(X(b), Y(trueMean + sigma / Math.sqrt(b)));
    p.endShape();
    p.beginShape();
    for (var b2 = 1; b2 <= maxB; b2++) p.vertex(X(b2), Y(trueMean - sigma / Math.sqrt(b2)));
    p.endShape();

    p.stroke(20, 24, 31, 30); p.strokeWeight(1.5); p.line(X(B), Top, X(B), Bot);

    var sum = 0, vals = [];
    for (var i = 0; i < nSamples; i++) {
      var acc = 0;
      for (var j = 0; j < B; j++) acc += picks[i][j];
      vals.push(acc / B); sum += acc / B;
    }
    var empMean = sum / nSamples, vSum = 0;
    for (var k = 0; k < nSamples; k++) vSum += (vals[k] - empMean) * (vals[k] - empMean);
    var empStd = Math.sqrt(vSum / nSamples);

    p.noStroke(); p.fill(255, 79, 31);
    for (var q = 0; q < nSamples; q++) {
      p.circle(p.constrain(X(B) + ((q % 5) - 2) * 3, L + 4, R - 4), Y(p.constrain(vals[q], yMin, yMax)), 6);
    }

    p.stroke(20, 24, 31, 30); p.fill(250, 250, 251);
    p.rect(p.width - 106, 8, 86, 24, 4);
    p.noStroke(); p.fill(20, 24, 31); p.textSize(13);
    p.textAlign(p.CENTER, p.CENTER); p.text("Resample", p.width - 63, 20);
    p.textAlign(p.LEFT, p.TOP);
    p.text("B = " + B + "   theo std = " + (sigma / Math.sqrt(B)).toFixed(2) + "   emp std = " + empStd.toFixed(2), L, 12);
    p.fill(110, 118, 129); p.textAlign(p.RIGHT, p.CENTER);
    for (var yl = -8; yl <= -1; yl += 2) p.text(yl, L - 8, Y(yl));
    p.textAlign(p.CENTER, p.TOP);
    for (var tx = 1; tx <= maxB; tx += 7) p.text(tx, X(tx), Bot + 6);
    p.text("batch size B (cobalt: +-sigma/sqrt(B), teal: true mean -4.5)", (L + R) / 2, Bot + 23);
  };
}
```

## Batch, mini-batch and stochastic gradient descent

Most training objectives are an average loss over $N$ examples:

$$
L(\mathbf{w}) = \frac{1}{N} \sum_{i=1}^{N} \ell_i(\mathbf{w}).
$$

Here $\mathbf{w}$ is the parameter vector and $\ell_i(\mathbf{w})$ is the loss on example $i$. Three variants differ only in how many examples enter each update:

- **Full-batch gradient descent** computes $\nabla L(\mathbf{w}_t) = \frac{1}{N} \sum_{i=1}^N \nabla \ell_i(\mathbf{w}_t)$. It has zero sampling noise, but each step costs $O(N)$ work.
- **Stochastic gradient descent (SGD)** (Robbins and Monro, "A Stochastic Approximation Method", 1951) draws one random example $i_t$ and steps with $\mathbf{g}_t = \nabla \ell_{i_t}(\mathbf{w}_t)$. Each step costs $O(1)$ work, but gradients fluctuate sharply from example to example.
- **Mini-batch SGD** draws a random batch $\mathcal{B}_t$ of size $B$ ($1 \le B \le N$) and averages its gradients:

$$
\mathbf{g}_t = \frac{1}{B} \sum_{i \in \mathcal{B}_t} \nabla \ell_i(\mathbf{w}_t).
$$

Mini-batch SGD sits between the two extremes: $B = 1$ recovers pure SGD and $B = N$ recovers full-batch descent. In practice, mini-batches also keep parallel matrix hardware busy instead of running one tiny example at a time.

## Gradient noise and variance scaling

Write the mini-batch error as $\boldsymbol{\xi}_t = \mathbf{g}_t - \nabla L(\mathbf{w}_t)$. Suppose the $B$ examples in $\mathcal{B}_t$ are sampled independently and uniformly with replacement from the dataset, and each per-example gradient has finite variance around the mean:

$$
\sigma^2 = \mathbb{E}\!\left[\big\|\nabla \ell_i(\mathbf{w}_t) - \nabla L(\mathbf{w}_t)\big\|_2^2 \;\middle|\; \mathbf{w}_t\right].
$$

Because independent errors add variances while averaging divides by $B^2$, the mini-batch gradient is unbiased with variance shrinking inversely with $B$:

$$
\mathbb{E}[\mathbf{g}_t \mid \mathbf{w}_t] = \nabla L(\mathbf{w}_t), \qquad \mathbb{E}\!\left[\|\mathbf{g}_t - \nabla L(\mathbf{w}_t)\|_2^2 \;\middle|\; \mathbf{w}_t\right] = \frac{\sigma^2}{B}.
$$

(When sampling without replacement from a finite dataset of size $N$, an extra factor $(N - B)/(N - 1)$ multiplies the variance.)

Quadrupling the batch size cuts the variance by four and halves the standard deviation $\sigma / \sqrt{B}$. With a fixed step size $\eta$ on a strongly convex smooth loss, noise keeps mini-batch SGD bouncing inside a ball around the minimum instead of settling exactly on it. Shrinking the step size over time removes that noise floor; see [Learning rate schedules](/courses/math/learning-rate-schedules).

## The worked example

An illustrative experiment verifies both variance scaling and the steady-state noise ball.

**Noise scaling.** Consider estimating the mean of $N = 8$ targets $[1, 2, 3, 4, 5, 6, 7, 8]$ under squared loss $L(w) = \frac{1}{N} \sum_{i=1}^N \frac{1}{2}(w - y_i)^2$. The true mean is $w^* = 4.5$. At $w = 0$, the exact full-batch gradient is $-4.5$, and the population variance of the per-example gradients $-y_i$ is $\sigma^2 = 5.2500$ ($\sigma = 2.2913$). Drawing $20{,}000$ mini-batches with replacement gives:

| Batch size $B$ | Empirical mean | Empirical variance | Theoretical $\sigma^2 / B$ | Empirical std |
|---|---|---|---|---|
| 1 | -4.4939 | 5.2579 | 5.2500 | 2.2930 |
| 4 | -4.4968 | 1.3072 | 1.3125 | 1.1433 |
| 16 | -4.5033 | 0.3306 | 0.3281 | 0.5749 |

Running $1{,}000$ independent trajectories for $200$ steps at fixed $\eta = 0.1$ demonstrates the noise ball around $w^* = 4.5$. For this 1D quadratic, the exact steady-state variance is $\frac{\eta}{2 - \eta} \frac{\sigma^2}{B} = \frac{0.1}{1.9} \frac{5.25}{B}$: $0.2763$, $0.0691$ and $0.0173$ for $B = 1, 4, 16$. The simulated mean squared errors land at $0.2698$, $0.0693$ and $0.0180$, dropping roughly fourfold each time $B$ quadruples.

## Try it in Python

This reproduces the noise-scaling table and the steady-state noise ball.

```python
import numpy as np

rng = np.random.default_rng(0)
targets = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
per_sample_grads = 0.0 - targets
true_grad = float(per_sample_grads.mean())
sigma_sq = float(np.var(per_sample_grads, ddof=0))
print("=== Mini-batch gradient noise (w = 0, N = 8) ===")
print(f"true_grad = {true_grad:.4f}, sigma_sq = {sigma_sq:.4f}, sigma = {np.sqrt(sigma_sq):.4f}")

trials = 20000
for B in [1, 4, 16]:
    idx = rng.integers(0, len(targets), size=(trials, B))
    batch_grads = per_sample_grads[idx].mean(axis=1)
    print(
        f"  B = {B:2d}: emp_mean = {batch_grads.mean():.4f}, "
        f"emp_var = {batch_grads.var(ddof=0):.4f}, "
        f"theo_var = {sigma_sq / B:.4f}, emp_std = {batch_grads.std(ddof=0):.4f}"
    )

print("\n=== Noise ball (200 steps, lr=0.1, 1000 runs) ===")
for B in [1, 4, 16]:
    ws = np.zeros(1000)
    for _ in range(200):
        idx = rng.integers(0, len(targets), size=(1000, B))
        ws = ws - 0.1 * (ws[:, None] - targets[idx]).mean(axis=1)
    mse = float(np.mean((ws - 4.5) ** 2))
    theo_mse = (0.1 / (2.0 - 0.1)) * (sigma_sq / B)
    print(f"  B = {B:2d}: mean_w = {ws.mean():.4f}, mean_sq_error = {mse:.4f}, theo_mse = {theo_mse:.4f}")
```

## Where this shows up in LLMs

Pretraining language models runs mini-batch updates over huge token batches, often built with gradient accumulation across micro-batches when a full batch does not fit in GPU memory. Larger effective batch sizes lower gradient variance and permit larger learning rates before instability sets in. Next, [AdaGrad and RMSProp](/courses/math/adagrad-and-rmsprop) shows how adaptive per-parameter scaling handles coordinates with wildly different gradient sizes.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Under i.i.d. sampling with replacement, how does increasing the mini-batch size from B = 4 to B = 16 affect gradient noise?",
      "options": [
        "It halves the variance and quarters the standard deviation",
        "It leaves the variance unchanged",
        "It divides the variance by 4 and halves the standard deviation",
        "It eliminates all gradient noise completely"
      ],
      "answer": 2,
      "explain": "Variance equals sigma^2 / B, so quadrupling B divides variance by 4 (from 1.3125 to 0.3281 in the worked example) and halves the standard deviation (from about 1.14 to 0.57)."
    },
    {
      "q": "When sampling a mini-batch of size B = N without replacement from a finite dataset of size N, what happens to the gradient variance?",
      "options": [
        "It drops to 0 because the finite-population factor (N - B)/(N - 1) equals 0",
        "It equals sigma^2 / N",
        "It doubles relative to sampling with replacement",
        "It stays at sigma^2"
      ],
      "answer": 0,
      "explain": "At B = N without replacement, every example is included exactly once, so the mini-batch gradient equals the exact full-batch gradient and has zero sampling variance."
    },
    {
      "q": "In the noise-ball experiment with fixed step size eta = 0.1, why does mini-batch SGD not settle strictly on w* = 4.5?",
      "options": [
        "Because the true gradient is non-zero at w* = 4.5",
        "Because squared loss is non-convex",
        "Because batch size 16 is too large for 1D quadratics",
        "Because constant step sizes keep injecting variance scaled by eta / (2 - eta) * sigma^2 / B"
      ],
      "answer": 3,
      "explain": "Even at the minimum w*, individual examples have non-zero gradients that pull iterates away. Shrinking eta over time or increasing B reduces this noise ball."
    }
  ]
}
```
