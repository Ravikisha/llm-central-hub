---
title: "Monte Carlo and importance sampling"
summary: "Monte Carlo estimates expectations by random sampling, and importance sampling cuts variance on rare events by sampling from a better proposal and reweighting."
---

Suppose you want to compute the probability that a standard normal draw lands at or above $3$. With a naive simulation, roughly 999 out of every 1,000 samples fall below $3$, so you waste almost all your compute collecting zeros. Importance sampling fixes that waste by drawing from a shifted distribution that visits the rare region often, then reweighting each draw so the average stays unbiased.

Drag left and right in the sketch below to shift the mean $\mu_q$ of the orange proposal curve $q(x)$ while estimating $P(X \ge 3)$ under the blue target curve $p(x) = \mathcal{N}(0, 1)$. The teal region is the rare tail $x \ge 3$. Watch the theoretical standard error drop dramatically when the proposal centers near the tail, and rise again if you push it too far past $3$.

```p5
// @title Proposal shift in importance sampling
// @height 340
// @caption Drag left and right to shift the orange proposal mean. Watch how standard error shrinks near the tail and grows if you shift too far.
function sketch(p, size) {
  var muQ = 3.0;
  var xMin = -3, xMax = 6.5;
  var nSamp = 1000;
  var trueP = 0.00135;
  function gauss(x, m) {
    return Math.exp(-0.5 * (x - m) * (x - m)) / Math.sqrt(2 * Math.PI);
  }
  function isSE(m) {
    // Numerical integral of I(x>=3) * p(x)^2 / q(x) from 3 to 9
    var a = 3.0, b = 9.0, steps = 240, dx = (b - a) / steps, s = 0;
    for (var i = 0; i <= steps; i++) {
      var x = a + i * dx;
      var w = (i === 0 || i === steps) ? 0.5 : 1;
      var px = gauss(x, 0);
      var qx = Math.max(gauss(x, m), 1e-18);
      s += w * (px * px / qx);
    }
    var m2 = s * dx;
    var variance = Math.max(0, m2 - trueP * trueP);
    return Math.sqrt(variance / nSamp);
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { update(); };
  p.mouseDragged = function () { update(); };
  function update() {
    muQ = p.constrain(p.map(p.mouseX, 40, p.width - 20, 0.0, 5.0), 0.0, 5.0);
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 40, R = p.width - 20, T = 36, B = p.height - 46;
    function X(x) { return L + ((x - xMin) / (xMax - xMin)) * (R - L); }
    function Y(d) { return B - (d / 0.45) * (B - T); }

    p.noStroke();
    p.fill(14, 140, 122, 90);
    p.beginShape();
    p.vertex(X(3), B);
    for (var k = 0; k <= 60; k++) {
      var xt = 3 + (xMax - 3) * (k / 60);
      p.vertex(X(xt), Y(gauss(xt, 0)));
    }
    p.vertex(X(xMax), B);
    p.endShape(p.CLOSE);

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(L, B, R, B);
    p.stroke(14, 140, 122, 180);
    p.strokeWeight(1.5);
    p.line(X(3), B, X(3), T);

    p.noFill();
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.beginShape();
    for (var i = 0; i <= 160; i++) {
      var xi = xMin + (xMax - xMin) * (i / 160);
      p.vertex(X(xi), Y(gauss(xi, 0)));
    }
    p.endShape();

    p.stroke(255, 79, 31);
    p.strokeWeight(2.5);
    p.beginShape();
    for (var j = 0; j <= 160; j++) {
      var xj = xMin + (xMax - xMin) * (j / 160);
      p.vertex(X(xj), Y(gauss(xj, muQ)));
    }
    p.endShape();

    var se = isSE(muQ);
    var naiveSE = Math.sqrt(trueP * (1 - trueP) / nSamp);
    p.noStroke();
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(36, 70, 216);
    p.text("Target p = N(0, 1)", L + 6, 12);
    p.fill(255, 79, 31);
    p.text("Proposal q = N(" + muQ.toFixed(2) + ", 1)", L + 6, 30);
    p.fill(20, 24, 31);
    p.text("Expected SE (n=1000): " + se.toExponential(2) + "   (naive: " + naiveSE.toExponential(2) + ")", L + 6, 48);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (var tick = -2; tick <= 6; tick += 2) { p.text(tick, X(tick), B + 6); }
    p.text("value x (rare event region is x >= 3 in teal)", (L + R) / 2, B + 26);
  };
}
```

## The idea

Many expectations in machine learning cannot be solved in closed form. **Monte Carlo estimation** replaces the integral with an average over $n$ independent random samples drawn from the target distribution $p$. By the law of large numbers, the average converges to the true expectation, and its standard error shrinks like $1/\sqrt{n}$. Cutting the error by a factor of 10 therefore costs 100 times as many samples.

Naive Monte Carlo struggles in two situations: when you cannot sample from $p$ directly, or when the event you care about is very rare under $p$. **Importance sampling** solves both by introducing a **proposal distribution** $q$. You draw samples from $q$ instead, and multiply each sample's value by the **importance weight** $w(x) = p(x)/q(x)$. Samples that $q$ produces too often get shrunk down; samples that $q$ produces too rarely get boosted up.

The catch is choosing $q$ carefully. If $q$ puts almost no density in a region where $p(x) f(x)$ is large, a single rare draw can receive a massive weight and dominate the entire average. A common diagnostic is the **effective sample size (ESS)**, which measures how many unweighted draws a weighted sample is worth when estimating properties of $p$ overall.

## The formulas

The plain **Monte Carlo estimator** for an expectation under $p$ draws $x_1, \dots, x_n \sim p$ and averages:

$$
\mathbb{E}_{x \sim p}[f(x)] \approx \frac{1}{n} \sum_{i=1}^{n} f(x_i)
$$

Here $f(x)$ is the function being averaged (such as an indicator equal to $1$ inside an event and $0$ outside), and $n$ is the number of draws.

Multiplying and dividing inside the expectation by a proposal density $q(x)$ that is positive wherever $p(x) f(x) \ne 0$ gives **importance sampling**:

$$
\mathbb{E}_{x \sim p}[f(x)] = \mathbb{E}_{x \sim q}\!\left[f(x)\,\frac{p(x)}{q(x)}\right] \approx \frac{1}{n} \sum_{i=1}^{n} w(x_i)\, f(x_i), \qquad w(x) = \frac{p(x)}{q(x)}
$$

Here $w(x_i)$ is the importance weight of sample $x_i$, which corrects for drawing from $q$ rather than $p$.

The **effective sample size** of the weights is:

$$
\mathrm{ESS} = \frac{\left(\sum_{i=1}^{n} w(x_i)\right)^2}{\sum_{i=1}^{n} w(x_i)^2}
$$

When every weight is equal, $\mathrm{ESS} = n$. When one giant weight dominates, $\mathrm{ESS}$ collapses toward $1$.

## The worked example

Estimate $P(X \ge 3)$ for $X \sim \mathcal{N}(0, 1)$. The exact value is $0.00135$. Choose the shifted proposal $q = \mathcal{N}(3, 1)$. Because the two normalizers cancel, the importance weight simplifies to:

$$
w(x) = \frac{e^{-x^2/2}}{e^{-(x-3)^2/2}} = e^{-3x + 4.5}
$$

Look at three sample draws from $q$:

| Draw $x$ | Hit ($x \ge 3$) | Weight $w(x)$ | Contribution $w(x) \cdot \text{hit}$ |
|---|---|---|---|
| $2.8$ | $0$ | $0.0202$ | $0.0$ |
| $3.1$ | $1$ | $0.0082$ | $0.0082$ |
| $3.5$ | $1$ | $0.0025$ | $0.0025$ |

Just those three draws average to $0.00357$. Now scale up to $n = 1000$ draws in Python:

- **Naive Monte Carlo** ($x_i \sim \mathcal{N}(0, 1)$): only $1$ of the $1000$ draws clears $3$, giving an estimate of $0.001$ with a standard error of $0.001$. The error is as large as the estimate itself.
- **Importance sampling** ($x_i \sim \mathcal{N}(3, 1)$): $500$ of the $1000$ draws land in the tail, giving an estimate of $0.00124$ with a standard error of $0.000071$ (written `7.1e-05`). That is a $14.1\times$ reduction in standard error with the exact same sample budget.

Notice one subtle diagnostic: the global ESS of the raw weights $w(x)$ is only $12.6$ out of $1000$. That happens because $q = \mathcal{N}(3, 1)$ intentionally avoids the center of $p = \mathcal{N}(0, 1)$. For the specific tail event $x \ge 3$, it is remarkably accurate; for estimating the whole mean of $p$, a shifted proposal like this would be poor.

## Code

This script checks the three hand-computed draws and runs the $n = 1000$ comparison.

```python
import math
import numpy as np

threshold = 3.0
true_p = 0.5 * math.erfc(threshold / math.sqrt(2))
print("True P(X >= 3):", round(true_p, 6))

vals = []
for x in (2.8, 3.1, 3.5):
    hit = 1.0 if x >= threshold else 0.0
    w = math.exp(-threshold * x + 0.5 * threshold ** 2)
    vals.append(hit * w)
    print(f"x={x}: hit={int(hit)}, w={round(w, 4)}, contrib={round(hit * w, 4)}")
print("3-sample average:", round(sum(vals) / len(vals), 5))

rng = np.random.default_rng(0)
n = 1000

x_naive = rng.normal(0.0, 1.0, size=n)
hits_naive = (x_naive >= threshold).astype(float)
est_naive = hits_naive.mean()
se_naive = hits_naive.std(ddof=1) / math.sqrt(n)

mu_q = 3.0
x_is = rng.normal(mu_q, 1.0, size=n)
w_is = np.exp(-mu_q * x_is + 0.5 * mu_q ** 2)
contrib = (x_is >= threshold) * w_is
est_is = contrib.mean()
se_is = contrib.std(ddof=1) / math.sqrt(n)

ess = (w_is.sum() ** 2) / np.sum(w_is ** 2)

print("Naive MC:", round(float(est_naive), 6), "hits:", int(hits_naive.sum()),
      "SE:", round(float(se_naive), 6))
print("IS:", round(float(est_is), 6), "hits:", int((x_is >= threshold).sum()),
      "SE:", round(float(se_is), 6))
print("ESS:", round(float(ess), 1), "of", n)
print("SE reduction:", round(float(se_naive / se_is), 1), "x")
```

## Where this shows up in LLMs

Reinforcement learning fine-tuning for LLMs uses importance sampling at every update step. Algorithms such as PPO and GRPO generate completions from an older policy $\pi_{\text{old}}$ and evaluate an updated policy $\pi_{\theta}$ using the importance ratio $\pi_{\theta}(y \mid x) / \pi_{\text{old}}(y \mid x)$, clipping extreme ratios to prevent high-variance updates when the two policies drift apart. Researchers also use Monte Carlo sampling whenever exact sums over all token sequences are intractable, such as estimating expected rewards or sequence-level calibration scores.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why do we multiply each sample by w(x) = p(x) / q(x) in importance sampling?",
      "options": [
        "To keep the estimator unbiased after sampling from q instead of p",
        "To turn the proposal distribution into a Gaussian",
        "To make every sample fall above zero",
        "To reduce the number of samples needed to compute the logarithm"
      ],
      "answer": 0,
      "explain": "Reweighting compensates for how much more or less likely q is to draw x compared with p, so the expectation under q equals the expectation under p."
    },
    {
      "q": "In the worked example with q = N(3, 1), what is the importance weight contribution of the draw x = 3.1?",
      "options": [
        "0.0",
        "0.0025",
        "0.0082",
        "0.0202"
      ],
      "answer": 2,
      "explain": "At x = 3.1, the indicator is 1 and w(3.1) = exp(-3*3.1 + 4.5) = 0.0082. Although x = 2.8 has a larger weight (0.0202), it misses the tail so its contribution is 0."
    },
    {
      "q": "What happens when the proposal q puts nearly zero probability in a region where p(x) f(x) is large?",
      "options": [
        "The effective sample size reaches n",
        "The weights become huge on rare draws, causing high variance",
        "The estimator becomes biased upward by exactly 50%",
        "The algorithm automatically switches to naive Monte Carlo"
      ],
      "answer": 1,
      "explain": "Dividing by a tiny q(x) produces massive importance weights that spike the variance whenever a sample finally lands in that region."
    },
    {
      "q": "Why does PPO clip the importance ratio pi_new / pi_old during LLM fine-tuning?",
      "options": [
        "To make the reward function differentiable",
        "To remove the need for a tokenizer",
        "To ensure all tokens get equal probability",
        "To avoid unstable, high-variance updates when the new policy drifts away from the sampling policy"
      ],
      "answer": 3,
      "explain": "When the new policy diverges from the old policy that generated the rollouts, the importance ratio plays the role of w(x) and can blow up variance. Clipping bounds its effect."
    }
  ]
}
```
