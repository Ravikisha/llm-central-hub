---
title: "Law of large numbers and central limit theorem"
summary: "Sample averages converge to the true mean and turn bell-shaped when variance is finite, unless heavy tails break those guarantees."
---

Evaluate a model on ten prompts and its average score jumps wildly. Evaluate it on ten thousand prompts and the average settles down. Two classical theorems explain why averages stabilise, how fast their error shrinks, and what shape the remaining error takes. Just as important, heavy-tailed data can break both guarantees.

Drag left and right in the sketch below to change the sample size $n$ from $1$ to $40$, and click the top-right buttons to switch between uniform draws on $[-1, 1]$ and standard Cauchy draws. For uniform draws, the cobalt histogram of 400 sample means narrows around zero and hugs the teal Gaussian curve predicted by the central limit theorem. Switch to Cauchy and watch the histogram refuse to shrink, no matter how large $n$ becomes.

```p5
// @title Sample means and heavy tails
// @height 340
// @caption Drag left and right to change sample size n. Click Uniform or Cauchy to compare finite variance against heavy tails.
function sketch(p, size) {
  var n = 8, mode = 0, maxN = 40, trials = 400, seed = 17;
  var uniData = [], cauchyData = [];
  var btn1 = { x: 0, y: 10, w: 86, h: 24 }, btn2 = { x: 0, y: 10, w: 86, h: 24 };
  function rand() { seed = (seed * 1664525 + 1013904223) % 4294967296; return seed / 4294967296; }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
    for (var t = 0; t < trials; t++) {
      var uSum = 0, cSum = 0, uRow = [0], cRow = [0];
      for (var k = 0; k < maxN; k++) {
        uSum += rand() * 2 - 1;
        cSum += Math.tan(Math.PI * (0.0002 + 0.9996 * rand() - 0.5));
        uRow.push(uSum);
        cRow.push(cSum);
      }
      uniData.push(uRow);
      cauchyData.push(cRow);
    }
  };
  function setN() {
    n = Math.round(p.constrain(p.map(p.mouseX, 44, p.width - 24, 1, maxN), 1, maxN));
  }
  p.mousePressed = function () {
    if (p.mouseY >= btn1.y && p.mouseY <= btn1.y + btn1.h) {
      if (p.mouseX >= btn1.x && p.mouseX <= btn1.x + btn1.w) { mode = 0; return; }
      if (p.mouseX >= btn2.x && p.mouseX <= btn2.x + btn2.w) { mode = 1; return; }
    }
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) setN();
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) setN();
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 44, R = p.width - 24, T = 52, B = p.height - 46;
    var xMin = -2.5, xMax = 2.5, bins = 25;
    var bw = (R - L) / bins;
    var binWidth = (xMax - xMin) / bins;
    btn2.x = R - btn2.w;
    btn1.x = btn2.x - btn1.w - 6;
    var data = mode === 0 ? uniData : cauchyData;
    var counts = [], clipped = 0;
    for (var b = 0; b < bins; b++) counts.push(0);
    for (var t = 0; t < trials; t++) {
      var m = data[t][n] / n;
      if (m < xMin || m >= xMax) { clipped++; continue; }
      counts[Math.floor((m - xMin) / binWidth)]++;
    }
    var maxD = mode === 0 ? 1.0 : 0.4;
    for (b = 0; b < bins; b++) {
      var d = counts[b] / (trials * binWidth);
      if (d > maxD) maxD = d;
    }
    var se = Math.sqrt(1 / (3 * n));
    if (mode === 0) maxD = Math.max(maxD, 1 / (se * Math.sqrt(2 * Math.PI)));
    maxD *= 1.12;
    function X(v) { return L + ((v - xMin) / (xMax - xMin)) * (R - L); }
    function Y(d) { return B - (d / maxD) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(L, B, R, B);
    p.noStroke();
    p.fill(36, 70, 216, 170);
    for (b = 0; b < bins; b++) {
      var h = B - Y(counts[b] / (trials * binWidth));
      p.rect(L + b * bw + 1, B - h, Math.max(bw - 2, 1), h);
    }
    p.noFill();
    p.strokeWeight(2.5);
    if (mode === 0) p.stroke(14, 140, 122); else p.stroke(255, 79, 31);
    p.beginShape();
    for (var i = 0; i <= 120; i++) {
      var vx = xMin + (xMax - xMin) * (i / 120);
      var dens = mode === 0
        ? Math.exp(-0.5 * (vx / se) * (vx / se)) / (se * Math.sqrt(2 * Math.PI))
        : 1 / (Math.PI * (1 + vx * vx));
      p.vertex(X(vx), Y(dens));
    }
    p.endShape();

    p.textSize(13);
    p.strokeWeight(1);
    p.stroke(20, 24, 31, 30);
    if (mode === 0) p.fill(36, 70, 216); else p.fill(250, 250, 251);
    p.rect(btn1.x, btn1.y, btn1.w, btn1.h, 4);
    if (mode === 1) p.fill(255, 79, 31); else p.fill(250, 250, 251);
    p.rect(btn2.x, btn2.y, btn2.w, btn2.h, 4);
    p.noStroke();
    p.textAlign(p.CENTER, p.CENTER);
    if (mode === 0) p.fill(250, 250, 251); else p.fill(20, 24, 31);
    p.text("Uniform", btn1.x + btn1.w / 2, btn1.y + btn1.h / 2);
    if (mode === 1) p.fill(250, 250, 251); else p.fill(20, 24, 31);
    p.text("Cauchy", btn2.x + btn2.w / 2, btn2.y + btn2.h / 2);

    p.textAlign(p.LEFT, p.CENTER);
    p.fill(20, 24, 31);
    var info = mode === 0
      ? "n = " + n + "   SE = " + se.toFixed(3) + "   teal: CLT normal"
      : "n = " + n + "   clipped: " + clipped + "/400   orange: Cauchy(0,1)";
    p.text(info, L, 22);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (var tick = -2; tick <= 2; tick++) p.text(tick, X(tick), B + 6);
    p.text("sample mean of n draws (400 trials)", (L + R) / 2, B + 25);
  };
}
```

## Modes of convergence

Random variables $X_1, X_2, \dots$ vary on each outcome, so probability distinguishes four ways they can approach a limit $X$ (often a constant $\mu$):

- **Almost sure convergence ($X_n \xrightarrow{\text{a.s.}} X$):** $P(\lim_{n \to \infty} X_n = X) = 1$. Nearly every infinite sequence settles onto $X$ permanently.
- **Mean-square ($L^2$) convergence ($X_n \xrightarrow{L^2} X$):** $\lim_{n \to \infty} \mathbb{E}[(X_n - X)^2] = 0$. The expected squared gap vanishes.
- **Convergence in probability ($X_n \xrightarrow{P} X$):** for every $\varepsilon > 0$, $\lim_{n \to \infty} P(|X_n - X| \ge \varepsilon) = 0$. Large misses grow rare at fixed large $n$, even if occasional spikes could recur.
- **Convergence in distribution ($X_n \xrightarrow{d} X$):** $\lim_{n \to \infty} F_{X_n}(x) = F_X(x)$ at every continuity point $x$ of $F_X$. Only the cumulative distribution shape approaches the limit.

Here $\mathbb{E}$ is expectation, $P$ is probability, $\varepsilon > 0$ is a tolerance, and $F_{X_n}, F_X$ are cumulative distribution functions. Both a.s. and $L^2$ imply convergence in probability, which implies convergence in distribution. Converses fail in general, except that convergence in distribution to a constant $c$ implies convergence in probability to $c$.

## Weak and strong laws of large numbers

Let $X_1, X_2, \dots$ be independent and identically distributed (i.i.d.) draws with sample mean $\bar{X}_n = \frac{1}{n}\sum_{i=1}^n X_i$ and finite mean $\mathbb{E}[|X_1|] < \infty$, where $\mu = \mathbb{E}[X_1]$.

The **weak law of large numbers (WLLN)** states convergence in probability:

$$
\lim_{n \to \infty} P\bigl(|\bar{X}_n - \mu| \ge \varepsilon\bigr) = 0 \quad \text{for every } \varepsilon > 0
$$

Here $n$ is the sample size, $\mu$ is the true mean, and $\varepsilon > 0$ is any margin. When variance $\sigma^2 = \operatorname{Var}(X_1)$ is finite, Chebyshev's inequality (from the concentration inequalities lesson) gives $P(|\bar{X}_n - \mu| \ge \varepsilon) \le \sigma^2 / (n\varepsilon^2) \to 0$.

**Kolmogorov's strong law of large numbers (SLLN)** strengthens this under the same i.i.d. and finite-mean condition:

$$
P\!\left(\lim_{n \to \infty} \bar{X}_n = \mu\right) = 1
$$

The WLLN says a single large sample is probably close to $\mu$. The SLLN says one running average almost surely locks onto $\mu$ forever.

## The central limit theorem and its conditions

The **Lindeberg-Levy central limit theorem (CLT)** describes how $\bar{X}_n$ fluctuates around $\mu$. Suppose $X_1, X_2, \dots$ are i.i.d. with finite mean $\mu$ and finite positive variance $0 < \sigma^2 = \operatorname{Var}(X_1) < \infty$. Then as $n \to \infty$:

$$
Z_n = \frac{\bar{X}_n - \mu}{\sigma / \sqrt{n}} \xrightarrow{\;d\;} \mathcal{N}(0, 1)
$$

Here $Z_n$ is the standardized mean, $\sigma$ is the single-draw standard deviation, $n$ is the sample size, and $\mathcal{N}(0, 1)$ is the standard normal (see the Gaussian distributions lesson). The original draws can be discrete, binary, or skewed; the limit is still Gaussian in distribution. Dropping independence breaks the $1/\sqrt{n}$ scaling, though generalized CLTs (Lindeberg, Lyapunov) relax identical distributions when no single term dominates total variance. Dropping finite variance breaks the classical Gaussian limit entirely.

## Standard error

The denominator of $Z_n$ is the **standard error of the mean**:

$$
\operatorname{SE}(\bar{X}_n) = \frac{\sigma}{\sqrt{n}}
$$

Here $\sigma$ measures scatter of *individual draws* and stays fixed as $n$ grows, while $\operatorname{SE}(\bar{X}_n)$ measures scatter of the *sample mean* across repeated datasets. In practice we replace unknown $\sigma$ with the sample standard deviation $s$, giving $\widehat{\operatorname{SE}} = s / \sqrt{n}$. Halving standard error takes **four times** as much data.

## When the theorems fail: heavy tails

- **Standard Cauchy:** density $f(x) = 1/(\pi(1+x^2))$. Here $\mathbb{E}[|X|] = \infty$, so neither mean nor variance exists. The mean of $n$ i.i.d. Cauchy draws stays identically standard Cauchy: both LLN and CLT fail. In the sketch, the share outside $[-2.5, 2.5]$ stays near $1 - \frac{2}{\pi}\arctan(2.5) = 0.242$.
- **Pareto ($\alpha = 1.5$, $x_m = 1$):** density proportional to $x^{-2.5}$ for $x \ge 1$. Because $\alpha > 1$, the mean exists ($\alpha / (\alpha - 1) = 3.0$) so the LLN holds. Because $\alpha \le 2$, variance is infinite, so the classical CLT fails and giant outliers persist.

## Worked example

Take an illustrative skewed score $X \in \{0, 1, 2, 10\}$ with probabilities $\{0.50, 0.30, 0.15, 0.05\}$.

1. **Mean and variance:** $\mu = 0.3 + 0.3 + 0.5 = 1.1$, $\mathbb{E}[X^2] = 0.3 + 0.6 + 5.0 = 5.9$, so $\sigma^2 = 5.9 - 1.1^2 = 4.69$ and $\sigma = 2.166$.
2. **Standard error:** for $n = 4, 16, 64, 100$, SE drops as $1.083, 0.541, 0.271, 0.217$.
3. **CLT tail at $n = 100$:** for $P(\bar{X}_{100} \ge 1.5)$, $z = (1.5 - 1.1)/0.21656 = 1.847$, giving $1 - \Phi(1.847) = 0.0324$.
4. **20,000 simulated trials:**

| $n$ | Mean | Empirical SE | Skewness | $P(\bar{X}_n \ge 1.5)$ | Within 1 SE |
|---|---|---|---|---|---|
| 4 | 1.098 | 1.08 | 1.693 | 0.2082 | 0.753 |
| 100 | 1.102 | 0.216 | 0.358 | 0.0422 | 0.681 |

By $n = 100$, the share within 1 SE ($0.681$) matches the Gaussian value ($0.683$), though residual skewness ($0.358$) keeps the simulated upper tail ($0.0422$) slightly above the CLT prediction ($0.0324$).

Comparing 1,000 trials per $n$ confirms the heavy-tail contrast: **Uniform$(-1, 1)$** IQR shrinks cleanly ($0.254 \to 0.082 \to 0.025$ for $n = 10, 100, 1000$). **Pareto($\alpha = 1.5$)** drifts slowly toward $3.0$ (median $2.318 \to 2.666 \to 2.856$, IQR $1.184 \to 0.676 \to 0.37$, max $30.99$ at $n = 1000$). **Cauchy** IQR stays stuck near $2$ ($2.135 \to 1.954 \to 2.155$), hitting magnitude $26229.28$ at $n = 100$.

## Code

This script reproduces every number above using standard Python and NumPy.

```python
import math
import numpy as np

vals = np.array([0.0, 1.0, 2.0, 10.0])
probs = np.array([0.50, 0.30, 0.15, 0.05])

mu = float(np.sum(vals * probs))
var = float(np.sum(((vals - mu) ** 2) * probs))
sd = math.sqrt(var)
print("mu:", round(mu, 3), "var:", round(var, 3), "sd:", round(sd, 3))

for n in (4, 16, 64, 100):
    print("n=" + str(n), "se:", round(sd / math.sqrt(n), 3))

def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

se_100 = sd / math.sqrt(100)
z_thr = (1.5 - mu) / se_100
p_clt = 1.0 - norm_cdf(z_thr)
print("z at 1.5 (n=100):", round(z_thr, 3), "CLT P(>=1.5):", round(p_clt, 4))

rng = np.random.default_rng(0)
trials = 20000
for n in (4, 100):
    means = rng.choice(vals, size=(trials, n), p=probs).mean(axis=1)
    s_emp = float(np.std(means))
    skew = float(np.mean(((means - means.mean()) / s_emp) ** 3))
    p_ge = float(np.mean(means >= 1.5))
    in_1se = float(np.mean(np.abs(means - mu) <= sd / math.sqrt(n)))
    print(
        "sim n=" + str(n),
        "mean:", round(float(means.mean()), 3),
        "emp_se:", round(s_emp, 3),
        "skew:", round(skew, 3),
        "P(>=1.5):", round(p_ge, 4),
        "within_1se:", round(in_1se, 3),
    )

path = rng.choice(vals, size=10000, p=probs)
for k in (10, 100, 1000, 10000):
    print("path k=" + str(k), "running_mean:", round(float(path[:k].mean()), 3))

for name in ("uniform", "pareto_1.5", "cauchy"):
    for n in (10, 100, 1000):
        if name == "uniform":
            x = rng.uniform(-1.0, 1.0, size=(1000, n))
        elif name == "pareto_1.5":
            x = 1.0 + rng.pareto(1.5, size=(1000, n))
        else:
            x = rng.standard_cauchy(size=(1000, n))
        m = x.mean(axis=1)
        q25, q50, q75 = np.percentile(m, [25, 50, 75])
        print(
            name, "n=" + str(n),
            "median:", round(float(q50), 3),
            "iqr:", round(float(q75 - q25), 3),
            "max_abs:", round(float(np.max(np.abs(m))), 2),
        )
```

## Where this shows up in LLMs

In stochastic gradient descent, a mini-batch gradient averages $B$ per-example gradients, so its noise scales like $1/\sqrt{B}$ when gradient variance is finite. Evaluation pipelines rely on the LLN and CLT to estimate benchmark accuracy and justify normal-based standard errors, just as in the Monte Carlo and importance sampling lesson. When losses, response lengths, or latency measurements have heavy tails, raw sample averages and normal error bars can jump violently, motivating gradient clipping, quantiles, or resampling methods.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which convergence mode does the Lindeberg-Levy central limit theorem establish for the standardized sample mean?",
      "options": [
        "Almost sure convergence to a constant",
        "Mean-square convergence to zero",
        "Convergence in distribution to a standard normal random variable",
        "Exact equality to a Gaussian at every finite n"
      ],
      "answer": 2,
      "explain": "The CLT shows that the distribution shape of the standardized mean approaches N(0, 1) as n grows. It does not settle onto a single constant, and finite-n distributions can still be skewed."
    },
    {
      "q": "In the worked example, why is the simulated P(X_bar >= 1.5) = 0.0422 at n = 100 slightly above the CLT estimate of 0.0324?",
      "options": [
        "The skewed discrete distribution still leaves slight positive skewness (0.358) at n = 100",
        "The CLT requires the original draws to be Gaussian",
        "The variance of X is infinite",
        "The sample mean never converges when X takes value 10"
      ],
      "answer": 0,
      "explain": "Because X is right-skewed, a sample size of 100 reduces skewness from 1.693 to 0.358 but has not erased it entirely, leaving a slightly heavier upper tail than the symmetric normal curve."
    },
    {
      "q": "To cut the standard error of a benchmark mean from 0.02 down to 0.01, how must the number of independent prompts change?",
      "options": [
        "Double it",
        "Add 100 more prompts",
        "Keep it the same and raise the batch size",
        "Multiply it by four"
      ],
      "answer": 3,
      "explain": "Standard error equals sigma divided by the square root of n. Halving the square root factor requires multiplying n by 2 squared, which is 4."
    },
    {
      "q": "What happens to the sample mean of n i.i.d. Pareto draws with shape alpha = 1.5 as n grows?",
      "options": [
        "Both the LLN and the classical CLT fail because the mean is undefined",
        "The LLN holds because the mean is finite (3.0), but the classical CLT fails because variance is infinite",
        "Both the LLN and the classical CLT hold with standard 1/sqrt(n) scaling",
        "The sample mean stays identically distributed to a single draw"
      ],
      "answer": 1,
      "explain": "For Pareto with alpha = 1.5, alpha > 1 gives a finite mean of 3.0 so the LLN applies, while alpha <= 2 yields infinite variance so the classical CLT fails. Staying identically distributed describes the Cauchy case."
    }
  ]
}
```
