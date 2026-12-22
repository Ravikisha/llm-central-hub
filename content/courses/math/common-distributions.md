---
title: "Common probability distributions"
summary: "Eight standard distributions model counts, waiting times, categories, and mixtures, and rejection sampling draws from hard densities using an envelope."
---

Most probabilistic models are built from a small kit of standard distributions. Binary outcomes use Bernoulli and binomial; rare event counts use Poisson; waiting times use exponential; token choices use categorical and multinomial; multi-peaked data uses mixtures. When a target density has no built-in sampler, rejection sampling turns uniform draws into exact samples from the target.

Drag left and right in the sketch below to raise or lower the horizontal uniform envelope $M q(x)$ over a two-component mixture target $p(x)$. Teal dots are accepted samples; orange dots are rejected. Notice how raising $M$ wastes more draws, while pulling it below the peaks breaks the sampler by clipping the target.

```p5
// @title Rejection sampling on a mixture target
// @height 340
// @caption Drag left and right to change the envelope multiplier M. Teal points are accepted; orange points are rejected.
function sketch(p, size) {
  var xMin = -3.0, xMax = 3.5, W = xMax - xMin;
  var mult = 1.15;
  var pts = [];
  function gauss(x, mu, sd) {
    var z = (x - mu) / sd;
    return Math.exp(-0.5 * z * z) / (sd * Math.sqrt(2 * Math.PI));
  }
  function target(x) {
    return 0.4 * gauss(x, -1.0, 0.5) + 0.6 * gauss(x, 1.5, 0.5);
  }
  var pMax = 0;
  for (var k = 0; k <= 260; k++) {
    var v = target(xMin + (k / 260) * W);
    if (v > pMax) pMax = v;
  }
  var mMin = pMax * W;
  // Deterministic LCG so dots stay stable while dragging
  var seed = 42;
  function rand() {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  }
  for (var i = 0; i < 240; i++) {
    pts.push({ x: xMin + rand() * W, u: rand() });
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    mult = p.constrain(p.map(p.mouseX, 36, p.width - 20, 0.72, 2.2), 0.72, 2.2);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 44, R = p.width - 20, T = 54, B = p.height - 42;
    var M = mult * mMin;
    var envH = M / W;
    var yTop = Math.max(pMax * 2.25, envH * 1.05);
    function X(x) { return L + ((x - xMin) / W) * (R - L); }
    function Y(y) { return B - (y / yTop) * (B - T); }

    // Clipped region warning fill if envelope dips below target
    var clipped = mult < 1.0;
    if (clipped) {
      p.noStroke(); p.fill(255, 79, 31, 65);
      p.beginShape();
      for (var c = 0; c <= 160; c++) {
        var xc = xMin + (c / 160) * W;
        p.vertex(X(xc), Y(Math.max(target(xc), envH)));
      }
      for (var c2 = 160; c2 >= 0; c2--) {
        var xc2 = xMin + (c2 / 160) * W;
        p.vertex(X(xc2), Y(envH));
      }
      p.endShape(p.CLOSE);
    }

    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(L, B, R, B);

    // Draw candidate dots
    var acc = 0;
    p.noStroke();
    for (var j = 0; j < pts.length; j++) {
      var pt = pts[j];
      var hy = pt.u * envH;
      var ok = hy <= target(pt.x);
      if (ok) { acc++; p.fill(14, 140, 122, 185); }
      else { p.fill(255, 79, 31, 185); }
      p.circle(X(pt.x), Y(hy), 4.5);
    }

    // Envelope line M q(x)
    p.stroke(20, 24, 31); p.strokeWeight(2);
    p.line(L, Y(envH), R, Y(envH));

    // Target mixture curve p(x)
    p.noFill(); p.stroke(36, 70, 216); p.strokeWeight(2.5);
    p.beginShape();
    for (var m = 0; m <= 160; m++) {
      var xm = xMin + (m / 160) * W;
      p.vertex(X(xm), Y(target(xm)));
    }
    p.endShape();

    p.noStroke(); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("M = " + M.toFixed(2) + "   accept: " + acc + "/" + pts.length +
           " (" + (100 * acc / pts.length).toFixed(0) + "%)", L, 12);
    if (clipped) {
      p.fill(255, 79, 31);
      p.text("Envelope too low: target clipped", L, 30);
    } else {
      p.fill(14, 140, 122);
      p.text("Theory rate 1/M = " + (100 / M).toFixed(1) + "%", L, 30);
    }
    p.fill(110, 118, 129); p.textAlign(p.CENTER, p.TOP);
    for (var t = -2; t <= 3; t++) { p.text(t, X(t), B + 6); }
    p.text("x (blue: mixture target, black line: envelope M q(x))", (L + R) / 2, B + 24);
  };
}
```

For the Gaussian bell curve itself, see [Gaussian distributions](/courses/math/gaussian-distributions). For foundational PMFs, PDFs, and CDFs, see [probability axioms and joint distributions](/courses/math/probability-axioms-and-joint-distributions).

## Bernoulli distribution

A **Bernoulli** random variable $X \sim \operatorname{Bernoulli}(p)$ models a single binary trial with success probability $p \in [0, 1]$:

$$P(X = x) = p^x (1 - p)^{1 - x}, \qquad x \in \{0, 1\}$$

Here $x = 1$ means success and $x = 0$ means failure. Its mean is $p$ and its variance is $p(1 - p)$, peaking at $p = 0.5$. Binary classification labels and dropout masks are Bernoulli variables.

## Binomial distribution

Repeat $n$ independent Bernoulli trials, each with the same success probability $p$, and count total successes $K \sim \operatorname{Binomial}(n, p)$:

$$P(K = k) = \binom{n}{k} p^k (1 - p)^{n - k}, \qquad k \in \{0, 1, \dots, n\}$$

Here $n \ge 1$ is the trial count, $k$ is the number of successes, and $\binom{n}{k} = \frac{n!}{k!(n-k)!}$ counts the orderings. Its mean is $np$ and its variance is $np(1 - p)$. Note that $\operatorname{Bernoulli}(p)$ is the special case $n = 1$. Binomial models describe test pass counts (such as $k$ passing evaluations out of $n$ prompts).

## Poisson distribution

A **Poisson** random variable $K \sim \operatorname{Poisson}(\lambda)$ counts discrete events occurring independently at a constant average rate $\lambda > 0$ per unit interval:

$$P(K = k) = \frac{\lambda^k e^{-\lambda}}{k!}, \qquad k \in \{0, 1, 2, \dots\}$$

Here $e$ is Euler's number and $\lambda$ is both the mean and the variance ($\mathbb{E}[K] = \operatorname{Var}(K) = \lambda$). As $n \to \infty$ and $p \to 0$ with $np = \lambda$ held fixed, $\operatorname{Binomial}(n, p)$ converges to $\operatorname{Poisson}(\lambda)$. API request arrivals and rare error counts are commonly modeled as Poisson.

## Exponential distribution

The **exponential** distribution $T \sim \operatorname{Exponential}(\lambda)$ models the continuous waiting time between consecutive events in a Poisson process with rate $\lambda > 0$:

$$f_T(t) = \lambda e^{-\lambda t}, \qquad F_T(t) = 1 - e^{-\lambda t}, \qquad t \ge 0$$

Here $t$ is elapsed time, the mean is $1/\lambda$, and the variance is $1/\lambda^2$. It is the only continuous distribution with the **memoryless property**: for all $s, t \ge 0$, $P(T > s + t \mid T > s) = P(T > t)$. Having already waited $s$ seconds does not change the remaining wait.

## Uniform distribution

A **uniform** distribution assigns equal weight to every outcome in its support.

- **Discrete:** on $\{a, a+1, \dots, b\}$ with $m = b - a + 1$ integers, each value has probability $1/m$, mean $(a+b)/2$, and variance $(m^2 - 1)/12$.
- **Continuous:** on $[a, b]$ with $a < b$, the PDF is $f_X(x) = \frac{1}{b - a}$ for $x \in [a, b]$ (and $0$ outside), mean $(a+b)/2$, and variance $(b - a)^2 / 12$.

Random initialization ranges, random hyperparameter search, and the base generator `u ~ Uniform(0, 1)` used by samplers all start here.

## Categorical distribution

A **categorical** distribution generalizes Bernoulli to $K \ge 2$ mutually exclusive classes with probability vector $\mathbf{p} = (p_1, \dots, p_K)$, where $p_j \ge 0$ and $\sum_{j=1}^K p_j = 1$:

$$P(X = j) = p_j, \qquad j \in \{1, \dots, K\}$$

Here $j$ indexes the chosen category. Every softmax output of an LLM or multi-class classifier parameterizes a categorical distribution over the next token or label.

## Multinomial distribution

Draw $n$ independent categorical samples with the same probability vector $\mathbf{p}$, and record the count vector $\mathbf{K} = (K_1, \dots, K_K)$ summing to $n$:

$$P(\mathbf{K} = \mathbf{k}) = \frac{n!}{k_1! \cdots k_K!} \prod_{j=1}^{K} p_j^{k_j}, \qquad k_j \ge 0, \quad \sum_{j=1}^K k_j = n$$

Here $k_j$ is the count of category $j$. Each marginal count has mean $np_j$ and variance $np_j(1 - p_j)$. For $i \ne j$, counts are negatively correlated: $\operatorname{Cov}(K_i, K_j) = -n p_i p_j$, because gaining a trial in category $i$ leaves fewer for $j$. Bag-of-words document models are multinomial.

## Mixture distributions

A **finite mixture** combines $C$ component distributions using weights $w_1, \dots, w_C$ satisfying $w_c \ge 0$ and $\sum_{c=1}^C w_c = 1$:

$$p(x) = \sum_{c=1}^{C} w_c\,p_c(x)$$

Here $p_c(x)$ is component $c$'s density (or PMF). To sample from $p$, first draw a latent index $Z \sim \operatorname{Categorical}(\mathbf{w})$, then draw $X \sim p_Z$. Mixtures capture multi-peaked data that a single bell curve cannot fit. When each component has finite mean $\mu_c$ and variance $\sigma_c^2$, the law of total variance gives the mixture mean $\mu = \sum_c w_c \mu_c$ and variance $\sum_c w_c (\sigma_c^2 + (\mu_c - \mu)^2)$ (both within-component spread and between-component separation).

## Rejection sampling

When you want exact independent draws from a density $p(x)$ that is hard to sample directly, pick a tractable **proposal** density $q(x)$ and a finite constant $M \ge 1$ satisfying the **envelope condition**:

$$M q(x) \ge p(x) \qquad \text{for all } x \text{ with } p(x) > 0$$

Repeat: draw candidate $x \sim q(x)$ and $u \sim \operatorname{Uniform}(0, 1)$, and accept $x$ if $u \le \frac{p(x)}{M q(x)}$. Every accepted draw follows $p(x)$ exactly, and each trial accepts with probability $P(\text{accept}) = \int q(x)\frac{p(x)}{Mq(x)}\,dx = 1/M$. (If $p$ is known only up to a normalizer $Z$, the same ratio works with acceptance rate $Z/M$.) Contrast this with [Monte Carlo and importance sampling](/courses/math/monte-carlo-and-importance-sampling), which keeps every draw and reweights it instead.

Rejection sampling struggles in high dimensions because $M$ typically grows exponentially with dimension, driving acceptance rates toward zero.

## The worked example

Check concrete numbers across the family:

- **Bernoulli and binomial.** For $p = 0.7$, Bernoulli has mean $0.7$ and variance $0.21$. For $\operatorname{Binomial}(n = 5, p = 0.4)$, $P(K = 2) = 10 \times 0.4^2 \times 0.6^3 = 0.3456$, mean $2.0$, and variance $1.2$.
- **Poisson approximation.** For $\operatorname{Poisson}(\lambda = 3.0)$, $P(K = 2) = e^{-3} 3^2 / 2! = 0.224$. Compare with $\operatorname{Binomial}(100, 0.03)$, which gives $0.2252$.
- **Exponential memorylessness.** For rate $\lambda = 0.5$ per second (mean $2.0$, variance $4.0$), $P(T \le 2) = 1 - e^{-1} = 0.6321$. Both $P(T > 4) = e^{-2}$ and $P(T > 6 \mid T > 2) = e^{-3}/e^{-1}$ equal $0.1353$.
- **Uniform.** Discrete $\{1, \dots, 6\}$ has mean $3.5$ and variance $2.9167$. Continuous $[2, 6]$ has PDF $0.25$, mean $4.0$, variance $1.3333$, and $P(3 \le X \le 5) = 0.5$.
- **Multinomial.** With $n = 4$ and $\mathbf{p} = (0.5, 0.3, 0.2)$, $P(2, 1, 1) = \frac{24}{2 \cdot 1 \cdot 1} (0.25)(0.3)(0.2) = 0.18$, mean vector $(2.0, 1.2, 0.8)$, and $\operatorname{Cov}(K_0, K_1) = -4(0.5)(0.3) = -0.6$.
- **Mixture.** The sketch's target $0.4\,\mathcal{N}(-1.0, 0.5^2) + 0.6\,\mathcal{N}(1.5, 0.5^2)$ has exact mean $0.4(-1.0) + 0.6(1.5) = 0.5$ and variance $0.4(0.25 + 2.25) + 0.6(0.25 + 1.0) = 1.75$.
- **Rejection sampling.** Sample the $\operatorname{Beta}(2, 2)$ density $p(x) = 6x(1 - x)$ on $[0, 1]$ using $q(x) = 1$. Its peak is at $x = 0.5$ with $p(0.5) = 1.5$, so take $M = 1.5$. Acceptance probability is $4x(1 - x)$: $0.36$ at $x = 0.1$, $0.64$ at $x = 0.2$, and $1.0$ at $x = 0.5$. The theoretical acceptance rate is $1/1.5 = 0.667$. Over 10,000 seeded proposals, 6,666 are accepted (rate $0.667$), with sample mean $0.498$ (exact $0.5$) and variance $0.051$ (exact $0.05$).

## Try it in Python

This script reproduces every number above.

```python
import math
import numpy as np

# Bernoulli and Binomial
p_b = 0.7
print("Bernoulli mean:", round(p_b, 3), "var:", round(p_b * (1 - p_b), 3))
binom_k2 = math.comb(5, 2) * (0.4 ** 2) * (0.6 ** 3)
print("Binomial(5, 0.4) P(K=2):", round(binom_k2, 4), "mean:", round(5 * 0.4, 3), "var:", round(5 * 0.4 * 0.6, 3))

# Poisson and rare-event Binomial comparison
pois_k2 = math.exp(-3.0) * (3.0 ** 2) / math.factorial(2)
binom_rare = math.comb(100, 2) * (0.03 ** 2) * (0.97 ** 98)
print("Poisson(3) P(K=2):", round(pois_k2, 4), "Binomial(100, 0.03):", round(binom_rare, 4))

# Exponential (rate = 0.5)
r = 0.5
print("Exp(0.5) mean:", round(1 / r, 3), "var:", round(1 / r**2, 3))
print("P(T<=2):", round(1 - math.exp(-r * 2), 4),
      "P(T>4):", round(math.exp(-r * 4), 4),
      "P(T>6|T>2):", round(math.exp(-r * 6) / math.exp(-r * 2), 4))

# Uniform
print("Disc Unif{1..6} mean:", round((1 + 6) / 2, 3), "var:", round((36 - 1) / 12, 4))
print("Cont Unif[2,6] pdf:", round(1 / 4, 3), "mean:", round(4.0, 3),
      "var:", round(16 / 12, 4), "P(3<=X<=5):", round((5 - 3) / 4, 3))

# Multinomial
pr = np.array([0.5, 0.3, 0.2])
multi_p = (math.factorial(4) // 2) * (pr[0] ** 2) * pr[1] * pr[2]
print("Multinomial P(2,1,1):", round(float(multi_p), 4),
      "mean:", np.round(4 * pr, 3).tolist(),
      "cov(0,1):", round(float(-4 * pr[0] * pr[1]), 3))

# Mixture: 0.4 * N(-1.0, 0.5^2) + 0.6 * N(1.5, 0.5^2)
w, mu_k, sd_k = np.array([0.4, 0.6]), np.array([-1.0, 1.5]), np.array([0.5, 0.5])
mix_m = float(np.sum(w * mu_k))
mix_v = float(np.sum(w * (sd_k**2 + (mu_k - mix_m) ** 2)))
rng = np.random.default_rng(0)
z = rng.choice(2, size=20000, p=w)
xs = rng.normal(mu_k[z], sd_k[z])
print("Mixture exact mean:", round(mix_m, 3), "var:", round(mix_v, 3))
print("Mixture sample mean:", round(float(xs.mean()), 3), "var:", round(float(xs.var()), 3))

# Rejection sampling: p(x) = 6x(1-x) on [0, 1], q(x) = 1, M = 1.5
def target(x):
    return 6.0 * x * (1.0 - x)

M = 1.5
print("accept at 0.1, 0.2, 0.5:", [round(target(x) / M, 3) for x in (0.1, 0.2, 0.5)])
xc = rng.uniform(0.0, 1.0, size=10000)
u = rng.uniform(0.0, 1.0, size=10000)
acc = xc[u <= target(xc) / M]
print("Rejection rate theory:", round(1 / M, 3),
      "empirical:", round(len(acc) / 10000, 3), "count:", len(acc))
print("Sample mean:", round(float(acc.mean()), 3), "var:", round(float(acc.var()), 3))
```

## Where this shows up in LLMs

During decoding, every generated token is drawn from a categorical distribution produced by softmax; repeating that across a batch gives token-frequency counts governed by multinomial statistics. Binary reward labels and dropout masks use Bernoulli, evaluation pass rates use binomial, and API traffic simulators model arrivals with Poisson and exponential inter-arrival times. Finally, speculative decoding uses a rejection-sampling rule: it proposes tokens from a fast draft model and accepts or rejects them so the output distribution matches the larger target model exactly.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the rejection sampling worked example with p(x) = 6x(1 - x), q(x) = 1, and M = 1.5, what is the probability of accepting a candidate at x = 0.2?",
      "options": [
        "0.36",
        "0.64",
        "0.667",
        "1.0"
      ],
      "answer": 1,
      "explain": "The acceptance probability is p(0.2) / (1.5 * 1) = 4 * 0.2 * 0.8 = 0.64. The value 0.667 is the overall average acceptance rate 1/M across all candidates, not the rate at x = 0.2."
    },
    {
      "q": "Which condition must hold for rejection sampling to produce exact draws from p(x)?",
      "options": [
        "The proposal q(x) must equal p(x) everywhere",
        "The constant M must be less than 1",
        "Both p(x) and q(x) must be discrete",
        "The envelope M q(x) must be at least p(x) wherever p(x) > 0, with finite M"
      ],
      "answer": 3,
      "explain": "Without M q(x) >= p(x), the acceptance ratio p(x)/(M q(x)) exceeds 1 and the sampler clips the peaks of p(x). Requiring q = p would defeat the purpose of using a simpler proposal."
    },
    {
      "q": "In a multinomial draw, why is the covariance between two different category counts K_i and K_j negative?",
      "options": [
        "Because the total count is fixed at n, so extra hits in category i leave fewer trials for category j",
        "Because category probabilities must be negative",
        "Because multinomial trials are dependent given p",
        "Because the mean exceeds the variance"
      ],
      "answer": 0,
      "explain": "With fixed total n, categories compete for trials, yielding Cov(K_i, K_j) = -n p_i p_j < 0 whenever both probabilities are positive."
    },
    {
      "q": "An exponential waiting time has rate 0.5 per second. Given that 2 seconds have already passed with no event, what is the probability of waiting more than 4 additional seconds?",
      "options": [
        "0.6321",
        "0.5000",
        "0.1353",
        "0.0498"
      ],
      "answer": 2,
      "explain": "By the memoryless property, P(T > 6 | T > 2) = P(T > 4) = exp(-0.5 * 4) = exp(-2) = 0.1353. The elapsed 2 seconds do not shorten the remaining wait."
    }
  ]
}
```
