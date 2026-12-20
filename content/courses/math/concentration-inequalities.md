---
title: "Concentration inequalities"
summary: "Concentration inequalities bound how far a sample average can drift from its mean, turning loose guesses into guarantees that tighten as you gather more data."
---

Suppose you evaluate a model on 200 prompts and get 60 percent correct, even though its true accuracy is 50 percent. How unlikely is a gap that large? A mean tells you where a random variable sits on average, not how often it wanders far away. Concentration inequalities give you guaranteed upper bounds on the probability of a big surprise.

Drag left and right in the sketch below to change the number of fair coin flips $n$. The blue curve shows Chebyshev's bound on the chance that the sample average lands at least $t$ away from $0.5$. The orange curve shows Hoeffding's bound for the exact same event. Watch what happens when $n$ grows past 100.

```p5
// @title Chebyshev versus Hoeffding tail bounds
// @height 340
// @caption Drag left and right to change the sample size n. Watch the orange Hoeffding bound drop faster than the blue Chebyshev bound as n grows.
function sketch(p, size) {
  var n = 200;
  var tMin = 0.05, tMax = 0.35;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { update(); };
  p.mouseDragged = function () { update(); };
  function update() {
    n = Math.round(p.constrain(p.map(p.mouseX, 40, p.width - 20, 20, 400), 20, 400));
  }
  function cheb(t) { return Math.min(1, 0.25 / (n * t * t)); }
  function hoeff(t) { return Math.min(1, 2 * Math.exp(-2 * n * t * t)); }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 24, T = 30, B = p.height - 48;
    function X(t) { return L + ((t - tMin) / (tMax - tMin)) * (R - L); }
    function Y(v) { return B - v * (B - T); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) {
      var gv = g * 0.25;
      p.line(L, Y(gv), R, Y(gv));
    }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 4; g++) { p.text((g * 0.25).toFixed(2), L - 8, Y(g * 0.25)); }
    p.textAlign(p.CENTER, p.TOP);
    for (var tv = 0.05; tv <= 0.351; tv += 0.05) { p.text(tv.toFixed(2), X(tv), B + 6); }
    p.text("gap t from the mean 0.5", (L + R) / 2, B + 26);

    p.noFill();
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.beginShape();
    for (var i = 0; i <= 120; i++) {
      var t = tMin + (tMax - tMin) * (i / 120);
      p.vertex(X(t), Y(cheb(t)));
    }
    p.endShape();

    p.stroke(255, 79, 31);
    p.strokeWeight(2.5);
    p.beginShape();
    for (var j = 0; j <= 120; j++) {
      var tj = tMin + (tMax - tMin) * (j / 120);
      p.vertex(X(tj), Y(hoeff(tj)));
    }
    p.endShape();

    var tx = 0.1;
    p.stroke(14, 140, 122, 160);
    p.strokeWeight(1.5);
    p.line(X(tx), B, X(tx), T);
    p.noStroke();
    p.fill(36, 70, 216);
    p.circle(X(tx), Y(cheb(tx)), 8);
    p.fill(255, 79, 31);
    p.circle(X(tx), Y(hoeff(tx)), 8);

    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("n = " + n + " fair coin flips (at t = 0.10)", L + 12, T + 4);
    p.fill(36, 70, 216);
    p.text("Chebyshev bound: " + cheb(tx).toFixed(3), L + 12, T + 24);
    p.fill(255, 79, 31);
    p.text("Hoeffding bound: " + hoeff(tx).toFixed(3), L + 12, T + 44);
  };
}
```

## The idea

Three classic inequalities form a ladder. Each rung asks you to know a little more about the random variable, and in return gives you a much tighter bound on the tail probability.

**Markov's inequality** is the weakest and most general. If a variable can never be negative and you know its mean, it cannot spend too much probability far above that mean. If the average income is a fixed amount, at most half the population can earn twice that amount. Because Markov uses no other information, the bound is loose.

**Chebyshev's inequality** adds variance. A variable with small variance clusters closely around its mean, so big deviations become rare. When you average $n$ independent draws, the variance shrinks like $1/n$, so Chebyshev's bound also shrinks like $1/n$.

**Hoeffding's inequality** adds two more facts: the draws are independent, and each draw lies in a bounded interval $[a, b]$. Instead of shrinking like $1/n$, the tail bound decays exponentially in $n t^2$. For small $n$, Chebyshev can occasionally beat Hoeffding because of the factor of 2 in front of the exponential. Once $n t^2$ becomes moderate, Hoeffding pulls far ahead.

## The formulas

For a non-negative random variable $X$ with mean $\mu = \mathbb{E}[X]$ and any threshold $c > 0$, **Markov's inequality** states:

$$
P(X \ge c) \le \frac{\mathbb{E}[X]}{c}
$$

Here $P(X \ge c)$ is the probability that $X$ is at least $c$, and $\mathbb{E}[X]$ is the expected value (mean) of $X$.

For any random variable $X$ with finite mean $\mu$ and variance $\sigma^2 = \operatorname{Var}(X)$, and any gap $t > 0$, **Chebyshev's inequality** states:

$$
P(|X - \mu| \ge t) \le \frac{\sigma^2}{t^2}
$$

Here $|X - \mu|$ is the absolute distance from the mean, and $t$ is how far away you are checking.

For $n$ independent random variables $X_1, \dots, X_n$, each bounded inside $[a, b]$, with sample average $\bar{X} = \frac{1}{n}\sum_{i=1}^n X_i$ and true mean $\mu = \mathbb{E}[\bar{X}]$, **Hoeffding's inequality** states:

$$
P(|\bar{X} - \mu| \ge t) \le 2 \exp\!\left(-\frac{2 n t^2}{(b - a)^2}\right)
$$

Here $n$ is the sample size, $b - a$ is the width of the interval containing each draw, and $\exp$ is the exponential function.

## The worked example

Flip a fair coin $n = 200$ times. Encode tails as $0$ and heads as $1$, so each draw $X_i$ lies in $[0, 1]$ with width $b - a = 1$, mean $\mu = 0.5$, and variance $0.25$. Consider the event that the sample average $\bar{X}$ lands at least $t = 0.1$ away from $0.5$, meaning 80 or fewer heads or 120 or more heads.

| Method | Condition used | What it bounds | Upper bound |
|---|---|---|---|
| Markov | $\bar{X} \ge 0$, mean $0.5$ | $P(\bar{X} \ge 0.6)$ (upper tail) | $0.833$ |
| Chebyshev | variance $0.00125$ | $P(\|\bar{X} - 0.5\| \ge 0.1)$ | $0.125$ |
| Hoeffding | independent, in $[0, 1]$ | $P(\|\bar{X} - 0.5\| \ge 0.1)$ | $0.0366$ |
| Exact binomial | exact coin model | $P(\|\bar{X} - 0.5\| \ge 0.1)$ | $0.0057$ |

1. **Markov.** Set $c = 0.6$ for the one-sided upper tail: $0.5 / 0.6 = 0.833$. It cannot reject a huge deviation.
2. **Chebyshev.** The variance of the average is $0.25 / 200 = 0.00125$. Dividing by $t^2 = 0.01$ gives $0.125$.
3. **Hoeffding.** The exponent is $-2 \times 200 \times 0.01 = -4$, so $2 e^{-4} = 0.0366$. That is more than three times tighter than Chebyshev.
4. **Comparison across $n$.** At $n = 50$ and $t = 0.1$, Chebyshev gives $0.5$ while Hoeffding gives $0.73576$. By $n = 800$, Chebyshev drops to $0.031$, whereas Hoeffding drops to $0.0$ when rounded to five decimal places.

The exact binomial probability at $n = 200$ is $0.0057$. Every inequality holds above it, and Hoeffding gets close without ever needing to know that the draws were coin flips rather than arbitrary numbers in $[0, 1]$.

## Code

This script reproduces the table above and checks the bounds against 20,000 simulated experiments.

```python
import math
import numpy as np

n = 200
mu = 0.5
var_single = 0.25
t = 0.1

markov_upper = mu / (mu + t)
var_mean = var_single / n
chebyshev = var_mean / (t ** 2)
hoeffding = 2 * math.exp(-2 * n * (t ** 2))

exact = sum(
    math.comb(n, k) * (0.5 ** n)
    for k in range(n + 1)
    if abs(k / n - mu) >= t - 1e-12
)

rng = np.random.default_rng(0)
samples = rng.binomial(n, 0.5, size=20000) / n
empirical = float(np.mean(np.abs(samples - mu) >= t - 1e-12))

print("Var(X_bar):", round(var_mean, 5))
print("Markov upper tail:", round(markov_upper, 3))
print("Chebyshev:", round(chebyshev, 3))
print("Hoeffding:", round(hoeffding, 4))
print("Exact binomial:", round(exact, 4))
print("Simulated (20000 trials):", round(empirical, 4))

for n2 in (50, 200, 800):
    ch = (var_single / n2) / (t ** 2)
    hf = 2 * math.exp(-2 * n2 * (t ** 2))
    print(f"n={n2}: Chebyshev={round(ch, 3)}, Hoeffding={round(hf, 5)}")
```

## Where this shows up in LLMs

When you benchmark an LLM on a finite test set of binary pass/fail prompts, Hoeffding's inequality tells you how large the test set must be before the measured score reliably sits near the true accuracy. The same exponential bounds underlie generalization theory, which explains why empirical training loss tracks population loss once the dataset is large enough. In stochastic gradient descent, increasing the batch size averages more bounded or well-behaved gradient terms, shrinking the variance of each update.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which extra assumption lets Hoeffding's inequality beat Chebyshev's for large sample sizes?",
      "options": [
        "The variables must follow a Gaussian distribution",
        "The variables are independent and bounded in an interval [a, b]",
        "The sample size must be smaller than 50",
        "The mean must equal zero"
      ],
      "answer": 1,
      "explain": "Hoeffding applies to any independent bounded variables, not just Gaussians or zero-mean variables. Those bounds allow exponential decay in n times t squared."
    },
    {
      "q": "In the worked example with n = 200 fair coin flips and t = 0.1, which two-sided bound is tightest?",
      "options": [
        "Markov's inequality at 0.833",
        "Chebyshev's inequality at 0.125",
        "They give the exact same value",
        "Hoeffding's inequality at 0.0366"
      ],
      "answer": 3,
      "explain": "At n = 200 and t = 0.1, Hoeffding gives 0.0366, which is over three times tighter than Chebyshev's 0.125. Markov (0.833) is both looser and only for the upper tail."
    },
    {
      "q": "If you double the sample size n while keeping everything else fixed, how does Chebyshev's bound change?",
      "options": [
        "It drops by half",
        "It drops by a factor of four",
        "It drops exponentially",
        "It stays the same"
      ],
      "answer": 0,
      "explain": "The variance of the sample average is sigma squared divided by n, so doubling n halves the Chebyshev bound. Quadratic and exponential decay happen when you change t or use Hoeffding."
    },
    {
      "q": "Why does Chebyshev give a tighter bound than Hoeffding at n = 50 and t = 0.1 in our example?",
      "options": [
        "Hoeffding is invalid for coin flips",
        "The exact binomial probability exceeds Hoeffding",
        "For small n times t squared, the factor of 2 in front of the exponential makes Hoeffding conservative",
        "Markov's inequality failed"
      ],
      "answer": 2,
      "explain": "At n = 50 and t = 0.1, n times t squared is only 0.5, so 2 times exp(-1) equals 0.73576, which is larger than Chebyshev's 0.5. Hoeffding wins decisively once n times t squared grows."
    }
  ]
}
```
