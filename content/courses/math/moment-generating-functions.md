---
title: "Moment-generating functions"
summary: "A moment-generating function packs every moment of a random variable into one curve, turning sums of independent variables into simple multiplication."
---

Finding the mean of a random variable is straightforward, and finding the variance takes a little more work. What if you need the third or fourth moment, or the exact distribution of a sum of independent variables? A moment-generating function wraps every moment into a single smooth curve. Differentiate it at zero to read off the moments, or multiply two curves to add two independent variables.

Drag left and right in the sketch below to move the parameter $t$ for a biased coin that lands heads with probability $p = 0.4$. The blue curve is the exact moment-generating function $M_X(t)$. The teal line is its linear Taylor approximation at $t = 0$, whose slope is the mean $0.4$. The orange curve adds the quadratic term, capturing the second moment.

```p5
// @title Moment-generating function and its Taylor approximations
// @height 340
// @caption Drag left and right to move t. Near t = 0, the linear slope gives the mean and the curvature gives the second moment.
function sketch(p, size) {
  var tSel = 0.8;
  var tMin = -1.2, tMax = 1.2;
  var yMin = 0, yMax = 2.2;
  function mgf(t) { return 0.6 + 0.4 * Math.exp(t); }
  function lin(t) { return 1 + 0.4 * t; }
  function quad(t) { return 1 + 0.4 * t + 0.2 * t * t; }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { update(); };
  p.mouseDragged = function () { update(); };
  function update() {
    tSel = p.constrain(p.map(p.mouseX, 56, p.width - 24, tMin, tMax), tMin, tMax);
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 24, T = 26, B = p.height - 48;
    function X(t) { return L + ((t - tMin) / (tMax - tMin)) * (R - L); }
    function Y(v) { return B - ((v - yMin) / (yMax - yMin)) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var gv = 0; gv <= 2.01; gv += 0.5) { p.line(L, Y(gv), R, Y(gv)); }
    p.line(X(0), T, X(0), B);
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (gv = 0; gv <= 2.01; gv += 0.5) { p.text(gv.toFixed(1), L - 8, Y(gv)); }
    p.textAlign(p.CENTER, p.TOP);
    for (var tv = -1.0; tv <= 1.01; tv += 0.5) { p.text(tv.toFixed(1), X(tv), B + 6); }
    p.text("parameter t", (L + R) / 2, B + 26);

    function drawCurve(fn, r, g, b, w) {
      p.noFill();
      p.stroke(r, g, b);
      p.strokeWeight(w);
      p.beginShape();
      for (var i = 0; i <= 120; i++) {
        var t = tMin + (tMax - tMin) * (i / 120);
        p.vertex(X(t), Y(p.constrain(fn(t), yMin, yMax)));
      }
      p.endShape();
    }
    drawCurve(lin, 14, 140, 122, 1.8);
    drawCurve(quad, 255, 79, 31, 2.2);
    drawCurve(mgf, 36, 70, 216, 2.8);

    p.stroke(110, 118, 129);
    p.strokeWeight(1);
    p.line(X(tSel), B, X(tSel), Y(mgf(tSel)));
    p.noStroke();
    p.fill(36, 70, 216);
    p.circle(X(tSel), Y(mgf(tSel)), 9);
    p.fill(255, 79, 31);
    p.circle(X(tSel), Y(p.constrain(quad(tSel), yMin, yMax)), 7);
    p.fill(14, 140, 122);
    p.circle(X(tSel), Y(p.constrain(lin(tSel), yMin, yMax)), 7);

    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("t = " + tSel.toFixed(2) + "   slope M'(t) = " + (0.4 * Math.exp(tSel)).toFixed(3), L + 10, T + 4);
    p.fill(36, 70, 216);
    p.text("exact M(t) = " + mgf(tSel).toFixed(3), L + 10, T + 24);
    p.fill(255, 79, 31);
    p.text("quadratic approx = " + quad(tSel).toFixed(3), L + 10, T + 44);
    p.fill(14, 140, 122);
    p.text("linear approx = " + lin(tSel).toFixed(3), L + 10, T + 64);
  };
}
```

## The idea

Start with the Taylor series of the exponential function: $e^{tX} = 1 + tX + \frac{t^2 X^2}{2!} + \frac{t^3 X^3}{3!} + \dots$. If you take the expected value of both sides, the power of $t^k / k!$ sits right next to the $k$-th moment $\mathbb{E}[X^k]$.

That gives the moment-generating function two big advantages. First, taking the $k$-th derivative with respect to $t$ and plugging in $t = 0$ cancels all earlier terms and kills all later terms, leaving exactly $\mathbb{E}[X^k]$. Look at the sketch near $t = 0$: the curve always crosses $1$, its slope matches the teal line (the mean), and its bend matches the orange curve (determined by the second moment).

Second, exponentials turn sums into products: $e^{t(X + Y)} = e^{tX} e^{tY}$. When $X$ and $Y$ are independent, the expectation of the product splits into the product of the expectations. So the MGF of a sum of independent variables is simply the product of their individual MGFs. That is often far easier than convolving distributions by hand.

One caveat is worth keeping in mind: not every distribution has a finite MGF near zero. Heavy-tailed distributions where $\mathbb{E}[e^{tX}]$ diverges fail this test, so statisticians switch to the characteristic function $\mathbb{E}[e^{itX}]$ instead.

## The formula

For a random variable $X$ and real parameter $t$ in an interval around $0$, the **moment-generating function** is:

$$
M_X(t) = \mathbb{E}[e^{tX}]
$$

Here $M_X(t)$ is the MGF evaluated at $t$, $\mathbb{E}$ denotes expectation, and $e$ is Euler's number.

Differentiating $k$ times at $t = 0$ recovers the $k$-th moment:

$$
\mathbb{E}[X^k] = \left.\frac{d^k}{dt^k} M_X(t)\right|_{t=0}
$$

Here $k$ is a positive integer, $\frac{d^k}{dt^k}$ is the $k$-th derivative with respect to $t$, and $|_{t=0}$ means evaluate at $t = 0$.

For independent random variables $X$ and $Y$, the MGF multiplies:

$$
M_{X + Y}(t) = M_X(t) M_Y(t)
$$

You can also plug the MGF into Markov's inequality on $e^{tX}$ for any $t > 0$ to get the **Chernoff bound**:

$$
P(X \ge a) \le e^{-ta} M_X(t)
$$

Here $a$ is the threshold you want to bound, and choosing the $t > 0$ that minimizes the right side yields an exponentially tight tail bound.

## The worked example

Let $X$ be a biased coin: $X = 1$ with probability $0.4$, and $X = 0$ with probability $0.6$. Its MGF is:

$$
M_X(t) = 0.6 e^{0} + 0.4 e^{t} = 0.6 + 0.4 e^{t}
$$

- **Value at zero.** $M_X(0) = 0.6 + 0.4 = 1.0$.
- **First derivative.** $M_X'(t) = 0.4 e^{t}$, so $M_X'(0) = 0.4 = \mathbb{E}[X]$.
- **Second derivative.** $M_X''(t) = 0.4 e^{t}$, so $M_X''(0) = 0.4 = \mathbb{E}[X^2]$. The variance is $0.4 - 0.4^2 = 0.24$.
- **Approximation check at $t = 1.0$.** The exact value is $M_X(1) = 0.6 + 0.4 e = 1.687$. The linear approximation $1 + 0.4 t$ gives $1.4$, and the quadratic approximation $1 + 0.4 t + 0.2 t^2$ gives $1.6$.

Now let $S = X_1 + X_2 + X_3$ be the sum of $n = 3$ independent copies of this coin. Because MGFs multiply:

$$
M_S(t) = (0.6 + 0.4 e^{t})^3 = 0.216 + 0.432 e^{t} + 0.288 e^{2t} + 0.064 e^{3t}
$$

The coefficients $0.216, 0.432, 0.288, 0.064$ are the exact $\text{Binomial}(3, 0.4)$ probabilities for $S = 0, 1, 2, 3$. Differentiating gives $\mathbb{E}[S] = 1.2$, $\mathbb{E}[S^2] = 2.16$, and $\operatorname{Var}(S) = 2.16 - 1.2^2 = 0.72$.

Finally, apply the Chernoff bound to $P(S \ge 3)$ using $t = 1.0$: $e^{-3} M_S(1) = 0.239$, which safely sits above the exact probability $0.4^3 = 0.064$. Optimizing $t$ for $P(S \ge 2.5)$ gives $t = 2.015$ and a bound of $0.303$.

## Code

This script computes the derivatives numerically, expands the sum probabilities, checks the Chernoff bound, and confirms the mean and variance by simulation.

```python
import math
import numpy as np

p, q = 0.4, 0.6

def M_single(t):
    return q + p * math.exp(t)

h = 1e-4
m0 = M_single(0.0)
m1 = (M_single(h) - M_single(-h)) / (2 * h)
m2 = (M_single(h) - 2 * M_single(0.0) + M_single(-h)) / (h ** 2)
print("Single Bernoulli(0.4): M(0)=", round(m0, 3), "E[X]=", round(m1, 3),
      "E[X^2]=", round(m2, 3), "Var=", round(m2 - m1 ** 2, 3))

t_val = 1.0
print("At t=1.0: exact=", round(M_single(t_val), 3),
      "linear=", round(1 + m1 * t_val, 3),
      "quadratic=", round(1 + m1 * t_val + 0.5 * m2 * t_val ** 2, 3))

n = 3
def M_sum(t):
    return M_single(t) ** n

s1 = (M_sum(h) - M_sum(-h)) / (2 * h)
s2 = (M_sum(h) - 2 * M_sum(0.0) + M_sum(-h)) / (h ** 2)
probs = [math.comb(n, k) * (p ** k) * (q ** (n - k)) for k in range(n + 1)]
print("Sum S (n=3): E[S]=", round(s1, 3), "E[S^2]=", round(s2, 3),
      "Var(S)=", round(s2 - s1 ** 2, 3))
print("Expansion coeffs:", [round(x, 3) for x in probs])

print("Chernoff P(S>=3) at t=1.0:", round(math.exp(-3.0) * M_sum(1.0), 3),
      "exact:", round(probs[3], 3))

a = 2.5
t_opt = math.log((a * q) / ((n - a) * p))
print("Optimal t for P(S>=2.5):", round(t_opt, 3),
      "bound:", round(math.exp(-a * t_opt) * M_sum(t_opt), 3))

rng = np.random.default_rng(0)
draws = rng.binomial(n, p, size=10000)
print("Simulated E[S]=", round(float(draws.mean()), 3),
      "Var(S)=", round(float(draws.var()), 3))
```

## Where this shows up in LLMs

Take the natural logarithm of an MGF and you get the cumulant-generating function, which is the exact mathematical twin of the log-partition function $\log \sum_i e^{z_i}$ inside a softmax layer. Its first derivative with respect to the logits gives the softmax probabilities (expected one-hot token vector), and its second derivative gives their covariance, which is why cross-entropy gradients simplify so cleanly. Chernoff bounds built from MGFs also power Hoeffding-style guarantees for evaluation sets and generalization error.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What do you get by taking the second derivative of M_X(t) and setting t = 0?",
      "options": [
        "The variance Var(X)",
        "The second raw moment E[X^2]",
        "The standard deviation of X",
        "The probability P(X = 2)"
      ],
      "answer": 1,
      "explain": "The k-th derivative at t = 0 gives the k-th raw moment E[X^k]. To get the variance, you must subtract E[X]^2 from E[X^2]."
    },
    {
      "q": "If X and Y are independent random variables, what is M_{X+Y}(t)?",
      "options": [
        "M_X(t) + M_Y(t)",
        "M_X(t) / M_Y(t)",
        "M_X(t) times M_Y(t)",
        "M_X(M_Y(t))"
      ],
      "answer": 2,
      "explain": "Because e^{t(X+Y)} equals e^{tX} e^{tY}, independence splits the expectation into the product M_X(t) M_Y(t). Adding the MGFs is a common mistake."
    },
    {
      "q": "In the worked example with S = X1 + X2 + X3 for Bernoulli(0.4) coins, what is the coefficient of e^{2t} in M_S(t)?",
      "options": [
        "0.288, which equals P(S = 2)",
        "0.432, which equals P(S = 1)",
        "0.72, which equals Var(S)",
        "0.064, which equals P(S = 3)"
      ],
      "answer": 0,
      "explain": "Expanding (0.6 + 0.4 e^t)^3 puts 0.288 in front of e^{2t}, matching the binomial probability of getting exactly two heads out of three."
    },
    {
      "q": "How does the Chernoff bound follow from Markov's inequality?",
      "options": [
        "Apply Chebyshev's inequality to the MGF",
        "Differentiate the MGF until it reaches zero",
        "Set t = 0 in the MGF",
        "Apply Markov's inequality to the positive variable e^{tX} for t > 0"
      ],
      "answer": 3,
      "explain": "Since e^{tX} is always positive and strictly increasing for t > 0, the event X >= a is identical to e^{tX} >= e^{ta}. Markov gives P(e^{tX} >= e^{ta}) <= e^{-ta} E[e^{tX}]."
    }
  ]
}
```
