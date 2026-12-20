---
title: "Gaussian distributions"
summary: "The bell curve describes many natural values and the noise models behind training. Its mean and variance set its shape."
---

Measure the heights of a thousand adults and plot them. Most sit near the middle, and fewer sit far out in either tail. The same shape turns up in measurement errors, sensor noise, and the random numbers used to start a neural network. The Gaussian, or normal, distribution is the standard model for that bell shape, and it is one of the most used distributions in machine learning.

Drag across the canvas to move the mean, and drag up or down to change the standard deviation. The blue area is the chance of landing within one standard deviation of the mean. The orange area is the chance of landing above $x = 1.2$, a fixed point. Watch both areas change as you move the curve.

```p5
// @title Area within one standard deviation
// @height 340
// @caption Drag left and right to move the mean. Drag up and down to change the standard deviation. Blue: within one sd of the mean. Orange: above x = 1.2.
function sketch(p, size) {
  var mu = 0.5, sd = 0.8;
  var L = 50, R = 30, XT = 1.2;
  function plotW() { return p.width - L - R; }
  function xpx(v) { return L + (v + 4) / 8 * plotW(); }
  function base() { return p.height - 50; }
  function dens(v) { return Math.exp(-0.5 * Math.pow((v - mu) / sd, 2)) / (sd * Math.sqrt(2 * Math.PI)); }
  function ypx(d) { return base() - d / 1.33 * (p.height - 110); }
  function area(a, b) {
    var n = 400, h = (b - a) / n, s = 0;
    for (var i = 0; i <= n; i++) s += (i === 0 || i === n ? 0.5 : 1) * dens(a + i * h);
    return s * h;
  }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mouseDragged = function () {
    mu = Math.max(-3, Math.min(3, (p.mouseX - L) / plotW() * 8 - 4));
    sd = 0.3 + 1.7 * Math.max(0, Math.min(1, (base() - p.mouseY) / (base() - 60)));
  };
  p.draw = function () {
    p.background(250, 250, 251);
    p.noStroke(); p.fill(36, 70, 216, 70);
    p.beginShape();
    p.vertex(xpx(mu - sd), base());
    for (var i = 0; i <= 100; i++) { var x = mu - sd + 2 * sd * i / 100; p.vertex(xpx(x), ypx(dens(x))); }
    p.vertex(xpx(mu + sd), base());
    p.endShape(p.CLOSE);
    p.fill(255, 79, 31, 90);
    p.beginShape();
    p.vertex(xpx(XT), base());
    for (var j = 0; j <= 100; j++) { var y = XT + (4 - XT) * j / 100; p.vertex(xpx(y), ypx(dens(y))); }
    p.vertex(xpx(4), base());
    p.endShape(p.CLOSE);
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(L, base(), L + plotW(), base());
    p.noFill(); p.stroke(20, 24, 31); p.strokeWeight(2.5);
    p.beginShape();
    for (var k = 0; k <= 200; k++) { var v = -4 + 8 * k / 200; p.vertex(xpx(v), ypx(dens(v))); }
    p.endShape();
    p.stroke(255, 79, 31, 150); p.strokeWeight(1.5);
    p.line(xpx(XT), base(), xpx(XT), ypx(dens(XT)));
    p.stroke(14, 140, 122, 170);
    p.line(xpx(mu), base(), xpx(mu), ypx(dens(mu)));
    p.noStroke(); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("mean = " + mu.toFixed(2) + ", standard deviation = " + sd.toFixed(2), L, 12);
    p.fill(36, 70, 216);
    p.text("Area within one sd: " + area(mu - sd, mu + sd).toFixed(3), L, 32);
    p.fill(255, 79, 31);
    p.text("Area above x = 1.2: " + area(XT, 12).toFixed(3), L, 52);
  };
}
```

## The bell curve

A Gaussian is described by two numbers. The **mean**, written $\mu$, is the centre of the curve. The **variance**, written $\sigma^2$, measures how spread out the values are. Its square root, $\sigma$, is the **standard deviation**, which is in the same units as the data. A larger $\sigma$ gives a wider, flatter curve. Moving $\mu$ slides the whole curve left or right without changing its shape.

The density, the height of the curve at a point $x$, is

$$
f(x) = \frac{1}{\sigma\sqrt{2\pi}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)
$$

Here $\exp$ is the exponential function, $\pi$ is the circle constant, and the exponent is negative, so the curve falls off as $x$ moves away from $\mu$. The total area under the curve is 1, so the area over any range is a probability.

## The 68-95-99.7 rule

For any Gaussian, the chance of landing within one standard deviation of the mean is about 68 percent, within two is about 95 percent, and within three is about 99.7 percent. This is a useful rule of thumb. The exact values are 0.683, 0.954 and 0.997, and the rule holds only for Gaussians, not for every bell-shaped distribution.

## Standardising to a z-score

You can turn any Gaussian into the standard one, with mean 0 and standard deviation 1. Subtract the mean and divide by the standard deviation:

$$
z = \frac{x - \mu}{\sigma}
$$

The value $z$ is the number of standard deviations $x$ sits from the mean. Once you have $z$, you look up the probability in the standard normal table, or call a function for it. Written $\Phi(z)$, this is the chance of a value at or below $z$.

## The worked example

Take $\mu = 0.5$, $\sigma = 0.8$, and the point $x = 1.2$.

- The z-score is $z = (1.2 - 0.5) / 0.8 = 0.7 / 0.8 = 0.875$. So $x$ is about 0.9 standard deviations above the mean. It lies inside the blue band, since $0.875$ is less than 1.
- The probability at or below $x$ is $\Phi(0.875) \approx 0.809$. The tail above $x$ is $1 - 0.809 = 0.191$, which is the orange area in the sketch.
- The density at $x$ is $f(1.2) = \frac{1}{0.8\sqrt{2\pi}}\exp(-0.875^2 / 2) = 0.4987 \times 0.6819 \approx 0.340$.

The density is not a probability. The peak of this curve is $1/(0.8\sqrt{2\pi}) \approx 0.499$, so the height 0.340 at $x = 1.2$ is about 68 percent of the peak. Heights are in units of $1/x$ and can be larger than 1 for narrow curves. Only areas give probabilities.

## The multivariate Gaussian

Real data has many features at once. A multivariate Gaussian describes a vector of values, $\mathbf{x}$. Its mean is a vector, $\boldsymbol{\mu}$, one entry per feature. Its spread is a **covariance matrix**, $\Sigma$, with the variance of each feature on the diagonal and the covariance between each pair of features off the diagonal. A positive covariance means two features tend to rise together. The density is

$$
p(\mathbf{x}) = \frac{1}{(2\pi)^{d/2}\,|\Sigma|^{1/2}}\exp\!\left(-\tfrac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^{\top}\Sigma^{-1}(\mathbf{x}-\boldsymbol{\mu})\right)
$$

Here $d$ is the number of features, $|\Sigma|$ is the determinant of the covariance matrix, and $\Sigma^{-1}$ is its inverse. The exponent measures how far $\mathbf{x}$ is from the mean, stretched by the covariance, so the contours of equal density are ellipses tilted to match the correlations.

## Why Gaussians show up in ML

A Gaussian is the default noise model. If you assume the errors in a regression are Gaussian, then minimising squared error is the same as finding the most likely parameters. Diffusion models add Gaussian noise to data step by step and learn to undo it. Variational autoencoders put a Gaussian prior on their hidden codes.

Gaussians also set the starting point for training. Many networks draw their initial weights from a zero-mean Gaussian. He initialization, for example, uses a standard deviation of $\sqrt{2/n}$, where $n$ is the number of inputs to a layer. This keeps the size of the signal roughly stable from layer to layer at the start of training.

## Try it in Python

This reproduces the worked example and checks it against a seeded sample.

```python
import math
import numpy as np
from scipy.stats import norm

mu, sigma, x = 0.5, 0.8, 1.2

z = (x - mu) / sigma
print("z-score:", round(z, 3))
print("P(X <= x):", round(norm.cdf(z), 3))
print("P(X > x):", round(norm.sf(z), 3))

# The density by hand, then with scipy
density = math.exp(-0.5 * z**2) / (sigma * math.sqrt(2 * math.pi))
print("density by hand:", round(density, 3))
print("density from scipy:", round(norm.pdf(x, loc=mu, scale=sigma), 3))

# Empirical check: draw 100,000 seeded samples
rng = np.random.default_rng(0)
samples = rng.normal(mu, sigma, size=100000)
print("sample share above x:", round(np.mean(samples > x), 3))
print("sample share within one sd:", round(np.mean(np.abs(samples - mu) <= sigma), 3))
```

## Where this shows up in LLMs

Gaussians appear throughout modern models, often without being named. Initialization schemes draw weights from them, and diffusion image generators are trained to predict Gaussian noise added to images. Embedding models often compare vectors that are assumed to cluster around Gaussian centres. Knowing the shape of the bell, and what its mean and variance control, helps you read these designs.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A Gaussian has mean 0.5 and standard deviation 0.8. What is the z-score of x = 1.2?",
      "options": ["0.7", "0.875", "1.5", "0.4"],
      "answer": 1,
      "explain": "Subtract the mean to get 0.7, then divide by the standard deviation 0.8 to get 0.875. The value 0.7 is the distance, not the z-score, because the z-score is in units of standard deviations."
    },
    {
      "q": "Roughly what share of a Gaussian's values lie within two standard deviations of the mean?",
      "options": ["About 68 percent", "About 99.7 percent", "About 50 percent", "About 95 percent"],
      "answer": 3,
      "explain": "The 68-95-99.7 rule gives about 95 percent within two standard deviations. The 68 percent figure is for one standard deviation, and 99.7 percent is for three."
    },
    {
      "q": "Why is the density at x = 1.2 (about 0.340) not the probability that X equals 1.2?",
      "options": ["The density is a height, and only areas under the curve give probabilities", "Probabilities must be whole numbers", "The density is always negative", "Densities cannot exceed 1"],
      "answer": 0,
      "explain": "A density gives height, and a probability is an area under the curve. For a continuous variable, the chance of exactly one value is zero, so you need a range to get a probability. The claim that densities cannot exceed 1 is false for narrow curves."
    },
    {
      "q": "In the multivariate Gaussian, what does the covariance matrix describe?",
      "options": ["The number of features", "The mean of each feature", "The spread of each feature and how pairs of features move together", "The total area under the curve"],
      "answer": 2,
      "explain": "The diagonal holds each feature's variance, and the off-diagonal entries hold covariances between pairs. The mean is a separate vector, and the number of features is d."
    }
  ]
}
```
