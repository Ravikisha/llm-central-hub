---
title: "Gaussian mixtures and EM"
summary: "Model overlapping clusters as a blend of bell curves and alternate soft assignments with parameter updates using the Expectation-Maximisation algorithm."
---

K-means assigns every point cleanly to one cluster and assumes clusters are roughly spherical and equally wide. Real data often overlaps, with one tight group sitting right beside a wide, fuzzy group. A **Gaussian mixture model** (GMM) treats the data as a weighted sum of bell curves, and the **Expectation-Maximisation (EM)** algorithm fits their centres, widths, and weights with soft probabilities instead of hard labels.

## Step through E and M on four points

Press **s** (or click anywhere in the sketch) to alternate the two steps of EM on the four points $x = [1, 2, 8, 9]$ from our worked example. The **E-step** colours each point by its soft responsibility (a blend of cobalt for curve 1 and teal for curve 2). The **M-step** moves the curves' means, spreads, and weights to match those soft counts. Press **r** to reset to the starting guesses and watch the log-likelihood climb without ever falling.

```p5
// @title Step through EM on a 1D Gaussian mixture
// @height 340
// @caption Click or press s to alternate E-step and M-step. Press r to reset.
function sketch(p, size) {
  var xs = [1, 2, 8, 9];
  var pi, mu, vr, gamma, phase, iter;

  function reset() {
    pi = [0.5, 0.5];
    mu = [0.0, 5.0];
    vr = [4.0, 4.0];
    gamma = [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]];
    phase = "E";
    iter = 0;
  }
  function pdf(x, m, v) {
    return (1 / Math.sqrt(2 * Math.PI * v)) * Math.exp(-((x - m) * (x - m)) / (2 * v));
  }
  function logLik() {
    var ll = 0;
    for (var i = 0; i < xs.length; i++) {
      ll += Math.log(pi[0] * pdf(xs[i], mu[0], vr[0]) + pi[1] * pdf(xs[i], mu[1], vr[1]));
    }
    return ll;
  }
  function step() {
    var i;
    if (phase === "E") {
      for (i = 0; i < xs.length; i++) {
        var w0 = pi[0] * pdf(xs[i], mu[0], vr[0]);
        var w1 = pi[1] * pdf(xs[i], mu[1], vr[1]);
        var s = w0 + w1;
        gamma[i] = [w0 / s, w1 / s];
      }
      phase = "M";
    } else {
      var n0 = 0, n1 = 0, s0 = 0, s1 = 0;
      for (i = 0; i < xs.length; i++) {
        n0 += gamma[i][0]; n1 += gamma[i][1];
        s0 += gamma[i][0] * xs[i]; s1 += gamma[i][1] * xs[i];
      }
      pi = [n0 / xs.length, n1 / xs.length];
      mu = [s0 / n0, s1 / n1];
      var v0 = 0, v1 = 0;
      for (i = 0; i < xs.length; i++) {
        v0 += gamma[i][0] * (xs[i] - mu[0]) * (xs[i] - mu[0]);
        v1 += gamma[i][1] * (xs[i] - mu[1]) * (xs[i] - mu[1]);
      }
      vr = [Math.max(0.08, v0 / n0), Math.max(0.08, v1 / n1)];
      phase = "E";
      iter++;
    }
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
    reset();
  };
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) step();
  };
  p.keyPressed = function () {
    if (p.key === "s" || p.key === "S") step();
    if (p.key === "r" || p.key === "R") reset();
  };

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 44, R = p.width - 28, T = 72, B = p.height - 46;
    function X(v) { return L + ((v + 2) / 13) * (R - L); }
    function Y(d) { return B - (d / 0.5) * (B - T); }

    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(L, B, R, B);
    for (var tick = 0; tick <= 10; tick += 2) p.line(X(tick), T, X(tick), B);

    // Component 1 and 2 weighted curves
    p.noFill(); p.strokeWeight(2.5);
    p.stroke(36, 70, 216); p.beginShape();
    for (var xv = -2; xv <= 11; xv += 0.1) p.vertex(X(xv), Y(Math.min(0.5, pi[0] * pdf(xv, mu[0], vr[0]))));
    p.endShape();
    p.stroke(14, 140, 122); p.beginShape();
    for (xv = -2; xv <= 11; xv += 0.1) p.vertex(X(xv), Y(Math.min(0.5, pi[1] * pdf(xv, mu[1], vr[1]))));
    p.endShape();

    // Data points with responsibility bar above
    for (var i = 0; i < xs.length; i++) {
      var px = X(xs[i]);
      var r0 = gamma[i][0];
      p.stroke(255, 79, 31); p.strokeWeight(1.5);
      p.fill(Math.round(36 * r0 + 14 * (1 - r0)), Math.round(70 * r0 + 140 * (1 - r0)), Math.round(216 * r0 + 122 * (1 - r0)));
      p.circle(px, B, 12);
      p.noStroke(); p.fill(110, 118, 129); p.textSize(13); p.textAlign(p.CENTER, p.BOTTOM);
      p.text(r0.toFixed(2), px, B - 12);
    }

    p.noStroke(); p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("Round " + iter + "   |   Next: " + (phase === "E" ? "E-step (responsibilities)" : "M-step (update curves)") + "   |   Log-lik: " + logLik().toFixed(3), 16, 14);
    p.fill(36, 70, 216);
    p.text("Curve 1: mu=" + mu[0].toFixed(2) + ", var=" + vr[0].toFixed(2) + ", pi=" + pi[0].toFixed(2), 16, 36);
    p.fill(14, 140, 122);
    p.text("Curve 2: mu=" + mu[1].toFixed(2) + ", var=" + vr[1].toFixed(2) + ", pi=" + pi[1].toFixed(2), 290, 36);
    p.fill(110, 118, 129); p.textAlign(p.CENTER, p.TOP);
    for (tick = 0; tick <= 10; tick += 2) p.text(tick, X(tick), B + 12);
  };
}
```

## The idea

Imagine generating data in two steps: first pick a bell curve $k$ with probability $\pi_k$, then draw a point $x_i$ from that bell curve's mean $\mu_k$ and variance $\sigma_k^2$. If someone told you which curve produced each point, fitting the means and variances would be simple weighted averages. The catch is that the curve labels are hidden.

**EM** breaks the chicken-and-egg problem by alternating two simple moves:

- **Expectation (E-step).** Hold the bell curves fixed and compute each point's **responsibility** $\gamma_{ik}$: the probability that curve $k$ generated point $x_i$.
- **Maximisation (M-step).** Hold those soft responsibilities fixed and update each curve's mixing weight $\pi_k$, mean $\mu_k$, and variance $\sigma_k^2$ as responsibility-weighted averages.

Think of GMMs as a soft, flexible cousin of k-means. Where k-means assigns each point to exactly one cluster and treats every cluster as equally wide, a GMM shares borderline points across clusters and lets each cluster learn its own weight and spread.

## The formulas

For a one-dimensional mixture of $K$ Gaussians, the probability density of a point $x$ is:

$$
p(x) = \sum_{k=1}^{K} \pi_k \, \mathcal{N}\!\left(x \mid \mu_k, \sigma_k^2\right), \qquad \mathcal{N}\!\left(x \mid \mu, \sigma^2\right) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)
$$

Here $\pi_k$ is the mixing weight of component $k$ (summing to 1), $\mu_k$ is its mean, and $\sigma_k^2$ is its variance. The E-step computes responsibilities and the M-step updates the parameters using effective cluster size $N_k = \sum_{i=1}^{n} \gamma_{ik}$:

$$
\gamma_{ik} = \frac{\pi_k \, \mathcal{N}(x_i \mid \mu_k, \sigma_k^2)}{\sum_{j=1}^{K} \pi_j \, \mathcal{N}(x_i \mid \mu_j, \sigma_j^2)}, \qquad \pi_k = \frac{N_k}{n}, \qquad \mu_k = \frac{1}{N_k}\sum_{i=1}^{n}\gamma_{ik}x_i, \qquad \sigma_k^2 = \frac{1}{N_k}\sum_{i=1}^{n}\gamma_{ik}(x_i - \mu_k)^2
$$

Every full E-M cycle is guaranteed to increase (or keep equal) the total **log-likelihood** $\sum_{i=1}^{n} \ln p(x_i)$, stopping at a local maximum.

## Worked example

Use the four points $x = [1, 2, 8, 9]$ with $K = 2$. Start from $\pi = [0.5, 0.5]$, $\mu = [0.0, 5.0]$, and variances $\sigma^2 = [4.0, 4.0]$. The initial log-likelihood is $-12.398$.

**Iteration 1, E-step.** Evaluate $\pi_k \mathcal{N}(x_i \mid \mu_k, \sigma_k^2)$ for each point and normalise each row:

| point $x_i$ | $\pi_1 \mathcal{N}_1(x_i)$ | $\pi_2 \mathcal{N}_2(x_i)$ | $\gamma_{i1}$ | $\gamma_{i2}$ |
| --- | --- | --- | --- | --- |
| 1 | 0.0880 | 0.0135 | 0.867 | 0.133 |
| 2 | 0.0605 | 0.0324 | 0.651 | 0.349 |
| 8 | 0.0000 | 0.0324 | 0.001 | 0.999 |
| 9 | 0.0000 | 0.0135 | 0.000 | 1.000 |

Notice how $x = 2$ sits between the two starting means, so component 1 takes $0.651$ of it and component 2 takes $0.349$.

**Iteration 1, M-step.** Sum the responsibilities to get $N_1 = 1.52$ and $N_2 = 2.48$. That updates the mixing weights to $\pi = [0.38, 0.62]$, the means to $\mu = [1.435, 7.184]$, and the variances to $\sigma^2 = [0.285, 7.425]$. The log-likelihood jumps from $-12.398$ to $-8.355$.

Continuing for three more iterations tightens the two curves cleanly around each pair: iteration 2 reaches log-likelihood $-7.189$, iteration 3 reaches $-5.677$, and iteration 4 settles at $\pi = [0.5, 0.5]$, $\mu = [1.5, 8.5]$, $\sigma^2 = [0.25, 0.25]$, and log-likelihood $-5.676$.

## Code

This Python script reproduces the starting log-likelihood, the first E-step table, and all four M-step iterations.

```python
import numpy as np

x = np.array([1.0, 2.0, 8.0, 9.0])
pi = np.array([0.5, 0.5])
mu = np.array([0.0, 5.0])
var = np.array([4.0, 4.0])

def gauss_pdf(vals, m, v):
    return (1.0 / np.sqrt(2.0 * np.pi * v)) * np.exp(-((vals - m) ** 2) / (2.0 * v))

def log_likelihood(vals, pi, mu, var):
    total = sum(pi[k] * gauss_pdf(vals, mu[k], var[k]) for k in range(len(pi)))
    return float(np.sum(np.log(total)))

print("initial ll:", round(log_likelihood(x, pi, mu, var), 3))

for it in range(1, 5):
    weighted = np.column_stack([pi[k] * gauss_pdf(x, mu[k], var[k]) for k in range(2)])
    gamma = weighted / weighted.sum(axis=1, keepdims=True)
    if it == 1:
        for xi, wr, gr in zip(x, weighted, gamma):
            print(f"x={xi:.0f}: weighted=({wr[0]:.4f}, {wr[1]:.4f}), gamma=({gr[0]:.3f}, {gr[1]:.3f})")
    N_k = gamma.sum(axis=0)
    pi = N_k / len(x)
    mu = (gamma * x[:, None]).sum(axis=0) / N_k
    var = (gamma * (x[:, None] - mu[None, :]) ** 2).sum(axis=0) / N_k
    print(f"iter {it}: N={np.round(N_k, 3).tolist()}, pi={np.round(pi, 3).tolist()}, mu={np.round(mu, 3).tolist()}, var={np.round(var, 3).tolist()}, ll={log_likelihood(x, pi, mu, var):.3f}")
```

## Where this shows up in LLMs

EM was formalised in Dempster, Laird and Rubin, "Maximum likelihood from incomplete data via the EM algorithm" (1977), and its soft-assignment pattern reappears across probabilistic ML. In LLM workflows, GMMs are used to cluster embedding vectors when topics overlap (letting a single document hold soft membership in two themes instead of one) and to flag low-density outliers in synthetic or retrieved data.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What does the responsibility gamma_{ik} represent in the E-step?",
      "options": [
        "The Euclidean distance between point i and the origin",
        "The hard integer label assigned permanently to point i",
        "The probability that component k generated point i under the current curves",
        "The total number of components K"
      ],
      "answer": 2,
      "explain": "Responsibilities are soft posterior weights summing to 1 across components for each point, measuring how strongly each bell curve explains that point."
    },
    {
      "q": "In the first E-step of the worked example, why is x = 2 split roughly 0.651 to 0.349 instead of 1.0 to 0.0?",
      "options": [
        "Both bell curves have meaningful density at x = 2 under the starting means 0 and 5 and variance 4",
        "EM forces every point to share at least 30% with the second cluster",
        "The mixing weights pi were unequal at the start",
        "The variance was updated before the E-step"
      ],
      "answer": 0,
      "explain": "At x = 2, curve 1 gives weighted density 0.0605 and curve 2 gives 0.0324, so normalising gives 0.651 and 0.349."
    },
    {
      "q": "What happens to the log-likelihood across consecutive EM iterations?",
      "options": [
        "It drops monotonically toward zero",
        "It stays equal to the initial value until the last step",
        "It alternates between increasing on the E-step and decreasing on the M-step",
        "It increases or stays equal at every full iteration until reaching a local maximum"
      ],
      "answer": 3,
      "explain": "In the worked example it climbed from -12.398 to -8.355 to -7.189 to -5.677 to -5.676. EM never lowers the log-likelihood, though like k-means it can stop at a local optimum."
    },
    {
      "q": "Compared with k-means, what extra flexibility does a Gaussian mixture model provide?",
      "options": [
        "It never needs the number of clusters K chosen in advance",
        "It gives soft cluster memberships and lets each cluster learn its own weight and variance",
        "It finds the global optimum regardless of starting guesses",
        "It only works on labelled datasets"
      ],
      "answer": 1,
      "explain": "GMMs model overlapping clusters with soft responsibilities, mixing weights pi_k, and distinct variances (or covariance matrices), though they still require choosing K and can hit local maxima."
    }
  ]
}
```
