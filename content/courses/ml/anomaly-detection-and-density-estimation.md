---
title: "Anomaly detection and density estimation"
summary: "Estimate how common normal points look under a probability density, then flag rare, low-density inputs as anomalies."
---

Suppose you monitor a service where almost every request behaves normally, and failures are rare, varied, and hard to label in advance. Standard supervised classification struggles because you rarely have enough examples of every failure mode. Density estimation flips the question around: learn what normal data looks like as a probability density $p(x)$, then flag any new input whose density falls below a threshold.

Drag left and right in the sketch below to slide the orange test latency along the curve fitted to five normal requests (mean 50 ms, standard deviation 5.657 ms). Drag up and down to raise or lower the threshold line $\tau$. Whenever the orange point drops below the dashed threshold line, it sits in the shaded tail and gets flagged as an anomaly.

```p5
// @title Gaussian density and anomaly threshold
// @height 340
// @caption Drag left or right to move the test point; drag up or down to change the threshold.
function sketch(p, size) {
  var testX = 70;
  var tau = 0.005;
  var mu = 50;
  var sd = Math.sqrt(32);
  function pdf(x) {
    return (1 / (Math.sqrt(2 * Math.PI) * sd)) * Math.exp(-((x - mu) * (x - mu)) / (2 * sd * sd));
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    var L = 58, R = p.width - 24, T = 36, B = p.height - 48;
    testX = p.constrain(p.map(p.mouseX, L, R, 25, 75), 25, 75);
    tau = p.constrain(p.map(p.mouseY, B, T, 0.001, 0.05), 0.001, 0.05);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 58, R = p.width - 24, T = 36, B = p.height - 48;
    var yMax = 0.08;
    function X(v) { return L + ((v - 25) / 50) * (R - L); }
    function Y(d) { return B - (d / yMax) * (B - T); }

    // Highlight tail regions below threshold tau
    p.noStroke();
    p.fill(255, 79, 31, 45);
    var s, d;
    for (s = 25; s < 75; s += 0.5) {
      d = pdf(s);
      if (d < tau) {
        p.rect(X(s), Y(d), (R - L) / 100 + 1, B - Y(d));
      }
    }

    // Grid and axes
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 0.08; g += 0.02) {
      p.line(L, Y(g), R, Y(g));
    }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    // Axis labels
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 0.08; g += 0.02) {
      p.text(g.toFixed(2), L - 8, Y(g));
    }
    p.textAlign(p.CENTER, p.TOP);
    for (var tick = 30; tick <= 70; tick += 10) {
      p.text(tick, X(tick), B + 6);
    }
    p.text("latency (ms)", (L + R) / 2, B + 26);

    // Threshold line
    p.stroke(255, 79, 31);
    p.strokeWeight(1.5);
    p.drawingContext.setLineDash([6, 5]);
    p.line(L, Y(tau), R, Y(tau));
    p.drawingContext.setLineDash([]);

    // Gaussian curve
    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    var px = X(25), py = Y(pdf(25));
    for (s = 25.5; s <= 75; s += 0.5) {
      var nx = X(s), ny = Y(pdf(s));
      p.line(px, py, nx, ny);
      px = nx;
      py = ny;
    }

    // Normal training dots
    var train = [42, 46, 50, 54, 58];
    p.noStroke();
    p.fill(14, 140, 122);
    for (var i = 0; i < train.length; i++) {
      p.circle(X(train[i]), B, 8);
    }

    // Test point
    var td = pdf(testX);
    var isAnom = td < tau;
    if (isAnom) { p.fill(255, 79, 31); } else { p.fill(14, 140, 122); }
    p.circle(X(testX), Y(td), 12);

    // Readout
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("x = " + testX.toFixed(1) + " ms, p(x) = " + td.toFixed(4) + ", tau = " + tau.toFixed(3), L + 10, 12);
    if (isAnom) { p.fill(255, 79, 31); } else { p.fill(14, 140, 122); }
    p.textAlign(p.RIGHT, p.TOP);
    p.text(isAnom ? "Flagged: anomaly" : "Normal", R - 4, 12);
  };
}
```

## The idea

Density-based anomaly detection works in two stages. First, fit a probability density $p(x)$ on data that is mostly normal. High density means inputs like this appear often; low density means inputs sit far from the usual cluster. Second, pick a cutoff $\tau$ and flag any new point with $p(x) < \tau$.

Two broad families estimate $p(x)$:

- **Parametric models** assume a shape. A Gaussian fits just two numbers per feature: its mean and variance. It is fast and stable on small samples, though it struggles when normal data forms multiple clusters.
- **Non-parametric models** avoid assuming one bell curve. Kernel density estimation (KDE) places a small bump (often a Gaussian) on top of every training point and averages them. A smoothing parameter called the bandwidth $h$ controls how wide each bump is. Too small a bandwidth makes spikes around single points; too large a bandwidth blurs real gaps.

Picking $\tau$ is always a precision-recall trade-off. Raising $\tau$ catches more genuine defects but also triggers more false alarms on harmless outliers. Lowering $\tau$ reduces false alarms but lets subtle anomalies slip through.

## The formulas

For one feature modelled as a Gaussian with mean $\mu$ and standard deviation $\sigma$:

$$
p(x) = \frac{1}{\sqrt{2\pi}\,\sigma} \exp\!\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)
$$

When a record has $d$ features assumed roughly independent, the joint density multiplies the per-feature densities. Multiplying many small numbers quickly underflows to zero, so systems sum log-densities instead:

$$
\ln p(\mathbf{x}) = \sum_{j=1}^{d} \ln p_j(x_j)
$$

Here $x_j$ is feature $j$ of the input vector $\mathbf{x}$, and $p_j$ is the fitted density for feature $j$.

Kernel density estimation averages $n$ Gaussian kernels of bandwidth $h$ centred at the training points $x_i$:

$$
\hat{p}(x) = \frac{1}{n} \sum_{i=1}^{n} \frac{1}{\sqrt{2\pi}\,h} \exp\!\left(-\frac{(x - x_i)^2}{2h^2}\right)
$$

Here $n$ is the number of training observations, $x_i$ is observation $i$, and $h > 0$ sets the width of each kernel bump.

## The worked example

Take five illustrative normal request latencies (in milliseconds): $[42, 46, 50, 54, 58]$. Their mean is $\mu = 50.0$, their population variance is $\sigma^2 = 32.0$, and their standard deviation is $\sigma = 5.657$. The peak density at $x = 50$ is $1 / (\sqrt{2\pi} \times 5.657) = 0.07052$.

Set the anomaly threshold to $\tau = 0.005$. Solving $p(x) = 0.005$ gives a distance of $2.301$ standard deviations from the mean, so the normal band runs from $36.986$ ms to $63.014$ ms. Now test three incoming requests:

| Request latency $x$ | Distance $|x - \mu|/\sigma$ | Gaussian $p(x)$ | Log-density $\ln p(x)$ | Decision ($\tau = 0.005$) | KDE ($h = 5$) |
|---|---|---|---|---|---|
| 52 ms | 0.354 | 0.06625 | -2.714 | normal | 0.04716 |
| 62 ms | 2.121 | 0.00743 | -4.902 | normal | 0.01702 |
| 70 ms | 3.536 | 0.00014 | -8.902 | anomaly | 0.00100 |

Notice how bandwidth $h$ shapes KDE. At the centre $x = 50$, a narrow kernel ($h = 2.0$) gives $\hat{p}(50) = 0.05072$ and $\hat{p}(70) = 0.0$. At $h = 5.0$, $\hat{p}(50) = 0.04801$ and $\hat{p}(70) = 0.001$. With an overly wide kernel ($h = 12.0$), density smears into the tail: $\hat{p}(50)$ drops to $0.02988$ while $\hat{p}(70)$ climbs to $0.00976$, hiding the outlier above $\tau = 0.005$.

Now add a second feature, normal memory usage in megabytes: $[196, 198, 200, 202, 204]$. Its mean is $200.0$, variance is $8.0$, and standard deviation is $2.828$. Assuming independence, compare three `(latency, memory)` pairs:

- `(52, 202)`: $p_{\text{lat}} = 0.06625$, $p_{\text{mem}} = 0.10985$, product $0.007278$, log-sum $-4.923$.
- `(52, 212)`: $p_{\text{lat}} = 0.06625$, $p_{\text{mem}} = 0.00002$, product $0.000001$, log-sum $-13.673$.
- `(70, 200)`: $p_{\text{lat}} = 0.00014$, $p_{\text{mem}} = 0.14105$, product $0.000019$, log-sum $-10.860$.

Both `(52, 212)` and `(70, 200)` are flagged by their sharp drop in log-density even though each looks completely normal on its other feature. Working in log-space keeps values like $-13.673$ readable instead of collapsing toward zero as more features are added.

## Try it in Python

This script reproduces every density, threshold boundary, KDE comparison, and two-feature log-sum from the worked example.

```python
import math
import numpy as np

latency = np.array([42.0, 46.0, 50.0, 54.0, 58.0])
mu, var = float(latency.mean()), float(latency.var())
sigma = math.sqrt(var)

def gaussian_pdf(x, mean, std):
    return (1.0 / (math.sqrt(2.0 * math.pi) * std)) * math.exp(-((x - mean) ** 2) / (2.0 * std ** 2))

def kde_pdf(x, data, h):
    return float(np.mean([gaussian_pdf(x, xi, h) for xi in data]))

tau = 0.005
print("latency mean:", round(mu, 3), "var:", round(var, 3), "std:", round(sigma, 3))
for x in [52.0, 62.0, 70.0]:
    p = gaussian_pdf(x, mu, sigma)
    z = abs(x - mu) / sigma
    flag = "anomaly" if p < tau else "normal"
    print(f"x={x}: z={round(z, 3)}, p={round(p, 5)}, log_p={round(math.log(p), 3)}, flag={flag}, kde_h5={round(kde_pdf(x, latency, 5.0), 5)}")

peak = 1.0 / (math.sqrt(2.0 * math.pi) * sigma)
z_thresh = math.sqrt(-2.0 * math.log(tau / peak))
print("peak:", round(peak, 5), "z_thresh:", round(z_thresh, 3),
      "band:", (round(mu - z_thresh * sigma, 3), round(mu + z_thresh * sigma, 3)))

for h in [2.0, 5.0, 12.0]:
    print(f"h={h}: kde(50)={round(kde_pdf(50.0, latency, h), 5)}, kde(70)={round(kde_pdf(70.0, latency, h), 5)}")

memory = np.array([196.0, 198.0, 200.0, 202.0, 204.0])
mu_m, var_m = float(memory.mean()), float(memory.var())
sigma_m = math.sqrt(var_m)
print("memory mean:", round(mu_m, 3), "var:", round(var_m, 3), "std:", round(sigma_m, 3))

for lx, mx in [(52.0, 202.0), (52.0, 212.0), (70.0, 200.0)]:
    pl = gaussian_pdf(lx, mu, sigma)
    pm = gaussian_pdf(mx, mu_m, sigma_m)
    print(f"({lx}, {mx}): p_lat={round(pl, 5)}, p_mem={round(pm, 5)}, joint={pl*pm:.6f}, log_joint={round(math.log(pl)+math.log(pm), 3)}")
```

## Where this shows up in LLMs

Autoregressive language models are density estimators over token sequences. By multiplying next-token probabilities (or summing their logs), a model scores how likely any piece of text is under its learned distribution. Unusually low log-likelihoods help flag garbled text, out-of-domain inputs, and potential corrupted training examples during data filtering. In retrieval pipelines, density checks over query embeddings can also spot questions that sit far outside a knowledge base before the generator answers them.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, which latency sits inside the normal band when the threshold is tau = 0.005?",
      "options": [
        "70 ms",
        "62 ms",
        "35 ms",
        "80 ms"
      ],
      "answer": 1,
      "explain": "At tau = 0.005 the normal band runs from 36.986 ms to 63.014 ms. The 62 ms request has density 0.00743, which stays above 0.005, whereas 70 ms and 35 ms sit in the tails."
    },
    {
      "q": "Why do multi-feature anomaly detectors usually sum log-densities instead of multiplying raw densities?",
      "options": [
        "Log-densities are always positive numbers",
        "Raw densities cannot be computed for Gaussian models",
        "Multiplying raw densities removes the need for a threshold",
        "Multiplying many small probabilities can underflow to zero in floating point"
      ],
      "answer": 3,
      "explain": "Taking logarithms converts products into sums, keeping scores numerically stable across many features. Log-densities for small pdf values are negative, not positive."
    },
    {
      "q": "What happens in kernel density estimation if the bandwidth h is chosen much too large?",
      "options": [
        "Density smears into the tails, making outliers look more normal",
        "Every test point gets density exactly zero",
        "Each training point becomes a narrow spike with empty gaps between them",
        "The model switches automatically to a supervised classifier"
      ],
      "answer": 0,
      "explain": "In the worked example, raising h from 5 to 12 lifts the density at 70 ms from 0.001 to 0.00976, pushing an outlier above the threshold. Overly narrow spikes happen when h is too small."
    },
    {
      "q": "Raising the density threshold tau makes an anomaly detector behave in which way?",
      "options": [
        "Fewer flags overall and fewer false alarms",
        "No change to any prediction",
        "More points flagged as anomalies, catching more defects but risking more false alarms",
        "Only points near the mean are flagged"
      ],
      "answer": 2,
      "explain": "A point is flagged whenever p(x) < tau. Raising tau widens the flagged tail regions, which increases sensitivity along with false positives."
    }
  ]
}
```
