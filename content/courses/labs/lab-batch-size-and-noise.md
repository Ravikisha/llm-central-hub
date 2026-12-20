---
title: "Lab: batch size and noise"
summary: "See how mini-batch size shrinks gradient standard error as one over the square root of B and cuts wrong-sign updates."
---

Training a neural network on the entire dataset for every weight update is usually too slow and memory-heavy. Instead, optimizers estimate the true gradient from a small random mini-batch of $B$ examples. That estimate is unbiased on average, yet any single batch can be noisy enough to point uphill.

## Hypothesis

Sampling mini-batches of size $B$ with replacement should shrink the variance of the average gradient as $1/B$, meaning the standard error shrinks as $1/\sqrt{B}$. Quadrupling $B$ should halve the spread of batch gradients and sharply lower the chance that a batch points in the wrong direction.

## Interactive experiment

Drag the horizontal slider at the bottom of the sketch to change batch size $B$ from 1 to 64. The top strip plots 32 deterministic mini-batch gradient estimates around the true gradient mean $\mu = 1.0$ (blue line). Dots that fall left of zero (dashed line) point uphill and turn orange. The lower curve shows the theoretical standard error $\sigma / \sqrt{B}$ across all batch sizes.

```p5
// @title Mini-batch gradient noise vs batch size
// @height 370
// @caption Drag the slider to change batch size B from 1 to 64.
function sketch(p, size) {
  var batchSize = 4, dragging = false, mu = 1.0, sigma = 2.0;
  var zVals = [
    -1.62, -1.34, -1.12, -0.96, -0.82, -0.71, -0.58, -0.49,
    -0.38, -0.29, -0.21, -0.13, -0.05, 0.04, 0.12, 0.19,
    0.27, 0.34, 0.42, 0.51, 0.61, 0.72, 0.84, 0.97,
    1.11, 1.28, 1.49, 1.78, -0.64, 0.08, 0.46, -0.32
  ];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateSlider() {
    var L = 56, R = p.width - 36;
    batchSize = Math.round(1 + p.constrain((p.mouseX - L) / (R - L), 0, 1) * 63);
  }
  p.mousePressed = function () {
    if (p.mouseY > p.height - 70 && p.mouseY < p.height - 10) { dragging = true; updateSlider(); }
  };
  p.mouseDragged = function () { if (dragging) updateSlider(); };
  p.mouseReleased = function () { dragging = false; };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 36, se = sigma / Math.sqrt(batchSize), snr = mu / se;
    var gMin = -3.0, gMax = 5.0, stripY = 86;
    function GX(g) { return L + ((g - gMin) / (gMax - gMin)) * (R - L); }
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(L, stripY, R, stripY);
    p.line(GX(0), 54, GX(0), 118);
    p.stroke(36, 70, 216); p.strokeWeight(2);
    p.line(GX(mu), 54, GX(mu), 118);
    p.stroke(14, 140, 122); p.strokeWeight(4);
    p.line(GX(mu - se), stripY + 20, GX(mu + se), stripY + 20);
    var wrong = 0;
    p.noStroke();
    for (var i = 0; i < zVals.length; i++) {
      var val = mu + zVals[i] * se;
      var dy = ((i % 3) - 1) * 9;
      if (val < 0) { wrong++; p.fill(255, 79, 31); } else { p.fill(36, 70, 216); }
      p.circle(GX(p.constrain(val, gMin, gMax)), stripY + dy, 7);
    }
    p.fill(110, 118, 129); p.textSize(13); p.textAlign(p.CENTER, p.TOP);
    p.text("0 (wrong sign)", GX(0), 120);
    p.fill(36, 70, 216); p.text("mu = 1.0", GX(mu), 38);
    var T = 158, B = p.height - 92, yMax = 2.2;
    function BX(b) { return L + ((b - 1) / 63) * (R - L); }
    function BY(y) { return B - (y / yMax) * (B - T); }
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    for (var gy = 0; gy <= 2; gy += 0.5) {
      p.line(L, BY(gy), R, BY(gy));
      p.noStroke(); p.fill(110, 118, 129); p.textAlign(p.RIGHT, p.CENTER);
      p.text(gy.toFixed(1), L - 8, BY(gy));
      p.stroke(20, 24, 31, 30);
    }
    p.stroke(20, 24, 31); p.line(L, B, R, B);
    p.noFill(); p.stroke(36, 70, 216); p.strokeWeight(2.5);
    p.beginShape();
    for (var b = 1; b <= 64; b++) p.vertex(BX(b), BY(sigma / Math.sqrt(b)));
    p.endShape();
    p.noStroke(); p.fill(255, 79, 31); p.circle(BX(batchSize), BY(se), 10);
    p.fill(20, 24, 31); p.textAlign(p.LEFT, p.TOP); p.textSize(13);
    p.text("B = " + batchSize + "   SE = " + se.toFixed(3) + "   SNR = " + snr.toFixed(2) + "   Wrong sign: " + wrong + "/32", L, 12);
    var sy = p.height - 42, sx = BX(batchSize);
    p.stroke(20, 24, 31, 30); p.strokeWeight(4); p.line(L, sy, R, sy);
    p.stroke(14, 140, 122); p.line(L, sy, sx, sy);
    p.noStroke(); p.fill(255, 79, 31); p.circle(sx, sy, 16);
    p.fill(110, 118, 129); p.textAlign(p.LEFT, p.TOP); p.text("B = 1 (noisy)", L, sy + 14);
    p.textAlign(p.RIGHT, p.TOP); p.text("B = 64 (steady)", R, sy + 14);
  };
}
```

## The formula

For a mini-batch gradient estimate $\hat{g}_B$ formed by averaging $B$ independent examples with per-example mean $\mu$ and standard deviation $\sigma$:

$$
\operatorname{Var}(\hat{g}_B) = \frac{\sigma^2}{B}, \qquad \operatorname{SE}(\hat{g}_B) = \frac{\sigma}{\sqrt{B}}, \qquad \operatorname{SNR}(B) = \frac{|\mu|}{\sigma / \sqrt{B}}
$$

Here $\operatorname{Var}(\hat{g}_B)$ is the variance of the mini-batch mean, $\operatorname{SE}(\hat{g}_B)$ is its standard error (the typical distance from $\mu$), and $\operatorname{SNR}(B)$ is the signal-to-noise ratio comparing the true gradient magnitude to the typical noise. Because $\operatorname{SE}$ depends on $\sqrt{B}$, you must multiply the batch size by 4 to cut the noise in half.

## Worked example

Consider an illustrative one-dimensional squared-error loss $L_i(w) = \frac{1}{2}(w - t_i)^2$ evaluated at $w = 0$, so each example has gradient $g_i = -t_i$. With population mean $\mu = 1.0$ and standard deviation $\sigma = 2.0$, the analytical formulas give:

- At $B = 1$: variance is $4 / 1 = 4.000$, standard error is $2 / \sqrt{1} = 2.000$, and SNR is $1.0 / 2.000 = 0.500$. Noise is twice as large as the true slope.
- At $B = 4$: variance drops to $1.000$, standard error halves to $1.000$, and SNR doubles to $1.000$.
- At $B = 16$: variance drops to $0.250$, standard error halves again to $0.500$, and SNR climbs to $2.000$.
- At $B = 64$: variance drops to $0.0625$ (printed as `0.062` at three decimals), standard error halves once more to $0.250$, and SNR reaches $4.000$.

In the Python script below, a seeded sample of 256 examples has empirical mean $\mu = 0.996$ and standard deviation $\sigma = 2.024$. Drawing 2,000 random mini-batches at each size confirms that wrong-sign updates fall from $32.3\%$ at $B = 1$, to $16.7\%$ at $B = 4$, to $2.1\%$ at $B = 16$, and to $0.0\%$ at $B = 64$.

## Run the experiment in Python

This script builds the 256 illustrative per-example gradients, draws 2,000 mini-batches per batch size, and compares empirical standard error against theory.

```python
import numpy as np

rng = np.random.default_rng(0)
targets = rng.normal(loc=-1.0, scale=2.0, size=256)
grads = -targets  # gradient of 0.5 * (w - t_i)^2 at w = 0

mu = float(grads.mean())
sigma = float(grads.std(ddof=0))
print(f"full-batch mean mu = {mu:.3f}, std sigma = {sigma:.3f}")

print("\nBatch size sweep (2000 trials, with replacement):")
for B in [1, 4, 8, 16, 32, 64]:
    idx = rng.integers(0, len(grads), size=(2000, B))
    batch_means = grads[idx].mean(axis=1)
    emp_se = float(batch_means.std(ddof=0))
    theo_se = sigma / np.sqrt(B)
    wrong_sign = float((batch_means < 0).mean() * 100.0)
    snr = abs(mu) / theo_se
    print(
        f"B={B:2d}: theo_SE={theo_se:.3f}  emp_SE={emp_se:.3f}  "
        f"SNR={snr:.3f}  wrong_sign={wrong_sign:.1f}%"
    )

print("\nAnalytical values for mu=1.0, sigma=2.0:")
for B in [1, 4, 8, 16, 32, 64]:
    theo_var = (2.0 ** 2) / B
    theo_se = 2.0 / np.sqrt(B)
    snr = 1.0 / theo_se
    print(f"B={B:2d}: var={theo_var:.3f}  SE={theo_se:.3f}  SNR={snr:.3f}")
```

## Results table to fill in

Drag the slider to $B = 8$ and $B = 32$ to complete the missing rows, then check them against the Python script.

| Batch size $B$ | Analytical SE ($\sigma=2.0$) | Analytical SNR ($\mu=1.0$) | Wrong-sign rate (Python) | Matches hypothesis? |
|---|---|---|---|---|
| 1 | 2.000 | 0.500 | 32.3% | Yes |
| 4 | 1.000 | 1.000 | 16.7% | Yes |
| 8 | Fill from sketch | Fill from sketch | Fill from Python | Fill in |
| 16 | 0.500 | 2.000 | 2.1% | Yes |
| 32 | Fill from sketch | Fill from sketch | Fill from Python | Fill in |
| 64 | 0.250 | 4.000 | 0.0% | Yes |

## What to observe and common mistakes

Watch the orange wrong-sign dots in the top strip vanish as you drag right. Moving from $B = 1$ to $B = 16$ produces a dramatic drop in noise, yet moving from $B = 16$ to $B = 64$ brings a much smaller absolute drop (only $0.250$). That diminishing return explains why the lower curve flattens sharply.

A common mistake is assuming doubling the batch size doubles training accuracy or cuts noise in half. Because of the square root, doubling $B$ only shrinks standard error by a factor of $\sqrt{2} \approx 1.414$. Another trap is thinking huge batches are always free: each step processes more tokens, so once the gradient signal-to-noise ratio is already high, further increases in batch size spend extra compute to shave off tiny amounts of noise. Notice also that the Python simulation samples with replacement; if you sample without replacement across a tiny dataset, the variance shrinks slightly faster than $\sigma^2/B$ because of the finite-population correction.

## Where this shows up in LLMs

Large language models train with large effective batch sizes measured in hundreds of thousands or millions of tokens per update. When a single GPU cannot hold that many tokens at once, engineers use gradient accumulation: they run several smaller micro-batches and average their gradients before stepping the optimizer, achieving the same $1/\sqrt{B}$ noise reduction without exceeding memory.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "If per-example gradient standard deviation is sigma = 2.0, by how much must you multiply the batch size B to cut standard error in half?",
      "options": ["2", "4", "8", "16"],
      "answer": 1,
      "explain": "Standard error scales as 1 / sqrt(B). Because sqrt(4) = 2, multiplying B by 4 cuts the standard error in half."
    },
    {
      "q": "In the worked example with mu = 1.0 and sigma = 2.0, what is the analytical standard error at B = 16?",
      "options": ["0.250", "1.000", "0.500", "2.000"],
      "answer": 2,
      "explain": "SE(16) = 2.0 / sqrt(16) = 2.0 / 4 = 0.500. The value 0.250 is the variance at B = 16, not the standard error."
    },
    {
      "q": "In the Python experiment, roughly what fraction of B = 1 mini-batches pointed in the wrong direction (negative mean)?",
      "options": ["32.3%", "0.0%", "2.1%", "16.7%"],
      "answer": 0,
      "explain": "At B = 1, noise is twice the signal (SNR = 0.492), so 32.3% of single-example gradients had a negative sign. The 16.7% and 2.1% rates correspond to B = 4 and B = 16."
    },
    {
      "q": "How do LLM training runs obtain the noise reduction of a large batch when a single GPU can only fit a small micro-batch?",
      "options": [
        "By setting the learning rate to zero",
        "By skipping normalization layers",
        "By shuffling the vocabulary",
        "By accumulating and averaging gradients across several micro-batches before updating"
      ],
      "answer": 3,
      "explain": "Gradient accumulation averages gradients from multiple micro-batches mathematically identically to one larger batch, reducing variance as 1/B before the optimizer steps."
    }
  ]
}
```
