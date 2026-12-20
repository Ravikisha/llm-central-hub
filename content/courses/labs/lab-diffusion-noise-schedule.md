---
title: "Lab: diffusion noise schedule"
summary: "Compare linear and cosine forward diffusion schedules to see how signal retention and SNR decay across 1,000 timesteps."
---

Diffusion models learn to generate data by reversing a gradual noising process. Over $T$ forward steps, small amounts of Gaussian noise are added until a clean sample dissolves into nearly pure static. The noise schedule controls how quickly that signal vanishes.

## Hypothesis

Under a linear $\beta_t$ schedule, cumulative signal variance $\bar{\alpha}_t$ should drop steeply in the first half of the process and sit near zero well before the final step. A cosine schedule should decay more gently, retaining noticeably higher signal retention and signal-to-noise ratio (SNR) through the middle timesteps.

## Interactive experiment

Drag the horizontal slider at the bottom of the sketch to sweep timestep $t$ from 1 to 1,000. The curves plot $\bar{\alpha}_t$, the fraction of original signal variance remaining at step $t$, for the linear schedule (blue) and the cosine schedule (teal). Below the plot, the two horizontal bars compare signal (blue or teal) against noise (grey) at your chosen step.

```p5
// @title Linear vs cosine diffusion noise schedule
// @height 370
// @caption Drag the slider to inspect timestep t from 1 to 1,000.
function sketch(p, size) {
  var step = 500, dragging = false, T = 1000, linAbar = [], cosAbar = [];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
    var prod = 1.0, i, s = 0.008, prev = 1.0, cprod = 1.0;
    var f0 = Math.pow(Math.cos((s / (1.0 + s)) * (Math.PI / 2.0)), 2);
    for (i = 0; i < T; i++) {
      prod *= 1.0 - (0.0001 + (0.02 - 0.0001) * (i / (T - 1)));
      linAbar.push(prod);
      var ft = Math.pow(Math.cos((((i + 1) / T + s) / (1.0 + s)) * (Math.PI / 2.0)), 2);
      var raw = ft / f0;
      cprod *= 1.0 - Math.min(1.0 - raw / prev, 0.999);
      cosAbar.push(cprod);
      prev = raw;
    }
  };
  function snrDb(a) {
    var ratio = a / Math.max(1.0 - a, 1e-12);
    return 10.0 * Math.log(Math.max(ratio, 1e-12)) / Math.LN10;
  }
  function updateSlider() {
    var L = 58, R = p.width - 36;
    step = Math.round(1 + p.constrain((p.mouseX - L) / (R - L), 0, 1) * (T - 1));
  }
  p.mousePressed = function () {
    if (p.mouseY > 40 && p.mouseY < p.height - 10) { dragging = true; updateSlider(); }
  };
  p.mouseDragged = function () { if (dragging) updateSlider(); };
  p.mouseReleased = function () { dragging = false; };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 58, R = p.width - 36, topY = 48, botY = p.height - 126;
    function X(t) { return L + ((t - 1) / (T - 1)) * (R - L); }
    function Y(a) { return botY - a * (botY - topY); }
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    for (var g = 0; g <= 1.01; g += 0.25) {
      p.line(L, Y(g), R, Y(g));
      p.noStroke(); p.fill(110, 118, 129); p.textSize(13); p.textAlign(p.RIGHT, p.CENTER);
      p.text(g.toFixed(2), L - 8, Y(g));
      p.stroke(20, 24, 31, 30);
    }
    p.stroke(20, 24, 31); p.line(L, botY, R, botY);
    p.noFill(); p.strokeWeight(2.5);
    p.stroke(36, 70, 216); p.beginShape();
    for (var i = 0; i < T; i += 10) p.vertex(X(i + 1), Y(linAbar[i]));
    p.vertex(X(T), Y(linAbar[T - 1])); p.endShape();
    p.stroke(14, 140, 122); p.beginShape();
    for (i = 0; i < T; i += 10) p.vertex(X(i + 1), Y(cosAbar[i]));
    p.vertex(X(T), Y(cosAbar[T - 1])); p.endShape();
    var al = linAbar[step - 1], ac = cosAbar[step - 1];
    p.stroke(255, 79, 31); p.strokeWeight(1.5); p.line(X(step), topY, X(step), botY);
    p.noStroke(); p.fill(255, 79, 31);
    p.circle(X(step), Y(al), 9); p.circle(X(step), Y(ac), 9);
    p.fill(20, 24, 31); p.textAlign(p.LEFT, p.TOP); p.textSize(13);
    p.text("t = " + step + "   Linear: " + al.toFixed(4) + " (" + snrDb(al).toFixed(1) + " dB)   Cosine: " + ac.toFixed(4) + " (" + snrDb(ac).toFixed(1) + " dB)", L, 14);
    var barW = (R - L - 20) / 2, barY = botY + 26;
    p.fill(20, 24, 31, 30);
    p.rect(L, barY, barW, 14, 3); p.rect(L + barW + 20, barY, barW, 14, 3);
    p.fill(36, 70, 216); p.rect(L, barY, barW * al, 14, 3);
    p.fill(14, 140, 122); p.rect(L + barW + 20, barY, barW * ac, 14, 3);
    p.fill(110, 118, 129);
    p.text("Linear signal vs noise", L, barY + 18);
    p.text("Cosine signal vs noise", L + barW + 20, barY + 18);
    var sy = p.height - 40, sx = X(step);
    p.stroke(20, 24, 31, 30); p.strokeWeight(4); p.line(L, sy, R, sy);
    p.stroke(14, 140, 122); p.line(L, sy, sx, sy);
    p.noStroke(); p.fill(255, 79, 31); p.circle(sx, sy, 16);
    p.fill(110, 118, 129); p.textAlign(p.LEFT, p.TOP); p.text("t = 1 (clean)", L, sy + 14);
    p.textAlign(p.RIGHT, p.TOP); p.text("t = 1,000 (noise)", R, sy + 14);
  };
}
```

## The formula

Given a per-step noise variance $\beta_t$, define $\alpha_t = 1 - \beta_t$ and the cumulative product $\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s$. A clean input $x_0$ jumps directly to any noisy timestep $t$ with:

$$
x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon, \qquad \operatorname{SNR}_{\text{dB}}(t) = 10 \log_{10}\!\left(\frac{\bar{\alpha}_t}{1 - \bar{\alpha}_t}\right)
$$

Here $\epsilon \sim \mathcal{N}(0, I)$ is standard Gaussian noise, $\bar{\alpha}_t$ is the fraction of signal variance remaining, and $1 - \bar{\alpha}_t$ is the fraction of noise variance. In the linear schedule from Ho, Jain, and Abbeel, "Denoising Diffusion Probabilistic Models" (2020), $\beta_t$ increases linearly from $0.0001$ to $0.02$ over $T = 1{,}000$ steps. In the cosine schedule from Nichol and Dhariwal, "Improved Denoising Diffusion Probabilistic Models" (2021), $\bar{\alpha}_t$ follows a squared cosine curve with offset $s = 0.008$:

$$
f(t) = \cos^2\!\left(\frac{t/T + s}{1 + s}\cdot\frac{\pi}{2}\right), \qquad \bar{\alpha}_t = \frac{f(t)}{f(0)}
$$

In practice, the implied step variances $\beta_t = 1 - \bar{\alpha}_t / \bar{\alpha}_{t-1}$ are clipped to at most $0.999$ near $t = T$ to prevent numerical division by zero.

## Worked example

Compare the two schedules at $T = 1{,}000$ steps:

- **Step 1:** Both schedules start essentially clean. Linear has $\bar{\alpha}_1 = 0.9999$ (SNR $40.00$ dB) and cosine has $\bar{\alpha}_1 = 1.0000$ (SNR $43.84$ dB).
- **Step 250:** Linear has already fallen to $\bar{\alpha}_{250} = 0.5241$ (signal scale $\sqrt{\bar{\alpha}} = 0.724$, SNR $0.42$ dB). Cosine still retains $\bar{\alpha}_{250} = 0.8470$ (signal scale $0.920$, SNR $7.43$ dB).
- **Step 500:** Halfway through, linear is down to $\bar{\alpha}_{500} = 0.0786$ (SNR $-10.69$ dB), meaning over $92\%$ of the variance is noise. Cosine sits almost exactly at the midpoint: $\bar{\alpha}_{500} = 0.4938$ (SNR $-0.11$ dB).
- **Step 750:** Linear has collapsed to $\bar{\alpha}_{750} = 0.0034$ (SNR $-24.73$ dB), whereas cosine still preserves $\bar{\alpha}_{750} = 0.1443$ (SNR $-7.73$ dB).

Linear crosses below $1\%$ signal variance ($\bar{\alpha}_t < 0.01$) at step **674**, wasting roughly the final third of its steps on near-pure noise. Cosine does not cross that threshold until step **936**.

## Run the experiment in Python

This script builds both schedules with clipping, prints the checkpoint values, and finds when each drops below 1% signal variance.

```python
import numpy as np

T = 1000
s = 0.008

betas_lin = np.linspace(1e-4, 0.02, T)
abar_lin = np.cumprod(1.0 - betas_lin)

steps = np.arange(T + 1)
f_t = np.cos(((steps / T) + s) / (1.0 + s) * (np.pi / 2.0)) ** 2
abar_cos_raw = f_t / f_t[0]
betas_cos = np.clip(1.0 - (abar_cos_raw[1:] / abar_cos_raw[:-1]), 0.0, 0.999)
abar_cos = np.cumprod(1.0 - betas_cos)

def snr_db(abar):
    ratio = abar / np.maximum(1.0 - abar, 1e-12)
    return 10.0 * np.log10(np.maximum(ratio, 1e-12))

for t in [0, 99, 249, 499, 749, 899, 999]:
    al, ac = float(abar_lin[t]), float(abar_cos[t])
    print(
        f"step={t+1:4d}: "
        f"lin_abar={al:.4f} lin_sqrt={np.sqrt(al):.3f} lin_SNR={snr_db(al):6.2f} dB | "
        f"cos_abar={ac:.4f} cos_sqrt={np.sqrt(ac):.3f} cos_SNR={snr_db(ac):6.2f} dB"
    )

print("\nFirst step with abar < 0.01:",
      "linear=", int(np.argmax(abar_lin < 0.01)) + 1,
      "cosine=", int(np.argmax(abar_cos < 0.01)) + 1)
```

## Results table to fill in

Drag the slider to steps 100 and 900 to fill in the missing rows, then verify against Python.

| Timestep $t$ | Linear $\bar{\alpha}_t$ | Linear SNR (dB) | Cosine $\bar{\alpha}_t$ | Cosine SNR (dB) |
|---|---|---|---|---|
| 100 | Fill from sketch | Fill from sketch | Fill from sketch | Fill from sketch |
| 250 | 0.5241 | 0.42 | 0.8470 | 7.43 |
| 500 | 0.0786 | -10.69 | 0.4938 | -0.11 |
| 750 | 0.0034 | -24.73 | 0.1443 | -7.73 |
| 900 | Fill from sketch | Fill from sketch | Fill from sketch | Fill from sketch |

## What to observe and common mistakes

Look at the two signal-vs-noise bars when you park the slider at $t = 500$. Halfway through the diffusion trajectory, the linear bar is almost entirely grey noise, while the cosine bar is nearly half signal and half noise. That balance gives the denoising network more useful steps at intermediate noise levels where coarse structure forms.

A common mistake is confusing $\bar{\alpha}_t$ with $\sqrt{\bar{\alpha}_t}$. At step 500 under the linear schedule, $\bar{\alpha}_{500} = 0.0786$ looks tiny, yet the multiplier on $x_0$ is $\sqrt{0.0786} = 0.280$. Always check which quantity a formula or library plots. Another pitfall is forgetting to clip $\beta_t$ near $t = T$ in the cosine schedule: as $f(t)$ approaches zero, the ratio $\bar{\alpha}_t / \bar{\alpha}_{t-1}$ drops sharply and unclipped steps can become unstable. Notice in the Python script that `abar_cos` matches the unclipped cosine curve across steps 1 through 900 while staying safe at step 1,000.

## Where this shows up in LLMs

The same noise-schedule design appears in masked and continuous diffusion language models as well as text-to-image and multimodal generators. Researchers also schedule noise directly in log-SNR space and shift schedules toward higher noise levels at higher resolutions so the model spends its training capacity on the timesteps where global structure is decided.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, at which step does the linear schedule first drop below 1% signal variance (abar < 0.01)?",
      "options": ["Step 250", "Step 500", "Step 674", "Step 936"],
      "answer": 2,
      "explain": "The linear schedule falls below 0.01 at step 674, leaving roughly one third of the schedule near pure noise. Step 936 is when the cosine schedule crosses 0.01."
    },
    {
      "q": "At timestep t = 500, what is the signal coefficient sqrt(abar_t) multiplying x_0 under the linear schedule?",
      "options": ["0.0786", "0.280", "0.4938", "0.703"],
      "answer": 1,
      "explain": "The forward formula multiplies x_0 by sqrt(abar_t), so sqrt(0.0786) ≈ 0.280. The value 0.703 is the cosine schedule's coefficient at step 500."
    },
    {
      "q": "Why does the cosine schedule clip beta_t to at most 0.999 near t = T?",
      "options": [
        "To keep the SNR positive at the final step",
        "To make the schedule identical to the linear schedule",
        "To double the total number of timesteps",
        "To prevent singularities and numerical instability as f(t) approaches zero"
      ],
      "answer": 3,
      "explain": "As t nears T, cos^2 drops to zero, pushing beta_t toward 1. Clipping at 0.999 prevents numerical issues in training and sampling."
    },
    {
      "q": "What does an SNR of 0 dB mean in the forward diffusion process?",
      "options": [
        "Signal variance equals noise variance (abar_t = 0.5)",
        "The image is completely clean",
        "Zero noise has been added",
        "All signal has been destroyed"
      ],
      "answer": 0,
      "explain": "SNR in dB is 10 * log10(abar_t / (1 - abar_t)). Since log10(1) = 0, 0 dB occurs when abar_t = 0.5, matching cosine near step 500 (-0.11 dB)."
    }
  ]
}
```
