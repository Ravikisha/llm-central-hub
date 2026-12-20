---
title: "Lab: quantization error"
summary: "Measure how bit width and weight outliers control step size, rounding error, and signal-to-quantization-noise ratio in uniform symmetric quantization."
---

Storing neural network weights in fewer bits shrinks GPU memory and cuts the time spent reading weights during decoding. Quantization maps each continuous weight onto a finite grid of integer steps, then rescales it back to a floating-point approximation. Reducing bit width makes that grid coarser and raises rounding error, and a single large outlier can distort the grid for every other weight in the tensor.

## Hypothesis

Adding one bit to symmetric uniform quantization should roughly halve the step size, cut mean squared error (MSE) by about a factor of four, and raise signal-to-quantization-noise ratio (SQNR) by about $6$ dB. Replacing one normal weight with a large outlier should inflate the step size and sharply raise MSE across the remaining normal weights unless weights are quantized in smaller groups.

## Interactive experiment

Drag the horizontal slider at the bottom of the sketch to change the bit width $b$ from $2$ to $8$ bits. The blue staircase shows the symmetric quantized value $\hat{w}$ for every input $w$ in $[-1, 1]$ across eight illustrative weights. Each orange vertical segment marks the rounding error $|w - \hat{w}|$ between the true weight (on the dashed grey diagonal) and its quantized grid point.

```p5
// @title Symmetric quantization staircase
// @height 360
// @caption Drag the slider to change bit width b from 2 to 8 bits.
function sketch(p, size) {
  var bits = 3, dragging = false, alpha = 0.90;
  var weights = [-0.90, -0.55, -0.22, 0.08, 0.31, 0.58, 0.82, 0.90];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function quantize(w, b) {
    var qMax = Math.pow(2, b - 1) - 1, scale = alpha / qMax;
    var q = Math.round(w / scale);
    if (q > qMax) q = qMax;
    if (q < -qMax) q = -qMax;
    return q * scale;
  }
  function stats(b) {
    var qMax = Math.pow(2, b - 1) - 1, scale = alpha / qMax, mse = 0, sig = 0, i, wh;
    for (i = 0; i < weights.length; i++) {
      wh = quantize(weights[i], b);
      mse += (weights[i] - wh) * (weights[i] - wh);
      sig += weights[i] * weights[i];
    }
    mse /= weights.length; sig /= weights.length;
    return { scale: scale, mse: mse, sqnr: mse > 0 ? 10 * Math.log(sig / mse) / Math.LN10 : 99.9 };
  }
  function updateSlider() {
    var L = 56, R = p.width - 36;
    bits = Math.round(2 + p.constrain((p.mouseX - L) / (R - L), 0, 1) * 6);
  }
  p.mousePressed = function () {
    if (p.mouseY > p.height - 70 && p.mouseY < p.height - 10) { dragging = true; updateSlider(); }
  };
  p.mouseDragged = function () { if (dragging) updateSlider(); };
  p.mouseReleased = function () { dragging = false; };
  p.draw = function () {
    p.background(250, 250, 251);
    var st = stats(bits), L = 56, R = p.width - 36, Ttop = 48, B = p.height - 96;
    function X(v) { return L + ((v + 1) / 2) * (R - L); }
    function Y(v) { return B - ((v + 1) / 2) * (B - Ttop); }
    var ticks = [-1.0, -0.5, 0.0, 0.5, 1.0], g, x, i;
    p.strokeWeight(1);
    for (g = 0; g < ticks.length; g++) {
      p.stroke(20, 24, 31, 30);
      p.line(L, Y(ticks[g]), R, Y(ticks[g])); p.line(X(ticks[g]), Ttop, X(ticks[g]), B);
      p.noStroke(); p.fill(110, 118, 129); p.textSize(13);
      p.textAlign(p.RIGHT, p.CENTER); p.text(ticks[g].toFixed(1), L - 8, Y(ticks[g]));
      p.textAlign(p.CENTER, p.TOP); p.text(ticks[g].toFixed(1), X(ticks[g]), B + 8);
    }
    p.stroke(110, 118, 129); p.strokeWeight(1.5);
    for (x = -1.0; x < 0.98; x += 0.08) p.line(X(x), Y(x), X(Math.min(x + 0.04, 1.0)), Y(Math.min(x + 0.04, 1.0)));
    p.stroke(36, 70, 216); p.strokeWeight(2.5);
    var prevX = -1.0, prevY = quantize(-1.0, bits);
    for (x = -0.99; x <= 1.001; x += 0.01) {
      var cy = quantize(x, bits);
      p.line(X(prevX), Y(prevY), X(x), Y(prevY));
      if (cy !== prevY) p.line(X(x), Y(prevY), X(x), Y(cy));
      prevX = x; prevY = cy;
    }
    for (i = 0; i < weights.length; i++) {
      var w = weights[i], wh = quantize(w, bits);
      p.stroke(255, 79, 31); p.strokeWeight(2); p.line(X(w), Y(w), X(w), Y(wh));
      p.noStroke(); p.fill(14, 140, 122); p.circle(X(w), Y(w), 6);
      p.fill(255, 79, 31); p.circle(X(w), Y(wh), 8);
    }
    p.noStroke(); p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("Bits b = " + bits + "   Scale = " + st.scale.toFixed(4) + "   MSE = " + st.mse.toFixed(6) + "   SQNR = " + st.sqnr.toFixed(2) + " dB", L, 16);
    var sy = p.height - 42, sx = L + ((bits - 2) / 6) * (R - L);
    p.stroke(20, 24, 31, 30); p.strokeWeight(4); p.line(L, sy, R, sy);
    p.stroke(14, 140, 122); p.line(L, sy, sx, sy);
    p.noStroke(); p.fill(255, 79, 31); p.circle(sx, sy, 16);
    p.fill(110, 118, 129); p.textAlign(p.LEFT, p.TOP); p.text("2 bits (coarse)", L, sy + 14);
    p.textAlign(p.RIGHT, p.TOP); p.text("8 bits (fine)", R, sy + 14);
  };
}
```

## The formula

Signed symmetric uniform quantization with $b$ bits maps real values onto integers from $-q_{\max}$ to $+q_{\max}$:

$$
q_{\max} = 2^{b - 1} - 1, \qquad \Delta = \frac{\alpha}{q_{\max}}, \qquad \hat{w}_i = \Delta \cdot \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{w_i}{\Delta}\right), -q_{\max}, q_{\max}\right)
$$

Here $b$ is the bit width, $\alpha = \max_i |w_i|$ is the largest magnitude in the tensor or group, $\Delta$ is the step size (scale), $w_i$ is the original weight, and $\hat{w}_i$ is the dequantized weight. We measure error using mean squared error and signal-to-quantization-noise ratio (SQNR) in decibels:

$$
\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(w_i - \hat{w}_i)^2, \qquad \text{SQNR} = 10 \log_{10}\!\left(\frac{\frac{1}{n}\sum_{i=1}^{n} w_i^2}{\text{MSE}}\right)
$$

When rounding errors spread evenly over $[-\Delta/2, \Delta/2]$, the theoretical MSE is $\Delta^2 / 12$. Adding one bit cuts $\Delta$ roughly in half, shrinks MSE by a factor of $4$, and adds $10 \log_{10}(4) \approx 6.02$ dB of SQNR.

## Worked example

Use the eight illustrative weights $w = [-0.90, -0.55, -0.22, 0.08, 0.31, 0.58, 0.82, 0.90]$, where $\alpha = 0.90$.

At $b = 3$ bits, $q_{\max} = 2^2 - 1 = 3$, so the step size is exact: $\Delta = 0.90 / 3 = 0.3000$. Each weight rounds to the nearest multiple of $0.3$:

| Original $w_i$ | Integer $q_i$ | Dequantized $\hat{w}_i$ | Error $w_i - \hat{w}_i$ |
|---|---|---|---|
| -0.90 | -3 | -0.900 | 0.000 |
| -0.55 | -2 | -0.600 | +0.050 |
| -0.22 | -1 | -0.300 | +0.080 |
| +0.08 | 0 | 0.000 | +0.080 |
| +0.31 | +1 | +0.300 | +0.010 |
| +0.58 | +2 | +0.600 | -0.020 |
| +0.82 | +3 | +0.900 | -0.080 |
| +0.90 | +3 | +0.900 | 0.000 |

Squaring the eight errors gives $0 + 0.0025 + 0.0064 + 0.0064 + 0.0001 + 0.0004 + 0.0064 + 0 = 0.0222$. Dividing by $8$ yields $\text{MSE} = 0.002775$, max error $0.0800$, and $\text{SQNR} = 21.43$ dB.

At $b = 4$ bits, $q_{\max} = 7$ and $\Delta = 0.90 / 7 = 0.1286$. MSE drops to $0.001765$ and SQNR rises to $23.39$ dB. That gain is only $1.96$ dB because eight hand-picked weights happen to sit fairly close to multiples of $0.3$.

To see the asymptotic rule clearly, run the same quantizer on 1,000 seeded normal weights ($\sigma = 0.3$). From 6 to 7 bits, SQNR climbs from $28.66$ to $34.72$ dB ($+6.06$ dB). From 7 to 8 bits, it climbs to $40.80$ dB ($+6.08$ dB).

## Run the experiment in Python

This script reproduces the 8-weight worked example, the 1,000-weight bit sweep, and a 4-bit outlier test comparing per-tensor and group-wise scaling.

```python
import numpy as np

w_small = np.array([-0.90, -0.55, -0.22, 0.08, 0.31, 0.58, 0.82, 0.90])

def sym_quant(w, bits):
    q_max = 2 ** (bits - 1) - 1
    scale = float(np.max(np.abs(w))) / q_max
    q = np.clip(np.round(w / scale), -q_max, q_max)
    w_hat = q * scale
    err = w - w_hat
    mse = float(np.mean(err ** 2))
    sig_pow = float(np.mean(w ** 2))
    sqnr = float(10.0 * np.log10(sig_pow / mse)) if mse > 0 else float("inf")
    return scale, w_hat, mse, float(np.max(np.abs(err))), sqnr

print("8-weight worked example:")
for b in [2, 3, 4, 6, 8]:
    scale, _, mse, max_err, sqnr = sym_quant(w_small, b)
    print(f"b={b}: scale={scale:.4f} MSE={mse:.6f} max_err={max_err:.4f} SQNR={sqnr:.2f} dB")

rng = np.random.default_rng(0)
w_norm = rng.normal(0.0, 0.3, size=1000)
print("\n1000 normal weights (std=0.3):")
for b in [2, 3, 4, 5, 6, 7, 8]:
    scale, _, mse, _, sqnr = sym_quant(w_norm, b)
    print(f"b={b}: scale={scale:.5f} MSE={mse:.7f} SQNR={sqnr:.2f} dB")

w_out = w_norm.copy()
w_out[0] = 4.5
scale_c, wh_c, mse_c, _, sqnr_c = sym_quant(w_norm, 4)
scale_o, wh_o, mse_o, _, sqnr_o = sym_quant(w_out, 4)
mse_normal_clean = float(np.mean((w_norm[1:] - wh_c[1:]) ** 2))
mse_normal_out = float(np.mean((w_out[1:] - wh_o[1:]) ** 2))
print("\n4-bit outlier test (w[0] = 4.5):")
print(f"clean per-tensor: scale={scale_c:.5f} MSE_normal={mse_normal_clean:.7f} SQNR={sqnr_c:.2f} dB")
print(f"out   per-tensor: scale={scale_o:.5f} MSE_normal={mse_normal_out:.7f} SQNR={sqnr_o:.2f} dB")
print(f"ratio MSE_normal (out/clean): {mse_normal_out / mse_normal_clean:.2f}x")

wh_grp = np.zeros_like(w_out)
for start in range(0, len(w_out), 100):
    _, wh_grp[start:start + 100], _, _, _ = sym_quant(w_out[start:start + 100], 4)
mse_grp_all = float(np.mean((w_out - wh_grp) ** 2))
mse_grp_norm = float(np.mean((w_out[1:] - wh_grp[1:]) ** 2))
sqnr_grp = float(10.0 * np.log10(np.mean(w_out ** 2) / mse_grp_all))
print(f"out   group=100:  MSE_normal={mse_grp_norm:.7f} SQNR={sqnr_grp:.2f} dB")
```

## Results table to fill in

Drag the slider to $b = 2$ and $b = 6$ to fill the missing rows for the 8-weight example, then verify them against the Python output.

| Bits $b$ | Scale $\Delta$ | MSE | SQNR (dB) | Matches hypothesis? |
|---|---|---|---|---|
| 2 | Fill from sketch | Fill from sketch | Fill from sketch | Fill in |
| 3 | 0.3000 | 0.002775 | 21.43 | Yes |
| 4 | 0.1286 | 0.001765 | 23.39 | Small-sample dip |
| 6 | Fill from sketch | Fill from sketch | Fill from sketch | Fill in |
| 8 | 0.0071 | 0.000003 | 51.76 | Yes |

## What to observe and common mistakes

Look closely at the 1,000-weight run. Moving from 2 to 3 bits boosts SQNR by $7.59$ dB, more than the $6.02$ dB rule of thumb. That happens because symmetric $q_{\max} = 2^{b-1}-1$ jumps from $1$ to $3$ (a factor of $3$, not $2$). At higher bit widths, the ratio approaches $2$, so gains settle near $6$ dB per bit.

A second mistake is forgetting outliers. Replacing a single weight out of 1,000 with $4.5$ inflates the 4-bit per-tensor step size from $0.16712$ to $0.64286$, multiplying the MSE on the 999 normal weights by $14.29\times$ and dropping overall SQNR from $15.54$ dB to $4.90$ dB. Switching to per-group scaling with group size $100$ isolates the outlier to one group and recovers most of the precision ($13.69$ dB). Note also that symmetric quantization skips one integer code ($-2^{b-1}$), giving $2^b - 1$ centered levels rather than $2^b$.

## Where this shows up in LLMs

Weight-only 4-bit and 8-bit quantization formats compress large language models to fit on fewer GPUs or run faster from memory bandwidth. Because both weights and activations exhibit outlier channels, practical quantizers store separate scale factors per channel or per small weight group (such as 64 or 128 elements) rather than one scale for an entire matrix.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the 8-weight worked example at 3 bits (alpha = 0.90), what is the step size?",
      "options": [
        "0.1286",
        "0.3000",
        "0.4500",
        "0.9000"
      ],
      "answer": 1,
      "explain": "For signed symmetric 3-bit quantization, q_max = 2^(3-1) - 1 = 3. The step size is 0.90 / 3 = 0.3000. The value 0.1286 is the 4-bit step size (0.90 / 7)."
    },
    {
      "q": "Roughly how much does SQNR improve for each extra bit added to high-bit uniform quantization?",
      "options": [
        "About 1 dB",
        "About 2 dB",
        "About 3 dB",
        "About 6 dB"
      ],
      "answer": 3,
      "explain": "Halving the step size cuts rounding MSE by a factor of 4, and 10 * log10(4) is about 6.02 dB."
    },
    {
      "q": "Why did replacing one weight with 4.5 hurt MSE on the other 999 normal weights in the 4-bit per-tensor test?",
      "options": [
        "The single outlier increased the shared step size for every weight in the tensor",
        "Symmetric quantization clipped all normal weights to zero",
        "The bit width automatically dropped from 4 bits to 2 bits",
        "Rounding switched from nearest-integer to floor"
      ],
      "answer": 0,
      "explain": "Per-tensor symmetric scaling divides max|w| by q_max. When one weight jumps to 4.5, the step size expands from 0.16712 to 0.64286, making rounding far coarser for every normal weight."
    },
    {
      "q": "Which change in the Python experiment recovered most of the 4-bit SQNR lost to the single outlier?",
      "options": [
        "Doubling the random seed",
        "Removing the round() step",
        "Using per-group quantization with a group size of 100",
        "Using signed symmetric 2-bit quantization"
      ],
      "answer": 2,
      "explain": "Quantizing in groups of 100 confines the large step size to only the group containing the outlier, letting the other nine groups keep fine scales."
    }
  ]
}
```
