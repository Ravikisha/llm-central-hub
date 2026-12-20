---
title: "Weight quantization: GPTQ and AWQ"
summary: "Rounding weights directly hurts important channels most. GPTQ adjusts remaining weights using curvature, while AWQ rescales salient channels before rounding."
---

Plain round-to-nearest (RTN) quantization picks the closest grid point for every weight on its own. At 8 bits that works well, because the grid is fine. At 4 bits or lower, a small rounding error on a weight multiplied by a huge input activation creates a big error in the layer's output. **GPTQ** and **AWQ** fix that by looking at real calibration activations instead of treating every weight equally.

Drag left and right in the sketch below to change the AWQ scaling exponent $\alpha$ from 0 (plain RTN) to 1. The curve shows **output error** for the worked example's weight vector. Watch output error drop sharply around $\alpha = 0.50$ to $0.75$, then spike when $\alpha = 1.00$ pushes a quieter channel to zero.

```p5
// @title Output error as AWQ scaling exponent changes
// @height 330
// @caption Drag left and right to sweep alpha from 0.00 (RTN) to 1.00.
function sketch(p, size) {
  var w = [0.48, -0.35, 0.90, -0.20];
  var meanX = [1.0, 8.0, 0.5, 0.5];
  var X = [
    [1.0, 1.2, 0.8, -0.9, 1.1, -1.0],
    [8.0, 9.5, 6.5, -7.2, 8.8, -8.0],
    [0.5, -0.6, 0.4, 0.7, -0.5, 0.3],
    [0.6, 0.2, -0.8, 0.4, -0.3, 0.7]
  ];
  var alpha = 0.50;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateAlpha() {
    alpha = p.constrain(p.map(p.mouseX, 56, p.width - 28, 0, 1), 0, 1);
  }
  p.mousePressed = updateAlpha;
  p.mouseDragged = updateAlpha;
  function outputMse(a) {
    var s = [], ws = [], mx = 0, i, j, err = 0;
    for (i = 0; i < 4; i++) {
      s[i] = Math.pow(meanX[i], a);
      ws[i] = w[i] * s[i];
      if (Math.abs(ws[i]) > mx) mx = Math.abs(ws[i]);
    }
    var sc = mx / 3;
    var wq = [];
    for (i = 0; i < 4; i++) {
      var q = Math.round(ws[i] / sc);
      if (q < -3) q = -3;
      if (q > 3) q = 3;
      wq[i] = (q * sc) / s[i];
    }
    for (j = 0; j < 6; j++) {
      var yt = 0, yh = 0;
      for (i = 0; i < 4; i++) {
        yt += w[i] * X[i][j];
        yh += wq[i] * X[i][j];
      }
      var d = yt - yh;
      err += d * d;
    }
    return err / 6;
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 62, R = p.width - 28, T = 50, B = p.height - 48;
    var yMax = 0.65;
    function xp(a) { return L + a * (R - L); }
    function yp(v) { return B - (Math.min(v, yMax) / yMax) * (B - T); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 0.6; g += 0.2) {
      p.line(L, yp(g), R, yp(g));
    }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);
    // RTN baseline line
    var rtnErr = outputMse(0);
    p.stroke(110, 118, 129);
    p.strokeWeight(1.5);
    p.line(L, yp(rtnErr), R, yp(rtnErr));
    // Curve of output MSE vs alpha
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    var px = xp(0), py = yp(outputMse(0));
    for (var a = 0.01; a <= 1.001; a += 0.01) {
      var nx = xp(a), ny = yp(outputMse(a));
      p.line(px, py, nx, ny);
      px = nx;
      py = ny;
    }
    var curErr = outputMse(alpha);
    p.noStroke();
    if (curErr < rtnErr) p.fill(14, 140, 122);
    else p.fill(255, 79, 31);
    p.circle(xp(alpha), yp(curErr), 12);
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("alpha = " + alpha.toFixed(2) + "   Output MSE = " + curErr.toFixed(4) + "   (RTN baseline = " + rtnErr.toFixed(4) + ")", L, 16);
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 0.6; g += 0.2) p.text(g.toFixed(1), L - 8, yp(g));
    p.textAlign(p.CENTER, p.TOP);
    for (var t = 0; t <= 1.01; t += 0.25) p.text(t.toFixed(2), xp(t), B + 6);
    p.text("AWQ scaling exponent alpha", (L + R) / 2, B + 26);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("RTN baseline", R, yp(rtnErr) - 5);
  };
}
```

## Minimizing output error, not weight error

Both GPTQ and AWQ solve the same layer-wise objective on a small calibration set $X$:

$$
\min_{\hat{W}} \; \|W X - \hat{W} X\|_F^2
$$

Here $W$ is the original weight matrix, $\hat{W}$ is the quantized weight matrix, $X$ holds the calibration input activations (one column per sample), and $\|\cdot\|_F^2$ is the sum of squared entries. Notice that a small error in a weight multiplies a large entry of $X$ directly, which is why **weight MSE** can be misleading.

## GPTQ: compensating remaining weights

GPTQ (Frantar, Ashkboos, Hoefler and Alistarh, *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*, 2022) quantizes columns one at a time. Each time it rounds weight $w_j$ to $\hat{w}_j$, it shifts the remaining unquantized weights $w_{j+1:}$ to cancel out as much of the output error as possible using the layer's curvature (Hessian):

$$
H = 2 X X^{\top}, \qquad \delta_j = \frac{w_j - \hat{w}_j}{[H^{-1}]_{jj}}, \qquad w_{j+1:} \leftarrow w_{j+1:} - \delta_j \,[H^{-1}]_{j,\, j+1:}
$$

Here $H$ measures how strongly each input channel affects the squared output error (with a small diagonal damping added for stability), $H^{-1}$ is its inverse, and the update adjusts the remaining weights in the same row. In practice GPTQ uses a Cholesky factor of $H^{-1}$ and processes columns in blocks for fast GPU execution.

## AWQ: scaling salient channels before rounding

AWQ (Lin et al., *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*, 2023) keeps rounding completely parallel and avoids inverse Hessians. It observes that a tiny fraction of input channels carry large activations and dominate output quality. Instead of rounding those weights on a coarse shared grid, AWQ multiplies each input channel by a scale $s_j > 0$ and divides the input activation by $s_j$, leaving $W X = (W \operatorname{diag}(s))(\operatorname{diag}(s)^{-1} X)$ unchanged in exact math:

$$
s_j = \bar{x}_j^{\alpha}, \qquad \hat{w}_j = \frac{Q(w_j \cdot s_j)}{s_j}
$$

Here $\bar{x}_j$ is the mean absolute activation of input channel $j$, $\alpha \in [0, 1]$ controls how aggressively salient channels are boosted, and $Q(\cdot)$ rounds the rescaled row onto the integer grid. Boosting a hot channel makes its weight larger relative to the row maximum, so it receives a smaller relative step size when rounded. A brief grid search picks the $\alpha$ that minimizes output error on calibration data.

## The worked example

Consider one output row of 4 weights: `w = [0.48, -0.35, 0.90, -0.20]`, quantized to signed symmetric 3-bit integers in $[-3, 3]$ (seven levels so rounding steps stay visible). Use 6 calibration samples where channel 1 has mean absolute activation `8.0`, while the other channels are `1.0`, `0.5` and `0.5`.

**RTN baseline.** The largest magnitude is `0.90`, so `scale = 0.90 / 3 = 0.3000`. Rounding gives codes `[2, -1, 3, -1]` and `w_rtn = [0.60, -0.30, 0.90, -0.30]`. Weight MSE is `0.006725`, and output MSE is `0.298328`.

**GPTQ.** Forming the damped Hessian gives diagonal `[14.2, 781.56, 5.2, 5.56]`. Rounding column 0 from `0.48` to `0.60` nudges column 1 to `-0.365`. Rounding column 1 to `-0.30` then shifts column 2 to `1.1394` and column 3 to `-0.0185`. Column 2 clips to `0.90`, nudging column 3 to `0.0245`, which rounds to `0.00`. The final vector is `[0.60, -0.30, 0.90, 0.00]`. Weight MSE **doubles** to `0.014225`, yet output MSE drops to `0.244848` (`1.22x` lower than RTN).

**AWQ.** Setting $\alpha = 0.50$ gives scales `[1.0, 2.828, 0.707, 0.707]`, prioritizing channel 1. After quantizing and dividing back, `w_awq = [0.33, -0.35, 0.9333, 0.00]`. Notice that the hot channel (`-0.35`) is reconstructed almost exactly. Weight MSE rises to `0.015904`, yet output MSE drops nearly 6 times to `0.050356`.

| Method | Quantized weights | Weight MSE | Output MSE |
|---|---|---|---|
| RTN ($\alpha = 0.00$) | `[0.600, -0.300, 0.900, -0.300]` | 0.006725 | 0.298328 |
| GPTQ (sequential) | `[0.600, -0.300, 0.900, 0.000]` | 0.014225 | 0.244848 |
| AWQ ($\alpha = 0.50$) | `[0.330, -0.350, 0.933, 0.000]` | 0.015904 | 0.050356 |
| AWQ ($\alpha = 0.75$) | `[0.555, -0.350, 0.933, 0.000]` | 0.011683 | 0.011891 |
| AWQ ($\alpha = 1.00$) | `[0.933, -0.350, 0.000, 0.000]` | 0.263878 | 0.558519 |

Pushing too far to $\alpha = 1.00$ crushes channel 2 to zero, pushing output MSE to `0.558519` (worse than RTN). That is why AWQ searches over $\alpha$ instead of blindly scaling by $\bar{x}_j$.

## Code

This script reproduces RTN, GPTQ and the AWQ sweep over $\alpha$.

```python
import numpy as np

w = np.array([0.48, -0.35, 0.90, -0.20], dtype=float)
X = np.array([
    [1.0,  1.2,  0.8, -0.9,  1.1, -1.0],
    [8.0,  9.5,  6.5, -7.2,  8.8, -8.0],
    [0.5, -0.6,  0.4,  0.7, -0.5,  0.3],
    [0.6,  0.2, -0.8,  0.4, -0.3,  0.7],
], dtype=float)
qmax = 3  # symmetric 3-bit range [-3, 3]

def quant_sym(vec):
    scale = np.max(np.abs(vec)) / qmax
    q = np.clip(np.round(vec / scale), -qmax, qmax)
    return q * scale, q, scale

def mse_pair(w_hat):
    return np.mean((w - w_hat) ** 2), np.mean((w @ X - w_hat @ X) ** 2)

# 1. RTN
w_rtn, q_rtn, s_rtn = quant_sym(w)
wm, ym = mse_pair(w_rtn)
print(f"RTN:  w={np.round(w_rtn, 4).tolist()}, w_MSE={wm:.6f}, y_MSE={ym:.6f}")

# 2. GPTQ sequential compensation (using Cholesky of inverse Hessian)
H = 2.0 * (X @ X.T)
H_d = H + (0.01 * np.mean(np.diag(H))) * np.eye(len(w))
H_inv_chol = np.linalg.cholesky(np.linalg.inv(H_d)).T
w_work, w_gptq = w.copy(), np.zeros_like(w)
for j in range(len(w)):
    w_hat_j = np.clip(np.round(w_work[j] / s_rtn), -qmax, qmax) * s_rtn
    w_gptq[j] = w_hat_j
    err = (w_work[j] - w_hat_j) / H_inv_chol[j, j]
    if j + 1 < len(w):
        w_work[j + 1:] -= err * H_inv_chol[j, j + 1:]
wm_g, ym_g = mse_pair(w_gptq)
print(f"GPTQ: w={np.round(w_gptq, 4).tolist()}, w_MSE={wm_g:.6f}, y_MSE={ym_g:.6f}")

# 3. AWQ activation-aware scaling sweep
s_x = np.mean(np.abs(X), axis=1)
print("\nmean |X|:", np.round(s_x, 3).tolist())
for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
    s_ch = s_x ** alpha
    w_s_hat, _, _ = quant_sym(w * s_ch)
    w_awq = w_s_hat / s_ch
    wm_a, ym_a = mse_pair(w_awq)
    print(f"AWQ alpha={alpha:.2f}: w={np.round(w_awq, 4).tolist()}, w_MSE={wm_a:.6f}, y_MSE={ym_a:.6f}")
```

## Where this shows up in LLMs

Both GPTQ and AWQ are standard post-training recipes for serving large decoder models in 4-bit weights. Inference engines load the packed integers with group-wise scales and run fast fused dequantize-and-multiply kernels. In practice, AWQ scales often fold into the preceding normalization layer at export time, so they add almost zero runtime overhead, while GPTQ often performs slightly better on very low bit widths when enough calibration data matches the target domain.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why do GPTQ and AWQ both optimize output error ||WX - W_hat X||^2 instead of raw weight error ||W - W_hat||^2?",
      "options": [
        "Weight MSE cannot be computed without GPUs",
        "Rounding a weight multiplied by a large activation creates far more output distortion than rounding a weight on a quiet channel",
        "Raw weight error only applies to attention layers",
        "Calibration data removes the need for quantization scales"
      ],
      "answer": 1,
      "explain": "In the worked example, both GPTQ and AWQ raised weight MSE relative to RTN while cutting output MSE. Protecting high-activation channels matters far more for downstream predictions."
    },
    {
      "q": "In GPTQ, what happens immediately after weight w_j is rounded to w_hat_j?",
      "options": [
        "The remaining unquantized weights in the row are shifted using the inverse Hessian to compensate for the error",
        "All earlier quantized weights are reset to zero",
        "The calibration activations are re-normalized",
        "The layer bit width is increased by one"
      ],
      "answer": 0,
      "explain": "GPTQ updates w_{j+1:} using -delta_j * [H^-1]_{j, j+1:} so the remaining weights absorb part of the quantization error created by rounding w_j."
    },
    {
      "q": "In the worked example, what happened to AWQ when the scaling exponent alpha increased all the way to 1.00?",
      "options": [
        "Output MSE fell to zero",
        "It became identical to GPTQ",
        "Channel 2 rounded to zero and output MSE jumped to 0.558519, worse than RTN",
        "The bit width automatically switched to 8 bits"
      ],
      "answer": 2,
      "explain": "At alpha = 1.00, channel 1 dominates the row scale so heavily that channel 2 falls below half a grid step and rounds to zero, making output error worse than plain RTN (0.298328)."
    },
    {
      "q": "Why does AWQ multiply a weight row by s_j and divide the corresponding input activations by s_j?",
      "options": [
        "To eliminate the need for matrix multiplication",
        "To make every weight positive",
        "To convert 4-bit weights into floating-point KV caches",
        "To keep the unquantized matrix product identical while shrinking relative rounding error on salient channels"
      ],
      "answer": 3,
      "explain": "Multiplying W by diag(s) and X by diag(s)^-1 leaves WX unchanged before quantization. Boosting salient weights makes them larger relative to the row scale, protecting them during rounding."
    }
  ]
}
```
