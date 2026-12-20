---
title: "Precision formats: FP8 and FP4"
summary: "Eight-bit and four-bit floats shrink model memory and boost matrix throughput, but narrow bit budgets force a sharp trade-off between range and precision."
---

Every bit you shave off a weight or activation saves memory capacity, cuts bandwidth traffic during token generation, and packs more arithmetic units onto the same silicon die. Standard FP32 uses 32 bits per number; BF16 and FP16 use 16 bits. Modern AI hardware pushes further down to **FP8** (8 bits) and **FP4** (4 bits), where each extra bit assigned to range must be stolen from precision.

Drag left and right across the sketch below to pick a real number $x$ between 0 and 6.5. Compare the sparse blue tick marks of **FP4 E2M1** (only 8 non-negative values total) against the dense ticks of **FP8 E4M3** below it, and watch the rounding error jump whenever $x$ crosses a power of two.

```p5
// @title FP4 E2M1 vs FP8 E4M3 on the number line
// @height 340
// @caption Drag left and right to compare rounding error between FP4 and FP8.
function sketch(p, size) {
  var val = 2.65, maxVal = 6.5;
  var fp4 = [0, 0.5, 1, 1.5, 2, 3, 4, 6];
  var fp4Bits = ["0000", "0001", "0010", "0011", "0100", "0101", "0110", "0111"];
  var fp8 = [];
  for (var b = 0; b < 128; b++) {
    var exp = (b >> 3) & 15, mant = b & 7;
    if (exp === 15 && mant === 7) continue;
    var v = exp === 0 ? Math.pow(2, -6) * (mant / 8) : Math.pow(2, exp - 7) * (1 + mant / 8);
    if (v <= maxVal) fp8.push(v);
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function inside() {
    return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height;
  }
  function updateVal() {
    val = p.constrain(p.map(p.mouseX, 44, p.width - 44, 0, maxVal), 0, maxVal);
  }
  p.mousePressed = function () { if (inside()) updateVal(); };
  p.mouseDragged = function () { if (inside()) updateVal(); };
  function nearestIdx(x, arr) {
    var best = 0, bestD = Math.abs(x - arr[0]);
    for (var i = 1; i < arr.length; i++) {
      var d = Math.abs(x - arr[i]);
      if (d < bestD) { bestD = d; best = i; }
    }
    return best;
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 44, R = p.width - 44, y4 = 128, y8 = 232;
    function X(v) { return L + (v / maxVal) * (R - L); }
    var i4 = nearestIdx(val, fp4), i8 = nearestIdx(val, fp8);
    var q4 = fp4[i4], q8 = fp8[i8];
    p.noStroke();
    p.textSize(13);
    p.textAlign(p.LEFT, p.CENTER);
    p.fill(20, 24, 31);
    p.text("Input x = " + val.toFixed(3), L, 34);
    p.fill(14, 140, 122);
    p.text("FP4 nearest = " + q4.toFixed(1) + " (bits " + fp4Bits[i4] + ", err " + Math.abs(val - q4).toFixed(3) + ")", L, 58);
    p.fill(36, 70, 216);
    p.text("FP8 E4M3 nearest = " + q8.toFixed(3) + " (err " + Math.abs(val - q8).toFixed(3) + ")", L, 82);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(2);
    p.line(L, y4, R, y4);
    p.line(L, y8, R, y8);
    for (var i = 0; i < fp4.length; i++) {
      var tx = X(fp4[i]);
      p.stroke(36, 70, 216);
      p.strokeWeight(2);
      p.line(tx, y4 - 12, tx, y4 + 12);
      p.noStroke();
      p.fill(110, 118, 129);
      p.textAlign(p.CENTER, p.TOP);
      p.text(fp4[i], tx, y4 + 18);
    }
    p.stroke(36, 70, 216);
    p.strokeWeight(1.5);
    for (i = 0; i < fp8.length; i++) p.line(X(fp8[i]), y8 - 9, X(fp8[i]), y8 + 9);
    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("FP4 E2M1 (8 non-negative values)", L, y4 - 18);
    p.text("FP8 E4M3 (" + fp8.length + " values in range)", L, y8 - 18);
    p.stroke(255, 79, 31);
    p.strokeWeight(3);
    p.line(X(val), y4, X(q4), y4);
    p.line(X(val), y8, X(q8), y8);
    p.strokeWeight(1);
    p.line(X(val), y4 - 14, X(val), y8 + 14);
    p.noStroke();
    p.fill(14, 140, 122);
    p.circle(X(q4), y4, 11);
    p.circle(X(q8), y8, 9);
    p.fill(255, 79, 31);
    p.circle(X(val), y4, 9);
    p.circle(X(val), y8, 9);
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.TOP);
    p.text("0", L, y8 + 16);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("6.5", R, y8 + 16);
    p.textAlign(p.CENTER, p.TOP);
    p.text("Notice how gaps double after 1, 2 and 4.", (L + R) / 2, p.height - 34);
  };
}
```

## The idea

A floating-point format splits its bits into three fields: 1 **sign** bit, $E$ **exponent** bits (which pick the power of two, setting dynamic range), and $M$ **mantissa** bits (which split each power-of-two interval evenly, setting precision).

Compare the common AI formats:

| Format | Bits (S / E / M) | Bias | Max finite | Typical role |
|---|---|---|---|---|
| FP32 | 1 / 8 / 23 | 127 | $\approx 3.4 \times 10^{38}$ | Master weights, optimizer state |
| BF16 | 1 / 8 / 7 | 127 | $\approx 3.4 \times 10^{38}$ | Training activations and gradients |
| FP16 | 1 / 5 / 10 | 15 | 65,504 | Inference and mixed-precision training |
| FP8 E4M3 | 1 / 4 / 3 | 7 | 448 | Weights and forward activations |
| FP8 E5M2 | 1 / 5 / 2 | 15 | 57,344 | Gradients in FP8 training |
| FP4 E2M1 | 1 / 2 / 1 | 1 | 6 | Block-scaled weights and inference |

FP8 actually ships as **two** formats, as laid out in Micikevicius et al., "FP8 Formats for Deep Learning" (2022). **E4M3** keeps 3 mantissa bits for finer rounding and omits infinities (reserving only `S.1111.111` for NaN), reaching a maximum of 448. **E5M2** keeps 5 exponent bits and standard IEEE-style infinity and NaN encodings, stretching up to 57,344 so wide-ranging gradients do not underflow or overflow.

**FP4 E2M1** squeezes every value into half a byte. With no infinities or NaNs, its 8 non-negative encodings are just $\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$ (and the mirrored negatives, 15 distinct values total). That range is far too small for raw neural-network tensors on its own. Practical FP4 therefore pairs small blocks of numbers (such as 16 or 32 elements) with a shared **block scale factor** $s_g$ that shifts each block into the range $[-6, 6]$ before rounding.

## The formula

For an unsigned exponent integer $e$ and unsigned mantissa integer $m$ with bias $b = 2^{E-1} - 1$:

$$
x = (-1)^s \cdot 2^{e - b} \cdot \left(1 + \frac{m}{2^M}\right) \quad \text{(normal, } e > 0\text{)}
$$

$$
x = (-1)^s \cdot 2^{1 - b} \cdot \frac{m}{2^M} \quad \text{(subnormal, } e = 0\text{)}
$$

Here $s \in \{0, 1\}$ is the sign bit, $E$ is the number of exponent bits, and $M$ is the number of mantissa bits. Subnormal values fill the gap smoothly around zero instead of jumping straight from the smallest normal value to zero.

For block-scaled quantization over a group $g$ of weights $w$ mapped into FP4 E2M1 (max magnitude 6), compute a shared scale $s_g = \max_{i \in g} |w_i| / 6$, round $w_i / s_g$ to the nearest E2M1 value $q_i$, and reconstruct $\hat{w}_i = q_i \cdot s_g$.

## The worked example

First, decode the FP8 E4M3 byte `0 1001 101`:

- Sign bit $s = 0$ (positive).
- Exponent $e = 1001_2 = 9$, with bias $b = 7$, so $2^{9 - 7} = 2^2 = 4$.
- Mantissa $m = 101_2 = 5$, with $M = 3$, so $1 + 5/8 = 1.625$.
- Value: $4 \times 1.625 = 6.5$.

For maximum finite values: FP8 E4M3 uses `0 1111 110` ($e = 15$, $m = 6$), giving $2^8 \times 1.75 = 448$. FP8 E5M2 uses `0 11110 11` ($e = 30$, $m = 3$), giving $2^{15} \times 1.75 = 57,344$.

Next, quantize a 4-weight vector $w = [0.12, -0.45, 0.31, -0.80]$ into FP4 E2M1, first **without** a scale and then **with** one shared scale $s_g = 0.80 / 6 = 0.1333$:

| Original $w$ | Unscaled E2M1 | Abs err | $w / s_g$ | Scaled $q$ | Reconstructed $\hat{w}$ | Abs err |
|---|---|---|---|---|---|---|
| 0.12 | 0.0 | 0.1200 | 0.900 | 1.0 | 0.1333 | 0.0133 |
| -0.45 | -0.5 | 0.0500 | -3.375 | -3.0 | -0.4000 | 0.0500 |
| 0.31 | 0.5 | 0.1900 | 2.325 | 2.0 | 0.2667 | 0.0433 |
| -0.80 | -1.0 | 0.2000 | -6.000 | -6.0 | -0.8000 | 0.0000 |

Without scaling, every entry sits crowded near zero, giving max error $0.2000$ and RMSE $0.1525$. With one shared scale, the block stretches across E2M1's full grid, dropping max error to $0.0500$ and RMSE to $0.0337$ (a $4.52\times$ reduction).

Finally, check weight memory for an illustrative 70-billion-parameter (70B) model (decimal GB = $10^9$ bytes): FP16 needs $140.0\text{ GB}$, FP8 needs $70.0\text{ GB}$, raw FP4 needs $35.0\text{ GB}$, and FP4 with one 8-bit scale per 32 weights ($4 + 8/32 = 4.25$ bits/weight) needs $37.1875\text{ GB}$.

## Code

This script decodes the FP8 formats, reproduces both FP4 quantization tables, and computes the 70B memory footprint.

```python
import numpy as np

def decode(bits, e_bits, m_bits, bias, has_inf=True, e4m3_nan=False):
    s = -1.0 if (bits >> (e_bits + m_bits)) & 1 else 1.0
    e = (bits >> m_bits) & ((1 << e_bits) - 1)
    m = bits & ((1 << m_bits) - 1)
    if e == (1 << e_bits) - 1:
        if has_inf:
            return s * float("inf") if m == 0 else float("nan")
        if e4m3_nan and m == (1 << m_bits) - 1:
            return float("nan")
    if e == 0:
        return s * (2.0 ** (1 - bias)) * (m / (1 << m_bits))
    return s * (2.0 ** (e - bias)) * (1.0 + m / (1 << m_bits))

print("E4M3 0 1001 101:", decode(0b01001101, 4, 3, 7, has_inf=False, e4m3_nan=True))
print("E4M3 max finite:", decode(0b01111110, 4, 3, 7, has_inf=False, e4m3_nan=True))
print("E5M2 max finite:", decode(0b01111011, 5, 2, 15, has_inf=True))

fp4_grid = np.array(sorted(set(decode(b, 2, 1, 1, has_inf=False) for b in range(16))))
print("FP4 E2M1 grid:", fp4_grid.tolist())

def q_nearest(x, grid):
    return grid[np.argmin(np.abs(x[:, None] - grid[None, :]), axis=1)]

w = np.array([0.12, -0.45, 0.31, -0.80])
q_raw = q_nearest(w, fp4_grid)
rmse_raw = np.sqrt(np.mean((w - q_raw) ** 2))
print("unscaled q:", q_raw, "max err:", round(float(np.max(np.abs(w - q_raw))), 4), "RMSE:", round(float(rmse_raw), 4))

scale = np.max(np.abs(w)) / 6.0
q_blk = q_nearest(w / scale, fp4_grid)
w_hat = q_blk * scale
rmse_blk = np.sqrt(np.mean((w - w_hat) ** 2))
print("scale:", round(float(scale), 4), "q:", q_blk, "w_hat:", np.round(w_hat, 4))
print("scaled max err:", round(float(np.max(np.abs(w - w_hat))), 4), "RMSE:", round(float(rmse_blk), 4))
print("RMSE ratio:", round(float(rmse_raw / rmse_blk), 2))

p = 70e9
print("70B GB -> FP16:", p * 2 / 1e9, "FP8:", p / 1e9, "FP4 raw:", p * 0.5 / 1e9, "FP4+E8/32:", p * (4.25 / 8) / 1e9)
```

## Where this shows up in LLMs

Modern accelerators include hardware tensor cores that run FP8 and block-scaled FP4 matrix multiplications at higher throughput than FP16 or BF16 while cutting weight and KV-cache traffic. During training, systems keep master weights and optimizer states in higher precision (often FP32) and run matrix multiplies in FP8 using E4M3 for forward passes and E5M2 for gradients. During inference, block-scaled FP4 lets large models fit on fewer chips with small accuracy loss when paired with careful scaling.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In FP8 training, why are weights and forward activations usually stored in E4M3 while gradients often use E5M2?",
      "options": [
        "E4M3 offers extra mantissa precision, while E5M2 offers wider exponent range",
        "E5M2 uses fewer than 8 bits",
        "E4M3 cannot represent negative numbers",
        "E5M2 stores integers only"
      ],
      "answer": 0,
      "explain": "Both formats are 8 bits. E4M3 trades range for 3 mantissa bits (max 448), suiting better-behaved weights and activations; E5M2 has 5 exponent bits (max 57,344) for gradients that span more orders of magnitude."
    },
    {
      "q": "What is the maximum finite positive value representable in FP8 E4M3?",
      "options": [
        "6",
        "448",
        "57,344",
        "65,504"
      ],
      "answer": 1,
      "explain": "E4M3 omits infinities and reserves only S.1111.111 for NaN. Its largest finite encoding 0 1111 110 equals 2^(15-7) * (1 + 6/8) = 256 * 1.75 = 448."
    },
    {
      "q": "In the worked example, how did adding one shared scale factor change FP4 E2M1 quantization RMSE for w = [0.12, -0.45, 0.31, -0.80]?",
      "options": [
        "It increased RMSE because the scale added noise",
        "It left RMSE unchanged",
        "It cut RMSE by more than 4x (from 0.1525 to 0.0337)",
        "It pushed values out of range to infinity"
      ],
      "answer": 2,
      "explain": "Scaling by max(|w|)/6 = 0.1333 maps the vector across the full E2M1 range up to 6, instead of crowding values near 0 and 1. RMSE dropped from 0.1525 to 0.0337 (a 4.52x improvement)."
    },
    {
      "q": "How many effective bits per weight does FP4 use if every block of 32 weights shares one 8-bit scale factor?",
      "options": [
        "4.00 bits",
        "4.125 bits",
        "4.50 bits",
        "4.25 bits"
      ],
      "answer": 3,
      "explain": "The shared scale costs 8 / 32 = 0.25 extra bits per weight, for a total of 4 + 0.25 = 4.25 bits per weight (37.1875 GB for a 70B model)."
    }
  ]
}
```
