---
title: "KV cache quantization"
summary: "Storing keys and values in fewer bits shrinks KV cache memory. Channel-wise scales for keys and token-wise scales for values limit rounding error."
---

Quantizing model weights frees GPU memory once, before any request arrives. During long-context serving, however, the **KV cache** grows with every token and every concurrent user, so it often becomes the larger memory bill. Storing keys and values in 8 or 4 bits cuts that footprint sharply, as long as the rounding grid respects how keys and values behave.

Click or drag left and right inside the sketch below. It switches the 4-bit quantization groups for a small key matrix that has one hot channel (channel 1, values around 8). Watch the orange bars of rounding error shrink when each channel gets its own scale.

```p5
// @title Per-token vs per-channel quantization on keys
// @height 330
// @caption Drag or click left for per-token scales and right for per-channel scales.
function sketch(p, size) {
  var K = [
    [0.2, 8.1, -0.3, 0.4],
    [-0.1, 7.6, 0.5, -0.2],
    [0.4, 8.4, 0.1, 0.3],
    [0.1, 7.9, -0.4, 0.1]
  ];
  var perChannel = false;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateMode() { perChannel = p.mouseX >= p.width / 2; }
  p.mousePressed = updateMode;
  p.mouseDragged = updateMode;
  function quantizeError() {
    var errs = [], maxErr = 0, mse = 0;
    var r, c, mn, mx, sc, q, deq, e;
    for (r = 0; r < 4; r++) {
      errs[r] = [0, 0, 0, 0];
    }
    for (var g = 0; g < 4; g++) {
      mn = 1e9;
      mx = -1e9;
      for (var k = 0; k < 4; k++) {
        var v = perChannel ? K[k][g] : K[g][k];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
      sc = (mx - mn) / 15;
      if (sc === 0) sc = 1;
      for (k = 0; k < 4; k++) {
        var val = perChannel ? K[k][g] : K[g][k];
        q = Math.round((val - mn) / sc);
        if (q < 0) q = 0;
        if (q > 15) q = 15;
        deq = q * sc + mn;
        e = Math.abs(val - deq);
        if (perChannel) errs[k][g] = e;
        else errs[g][k] = e;
        if (e > maxErr) maxErr = e;
        mse += e * e;
      }
    }
    return { errs: errs, maxErr: maxErr, mse: mse / 16 };
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var res = quantizeError();
    var L = 64, R = p.width - 24, T = 58, B = p.height - 46;
    var cellW = (R - L) / 4, cellH = (B - T) / 4;
    p.noStroke();
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    var modeText = perChannel ? "Per-channel (each column shares a scale)" : "Per-token (each row shares a scale)";
    p.text("Mode: " + modeText, L, 14);
    if (perChannel) p.fill(14, 140, 122);
    else p.fill(255, 79, 31);
    p.text("MSE: " + res.mse.toFixed(5) + "   Max error: " + res.maxErr.toFixed(3), L, 34);
    for (var r = 0; r < 4; r++) {
      for (var c = 0; c < 4; c++) {
        var x = L + c * cellW + 6, y = T + r * cellH + 6;
        var w = cellW - 12, h = cellH - 12;
        p.stroke(20, 24, 31, 30);
        p.strokeWeight(1);
        p.fill(250, 250, 251);
        p.rect(x, y, w, h, 4);
        var frac = Math.min(res.errs[r][c] / 0.26, 1);
        p.noStroke();
        if (perChannel) p.fill(14, 140, 122);
        else p.fill(255, 79, 31);
        var bh = Math.max(2, frac * (h - 22));
        p.rect(x + 8, y + h - 6 - bh, w - 16, bh, 2);
        p.fill(20, 24, 31);
        p.textAlign(p.CENTER, p.TOP);
        p.text(res.errs[r][c].toFixed(3), x + w / 2, y + 4);
      }
    }
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (c = 0; c < 4; c++) {
      var lbl = c === 1 ? "ch 1 (hot)" : "ch " + c;
      p.text(lbl, L + c * cellW + cellW / 2, B + 8);
    }
    p.textAlign(p.RIGHT, p.CENTER);
    for (r = 0; r < 4; r++) {
      p.text("tok " + r, L - 10, T + r * cellH + cellH / 2);
    }
    p.textAlign(p.CENTER, p.TOP);
    p.text("Drag left: per-token   |   Drag right: per-channel", (L + R) / 2, B + 26);
  };
}
```

## Memory size and quantization overhead

A transformer stores both a key vector and a value vector for every token, layer and KV head. Using low-precision integers cuts the element storage, but every group of values also needs metadata (a scale, and for asymmetric formats a minimum offset) stored in higher precision. The effective bit width is:

$$
b_{\text{eff}} = b + \frac{b_{\text{meta}}}{g}
$$

Here $b$ is the integer bit width per element (such as 8 or 4), $b_{\text{meta}}$ is the total metadata bits per group, and $g$ is the group size (how many elements share that scale and offset).

Take a single asymmetric 4-bit group of $g = 64$ elements using a 16-bit scale and a 16-bit minimum offset. Then $b_{\text{meta}} = 32$ bits, so the overhead adds $32 / 64 = 0.5$ bits per element. The cache actually uses $4.5$ bits per element, not $4.0$.

## Why keys and values use different axes

In the quantization formats lesson, every value in a group shared one grid step. For a KV cache matrix of shape `(tokens, channels)`, you can group either along a row (**per-token**) or along a column (**per-channel**).

Keys and values rarely distribute the same way across that matrix:

- **Keys have persistent channel outliers.** Certain head dimensions stay large across nearly every token (for instance, near 8 while other channels sit near 0). With per-token quantization, that one outlier stretches the scale for the whole row, crushing every quiet channel onto a few coarse grid steps. Per-channel quantization isolates the hot channel in its own column, so every quiet channel keeps a fine step.
- **Values often vary more by token.** Value vectors tend to lack consistent hot channels, though individual tokens can have larger magnitudes than others. Quantizing values per token gives a loud token its own scale without harming quieter tokens.

Because rounding keys along a fixed channel mixes values over time, serving engines often keep a small **residual window** of the newest tokens in 16-bit precision and quantize them only once a full group collects.

## The affine formula

For a group $x$ quantized to $b$ unsigned bits (codes from $0$ to $2^b - 1$), min-max asymmetric quantization stores the minimum $z = \min(x)$ and step size $s$:

$$
s = \frac{\max(x) - \min(x)}{2^b - 1}, \qquad q = \operatorname{round}\!\left(\frac{x - z}{s}\right), \qquad \hat{x} = q \cdot s + z
$$

Here $q$ is the stored integer (clipped to $[0, 2^b - 1]$), $s$ is the scale, $z$ is the minimum value in the group, and $\hat{x}$ is the dequantized approximation. Storing $z$ directly as a floating-point number handles strictly positive outlier channels without clipping the zero point.

## The worked example

First, measure memory on an illustrative 32-layer model with 8 KV heads, head dimension 128, batch size 1 and 4,096 context tokens. That gives $2 \times 32 \times 8 \times 128 \times 4{,}096 = 268{,}435{,}456$ elements across K and V.

| Format | Bits per element | Total cache size | Ratio vs FP16 |
|---|---|---|---|
| FP16 baseline | 16.000 | 512.0 MiB | 1.00x |
| INT8 symmetric, group 64 (FP16 scale) | 8.250 | 264.0 MiB | 1.94x |
| INT4 asymmetric, group 64 (FP16 scale and min) | 4.500 | 144.0 MiB | 3.56x |

Next, test 4-bit min-max quantization ($2^4 - 1 = 15$ steps) on two tiny $4 \times 4$ matrices: a key matrix `K` whose column 1 holds values near 8 while other columns sit in $[-0.4, 0.5]$, and a value matrix `V` whose row 2 is roughly 15 times larger than the other rows. Multiply `K` by a sample query `q = [0.8, -0.3, 0.9, -0.6]` to see the impact on attention scores.

| Matrix and axis | Mean squared error | Max element error | Max score error |
|---|---|---|---|
| Keys, per-token | 0.01097 | 0.253 | 0.323 |
| Keys, per-channel | 0.00015 | 0.020 | 0.024 |
| Values, per-token | 0.00114 | 0.120 | not applicable |
| Values, per-channel | 0.00982 | 0.207 | not applicable |

On `K`, per-token scales sit around `0.520` to `0.560`, so quiet channels suffer coarse rounding. Per-channel scales drop to `0.033` through `0.060`, cutting MSE over 70 times and lowering the worst query-key score error from `0.323` to `0.024`. On `V`, the result flips: per-token quantization isolates row 2 (`scale = 0.860`) and keeps quiet rows near `0.040` to `0.060`, cutting MSE more than 8 times compared to per-channel quantization.

## Code

This script reproduces the memory table and both quantization comparisons.

```python
import numpy as np

# 1. KV cache memory footprint (illustrative 32-layer GQA model)
L, n_kv, d_h, S = 32, 8, 128, 4096
elems = 2 * L * n_kv * d_h * S
fp16_bytes = elems * 2
g = 64
int8_bytes = elems * 1 + (elems // g) * 2
int4_bytes = elems // 2 + (elems // g) * 4

print(f"Total KV elements: {elems:,}")
print(f"FP16: {fp16_bytes / 1024**2:.1f} MiB (16.000 bits/elem)")
print(f"INT8 sym g=64: {int8_bytes / 1024**2:.1f} MiB ({int8_bytes * 8 / elems:.3f} bits/elem, {fp16_bytes / int8_bytes:.2f}x smaller)")
print(f"INT4 asym g=64: {int4_bytes / 1024**2:.1f} MiB ({int4_bytes * 8 / elems:.3f} bits/elem, {fp16_bytes / int4_bytes:.2f}x smaller)")

# 2. Min-max asymmetric 4-bit quantization
def quant_minmax(mat, bits=4, axis=1):
    qmax = (1 << bits) - 1
    z = mat.min(axis=axis, keepdims=True)
    x_max = mat.max(axis=axis, keepdims=True)
    scale = (x_max - z) / qmax
    scale = np.where(scale == 0, 1.0, scale)
    q = np.clip(np.round((mat - z) / scale), 0, qmax)
    return q * scale + z, scale.squeeze(axis), z.squeeze(axis)

K = np.array([
    [ 0.20,  8.10, -0.30,  0.40],
    [-0.10,  7.60,  0.50, -0.20],
    [ 0.40,  8.40,  0.10,  0.30],
    [ 0.10,  7.90, -0.40,  0.10],
])
V = np.array([
    [ 0.30, -0.20,  0.40,  0.10],
    [-0.40,  0.30, -0.20,  0.50],
    [ 6.20, -5.80,  7.10,  5.50],
    [ 0.20,  0.40, -0.30,  0.10],
])
q_vec = np.array([0.80, -0.30, 0.90, -0.60])
true_scores = K @ q_vec

print("\nKey matrix (channel outlier in col 1):")
for label, ax in [("per-token", 1), ("per-channel", 0)]:
    K_hat, sc, zp = quant_minmax(K, bits=4, axis=ax)
    print(f"  {label}: scales={np.round(sc, 3).tolist()}, "
          f"MSE={np.mean((K - K_hat)**2):.5f}, "
          f"max_err={np.max(np.abs(K - K_hat)):.3f}, "
          f"max_score_err={np.max(np.abs(true_scores - K_hat @ q_vec)):.3f}")

print("\nValue matrix (token outlier in row 2):")
for label, ax in [("per-token", 1), ("per-channel", 0)]:
    V_hat, sc, zp = quant_minmax(V, bits=4, axis=ax)
    print(f"  {label}: scales={np.round(sc, 3).tolist()}, "
          f"MSE={np.mean((V - V_hat)**2):.5f}, "
          f"max_err={np.max(np.abs(V - V_hat)):.3f}")
```

## Where this shows up in LLMs

Long-context serving engines commonly offer FP8 KV caches with minimal accuracy loss, and 4-bit or lower schemes when memory capacity limits batch size. Because decode is usually bound by memory bandwidth, shrinking each cached key and value also cuts the bytes read at every generated step, trading a small amount of dequantization math inside the attention kernel for higher throughput and longer contexts.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does an INT4 asymmetric KV cache with FP16 scale and min per 64 elements take 4.5 bits per element instead of 4.0?",
      "options": [
        "Each integer code is padded to a byte",
        "The 32 metadata bits are spread across 64 elements, adding 0.5 bits each",
        "Attention requires storing every key twice",
        "FP16 scales double the bit width of the integers"
      ],
      "answer": 1,
      "explain": "Two FP16 numbers add 32 bits per group of 64 elements, and 32 / 64 = 0.5 bits per element. The integers themselves are packed tightly at 4 bits each."
    },
    {
      "q": "In the worked example, why does per-channel quantization beat per-token quantization on the key matrix K?",
      "options": [
        "Per-channel uses more bits per element",
        "It forces every token to share the same scale",
        "It isolates the hot outlier channel so quiet channels keep small scales",
        "It skips rounding negative numbers"
      ],
      "answer": 2,
      "explain": "Column 1 holds values around 8 across all tokens. Per-token quantization lets that single value inflate the scale for the whole row, whereas per-channel keeps quiet columns at scales near 0.03 to 0.06."
    },
    {
      "q": "What happened when per-channel quantization was applied to the value matrix V in the worked example?",
      "options": [
        "MSE jumped from 0.00114 to 0.00982 because one loud token stretched every column scale",
        "MSE dropped to zero",
        "Every scale became 0.040",
        "It used less memory than per-token quantization"
      ],
      "answer": 0,
      "explain": "Row 2 is large across all four channels. Grouping by column lets that single loud token stretch every channel's scale, hurting the three quiet tokens."
    },
    {
      "q": "Why do KV cache quantizers often keep a small residual window of recent tokens in FP16?",
      "options": [
        "Recent tokens cannot attend to earlier tokens",
        "FP16 avoids running softmax during prefill",
        "GPUs cannot write 4-bit integers during training",
        "Per-channel groups need a full batch of tokens before quantizing cleanly"
      ],
      "answer": 3,
      "explain": "Tokens arrive one at a time during decode, so holding the newest few in FP16 avoids recomputing channel scales on every step until a full group fills."
    }
  ]
}
```
