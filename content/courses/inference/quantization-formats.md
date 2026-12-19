---
title: "Quantization formats"
summary: "Quantization stores each weight as a small integer plus a shared scale. The grid spacing sets the rounding error, and the number of bits sets the grid."
---

Decoding reads every weight once per token, so the number of bytes per weight largely sets how fast a model can run. A 16-bit weight takes twice the memory of an 8-bit one and four times that of a 4-bit one. Quantization stores each weight as a small integer and keeps a few shared numbers that turn the integers back into approximate weights. The price is rounding error, and the design question is how much error a format adds.

Drag the pointer to switch between 4-bit and 8-bit. The grey dots are the levels a format can store. Watch the orange dots, the rounded weights, move as the grid gets coarser.

```p5
// @title Rounding weights onto a grid
// @height 300
// @caption Drag left for 4-bit and right for 8-bit, and watch the grid get coarser and the largest error grow.
function sketch(p, size) {
  var w = [0.82, -1.47, 0.05, 0.63, -0.26, 1.90];
  var bits = 8;
  var left = 50, right = 40;
  var lo = -2, hi = 2;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function setBits() { bits = p.mouseX < p.width / 2 ? 4 : 8; }
  p.mousePressed = setBits;
  p.mouseDragged = setBits;
  function xPos(v) { return left + (v - lo) / (hi - lo) * (p.width - left - right); }
  p.draw = function () {
    p.background(250, 250, 251);
    var qmax = Math.pow(2, bits - 1) - 1;
    var scale = 1.90 / qmax;
    var yW = p.height * 0.3, yQ = p.height * 0.62;
    var maxErr = 0;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(left, yW, p.width - right, yW);
    p.line(left, yQ, p.width - right, yQ);
    p.noStroke();
    p.fill(110, 118, 129);
    for (var k = -qmax - 1; k <= qmax; k++) p.circle(xPos(k * scale), yQ, 5);
    for (var i = 0; i < w.length; i++) {
      var q = Math.max(-qmax - 1, Math.min(qmax, Math.round(w[i] / scale)));
      var r = q * scale;
      var err = Math.abs(w[i] - r);
      if (err > maxErr) maxErr = err;
      p.stroke(255, 79, 31, 160);
      p.strokeWeight(1.5);
      p.line(xPos(w[i]), yW, xPos(r), yQ);
      p.noStroke();
      p.fill(20, 24, 31);
      p.circle(xPos(w[i]), yW, 9);
      p.fill(255, 79, 31);
      p.circle(xPos(r), yQ, 9);
    }
    p.fill(20, 24, 31);
    p.textSize(13);
    p.text("Bits: " + bits + ", grid step " + scale.toFixed(3) + ", largest error " + maxErr.toFixed(3), left, 24);
    p.fill(110, 118, 129);
    p.text("Original weights (dark)", left, yW - 22);
    p.text("Grid levels (grey) and rounded weights (orange)", left, yQ + 30);
  };
}
```

## Integers and a scale

A **scale** $s$ is a positive number that converts an integer code back into a weight. Symmetric quantization chooses the scale from the largest magnitude in the group, so the grid is centred on zero:

$$s = \frac{\max |x|}{q_{\max}}, \qquad q = \operatorname{round}(x / s), \qquad \hat{x} = s \cdot q$$

Here $x$ is the original weight, $q$ is the stored integer, $\hat{x}$ is the approximate weight after conversion back, and $q_{\max}$ is the largest code, which is $127$ for 8 bits and $7$ for 4 bits. The code is clipped to the signed range, so an 8-bit code lies in $[-128, 127]$ and a 4-bit code in $[-8, 7]$.

Asymmetric quantization covers a range that is not centred on zero. It adds a **zero point** $z$, an integer that says which code stands for the real value zero:

$$s = \frac{\max x - \min x}{2^b - 1}, \qquad q = \operatorname{round}(x / s) + z, \qquad \hat{x} = s \cdot (q - z)$$

Here $b$ is the number of bits, and the codes run from $0$ to $2^b - 1$. Asymmetric formats use the grid fully when the weights are lopsided, at the cost of one more number to store.

## Granularity: how many scales

The format is defined as much by how many scales it has as by its bit width. **Per-tensor** quantization uses one scale for a whole weight matrix. **Per-channel** uses one scale per output row or column, so a row of small values is not squeezed by a large value elsewhere. **Group-wise** quantization splits each row into groups of $g$ consecutive values and gives each group its own scale. Smaller groups track the local range better and cost more scales to store.

## The round-trip error

Round-tripping a weight means quantizing it and converting it back, then comparing $x$ with $\hat{x}$. For a value inside the grid, the error is at most half a step: $|x - \hat{x}| \le s / 2$. So the error is set by the step size, and the step size is set by the range divided by the number of levels.

This gives the main trade-off. Going from 8 bits to 4 bits cuts the number of levels from 256 to 16. For the same range, the step grows by $127 / 7 \approx 18$ times. Smaller groups shrink the range each scale has to cover, which pulls the step back down.

## The worked example

Quantize the six weights $[0.82, -1.47, 0.05, 0.63, -0.26, 1.90]$.

- **8-bit, symmetric, one scale.** The largest magnitude is $1.90$, so $s = 1.90 / 127 = 0.01496$. The codes are $[55, -98, 3, 42, -17, 127]$. The largest error is $0.0057$, below the half-step bound of $0.0075$. Storage: six 1-byte codes plus one 4-byte scale, $6 + 4 = 10$ bytes.
- **4-bit, symmetric, groups of three.** Group A is $[0.82, -1.47, 0.05]$. Its largest magnitude is $1.47$, so $s = 1.47 / 7 = 0.21$, the codes are $[4, -7, 0]$, and the reconstruction is $[0.84, -1.47, 0.0]$. Group B is $[0.63, -0.26, 1.90]$, with $s = 1.90 / 7 = 0.2714$, codes $[2, -1, 7]$ and reconstruction $[0.543, -0.271, 1.9]$. The largest error across the vector is $0.0871$, in group B. Storage: six 0.5-byte codes plus two 2-byte scales, $3 + 4 = 7$ bytes.
- **4-bit, asymmetric, on group B.** The range is $[-0.26, 1.90]$, so $s = 2.16 / 15 = 0.144$ and $z = 2$. The codes are $[6, 0, 15]$, and the largest error falls to $0.054$, against $0.0871$ for the symmetric version. Group B is lopsided, with more positive range than negative, so the zero point puts the grid where the values are.

Across the whole vector, the mean squared error is $1.4 \times 10^{-5}$ at 8 bits and $0.00177$ at 4 bits. The 4-bit format is about 30 percent smaller in bytes here, but its mean squared error is about 125 times larger. The real saving comes at model scale, where the codes dominate the storage.

## Code

```python
import numpy as np

w = np.array([0.82, -1.47, 0.05, 0.63, -0.26, 1.90])

def quantize_sym(x, bits):
    qmax = 2 ** (bits - 1) - 1                      # 127 for int8, 7 for int4
    scale = np.abs(x).max() / qmax
    q = np.clip(np.round(x / scale), -qmax - 1, qmax).astype(int)
    return q, scale

def dequantize_sym(q, scale):
    return q * scale

def quantize_asym(x, bits):
    qmax = 2 ** bits - 1                            # 15 for 4 bits
    scale = (x.max() - x.min()) / qmax
    zero = int(round(-x.min() / scale))
    q = np.clip(np.round(x / scale) + zero, 0, qmax).astype(int)
    return q, scale, zero

def dequantize_asym(q, scale, zero):
    return (q - zero) * scale

# 8-bit, symmetric, one scale for all six values
q8, s8 = quantize_sym(w, 8)
r8 = dequantize_sym(q8, s8)
print("int8 scale:", round(float(s8), 5))
print("int8 codes:", q8.tolist())
print("int8 max abs error:", round(float(np.abs(w - r8).max()), 4))
print("int8 bytes: 6 codes x 1 + one fp32 scale x 4 =", 6 * 1 + 4)

# 4-bit, symmetric, one scale per group of three
r4 = []
for name, g in [("A", w[:3]), ("B", w[3:])]:
    q, s = quantize_sym(g, 4)
    r = dequantize_sym(q, s)
    r4.append(r)
    print("int4 group", name, "scale", round(float(s), 4), "codes", q.tolist(),
          "recon", np.round(r, 3).tolist(), "max error", round(float(np.abs(g - r).max()), 4))
r4 = np.concatenate(r4)
print("int4 max abs error over vector:", round(float(np.abs(w - r4).max()), 4))
print("int4 bytes: 6 codes x 0.5 + two fp16 scales x 2 =", 6 * 0.5 + 2 * 2)

# 4-bit, asymmetric, same group B
g = w[3:]
q, s, z = quantize_asym(g, 4)
r = dequantize_asym(q, s, z)
print("asym group B scale", round(float(s), 3), "zero point", z, "codes", q.tolist(),
      "recon", np.round(r, 3).tolist(), "max error", round(float(np.abs(g - r).max()), 3))

print("mse int8:", float(np.round(np.mean((w - r8) ** 2), 7)))
print("mse int4:", float(np.round(np.mean((w - r4) ** 2), 5)))
print("step size ratio 8-bit to 4-bit for same range:", round(127 / 7, 1))
```

Expected output: int8 scale 0.01496, codes [55, -98, 3, 42, -17, 127], max error 0.0057, 10 bytes. Int4 group A has scale 0.21 and codes [4, -7, 0]. Group B has scale 0.2714 and codes [2, -1, 7], with max error 0.0871. The vector max error is 0.0871 and the int4 storage is 7.0 bytes. The asymmetric group B has scale 0.144, zero point 2, codes [6, 0, 15] and max error 0.054. The mean squared errors are 1.4e-05 and 0.00177. The step ratio is 18.1.

## Where this shows up in LLMs

Weight-only quantization is a common way to serve large models, because decoding is limited by memory reads. Smaller weights raise arithmetic intensity, as the roofline lesson showed, and they let a model fit on fewer devices. Group-wise scales with 4-bit codes are a widespread pattern for this, and the group size is one of the knobs that trades accuracy against storage. The same arithmetic also applies to the KV cache when it is stored in lower precision.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What does the zero point do in asymmetric quantization?",
      "options": [
        "It sets the number of bits per code",
        "It makes the grid cover a range that is not centred on zero",
        "It removes the need for a scale",
        "It stores the largest weight exactly"
      ],
      "answer": 1,
      "explain": "The zero point is the integer code that stands for real zero, so the grid can sit over an uneven range. It does not replace the scale, and the bit width is a separate choice."
    },
    {
      "q": "Going from 8-bit to 4-bit with the same range makes the step size about how much larger?",
      "options": [
        "2 times",
        "4 times",
        "18 times",
        "256 times"
      ],
      "answer": 2,
      "explain": "The step is range over the largest code, so 127 divided by 7 is about 18. The 256 is the number of levels, not the change in step size."
    },
    {
      "q": "In the worked example, why does the asymmetric 4-bit version beat the symmetric one on group B?",
      "options": [
        "Asymmetric codes take fewer bytes",
        "Symmetric quantization cannot store negative numbers",
        "Asymmetric quantization skips the rounding step",
        "The group is lopsided, so the zero point places the 16 levels over the actual range"
      ],
      "answer": 3,
      "explain": "Group B runs from -0.26 to 1.90, and a symmetric grid wastes levels on the empty negative side. The asymmetric grid spends its 16 levels over the real range, which lowers the largest error from 0.0871 to 0.054."
    },
    {
      "q": "A group-wise 4-bit format has smaller error than per-tensor 4-bit. What is the reason?",
      "options": [
        "Each group's scale fits a smaller range, so its step size is smaller",
        "Groups use more bits per code",
        "Groups skip the clipping step",
        "Per-tensor formats store weights as floats"
      ],
      "answer": 0,
      "explain": "A smaller group has a smaller largest magnitude, so its scale and step are smaller and the rounding error falls. The extra bits claim is wrong, since the code width stays at 4 bits."
    }
  ]
}
```
