---
title: "Quantization and serving"
summary: "Storing weights in fewer bits shrinks memory and speeds up reading them, at a cost in rounding error. Batching then trades latency for throughput when many users share one machine."
---

The weights of a large model are its biggest memory cost. Quantization stores each weight as a small integer plus a shared scale, so the model fits on smaller hardware and moves through memory faster. Serving then decides how many requests share that hardware at once, and that choice trades speed for one user against total work done for everyone.

Drag the blue point in the picture below. Click to switch between an 8-bit grid and a 4-bit grid, and watch the rounding error change.

```p5
// @title Rounding error when weights are quantized
// @height 340
// @caption Drag the orange point to move a weight. Click to switch between the 8-bit and 4-bit grids and watch the error change.
function sketch(p, size) {
  var w = 0.3;
  var bits = 8;
  var lo = -1.5;
  var hi = 1.5;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function levels() {
    return Math.pow(2, bits);
  }
  function stepSize() {
    return (hi - lo) / (levels() - 1);
  }
  function xOf(v) {
    return 40 + (v - lo) / (hi - lo) * (p.width - 80);
  }
  p.mouseDragged = function () {
    var mx = p.constrain(p.mouseX, 40, p.width - 40);
    w = lo + (mx - 40) / (p.width - 80) * (hi - lo);
  };
  p.mousePressed = function () {
    bits = bits === 8 ? 4 : 8;
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var s = stepSize();
    var q = Math.round((w - lo) / s);
    var wq = lo + q * s;
    var err = wq - w;
    var y = p.height / 2;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(40, y, p.width - 40, y);
    p.stroke(36, 70, 216);
    for (var i = 0; i < levels(); i++) {
      var tx = xOf(lo + i * s);
      p.line(tx, y - 10, tx, y + 10);
    }
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(xOf(w), y - 36, 14);
    p.fill(36, 70, 216);
    p.circle(xOf(wq), y + 36, 14);
    p.stroke(20, 24, 31, 80);
    p.line(xOf(w), y - 36, xOf(wq), y + 36);
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.text("Grid: " + bits + "-bit, " + levels() + " levels, step " + s.toFixed(4), 40, 30);
    p.text("Real weight: " + w.toFixed(3), 40, y - 70);
    p.text("Stored value: " + wq.toFixed(3) + " (error " + err.toFixed(3) + ")", 40, y + 80);
  };
}
```

## Integers and a scale

A 16-bit float can represent many values. An 8-bit integer has 256 levels, and a 4-bit integer has 16. To store a float weight $w$ as an integer $q$, pick a scale $s$ (the size of one step) and a zero point $z$ (the integer that stands for zero, which shifts the grid so that zero is stored exactly):

$$q = \text{clip}\big(\text{round}(w / s) + z,\ q_{\min},\ q_{\max}\big), \qquad w' = s\,(q - z)$$

Here $q_{\min}$ and $q_{\max}$ are the smallest and largest integers the bit width allows, and $w'$ is the approximate weight the model uses at run time. The scale comes from the range of the weights:

$$s = \frac{w_{\max} - w_{\min}}{q_{\max} - q_{\min}}$$

Rounding is the source of error. Every weight lands on the nearest grid point, so the error is at most half a step, $s/2$. Fewer bits means a larger step, so more error.

## The worked example

Take six weights: $-1.2,\ -0.4,\ 0.0,\ 0.3,\ 0.9,\ 1.5$. Use 8-bit integers, so $q_{\min} = -128$ and $q_{\max} = 127$.

- Scale: $s = (1.5 - (-1.2)) / 255 = 0.010588$.
- Zero point: $z = \text{round}(-128 - (-1.2)/0.010588) = \text{round}(-14.67) = -15$.

Each weight is quantized, then restored:

| $w$ | $w / s$ | $q$ | $w'$ | error $w' - w$ |
|---|---|---|---|---|
| -1.2 | -113.33 | -128 | -1.196 | +0.004 |
| -0.4 | -37.78 | -53 | -0.402 | -0.002 |
| 0.0 | 0.00 | -15 | 0.000 | 0.000 |
| 0.3 | 28.33 | 13 | 0.296 | -0.004 |
| 0.9 | 85.00 | 70 | 0.900 | 0.000 |
| 1.5 | 141.67 | 127 | 1.504 | +0.004 |

The largest error is about 0.0035, which is inside the bound $s/2 = 0.0053$. Storage falls from 24 bytes for six float32 weights to 6 bytes of int8, plus one scale and one zero point for the group.

Now try 4-bit. There are 16 levels, so $s = 2.7 / 15 = 0.18$ and the bound is 0.09. The weight 0.3 sits at $0.3 / 0.18 = 1.67$, which rounds to 2, so it is stored as 0.36. The error is 0.06. That is still inside the bound, but it is about seventeen times the 8-bit error on this weight. This is the accuracy-memory trade-off: four bits halve the storage again, and the rounding error grows with every halving. Whether that is acceptable depends on the evaluation from the previous lesson, not on the arithmetic alone.

## Code

This block reproduces the 8-bit and 4-bit results.

```python
import numpy as np

w = np.array([-1.2, -0.4, 0.0, 0.3, 0.9, 1.5])

def quantize(w, bits):
    qmin, qmax = -2 ** (bits - 1), 2 ** (bits - 1) - 1
    lo, hi = w.min(), w.max()
    scale = (hi - lo) / (qmax - qmin)
    zero = int(np.round(qmin - lo / scale))
    q = np.clip(np.round(w / scale) + zero, qmin, qmax)
    return q.astype(np.int8), scale, zero

def dequantize(q, scale, zero):
    return scale * (q.astype(np.int32) - zero)

q, s, z = quantize(w, 8)
print("scale:", round(s, 6), "zero point:", z)
print("q:", q.tolist())
w8 = dequantize(q, s, z)
print("dequantized:", np.round(w8, 3).tolist())
print("max abs error int8:", round(float(np.max(np.abs(w8 - w))), 4))
print("bound s/2:", round(s / 2, 4))

q4, s4, z4 = quantize(w, 4)
w4 = dequantize(q4, s4, z4)
print("max abs error int4:", round(float(np.max(np.abs(w4 - w))), 4))
print("bytes as float64:", w.nbytes, "as int8:", q.nbytes)

# Serving arithmetic (hypothetical step times, for illustration only)
print("tokens per second at batch 1:", round(1 / 0.014, 1))
print("total tokens per second at batch 8:", round(8 / 0.016, 1))
print("tokens per second for each user at batch 8:", round(1 / 0.016, 1))
```

Expected output: scale 0.010588, zero point -15, the six integers `[-128, -53, -15, 13, 70, 127]`, the dequantized values, a max error of 0.0035 against a bound of 0.0053, and 0.06 for int4. The byte counts are 48 and 6, because NumPy stores Python floats as 64-bit. The last three lines are the serving arithmetic.

## Latency and throughput

Latency is how long one user waits. Throughput is how many tokens the machine produces in total. Decoding reads the weights once per step no matter how many sequences are in the batch, so putting several requests into one step shares that read. The example above assumes 14 ms per step at batch 1 and 16 ms per step at batch 8, which are invented numbers chosen for the arithmetic. Under that assumption the machine produces 500 tokens per second in total at batch 8, up from 71.4, while each user drops from 71.4 to 62.5 tokens per second. Real steps get slower as the batch grows, because the cache and the arithmetic grow too.

Quantization helps both sides of the trade. Smaller weights mean fewer bytes per step, so each step is faster, and the memory saved holds a larger batch or a longer cache. Measure both the speed and the quality, because a faster model with worse answers is not an improvement.

## Where this shows up in LLMs

Most open-weight models are shared in several quantized versions, and many serving stacks quantize at load time. Model providers batch requests across users behind the scenes, which is why a reply can slow down during busy hours. The idea is the same at every scale: fewer bits per weight and more requests per step, each paid for in accuracy or latency.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What does the zero point do in an integer quantization scheme?",
      "options": [
        "It sets the number of bits",
        "It shifts the integer grid so that the value zero is stored exactly",
        "It makes the model train faster",
        "It removes the rounding error completely"
      ],
      "answer": 1,
      "explain": "The zero point places zero on the integer grid. Rounding error still exists for other values."
    },
    {
      "q": "A weight of 0.3 is stored with a 4-bit scale of 0.18. Which is the best description of the result?",
      "options": [
        "It is stored exactly with no error",
        "It is stored as 0.36, with an error of 0.06, which is within the bound of half a step",
        "It is stored as 0.18 with an error of 0.12",
        "It cannot be stored at 4 bits"
      ],
      "answer": 1,
      "explain": "0.3 divided by 0.18 is 1.67, which rounds to 2, giving 0.36. The bound is 0.09, so the error of 0.06 is allowed."
    },
    {
      "q": "Why can a bigger batch raise total tokens per second even though each user gets fewer tokens per second?",
      "options": [
        "The batch makes the weights smaller",
        "One weight read per step serves many sequences, so total output rises",
        "Users wait less for the first token",
        "Decoding skips the weights when the batch is large"
      ],
      "answer": 1,
      "explain": "Decoding reads the weights once per step, so sharing that read across sequences raises total output, although each sequence slows down."
    },
    {
      "q": "Quantization makes the weights smaller. Why is that not enough to call the change an improvement?",
      "options": [
        "Smaller weights always make answers more accurate",
        "Rounding error can lower answer quality, so the change must be measured against an evaluation",
        "Quantized models cannot be served",
        "Integers are slower than floats on every machine"
      ],
      "answer": 1,
      "explain": "A smaller model that answers worse is a trade-off, not a gain. Measure quality on a golden set before accepting it."
    }
  ]
}
```
