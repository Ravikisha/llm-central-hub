---
title: "Mixed precision training basics"
summary: "Mixed precision runs matrix multiplies in 16-bit floats for speed and memory savings while keeping master weights and updates in 32-bit."
---

Training a modern network in full 32-bit floating point (**FP32**) spends twice the memory bandwidth and storage needed for most matrix multiplies. Switching blindly to 16-bit (**FP16** or **BF16**) breaks training because tiny gradients vanish and small weight updates round away to zero. **Mixed precision training** keeps the fast, compact work in 16 bits and protects the delicate arithmetic in 32 bits.

Drag left and right in the sketch below to sweep a positive number's magnitude from $10^{-10}$ to $10^{6}$. Each bar shows how FP32, BF16, and FP16 handle that value: clean normal representation (teal), loss of precision or subnormal range (cobalt), or overflow/underflow failure (signal orange). Notice that BF16 shares FP32's wide exponent range while FP16 runs out of room at both ends.

```p5
// @title Dynamic range of FP32, BF16, and FP16
// @height 330
// @caption Drag left and right to test different magnitudes across all three formats.
function sketch(p, size) {
  var logVal = -6.0;
  var minLog = -10;
  var maxLog = 6;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      logVal = p.constrain(p.map(p.mouseX, 110, p.width - 30, minLog, maxLog), minLog, maxLog);
    }
  };

  function statusFP16(lv) {
    if (lv < -7.22) { return "underflow to 0"; }
    if (lv < -4.21) { return "subnormal (low precision)"; }
    if (lv <= 4.82) { return "normal (10-bit mantissa)"; }
    return "overflow to inf";
  }

  function statusBF16(lv) {
    return "normal (7-bit mantissa)";
  }

  function statusFP32(lv) {
    return "normal (23-bit mantissa)";
  }

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 110, R = p.width - 30;
    function X(lv) { return L + ((lv - minLog) / (maxLog - minLog)) * (R - L); }

    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Test magnitude: 10^(" + logVal.toFixed(1) + ")", L, 18);

    var rows = [
      { label: "FP32 (1/8/23)", y: 72, st: statusFP32(logVal) },
      { label: "BF16 (1/8/7)", y: 138, st: statusBF16(logVal) },
      { label: "FP16 (1/5/10)", y: 204, st: statusFP16(logVal) }
    ];

    for (var i = 0; i < rows.length; i++) {
      var row = rows[i];
      p.noStroke();
      p.fill(20, 24, 31);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(row.label, L - 12, row.y + 15);

      if (i === 0) {
        p.fill(14, 140, 122);
        p.rect(L, row.y, R - L, 30, 4);
      } else if (i === 1) {
        p.fill(36, 70, 216);
        p.rect(L, row.y, R - L, 30, 4);
      } else {
        var xSub = X(-7.22), xNorm = X(-4.21), xMax = X(4.82);
        p.fill(255, 79, 31);
        p.rect(L, row.y, xSub - L, 30, 4);
        p.fill(36, 70, 216);
        p.rect(xSub, row.y, xNorm - xSub, 30);
        p.fill(14, 140, 122);
        p.rect(xNorm, row.y, xMax - xNorm, 30);
        p.fill(255, 79, 31);
        p.rect(xMax, row.y, R - xMax, 30, 4);
      }

      p.fill(110, 118, 129);
      p.textAlign(p.LEFT, p.TOP);
      p.text(row.st, L, row.y + 34);
    }

    var mx = X(logVal);
    p.stroke(20, 24, 31);
    p.strokeWeight(2);
    p.line(mx, 56, mx, 256);

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var e = -10; e <= 6; e += 2) {
      var ex = X(e);
      p.line(ex, 260, ex, 268);
      p.noStroke();
      p.fill(110, 118, 129);
      p.textAlign(p.CENTER, p.TOP);
      p.text("1e" + e, ex, 272);
      p.stroke(20, 24, 31, 30);
    }

    p.noStroke();
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Teal: wide normal   Cobalt: coarser or subnormal   Orange: flush to 0 or inf", L, 298);
  };
}
```

## Three floating-point formats

A floating-point number stores three fields: a **sign** bit, an **exponent** (which sets the range of magnitudes), and a **mantissa** (which sets the precision, or gap between neighbouring values).

| Format | Bits (sign / exp / mantissa) | Max finite | Min positive normal | Step size near 1 ($2^{-m}$) |
|---|---|---|---|---|
| FP32 | 1 / 8 / 23 | $3.403 \times 10^{38}$ | $1.175 \times 10^{-38}$ | $1.192 \times 10^{-7}$ |
| BF16 | 1 / 8 / 7 | $3.390 \times 10^{38}$ | $1.175 \times 10^{-38}$ | $7.812 \times 10^{-3}$ |
| FP16 | 1 / 5 / 10 | $65{,}504.0$ | $6.104 \times 10^{-5}$ | $9.766 \times 10^{-4}$ |

Notice the trade-off between the two 16-bit formats. **FP16** spends more bits on the mantissa, giving finer precision near $1.0$, but its 5-bit exponent cuts both ends severely. Its smallest positive subnormal number is $5.960 \times 10^{-8}$, and anything larger than $65{,}504$ overflows to infinity. **BF16** (brain float 16) copies FP32's 8-bit exponent exactly, keeping the huge range while accepting coarser spacing between nearby numbers.

## Why naive 16-bit training fails

Three numerical bugs appear when every tensor and update stays in 16 bits:

- **Gradient underflow (FP16).** Small gradients during late training fall below FP16's normal range ($6.104 \times 10^{-5}$) or flush straight to zero, erasing the learning signal for those weights.
- **Overflow (FP16).** Large activations or unclipped gradients can cross $65{,}504$ and turn into `inf` or `NaN`.
- **Swallowed updates (both FP16 and BF16).** When a weight has magnitude $1.0$ and the update $\Delta w$ is smaller than half the gap to the next representable number, subtracting $\Delta w$ rounds right back to $1.0$. The model appears to train while weights freeze.

## Loss scaling and master weights

Mixed precision fixes these problems with two simple steps. First, keep a **master copy** of the weights in FP32, and cast them down to 16 bits only for the forward and backward matrix multiplies:

$$
w_{\text{fp32}} \leftarrow w_{\text{fp32}} - \eta\, g, \qquad w_{16} = \operatorname{cast}(w_{\text{fp32}})
$$

Here $w_{\text{fp32}}$ is the master weight, $\eta$ is the learning rate, $g$ is the unscaled FP32 gradient, and $w_{16}$ is the 16-bit copy used in the next forward pass. Even when a single step is too small to move $w_{16}$, the master copy accumulates tiny updates until they cross a 16-bit step boundary.

Second, when training in FP16, multiply the loss by a **loss scale factor** $S$ before backpropagation, then divide the gradients back down in FP32 before updating:

$$
\tilde{g} = S \cdot \nabla_w L, \qquad g = \frac{\tilde{g}}{S}
$$

Here $\nabla_w L$ is the true gradient, $\tilde{g}$ is the scaled gradient computed safely inside FP16's normal range, and $S$ is a power of two (such as $4096$). Dynamic loss scaling raises $S$ when training runs cleanly and halves $S$ while skipping the step whenever an `inf` or `NaN` appears. Because BF16 matches FP32's exponent range, BF16 runs generally skip loss scaling.

## The worked example

Start with an illustrative weight $w = 1.0$, learning rate $\eta = 0.01$, and gradient $g = 0.02$, so the update is $\Delta w = 0.0002$.

- One step in FP32: $1.0 - 0.0002 = 0.999800$.
- One step in pure FP16: $1.000000$. The update vanishes completely.
- One step in pure BF16: $1.000000$. It vanishes there too, because BF16's gap near $1.0$ is even coarser ($0.007812$).

Repeat that same update $20$ times. Pure FP16 stays stuck at $1.000000$. An FP32 master weight accumulates all $20$ steps cleanly to $0.996001$, and its cast FP16 copy moves to $0.996094$.

Now test a tiny gradient $g = 2.0 \times 10^{-8}$ in FP16. Cast directly, it flushes to `0.0`. Multiply by scale factor $S = 4096$ first: $\tilde{g} = 8.189678 \times 10^{-5}$ in FP16, safely inside the normal range. Dividing back in FP32 gives $1.999433 \times 10^{-8}$, a relative error of only $0.03\%$. Still, $S$ cannot grow without limit: a gradient of $10.0$ scales safely to $40{,}960.0$, while $20.0$ scales to $81{,}920$ and overflows FP16 to `inf`.

For memory, storing an illustrative $1$ billion parameters takes $4.0$ GB in FP32 (decimal GB, $10^9$ bytes), $2.0$ GB in FP16 or BF16 alone, and $6.0$ GB when holding both an FP32 master copy and a 16-bit working copy. Even with that extra copy, large forward activations drop roughly in half, which dominates memory on long sequences.

## Try it in Python

This NumPy script reproduces every rounding result, the loss scaling calculation, and the memory figures.

```python
import numpy as np

def to_bf16(x):
    """Round a float32 array or scalar to bfloat16 (round-to-nearest-even)."""
    arr = np.asarray(x, dtype=np.float32)
    bits = arr.view(np.uint32)
    bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return ((bits + bias) & np.uint32(0xFFFF0000)).view(np.float32)

# Format limits
fp32 = np.finfo(np.float32)
fp16 = np.finfo(np.float16)
fp16_min_sub = float(np.nextafter(np.float16(0.0), np.float16(1.0)))
print("FP32 max:", f"{fp32.max:.3e}", "min normal:", f"{fp32.tiny:.3e}", "eps:", f"{fp32.eps:.3e}")
print("FP16 max:", f"{fp16.max:.1f}", "min normal:", f"{fp16.tiny:.3e}", "eps:", f"{fp16.eps:.3e}")
print("FP16 min subnormal:", f"{fp16_min_sub:.3e}")
print("BF16 eps (2^-7):", f"{2.0 ** -7:.3e}")

# 1. Swallowed weight update: w = 1.0, lr = 0.01, g = 0.02 -> delta = 0.0002
w_init, lr, g = 1.0, 0.01, 0.02
delta = lr * g
print("delta:", delta)
print("1 step FP32:", f"{float(np.float32(w_init) - np.float32(delta)):.6f}")
print("1 step FP16:", f"{float(np.float16(w_init) - np.float16(delta)):.6f}")
print("1 step BF16:", f"{float(to_bf16(to_bf16(w_init) - to_bf16(delta))):.6f}")

# 20 repeated steps: pure FP16 vs FP32 master weight
w_fp16 = np.float16(w_init)
w_master = np.float32(w_init)
for _ in range(20):
    w_fp16 = w_fp16 - np.float16(delta)
    w_master = w_master - np.float32(delta)
print("20 steps pure FP16:", f"{float(w_fp16):.6f}")
print("20 steps FP32 master:", f"{float(w_master):.6f}")
print("cast master to FP16:", f"{float(np.float16(w_master)):.6f}")

# 2. Gradient underflow and loss scaling in FP16
g_small = np.float32(2.0e-8)
scale = np.float32(4096.0)
g_raw_fp16 = np.float16(g_small)
g_scaled_fp16 = np.float16(g_small * scale)
g_unscaled = np.float32(g_scaled_fp16) / scale
rel_err = abs(float(g_unscaled) - float(g_small)) / float(g_small)
print("raw small g in FP16:", float(g_raw_fp16))
print("scaled g (S=4096) in FP16:", f"{float(g_scaled_fp16):.6e}")
print("unscaled g (FP32):", f"{float(g_unscaled):.6e}")
print("relative error:", f"{rel_err * 100:.2f}%")

# Overflow check when scaling hits FP16 max (65504)
with np.errstate(over="ignore"):
    print("10.0 * 4096 in FP16:", float(np.float16(np.float32(10.0) * scale)))
    print("20.0 * 4096 in FP16:", float(np.float16(np.float32(20.0) * scale)))

# 3. Illustrative memory for 1 billion parameters (decimal GB = 10^9 bytes)
params = 1_000_000_000
print("1B params FP32 (GB):", round(params * 4 / 1e9, 1))
print("1B params FP16/BF16 (GB):", round(params * 2 / 1e9, 1))
print("1B params FP32 master + FP16 copy (GB):", round(params * 6 / 1e9, 1))
```

## Where this shows up in LLMs

Modern LLM pre-training almost always runs forward and backward matrix multiplications in BF16 (or FP16 with dynamic loss scaling on older accelerators) while keeping master weights, optimiser states, and sensitive reductions like softmax and normalisation in FP32. That split cuts activation memory and taps fast 16-bit hardware units without giving up convergence stability. Newer hardware extends this same pattern to FP8 matrix multiplies with FP32 accumulation.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does BF16 usually skip loss scaling during training, unlike FP16?",
      "options": [
        "BF16 has more mantissa bits than FP16",
        "BF16 stores master weights automatically",
        "BF16 cannot overflow on any value",
        "BF16 uses an 8-bit exponent, matching FP32's dynamic range"
      ],
      "answer": 3,
      "explain": "Loss scaling prevents tiny FP16 gradients from underflowing and large values from overflowing its narrow 5-bit exponent. BF16 shares FP32's 8-bit exponent, so tiny gradients rarely flush to zero."
    },
    {
      "q": "In the worked example, why did 20 pure FP16 steps leave w at 1.000000 while an FP32 master weight reached 0.996001?",
      "options": [
        "Each individual delta of 0.0002 rounded away against 1.0 in FP16, while FP32 accumulated all 20 small steps",
        "FP16 ignores subtraction operations",
        "Loss scaling was turned off during the FP16 loop",
        "The learning rate became zero after the first step"
      ],
      "answer": 0,
      "explain": "Because 0.0002 is smaller than half the gap between FP16 numbers just below 1.0, each step rounds back to 1.0. Keeping an FP32 master copy preserves every small update until their sum moves the cast copy."
    },
    {
      "q": "In the worked example with scale factor S = 4096, what happens to a gradient of 20.0 in FP16?",
      "options": [
        "It underflows to 0.0",
        "It keeps 0.03% relative error",
        "It overflows to inf because 81,920 exceeds FP16's max of 65,504",
        "It automatically switches to BF16"
      ],
      "answer": 2,
      "explain": "Scaling lifts small gradients out of underflow, but if S is too large, big gradients cross 65,504 and turn into inf. That is why dynamic loss scaling halves S and skips the step when overflow happens."
    },
    {
      "q": "Why do mixed precision setups still keep an FP32 master copy of the weights?",
      "options": [
        "To make matrix multiplies run twice as fast",
        "To accumulate small weight updates that would otherwise round away in 16-bit formats",
        "To remove the need for backpropagation",
        "Because BF16 cannot store negative numbers"
      ],
      "answer": 1,
      "explain": "Both FP16 and BF16 have much coarser spacing than FP32 near 1.0. Storing master weights in FP32 ensures tiny gradient steps add up accurately across iterations."
    }
  ]
}
```
