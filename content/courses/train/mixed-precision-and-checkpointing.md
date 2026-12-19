---
title: "Mixed precision and checkpointing"
summary: "Training a model needs far more memory than its weights. Low-precision numbers, loss scaling and activation checkpointing shrink that bill."
---

Training a 1 billion parameter model needs more memory than the model file. Every parameter has a gradient, and the optimizer keeps extra running averages for every parameter. Activations from the forward pass add more on top. Two techniques cut this bill: mixed precision, which stores numbers in fewer bits, and activation checkpointing, which throws away some intermediate values and recomputes them later.

## The picture

Drag left and right to change a value on a log scale. Each row shows one number format as a row of bits, then a bar showing the range it can hold. Watch which formats fail as the value gets very small or very large.

```p5
// @title Which number formats can hold this value?
// @height 320
// @caption Drag left and right to change the value. Grey text means the format cannot hold it: too small becomes zero, too large becomes infinity.
function sketch(p, size) {
  var t = 0.45;
  var L = 130, R = 30;
  var fmts = [
    {name: "fp32", e: 8, m: 23, lo: -38, hi: 38},
    {name: "bf16", e: 8, m: 7, lo: -38, hi: 38},
    {name: "fp16", e: 5, m: 10, lo: -7.2, hi: 4.8}
  ];
  function W() { return p.width - L - R; }
  function lx(lg) { return L + (lg + 9) / 15 * W(); }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { t = Math.max(0, Math.min(1, (p.mouseX - L) / W())); };
  p.mouseDragged = function () { t = Math.max(0, Math.min(1, (p.mouseX - L) / W())); };
  p.draw = function () {
    p.background(250, 250, 251);
    var lg = -9 + t * 15;
    for (var i = 0; i < fmts.length; i++) {
      var f = fmts[i];
      var y = 30 + i * 60;
      var total = 1 + f.e + f.m;
      var cw = W() / total, x = L;
      p.noStroke();
      p.fill(255, 79, 31); p.rect(x, y, cw, 24); x += cw;
      p.fill(36, 70, 216); p.rect(x, y, cw * f.e, 24); x += cw * f.e;
      p.fill(14, 140, 122); p.rect(x, y, cw * f.m, 24);
      p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.RIGHT, p.CENTER);
      p.text(f.name, L - 12, y + 12);
      p.fill(36, 70, 216, 60);
      p.rect(lx(Math.max(-9, f.lo)), y + 34, lx(Math.min(6, f.hi)) - lx(Math.max(-9, f.lo)), 6);
      var ok = lg >= f.lo && lg <= f.hi;
      var word = ok ? "fits" : (lg > f.hi ? "overflows" : "underflows to zero");
      p.fill(ok ? 20 : 110, ok ? 24 : 118, ok ? 31 : 129);
      p.textAlign(p.LEFT, p.CENTER);
      p.text(f.name + ": " + word, L, y + 46);
    }
    // number line
    p.stroke(20, 24, 31, 60); p.strokeWeight(1);
    p.line(L, 226, p.width - R, 226);
    p.noStroke(); p.fill(110, 118, 129); p.textSize(13); p.textAlign(p.CENTER, p.TOP);
    var ticks = [-9, -6, -3, 0, 3, 6];
    for (var k = 0; k < ticks.length; k++) {
      p.text("1e" + ticks[k], lx(ticks[k]), 234);
    }
    // marker
    p.stroke(255, 79, 31, 170); p.strokeWeight(1.5);
    p.line(lx(lg), 20, lx(lg), 226);
    p.noStroke(); p.fill(255, 79, 31); p.circle(lx(lg), 226, 12);
    p.fill(20, 24, 31); p.textAlign(p.LEFT, p.TOP);
    p.text("value about " + Math.pow(10, lg).toExponential(2), L, 268);
    p.fill(110, 118, 129);
    p.text("red: sign, blue: exponent, teal: mantissa", L, 290);
  };
}
```

Each row is a stack of bits: one sign bit, then the exponent bits, then the mantissa bits. The exponent sets the range and the mantissa sets the precision. Watch how bf16 keeps the wide range of fp32 while fp16 runs out of range much sooner.

## Floating point formats

A floating point number is written as $(-1)^s \cdot 2^{e - b} \cdot (1 + m / 2^{M})$. Here $s$ is the sign bit, $e$ is the stored exponent, $b$ is a fixed bias, $m$ is the stored mantissa read as an integer, and $M$ is the number of mantissa bits. The exponent decides how large or small the number can be. The mantissa decides how finely it can be spaced.

| Format | Sign | Exponent | Mantissa | Total bits | Largest value |
|---|---|---|---|---|---|
| fp32 | 1 | 8 | 23 | 32 | about $3.4 \times 10^{38}$ |
| bf16 | 1 | 8 | 7 | 16 | about $3.4 \times 10^{38}$ |
| fp16 | 1 | 5 | 10 | 16 | 65504 |

bf16 (bfloat16) is a 16 bit format that keeps the 8 exponent bits of fp32 and throws away 16 of its mantissa bits. Its range matches fp32, so large or tiny gradients do not overflow or vanish. It only has about two decimal digits of precision. fp16 has more mantissa bits, so it is more precise, but its 5 exponent bits give a largest value of 65504. Small gradients fall below its smallest normal value and lose bits, or fall below its smallest subnormal value and become zero.

## Mixed precision training

The usual recipe keeps a copy of every weight in fp32, called the master weights. The forward and backward passes run in bf16 or fp16, which is faster on modern GPUs and uses half the memory for activations. The gradients are converted to fp32 and the optimizer updates the master weights. The small updates then accumulate in full precision.

With fp16, gradients can still underflow to zero before the update. The fix is loss scaling. Multiply the loss by a large number $S$ before the backward pass, so every gradient is multiplied by $S$ too. Divide the gradients by $S$ again before the optimizer step. The arithmetic is the same, but the intermediate gradients now sit in the representable range.

## The memory budget for Adam

Adam keeps two running averages for each parameter, the first moment $m$ and the second moment $v$. With mixed precision, one parameter costs:

- 2 bytes for the bf16 weight used in the forward pass,
- 2 bytes for the bf16 gradient,
- 4 bytes for the fp32 master weight,
- 4 bytes for the fp32 first moment,
- 4 bytes for the fp32 second moment.

That is 16 bytes per parameter. Pure fp32 training also costs 16 bytes per parameter (4 for weight, 4 for gradient, 4 for each moment), so mixed precision does not save memory on this state. It saves time, and it saves memory on activations.

## The worked example

Take a model with $N = 10^9$ parameters trained with Adam in mixed precision. Multiply each state by $N$:

1. Bf16 weights: $2 \times 10^9$ bytes, or 2 GB.
2. Bf16 gradients: $2 \times 10^9$ bytes, or 2 GB.
3. Fp32 master weights: $4 \times 10^9$ bytes, or 4 GB.
4. Adam moments: $8 \times 10^9$ bytes, or 8 GB together.

The total is $16 \times 10^9$ bytes, which is 16 GB in decimal units, or about 14.9 GiB in binary units. This excludes activations, the CUDA context, and memory fragmentation, which all add more. The point is the ratio: the optimizer state is 12 of the 16 bytes per parameter, so Adam dominates the budget even when the weights are small.

Activations depend on batch size and sequence length rather than on $N$ alone, so they are the part you control by checkpointing.

## Activation checkpointing

During the forward pass, each layer stores its input and output so the backward pass can compute gradients. For a deep network this stored activation memory can exceed the parameter memory. Activation checkpointing stores only a few layer inputs, called checkpoints. In the backward pass, the layers between two checkpoints are run forward again to rebuild the values they need.

The trade is memory for compute. A common accounting says a training step costs about 6 FLOPs per parameter per token, and a full recompute adds one more forward pass, about 2 FLOPs per parameter per token. So the step costs about 8 instead of 6, which is $8 / 6 \approx 1.333$, or roughly a third more compute. In return, activation memory drops from growing with the full depth to growing with the spacing between checkpoints.

## Measure it

```python
import numpy as np

# The smallest float16 gradient that matters for this example
g = np.float32(1e-8)

# Without loss scaling, the gradient underflows to zero in fp16
print("fp16 value of 1e-8:", float(np.float16(g)))

# Loss scaling: multiply by S before casting to fp16, divide after
S = np.float32(1024.0)
scaled = np.float16(g * S)
print("scaled gradient in fp16:", float(scaled))
print("unscaled back in fp32:", float(np.float32(scaled) / S))
err = abs(float(np.float32(scaled) / S) - float(g)) / float(g)
print("relative error after unscaling:", round(err, 4))

# Memory budget for 1B parameters with Adam, mixed precision
N = 1_000_000_000
bytes_per_param = {
    "bf16 weights": 2,
    "bf16 gradients": 2,
    "fp32 master weights": 4,
    "fp32 Adam first moment": 4,
    "fp32 Adam second moment": 4,
}
total = 0
for name, b in bytes_per_param.items():
    total += b * N
    print(f"{name}: {b * N / 1e9:.1f} GB")
print(f"total: {total / 1e9:.1f} GB = {total / 2**30:.1f} GiB")
print("recompute cost ratio (8 / 6):", round(8 / 6, 3))
```

## Where this shows up in LLMs

Large models are trained almost always in bf16 because its fp32-sized range avoids most loss scaling trouble. Teams still use fp32 master weights and optimizer state, which is why memory planning for training is mostly about optimizer state, not weights. Checkpointing is standard in long-context training, where activations grow with sequence length, and it is the reason a training run can fit on hardware that could not hold every activation at once.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does bf16 avoid most of the overflow and underflow problems of fp16?",
      "options": [
        "It stores more mantissa bits than fp32",
        "It has no sign bit, so values cannot go negative",
        "It keeps the 8 exponent bits of fp32, so its range matches fp32",
        "It rounds every gradient to the nearest integer"
      ],
      "answer": 2,
      "explain": "The exponent sets the range, and bf16 has the same 8 exponent bits as fp32. It has fewer mantissa bits than fp32, so it is less precise, not more."
    },
    {
      "q": "A gradient of 1e-8 becomes zero when cast to fp16. Using a loss scale of 1024, what happens to the gradient before the cast?",
      "options": [
        "It is divided by 1024, which makes it smaller and still underflows",
        "It is multiplied by 1024, so it sits in the representable range and survives the cast",
        "It is replaced by the master weight",
        "Nothing changes, because the scale only affects the optimizer"
      ],
      "answer": 1,
      "explain": "Multiplying by 1024 raises the gradient to about 1.03e-5, which fp16 can store. The division by 1024 happens after the cast, in fp32, to recover the true size. Dividing first would make the underflow worse."
    },
    {
      "q": "Using the worked example, how many bytes per parameter does the full training state take for Adam with fp32 moments and mixed precision (weights, gradients and optimizer state together)?",
      "options": [
        "12 bytes, the moments plus the fp32 master weight",
        "8 bytes, the two Adam moments only",
        "2 bytes, the bf16 weights",
        "16 bytes, all five states together"
      ],
      "answer": 3,
      "explain": "The five states are 2 + 2 + 4 + 4 + 4 = 16 bytes per parameter. The 12 bytes count only the fp32 master weight and the two moments, leaving out the bf16 weights and gradients."
    },
    {
      "q": "What does activation checkpointing trade?",
      "options": [
        "Extra recomputation for lower activation memory",
        "Precision for speed",
        "Memory for a smaller vocabulary",
        "Gradient accuracy for more parameters"
      ],
      "answer": 0,
      "explain": "Checkpointing discards most activations and recomputes them in the backward pass. That costs roughly a third more compute in the common accounting, and it saves activation memory. It does not change precision or the vocabulary."
    }
  ]
}
```
