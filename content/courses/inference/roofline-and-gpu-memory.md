---
title: "The roofline model and GPU memory"
summary: "A kernel is limited either by arithmetic or by data movement. Arithmetic intensity says which, and the roofline plot shows the ceiling. The memory hierarchy is how kernels lower the data movement."
---

Two kernels can run the same number of multiplications and still differ by a factor of hundreds in speed. The difference is how much data they move for each multiplication. A GPU can compute far faster than it can fetch numbers from its main memory, so a kernel that moves a lot of data for little arithmetic is stuck waiting. The roofline model is a simple picture of that trade-off.

Drag across the plot to change the arithmetic intensity of a kernel. The dot slides along the roof, and its height is the speed it can reach.

```p5
// @title Roofline: speed against arithmetic intensity
// @height 360
// @caption Drag left and right to change arithmetic intensity (FLOPs per byte, log scale). Illustrative peak 300 TFLOP/s and 1,000 GB/s.
function sketch(p, size) {
  var peak = 300;          // TFLOP/s, illustrative
  var bw = 1.0;            // TB/s, illustrative (1,000 GB/s)
  var left = 70, right = 30, top = 30, bottom = 50;
  var xMin = -1, xMax = 4;  // log10 of intensity: 0.1 to 10,000
  var yMin = -1, yMax = 3;  // log10 of TFLOP/s: 0.1 to 1,000
  var ai = 1;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function xPos(v) { return left + (v - xMin) / (xMax - xMin) * (p.width - left - right); }
  function yPos(v) { return p.height - bottom - (v - yMin) / (yMax - yMin) * (p.height - top - bottom); }
  function setFromX() {
    var f = p.constrain((p.mouseX - left) / (p.width - left - right), 0, 1);
    ai = Math.pow(10, xMin + f * (xMax - xMin));
  }
  p.mousePressed = setFromX;
  p.mouseDragged = setFromX;
  p.draw = function () {
    p.background(250, 250, 251);
    var ridge = peak / bw;
    var attain = Math.min(peak, ai * bw);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var e = xMin; e <= xMax; e++) p.line(xPos(e), top, xPos(e), p.height - bottom);
    for (var f2 = yMin; f2 <= yMax; f2++) p.line(left, yPos(f2), p.width - right, yPos(f2));
    // roof: slope then ceiling
    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    p.line(xPos(xMin), yPos(Math.log10(0.1 * bw)), xPos(Math.log10(ridge)), yPos(Math.log10(peak)));
    p.line(xPos(Math.log10(ridge)), yPos(Math.log10(peak)), xPos(xMax), yPos(Math.log10(peak)));
    // marker
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(xPos(Math.log10(ai)), yPos(Math.log10(attain)), 14);
    p.fill(20, 24, 31);
    p.textSize(13);
    p.text("Intensity " + ai.toFixed(1) + " FLOP/byte: reaches " + attain.toFixed(1) + " TFLOP/s", left, 20);
    p.fill(110, 118, 129);
    p.text("Ridge point: " + ridge.toFixed(0) + " FLOP/byte", xPos(Math.log10(ridge)) + 6, yPos(Math.log10(peak)) + 18);
    p.text("Arithmetic intensity (FLOP per byte, log scale)", left, p.height - 16);
    p.text("Speed (TFLOP/s)", 8, top + 12);
  };
}
```

## Arithmetic intensity

**Arithmetic intensity** is the number of floating-point operations a kernel performs divided by the bytes it moves to and from memory:

$$I = \frac{\text{FLOPs}}{\text{bytes moved}}$$

Here $I$ is the intensity in FLOP per byte, FLOPs counts the multiplications and additions, and bytes moved counts reads and writes to main memory. A kernel that touches each number once and does a few operations on it has a low intensity. A kernel that reuses each number many times has a high one.

## The roofline

The roofline model says a kernel's best possible speed is the smaller of two limits. The **compute ceiling** is the chip's peak FLOP rate, $P$. The **memory slope** is the bandwidth $B$ times the intensity, $I \times B$. So the attainable speed is

$$\text{speed} = \min(P,\; I \times B)$$

On a log-log plot, the memory limit is a straight line of slope one, and the compute limit is a flat ceiling. The two meet at the **ridge point**, $I_{\text{ridge}} = P / B$. Kernels left of the ridge are memory-bound, and kernels right of it are compute-bound. The ridge is a property of the hardware, not the program.

## The worked example

These hardware numbers are illustrative, chosen for arithmetic, not taken from any specific device. Take a peak of $P = 300$ TFLOP/s and a bandwidth of $B = 1{,}000$ GB/s.

- Ridge point: $300 \times 10^{12} / 1{,}000 \times 10^{9} = 300$ FLOP per byte.

Now place two kernels. Both multiply a weight matrix in fp16, so each weight takes 2 bytes.

- **Decode, batch size 1.** Each weight is multiplied by one vector. A multiply and an add make 2 FLOPs per weight, and the weight costs 2 bytes to read. So $I = 2 / 2 = 1$ FLOP per byte. Attainable speed is $\min(300, 1 \times 1) = 1$ TFLOP/s, which is about 0.3 percent of the peak. The kernel is far left of the ridge.
- **Decode, batch size $B$.** Each weight now serves $B$ vectors, so $I = B$. The kernel reaches the compute ceiling only at $B = 300$.
- **Prefill, 1,000 prompt tokens.** Each weight is multiplied by 1,000 token vectors, so $I \approx 1{,}000$. Attainable speed is $\min(300, 1{,}000) = 300$ TFLOP/s, the ceiling. The kernel is compute-bound.

Activation reads and cache traffic are ignored here, which is a simplification. The conclusion holds: a single decode stream sits deep in the memory-bound region, and prefill sits in the compute-bound region.

## The memory hierarchy

The intensity of a kernel is not fixed. It depends on how much data the kernel fetches from main memory, and that depends on where the data sits while it is used. A GPU has a hierarchy of memories, each faster and smaller than the one below it.

- **Registers** sit inside each compute unit. They are the fastest storage, private to a thread, and very small.
- **Shared memory** (or an L1 cache) is on-chip, shared by the threads of one block of work. Programmers control it directly in many kernels.
- **L2 cache** is on-chip and shared across the whole chip.
- **High-bandwidth memory (HBM)** is the large, off-chip memory that holds weights and caches. It is the one the roofline's bandwidth refers to.

A good kernel loads a tile of data from HBM once, reuses it many times from shared memory or registers, and writes the result once. That reuse raises the intensity of the kernel without changing the arithmetic. Most of the speed in optimised GPU code comes from this kind of reuse, which is why memory layout is as important as the maths.

## Code

```python
peak = 300e12         # illustrative, FLOP per second
bw = 1000e9           # illustrative, bytes per second

ridge = peak / bw
print("ridge point (FLOP per byte):", ridge)

def attainable(intensity):
    return min(peak, intensity * bw)

# Decode: each fp16 weight gives 2 FLOPs for 2 bytes, scaled by batch size
for B in [1, 8, 300]:
    I = 2 * B / 2
    print(f"decode batch {B}: intensity {I:.0f}, attainable {attainable(I)/1e12:.1f} TFLOP/s")

# Prefill: each fp16 weight is reused for every prompt token
L = 1000
I = 2 * L / 2
print(f"prefill {L} tokens: intensity {I:.0f}, attainable {attainable(I)/1e12:.1f} TFLOP/s")
print("fraction of peak at batch 1:", round(attainable(1) / peak * 100, 2), "percent")
```

Expected output: ridge point 300.0. Decode at batch 1 has intensity 1 and reaches 1.0 TFLOP/s. Batch 8 gives 8.0 TFLOP/s and batch 300 gives 300.0 TFLOP/s. Prefill of 1,000 tokens has intensity 1000 and reaches 300.0 TFLOP/s. The fraction at batch 1 is 0.33 percent.

## Where this shows up in LLMs

The roofline explains most inference design choices. Batching moves decode rightward along the plot. Quantising weights to fewer bits lowers bytes per weight and so raises intensity. Fused kernels such as attention implementations keep intermediate data in on-chip memory instead of writing it to HBM, which raises the intensity of the whole attention step. When engineers say a kernel is "bandwidth-bound", they are placing it on this plot.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What does a kernel's arithmetic intensity measure?",
      "options": [
        "The clock speed of the chip",
        "FLOPs performed per byte moved from memory",
        "The number of threads it launches",
        "The size of the model in bytes"
      ],
      "answer": 1,
      "explain": "Intensity is FLOPs divided by bytes moved. The tempting clock-speed answer describes hardware, not the kernel."
    },
    {
      "q": "With illustrative peak 300 TFLOP/s and bandwidth 1,000 GB/s, what is the ridge point?",
      "options": [
        "3 FLOP per byte",
        "30 FLOP per byte",
        "300 FLOP per byte",
        "3,000 FLOP per byte"
      ],
      "answer": 2,
      "explain": "The ridge is peak divided by bandwidth: 300e12 / 1000e9 = 300. Kernels below this intensity are memory-bound."
    },
    {
      "q": "Why is single-stream decode far below the compute ceiling?",
      "options": [
        "Its intensity is about 1 FLOP per byte, well left of the ridge",
        "Decode uses no multiplications",
        "The GPU refuses to run kernels with batch size one",
        "Its intensity is above 1,000 FLOP per byte"
      ],
      "answer": 0,
      "explain": "Each fp16 weight gives 2 FLOPs for 2 bytes, so the intensity is 1. The high-intensity answer describes prefill, not decode."
    },
    {
      "q": "A kernel keeps a tile of data in shared memory and reuses it many times before writing to HBM. What happens to its arithmetic intensity?",
      "options": [
        "It falls, because the data is moved more often",
        "It rises, because fewer bytes come from HBM for the same arithmetic",
        "It stays the same, because the arithmetic is unchanged",
        "It becomes undefined"
      ],
      "answer": 1,
      "explain": "Intensity counts bytes from main memory. Reuse in faster memory lowers that count for the same FLOPs, which raises intensity."
    }
  ]
}
```
