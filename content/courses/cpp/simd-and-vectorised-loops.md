---
title: "SIMD and vectorised loops"
summary: "SIMD packs multiple numbers into one register so contiguous loops run faster, with scalar tail loops handling leftover elements."
---

A scalar loop loads one float, multiplies it, adds it, and repeats. Modern CPUs can do much better using SIMD (Single Instruction, Multiple Data), which packs several numbers into a wide vector register and executes the same arithmetic on every lane at once. Writing loops that stay friendly to SIMD often delivers large speedups without hand-written assembly.

Drag left and right in the sketch below to switch the register lane width `W` across 1, 2, 4 and 8 floats on an array of 19 elements. Blue groups are full vector iterations processed in parallel, and orange cells are leftover tail elements handled one by one.

```p5
// @title Vector lanes and scalar tail iterations
// @height 340
// @caption Drag left and right to change lane width W (1, 2, 4, or 8) for 19 float32 elements.
function sketch(p, size) {
  var widthOptions = [1, 2, 4, 8];
  var optIndex = 2;
  var n = 19;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function updateWidth() {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      optIndex = Math.round(p.constrain(p.map(p.mouseX, 36, p.width - 36, 0, widthOptions.length - 1), 0, widthOptions.length - 1));
    }
  }

  p.mouseDragged = updateWidth;
  p.mousePressed = updateWidth;

  p.draw = function () {
    p.background(250, 250, 251);
    var W = widthOptions[optIndex];
    var vecSteps = Math.floor(n / W);
    var tailSteps = n % W;
    var vecEnd = vecSteps * W;
    var totalSteps = vecSteps + tailSteps;
    var ratio = n / totalSteps;

    var L = 28;
    var R = p.width - 28;
    var cellW = (R - L) / n;
    var cellH = 44;
    var rowY = 122;

    p.noStroke();
    p.textSize(13);
    p.textAlign(p.LEFT, p.CENTER);
    p.fill(20, 24, 31);
    p.text("Array length n = " + n + " floats   |   Lane width W = " + W + " (" + (W * 32) + "-bit register)", L, 28);
    p.fill(36, 70, 216);
    p.text("Full vector iterations: " + vecSteps + " (covers " + vecEnd + " elements)", L, 54);
    p.fill(255, 79, 31);
    p.text("Scalar tail elements: " + tailSteps + "   |   Total loop steps: " + totalSteps + " (" + ratio.toFixed(2) + "x fewer)", L, 76);

    for (var g = 0; g < vecSteps; g++) {
      var gx = L + g * W * cellW;
      var gw = W * cellW;
      p.noFill();
      p.stroke(36, 70, 216);
      p.strokeWeight(2);
      p.rect(gx + 1, rowY - 4, gw - 2, cellH + 8, 4);
      p.noStroke();
      p.fill(36, 70, 216);
      p.textAlign(p.CENTER, p.BOTTOM);
      p.text("v" + (g + 1), gx + gw / 2, rowY - 8);
    }

    for (var i = 0; i < n; i++) {
      var x = L + i * cellW;
      if (i < vecEnd) {
        p.fill(36, 70, 216, 40);
      } else {
        p.fill(255, 79, 31);
      }
      p.stroke(20, 24, 31, 30);
      p.strokeWeight(1);
      p.rect(x + 1, rowY, cellW - 2, cellH, 2);

      if (cellW >= 18) {
        p.noStroke();
        if (i < vecEnd) {
          p.fill(20, 24, 31);
        } else {
          p.fill(250, 250, 251);
        }
        p.textAlign(p.CENTER, p.CENTER);
        p.text(i, x + cellW / 2, rowY + cellH / 2);
      }
    }

    if (tailSteps > 0) {
      var tx = L + vecEnd * cellW;
      var tw = tailSteps * cellW;
      p.noStroke();
      p.fill(255, 79, 31);
      p.textAlign(p.CENTER, p.TOP);
      p.text("tail (" + tailSteps + ")", tx + tw / 2, rowY + cellH + 10);
    }

    var barTop = 216;
    var barMaxW = R - L - 160;
    p.noStroke();
    p.textAlign(p.LEFT, p.CENTER);
    p.fill(110, 118, 129);
    p.text("Scalar loop steps (" + n + ")", L, barTop + 12);
    p.fill(110, 118, 129, 90);
    p.rect(L + 150, barTop, barMaxW, 24, 3);

    p.fill(20, 24, 31);
    p.text("SIMD + tail steps (" + totalSteps + ")", L, barTop + 48);
    p.fill(14, 140, 122);
    p.rect(L + 150, barTop + 36, Math.max(6, barMaxW * (totalSteps / n)), 24, 3);

    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Blue bracket: one SIMD vector step. Orange: scalar tail element.", L, barTop + 76);
  };
}
```

## How lanes and tails work

A vector register is simply a wider register subdivided into lanes. A 128-bit register holds four 32-bit floats (`W = 4`), and a 256-bit register holds eight 32-bit floats (`W = 8`). One fused multiply-add instruction updates every lane simultaneously.

When the array length $n$ is not a multiple of the lane width $W$, the loop cannot process the last few items as a full vector without reading past the end of the array. The standard pattern runs a vector main loop for the full chunks and a short scalar tail loop for the leftover elements. For reductions such as dot products, each lane keeps its own partial sum during the main loop, and a final horizontal reduction adds the $W$ lane sums together before folding in the tail.

## What stops auto-vectorisation

Compilers can emit SIMD instructions automatically from plain C++ loops, but only when they can prove the rewrite is safe:

- **Pointer aliasing.** If two pointers might overlap in memory, writing to one could change what the next iteration reads from the other. Marking non-overlapping buffers with `__restrict__` (a common compiler extension) lets the compiler vectorise freely.
- **Non-contiguous access.** Strided reads force gather instructions or scalar loads instead of single packed vector loads.
- **Data-dependent branches.** Complex `if` statements inside the hot loop break uniform lane execution unless converted to masked selects.
- **Loop-carried dependencies.** Updating a single accumulator in order assumes strict floating-point associativity. Reduction flags or separate lane accumulators unlock parallel sums.

## The step-count formula

$$
v = \left\lfloor \frac{n}{W} \right\rfloor, \qquad r = n \bmod W, \qquad \text{steps} = v + r
$$

Here $n$ is the number of elements, $W$ is the lane width in elements per vector register, $v$ is the number of full vector iterations, $r$ is the number of leftover scalar tail elements, and $\text{steps}$ is the total count of loop iterations (excluding the final horizontal sum of $W$ lanes).

The ratio $n / \text{steps}$ is at most $W$. On small arrays, the scalar tail cuts sharply into that factor, and on very large arrays, main-memory bandwidth often caps the real speedup well below $W$.

```cpp
// Not runnable here: vector-friendly dot product shape with explicit tail.
#include <cstddef>

float dot_chunked(const float* __restrict__ a, const float* __restrict__ b, std::size_t n) {
  constexpr std::size_t W = 4;
  float lanes[W] = {0.0f, 0.0f, 0.0f, 0.0f};
  std::size_t vec_end = (n / W) * W;

  for (std::size_t i = 0; i < vec_end; i += W) {
    for (std::size_t lane = 0; lane < W; ++lane) {
      lanes[lane] += a[i + lane] * b[i + lane];
    }
  }
  float sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];  // horizontal sum
  for (std::size_t i = vec_end; i < n; ++i) {
    sum += a[i] * b[i];  // scalar tail
  }
  return sum;
}
```

## The worked example

Compare illustrative array lengths $n = 19$ and $n = 1024$ across lane widths $W = 1$, $4$ and $8$:

| Length $n$ | Width $W$ | Vector steps $v$ | Tail elements $r$ | Total steps | Step ratio ($n / \text{steps}$) |
|---|---|---|---|---|---|
| 19 | 1 | 19 | 0 | 19 | 1.0x |
| 19 | 4 | 4 | 3 | 7 | 2.714x |
| 19 | 8 | 2 | 3 | 5 | 3.8x |
| 1024 | 1 | 1024 | 0 | 1024 | 1.0x |
| 1024 | 4 | 256 | 0 | 256 | 4.0x |
| 1024 | 8 | 128 | 0 | 128 | 8.0x |

On $n = 19$, widening the register from 4 lanes to 8 lanes only trims total steps from 7 to 5 because the same 3 tail elements stay scalar. On $n = 1024$, the length is divisible by both 4 and 8, so the tail vanishes and the step ratio hits the full lane width.

In the seeded 19-element dot product simulated below with $W = 4$, the four lane accumulators finish at `[22, 27, 41, 28]`. Their horizontal sum is `118.0`, the 3-element scalar tail adds `18.0`, and the combined result `136.0` matches the scalar reference exactly.

## Simulating vector lanes in Python

This script prints the step counts above, simulates a 4-lane dot product with a 3-element tail on 19 seeded values, and compares a Python scalar loop against NumPy's vectorised `np.dot` (the timing ratio is machine-dependent and also reflects Python interpreter overhead).

```python
import time
import numpy as np

# Step counts for scalar vs W-lane vector loop with tail
for n in (19, 1024):
    print(f"--- n = {n} ---")
    for w in (1, 4, 8):
        vec_steps = n // w
        tail_steps = n % w
        total_steps = vec_steps + tail_steps
        ratio = n / total_steps
        print(f"W={w}: vec={vec_steps}, tail={tail_steps}, total={total_steps}, step_ratio={round(ratio, 3)}x")

# Simulated W=4 lane dot product on 19 elements
rng = np.random.default_rng(0)
a = rng.integers(1, 5, size=19).astype(np.float32)
b = rng.integers(1, 5, size=19).astype(np.float32)

W = 4
n = a.size
vec_end = (n // W) * W

# Scalar reference
scalar_sum = float(np.sum(a * b))

# Vectorised lanes + horizontal reduction + scalar tail
lanes = np.zeros(W, dtype=np.float32)
for i in range(0, vec_end, W):
    lanes += a[i:i + W] * b[i:i + W]
vec_part = float(np.sum(lanes))
tail_part = 0.0
for i in range(vec_end, n):
    tail_part += float(a[i] * b[i])
simd_sum = vec_part + tail_part

print("lane accumulators:", lanes.astype(int).tolist())
print("vec_part:", vec_part, "tail_part:", tail_part)
print("scalar_sum:", scalar_sum, "simd_sum:", simd_sum, "match:", scalar_sum == simd_sum)

# Machine-dependent timing comparison on a larger array
x = rng.normal(size=10000).astype(np.float32)
y = rng.normal(size=10000).astype(np.float32)

def median_ms(fn, runs=5):
    fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))

t_scalar = median_ms(lambda: sum(float(u) * float(v) for u, v in zip(x, y)))
t_vec = median_ms(lambda: float(np.dot(x, y)))
print(f"machine-dependent ms (median): scalar_py={round(t_scalar, 3)}, numpy_dot={round(t_vec, 4)}, ratio={round(t_scalar / max(t_vec, 1e-9), 1)}x")
```

## Where this shows up in LLMs

CPU inference engines rely on SIMD loops for quantised matrix-vector products, dot products, rotary embeddings and RMSNorm. Because transformer hidden sizes are commonly multiples of 64 or 128, inner loops run cleanly in full vector chunks with little or no tail overhead during token decoding.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "For an array of 19 floats and a lane width of W = 8, how many full vector steps and scalar tail elements are needed?",
      "options": [
        "1 vector step and 11 tail elements",
        "2 vector steps and 3 tail elements",
        "3 vector steps and 0 tail elements",
        "2 vector steps and 5 tail elements"
      ],
      "answer": 1,
      "explain": "floor(19 / 8) = 2 full vector iterations cover 16 elements, leaving 19 mod 8 = 3 elements for the scalar tail loop."
    },
    {
      "q": "Why can two plain float* parameters block a C++ compiler from auto-vectorising a loop?",
      "options": [
        "float* cannot be incremented by more than 1",
        "Vector registers only accept integer pointers",
        "Tail loops cannot run on raw pointers",
        "The pointers might alias overlapping memory regions"
      ],
      "answer": 3,
      "explain": "Without a guarantee like __restrict__, the compiler must assume writing through one pointer could alter values read through the other on the next iteration."
    },
    {
      "q": "In the 19-element simulated dot product with W = 4, what is the role of the final horizontal sum?",
      "options": [
        "It adds the 4 independent lane accumulators into one scalar",
        "It sorts the input array before multiplying",
        "It drops the 3 tail elements so the result fits in a register",
        "It converts the floats into 8-bit integers"
      ],
      "answer": 0,
      "explain": "During the main loop each lane maintains its own partial sum (`[22, 27, 41, 28]`). The horizontal sum merges them into 118.0 before the 18.0 tail is added."
    },
    {
      "q": "Why is the step ratio on n = 19 with W = 8 equal to 3.8x instead of 8.0x?",
      "options": [
        "Memory alignment disables 4 of the 8 lanes automatically",
        "Dot products can never exceed a 4x speedup",
        "The 3 scalar tail iterations dominate the short loop",
        "Horizontal reductions double the number of array elements"
      ],
      "answer": 2,
      "explain": "Two vector steps handle 16 items, while the remaining 3 items take 3 separate scalar steps. Five total steps give 19 / 5 = 3.8x, far below the 8.0x achieved when n = 1024."
    }
  ]
}
```
