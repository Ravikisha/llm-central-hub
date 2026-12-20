---
title: "Building an inference kernel in C++"
summary: "A matrix-vector kernel runs fastest when its inner loop walks contiguous row-major weights, matching the CPU cache and prefetchers."
---

When an LLM generates one token at a time (batch size 1), every linear projection reduces to a matrix-vector product (`matvec`): multiplying a weight matrix $W$ by an activation vector $\mathbf{x}$. On paper, the order in which you visit the entries of $W$ cannot change the answer. On real hardware, the loop order decides whether the CPU glides smoothly through cache lines or jumps across memory on every step.

Click the buttons inside the sketch below to switch between row-major and column-major loop order, then click **Next step**. Watch the orange marker move across the $4 \times 4$ matrix on the left and its flat contiguous array on the right.

```p5
// @title Row-major vs column-major matvec traversal
// @height 340
// @caption Toggle the loop order and click "Next step" to watch how the flat memory index jumps.
function sketch(p, size) {
  var rows = 4;
  var cols = 4;
  var rowMajor = true;
  var step = 0;

  function rectHit(mx, my, r) {
    return mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h;
  }

  function buttons() {
    return [
      { x: 24, y: 20, w: 140, h: 32, label: "Row-major (i, j)" },
      { x: 174, y: 20, w: 140, h: 32, label: "Col-major (j, i)" },
      { x: 324, y: 20, w: 100, h: 32, label: "Next step" }
    ];
  }

  function coordsAt(s) {
    if (rowMajor) {
      return { r: Math.floor(s / cols), c: s % cols };
    }
    return { r: s % rows, c: Math.floor(s / rows) };
  }

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  p.mousePressed = function () {
    var bs = buttons();
    if (rectHit(p.mouseX, p.mouseY, bs[0])) { rowMajor = true; step = 0; }
    else if (rectHit(p.mouseX, p.mouseY, bs[1])) { rowMajor = false; step = 0; }
    else if (rectHit(p.mouseX, p.mouseY, bs[2])) { step = (step + 1) % (rows * cols); }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    p.textSize(13);
    var bs = buttons();
    for (var b = 0; b < bs.length; b++) {
      var active = (b === 0 && rowMajor) || (b === 1 && !rowMajor) || b === 2;
      var fillCol = b === 2 ? [14, 140, 122] : [36, 70, 216];
      p.stroke(fillCol[0], fillCol[1], fillCol[2]);
      p.strokeWeight(1.5);
      if (active) { p.fill(fillCol[0], fillCol[1], fillCol[2]); }
      else { p.fill(250, 250, 251); }
      p.rect(bs[b].x, bs[b].y, bs[b].w, bs[b].h, 6);
      p.noStroke();
      p.fill(active ? 250 : 20, active ? 250 : 24, active ? 251 : 31);
      p.textAlign(p.CENTER, p.CENTER);
      p.text(bs[b].label, bs[b].x + bs[b].w / 2, bs[b].y + bs[b].h / 2);
    }

    var cur = coordsAt(step);
    var curFlat = cur.r * cols + cur.c;
    var prevFlat = step > 0 ? coordsAt(step - 1).r * cols + coordsAt(step - 1).c : curFlat;
    var delta = step > 0 ? curFlat - prevFlat : 0;

    var gx = 24, gy = 84, cs = 42;
    p.noStroke();
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("2D matrix W (4 x 4)", gx, gy - 14);

    for (var r = 0; r < rows; r++) {
      for (var c = 0; c < cols; c++) {
        var flat = r * cols + c;
        var isCur = (r === cur.r && c === cur.c);
        var x = gx + c * cs;
        var y = gy + r * cs;
        p.stroke(20, 24, 31, 30);
        p.strokeWeight(1);
        p.fill(isCur ? 255 : 250, isCur ? 79 : 250, isCur ? 31 : 251);
        p.rect(x, y, cs - 2, cs - 2, 3);
        p.noStroke();
        p.fill(isCur ? 250 : 20, isCur ? 250 : 24, isCur ? 251 : 31);
        p.textAlign(p.CENTER, p.CENTER);
        p.text(flat, x + (cs - 2) / 2, y + (cs - 2) / 2);
      }
    }

    var fx = 24;
    var fy = 278;
    var fw = (p.width - 48) / 16;
    p.noStroke();
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("Flat memory buffer (row-major, index = i * 4 + j)", fx, fy - 14);
    for (var k = 0; k < 16; k++) {
      var sx = fx + k * fw;
      var hit = (k === curFlat);
      var prevHit = (step > 0 && k === prevFlat);
      p.stroke(20, 24, 31, 30);
      p.strokeWeight(1);
      if (hit) { p.fill(255, 79, 31); }
      else if (prevHit) { p.fill(36, 70, 216, 60); }
      else { p.fill(250, 250, 251); }
      p.rect(sx, fy, fw - 2, 30, 2);
      if (fw >= 22) {
        p.noStroke();
        p.fill(hit ? 250 : 20, hit ? 250 : 24, hit ? 251 : 31);
        p.textAlign(p.CENTER, p.CENTER);
        p.text(k, sx + (fw - 2) / 2, fy + 15);
      }
    }

    var ix = 220;
    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("Step " + step + ": (i=" + cur.r + ", j=" + cur.c + ")", ix, 108);
    p.fill(36, 70, 216);
    p.text("Flat index: " + curFlat, ix, 134);
    p.fill(step > 0 && Math.abs(delta) > 1 ? 255 : 14, step > 0 && Math.abs(delta) > 1 ? 79 : 140, step > 0 && Math.abs(delta) > 1 ? 31 : 122);
    var jumpLabel = step === 0 ? "Jump from previous: start" : "Jump from previous: " + (delta >= 0 ? "+" : "") + delta + " floats (" + (delta * 4) + " B)";
    p.text(jumpLabel, ix, 160);
    p.fill(110, 118, 129);
    var note = rowMajor ? "Sequential stride-1 reads keep cache lines warm." : "Large jumps skip over unread cache bytes.";
    p.text(note, ix, 186);
  };
}
```

## The matvec formula

A matrix-vector product computes one dot product per row of $W$:

$$
y_i = \sum_{j=0}^{n-1} W_{i, j}\, x_j \qquad (i = 0, \dots, m - 1)
$$

Here $W$ is an $m \times n$ matrix stored flat in row-major order so $W_{i,j}$ sits at index $i \cdot n + j$, $\mathbf{x}$ is the input vector of length $n$, and $\mathbf{y}$ is the output vector of length $m$.

Each 4-byte `float32` weight takes part in only one multiply and one add (2 floating-point operations). With total work $2mn$ FLOPs and weight reads of $4mn$ bytes, arithmetic intensity is roughly $0.5$ FLOP per byte for large matrices. That makes single-token `matvec` **memory-bandwidth bound**: reading weights smoothly matters far more than clever arithmetic.

When you batch many tokens together into a matrix-matrix multiply (`matmul`), each weight is reused across every token in the batch, raising arithmetic intensity and shifting the bottleneck toward compute units. At batch size 1, there is no weight reuse across tokens, so keeping memory reads sequential is the main optimization available to a CPU kernel.

## The C++ listing

The listing below implements a `dot` helper and two `matvec` kernels over the exact same row-major buffer. Marking inputs `const float*` tells readers (and helps the compiler reason) that `W` and `x` are read-only, while `std::size_t` matches the machine's pointer-width indexing. In row-major order, the inner `j` loop reads adjacent addresses in both `W` and `x`, letting the hardware prefetcher stream cache lines ahead of the CPU and allowing optimizing compilers to emit SIMD vector instructions automatically. It is a reference listing and is not runnable here.

```cpp
// Not runnable here: dot product and row-major vs column-major matvec kernels.
#include <cstddef>

float dot(const float* a, const float* b, std::size_t n) {
  float sum = 0.0f;
  for (std::size_t j = 0; j < n; ++j) {
    sum += a[j] * b[j];
  }
  return sum;
}

// Fast: inner loop walks W[i * n + j] and x[j] at stride 1.
void matvec_row_major(const float* W, const float* x, float* y,
                      std::size_t m, std::size_t n) {
  for (std::size_t i = 0; i < m; ++i) {
    y[i] = dot(&W[i * n], x, n);
  }
}

// Slow: inner loop jumps by n floats (n * 4 bytes) on every step.
void matvec_col_major(const float* W, const float* x, float* y,
                      std::size_t m, std::size_t n) {
  for (std::size_t i = 0; i < m; ++i) { y[i] = 0.0f; }
  for (std::size_t j = 0; j < n; ++j) {
    const float xj = x[j];
    for (std::size_t i = 0; i < m; ++i) {
      y[i] += W[i * n + j] * xj;
    }
  }
}
```

## The worked example

Use a small $3 \times 4$ matrix ($m = 3, n = 4$) and input $\mathbf{x} = [1, 2, -1, 3]$:

| Row $i$ | Weights $W_{i,:}$ | Dot product with $\mathbf{x}$ | Output $y_i$ |
|---|---|---|---|
| 0 | `[2, 0, 1, -1]` | $2(1) + 0(2) + 1(-1) + (-1)(3)$ | `-2` |
| 1 | `[1, 3, -2, 2]` | $1(1) + 3(2) + (-2)(-1) + 2(3)$ | `15` |
| 2 | `[0, -1, 4, 1]` | $0(1) + (-1)(2) + 4(-1) + 1(3)$ | `-3` |

Both loop orders produce $\mathbf{y} = [-2, 15, -3]$, yet their flat memory access sequences differ:

- **Row-major** (`i` outer, `j` inner): `0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11` (always stride 1).
- **Column-major** (`j` outer, `i` inner): `0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11` (stride 4 down each column).

Now consider an illustrative $512 \times 512$ `float32` matrix. It holds $262{,}144$ floats ($1{,}048{,}576$ bytes, or 1.0 MiB). In row-major order, consecutive inner-loop reads step by 4 bytes, staying inside each 64-byte cache line for 16 reads. In column-major order, consecutive inner-loop reads step by $512 \times 4 = 2{,}048$ bytes, jumping 32 cache lines on every iteration. That pattern also updates the entire output vector `y` repeatedly on every column pass instead of finishing one scalar `y[i]` in a CPU register before moving to the next row.

## Reproducing loop order in Python

This block checks the $3 \times 4$ worked example and then runs both loop orders on a $512 \times 512$ `float32` NumPy matrix using row slices vs column slices. Timing numbers are **approximate and machine-dependent**; run the block to observe the ratio on your own hardware and runtime.

```python
import time
import numpy as np

W_small = np.array([
    [2, 0, 1, -1],
    [1, 3, -2, 2],
    [0, -1, 4, 1],
], dtype=np.float32)
x_small = np.array([1, 2, -1, 3], dtype=np.float32)

m_s, n_s = W_small.shape
row_order = [i * n_s + j for i in range(m_s) for j in range(n_s)]
col_order = [i * n_s + j for j in range(n_s) for i in range(m_s)]
print("row-major flat indices:", row_order)
print("col-major flat indices:", col_order)

y_row = np.zeros(m_s, dtype=np.float32)
for i in range(m_s):
    y_row[i] = np.dot(W_small[i, :], x_small)

y_col = np.zeros(m_s, dtype=np.float32)
for j in range(n_s):
    y_col += W_small[:, j] * x_small[j]

print("y_row:", y_row.tolist())
print("y_col:", y_col.tolist())
print("y_ref:", (W_small @ x_small).tolist())

# Larger illustrative matrix: 512 x 512 float32 (1.0 MiB)
rng = np.random.default_rng(0)
m, n = 512, 512
W = rng.standard_normal((m, n), dtype=np.float32)
x = rng.standard_normal(n, dtype=np.float32)
print("matrix bytes:", W.nbytes, "col stride bytes:", W.strides[0],
      "cache lines per jump:", W.strides[0] // 64)

reps = 20
t0 = time.perf_counter()
for _ in range(reps):
    yr = np.empty(m, dtype=np.float32)
    for i in range(m):
        yr[i] = np.dot(W[i, :], x)
t_row = time.perf_counter() - t0

t0 = time.perf_counter()
for _ in range(reps):
    yc = np.zeros(m, dtype=np.float32)
    for j in range(n):
        yc += W[:, j] * x[j]
t_col = time.perf_counter() - t0

print("outputs match:", bool(np.allclose(yr, W @ x) and np.allclose(yc, W @ x)))
print("approx col/row time ratio (machine-dependent):", round(t_col / max(t_row, 1e-9), 2))
```

Exact printed values for the small check are `y_row: [-2.0, 15.0, -3.0]`, `y_col: [-2.0, 15.0, -3.0]`, `y_ref: [-2.0, 15.0, -3.0]`, `matrix bytes: 1048576`, `col stride bytes: 2048`, and `cache lines per jump: 32`. The printed `col/row` time ratio varies by CPU, cache hierarchy, and Python runtime, because both Python loop overhead and memory strides contribute.

## Where this shows up in LLMs

During autoregressive decoding, every generated token runs dozens of `matvec` operations across attention projections and feed-forward layers. Production inference kernels store weights to match the inner loop (often tiled or quantized into cache-line-aligned blocks), combine stride-1 traversal with SIMD vector instructions, and stream weights from memory as close to peak bandwidth as possible.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the 3 x 4 worked example, what is the output vector y = W x?",
      "options": ["[2, 15, 3]", "[-2, 15, -3]", "[-2, 12, -3]", "[0, 15, -3]"],
      "answer": 1,
      "explain": "Row 0 gives 2 - 1 - 3 = -2, row 1 gives 1 + 6 + 2 + 6 = 15, and row 2 gives -2 - 4 + 3 = -3."
    },
    {
      "q": "For a row-major 512 x 512 float32 matrix, how many bytes does a column-major inner loop jump between consecutive reads?",
      "options": ["4 bytes", "64 bytes", "512 bytes", "2,048 bytes"],
      "answer": 3,
      "explain": "Each step down a column advances one full row of 512 float32 elements, which is 512 times 4 equals 2,048 bytes (32 cache lines)."
    },
    {
      "q": "Why is single-token matvec usually memory-bandwidth bound instead of compute bound?",
      "options": [
        "Each 4-byte weight is used for only one multiply and one add",
        "CPUs cannot multiply floating-point numbers in parallel",
        "The output vector is larger than the weight matrix",
        "Adding zeros requires extra cache lines"
      ],
      "answer": 0,
      "explain": "Arithmetic intensity is only about 0.5 FLOP per byte in float32, so the CPU spends more time waiting for weights from memory than doing arithmetic."
    },
    {
      "q": "Which flat index sequence matches column-major traversal of a row-major 3 x 4 matrix?",
      "options": [
        "0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11",
        "0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11",
        "0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11",
        "11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0"
      ],
      "answer": 1,
      "explain": "With j outer and i inner and row stride n = 4, column 0 visits indices 0, 4, 8 before moving to column 1 at 1, 5, 9."
    }
  ]
}
```
