---
title: "TPUs and custom accelerators"
summary: "Custom AI chips trade general-purpose flexibility for dense matrix arrays and local memory, gaining speed through data reuse across systolic grids."
---

General-purpose CPUs spend much of their silicon on branch prediction, out-of-order scheduling and large cache hierarchies built for unpredictable control flow. Neural networks do the opposite: they repeat the same dense matrix multiplications millions of times. A Tensor Processing Unit (TPU) and similar custom accelerators strip away much of that control logic and pack the freed area with multiply-accumulate (MAC) units and on-chip scratchpad memory.

Drag left and right in the sketch below, or click anywhere along the bottom bar, to step through the clock cycles of a $2 \times 2$ weight-stationary systolic array computing $Y = X W$ for three input tokens. Watch how each activation moves right one cell per cycle while each partial sum moves down one cell per cycle, and notice how many processing elements stay busy on each tick.

```p5
// @title Weight-stationary systolic array (2x2)
// @height 360
// @caption Drag or click to step through clock cycles 0 to 4 and see active MACs.
function sketch(p, size) {
  var cycle = 2, X = [[1, 2], [3, 4], [5, 6]], W = [[2, 1], [0, 3]];
  var M = 3, K = 2, N = 2, T = M + K + N - 2;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function inside() {
    return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height;
  }
  function setCycle() {
    cycle = Math.floor(p.constrain((p.mouseX - 60) / (p.width - 120), 0, 0.9999) * T);
  }
  p.mousePressed = function () { if (inside()) setCycle(); };
  p.mouseDragged = function () { if (inside()) setCycle(); };
  p.keyPressed = function () {
    if (!inside()) return true;
    if (p.keyCode === p.RIGHT_ARROW) { cycle = Math.min(T - 1, cycle + 1); return false; }
    if (p.keyCode === p.LEFT_ARROW) { cycle = Math.max(0, cycle - 1); return false; }
    return true;
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var cellW = Math.min(130, (p.width - 170) / 2), cellH = 82, gap = 28;
    var gx = p.width / 2 - (N * cellW + (N - 1) * gap) / 2, gy = 68, active = 0;
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("Cycle " + cycle + " of " + (T - 1) + " (weight-stationary)", 24, 24);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.BOTTOM);
    for (var c = 0; c < N; c++) p.text("col " + c + " sum ↓", gx + c * (cellW + gap) + cellW / 2, gy - 14);
    p.textAlign(p.RIGHT, p.CENTER);
    for (var r = 0; r < K; r++) p.text("row " + r + " X →", gx - 12, gy + r * (cellH + gap) + cellH / 2);
    for (r = 0; r < K; r++) {
      for (c = 0; c < N; c++) {
        var x = gx + c * (cellW + gap), y = gy + r * (cellH + gap), m = cycle - r - c;
        var busy = m >= 0 && m < M;
        if (busy) active++;
        p.stroke(20, 24, 31, 30);
        p.strokeWeight(2);
        if (c < N - 1) p.line(x + cellW, y + cellH / 2, x + cellW + gap, y + cellH / 2);
        if (r < K - 1) p.line(x + cellW / 2, y + cellH, x + cellW / 2, y + cellH + gap);
        if (busy) { p.fill(36, 70, 216); p.stroke(36, 70, 216); }
        else { p.fill(250, 250, 251); p.stroke(20, 24, 31, 30); }
        p.strokeWeight(1.5);
        p.rect(x, y, cellW, cellH, 8);
        p.noStroke();
        p.textAlign(p.CENTER, p.CENTER);
        p.textSize(13);
        if (busy) {
          p.fill(250, 250, 251);
          p.text("PE(" + r + "," + c + ") W=" + W[r][c], x + cellW / 2, y + 24);
          p.text("tok " + m + ": " + X[m][r] + "×" + W[r][c] + "=" + (X[m][r] * W[r][c]), x + cellW / 2, y + 52);
        } else {
          p.fill(20, 24, 31);
          p.text("PE(" + r + "," + c + ") W=" + W[r][c], x + cellW / 2, y + 24);
          p.fill(110, 118, 129);
          p.text("idle bubble", x + cellW / 2, y + 52);
        }
      }
    }
    var barL = 60, barR = p.width - 60, barY = p.height - 54;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(4);
    p.line(barL, barY, barR, barY);
    for (var t = 0; t < T; t++) {
      var tx = barL + ((t + 0.5) / T) * (barR - barL);
      p.noStroke();
      if (t === cycle) p.fill(255, 79, 31); else p.fill(110, 118, 129);
      p.circle(tx, barY, t === cycle ? 16 : 9);
      if (t === cycle) p.fill(20, 24, 31); else p.fill(110, 118, 129);
      p.textAlign(p.CENTER, p.TOP);
      p.text("t=" + t, tx, barY + 12);
    }
    p.noStroke();
    p.fill(14, 140, 122);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text("Active cells: " + active + " / " + (K * N), p.width - 24, 24);
  };
}
```

## The idea

A **systolic array** is a two-dimensional grid of simple processing elements (PEs) that pass values directly to their neighbors on every clock cycle, like a heartbeat. Instead of reading and writing a shared register file or cache for every multiply, each cell computes one MAC and immediately hands its inputs forward.

In a **weight-stationary** design (used in the classic TPU architecture described by Jouppi et al., "In-Datacenter Performance Analysis of a Tensor Processing Unit", 2017), weights stay pinned inside the PEs while activations stream horizontally and partial sums accumulate vertically. That layout keeps wire movement short and gives huge weight reuse when a large batch of tokens flows across the same weight tile.

Other custom accelerators take different points on the same hardware design space:

- **TPU-style systolic chips** pair large matrix arrays with high-bandwidth memory (HBM) and dedicated chip-to-chip links so thousands of chips form a tightly coupled pod.
- **SRAM-first inference chips** drop off-chip DRAM altogether or minimize reliance on it, holding weights inside fast on-chip SRAM to cut latency and simplify scheduling for single-stream generation.
- **Wafer-scale and dataflow accelerators** spread massive on-chip memory and compute across much larger silicon or map entire layer graphs directly onto tiled cores.

Every design still answers the same question: how to keep the arithmetic units fed without stalling on memory.

## The formula

Suppose a $K \times N$ weight-stationary systolic array already holds weight matrix $W$ ($K \times N$) and processes $M$ input rows of $X$ ($M \times K$) to compute $Y = X W$. To make each activation meet the matching partial sum at the right cell, row $r$ of $X$ enters the array delayed by $r$ cycles. Element $X_{m, r}$ then arrives at PE $(r, c)$ on cycle $t = m + r + c$, starting from $t = 0$ and ending at $t = (M - 1) + (K - 1) + (N - 1)$.

The total number of active cycles is:

$$
T = M + K + N - 2
$$

Here $M$ is the number of input tokens (or batch rows), $K$ is the array height (input features per tile), and $N$ is the array width (output features per tile). Because the computation performs $M \cdot K \cdot N$ useful MACs across $T \cdot K \cdot N$ available PE-cycles, the compute utilization (ignoring weight load time) is:

$$
U = \frac{M}{M + K + N - 2}
$$

When $M$ is small, most cycles are spent filling the wave front and draining it out. When $M \gg K + N$, the pipeline stays nearly full.

## The worked example

Start with the $2 \times 2$ array from the sketch ($K = 2, N = 2$) and $M = 3$ tokens:

$$
X = \begin{bmatrix} 1 & 2 \\ 3 & 4 \\ 5 & 6 \end{bmatrix}, \quad
W = \begin{bmatrix} 2 & 1 \\ 0 & 3 \end{bmatrix}
$$

The reference product is $Y = X W$: row 0 is $(2, 7)$, row 1 is $(6, 15)$, and row 2 is $(10, 23)$. With the skewed schedule, active cycles span $T = 3 + 2 + 2 - 2 = 5$ ticks ($t = 0$ to $4$):

| Cycle $t$ | Active PEs (computation) | Active count |
|---|---|---|
| 0 | PE(0,0): $X_{0,0} W_{0,0} = 1 \cdot 2 = 2$ | 1 / 4 |
| 1 | PE(0,0): $3 \cdot 2 = 6$; PE(0,1): $1 \cdot 1 = 1$; PE(1,0): $2 \cdot 0 = 0$ | 3 / 4 |
| 2 | PE(0,0): $5 \cdot 2 = 10$; PE(0,1): $3 \cdot 1 = 3$; PE(1,0): $4 \cdot 0 = 0$; PE(1,1): $2 \cdot 3 = 6$ | 4 / 4 |
| 3 | PE(0,1): $5 \cdot 1 = 5$; PE(1,0): $6 \cdot 0 = 0$; PE(1,1): $4 \cdot 3 = 12$ | 3 / 4 |
| 4 | PE(1,1): $6 \cdot 3 = 18$ | 1 / 4 |

Output $Y_{0,0} = 2 + 0 = 2$ exits PE(1,0) at $t = 1$. Output $Y_{0,1} = 1 + 6 = 7$ exits PE(1,1) at $t = 2$, and the final entry $Y_{2,1} = 5 + 18 = 23$ exits at $t = 4$. Across 5 cycles there are $5 \times 4 = 20$ PE-cycle slots and 12 MACs, giving utilization $12 / 20 = 60.0\%$, matching $M / T = 3 / 5$.

Now scale that exact formula to an illustrative $128 \times 128$ systolic array ($K = N = 128$, 16,384 MACs per cycle):

- **Single-token decode ($M = 1$):** $T = 255$ cycles, utilization is $0.39\%$, and each weight performs only 1 MAC.
- **Small batch ($M = 32$):** $T = 286$ cycles, utilization rises to $11.19\%$.
- **Square tile ($M = 128$):** $T = 382$ cycles, utilization is $33.51\%$.
- **Large prefill ($M = 1024$):** $T = 1278$ cycles, utilization hits $80.13\%$, with 1,024 MACs per weight read.

The same silicon that runs near full speed on long prompts leaves almost the entire array idle on a single decoding token.

## Code

This script verifies both the cycle-by-cycle $2 \times 2$ trace and the illustrative $128 \times 128$ scaling numbers.

```python
import numpy as np

X = np.array([[1, 2], [3, 4], [5, 6]])
W = np.array([[2, 1], [0, 3]])
M, K = X.shape
_, N = W.shape

T = M + K + N - 2
Y_sim = np.zeros((M, N), dtype=int)
total_macs = 0

for t in range(T):
    active = 0
    for r in range(K):
        for c in range(N):
            m = t - r - c
            if 0 <= m < M:
                Y_sim[m, c] += X[m, r] * W[r, c]
                total_macs += 1
                active += 1
    print(f"t={t}: {active}/{K * N} active")

print("Y_sim:\n", Y_sim)
print("matches X @ W:", bool(np.array_equal(Y_sim, X @ W)))
print("2x2 utilization %:", round(total_macs / (T * K * N) * 100, 2))
print("formula M/T %:", round(M / T * 100, 2))

K_big, N_big = 128, 128
print("\n128x128 illustrative scaling:")
for m_big in [1, 32, 128, 1024]:
    t_big = m_big + K_big + N_big - 2
    util = m_big / t_big * 100
    print(f"  M={m_big:4d}: T={t_big:4d}, util={round(util, 2)}%, macs/weight={m_big}")
```

## Where this shows up in LLMs

Large-scale LLM training and long-context prefill match systolic arrays well because thousands of tokens share every weight matrix, pushing $M$ well past the array dimensions. Autoregressive decode flips that balance: small batches cannot fill big tiles, so inference hardware relies on aggressive batching, double-buffered weight loading or SRAM-heavy architectures to stay efficient. Understanding that trade-off explains why the same cluster can run training efficiently while needing specialized serving setups for low-latency chat.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In a weight-stationary systolic array, what stays inside each processing element during a tile computation?",
      "options": [
        "The output activation",
        "The weight matrix entry",
        "The global learning rate",
        "A copy of the whole token batch"
      ],
      "answer": 1,
      "explain": "Weights are loaded into the PEs and held stationary while input activations flow horizontally and partial sums accumulate vertically."
    },
    {
      "q": "In the 128x128 worked example, why is utilization only 0.39% when M = 1?",
      "options": [
        "The weights are stored in 32-bit floats instead of 8-bit",
        "The array lacks multiplication circuits for the first row",
        "Only 1 row streams through a 255-cycle fill-and-drain wave front",
        "Double buffering disables half of the columns"
      ],
      "answer": 2,
      "explain": "With M = 1, T = 1 + 128 + 128 - 2 = 255 cycles, so M / T = 1 / 255 = 0.39%. Almost every PE-cycle is an idle bubble."
    },
    {
      "q": "Why does row r of input X enter a weight-stationary array delayed by r clock cycles?",
      "options": [
        "So each activation arrives at the same cycle as its matching partial sum",
        "To let the host CPU inspect every weight",
        "To avoid integer overflow in the first column",
        "Because SRAM cannot read two rows in one cycle"
      ],
      "answer": 0,
      "explain": "Partial sums step downward one row per cycle while activations step right one column per cycle. Skewing row r by r cycles aligns both at PE(r, c) on cycle t = m + r + c."
    },
    {
      "q": "What is the main advantage of an SRAM-first inference chip over an HBM-based accelerator for single-user chat?",
      "options": [
        "It holds larger models per chip without sharding",
        "It removes the need for matrix multiplication",
        "It automatically increases batch size",
        "It cuts memory access latency and simplifies feeding weights at low batch size"
      ],
      "answer": 3,
      "explain": "On-chip SRAM is much faster and lower-latency than off-chip DRAM, which helps single-stream decode. The trade-off is lower capacity per chip, so large models require more chips."
    }
  ]
}
```
