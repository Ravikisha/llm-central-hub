---
title: "TVM and autotuning"
summary: "TVM separates what an operator computes from how loops are scheduled, then searches legal tile and thread choices to match each target chip."
---

Hand-tuning kernels for one GPU works until a new architecture changes cache sizes, register counts, or shared memory limits. Writing optimal loop nests by hand for every operator on every chip does not scale. **TVM** addresses this by separating the mathematical definition of a computation from its execution schedule, then using **autotuning** to search for fast legal schedules automatically.

Click any tile cell $(T_M, T_N)$ in the grid below, and click a $T_K$ button at the bottom, to inspect a candidate matrix-multiply schedule for $N = 1024$ in fp32 against a 48 KiB shared-memory limit. Teal highlights legal tiles with lower analytical cost; orange marks your selected tile; muted grey cells exceed shared memory and are pruned before tuning.

```p5
// @title Autotuning tile space (illustrative model)
// @height 370
// @caption Click a (TM, TN) cell and a TK button to compare legality and cost.
function sketch(p, size) {
  var choices = [16, 32, 64, 128];
  var selM = 2; // 64
  var selN = 2; // 64
  var selK = 2; // 64
  var N = 1024;
  var ELEM = 4;
  var LIMIT = 48 * 1024;

  function smem(tm, tn, tk) { return (tm * tk + tk * tn) * ELEM; }
  function cost(tm, tn, tk) {
    var aLoads = (N * N * N) / tn;
    var bLoads = (N * N * N) / tm;
    var mem = (aLoads + bLoads + N * N) * ELEM / 1e9;
    var outTiles = (N / tm) * (N / tn);
    var par = outTiles >= 256 ? 1.0 : 256.0 / outTiles;
    var loopPen = 1.0 + (8.0 / tk) * 0.25;
    return mem * par * loopPen;
  }

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  p.mousePressed = function () {
    var gx = 78, gy = 54, cw = Math.min(110, (p.width - 280) / 4), ch = 48;
    if (p.mouseX >= gx && p.mouseX <= gx + cw * 4 && p.mouseY >= gy && p.mouseY <= gy + ch * 4) {
      selM = Math.floor((p.mouseY - gy) / ch);
      selN = Math.floor((p.mouseX - gx) / cw);
    }
    var bx = gx, by = gy + ch * 4 + 44, bw = 64, bh = 30;
    for (var i = 0; i < choices.length; i++) {
      var x0 = bx + i * (bw + 10);
      if (p.mouseX >= x0 && p.mouseX <= x0 + bw && p.mouseY >= by && p.mouseY <= by + bh) {
        selK = i;
      }
    }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    var gx = 78, gy = 54;
    var cw = Math.min(110, (p.width - 280) / 4);
    var ch = 48;
    var tk = choices[selK];

    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Select tile (TM, TN) with TK = " + tk + " (48 KiB limit)", gx, 16);

    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.BOTTOM);
    for (var j = 0; j < 4; j++) {
      p.text("TN " + choices[j], gx + j * cw + cw / 2, gy - 6);
    }
    p.textAlign(p.RIGHT, p.CENTER);
    for (var i = 0; i < 4; i++) {
      p.text("TM " + choices[i], gx - 10, gy + i * ch + ch / 2);
    }

    for (i = 0; i < 4; i++) {
      for (j = 0; j < 4; j++) {
        var tm = choices[i], tn = choices[j];
        var s = smem(tm, tn, tk);
        var legal = s <= LIMIT;
        var c = cost(tm, tn, tk);
        var x = gx + j * cw, y = gy + i * ch;
        p.stroke(20, 24, 31, 30);
        p.strokeWeight(1);
        if (!legal) {
          p.fill(20, 24, 31, 30);
        } else if (i === selM && j === selN) {
          p.fill(255, 79, 31);
        } else if (c <= 0.16) {
          p.fill(14, 140, 122);
        } else {
          p.fill(36, 70, 216);
        }
        p.rect(x + 2, y + 2, cw - 4, ch - 4, 4);

        p.noStroke();
        p.fill(legal ? 250 : 110, legal ? 250 : 118, legal ? 251 : 129);
        p.textAlign(p.CENTER, p.CENTER);
        p.text(legal ? c.toFixed(3) : "pruned", x + cw / 2, y + ch / 2);
      }
    }

    // TK buttons
    var by = gy + ch * 4 + 44, bw = 64, bh = 30;
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("Inner tile TK:", gx, by - 6);
    for (i = 0; i < 4; i++) {
      var x0 = gx + i * (bw + 10);
      p.stroke(20, 24, 31, 30);
      p.fill(i === selK ? 36 : 250, i === selK ? 70 : 250, i === selK ? 216 : 251);
      p.rect(x0, by, bw, bh, 4);
      p.noStroke();
      p.fill(i === selK ? 250 : 20, i === selK ? 250 : 24, i === selK ? 251 : 31);
      p.textAlign(p.CENTER, p.CENTER);
      p.text("" + choices[i], x0 + bw / 2, by + bh / 2);
    }

    // Readout panel on the right
    var px = gx + cw * 4 + 26, py = gy + 4;
    var stm = choices[selM], stn = choices[selN];
    var sbytes = smem(stm, stn, tk);
    var slegal = sbytes <= LIMIT;
    var scost = cost(stm, stn, tk);
    var outTiles = (N / stm) * (N / stn);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Selected: (" + stm + ", " + stn + ", " + tk + ")", px, py);
    p.fill(110, 118, 129);
    p.text("Shared mem: " + sbytes + " B", px, py + 24);
    p.text("Limit: " + LIMIT + " B", px, py + 44);
    p.fill(slegal ? 14 : 255, slegal ? 140 : 79, slegal ? 122 : 31);
    p.text(slegal ? "Status: legal" : "Status: exceeds limit", px, py + 68);
    p.fill(20, 24, 31);
    p.text("Model score: " + (slegal ? scost.toFixed(3) : "n/a"), px, py + 96);
    p.fill(110, 118, 129);
    p.text("Output tiles: " + outTiles, px, py + 118);
    p.text("Lower score = faster", px, py + 146);
    p.text("Teal: <= 0.160 | Blue: legal", gx, by + 50);
  };
}
```

## Compute vs schedule

A key compiler design principle, popularised by Halide and adopted by TVM (including its TensorIR representation), splits every operator into two parts:

- **Compute** states *what* each output element equals mathematically, for example $C[i, j] = \sum_k A[i, k] B[k, j]$.
- **Schedule** states *how* loops run on hardware without changing the result: **tiling** (splitting loops into cache-sized blocks), **reordering** loop axes, **binding** iterations to GPU thread blocks and threads, **unrolling** small loops, and **vectorising** contiguous loads.

Because the search space of legal schedules is huge, TVM uses **autotuning**. Rather than relying on brittle hand-written heuristics, the tuner proposes candidate parameter vectors (tile sizes, split factors, unroll depths), filters out illegal ones that violate hardware limits, scores candidates with a learned cost model, and measures top candidates directly on the target device.

## Tiling and memory formulas

Consider multiplying two $N \times N$ matrices of element size $b$ bytes. Without tiling, each output element reads a full row of $A$ and column of $B$, causing roughly $2 N^3$ element reads from slow global memory (plus $N^2$ writes for $C$).

Splitting the computation into square $T \times T$ tiles loads one tile of $A$ and one tile of $B$ into fast shared memory or cache, multiplying them before moving on. For rectangular tiles $(T_M, T_N, T_K)$, the shared-memory footprint for one $A$ tile and one $B$ tile is:

$$
M_{\text{smem}} = (T_M T_K + T_K T_N) \cdot b
$$

Here $T_M$, $T_N$, and $T_K$ are the tile extents along rows of $C$, columns of $C$, and the shared reduction axis $K$, and $b$ is element width in bytes. A schedule is legal only when $M_{\text{smem}} \le M_{\text{limit}}$, the device's per-block shared-memory budget.

For square tiles ($T_M = T_N = T_K = T$), every element fetched into fast memory is reused $T$ times, cutting total global memory transfers to:

$$
E_{\text{tiled}} = \frac{2 N^3}{T} + N^2
$$

Here $N$ is the matrix dimension and $T$ is the square tile width.

## The worked example

Take a square fp32 ($b = 4$ bytes) matrix multiplication with $N = 1024$ and a shared-memory limit of $M_{\text{limit}} = 48\text{ KiB} = 49{,}152$ bytes. Without tiling ($T = 1$), the loop needs `2,148,532,224` element transfers, or `8.594` GB decimal.

Sweep square tile sizes $T \in \{8, 16, 32, 64, 128\}$:

| Square tile $T$ | Shared mem (bytes) | Legal ($\le 49{,}152$ B)? | Global elements | Global traffic (GB) |
|---|---|---|---|---|
| 8 | 512 | Yes | 269,484,032 | 1.078 |
| 16 | 2,048 | Yes | 135,266,304 | 0.541 |
| 32 | 8,192 | Yes | 68,157,440 | 0.273 |
| 64 | 32,768 | Yes | 34,603,008 | 0.138 |
| 128 | 131,072 | No | 17,825,792 | 0.071 |

Doubling $T$ halves the read traffic from global memory, yet shared-memory usage grows quadratically ($T^2$). At $T = 128$, the tile needs `131,072` bytes and fails legality, leaving $T = 64$ as the best legal square tile (`0.138` GB).

Now run a deterministic autotuning search over the rectangular space $T_M, T_N, T_K \in \{16, 32, 64, 128\}$ (64 total configurations) using an illustrative analytical cost model (lower score is faster) that penalises global traffic, low parallelism below 256 output tiles, and small-$T_K$ loop overhead:

- **9 configurations** exceed `49,152` bytes and are pruned immediately, leaving **55 legal schedules**.
- A fixed default `(16, 16, 16)` uses `2,048` bytes and scores `0.609`.
- Sampling 10 random legal configs (seed `0`) finds `(128, 32, 32)` using `20,480` bytes with score `0.183`.
- Searching all 55 legal configs finds `(64, 64, 64)` using `32,768` bytes with score `0.143`, a **4.26x** improvement over the default.

Notice why `(32, 128, 64)` and `(128, 32, 64)` tie for fourth at `0.177`: both keep 256 output tiles and fit in `40,960` bytes, yet their smaller minor dimension moves more global bytes than `(64, 64, 64)`.

## Code

This script reproduces the square tile sweep and the rectangular autotuning search over `(TM, TN, TK)`.

```python
import random

N = 1024
ELEM_BYTES = 4
SMEM_LIMIT = 48 * 1024

naive = 2 * (N ** 3) + (N ** 2)
print("naive elems:", naive, "GB:", round(naive * ELEM_BYTES / 1e9, 3))

print("square sweep:")
for T in [8, 16, 32, 64, 128]:
    smem = 2 * T * T * ELEM_BYTES
    elems = (2 * (N ** 3) // T) + (N ** 2)
    print(f"  T={T:3d}: smem={smem:6d} B, legal={smem <= SMEM_LIMIT}, "
          f"elems={elems}, GB={round(elems * ELEM_BYTES / 1e9, 3)}")

def smem_bytes(tm, tn, tk):
    return (tm * tk + tk * tn) * ELEM_BYTES

def est_cost(tm, tn, tk):
    a_loads = (N ** 3) / tn
    b_loads = (N ** 3) / tm
    mem_cost = (a_loads + b_loads + N * N) * ELEM_BYTES / 1e9
    output_tiles = (N // tm) * (N // tn)
    parallel_penalty = 1.0 if output_tiles >= 256 else 256 / output_tiles
    loop_overhead = 1.0 + (8.0 / tk) * 0.25
    return mem_cost * parallel_penalty * loop_overhead

choices = [16, 32, 64, 128]
total = len(choices) ** 3
legal = [(tm, tn, tk) for tm in choices for tn in choices for tk in choices
         if smem_bytes(tm, tn, tk) <= SMEM_LIMIT]
scored = sorted((est_cost(tm, tn, tk), tm, tn, tk) for tm, tn, tk in legal)

default_cfg = (16, 16, 16)
default_score = est_cost(*default_cfg)
sample = random.Random(0).sample(legal, 10)
sample_best = min((est_cost(*c), *c) for c in sample)
best = scored[0]

print(f"total={total}, legal={len(legal)}, pruned={total - len(legal)}")
print("default:", default_cfg, "score:", round(default_score, 3), "smem:", smem_bytes(*default_cfg))
print("random10 best:", sample_best[1:], "score:", round(sample_best[0], 3), "smem:", smem_bytes(*sample_best[1:]))
print("grid best:", best[1:], "score:", round(best[0], 3), "smem:", smem_bytes(*best[1:]))
print("top 5:", [(cfg[1:], round(cfg[0], 3), smem_bytes(*cfg[1:])) for cfg in scored[:5]])
print("speedup over default:", round(default_score / best[0], 2))
```

## Where this shows up in LLMs

Quantized LLM inference kernels (such as mixed-precision int4 weight times fp16 activation matrix multiplications) rarely have tuned vendor library kernels for every chip and group size. Compiler stacks like TVM and its successors fill that gap by defining the operator once in a tensor IR, pruning illegal schedules against device memory limits, and autotuning tile sizes, thread bindings, and unroll factors for mobile GPUs, laptops, and server accelerators.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does TVM separate an operator's compute definition from its schedule?",
      "options": [
        "So hardware-specific loop transforms can be changed and searched without rewriting the math",
        "Because GPUs cannot execute loops unless written in Python",
        "To prevent matrix multiplications from using shared memory",
        "So all chips run the exact same tile size"
      ],
      "answer": 0,
      "explain": "Keeping the math fixed lets the autotuner safely explore tiling, reordering, vectorisation, and thread binding across very different hardware architectures."
    },
    {
      "q": "In the square tile sweep (N = 1024, fp32, 48 KiB limit), why is T = 128 rejected?",
      "options": [
        "It moves more global memory bytes than T = 64",
        "Its tiles require 131,072 bytes of shared memory, exceeding the 49,152-byte limit",
        "128 does not divide 1024 evenly",
        "It reduces arithmetic precision to fp16"
      ],
      "answer": 1,
      "explain": "Two 128x128 fp32 tiles take 2 * 128 * 128 * 4 = 131,072 bytes, which exceeds the 49,152-byte shared-memory budget even though global memory traffic would be lower."
    },
    {
      "q": "When doubling a square tile width T inside a matrix multiplication, how do global reads and shared-memory usage change?",
      "options": [
        "Global reads halve and shared memory halves",
        "Global reads double and shared memory halves",
        "Global reads halve while shared memory quadruples",
        "Both stay constant"
      ],
      "answer": 2,
      "explain": "Global reads scale as 2N^3 / T (halving when T doubles), while shared memory for two tiles scales as 2T^2 b (quadrupling when T doubles)."
    },
    {
      "q": "Why do autotuners pair a legality filter and cost model with on-device measurement?",
      "options": [
        "Cost models can compile kernels without a GPU",
        "On-device runs are only needed when T is odd",
        "Legality filters increase the search space size",
        "The filter drops invalid configs and the cost model narrows a huge search space to promising candidates worth measuring"
      ],
      "answer": 3,
      "explain": "Real search spaces hold thousands or millions of schedules; pruning illegal tiles and ranking with a cost model avoids slow hardware measurements on poor or invalid configurations."
    }
  ]
}
```
