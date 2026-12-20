---
title: "Triton autotuning and layouts"
summary: "Triton performance hinges on autotuned tile configs, grouped program ordering for L2 cache reuse, and contiguous layouts that avoid extra shared-memory shuffles."
---

Writing a correct Triton kernel takes a few dozen lines of Python, but the first version often runs far below hardware limits. The gap comes from three choices behind the scenes: which tile configuration the compiler builds, in what order the GPU runs output tiles, and how threads line up with memory strides.

Drag or click left and right in the sketch below to change `GROUP_SIZE_M` on an $8 \times 8$ grid of output tiles. The dark blue tiles mark the first wave of 16 programs running together. Notice how a wide horizontal strip reloads many $B$ tiles, while a square $4 \times 4$ group needs only 4 tiles of $A$ and 4 tiles of $B$.

```p5
// @title First wave of 16 tiles by GROUP_SIZE_M
// @height 340
// @caption Drag or click left and right to switch GROUP_SIZE_M among 1, 2, 4 and 8.
function sketch(p, size) {
  var groups = [1, 2, 4, 8];
  var gIdx = 2;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateG() {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      gIdx = p.constrain(Math.floor(p.map(p.mouseX, 20, p.width - 20, 0, groups.length)), 0, groups.length - 1);
    }
  }
  p.mousePressed = updateG;
  p.mouseDragged = updateG;
  function gpid(pid, M, N, G) {
    var inG = G * N;
    var gid = Math.floor(pid / inG);
    var firstM = gid * G;
    var gEff = Math.min(M - firstM, G);
    var m = firstM + ((pid % inG) % gEff);
    var n = Math.floor((pid % inG) / gEff);
    return [m, n];
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var M = 8, N = 8, G = groups[gIdx];
    var wave = 16;
    var cell = Math.min(28, Math.floor((p.height - 96) / M));
    var gridW = cell * N;
    var ox = Math.floor((p.width - gridW) / 2);
    var oy = 52;
    var inWave = {};
    var aSet = {}, bSet = {};
    for (var k = 0; k < wave; k++) {
      var rc = gpid(k, M, N, G);
      inWave[rc[0] + "," + rc[1]] = true;
      aSet[rc[0]] = true;
      bSet[rc[1]] = true;
    }
    var aCount = Object.keys(aSet).length;
    var bCount = Object.keys(bSet).length;
    for (var r = 0; r < M; r++) {
      for (var c = 0; c < N; c++) {
        var active = !!inWave[r + "," + c];
        p.stroke(20, 24, 31, 30);
        p.strokeWeight(1);
        if (active) {
          p.fill(36, 70, 216);
        } else {
          p.fill(250, 250, 251);
        }
        p.rect(ox + c * cell, oy + r * cell, cell, cell);
      }
      if (aSet[r]) {
        p.noStroke();
        p.fill(255, 79, 31);
        p.rect(ox - 12, oy + r * cell + 3, 6, cell - 6, 2);
      }
    }
    for (var cc = 0; cc < N; cc++) {
      if (bSet[cc]) {
        p.noStroke();
        p.fill(14, 140, 122);
        p.rect(ox + cc * cell + 3, oy - 12, cell - 6, 6, 2);
      }
    }
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.CENTER, p.TOP);
    p.text("GROUP_SIZE_M = " + G + "   |   A tiles: " + aCount + "   B tiles: " + bCount + "   unique: " + (aCount + bCount) + "/32", p.width / 2, 12);
    p.fill(110, 118, 129);
    p.text("orange bars: unique A row tiles   |   teal bars: unique B column tiles", p.width / 2, oy + M * cell + 14);
  };
}
```

## What autotuning actually searches

Triton's `@triton.autotune` decorator benchmarks a list of `triton.Config` objects whenever the values in `key` change (for example, `["M", "N", "K"]`). In a matrix multiplication, each config tunes five knobs:

- `BLOCK_M`, `BLOCK_N`, `BLOCK_K`: the tile shape computed by one program. Larger tiles raise arithmetic intensity but need more registers and shared memory.
- `num_warps`: how many warps execute that single program. More warps hide latency inside the tile, though too many can waste work on tiny tiles.
- `num_stages`: how many pipeline buffers keep asynchronous global-to-shared copies in flight ahead of `tl.dot`.

Because Triton compiles each config the first time a key is seen, dumping dozens of configs into the list slows startup. A good config list spans a handful of balanced tile shapes (square for compute-bound matrices, narrower for small $M$ decode shapes). Also remember to key on dimensions that shift which config wins, such as sequence length or batch size, while leaving unrelated metadata out.

## Grouped ordering for L2 reuse

Launching output tiles in row-major order assigns consecutive programs across the entire top row of $C$. Those programs share the same row tile of $A$, but every program grabs a different column tile of $B$. By the time the GPU moves to row 1 of $C$, early $B$ tiles may already have been evicted from the L2 cache.

Grouping rearranges `pid` into vertical strips of height `GROUP_SIZE_M`:

$$\text{group\_id} = \left\lfloor \frac{\text{pid}}{G \cdot P_N} \right\rfloor, \quad r = \text{pid} \bmod (G \cdot P_N)$$

Here $G$ is `GROUP_SIZE_M`, $P_N$ is the number of output tiles along $N$, and $r$ is the program's local index inside the group. Within that group, tiles fill down a column of height $G_{\text{eff}}$ before stepping right to the next column:

$$\text{pid}_m = \text{group\_id} \cdot G + (r \bmod G_{\text{eff}}), \quad \text{pid}_n = \left\lfloor \frac{r}{G_{\text{eff}}} \right\rfloor$$

Here $G_{\text{eff}} = \min(P_M - \text{group\_id} \cdot G,\, G)$ clips the last group cleanly when $P_M$ is not divisible by $G$.

## Memory layouts and coalescing

Triton hides explicit thread indexing, yet it still assigns a **layout** to every tensor inside a program. A layout determines which thread owns which element, and therefore how loads translate into hardware memory transactions.

Two habits prevent silent slowdowns. First, align contiguous loads along the stride-1 dimension so threads in a warp read adjacent addresses in one coalesced transaction. Second, pass strides and divisibility hints accurately (Triton marks pointers aligned when lengths divide evenly by 16), and avoid mixing incompatible elementwise shapes inside a tight `K` loop. When an elementwise operation sits between two `tl.dot` calls with different expected layouts, the compiler inserts a shared-memory layout conversion (`convert_layout`), costing extra cycles and memory barriers.

## The worked example

Consider an $8 \times 8$ grid of output tiles ($64$ programs total) and a first concurrent wave of $16$ programs. Each output tile requests one row-tile of $A$ and one column-tile of $B$, so 16 programs make $32$ logical tile requests. The table counts how many **unique** input tiles enter the L2 cache under each value of `GROUP_SIZE_M`:

| `GROUP_SIZE_M` | Unique $A$ tiles | Unique $B$ tiles | Unique / 32 | Reuse rate |
|---|---|---|---|---|
| 1 | 2 | 8 | 10 / 32 | 0.688 |
| 2 | 2 | 8 | 10 / 32 | 0.688 |
| 4 | 4 | 4 | 8 / 32 | 0.750 |
| 8 | 8 | 2 | 10 / 32 | 0.688 |

With `GROUP_SIZE_M = 1`, the first 8 programs are `(0,0)` through `(0,7)`, covering all 8 columns of $B$. With `GROUP_SIZE_M = 4`, the first 8 programs are `(0,0), (1,0), (2,0), (3,0), (0,1), (1,1), (2,1), (3,1)`, forming a $4 \times 2$ block, and the full wave of 16 forms a $4 \times 4$ square. That square cuts unique tile fetches from 10 down to 8, lifting the tile reuse rate from 0.688 to 0.75. On larger grids in real GPUs, the savings are even steeper because $P_N$ is much wider than 8.

## Code

Here is the grouped index calculation as it appears inside a Triton matmul kernel (text only; requires Triton on a GPU to run):

```text
pid = tl.program_id(axis=0)
num_pid_m = tl.cdiv(M, BLOCK_M)
num_pid_n = tl.cdiv(N, BLOCK_N)
num_pid_in_group = GROUP_SIZE_M * num_pid_n
group_id = pid // num_pid_in_group
first_pid_m = group_id * GROUP_SIZE_M
group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
pid_n = (pid % num_pid_in_group) // group_size_m
```

The Python block below verifies the bijection and prints the exact unique tile counts and reuse rates from the worked example:

```python
grid_m, grid_n = 8, 8
num_programs = grid_m * grid_n
wave_size = 16

def grouped_pid(pid, num_pid_m, num_pid_n, group_size_m):
    num_pid_in_group = group_size_m * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * group_size_m
    group_size_m_eff = min(num_pid_m - first_pid_m, group_size_m)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m_eff)
    pid_n = (pid % num_pid_in_group) // group_size_m_eff
    return pid_m, pid_n

print(f"Grid {grid_m}x{grid_n}, first wave of {wave_size} programs:")
for G in (1, 2, 4, 8):
    coords = [grouped_pid(p, grid_m, grid_n, G) for p in range(num_programs)]
    assert len(set(coords)) == num_programs
    wave = coords[:wave_size]
    a_tiles = sorted({m for m, _ in wave})
    b_tiles = sorted({n for _, n in wave})
    unique = len(a_tiles) + len(b_tiles)
    requests = 2 * wave_size
    print(f"  GROUP_SIZE_M={G}: A_tiles={len(a_tiles)}, B_tiles={len(b_tiles)}, unique={unique}/{requests}, hit_rate={round(1 - unique / requests, 3)}")

print("first 8 coords (G=4):", [grouped_pid(p, grid_m, grid_n, 4) for p in range(8)])
print("first 8 coords (G=1):", [grouped_pid(p, grid_m, grid_n, 1) for p in range(8)])
```

## Where this shows up in LLMs

Custom Triton kernels drive fused operations in LLM serving and training stacks, from grouped matrix multiplies in Mixture-of-Experts layers to quantized linear layers and FlashAttention variants. Production kernels tune `BLOCK_M`, `BLOCK_N`, `num_warps`, and `num_stages` separately for prefill (large token counts) and decode (small token counts), and use grouped `pid` ordering whenever matrices are wide enough to thrash the L2 cache.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does grouped ordering (GROUP_SIZE_M > 1) improve L2 cache reuse compared with row-major ordering?",
      "options": [
        "It keeps a roughly square subset of output tiles active at once, minimizing unique A and B tiles loaded together",
        "It reduces the total number of floating-point operations in the matmul",
        "It stores the entire output matrix C inside registers across all programs",
        "It eliminates boundary masking on the last tile"
      ],
      "answer": 0,
      "explain": "Row-major order sweeps across every column tile of B before revisiting the next row of C. Grouping walks a short vertical strip, keeping both A row tiles and B column tiles reused in L2."
    },
    {
      "q": "In the 8 x 8 worked example with a 16-program wave, which value of GROUP_SIZE_M minimizes unique A plus B tiles loaded?",
      "options": [
        "GROUP_SIZE_M = 1",
        "GROUP_SIZE_M = 2",
        "GROUP_SIZE_M = 4",
        "GROUP_SIZE_M = 8"
      ],
      "answer": 2,
      "explain": "GROUP_SIZE_M = 4 forms a 4 x 4 wave, loading 4 A tiles and 4 B tiles (8 unique out of 32 requests, reuse rate 0.75). The other choices give skewed rectangles needing 10 unique tiles."
    },
    {
      "q": "What can happen inside Triton when two operations inside a loop require incompatible thread-to-element layouts?",
      "options": [
        "The kernel automatically falls back to CPU execution",
        "The compiler inserts a shared-memory layout conversion with extra barriers",
        "The autotuner deletes half the configurations",
        "The grid size doubles automatically"
      ],
      "answer": 1,
      "explain": "To reconcile differing layouts, Triton stages values through shared memory using convert_layout, which adds latency and synchronization overhead."
    },
    {
      "q": "Why is GROUP_SIZE_M = min(num_pid_m - first_pid_m, GROUP_SIZE_M) needed in the index formula?",
      "options": [
        "To make every tile square",
        "To increase num_stages dynamically",
        "To disable L2 caching on the final column",
        "To handle the last group when num_pid_m is not divisible by GROUP_SIZE_M"
      ],
      "answer": 3,
      "explain": "When the number of row tiles is not a multiple of GROUP_SIZE_M, the final group has fewer rows. Clamping group_size_m keeps pid_m and pid_n in bounds and preserves a one-to-one mapping."
    }
  ]
}
```
