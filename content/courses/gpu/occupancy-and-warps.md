---
title: "Occupancy and warps"
summary: "Occupancy measures active warps against an SM's hardware maximum, and per-thread register or shared-memory limits cap how many blocks fit."
---

A GPU hides slow memory reads by keeping many warps loaded on each streaming multiprocessor (SM) at once. When one warp stalls waiting for data, the scheduler switches to another ready warp. **Occupancy** tells you what fraction of an SM's warp capacity is actually filled. If each thread uses too many registers or each block asks for too much shared memory, fewer blocks fit, and occupancy drops in sudden steps.

Drag left and right across the canvas below to change registers per thread. The grid shows all 64 warp slots of an illustrative SM, grouped into 8 rows of 8 warps (one block per row). Watch how raising registers per thread cuts the active blocks in whole-block steps.

```p5
// @title How registers per thread cap SM occupancy
// @height 340
// @caption Drag left and right to change registers per thread (16 to 128). Blue squares are active warps; empty squares are unused slots.
function sketch(p, size) {
  var regs = 48;
  var maxWarps = 64;
  var warpsPerBlock = 8;
  var threadsPerBlock = 256;
  var regsPerSM = 65536;
  var maxBlocksByThreads = 8;

  function setRegs() {
    var raw = p.map(p.mouseX, 40, p.width - 40, 16, 128);
    regs = p.constrain(Math.round(raw / 8) * 8, 16, 128);
  }

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = setRegs;
  p.mouseDragged = setRegs;

  p.draw = function () {
    p.background(250, 250, 251);
    var blocksByRegs = Math.floor(regsPerSM / (threadsPerBlock * regs));
    var activeBlocks = Math.min(maxBlocksByThreads, blocksByRegs);
    var activeWarps = activeBlocks * warpsPerBlock;
    var occ = activeWarps / maxWarps;

    var L = 40;
    var R = p.width - 40;
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Registers per thread: " + regs + " (65,536 regs, 64 max warps/SM)", L, 18);

    // Slider bar
    var sy = 50;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(4);
    p.line(L, sy, R, sy);
    var sx = p.map(regs, 16, 128, L, R);
    p.stroke(255, 79, 31);
    p.line(L, sy, sx, sy);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(sx, sy, 14);

    // Grid of 8 block rows x 8 warp columns
    var gy = 72;
    var gw = R - L;
    var cellW = (gw - 66 - 7 * gapX) / 8;
    var cellH = 16;
    var gapX = 4;
    var gapY = 4;

    for (var b = 0; b < 8; b++) {
      var y = gy + b * (cellH + gapY);
      p.fill(110, 118, 129);
      p.textAlign(p.LEFT, p.CENTER);
      p.text("Block " + b, L, y + cellH / 2);
      for (var w = 0; w < 8; w++) {
        var x = L + 66 + w * (cellW + gapX);
        if (b < activeBlocks) {
          p.fill(36, 70, 216);
          p.noStroke();
        } else {
          p.fill(250, 250, 251);
          p.stroke(20, 24, 31, 30);
          p.strokeWeight(1);
        }
        p.rect(x, y, cellW, cellH, 3);
      }
    }

    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    var statusY = gy + 8 * (cellH + gapY) + 16;
    p.text("Active blocks: " + activeBlocks + " of 8   |   Active warps: " + activeWarps + " of 64", L, statusY);
    if (blocksByRegs < maxBlocksByThreads) {
      p.fill(255, 79, 31);
    } else {
      p.fill(14, 140, 122);
    }
    var reason = blocksByRegs < maxBlocksByThreads ? "limited by registers" : "limited by max threads (100% full)";
    p.text("Occupancy: " + (occ * 100).toFixed(1) + "%  (" + reason + ")", L, statusY + 24);
    p.fill(110, 118, 129);
    p.text("Try crossing 32, 40, 48 and 64 registers per thread to see the steps.", L, statusY + 48);
  };
}
```

## Warps and occupancy

A **warp** is a group of 32 threads that execute the same instruction together. The SM does not track every thread individually; its schedulers switch between warps. When we measure how busy an SM can stay, we count **active (resident) warps** sitting on the SM at the same time.

**Occupancy** is the ratio of active warps per SM to the maximum number of warps the SM hardware can hold:

$$
\text{Occupancy} = \frac{\text{Active warps per SM}}{\text{Max warps per SM}}
$$

An SM only loads whole thread blocks. Before a block can start, the SM must reserve all of the threads, registers and shared memory that the entire block needs. Because of that, four separate limits compete to cap how many blocks fit on an SM at once:

$$
B_{\text{active}} = \min\!\left(
  \left\lfloor \frac{T_{\max}}{T_b} \right\rfloor,\ 
  B_{\max},\ 
  \left\lfloor \frac{R_{\max}}{T_b \cdot r} \right\rfloor,\ 
  \left\lfloor \frac{S_{\max}}{S_b} \right\rfloor
\right)
$$

Here $T_{\max}$ is the maximum threads per SM, $T_b$ is the threads in one block, $B_{\max}$ is the hardware limit on blocks per SM, $R_{\max}$ is the SM's total register count, $r$ is the registers used per thread, $S_{\max}$ is the SM's shared memory in bytes, and $S_b$ is the shared memory requested by one block. Once you know $B_{\text{active}}$, the active warp count is $B_{\text{active}} \times (T_b / 32)$ when $T_b$ is a multiple of 32.

Real GPUs round register and shared-memory allocations up to fixed hardware granularities, so actual limits can be slightly tighter than the plain floor formula above.

## Register pressure hints in CUDA

A compiler assigns registers automatically. In CUDA, you can hint at your target block size and minimum blocks per SM using `__launch_bounds__`, which guides the compiler to trade extra register usage against occupancy. The snippet below is illustrative CUDA C and is not runnable here.

```text
// CUDA C, illustrative only. Not runnable here.
__global__ __launch_bounds__(256, 8)
void scaleKernel(float* x, float alpha, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = x[i] * alpha;
    }
}
```

## The worked example

Take an illustrative SM with these limits:

- Warp size: 32 threads.
- Max threads per SM: $T_{\max} = 2{,}048$ (so max warps per SM is $2{,}048 / 32 = 64$).
- Max blocks per SM: $B_{\max} = 16$.
- Total registers per SM: $R_{\max} = 65{,}536$.
- Shared memory per SM: $S_{\max} = 65{,}536$ bytes (64 KiB).

Launch a kernel with $T_b = 256$ threads per block ($8$ warps per block) and $S_b = 8{,}192$ bytes of shared memory per block. Three of the four limits do not depend on registers:

- By threads: $\lfloor 2{,}048 / 256 \rfloor = 8$ blocks.
- By block slots: $16$ blocks.
- By shared memory: $\lfloor 65{,}536 / 8{,}192 \rfloor = 8$ blocks.

Now suppose the kernel uses **$r = 48$ registers per thread**:

- Registers per block: $256 \times 48 = 12{,}288$ registers.
- By registers: $\lfloor 65{,}536 / 12{,}288 \rfloor = 5$ blocks (6 blocks would need $73{,}728$ registers, which exceeds $65{,}536$).
- Active blocks: $\min(8, 16, 5, 8) = 5$ blocks.
- Active warps: $5 \times 8 = 40$ warps.
- Occupancy: $40 / 64 = 0.625$ (62.5 percent).

Repeating the register calculation for four values of $r$ shows the stair-step drop:

| Regs/thread | Regs/block | Reg limit (blocks) | Active blocks | Active warps | Occupancy |
|---|---|---|---|---|---|
| 32 | 8,192 | 8 | 8 | 64 | 1.000 (100.0%) |
| 40 | 10,240 | 6 | 6 | 48 | 0.750 (75.0%) |
| 48 | 12,288 | 5 | 5 | 40 | 0.625 (62.5%) |
| 64 | 16,384 | 4 | 4 | 32 | 0.500 (50.0%) |

One detail surprises beginners: **100 percent occupancy is not always fastest.** Holding a small matrix tile in extra registers can avoid slower memory reads or register spilling, so a 50 percent occupancy kernel can beat a 100 percent occupancy kernel on real work. You measure occupancy to spot unexpected drops, not to blindly maximise it.

## Code

This Python block reproduces the table above using the four SM limits and prints the limiting factor and occupancy ratio for each register count.

```python
import math

WARP = 32
MAX_THREADS = 2048
MAX_WARPS = MAX_THREADS // WARP
MAX_BLOCKS = 16
MAX_REGS = 65536
MAX_SMEM = 65536

def occupancy(threads_per_block, regs_per_thread, smem_per_block):
    warps_per_block = math.ceil(threads_per_block / WARP)
    limits = {
        "threads": MAX_THREADS // threads_per_block,
        "blocks": MAX_BLOCKS,
        "registers": MAX_REGS // (threads_per_block * regs_per_thread),
        "shared_mem": MAX_SMEM // smem_per_block,
    }
    active_blocks = min(limits.values())
    limiter = min(limits, key=limits.get)
    active_warps = active_blocks * warps_per_block
    return active_blocks, active_warps, active_warps / MAX_WARPS, limiter

for r in (32, 40, 48, 64):
    blocks, warps, occ, lim = occupancy(256, r, 8192)
    print(f"regs={r}: active_blocks={blocks}, active_warps={warps}, occupancy={round(occ, 3)}, limiter={lim}")
```

Expected output:

```text
regs=32: active_blocks=8, active_warps=64, occupancy=1.0, limiter=threads
regs=40: active_blocks=6, active_warps=48, occupancy=0.75, limiter=registers
regs=48: active_blocks=5, active_warps=40, occupancy=0.625, limiter=registers
regs=64: active_blocks=4, active_warps=32, occupancy=0.5, limiter=registers
```

(At `regs=32`, threads, registers and shared memory all tie at 8 blocks, so `min` reports the first key, `threads`.)

## Where this shows up in LLMs

Fused LLM kernels such as FlashAttention and tiled matrix multiplication allocate large tiles in shared memory and keep accumulators in registers. Because of that, they often run well below 100 percent occupancy. Kernel authors tune tile sizes to keep enough active warps to hide HBM latency without spilling registers to slower local memory.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "How is occupancy defined on a streaming multiprocessor?",
      "options": [
        "Total registers used divided by total threads launched",
        "Active warps per SM divided by the maximum warps the SM can hold",
        "Shared memory bytes divided by global memory bytes",
        "Active threads per block divided by warp size"
      ],
      "answer": 1,
      "explain": "Occupancy compares resident warps on an SM against that SM's hardware maximum warp count. The other ratios measure register use, memory capacity or warps per block."
    },
    {
      "q": "In the worked example (256 threads/block, 8,192 bytes shared memory/block, 48 registers/thread), what is the occupancy?",
      "options": [
        "1.000 (100.0%)",
        "0.750 (75.0%)",
        "0.500 (50.0%)",
        "0.625 (62.5%)"
      ],
      "answer": 3,
      "explain": "Each block needs 256 times 48 = 12,288 registers, so only floor(65,536 / 12,288) = 5 blocks fit. Five blocks hold 40 warps, and 40 / 64 is 0.625."
    },
    {
      "q": "Why can lowering occupancy slightly sometimes make a GPU kernel faster?",
      "options": [
        "Extra registers per thread can hold reused values and avoid slow memory spills",
        "Lower occupancy reduces the number of SMs on the chip",
        "Lower occupancy increases the warp size above 32",
        "The hardware skips guard checks when occupancy is under 75 percent"
      ],
      "answer": 0,
      "explain": "More registers per thread can cut HBM or local-memory traffic, which can outweigh having fewer active warps. The other options describe things the hardware never does."
    },
    {
      "q": "Using the worked example's limits, if a kernel uses 44 registers per thread instead of 40, what happens to occupancy?",
      "options": [
        "Occupancy stays at 75.0 percent because 44 is close to 40",
        "Occupancy increases to 87.5 percent",
        "Occupancy drops to 62.5 percent because only 5 blocks fit instead of 6",
        "The kernel fails to compile"
      ],
      "answer": 2,
      "explain": "At 44 registers per thread, each block needs 256 times 44 = 11,264 registers. Six blocks would need 67,584 registers, exceeding 65,536, so only 5 blocks (40 warps, 62.5 percent) fit."
    }
  ]
}
```
