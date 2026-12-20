---
title: "Warp shuffles and register reductions"
summary: "Warp shuffle instructions exchange values directly between thread registers inside one warp, replacing shared-memory hops and barriers in fast reductions."
---

A classic block-level reduction stores partial sums in shared memory and calls `__syncthreads()` after every halving step. That works across a whole block, but inside a single warp of 32 threads it wastes both shared-memory bandwidth and barriers. **Warp shuffle** instructions let threads (**lanes** 0 through 31) read registers directly from another lane in the same warp, turning the final stages of a reduction into pure register traffic.

Click the left or right side of the top toggle in the sketch below to switch between `shfl_down` (final sum in lane 0) and `shfl_xor` (final sum in every lane). Drag or click along the bottom step bar to watch the 8-lane mini-warp `[3, 1, 4, 1, 5, 9, 2, 6]` combine across three steps.

```p5
// @title 8-lane warp shuffle trace
// @height 360
// @caption Toggle between shfl_down and shfl_xor at the top, then step from 0 to 3 to inspect partner arrows.
function sketch(p, size) {
  var initVals = [3, 1, 4, 1, 5, 9, 2, 6];
  var mode = "down";
  var step = 1;
  var offsets = [4, 2, 1];
  function computeStates() {
    var states = [initVals.slice()], cur = initVals.slice();
    for (var s = 0; s < 3; s++) {
      var off = offsets[s], nxt = cur.slice();
      for (var i = 0; i < 8; i++) {
        if (mode === "down") { if (i + off < 8) { nxt[i] = cur[i] + cur[i + off]; } }
        else { nxt[i] = cur[i] + cur[i ^ off]; }
      }
      states.push(nxt); cur = nxt;
    }
    return states;
  }
  function handlePointer() {
    var L = 40, R = p.width - 40;
    if (p.mouseY < 62) { mode = p.mouseX < p.width / 2 ? "down" : "xor"; }
    else if (p.mouseY > 270) { step = p.constrain(Math.round(((p.mouseX - L) / (R - L)) * 3), 0, 3); }
  }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mousePressed = handlePointer;
  p.mouseDragged = function () { if (p.mouseY > 270) { handlePointer(); } };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 40, R = p.width - 40, midX = p.width / 2;
    var vals = computeStates()[step];
    p.textSize(13); p.noStroke();
    if (mode === "down") { p.fill(36, 70, 216); } else { p.fill(20, 24, 31, 30); }
    p.rect(L, 16, midX - L - 6, 30, 6);
    if (mode === "xor") { p.fill(36, 70, 216); } else { p.fill(20, 24, 31, 30); }
    p.rect(midX + 6, 16, R - midX - 6, 30, 6);
    p.textAlign(p.CENTER, p.CENTER);
    if (mode === "down") { p.fill(250, 250, 251); } else { p.fill(20, 24, 31); }
    p.text("shfl_down (sum in lane 0)", (L + midX - 6) / 2, 31);
    if (mode === "xor") { p.fill(250, 250, 251); } else { p.fill(20, 24, 31); }
    p.text("shfl_xor (sum in all lanes)", (midX + 6 + R) / 2, 31);
    var slotW = (R - L) / 8, boxY = 175, boxH = 44;
    if (step > 0) {
      var off = offsets[step - 1];
      p.noFill(); p.stroke(255, 79, 31); p.strokeWeight(1.8);
      for (var i = 0; i < 8; i++) {
        var partner = mode === "down" ? i + off : (i ^ off);
        if (partner < 8 && (mode === "down" || i < partner)) {
          var x1 = L + (i + 0.5) * slotW, x2 = L + (partner + 0.5) * slotW;
          p.arc((x1 + x2) / 2, boxY - 6, Math.abs(x2 - x1), 26 + Math.abs(partner - i) * 14, p.PI, 0);
        }
      }
    }
    for (var l = 0; l < 8; l++) {
      var bx = L + l * slotW + 4, bw = slotW - 8;
      var isFinal = step === 3 && ((mode === "down" && l === 0) || mode === "xor");
      var updated = step > 0 && (mode === "xor" || l + offsets[step - 1] < 8);
      p.stroke(20, 24, 31, 30); p.strokeWeight(1);
      if (isFinal) { p.fill(14, 140, 122); }
      else if (updated) { p.fill(36, 70, 216); }
      else { p.fill(250, 250, 251); }
      p.rect(bx, boxY, bw, boxH, 6);
      p.noStroke();
      if (isFinal || updated) { p.fill(250, 250, 251); } else { p.fill(20, 24, 31); }
      p.textAlign(p.CENTER, p.CENTER); p.text(String(vals[l]), bx + bw / 2, boxY + boxH / 2);
      p.fill(110, 118, 129); p.text("Lane " + l, bx + bw / 2, boxY + boxH + 14);
    }
    var sy = 302, labels = ["Start", "Step 1 (4)", "Step 2 (2)", "Step 3 (1)"];
    p.stroke(20, 24, 31, 30); p.strokeWeight(3); p.line(L, sy, R, sy);
    for (var k = 0; k < 4; k++) {
      var kx = p.map(k, 0, 3, L, R);
      p.noStroke();
      if (k === step) { p.fill(255, 79, 31); } else { p.fill(110, 118, 129); }
      p.circle(kx, sy, k === step ? 13 : 8);
      p.textAlign(p.CENTER, p.TOP); p.text(labels[k], kx, sy + 12);
    }
    p.noStroke(); p.fill(20, 24, 31); p.textAlign(p.LEFT, p.TOP);
    p.text(step === 0 ? "Initial register values before any shuffle." : "After step " + step + " with offset/mask = " + offsets[step - 1] + ".", L, 256);
  };
}
```

## Two shuffle patterns

A warp holds 32 lanes, numbered $0$ through $31$. In CUDA, register-to-register exchange uses a lane mask (`0xffffffff` when all 32 lanes participate) and a step size $\Delta$:

$$
\text{down: } v_l \leftarrow v_l + v_{l + \Delta} \quad (l + \Delta < 32), \qquad \text{xor: } v_l \leftarrow v_l + v_{l \oplus \Delta}
$$

Here $v_l$ is the register value held by lane $l$, $\Delta$ is the offset or mask halved on each step, and $\oplus$ denotes bitwise XOR.

- **`__shfl_down_sync`** shifts values downward from higher lanes into lower lanes. Halving $\Delta = 16, 8, 4, 2, 1$ reduces 32 lanes in $\log_2 32 = 5$ steps, leaving the complete sum in **lane 0**. Higher lanes also update when $l + \Delta < 32$, though their partial values are usually ignored.
- **`__shfl_xor_sync`** swaps values between symmetric pairs $(l, l \oplus \Delta)$ in a butterfly pattern. Halving $\Delta = 16, 8, 4, 2, 1$ still takes 5 steps, but it leaves the complete sum in **every lane** at once, with no broadcast step needed afterwards.

## Block reduction with shuffles

A block larger than one warp still needs shared memory once, because shuffles only reach lanes inside the same warp. For a block of $B$ threads with $W = B / 32$ warps:

1. Each warp reduces its 32 register values in 5 `__shfl_down_sync` steps (zero shared-memory operations, zero barriers).
2. Only lane 0 of each warp writes its partial sum to a tiny shared-memory array (`W` writes).
3. One `__syncthreads()` waits for all `W` warps to finish writing.
4. Warp 0 loads those `W` partial sums (`W` reads, zeros for inactive lanes) and runs $\log_2 W$ shuffle steps in registers.

The snippet below is illustrative CUDA C and is not runnable here.

```text
// CUDA C, illustrative only. Not runnable here.
__device__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

__global__ void block_sum_shuffle(const float* x, float* out, int n) {
    __shared__ float warp_sums[8];  // 256 threads = 8 warps
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    float v = (i < n) ? x[i] : 0.0f;

    v = warp_reduce_sum(v);         // 5 register shuffles per warp
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) warp_sums[wid] = v;
    __syncthreads();                // single barrier for the whole block

    if (wid == 0) {
        v = (lane < 8) ? warp_sums[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, offset);
        }
        if (lane == 0) out[blockIdx.x] = v;
    }
}
```

## The worked example

Trace the 8-lane list `[3, 1, 4, 1, 5, 9, 2, 6]` (true sum 31) across $\Delta = 4, 2, 1$:

| Step | `shfl_down` lanes 0 to 7 | `shfl_xor` lanes 0 to 7 |
|---|---|---|
| Start | 3, 1, 4, 1, 5, 9, 2, 6 | 3, 1, 4, 1, 5, 9, 2, 6 |
| $\Delta = 4$ | 8, 10, 6, 7, 5, 9, 2, 6 | 8, 10, 6, 7, 8, 10, 6, 7 |
| $\Delta = 2$ | 14, 17, 11, 16, 7, 15, 2, 6 | 14, 17, 14, 17, 14, 17, 14, 17 |
| $\Delta = 1$ | 31, 28, 27, 23, 22, 17, 8, 6 | 31, 31, 31, 31, 31, 31, 31, 31 |

In `shfl_down`, step 1 updates lanes 0 to 3 (`3+5=8`, `1+9=10`, `4+2=6`, `1+6=7`). Step 2 updates lanes 0 to 5, and step 3 lands 31 in lane 0. In `shfl_xor`, every lane exchanges symmetrically with $l \oplus \Delta$, so all eight lanes hold 31 after step 3.

Now compare simulated shared-memory operation counts (counting every shared array load and store, plus `__syncthreads()` barriers) against the classic shared-memory tree from the reductions lesson:

| Block size $B$ | Tree reads / writes | Tree total (barriers) | Shuffle reads / writes | Shuffle total (barriers) | Shared-op ratio |
|---|---|---|---|---|---|
| 256 (8 warps) | 511 / 511 | 1022 (9) | 8 / 8 | 16 (1) | 63.9x |
| 512 (16 warps) | 1023 / 1023 | 2046 (10) | 16 / 16 | 32 (1) | 63.9x |
| 1024 (32 warps) | 2047 / 2047 | 4094 (11) | 32 / 32 | 64 (1) | 64.0x |

These are simulated operation counts for the two textbook kernels (one value per thread, counting every array access and final read of `buf[0]`), not measured GPU runtimes. Even so, removing all but one barrier and cutting shared-memory operations by about 64x explains why real reduction kernels always finish warps in registers.

## Code

This Python script reproduces the 8-lane traces, checks a random 32-lane warp against NumPy's sum, and prints the exact shared-memory and barrier counts.

```python
import numpy as np

def shfl_down_trace(vals):
    v = np.array(vals, dtype=int)
    n = len(v)
    steps = []
    offset = n // 2
    while offset > 0:
        nxt = v.copy()
        for lane in range(n):
            if lane + offset < n:
                nxt[lane] = v[lane] + v[lane + offset]
        v = nxt
        steps.append((offset, v.tolist()))
        offset //= 2
    return steps

def shfl_xor_trace(vals):
    v = np.array(vals, dtype=int)
    n = len(v)
    steps = []
    mask = n // 2
    while mask > 0:
        nxt = v.copy()
        for lane in range(n):
            nxt[lane] = v[lane] + v[lane ^ mask]
        v = nxt
        steps.append((mask, v.tolist()))
        mask //= 2
    return steps

vals8 = [3, 1, 4, 1, 5, 9, 2, 6]
print("8-lane shfl_down:")
for off, state in shfl_down_trace(vals8):
    print(f"  offset={off}: {state}")

print("8-lane shfl_xor:")
for mask, state in shfl_xor_trace(vals8):
    print(f"  mask={mask}: {state}")

rng = np.random.default_rng(0)
vals32 = rng.integers(1, 20, size=32)
d32 = shfl_down_trace(vals32)
x32 = shfl_xor_trace(vals32)
print(f"32-lane warp sum={int(vals32.sum())}: down_steps={len(d32)}, lane0={d32[-1][1][0]}, xor_all_match={all(z == int(vals32.sum()) for z in x32[-1][1])}")

def block_counts(block_size, warp_size=32):
    tree_w = block_size
    tree_r = 0
    tree_bar = 1
    s = block_size // 2
    while s > 0:
        tree_r += 2 * s
        tree_w += s
        tree_bar += 1
        s //= 2
    tree_r += 1  # thread 0 reads buf[0]
    warps = block_size // warp_size
    shfl_r, shfl_w, shfl_bar = warps, warps, 1
    return (tree_r, tree_w, tree_r + tree_w, tree_bar), (shfl_r, shfl_w, shfl_r + shfl_w, shfl_bar)

print("Block reduction counts:")
for b in [256, 512, 1024]:
    tr, sh = block_counts(b)
    ratio = tr[2] / sh[2]
    print(f"  B={b:4d}: tree(r={tr[0]}, w={tr[1]}, tot={tr[2]}, bar={tr[3]}) | shfl(r={sh[0]}, w={sh[1]}, tot={sh[2]}, bar={sh[3]}) | ratio={round(ratio, 1)}x")
```

## Where this shows up in LLMs

Every transformer layer runs reductions inside RMSNorm, LayerNorm and softmax. Fused normalisation kernels keep one token row across a warp or block, compute the sum of squares with `__shfl_xor_sync` so every lane immediately receives the variance, and normalise in place without writing intermediate sums to shared memory. Attention kernels such as FlashAttention use the same warp shuffles to merge running row maxima and exponential sums across lanes.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "How many shuffle steps does a 32-lane warp need to sum 32 values with __shfl_down_sync?",
      "options": ["3 steps", "5 steps", "16 steps", "32 steps"],
      "answer": 1,
      "explain": "Halving the offset (16, 8, 4, 2, 1) takes log2(32) = 5 steps. 3 steps only reduces 8 lanes."
    },
    {
      "q": "What is the key difference between reducing with __shfl_down_sync versus __shfl_xor_sync?",
      "options": ["shfl_xor skips additions", "shfl_xor works across multiple blocks", "shfl_down uses shared memory while shfl_xor uses HBM", "shfl_down puts the final sum in lane 0, while shfl_xor puts it in every lane"],
      "answer": 3,
      "explain": "Both take 5 steps inside a 32-lane warp using registers only. The butterfly XOR pattern exchanges symmetrically so every lane ends up with the full reduction."
    },
    {
      "q": "In the 8-lane worked example [3, 1, 4, 1, 5, 9, 2, 6], what are lanes 0 to 7 after step 1 (mask = 4) of shfl_xor?",
      "options": ["8, 10, 6, 7, 8, 10, 6, 7", "8, 10, 6, 7, 5, 9, 2, 6", "14, 17, 14, 17, 14, 17, 14, 17", "31, 31, 31, 31, 31, 31, 31, 31"],
      "answer": 0,
      "explain": "With mask 4, lane 0 swaps with 4 (3+5=8), 1 with 5 (1+9=10), 2 with 6 (4+2=6), and 3 with 7 (1+6=7). Both halves receive the same sums, whereas 8, 10, 6, 7, 5, 9, 2, 6 is shfl_down."
    },
    {
      "q": "In the 256-thread simulated reduction, how many __syncthreads() barriers does the warp-shuffle kernel need?",
      "options": ["9 barriers", "5 barriers", "1 barrier", "0 barriers"],
      "answer": 2,
      "explain": "Each of the 8 warps reduces in registers with no barriers, writes its partial sum to shared memory, and synchronises once before warp 0 combines the 8 partials. 9 barriers is the classic shared-memory tree."
    }
  ]
}
```
