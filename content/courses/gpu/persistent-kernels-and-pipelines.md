---
title: "Persistent kernels and pipelines"
summary: "Software pipelining hides memory latency behind compute using ring buffers in shared memory, while persistent kernels reuse active thread blocks across tiles to cut tail waste."
---

A tiled matrix multiplication spends its time alternating between loading the next tile from global memory and multiplying the current tile on tensor cores. Run those two steps back to back and the tensor cores sit idle during every load. Launch one short-lived thread block per output tile and half the GPU sits idle during the final wave. Software pipelining and persistent kernels close both gaps.

Drag or click left and right in the sketch below to change the number of shared-memory pipeline stages $s$ from 1 to 4. Cobalt bars show compute intervals for six $K$ steps, and signal bars show asynchronous loads. Watch the empty gaps between compute bars shrink from 500 stall cycles at $s = 1$ to zero at $s = 3$, and notice that $s = 4$ adds no extra speed.

```p5
// @title Ring-buffer pipeline timeline across 6 K steps
// @height 340
// @caption Drag or click left and right to change stages s from 1 to 4.
function sketch(p, size) {
  var stages = 2;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateS() {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      stages = p.constrain(Math.floor(p.map(p.mouseX, 20, p.width - 20, 1, 5)), 1, 4);
    }
  }
  p.mousePressed = updateS;
  p.mouseDragged = updateS;
  function sim(nK, lat, issue, comp, s) {
    var ls = [], le = [], cs = [], ce = [];
    for (var k = 0; k < nK; k++) {
      var slotFree = k < s ? 0 : ce[k - s];
      var issueFree = k === 0 ? 0 : ls[k - 1] + issue;
      var prevDone = k === 0 ? 0 : ce[k - 1];
      ls[k] = s === 1 ? Math.max(slotFree, issueFree, prevDone) : Math.max(slotFree, issueFree);
      le[k] = ls[k] + lat;
      cs[k] = Math.max(prevDone, le[k]);
      ce[k] = cs[k] + comp;
    }
    return { ls: ls, le: le, cs: cs, ce: ce, total: ce[nK - 1] };
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var nK = 6, maxT = 920;
    var r = sim(nK, 100, 40, 50, stages);
    var L = 74, R = p.width - 20;
    function X(t) { return L + (t / maxT) * (R - L); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var t = 0; t <= 900; t += 150) {
      p.line(X(t), 48, X(t), p.height - 54);
      p.noStroke();
      p.fill(110, 118, 129);
      p.textSize(13);
      p.textAlign(p.CENTER, p.TOP);
      p.text(t, X(t), p.height - 46);
      p.stroke(20, 24, 31, 30);
    }
    var rowH = 30, y0 = 56;
    for (var k = 0; k < nK; k++) {
      var y = y0 + k * rowH;
      p.noStroke();
      p.fill(110, 118, 129);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text("step " + k, L - 10, y + 11);
      p.fill(255, 79, 31);
      p.rect(X(r.ls[k]), y + 2, X(r.le[k]) - X(r.ls[k]), 9, 2);
      p.fill(36, 70, 216);
      p.rect(X(r.cs[k]), y + 13, X(r.ce[k]) - X(r.cs[k]), 9, 2);
    }
    p.stroke(20, 24, 31);
    p.line(X(r.total), 48, X(r.total), p.height - 54);
    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("stages s = " + stages + "   |   total = " + r.total + " cycles   |   smem = " + (stages * 16) + " KB   |   speedup = " + (900 / r.total).toFixed(2) + "x", 16, 14);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    p.text("cycles (orange: async load 100 cyc   |   blue: compute 50 cyc)", (L + R) / 2, p.height - 24);
  };
}
```

## Software pipelining and ring buffers

In a synchronous kernel ($s = 1$), the block loads tile $k$, waits for it to arrive in shared memory, computes on it, and only then requests tile $k + 1$. Modern GPUs support asynchronous copies (such as `cp.async` or hardware tensor memory accelerators) that stream bytes straight from global memory into shared memory without stalling the compute warps.

Software pipelining allocates an $s$-stage ring buffer in shared memory. Slot `k % s` holds tile $k$. The prologue fills the first $s - 1$ slots up front; then the mainloop overlaps issuing the load for a future tile with computing on the ready tile. Backpressure still applies: slot `k % s` cannot start loading the next tile until compute on tile $k - s$ finishes reading it:

$$t_{\text{load\_start}}(k) = \max\big(t_{\text{comp\_end}}(k - s),\; t_{\text{load\_start}}(k - 1) + t_{\text{issue}}\big)$$

$$t_{\text{comp\_start}}(k) = \max\big(t_{\text{comp\_end}}(k - 1),\; t_{\text{load\_start}}(k) + t_{\text{lat}}\big)$$

Here $t_{\text{issue}}$ is the gap between launching consecutive async copies, $t_{\text{lat}}$ is the full memory latency for one load, and $s$ is the number of ring-buffer stages (with $t_{\text{comp\_end}}(k - s) = 0$ when $k < s$).

More stages hide longer latency, but they are not free. Each stage consumes shared memory, so pushing $s$ too high lowers occupancy (fewer concurrent blocks per SM) or exceeds the per-block shared-memory limit.

## Persistent kernels and tail waves

Even a well-pipelined kernel suffers from **wave quantization**. If a GPU has 8 streaming multiprocessors (SMs) and a problem has 12 equal-cost output tiles, wave 1 keeps all 8 SMs busy while wave 2 leaves 4 SMs idle. Average utilization drops to $12 / 16 = 75\%$.

A **persistent kernel** changes the launch model. Instead of launching one block per tile, you launch just enough blocks to fill the GPU once (typically one block per SM). Each block stays resident in a loop, fetching the next tile index from either a static strided schedule or a dynamic atomic counter:

- It skips repeated block startup and shared-memory setup.
- It can overlap the epilogue store of tile $t$ with the prologue load of tile $t + 1$.
- For uneven work such as causal attention, a dynamic queue (or scheduling the longest rows first) balances SM finish times much better than static slicing.

## The worked example

Take an illustrative 6-step $K$ loop with load latency $t_{\text{lat}} = 100$ cycles, issue interval $t_{\text{issue}} = 40$ cycles, compute time $50$ cycles per step, and $16\text{ KB}$ of shared memory per stage:

| Stages ($s$) | Total cycles | Speedup vs $s=1$ | Inter-step stall cycles | Shared memory |
|---|---|---|---|---|
| 1 (synchronous) | 900 | 1.00x | 500 | 16 KB |
| 2 (double buffer) | 500 | 1.80x | 100 | 32 KB |
| 3 (triple buffer) | 400 | 2.25x | 0 | 48 KB |
| 4 (quad buffer) | 400 | 2.25x | 0 | 64 KB |

At $s = 2$, double buffering cuts the runtime nearly in half, yet steps 2 and 4 each wait 50 cycles because the slot cannot start reloading until the step two positions earlier finishes computing (for step 2, compute 0 ends at cycle 150, load finishes at 250, while compute 1 ended at 200). Adding a third stage hides that gap completely and hits the compute floor of 400 cycles ($100 + 6 \times 50$). Adding a fourth stage burns an extra 16 KB of shared memory for zero speedup.

For persistent scheduling, look at two illustrative cases:

- **Tail effect:** 12 equal tiles on 8 SMs take 2 full waves even though ideal work is $12 / 8 = 1.5$ waves, leaving average SM utilization at 75.0%.
- **Causal attention imbalance:** 8 row tiles with cost $1, 2, \dots, 8$ (because row $r$ attends to $r + 1$ key blocks) split statically across 4 SMs as pairs give loads `[3, 7, 11, 15]` (makespan 15). Dynamic scheduling taking the longest rows first yields `[9, 9, 9, 9]` (makespan 9).

## Code

The Python block reproduces the discrete-event pipeline simulation, the tail-wave utilization, and the causal load-balancing comparison:

```python
import math

def sim_pipeline(n_k, load_lat, load_issue, compute, stages):
    load_start = [0] * n_k
    load_end = [0] * n_k
    comp_start = [0] * n_k
    comp_end = [0] * n_k
    for k in range(n_k):
        slot_free = 0 if k < stages else comp_end[k - stages]
        issue_free = 0 if k == 0 else load_start[k - 1] + load_issue
        if stages == 1:
            prev_done = 0 if k == 0 else comp_end[k - 1]
            load_start[k] = max(slot_free, issue_free, prev_done)
        else:
            load_start[k] = max(slot_free, issue_free)
        load_end[k] = load_start[k] + load_lat
        prev_comp = 0 if k == 0 else comp_end[k - 1]
        comp_start[k] = max(prev_comp, load_end[k])
        comp_end[k] = comp_start[k] + compute
    return comp_end[-1], load_end, comp_start, comp_end

n_k, load_lat, load_issue, compute, tile_kb = 6, 100, 40, 50, 16
base = None
for s in (1, 2, 3, 4):
    total, le, cs, ce = sim_pipeline(n_k, load_lat, load_issue, compute, s)
    if s == 1:
        base = total
    stall = sum(cs[k] - (0 if k == 0 else ce[k - 1]) for k in range(1, n_k))
    print(f"stages={s}: total={total} cycles, speedup={round(base / total, 3)}x, inter_step_stall={stall}, smem={s * tile_kb} KB")

sms, tiles = 8, 12
waves = math.ceil(tiles / sms)
print(f"tail effect ({tiles} tiles on {sms} SMs): waves={waves}, ideal={tiles / sms}, avg_util={round(tiles / (sms * waves) * 100, 1)}%")

costs = [r + 1 for r in range(8)]
static_loads = [costs[2 * i] + costs[2 * i + 1] for i in range(4)]
sm_loads = [0] * 4
for c in sorted(costs, reverse=True):
    idx = sm_loads.index(min(sm_loads))
    sm_loads[idx] += c
print("causal static loads:", static_loads, "makespan:", max(static_loads))
print("causal dynamic LPT loads:", sm_loads, "makespan:", max(sm_loads))
```

## Where this shows up in LLMs

Fast matmul kernels in CUTLASS and Triton rely on multi-stage pipelines (`num_stages` in Triton) to hide HBM latency during transformer linear layers. Modern FlashAttention implementations and persistent GEMMs launch one block per SM and overlap the epilogue of one output tile with the async prologue load of the next, while reordering causal tiles from longest to shortest to avoid straggler SMs at the end of an attention layer.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In a ring-buffer pipeline with s stages, what prevents slot (k % s) from loading the next tile immediately?",
      "options": [
        "The compute stage for tile (k - s) must finish reading that slot first",
        "All previous output tiles must be written to disk",
        "The host CPU must relaunch the kernel grid",
        "Warp 0 must finish the epilogue for the entire matrix"
      ],
      "answer": 0,
      "explain": "Reusing a shared-memory slot before compute finishes consuming the older tile would corrupt the math. Waiting for tile (k - s) keeps the ring buffer safe."
    },
    {
      "q": "In the worked example (n_k=6, load_lat=100, issue=40, compute=50), why does s = 4 give the same 400 cycles as s = 3?",
      "options": [
        "The fourth stage runs on a separate GPU",
        "Three stages already eliminate all inter-step stall cycles, so the kernel is compute-bound at 400 cycles",
        "Four stages disable asynchronous copies",
        "Shared memory automatically shrinks the tile size"
      ],
      "answer": 1,
      "explain": "At s = 3, inter-step stall drops to 0 cycles and runtime reaches 100 + 6 * 50 = 400 cycles. Adding a fourth stage only consumes an extra 16 KB of shared memory."
    },
    {
      "q": "In the causal attention example with 8 row tiles on 4 SMs, what happens when work is scheduled dynamically from longest row to shortest?",
      "options": [
        "Makespan increases from 15 to 20",
        "SM loads become [3, 7, 11, 15]",
        "One SM takes every row tile",
        "Makespan drops from 15 to 9 because every SM receives load 9"
      ],
      "answer": 3,
      "explain": "Static pairing clusters the expensive rows on SM 3 (load 15), leaving SM 0 finished at 3. Pairing longest with shortest balances every SM at load 9."
    },
    {
      "q": "What is the main risk of increasing the number of pipeline stages too far?",
      "options": [
        "It increases floating-point rounding error",
        "It forces row-major output ordering",
        "It consumes more shared memory per block, reducing occupancy or failing to fit",
        "It slows down host-to-device PCIe transfers"
      ],
      "answer": 2,
      "explain": "Each stage duplicates the tile buffers in shared memory. Higher shared-memory usage limits how many thread blocks can reside on an SM at once."
    }
  ]
}
```
