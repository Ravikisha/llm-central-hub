---
title: "CUDA graph capture in serving"
summary: "Capturing a decode step as a single GPU graph eliminates per-kernel CPU launch overhead, trading memory and static batch buckets for lower step latency."
---

A single transformer decode step runs dozens of small GPU kernels per layer: RMSNorm, linear projections, positional encoding, attention, residuals, and activations. Across 32 or more layers, that adds up to hundreds of tiny launches per generated token. When batches are small, the GPU finishes each kernel faster than the CPU can launch the next one, leaving the chip sitting idle between calls.

Drag left and right below to change the **GPU execution time per kernel** while keeping 800 kernels and a 6 microsecond CPU launch cost fixed. On the left (small-batch decode), **eager execution** (orange) is stalled by the CPU while the **captured graph** (blue) runs much faster. On the right (large compute-bound batches), the gap disappears.

```p5
// @title Launch-bound vs GPU-bound decode steps
// @height 340
// @caption Drag left and right to adjust GPU time per kernel from 1 to 16 microseconds.
function sketch(p, size) {
  var tGpu = 4.0;
  var K = 800;
  var tCpu = 6.0;
  var tGraph = 30.0;
  var left = 52;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateGpu() {
    var f = p.constrain((p.mouseX - left) / (p.width - 2 * left), 0, 1);
    tGpu = 1.0 + f * 15.0;
  }
  p.mousePressed = updateGpu;
  p.mouseDragged = updateGpu;
  p.draw = function () {
    p.background(250, 250, 251);
    var barW = p.width - 2 * left;
    var eagerUs = Math.max(K * tCpu + tGpu, tCpu + K * tGpu);
    var graphUs = tGraph + K * tGpu;
    var maxMs = 14.0;
    var eagerMs = eagerUs / 1000.0;
    var graphMs = graphUs / 1000.0;
    var speedup = eagerUs / graphUs;

    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    var regime = tGpu < tCpu ? "launch-bound (CPU stalls GPU)" : "GPU-bound (CPU keeps up)";
    p.text("Kernel GPU time: " + tGpu.toFixed(1) + " us   |   Regime: " + regime, left, 32);

    p.text("Eager execution (800 launches): " + eagerMs.toFixed(2) + " ms", left, 86);
    p.fill(20, 24, 31, 30);
    p.rect(left, 98, barW, 28);
    p.fill(255, 79, 31);
    p.rect(left, 98, barW * Math.min(eagerMs / maxMs, 1), 28);

    p.fill(20, 24, 31);
    p.text("Captured CUDA graph (1 launch): " + graphMs.toFixed(2) + " ms", left, 166);
    p.fill(20, 24, 31, 30);
    p.rect(left, 178, barW, 28);
    p.fill(36, 70, 216);
    p.rect(left, 178, barW * Math.min(graphMs / maxMs, 1), 28);

    p.fill(14, 140, 122);
    p.text("Speedup from graph capture: " + speedup.toFixed(2) + "x", left, 242);

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(4);
    p.line(left, p.height - 42, left + barW, p.height - 42);
    var knobX = left + ((tGpu - 1.0) / 15.0) * barW;
    p.noStroke();
    p.fill(36, 70, 216);
    p.circle(knobX, p.height - 42, 14);
    p.fill(110, 118, 129);
    p.text("Drag to grow batch size (longer GPU kernels)", left, p.height - 16);
  };
}
```

## Eager execution versus graph replay

In **eager execution**, the host runtime submits each kernel one at a time. Each submission pays Python or framework dispatch cost, driver translation, and queue submission. Even when CPU launches overlap with earlier kernels already running on the GPU, a fast kernel finishes before the CPU hands over the next one.

**CUDA graph capture** runs a decode step once during server warmup inside a capture context. Instead of launching kernels immediately, the runtime records the full dependency graph: every kernel, its grid dimensions, and the exact GPU memory pointers it reads and writes. At serving time, the CPU triggers the entire step with a **single graph launch**, and the GPU chains the kernels together directly on the device.

## Static shapes and batch-size buckets

Replaying a graph removes flexibility. Because recorded kernels hold fixed shapes and fixed memory addresses, serving engines obey three constraints:

- **Fixed buffers.** Inputs and attention metadata (sequence lengths, KV block tables, output slots) are copied into pre-allocated device buffers before each replay.
- **Batch-size buckets.** Dynamic batch sizes cannot map one-to-one to arbitrary graphs. Servers capture a fixed ladder of buckets (for example, 1, 2, 4, 8, 16, 32, 64) and pad any actual batch up to the next bucket, wasting compute on dummy rows.
- **Startup and memory overhead.** Each captured graph consumes extra device memory for intermediate buffers and adds seconds to engine startup. Variable-length prefills typically run eagerly or use piecewise capture (recording dense linear layers as graphs around dynamic attention kernels).

## The formulas

Under a simplified single-stream model with $K$ identical kernels, each taking CPU launch time $t_{\text{cpu}}$ and GPU execution time $t_{\text{gpu}}$, the CPU finishes submitting kernel $K$ at $K t_{\text{cpu}}$, while the GPU starts kernel 1 at $t_{\text{cpu}}$ and performs $K t_{\text{gpu}}$ of work. Total eager step time is:

$$
T_{\text{eager}} = \max\!\left(K \cdot t_{\text{cpu}} + t_{\text{gpu}},\; t_{\text{cpu}} + K \cdot t_{\text{gpu}}\right)
$$

When $t_{\text{cpu}} > t_{\text{gpu}}$, the step is **launch-bound**. When $t_{\text{gpu}} > t_{\text{cpu}}$, the step is **GPU-bound**.

With a captured graph launched in one CPU call of cost $t_{\text{graph}}$ (and ideal zero inter-kernel gap), total step time becomes:

$$
T_{\text{graph}} = t_{\text{graph}} + K \cdot t_{\text{gpu}}
$$

Here $t_{\text{graph}}$ is a single fixed overhead per step, regardless of $K$.

When an actual batch of size $B_{\text{actual}}$ is padded up to bucket $B_{\text{bucket}}$, the **padding waste fraction** is:

$$
f_{\text{pad}} = \frac{B_{\text{bucket}} - B_{\text{actual}}}{B_{\text{bucket}}}
$$

## The worked example

Use illustrative timings for a 32-layer decode step with $K = 800$ kernels (25 small kernels per layer), CPU launch time $t_{\text{cpu}} = 6\text{ }\mu\text{s}$ per kernel, and single graph launch cost $t_{\text{graph}} = 30\text{ }\mu\text{s}$.

**Case 1: launch-bound (small batch, $t_{\text{gpu}} = 4\text{ }\mu\text{s}$).**
- Eager: $800 \times 6 + 4 = 4804\text{ }\mu\text{s}$ (**4.804 ms**). Total GPU work is only $3200\text{ }\mu\text{s}$, so the GPU sits idle for **1.604 ms** (**33.4%** of the step).
- Graph: $30 + 800 \times 4 = 3230\text{ }\mu\text{s}$ (**3.230 ms**).
- Speedup: $4804 / 3230 =$ **1.487x**.

**Case 2: GPU-bound (larger batch, $t_{\text{gpu}} = 12\text{ }\mu\text{s}$).**
- Eager: $6 + 800 \times 12 = 9606\text{ }\mu\text{s}$ (**9.606 ms**). GPU idle time is just **0.006 ms** (**0.1%**).
- Graph: $30 + 800 \times 12 = 9630\text{ }\mu\text{s}$ (**9.630 ms**).
- Speedup: **0.998x** (essentially no change; in practice real kernels vary in length, so a few short ops inside a mostly GPU-bound step can still gain slightly).

**Bucket padding waste.** With power-of-two buckets `[1, 2, 4, 8, 16, 32, 64]`:

| Actual batch | Bucket used | Dummy slots | Padding waste |
|---|---|---|---|
| 5 | 8 | 3 | 37.5% |
| 9 | 16 | 7 | 43.8% |
| 16 | 16 | 0 | 0.0% |
| 17 | 32 | 15 | 46.9% |
| 25 | 32 | 7 | 21.9% |

An actual batch of 17 wastes nearly half its slots on dummy tokens. Adding intermediate buckets (such as multiples of 8) cuts padding waste while increasing the number of graphs stored in memory.

## Code

This discrete-event simulation verifies the closed-form eager timeline, the graph speedup, and the bucket padding table.

```python
def eager_sim(K, t_cpu_us, t_gpu_us):
    cpu_free = 0.0
    gpu_free = 0.0
    gpu_idle = 0.0
    for _ in range(K):
        launch_done = cpu_free + t_cpu_us
        cpu_free = launch_done
        start = max(launch_done, gpu_free)
        if start > gpu_free:
            gpu_idle += start - gpu_free
        gpu_free = start + t_gpu_us
    return gpu_free, gpu_idle

K, t_cpu, t_graph = 800, 6.0, 30.0
for label, t_gpu in [("launch-bound", 4.0), ("GPU-bound", 12.0)]:
    e_total, e_idle = eager_sim(K, t_cpu, t_gpu)
    formula = max(K * t_cpu + t_gpu, t_cpu + K * t_gpu)
    assert abs(e_total - formula) < 1e-9
    g_total = t_graph + K * t_gpu
    print(f"{label} (t_gpu={t_gpu} us):")
    print(f"  eager={round(e_total / 1000, 3)} ms, idle={round(e_idle / 1000, 3)} ms ({round(e_idle / e_total * 100, 1)}%)")
    print(f"  graph={round(g_total / 1000, 3)} ms, speedup={round(e_total / g_total, 3)}x")

buckets = [1, 2, 4, 8, 16, 32, 64]
for b_actual in (5, 9, 16, 17, 25):
    bucket = next(b for b in buckets if b >= b_actual)
    print(f"  actual={b_actual} -> bucket={bucket}, dummy={bucket - b_actual}, waste={round((bucket - b_actual) / bucket * 100, 1)}%")
```

## Where this shows up in LLMs

Most modern serving engines capture CUDA graphs by default for decode steps because interactive traffic often runs at small-to-medium batches with tight inter-token latency targets. Combining graph capture with fused kernels (fewer $K$) and low-overhead schedulers shrinks step times further. When mixed chunked-prefill steps run alongside decode, engines often fall back to eager execution for large dynamic chunks or capture piecewise graphs around the variable-length attention op.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "When does CUDA graph capture deliver the largest speedup over eager execution?",
      "options": [
        "When total CPU launch time exceeds GPU kernel execution time (small-batch decode)",
        "When a single huge matrix multiplication fills the entire step",
        "When the model weights are stored on disk",
        "When sequence lengths change randomly on every graph replay"
      ],
      "answer": 0,
      "explain": "Graphs eliminate per-kernel CPU dispatch gaps. Those gaps hurt most when kernels are short and numerous (launch-bound small-batch decode), not when a large kernel keeps the GPU busy."
    },
    {
      "q": "In the worked example (K = 800, t_cpu = 6 us, t_gpu = 4 us, t_graph = 30 us), what is the eager GPU idle percentage?",
      "options": ["0.1%", "15.0%", "33.4%", "48.7%"],
      "answer": 2,
      "explain": "Eager finishes in 4804 us while actual GPU work is 3200 us, leaving 1604 us idle (1604 / 4804 = 33.4%). 0.1% is the GPU-bound case at t_gpu = 12 us."
    },
    {
      "q": "Why must inference servers use fixed batch-size buckets (such as 8, 16, 32) with CUDA graphs?",
      "options": [
        "GPU hardware cannot multiply odd-numbered matrices",
        "Captured graphs record fixed tensor shapes and memory pointers",
        "Softmax only converges on powers of two",
        "Tokenizers always emit tokens in groups of eight"
      ],
      "answer": 1,
      "explain": "A captured graph locks in kernel arguments, shapes, and buffer addresses, so the server pads an arbitrary batch up to the next pre-captured bucket."
    },
    {
      "q": "Using power-of-two buckets [1, 2, 4, 8, 16, 32, 64], what is the padding waste for an actual batch of 17 requests?",
      "options": ["15.0%", "21.9%", "37.5%", "46.9%"],
      "answer": 3,
      "explain": "A batch of 17 pads up to bucket 32, creating 15 dummy slots. Padding waste is 15 / 32 = 46.9%."
    }
  ]
}
```
