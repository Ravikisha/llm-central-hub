---
title: "CUDA graphs and launch overhead"
summary: "Launching many tiny GPU kernels wastes time on CPU submission; CUDA graphs record the sequence once and replay it with a single launch."
---

Every time your program calls a GPU kernel, the CPU has to pack arguments, check state, and submit a command to the driver before the GPU can start running. For large kernels that take milliseconds, that small CPU cost disappears behind GPU work. For sequences of tiny kernels that finish in a couple of microseconds, the GPU spends most of its time sitting idle waiting for the next launch.

Drag left and right in the sketch below to change the GPU kernel duration $t_{\text{kern}}$ (from $1\,\mu\text{s}$ to $20\,\mu\text{s}$). Both timelines run 12 kernels using illustrative CPU launch overhead $t_{\text{launch}} = 8\,\mu\text{s}$ and graph replay launch cost $t_{\text{graph}} = 10\,\mu\text{s}$. Watch the orange idle gaps in the eager row shrink as kernels get longer, and notice how CUDA graph replay packs all 12 kernels back to back.

```p5
// @title Eager kernel launches vs CUDA graph replay
// @height 290
// @caption Drag left and right to change kernel duration and watch the idle gaps appear or vanish.
function sketch(p, size) {
  var tKern = 2.0; // microseconds per kernel
  var tLaunch = 8.0; // illustrative CPU launch cost per eager kernel
  var tGraph = 10.0; // illustrative single graph replay launch cost
  var nK = 12;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      tKern = p.constrain(p.map(p.mouseX, 20, p.width - 20, 1, 20), 1, 20);
    }
  };

  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      tKern = p.constrain(p.map(p.mouseX, 20, p.width - 20, 1, 20), 1, 20);
    }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 24, R = p.width - 24;
    var eagerTotal = tLaunch + (nK - 1) * Math.max(tLaunch, tKern) + tKern;
    var graphTotal = tGraph + nK * tKern;
    var maxT = Math.max(eagerTotal, graphTotal) * 1.05;
    function X(t) { return L + (t / maxT) * (R - L); }

    p.textSize(13);
    p.noStroke();
    p.textAlign(p.LEFT, p.BOTTOM);
    p.fill(20, 24, 31);
    p.text("t_kern = " + tKern.toFixed(1) + " us   |   t_launch = 8.0 us   |   12 kernels", L, 28);

    // Eager row
    var yE = 76, h = 40;
    p.fill(20, 24, 31);
    p.text("Eager launches: " + eagerTotal.toFixed(1) + " us  (speedup " + (eagerTotal / graphTotal).toFixed(2) + "x)", L, yE - 6);
    var cpuDone = 0, gpuDone = 0;
    for (var i = 0; i < nK; i++) {
      cpuDone += tLaunch;
      var start = Math.max(cpuDone, gpuDone);
      if (start > gpuDone) {
        // idle gap
        p.fill(255, 79, 31);
        p.rect(X(gpuDone), yE + 6, Math.max(1, X(start) - X(gpuDone)), h - 12);
      }
      p.fill(36, 70, 216);
      p.rect(X(start), yE, Math.max(1.5, X(start + tKern) - X(start) - 0.5), h);
      gpuDone = start + tKern;
    }

    // Graph replay row
    var yG = 166;
    p.fill(20, 24, 31);
    p.text("CUDA graph replay: " + graphTotal.toFixed(1) + " us", L, yG - 6);
    // single launch overhead block
    p.fill(255, 79, 31);
    p.rect(X(0), yG + 6, Math.max(1, X(tGraph) - X(0)), h - 12);
    for (var j = 0; j < nK; j++) {
      var gs = tGraph + j * tKern;
      p.fill(14, 140, 122);
      p.rect(X(gs), yG, Math.max(1.5, X(gs + tKern) - X(gs) - 0.5), h);
    }

    // Scale bar & legend
    p.stroke(20, 24, 31, 30);
    p.line(L, 224, R, 224);
    p.noStroke();
    p.fill(255, 79, 31); p.rect(L, 240, 12, 12);
    p.fill(110, 118, 129); p.textAlign(p.LEFT, p.CENTER);
    p.text("CPU wait / idle gap", L + 18, 246);
    p.fill(36, 70, 216); p.rect(L + 165, 240, 12, 12);
    p.fill(110, 118, 129);
    p.text("Eager kernel", L + 183, 246);
    p.fill(14, 140, 122); p.rect(L + 290, 240, 12, 12);
    p.fill(110, 118, 129);
    p.text("Graph kernel", L + 308, 246);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text("0 to " + maxT.toFixed(0) + " us", R, 246);
  };
}
```

## Launch-bound workloads

A GPU stream runs kernels in order, while the CPU enqueues them asynchronously. In the eager row of the sketch, two clocks race each other: how fast the CPU can submit each kernel ($t_{\text{launch}}$) and how long the GPU spends running it ($t_{\text{kern}}$).

When $t_{\text{kern}} \ge t_{\text{launch}}$, the CPU stays ahead of the GPU. Each new kernel is already waiting in the queue before the previous one finishes, so the workload is **GPU-bound** and launch overhead is hidden.

When $t_{\text{launch}} > t_{\text{kern}}$, the GPU finishes early and waits for the CPU. Idle orange bubbles open between every pair of kernels, and the workload is **launch-bound**. Faster GPU hardware makes this worse if kernels shrink while CPU submission time stays the same.

## How a CUDA graph works

A **CUDA graph** separates defining the work from launching it. It captures a sequence of kernels, memory copies, and their ordering rules as a directed acyclic graph (DAG). There are three phases:

1. **Capture (or build).** Run the sequence once on a stream while stream capture is active, or add nodes and edges explicitly. No real work has to wait for replay timing yet; CUDA records every kernel, its arguments, its grid size, and its buffer pointers.
2. **Instantiate.** Convert the recorded graph into an executable handle so the driver can validate dependencies and prepare launch structures ahead of time.
3. **Replay.** Submit the entire graph with a single launch call. The CPU pays one launch cost instead of $N$ separate ones.

Because pointers and shapes are baked into the recorded graph, a captured graph is **static**. Data-dependent Python branches that inspect a GPU value on the CPU cannot live inside a single graph, and dynamic memory allocations inside a captured region are avoided in favour of pre-allocated buffers reused across replays.

## The cost formula

For $N$ sequential kernels on one stream, ignoring small hardware transition delays between kernels, the eager wall time is:

$$T_{\text{eager}} = t_{\text{launch}} + (N - 1)\max(t_{\text{launch}}, t_{\text{kern}}) + t_{\text{kern}}$$

Here $N$ is the number of kernels, $t_{\text{launch}}$ is the CPU time to submit one eager kernel, and $t_{\text{kern}}$ is the GPU run time per kernel. The first kernel finishes its launch at $t_{\text{launch}}$, the next $N - 1$ steps advance at the slower of the CPU or GPU rate, and the final kernel needs $t_{\text{kern}}$ to complete.

A graph replay pays one submission cost $t_{\text{graph}}$ and then runs all $N$ kernels back to back:

$$T_{\text{graph}} = t_{\text{graph}} + N \cdot t_{\text{kern}}$$

On real GPUs, graph nodes still incur a tiny internal device-side transition delay between kernels, so $T_{\text{graph}}$ is a slight lower bound.

## The worked example

Consider a small decode step with $N = 200$ kernels. Use illustrative timings: $t_{\text{launch}} = 8.0\,\mu\text{s}$ per eager launch and $t_{\text{graph}} = 10.0\,\mu\text{s}$ for one graph replay launch.

| Case | $t_{\text{kern}}$ | Eager time | Graph replay | Eager GPU util | Speedup |
|---|---|---|---|---|---|
| Tiny (launch-bound) | 2.0 us | 1,602.0 us | 410.0 us | 25.0% | 3.91x |
| Crossover | 8.0 us | 1,608.0 us | 1,610.0 us | 99.5% | 1.00x |
| Large (GPU-bound) | 50.0 us | 10,008.0 us | 10,010.0 us | 99.9% | 1.00x |

In the tiny case, total GPU work is $200 \times 2.0 = 400.0\,\mu\text{s}$. Eager execution stretches that to $8.0 + 199 \times 8.0 + 2.0 = 1{,}602.0\,\mu\text{s}$, so the GPU is busy only $25.0\%$ of the time. Graph replay finishes in $10.0 + 400.0 = 410.0\,\mu\text{s}$ ($97.6\%$ GPU utilisation), a $3.91\times$ speedup saving $1{,}192.0\,\mu\text{s}$ per step. Even an illustrative $500\,\mu\text{s}$ one-time capture and instantiate cost pays itself back after a single replay.

At the crossover ($8.0\,\mu\text{s}$) and in the large case ($50.0\,\mu\text{s}$), the CPU already stays ahead of the GPU during eager launches. Graph replay offers no speedup here and is $2.0\,\mu\text{s}$ slower in this model because $t_{\text{graph}}$ is $2.0\,\mu\text{s}$ higher than $t_{\text{launch}}$.

## Code

This script checks the closed-form equations against a step-by-step CPU/GPU event simulation for all three cases.

```python
import math

def eager_formula(N, t_launch, t_kern):
    return t_launch + (N - 1) * max(t_launch, t_kern) + t_kern

def graph_formula(N, t_graph, t_kern):
    return t_graph + N * t_kern

def simulate_eager(N, t_launch, t_kern):
    cpu_done = 0.0
    gpu_done = 0.0
    for _ in range(N):
        cpu_done += t_launch              # CPU finishes submitting this kernel
        start = max(cpu_done, gpu_done)   # GPU starts once submitted and free
        gpu_done = start + t_kern
    return gpu_done

N = 200
t_launch = 8.0        # us per eager launch (illustrative)
t_graph = 10.0        # us per graph replay (illustrative)
capture_cost = 500.0  # us one-time capture + instantiate (illustrative)

for label, t_kern in [("tiny", 2.0), ("crossover", 8.0), ("large", 50.0)]:
    t_e = eager_formula(N, t_launch, t_kern)
    t_sim = simulate_eager(N, t_launch, t_kern)
    t_g = graph_formula(N, t_graph, t_kern)
    gpu_work = N * t_kern
    print(f"=== {label}: t_kern={t_kern:.1f} us ===")
    print(f"  eager formula: {t_e:.1f} us, sim: {t_sim:.1f} us, match: {t_e == t_sim}")
    print(f"  graph replay:  {t_g:.1f} us, speedup: {t_e/t_g:.2f}x")
    print(f"  util eager: {gpu_work/t_e*100:.1f}%, util graph: {gpu_work/t_g*100:.1f}%")
    saved = t_e - t_g
    if saved > 0:
        print(f"  saved/replay: {saved:.1f} us, break-even: {math.ceil(capture_cost/saved)} replay")
    else:
        print(f"  saved/replay: {saved:.1f} us (no speedup)")
```

## Where this shows up in LLMs

Autoregressive LLM decoding at small batch sizes generates one token at a time, launching dozens of tiny normalisation, projection, attention, and residual kernels per layer with very little arithmetic in each. Inference engines commonly capture CUDA graphs for a small set of batch-size buckets and replay them on every decode step, padding requests slightly so the static buffer shapes match.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "When does a sequence of GPU kernels become launch-bound?",
      "options": [
        "When the GPU kernel takes longer than the CPU launch overhead",
        "When the model weights exceed shared memory",
        "When the CPU launch overhead per kernel exceeds the GPU run time per kernel",
        "When all kernels share the same input tensor"
      ],
      "answer": 2,
      "explain": "If t_launch > t_kern, the GPU finishes each kernel before the CPU submits the next one and sits idle in gaps. When t_kern >= t_launch, the CPU stays ahead and launch cost is hidden."
    },
    {
      "q": "In the worked example with 200 tiny kernels (t_kern = 2 us, t_launch = 8 us), what is the eager GPU utilisation?",
      "options": ["25.0%", "97.6%", "50.0%", "99.5%"],
      "answer": 0,
      "explain": "Total GPU work is 400.0 us out of 1,602.0 us total eager time, giving 25.0%. The 97.6% figure is the utilisation under CUDA graph replay."
    },
    {
      "q": "Why do LLM serving engines capture graphs for fixed bucket sizes instead of one graph for any input shape?",
      "options": [
        "CUDA graphs cannot execute matrix multiplications",
        "Captured graphs freeze tensor shapes, buffer pointers, and grid dimensions",
        "Replay is only allowed once per program run",
        "Small batches cannot be padded"
      ],
      "answer": 1,
      "explain": "A static graph records fixed pointers and launch dimensions at capture time. Keeping a few bucketed graphs avoids re-capturing on every new batch size."
    },
    {
      "q": "In the worked example, why does graph replay give no speedup when t_kern = 50 us?",
      "options": [
        "The capture cost cannot be amortised for large kernels",
        "Graphs only support kernels under 10 us",
        "The GPU runs out of registers",
        "The CPU already enqueues each kernel before the previous one finishes, leaving no idle gaps to remove"
      ],
      "answer": 3,
      "explain": "At 50 us per kernel versus 8 us to launch, eager execution already keeps the GPU 99.9% busy. Graphs can only remove idle gaps caused by launch overhead."
    }
  ]
}
```
