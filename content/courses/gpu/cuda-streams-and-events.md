---
title: "CUDA streams and events"
summary: "CUDA streams let the GPU overlap memory copies and kernels across independent engines, while events provide accurate GPU timing and lightweight cross-stream ordering."
---

Every GPU operation launched without specifying a stream goes into a single default queue, so transfers and kernels run strictly one after another. When your pipeline copies a batch to the GPU, runs a kernel, and copies results back, two hardware engines sit idle during every step. CUDA streams split independent work into separate queues that can overlap, and CUDA events coordinate them without stalling the CPU.

Drag or click left and right in the sketch below to change the number of streams $S$ from 1 to 4 for a four-chunk job (H2D takes 2 ms, kernel 3 ms, D2H 1 ms). Notice how total time drops from 24 ms at $S = 1$ to 15 ms at $S = 2$, and stays at 15 ms for $S = 3$ and $S = 4$.

```p5
// @title Overlap across H2D, compute and D2H engines
// @height 340
// @caption Drag or click left and right to change the number of streams (1 to 4).
function sketch(p, size) {
  var numStreams = 2;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateS() {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      numStreams = p.constrain(Math.floor(p.map(p.mouseX, 20, p.width - 20, 1, 5)), 1, 4);
    }
  }
  p.mousePressed = updateS;
  p.mouseDragged = updateS;
  function sim(nChunks, S) {
    var hFree = 0, kFree = 0, dFree = 0;
    var sFree = [];
    for (var i = 0; i < S; i++) sFree.push(0);
    var out = [];
    for (var c = 0; c < nChunks; c++) {
      var s = c % S;
      var hs = Math.max(hFree, sFree[s]), he = hs + 2;
      hFree = he;
      var ks = Math.max(kFree, he), ke = ks + 3;
      kFree = ke;
      var ds = Math.max(dFree, ke), de = ds + 1;
      dFree = de;
      sFree[s] = de;
      out.push({ c: c, s: s, hs: hs, he: he, ks: ks, ke: ke, ds: ds, de: de });
    }
    return { items: out, total: out[out.length - 1].de };
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var r = sim(4, numStreams);
    var L = 76, R = p.width - 20, maxT = 25;
    var topY = 52, botY = p.height - 62;
    function X(t) { return L + (t / maxT) * (R - L); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var t = 0; t <= 24; t += 4) {
      p.line(X(t), topY, X(t), botY);
      p.noStroke();
      p.fill(110, 118, 129);
      p.textSize(13);
      p.textAlign(p.CENTER, p.TOP);
      p.text(t, X(t), p.height - 54);
      p.stroke(20, 24, 31, 30);
    }
    var rows = ["H2D copy", "Compute", "D2H copy"];
    var rowH = 30, rowStep = Math.min(58, Math.max(36, (botY - topY - rowH) / 2));
    var y0 = Math.round((topY + botY - (2 * rowStep + rowH)) / 2);
    var ys = [y0, y0 + rowStep, y0 + 2 * rowStep];
    for (var i = 0; i < 3; i++) {
      p.noStroke();
      p.fill(20, 24, 31);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(rows[i], L - 10, ys[i] + rowH / 2);
    }
    for (var j = 0; j < r.items.length; j++) {
      var it = r.items[j];
      p.noStroke();
      p.fill(255, 79, 31);
      p.rect(X(it.hs), ys[0], X(it.he) - X(it.hs) - 1, rowH, 3);
      p.fill(36, 70, 216);
      p.rect(X(it.ks), ys[1], X(it.ke) - X(it.ks) - 1, rowH, 3);
      p.fill(14, 140, 122);
      p.rect(X(it.ds), ys[2], X(it.de) - X(it.ds) - 1, rowH, 3);
      p.fill(250, 250, 251);
      p.textAlign(p.CENTER, p.CENTER);
      p.text("c" + it.c, (X(it.hs) + X(it.he)) / 2, ys[0] + rowH / 2);
      p.text("c" + it.c, (X(it.ks) + X(it.ke)) / 2, ys[1] + rowH / 2);
      p.text("c" + it.c, (X(it.ds) + X(it.de)) / 2, ys[2] + rowH / 2);
    }
    p.stroke(20, 24, 31);
    p.line(X(r.total), topY, X(r.total), botY);
    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("streams S = " + numStreams + "   |   total = " + r.total + " ms   |   speedup = " + (24 / r.total).toFixed(2) + "x", 16, 14);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    p.text("time (ms)   |   orange: H2D (2 ms)   blue: kernel (3 ms)   teal: D2H (1 ms)", (L + R) / 2, p.height - 28);
  };
}
```

## Streams and independent engines

A **CUDA stream** is a FIFO queue of work issued by the host CPU to the GPU. Two simple rules govern ordering:

1. **Same stream, strict order.** A kernel queued after a copy on stream 0 cannot start until that copy finishes.
2. **Different streams, no implicit order.** Operations on stream 0 and stream 1 may execute concurrently if hardware resources allow.

Most data-center GPUs have separate copy engines (for host-to-device and device-to-host DMA transfers) and compute engines (the SMs running kernels). Overlapping transfers with compute requires **pinned (page-locked)** host memory. Normal pageable memory forces the driver to copy bytes through an internal staging buffer, silently turning asynchronous transfers back into blocking ones.

## Events: timing and cross-stream dependencies

A **CUDA event** is a lightweight marker inserted into a stream. It solves two problems cleanly:

- **Accurate GPU timing.** Kernel launches return to the CPU almost immediately, so timing around a launch with a CPU wall-clock timer measures launch overhead unless you synchronize the whole device. Recording `start` and `stop` events on the GPU stream captures the actual elapsed device time between them via `cudaEventElapsedTime`.
- **Fine-grained dependencies.** Suppose stream A computes an activation tensor and stream B runs an all-reduce collective on it. Instead of calling `cudaDeviceSynchronize()` (which stalls the host and drains every unrelated stream), stream A calls `cudaEventRecord(ev, streamA)` and stream B calls `cudaStreamWaitEvent(streamB, ev)`. The GPU enforces the dependency directly, leaving the host CPU free to keep queuing work.

## The worked example

Consider a job split into 4 equal chunks. Each chunk needs a 2 ms H2D transfer, a 3 ms kernel, and a 1 ms D2H transfer (illustrative times, assuming pinned host memory and independent H2D, compute, and D2H engines). Chunks are assigned round-robin to $S$ streams (`stream = chunk % S`):

| Streams ($S$) | Chunk 0 (s0) | Chunk 1 | Chunk 2 | Chunk 3 | Total time | Speedup |
|---|---|---|---|---|---|---|
| 1 | 0 to 6 ms | 6 to 12 ms | 12 to 18 ms | 18 to 24 ms | 24 ms | 1.00x |
| 2 | 0 to 6 ms | s1: 2 to 9 ms | s0: 6 to 12 ms | s1: 9 to 15 ms | 15 ms | 1.60x |
| 3 | 0 to 6 ms | s1: 2 to 9 ms | s2: 4 to 12 ms | s0: 6 to 15 ms | 15 ms | 1.60x |
| 4 | 0 to 6 ms | s1: 2 to 9 ms | s2: 4 to 12 ms | s3: 6 to 15 ms | 15 ms | 1.60x |

The bottleneck engine is compute (3 ms per chunk). With 1 stream, nothing overlaps, so total time is $4 \times (2 + 3 + 1) = 24$ ms. With 2 streams, chunk 1 copies from 2 to 4 ms while chunk 0 computes from 2 to 5 ms, so the compute engine runs continuously from 2 ms to 14 ms. Adding streams 3 and 4 only lets H2D transfers start slightly earlier; they still queue behind the same 3 ms compute engine, so the total remains 15 ms ($2 + 4 \times 3 + 1$).

## Code

The Python block simulates round-robin assignment across 1 to 4 streams and reproduces every timestamp in the table:

```python
def sim_streams(num_chunks, num_streams, t_h2d=2, t_kern=3, t_d2h=1):
    h2d_free = 0
    kern_free = 0
    d2h_free = 0
    stream_free = [0] * num_streams
    events = []
    for c in range(num_chunks):
        s = c % num_streams
        hs = max(h2d_free, stream_free[s])
        he = hs + t_h2d
        h2d_free = he
        ks = max(kern_free, he)
        ke = ks + t_kern
        kern_free = ke
        ds = max(d2h_free, ke)
        de = ds + t_d2h
        d2h_free = de
        stream_free[s] = de
        events.append((c, s, hs, he, ks, ke, ds, de))
    return max(e[-1] for e in events), events

num_chunks, t_h2d, t_kern, t_d2h = 4, 2, 3, 1
base = None
for S in (1, 2, 3, 4):
    total, events = sim_streams(num_chunks, S, t_h2d, t_kern, t_d2h)
    if S == 1:
        base = total
    print(f"streams={S}: total={total} ms, speedup={round(base / total, 3)}x")
    if S in (1, 2, 4):
        for c, s, hs, he, ks, ke, ds, de in events:
            print(f"  chunk {c} (s{s}): H2D [{hs},{he}] kern [{ks},{ke}] D2H [{ds},{de}]")
```

## Where this shows up in LLMs

Distributed LLM training relies on streams and events to overlap gradient all-reduce communication with the backward pass of earlier layers: as soon as one layer's gradients finish on the compute stream, an event triggers the collective on a communication stream. Serving frameworks also use separate streams to prefetch weights or KV-cache blocks from host memory while the current decode batch executes on the GPU, and benchmarking harnesses use CUDA events to report true kernel latency.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What ordering guarantee does a single CUDA stream give?",
      "options": [
        "Operations in the same stream run in random order for higher speed",
        "Operations in the same stream execute strictly in the order they were queued",
        "Operations in the same stream always run on the CPU first",
        "Operations in the same stream automatically wait for all other streams"
      ],
      "answer": 1,
      "explain": "A stream is a FIFO queue: earlier work completes before later work on that stream starts. Cross-stream ordering requires explicit events or synchronization."
    },
    {
      "q": "In the 4-chunk worked example (H2D=2 ms, kernel=3 ms, D2H=1 ms), why do 3 and 4 streams take the same 15 ms as 2 streams?",
      "options": [
        "CUDA allows at most 2 streams per GPU",
        "The D2H engine runs before the H2D engine",
        "Two streams already keep the 3 ms bottleneck compute engine continuously busy from 2 ms to 14 ms",
        "Events serialize streams 2 and 3 automatically"
      ],
      "answer": 2,
      "explain": "Once the compute engine has no idle bubbles between chunks, adding more streams only queues H2D copies earlier; total time stays bounded by 2 + 4 * 3 + 1 = 15 ms."
    },
    {
      "q": "Why should host buffers be pinned (page-locked) when overlapping transfers with kernels across streams?",
      "options": [
        "Pageable memory prevents the driver from running DMA transfers asynchronously with kernels",
        "Pinned memory doubles the floating-point throughput of tensor cores",
        "Pinned memory removes the need for CUDA events",
        "Pageable memory cannot store FP16 numbers"
      ],
      "answer": 0,
      "explain": "DMA hardware needs fixed physical addresses. With pageable host memory, the driver stages data through an internal pinned buffer, blocking asynchronous overlap."
    },
    {
      "q": "Which mechanism lets stream B wait for one specific tensor from stream A without stalling the host CPU or draining stream C?",
      "options": [
        "Calling a Python sleep timer on the CPU",
        "Calling cudaDeviceSynchronize() after every kernel",
        "Switching back to a single default stream",
        "Recording a CUDA event on stream A and calling cudaStreamWaitEvent on stream B"
      ],
      "answer": 3,
      "explain": "Event record and stream wait express a narrow dependency on the GPU timeline itself, keeping the host unblocked and letting unrelated streams keep running."
    }
  ]
}
```
