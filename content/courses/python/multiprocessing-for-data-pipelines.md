---
title: "Multiprocessing for data pipelines"
summary: "Splitting batches across worker processes bypasses the GIL for data prep, provided chunks are large enough to outweigh copying and IPC overhead."
---

To beat the GIL on CPU-heavy data preparation, Python pipelines launch a pool of worker processes. That introduces a new trade-off: workers do not share memory automatically. Every batch must be serialized with `pickle`, pushed through a pipe to a worker, processed, and sent back. Send tiny chunks and pipe overhead swamps the CPU savings; send giant chunks and workers sit idle waiting on the last batch.

Click or drag across the bars in the chart below to inspect how chunk size changes total wall time for 1,000 documents across 4 worker processes (illustrative numbers). The horizontal line marks the 500 ms single-worker baseline.

```p5
// @title Chunk size vs total pipeline time (4 workers)
// @height 340
// @caption Click or drag across the bars to compare IPC overhead and idle workers.
function sketch(p, size) {
  var chunks = [1, 5, 10, 25, 50, 100, 250, 500, 1000];
  var N = 1000, docMs = 0.5, workers = 4, bootMs = 40.0, ipcMs = 1.5;
  var sel = 4;
  var rows = [];

  function computeRows() {
    rows = [];
    for (var i = 0; i < chunks.length; i++) {
      var k = chunks[i];
      var rem = N, sizes = [];
      while (rem > 0) {
        sizes.push(Math.min(k, rem));
        rem -= k;
      }
      var free = [];
      for (var w = 0; w < workers; w++) free.push(bootMs);
      var disp = bootMs;
      for (var c = 0; c < sizes.length; c++) {
        var idx = 0;
        for (var j = 1; j < workers; j++) if (free[j] < free[idx]) idx = j;
        disp += ipcMs;
        var start = Math.max(free[idx], disp);
        free[idx] = start + sizes[c] * docMs;
      }
      var total = free[0], idle = 0;
      for (w = 0; w < workers; w++) {
        if (free[w] > total) total = free[w];
        if (free[w] === bootMs) idle++;
      }
      rows.push({ k: k, m: sizes.length, ipc: sizes.length * ipcMs, total: total, idle: idle });
    }
  }

  p.setup = function () {
    computeRows();
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function pickBar() {
    var L = 64, R = p.width - 24;
    if (p.mouseX >= L && p.mouseX <= R && p.mouseY >= 30 && p.mouseY <= p.height - 60) {
      var idx = Math.floor(((p.mouseX - L) / (R - L)) * rows.length);
      sel = Math.max(0, Math.min(rows.length - 1, idx));
    }
  }

  p.mousePressed = pickBar;
  p.mouseDragged = pickBar;

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 64, R = p.width - 24, T = 44, B = p.height - 92;
    var yMax = 1650;
    function Y(ms) { return B - (ms / yMax) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 1500; g += 500) {
      p.line(L, Y(g), R, Y(g));
      p.noStroke();
      p.fill(110, 118, 129);
      p.textSize(13);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(g, L - 8, Y(g));
      p.stroke(20, 24, 31, 30);
    }

    var bw = (R - L) / rows.length;
    for (var i = 0; i < rows.length; i++) {
      var r = rows[i];
      var x = L + i * bw + 6;
      var w = Math.max(8, bw - 12);
      var h = B - Y(r.total);
      var col = (i === sel) ? p.color(36, 70, 216) : (r.total > 500 ? p.color(255, 79, 31) : p.color(14, 140, 122));
      p.noStroke();
      p.fill(col);
      p.rect(x, Y(r.total), w, h, 3);
      p.fill(i === sel ? p.color(36, 70, 216) : p.color(20, 24, 31));
      p.textAlign(p.CENTER, p.TOP);
      p.text(r.k, x + w / 2, B + 6);
    }

    p.stroke(20, 24, 31);
    p.strokeWeight(1.5);
    p.line(L, Y(500), R, Y(500));
    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("1-worker baseline: 500 ms", R - 4, Y(500) - 4);

    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    p.text("Chunk size (documents per IPC batch)", (L + R) / 2, B + 26);

    var cur = rows[sel];
    p.fill(20, 24, 31);
    p.textAlign(p.CENTER, p.CENTER);
    p.text(
      "chunk " + cur.k + ": " + cur.m + " chunks, " + cur.ipc.toFixed(1) + " ms IPC, " +
      cur.total.toFixed(1) + " ms total (" + (500 / cur.total).toFixed(2) + "x), " +
      cur.idle + " idle workers",
      p.width / 2, p.height - 20
    );
  };
}
```

## The idea

A multiprocessing pipeline has three real costs beyond the work itself:

1. **Pool startup.** Creating worker processes takes time and memory. Re-create a pool once per document and startup dominates; reuse one pool across the whole dataset.
2. **Inter-process communication (IPC).** Every chunk sent between parent and worker passes through `pickle` serialization and an operating-system pipe. Large Python objects with nested dicts serialize slowly and inflate memory traffic compared to compact NumPy arrays or shared-memory buffers.
3. **Load imbalance.** If the total number of chunks does not divide evenly among workers, or if chunks are too large, some workers finish early and sit idle while the last worker completes a straggler chunk.

How workers start also matters. On Unix, **`fork`** clones the parent process using copy-on-write memory pages, which starts quickly but can deadlock if the parent already created threads or initialized a GPU context. **`spawn`** starts a fresh Python interpreter from scratch. It is slower to launch and requires guarding your entry point with `if __name__ == "__main__":`, yet it is safe across operating systems and with multi-threaded or GPU libraries.

In production scripts, prefer streaming APIs such as `Pool.imap_unordered` with an explicit `chunksize` over loading every result into memory with `map`. Bounded queues apply **backpressure**: if the reader slows down, the producer stops queuing more batches instead of exhausting RAM. For read-only lookup tables or large numeric arrays, `multiprocessing.shared_memory` lets workers read one buffer without pickling copies.

## The formula

For $N$ items of uniform compute cost $c$ split into chunks of size $k$ across $P$ workers, the number of chunks is:

$$
m = \left\lceil \frac{N}{k} \right\rceil
$$

When the parent dispatches chunks serially with per-chunk IPC cost $h$ after fixed pool startup $s$, a balanced run takes approximately:

$$
T(k) \approx s + \max\!\left(\frac{N \cdot c}{P},\; m \cdot h\right)
$$

Here $s$ is the fixed pool startup time, $N \cdot c / P$ is the ideal per-worker compute time, and $m \cdot h$ is the total parent dispatch overhead. Small $k$ pushes $m \cdot h$ far above compute time; oversized $k$ shrinks $m$ below $P$ and leaves workers idle.

## The worked example

Take an illustrative preprocessing job of $N = 1000$ documents, each needing $c = 0.5\text{ ms}$ of CPU time. One worker finishes in $500.0\text{ ms}$. Now use $P = 4$ workers with $s = 40.0\text{ ms}$ startup and $h = 1.5\text{ ms}$ IPC overhead per chunk, assigning each chunk greedily to the earliest-free worker:

| Chunk size ($k$) | Chunks ($m$) | Parent IPC (ms) | Total time (ms) | Speedup | Idle workers |
|---|---|---|---|---|---|
| 1 | 1000 | 1500.0 | 1540.5 | 0.325x | 0 |
| 5 | 200 | 300.0 | 342.5 | 1.460x | 0 |
| 10 | 100 | 150.0 | 195.0 | 2.564x | 0 |
| 25 | 40 | 60.0 | 171.0 | 2.924x | 0 |
| 50 | 20 | 30.0 | 171.0 | 2.924x | 0 |
| 100 | 10 | 15.0 | 193.0 | 2.591x | 0 |
| 250 | 4 | 6.0 | 171.0 | 2.924x | 0 |
| 500 | 2 | 3.0 | 293.0 | 1.706x | 2 |
| 1000 | 1 | 1.5 | 541.5 | 0.923x | 3 |

Three lessons jump straight out of the table:

- At $k = 1$, the parent spends 1,500.0 ms just dispatching chunks, making 4 workers **more than three times slower** ($0.325\times$) than 1 worker.
- Chunk sizes 25, 50 and 250 all hit the balanced floor of 171.0 ms ($2.924\times$), because the fourth worker receives its first chunk at $40.0 + 4 \times 1.5 = 46.0\text{ ms}$ and processes 250 documents ($125.0\text{ ms}$) back to back. Chunk size 100 dips slightly to 193.0 ms because 10 chunks across 4 workers give two workers 3 chunks (300 docs) and two workers 2 chunks (200 docs).
- At $k = 500$ and $k = 1000$, there are fewer chunks than workers, leaving 2 and 3 workers completely idle.

What you send inside each chunk matters too. Packing 200 seeded `float32` embedding vectors of dimension 16 as a list of Python dicts (`{"id": i, "vec": row.tolist()}`) serializes to **31,623 bytes** with `pickle` (protocol 4). Packing the exact same numbers as a NumPy `float32` array of shape `(200, 16)` serializes to **12,953 bytes** (12,800 raw bytes plus 153 bytes of header), which is **2.44x smaller**.

## Try it in Python

This script runs the greedy 4-worker pool simulation and measures exact `pickle` payload sizes. Because it simulates scheduling in pure Python without spawning OS processes, it runs deterministically in browsers and terminals alike.

```python
import pickle
import numpy as np

N = 1000
doc_ms = 0.5
workers = 4
boot_ms = 40.0
chunk_ipc_ms = 1.5

seq_ms = N * doc_ms
print("sequential total (ms):", round(seq_ms, 1))

def simulate_pool(chunk_size):
    sizes = []
    rem = N
    while rem > 0:
        sizes.append(min(chunk_size, rem))
        rem -= chunk_size
    n_chunks = len(sizes)
    parent_ipc = n_chunks * chunk_ipc_ms
    worker_free = [boot_ms] * workers
    dispatch_cursor = boot_ms
    for sz in sizes:
        idx = worker_free.index(min(worker_free))
        dispatch_cursor += chunk_ipc_ms
        start = max(worker_free[idx], dispatch_cursor)
        worker_free[idx] = start + sz * doc_ms
    total = max(worker_free)
    idle_workers = sum(1 for w in worker_free if w == boot_ms)
    return n_chunks, parent_ipc, total, seq_ms / total, idle_workers

for k in (1, 5, 10, 25, 50, 100, 250, 500, 1000):
    m, ipc, total, speedup, idle = simulate_pool(k)
    print(f"chunk={k:>4} chunks={m:>4} ipc={ipc:>6.1f}ms total={total:>6.1f}ms speedup={speedup:.3f}x idle={idle}")

rng = np.random.default_rng(0)
emb = rng.standard_normal((200, 16), dtype=np.float32)
dict_rows = [{"id": i, "vec": row.tolist()} for i, row in enumerate(emb)]

bytes_dict = len(pickle.dumps(dict_rows, protocol=4))
bytes_emb = len(pickle.dumps(emb, protocol=4))
print("pickle bytes (200 float dicts):", bytes_dict)
print("pickle bytes (NumPy float32 200x16):", bytes_emb)
print("raw nbytes (NumPy float32 200x16):", emb.nbytes)
print("size ratio (dict / numpy):", round(bytes_dict / bytes_emb, 2))
```

## Where this shows up in LLMs

Pretraining and retrieval pipelines use multiprocessing for document cleaning, exact and fuzzy deduplication, quality filtering and pre-tokenization before saving compact binary shards to disk. During training, framework data loaders spawn worker processes to read and collate batches ahead of the GPU, choosing `spawn` whenever CUDA or multi-threaded tokenizers are active so forked locks do not hang the run.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why was chunk size 1 more than three times slower than a single worker?",
      "options": [
        "1,000 tiny chunks created 1,500.0 ms of serial parent IPC overhead for only 500.0 ms of compute",
        "Three of the four workers sat completely idle",
        "Python refuses to pickle single documents",
        "The operating system lowered the CPU clock speed"
      ],
      "answer": 0,
      "explain": "At chunk size 1, all four workers stayed busy once fed, but dispatching 1,000 separate chunks through the parent pipe took 1,500.0 ms, far exceeding the 500.0 ms sequential baseline."
    },
    {
      "q": "Why did chunk size 100 (193.0 ms) finish slower than chunk size 50 (171.0 ms) in the worked example?",
      "options": [
        "Chunk size 100 used more IPC overhead than chunk size 50",
        "Two workers had to run 3 chunks (300 docs) while the other two ran only 2 chunks (200 docs)",
        "Startup time doubled above chunk size 50",
        "The pickle protocol changed at 100 documents"
      ],
      "answer": 1,
      "explain": "Dividing 10 chunks across 4 workers creates an uneven split (3, 3, 2, 2). That load imbalance leaves two workers waiting while the heavier pair finishes their third chunk."
    },
    {
      "q": "When should you prefer the spawn start method over fork for worker processes?",
      "options": [
        "When you want workers to inherit open GPU contexts directly",
        "When startup latency is the only metric you care about",
        "When the parent process already uses threads or GPU libraries such as CUDA",
        "When running exclusively on single-core machines"
      ],
      "answer": 2,
      "explain": "Forking a multi-threaded or CUDA-initialized process can duplicate locked mutexes and corrupt GPU state, leading to deadlocks. Spawn starts a clean interpreter safely."
    },
    {
      "q": "What happened to the pickle payload size when replacing 200 float embedding dicts with a NumPy float32 array?",
      "options": [
        "It increased by 2.44x because NumPy adds metadata headers",
        "It stayed exactly the same",
        "It dropped to zero bytes automatically",
        "It shrank from 31,623 bytes to 12,953 bytes (2.44x smaller)"
      ],
      "answer": 3,
      "explain": "Python dicts store object headers, keys and boxed floats for every value. A contiguous float32 array packs 12,800 raw bytes plus only 153 bytes of header, cutting IPC traffic by more than half."
    }
  ]
}
```
