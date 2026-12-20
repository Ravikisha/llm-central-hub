---
title: "The GIL and parallelism"
summary: "The Global Interpreter Lock allows one thread to run Python bytecode at once, so threads overlap waits while processes add CPU parallelism."
---

Suppose you launch four Python threads on a multi-core machine to tokenize text faster, and the script ends up slightly slower than running on a single thread. In standard CPython, the culprit is the **Global Interpreter Lock (GIL)**. It lets only one thread execute Python bytecode at a time, so adding threads speeds up waiting but not pure-Python calculation.

Click the three workload buttons in the sketch below to compare how four 100 ms tasks share two CPU cores (illustrative numbers). Watch how Core 1 stays completely idle during CPU-bound threads, runs in parallel with separate processes, and how threads overlap network waits during I/O-bound work.

```p5
// @title Four 100 ms tasks on two cores
// @height 340
// @caption Click a mode button to see how the GIL shapes CPU and I/O schedules.
function sketch(p, size) {
  var mode = "cpu_thr", btns = [];
  var taskCols = [[36, 70, 216], [14, 140, 122], [255, 79, 31], [110, 118, 129]];

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function layoutBtns() {
    var w = Math.min(168, (p.width - 56) / 3), gap = 10;
    var sx = (p.width - (w * 3 + gap * 2)) / 2;
    btns = [
      { id: "cpu_thr", x: sx, y: p.height - 46, w: w, h: 32, label: "CPU: 4 threads" },
      { id: "cpu_proc", x: sx + w + gap, y: p.height - 46, w: w, h: 32, label: "CPU: 2 processes" },
      { id: "io_thr", x: sx + (w + gap) * 2, y: p.height - 46, w: w, h: 32, label: "I/O: 4 threads" }
    ];
  }

  p.mousePressed = function () {
    layoutBtns();
    for (var i = 0; i < btns.length; i++) {
      var b = btns[i];
      if (p.mouseX >= b.x && p.mouseX <= b.x + b.w && p.mouseY >= b.y && p.mouseY <= b.y + b.h) mode = b.id;
    }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    layoutBtns();
    var L = 92, R = p.width - 28, T = 54, B = p.height - 104, maxT = 440;
    function X(t) { return L + (t / maxT) * (R - L); }

    p.strokeWeight(1);
    p.textSize(13);
    for (var tick = 0; tick <= 400; tick += 100) {
      var tx = X(tick);
      p.stroke(20, 24, 31, 30); p.line(tx, T, tx, B);
      p.noStroke(); p.fill(110, 118, 129); p.textAlign(p.CENTER, p.TOP);
      p.text(tick + " ms", tx, B + 6);
    }

    var total = 415.8, y0 = T + 18, y1 = T + 86, bh = 38;
    p.noStroke();
    if (mode === "io_thr") {
      for (var t = 0; t < 4; t++) {
        var ry = T + t * 40 + 6;
        p.fill(20, 24, 31); p.textAlign(p.RIGHT, p.CENTER); p.text("Thread " + (t + 1), L - 10, ry + 13);
        p.fill(255, 79, 31); p.rect(X(t * 5), ry, Math.max(4, X(5) - X(0)), 26, 3);
        p.fill(14, 140, 122); p.rect(X(t * 5 + 5), ry, X(95) - X(0), 26, 3);
      }
      total = 115.0;
    } else if (mode === "cpu_thr") {
      p.fill(20, 24, 31); p.textAlign(p.RIGHT, p.CENTER);
      p.text("Core 0 (GIL)", L - 10, y0 + bh / 2); p.text("Core 1", L - 10, y1 + bh / 2);
      for (var s = 0; s < 40; s++) {
        var c = taskCols[s % 4];
        p.fill(c[0], c[1], c[2]);
        p.rect(X(s * 10.395), y0, Math.max(2, X(10.0) - X(0)), bh, 2);
      }
      p.fill(110, 118, 129); p.textAlign(p.CENTER, p.CENTER);
      p.text("idle (blocked by GIL)", (L + R) / 2, y1 + bh / 2);
    } else {
      p.fill(20, 24, 31); p.textAlign(p.RIGHT, p.CENTER);
      p.text("Core 0 (P1)", L - 10, y0 + bh / 2); p.text("Core 1 (P2)", L - 10, y1 + bh / 2);
      p.fill(110, 118, 129); p.rect(X(0), y0, X(15) - X(0), bh, 2); p.rect(X(0), y1, X(15) - X(0), bh, 2);
      p.fill(36, 70, 216); p.rect(X(15), y0, X(100) - X(0), bh, 3);
      p.fill(255, 79, 31); p.rect(X(115), y0, X(100) - X(0), bh, 3);
      p.fill(14, 140, 122); p.rect(X(15), y1, X(100) - X(0), bh, 3);
      p.fill(110, 118, 129); p.rect(X(115), y1, X(100) - X(0), bh, 3);
      total = 215.0;
    }

    p.stroke(255, 79, 31); p.strokeWeight(2); p.line(X(total), T - 4, X(total), B + 2);
    p.noStroke(); p.fill(255, 79, 31);
    p.textAlign(total > 320 ? p.RIGHT : p.LEFT, p.BOTTOM);
    p.text("Total " + total.toFixed(1) + " ms (" + (400 / total).toFixed(2) + "x vs 400 ms)", X(total) + (total > 320 ? -6 : 6), T - 8);
    p.fill(20, 24, 31); p.textAlign(p.LEFT, p.BOTTOM); p.text("Sequential baseline: 400.0 ms", L, 24);

    for (var i = 0; i < btns.length; i++) {
      var b = btns[i], on = mode === b.id;
      p.stroke(on ? p.color(36, 70, 216) : p.color(20, 24, 31, 30));
      p.fill(on ? p.color(36, 70, 216) : p.color(250, 250, 251));
      p.rect(b.x, b.y, b.w, b.h, 5);
      p.noStroke(); p.fill(on ? p.color(250, 250, 251) : p.color(20, 24, 31));
      p.textAlign(p.CENTER, p.CENTER); p.text(b.label, b.x + b.w / 2, b.y + b.h / 2);
    }
  };
}
```

## The idea

Standard CPython tracks memory using reference counting: every Python object keeps a counter of how many variables point to it. Without a global lock, multiple threads updating those counters at once would either corrupt memory or require a fine-grained lock on every object. The GIL solves this with a single mutex: a thread must hold the GIL to run Python bytecode.

It helps to separate two words that people often mix up:

- **Concurrency** means juggling multiple tasks so they overlap in time. One core can be concurrent by switching between tasks.
- **Parallelism** means executing multiple instructions at the exact same instant across separate CPU cores.

When a thread runs Python bytecode, CPython forces a thread switch roughly every **switch interval** (5 ms by default). That gives concurrency, not parallelism, for pure-Python loops.

There are three important ways Python code achieves real overlap or parallelism:

1. **I/O waits release the GIL.** Reading a file, querying a database or waiting on an HTTP call lets other threads run while the operating system waits for bytes to arrive.
2. **Native C extensions can release the GIL.** Numerical libraries such as NumPy and deep-learning frameworks drop the GIL during large array calculations, so threads can compute in parallel inside compiled code.
3. **Separate processes have separate GILs.** Using `multiprocessing` or `ProcessPoolExecutor` launches independent Python interpreters that run simultaneously on different cores, at the cost of extra memory and data-copying overhead.

Optional free-threaded CPython builds remove the GIL as an alternative configuration, and other Python implementations differ, but standard CPython still uses the GIL by default.

## The formula

Even when you bypass the GIL with multiple processes, not every line of a program can run in parallel. Loading configuration, coordinating workers and merging outputs happen serially. **Amdahl's law** bounds the maximum speedup $S(p)$ from $p$ parallel workers:

$$
S(p) = \frac{1}{f + \dfrac{1 - f}{p}}
$$

Here $f$ is the fraction of total runtime that must run serially (between 0 and 1), $1 - f$ is the parallelizable fraction, and $p$ is the number of worker processes or cores. As $p$ grows arbitrarily large, $(1 - f)/p$ approaches zero, leaving a hard ceiling of $S_{\max} = 1 / f$.

## The worked example

Consider an illustrative workload of 4 independent tasks that each take 100 ms, so sequential execution takes 400.0 ms.

- **Case A: CPU-bound Python with 4 threads.** Only one thread holds the GIL at a time, switching every 5 ms. The work splits into $400 / 5 = 80$ slices, which creates $79$ context switches. With an illustrative 0.2 ms switching cost per handoff, total runtime is $400.0 + 79 \times 0.2 = 415.8\text{ ms}$. Speedup is $400.0 / 415.8 = 0.962\times$ (slower than sequential).
- **Case B: CPU-bound Python with 2 processes on 2 cores.** Each process owns its own GIL, so the 4 tasks finish in 2 batches of 100 ms each. Adding an illustrative 15.0 ms overhead for startup and inter-process communication gives $215.0\text{ ms}$, a $1.86\times$ speedup.
- **Case C: I/O-bound work with 4 threads.** Suppose each task runs 5 ms of Python bytecode (under the GIL) and then waits 95 ms on the network (GIL released). Thread 1 finishes its Python setup at 5 ms and its wait at 100 ms. Threads 2, 3 and 4 start Python as soon as the previous thread releases the GIL, finishing at 105 ms, 110 ms and 115 ms. Total time is $115.0\text{ ms}$, a $3.478\times$ speedup.

Now apply Amdahl's law to a pipeline where $f = 0.20$ (20% serial work) and $1 - f = 0.80$ (80% parallelizable work):

| Processes ($p$) | Formula | Speedup $S(p)$ |
|---|---|---|
| 1 | $1 / (0.20 + 0.80 / 1)$ | $1.0\times$ |
| 2 | $1 / (0.20 + 0.80 / 2)$ | $1.667\times$ |
| 4 | $1 / (0.20 + 0.80 / 4)$ | $2.5\times$ |
| 8 | $1 / (0.20 + 0.80 / 8)$ | $3.333\times$ |
| $\infty$ | $1 / 0.20$ | $5.0\times$ |

Doubling from 4 to 8 processes only raises speedup from $2.5\times$ to $3.333\times$ because the 20% serial bottleneck never shrinks.

## Try it in Python

This script inspects CPython's default switch interval and reproduces the scheduling model and Amdahl's law table from the worked example. Because browsers run Python inside a single sandboxed thread without OS process spawning, it simulates the timelines deterministically so it runs anywhere in milliseconds.

```python
import sys

print("default switch interval (s):", sys.getswitchinterval())

n_tasks = 4
task_ms = 100.0
seq_total = n_tasks * task_ms
print("sequential total (ms):", round(seq_total, 1))

# Case A: CPU-bound Python with 4 threads (GIL allows 1 thread at a time)
slice_ms = 5.0
switch_cost_ms = 0.2
n_slices = int(seq_total / slice_ms)
n_switches = n_slices - 1
gil_thread_total = seq_total + n_switches * switch_cost_ms
print("CPU threads (GIL) slices:", n_slices, "switches:", n_switches,
      "total (ms):", round(gil_thread_total, 1),
      "speedup:", round(seq_total / gil_thread_total, 3))

# Case B: CPU-bound Python with 2 processes on 2 cores (separate GILs)
cores = 2
batches = (n_tasks + cores - 1) // cores
proc_overhead_ms = 15.0
proc_total = batches * task_ms + proc_overhead_ms
print("CPU 2 processes total (ms):", round(proc_total, 1),
      "speedup:", round(seq_total / proc_total, 3))

# Case C: I/O-bound with 4 threads (5 ms Python + 95 ms wait)
py_ms = 5.0
io_ms = 95.0
finish_times = []
py_cursor = 0.0
for _ in range(n_tasks):
    py_cursor += py_ms
    finish_times.append(py_cursor + io_ms)
io_total = max(finish_times)
print("I/O threads finish times (ms):", finish_times)
print("I/O threads total (ms):", round(io_total, 1),
      "speedup:", round(seq_total / io_total, 3))

# Amdahl's law with serial fraction f = 0.20
f = 0.20
print("Amdahl max speedup (1/f):", round(1.0 / f, 3))
for p in (1, 2, 4, 8):
    s = 1.0 / (f + (1.0 - f) / p)
    print(f"Amdahl p={p}: speedup={round(s, 3)}x")
```

## Where this shows up in LLMs

LLM serving and evaluation pipelines hit all three cases at once. Sending hundreds of prompts to an API is I/O-bound, so threads or `asyncio` overlap the wait cleanly. Cleaning raw web documents, hashing duplicates and running pure-Python tokenizers are CPU-bound, so you need multiple processes (or native compiled tokenizers that release the GIL). During model training, data-loader workers run as separate processes specifically so Python preprocessing does not stall the GPU behind one GIL.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In standard CPython, why do four threads fail to speed up a pure-Python CPU loop on a multi-core laptop?",
      "options": [
        "Python threads cannot access local variables",
        "The GIL allows only one thread to execute Python bytecode at a time",
        "Operating systems forbid Python from using more than one core",
        "Threads always duplicate the entire program memory"
      ],
      "answer": 1,
      "explain": "Even with multiple cores available, only the thread holding the GIL runs Python bytecode. Switching between threads adds small overhead instead of creating parallel execution."
    },
    {
      "q": "Why did four I/O-bound threads finish in 115.0 ms in the worked example?",
      "options": [
        "The GIL is disabled whenever a script imports threading",
        "Each network request took only 5 ms instead of 95 ms",
        "Threads release the GIL during I/O waits, so all four 95 ms waits overlapped",
        "The CPU doubled its clock speed automatically"
      ],
      "answer": 2,
      "explain": "Only the 5 ms of Python setup per thread had to serialize under the GIL. Once a thread entered its 95 ms wait, it dropped the GIL and let the next thread begin."
    },
    {
      "q": "If 20% of a data pipeline must run serially, what is the theoretical maximum speedup from adding infinitely many worker processes?",
      "options": ["5.0x", "2.5x", "20.0x", "Unlimited"],
      "answer": 0,
      "explain": "By Amdahl's law, the ceiling is 1 / f = 1 / 0.20 = 5.0x. No matter how fast the parallel 80% becomes, the serial 20% still takes one-fifth of the original time."
    },
    {
      "q": "Which task is the best match for separate processes instead of threads in standard CPython?",
      "options": [
        "Waiting on 50 HTTP calls to a hosted LLM endpoint",
        "Reading small JSON config files from disk concurrently",
        "Sleeping between rate-limited retry attempts",
        "Running pure-Python text normalization across millions of documents"
      ],
      "answer": 3,
      "explain": "Pure-Python CPU work stays blocked by a single GIL under threads. Separate processes give each worker its own GIL so multiple cores normalize documents at the same time."
    }
  ]
}
```
