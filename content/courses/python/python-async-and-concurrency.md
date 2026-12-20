---
title: "Async and concurrency in Python"
summary: "Overlapping wait times with asyncio cuts total latency for API calls, while semaphores respect rate limits and separate processes handle CPU work."
---

When your script calls an LLM API or fetches web pages one by one, the CPU spends most of its time waiting on the network. Running those waits concurrently lets other requests make progress during the idle gaps. Choosing between `asyncio`, threads and separate processes depends on whether a task is waiting on input/output or burning CPU cycles.

Click the buttons in the sketch to switch between sequential execution, unlimited concurrent execution, and a concurrency cap of two active tasks. Watch how the four task bars rearrange and how the total elapsed time changes.

```p5
// @title Sequential vs concurrent task timelines
// @height 330
// @caption Click a mode button to compare total wait time for four API calls.
function sketch(p, size) {
  var mode = "seq";
  var delays = [0.12, 0.08, 0.15, 0.05];
  var labels = ["Req 1 (0.12s)", "Req 2 (0.08s)", "Req 3 (0.15s)", "Req 4 (0.05s)"];
  var btns = [];

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function layoutButtons() {
    var w = Math.min(165, (p.width - 56) / 3);
    var gap = 12;
    var sx = (p.width - (w * 3 + gap * 2)) / 2;
    var y = p.height - 48;
    btns = [
      { id: "seq", x: sx, y: y, w: w, h: 32, label: "Sequential" },
      { id: "par", x: sx + w + gap, y: y, w: w, h: 32, label: "Concurrent (all)" },
      { id: "cap", x: sx + (w + gap) * 2, y: y, w: w, h: 32, label: "Semaphore (max 2)" }
    ];
  }

  p.mousePressed = function () {
    layoutButtons();
    for (var i = 0; i < btns.length; i++) {
      var b = btns[i];
      if (p.mouseX >= b.x && p.mouseX <= b.x + b.w && p.mouseY >= b.y && p.mouseY <= b.y + b.h) {
        mode = b.id;
      }
    }
  };

  function schedule() {
    var spans = [];
    var t = 0;
    if (mode === "seq") {
      for (var i = 0; i < delays.length; i++) {
        spans.push({ start: t, end: t + delays[i], lane: i });
        t += delays[i];
      }
      return { spans: spans, total: t };
    }
    if (mode === "par") {
      var mx = 0;
      for (i = 0; i < delays.length; i++) {
        spans.push({ start: 0, end: delays[i], lane: i });
        if (delays[i] > mx) mx = delays[i];
      }
      return { spans: spans, total: mx };
    }
    var slots = [0, 0];
    for (i = 0; i < delays.length; i++) {
      var slot = slots[0] <= slots[1] ? 0 : 1;
      spans.push({ start: slots[slot], end: slots[slot] + delays[i], lane: i });
      slots[slot] += delays[i];
    }
    return { spans: spans, total: Math.max(slots[0], slots[1]) };
  }

  p.draw = function () {
    p.background(250, 250, 251);
    layoutButtons();
    var L = 112, R = p.width - 28, T = 36, B = p.height - 96;
    var maxT = 0.42;
    function X(val) { return L + (val / maxT) * (R - L); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var tick = 0; tick <= 4; tick++) {
      var tx = X(tick * 0.1);
      p.line(tx, T, tx, B);
      p.noStroke();
      p.fill(110, 118, 129);
      p.textSize(13);
      p.textAlign(p.CENTER, p.TOP);
      p.text((tick * 0.1).toFixed(1) + "s", tx, B + 6);
      p.stroke(20, 24, 31, 30);
    }

    var res = schedule();
    var rowH = (B - T) / 4;
    for (var i = 0; i < delays.length; i++) {
      var y = T + i * rowH + rowH * 0.24;
      var h = rowH * 0.52;
      p.noStroke();
      p.fill(20, 24, 31);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(labels[i], L - 10, y + h / 2);

      var sp = res.spans[i];
      p.fill(mode === "seq" ? 110 : (mode === "par" ? 14 : 36), mode === "seq" ? 118 : (mode === "par" ? 140 : 70), mode === "seq" ? 129 : (mode === "par" ? 122 : 216));
      p.rect(X(sp.start), y, Math.max(4, X(sp.end) - X(sp.start)), h, 4);
    }

    p.stroke(255, 79, 31);
    p.strokeWeight(2);
    p.line(X(res.total), T - 4, X(res.total), B + 2);
    p.noStroke();
    p.fill(255, 79, 31);
    p.textAlign(res.total > 0.3 ? p.RIGHT : p.LEFT, p.BOTTOM);
    var offset = res.total > 0.3 ? -6 : 6;
    p.text("Total " + res.total.toFixed(2) + "s (" + (0.4 / res.total).toFixed(2) + "x)", X(res.total) + offset, T - 6);

    for (i = 0; i < btns.length; i++) {
      var b = btns[i];
      var active = mode === b.id;
      p.stroke(active ? 36 : 20, active ? 70 : 24, active ? 216 : 31, active ? 255 : 30);
      p.strokeWeight(active ? 2 : 1);
      p.fill(250, 250, 251);
      p.rect(b.x, b.y, b.w, b.h, 6);
      p.noStroke();
      p.fill(active ? 36 : 20, active ? 70 : 24, active ? 216 : 31);
      p.textAlign(p.CENTER, p.CENTER);
      p.text(b.label, b.x + b.w / 2, b.y + b.h / 2);
    }
  };
}
```

## Choosing the right concurrency model

First ask what slows your task down:

- **I/O-bound work** waits on networks, disks or remote APIs. Python's `asyncio` runs many coroutines on a single thread using an **event loop**. Whenever one coroutine hits `await`, it yields control so another ready coroutine can run.
- **Blocking I/O libraries** that do not support `async`/`await` can run in a **thread pool** (`threading` or `concurrent.futures.ThreadPoolExecutor`). Threads share memory, so you must guard shared state with locks.
- **CPU-bound work** keeps the processor busy computing pure Python loops. In standard CPython, the **Global Interpreter Lock (GIL)** allows only one thread to execute Python bytecode at a time, so threads do not speed up CPU-bound Python code. Separate processes (`multiprocessing`) bypass the GIL by giving each worker its own interpreter, at the cost of extra memory and data copying.

Inside `asyncio`, firing thousands of requests at once can trigger API rate limits or exhaust sockets. An **`asyncio.Semaphore(c)`** caps the number of coroutines allowed inside an `async with sem:` block to `c` at any moment.

## Latency and speedup

For $n$ independent I/O tasks with durations $t_1, t_2, \dots, t_n$, sequential execution adds every wait while unbounded concurrency waits only for the slowest call:

$$
T_{\text{seq}} = \sum_{i=1}^{n} t_i, \qquad T_{\text{par}} = \max(t_1, t_2, \dots, t_n), \qquad S = \frac{T_{\text{seq}}}{T_{\text{par}}}
$$

Here $T_{\text{seq}}$ is the sequential total time, $T_{\text{par}}$ is the unbounded concurrent total time, and $S$ is the speedup factor. With a semaphore limit $c < n$, each task starts as soon as a slot opens, so total time sits between $T_{\text{par}}$ and $T_{\text{seq}}$.

## Worked example

Suppose four simulated API requests take `0.12`, `0.08`, `0.15` and `0.05` seconds (illustrative delays kept short so the code runs quickly):

- **Sequential.** Total time is $0.12 + 0.08 + 0.15 + 0.05 = 0.40\text{ s}$.
- **Unbounded `asyncio.gather`.** All four start together, so the run finishes when the longest call ends: $\max(0.12, 0.08, 0.15, 0.05) = 0.15\text{ s}$. Theoretical speedup is $0.40 / 0.15 = 2.667\times$.
- **Rate limit of 2 (`asyncio.Semaphore(2)`).** Requests 1 and 2 start at `0.00 s`. Request 2 finishes at `0.08 s` and frees a slot for Request 3, which ends at $0.08 + 0.15 = 0.23\text{ s}$. Request 1 finishes at `0.12 s` and frees a slot for Request 4, which ends at $0.12 + 0.05 = 0.17\text{ s}$. Total time is $\max(0.23, 0.17) = 0.23\text{ s}$, a theoretical speedup of $0.40 / 0.23 = 1.739\times$.

| Mode | Theoretical time (s) | Theoretical speedup | Observed run (s) | Observed speedup |
|---|---|---|---|---|
| Sequential | 0.400 | 1.000x | 0.451 | 1.00x |
| Unlimited `gather` | 0.150 | 2.667x | 0.164 | 2.76x |
| `Semaphore(2)` | 0.230 | 1.739x | 0.248 | 1.82x |

Observed timings run slightly above the theoretical values because operating system sleep timers and event loop scheduling add a few milliseconds of overhead.

## Code

This script computes the theoretical times and runs all three modes with real `asyncio.sleep` waits.

```python
import asyncio
import time

delays = [0.12, 0.08, 0.15, 0.05]

# Theoretical timings from the worked example
t_seq_theory = sum(delays)
t_par_theory = max(delays)

# Theoretical timing with a concurrency cap of 2 (greedy assignment)
slots = [0.0, 0.0]
for d in delays:
    earliest = 0 if slots[0] <= slots[1] else 1
    slots[earliest] += d
t_cap_theory = max(slots)

print("theoretical seq (s):", round(t_seq_theory, 3))
print("theoretical parallel (s):", round(t_par_theory, 3))
print("theoretical cap=2 (s):", round(t_cap_theory, 3))
print("theoretical speedup parallel:", round(t_seq_theory / t_par_theory, 3))
print("theoretical speedup cap=2:", round(t_seq_theory / t_cap_theory, 3))


async def fake_request(idx, delay):
    await asyncio.sleep(delay)
    return idx, delay


async def run_all():
    t0 = time.perf_counter()
    for i, d in enumerate(delays):
        await fake_request(i, d)
    t_seq = time.perf_counter() - t0

    t0 = time.perf_counter()
    await asyncio.gather(*(fake_request(i, d) for i, d in enumerate(delays)))
    t_par = time.perf_counter() - t0

    sem = asyncio.Semaphore(2)

    async def limited(i, d):
        async with sem:
            return await fake_request(i, d)

    t0 = time.perf_counter()
    await asyncio.gather(*(limited(i, d) for i, d in enumerate(delays)))
    t_cap = time.perf_counter() - t0

    print("observed seq (s):", round(t_seq, 3))
    print("observed parallel (s):", round(t_par, 3))
    print("observed cap=2 (s):", round(t_cap, 3))
    print("observed speedup parallel:", round(t_seq / t_par, 2))
    print("observed speedup cap=2:", round(t_seq / t_cap, 2))


asyncio.run(run_all())
```

The theoretical lines always print identically; your observed timings will vary slightly by machine and system load.

## Where this shows up in LLMs

Evaluation harnesses and RAG ingestion pipelines commonly issue dozens of embedding or completion requests using `asyncio.gather` behind a semaphore so they stay fast without hitting provider rate limits. Web servers that stream generated tokens handle hundreds of waiting client sockets on one event loop. Pure-Python data preprocessing that becomes CPU-bound moves to multiple processes or compiled libraries instead.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does asyncio speed up a batch of network API calls even though it runs on one thread?",
      "options": [
        "It disables the operating system scheduler",
        "Each coroutine yields at await so other requests run during network wait time",
        "It compiles Python loops into GPU kernels",
        "It splits Python bytecode across multiple CPU cores"
      ],
      "answer": 1,
      "explain": "Network calls spend most of their time waiting. Yielding at await lets the event loop overlap those waits on a single thread without needing extra CPU cores."
    },
    {
      "q": "In the worked example with delays [0.12, 0.08, 0.15, 0.05] and Semaphore(2), why is the theoretical total time 0.23 s instead of 0.15 s?",
      "options": [
        "The semaphore doubles every individual request delay",
        "Requests run strictly one after another inside a semaphore",
        "The semaphore drops the shortest request and retries it",
        "Request 3 waits until Request 2 finishes at 0.08 s, ending at 0.08 + 0.15 = 0.23 s"
      ],
      "answer": 3,
      "explain": "With two slots, Requests 1 and 2 start first. Request 2 finishes at 0.08 s, freeing a slot for Request 3 (0.15 s), so Request 3 finishes at 0.23 s. Request 4 runs on the other slot from 0.12 s to 0.17 s."
    },
    {
      "q": "Which approach is the best fit for heavy pure-Python CPU computation in standard CPython?",
      "options": [
        "Multiple processes via multiprocessing",
        "A single asyncio coroutine with no await statements",
        "Raising the number of threads in ThreadPoolExecutor",
        "Adding a semaphore with a limit of 1"
      ],
      "answer": 0,
      "explain": "In standard CPython, the GIL keeps multiple threads from executing Python bytecode in parallel. Separate processes each have their own interpreter, so CPU-bound work can run across cores."
    },
    {
      "q": "What happens if you launch 500 concurrent requests to a rate-limited API without a semaphore?",
      "options": [
        "Python automatically caps concurrency to 4 requests",
        "The requests finish strictly in sequential order",
        "You risk hitting rate-limit errors or opening too many sockets at once",
        "The total theoretical latency becomes negative"
      ],
      "answer": 2,
      "explain": "Unbounded asyncio.gather starts every coroutine immediately. A semaphore caps how many requests are in flight at one time to protect both your client and the remote API."
    }
  ]
}
```
