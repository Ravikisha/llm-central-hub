---
title: "Multithreading and synchronisation"
summary: "Multiple threads speed up CPU work by sharing memory, but data races corrupt shared state unless protected with mutexes, atomics, or careful partitioning."
---

A single CPU core can only run one instruction stream at a time, even when your machine has eight or sixteen cores sitting idle. Spawning threads lets a C++ program split work across cores, and every thread inside the same process shares the same memory. That sharing makes communication fast, yet it introduces a dangerous failure mode: two threads reading and updating the same variable at once can quietly erase each other's work.

Click "Step" in the sketch below to advance two threads that both try to add 1 to a shared counter `count`. Switch between "Race (no lock)" and "Mutex (serialised)" to see how interleaving loses an update even though both threads executed every line.

```p5
// @title Data race vs mutex-protected counter
// @height 340
// @caption Toggle between Race and Mutex, then click Step to trace each micro-operation.
function sketch(p, size) {
  var raceMode = true, step = 0;
  var raceSeq = [
    { t: "A", op: "read", msg: "Thread A reads count (0) into local reg A" },
    { t: "B", op: "read", msg: "Thread B reads count (0) into local reg B" },
    { t: "A", op: "add",  msg: "Thread A adds 1 locally -> reg A = 1" },
    { t: "B", op: "add",  msg: "Thread B adds 1 locally -> reg B = 1" },
    { t: "A", op: "write", msg: "Thread A writes reg A (1) back to count" },
    { t: "B", op: "write", msg: "Thread B writes reg B (1) over count (lost update!)" }
  ];
  var lockSeq = [
    { t: "A", op: "read", msg: "Thread A locks mutex and reads count (0)" },
    { t: "A", op: "add",  msg: "Thread A adds 1 locally -> reg A = 1" },
    { t: "A", op: "write", msg: "Thread A writes 1 to count and unlocks mutex" },
    { t: "B", op: "read", msg: "Thread B locks mutex and reads count (1)" },
    { t: "B", op: "add",  msg: "Thread B adds 1 locally -> reg B = 2" },
    { t: "B", op: "write", msg: "Thread B writes 2 to count and unlocks mutex" }
  ];
  function btns() {
    return [{ x: 24, y: 20, w: 120, h: 32 }, { x: 156, y: 20, w: 96, h: 32 }, { x: 264, y: 20, w: 176, h: 32 }];
  }
  function inR(mx, my, r) { return mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h; }
  function state() {
    var seq = raceMode ? raceSeq : lockSeq, count = 0, regA = "-", regB = "-";
    for (var i = 0; i < step; i++) {
      var s = seq[i];
      if (s.t === "A" && s.op === "read") { regA = count; }
      if (s.t === "A" && s.op === "add") { regA = regA + 1; }
      if (s.t === "A" && s.op === "write") { count = regA; }
      if (s.t === "B" && s.op === "read") { regB = count; }
      if (s.t === "B" && s.op === "add") { regB = regB + 1; }
      if (s.t === "B" && s.op === "write") { count = regB; }
    }
    return { seq: seq, count: count, regA: regA, regB: regB };
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () {
    var list = btns();
    if (inR(p.mouseX, p.mouseY, list[0]) && step < 6) { step++; }
    else if (inR(p.mouseX, p.mouseY, list[1])) { step = 0; }
    else if (inR(p.mouseX, p.mouseY, list[2])) { raceMode = !raceMode; step = 0; }
  };
  function setTone(kind, isStroke, alpha) {
    if (kind === "cobalt") {
      if (isStroke) { p.stroke(36, 70, 216); } else if (alpha) { p.fill(36, 70, 216, alpha); } else { p.fill(36, 70, 216); }
    } else if (kind === "teal") {
      if (isStroke) { p.stroke(14, 140, 122); } else if (alpha) { p.fill(14, 140, 122, alpha); } else { p.fill(14, 140, 122); }
    } else if (kind === "signal") {
      if (isStroke) { p.stroke(255, 79, 31); } else if (alpha) { p.fill(255, 79, 31, alpha); } else { p.fill(255, 79, 31); }
    } else {
      if (isStroke) { p.stroke(110, 118, 129); } else if (alpha) { p.fill(110, 118, 129, alpha); } else { p.fill(110, 118, 129); }
    }
  }
  p.draw = function () {
    p.background(250, 250, 251);
    p.textSize(13);
    var list = btns(), labels = ["Step (" + step + "/6)", "Reset", raceMode ? "Mode: Race (no lock)" : "Mode: Mutex"];
    var tones = ["cobalt", "muted", raceMode ? "signal" : "teal"];
    for (var k = 0; k < list.length; k++) {
      var b = list[k];
      setTone(tones[k], true); p.strokeWeight(1.5);
      setTone(tones[k], false, k === 1 ? 10 : 28);
      p.rect(b.x, b.y, b.w, b.h, 6);
      p.noStroke(); p.fill(20, 24, 31); p.textAlign(p.CENTER, p.CENTER);
      p.text(labels[k], b.x + b.w / 2, b.y + b.h / 2);
    }
    var st = state(), boxW = Math.min(180, (p.width - 96) / 3), y = 96, lost = step === 6 && st.count < 2;
    var boxes = [
      { x: 24, title: "Thread A", val: "reg A = " + st.regA, tone: "cobalt" },
      { x: p.width / 2 - boxW / 2, title: "Shared memory", val: "count = " + st.count, tone: lost ? "signal" : "teal" },
      { x: p.width - 24 - boxW, title: "Thread B", val: "reg B = " + st.regB, tone: "teal" }
    ];
    for (var j = 0; j < boxes.length; j++) {
      var bx = boxes[j];
      setTone(bx.tone, true); p.strokeWeight(2); setTone(bx.tone, false, 18);
      p.rect(bx.x, y, boxW, 84, 8);
      p.noStroke(); p.fill(20, 24, 31); p.textAlign(p.CENTER, p.CENTER);
      p.text(bx.title, bx.x + boxW / 2, y + 26);
      setTone(bx.tone, false); p.text(bx.val, bx.x + boxW / 2, y + 56);
    }
    var ty = 216, gap = (p.width - 72) / 5;
    p.stroke(20, 24, 31, 30);
    p.line(36, ty, p.width - 36, ty);
    for (var i = 0; i < 6; i++) {
      var dx = 36 + i * gap, active = i < step, ev = st.seq[i];
      p.noStroke();
      if (active && ev.t === "A") { p.fill(36, 70, 216); }
      else if (active) { p.fill(14, 140, 122); }
      else { p.fill(110, 118, 129); }
      p.circle(dx, ty, i === step - 1 ? 14 : 10);
      p.fill(20, 24, 31);
      p.textAlign(p.CENTER, p.TOP);
      p.text(ev.t + " " + ev.op, dx, ty + 12);
    }
    p.textAlign(p.LEFT, p.CENTER);
    if (lost) { p.fill(255, 79, 31); } else { p.fill(20, 24, 31); }
    p.text(step === 0 ? "Initial state: count is 0. Click Step to run the first operation." : st.seq[step - 1].msg, 24, 274);
    p.fill(110, 118, 129);
    var res = step === 6
      ? (st.count === 2 ? "Final count is 2 (expected 2). No update lost." : "Final count is 1 (expected 2). Thread B overwrote Thread A.")
      : "Expected final count after both threads finish: 2.";
    p.text(res, 24, 304);
  };
}
```

## Why threads collide

A single C++ statement like `count++` is rarely a single CPU instruction. Typically it becomes three separate steps: load `count` from memory into a register, add 1 inside the register, and store the result back. When two threads access the same memory location concurrently and at least one of them writes without synchronisation, the program has a **data race** (undefined behaviour in C++).

The sketch shows the simplest failure: both threads load `0`, compute `1`, and write `1`. One increment disappears forever, and the final value depends on timing rather than code logic.

## Core synchronisation tools

C++ offers three main ways to coordinate threads safely:

- **Mutex (`std::mutex` and `std::lock_guard`).** A mutex grants exclusive entry to a critical section. Only one thread can hold the lock at a time, so multi-step updates (like popping a request from a queue) never interleave.
- **Atomic (`std::atomic<T>`).** Hardware executes simple operations such as incrementing a counter or flipping a flag as one indivisible step, avoiding a full mutex lock.
- **Partitioning (avoid sharing).** The fastest synchronisation is no sharing at all inside the hot loop. Give each worker its own output slice or local accumulator, and merge results once at the end.

If a thread waits for work to arrive, use a **condition variable** so it sleeps instead of spinning in an empty loop and burning CPU. Also guard against **deadlock**: when two threads lock mutex A and mutex B in opposite orders, each waits forever for the other. Always lock multiple mutexes in a consistent global order, or use `std::scoped_lock`.

Even logically independent variables can slow each other down through **false sharing**. If two threads constantly write to separate counters sitting inside the same 64-byte cache line, that line bounces back and forth between CPU cores.

## Amdahl's law

Locks and final merge steps force part of the work to run serially. Amdahl's law gives the idealised speedup from $p$ threads when a fraction $s$ of the work cannot be parallelised:

$$
S(p) = \frac{1}{s + \dfrac{1 - s}{p}}
$$

Here $S(p)$ is the speedup relative to 1 thread, $s$ is the serial fraction (between 0 and 1), and $p$ is the number of threads. The formula ignores thread-creation and lock-contention overhead, so real speedups are lower. Even in this ideal model, speedup can never exceed $1 / s$.

## The worked example

First, imagine two threads each trying to increment a shared counter 1,000 times without a lock (2,000 increments total). Suppose roughly 35% of rounds overlap during the read-modify-write window (an illustrative overlap rate). In a seeded simulation of 1,000 rounds below, 346 rounds collide and lose one update each, leaving `1654` instead of `2000`.

Second, compare two designs for an illustrative 100 ms CPU preprocessing job:

- **Heavy lock ($s = 0.20$).** Threads spend 20 ms total waiting on a shared mutex and 80 ms working in parallel. Maximum theoretical speedup is $1 / 0.20 = 5.0\times$ (a 20.0 ms floor).
- **Partitioned ($s = 0.04$).** Each thread accumulates locally and spends only 4 ms merging results. Maximum theoretical speedup rises to $1 / 0.04 = 25.0\times$ (a 4.0 ms floor).

| Threads `p` | Speedup ($s = 0.20$) | Time (ms) | Speedup ($s = 0.04$) | Time (ms) |
|---|---|---|---|---|
| 1 | 1.000x | 100.0 | 1.000x | 100.0 |
| 2 | 1.667x | 60.0 | 1.923x | 52.0 |
| 4 | 2.500x | 40.0 | 3.571x | 28.0 |
| 8 | 3.333x | 30.0 | 6.250x | 16.0 |
| 16 | 4.000x | 25.0 | 10.000x | 10.0 |

Doubling threads from 8 to 16 trims only 5.0 ms off the heavy-lock design, because the 20 ms serial portion dominates. Cutting $s$ from `0.20` to `0.04` buys far more performance at 8 threads (16.0 ms) than throwing 16 threads at a contended lock (25.0 ms).

```cpp
// Not runnable here: mutex protects a queue; each thread accumulates locally.
#include <atomic>
#include <mutex>

std::atomic<int> completed{0};
std::mutex queue_mtx;

void worker_step(int local_sum, int* slot) {
  *slot = local_sum;                          // Partitioned write: no lock needed
  completed.fetch_add(1, std::memory_order_relaxed);
  std::lock_guard<std::mutex> guard(queue_mtx);
  // Push finished slot index onto shared queue safely here.
}
```

## Simulate races and Amdahl's law in Python

This Python block reproduces the single 6-step interleaving from the sketch, the 1,000-round overlap simulation, and every row of the Amdahl's law table above.

```python
import random

def run_race_step():
    shared = 0
    reg_a = shared          # A read
    reg_b = shared          # B read
    reg_a = reg_a + 1       # A add
    reg_b = reg_b + 1       # B add
    shared = reg_a          # A write
    shared = reg_b          # B write
    return shared

def run_mutex_step():
    shared = 0
    reg_a = shared          # A lock + read
    reg_a = reg_a + 1       # A add
    shared = reg_a          # A write + unlock
    reg_b = shared          # B lock + read
    reg_b = reg_b + 1       # B add
    shared = reg_b          # B write + unlock
    return shared

print("single interleaved increment:", run_race_step())
print("single mutex increment:", run_mutex_step())

rng = random.Random(0)
rounds = 1000
overlap_prob = 0.35
race_total = 0
safe_total = 0
collisions = 0
for _ in range(rounds):
    if rng.random() < overlap_prob:
        race_total += 1
        collisions += 1
    else:
        race_total += 2
    safe_total += 2

print(f"rounds={rounds} expected={2*rounds} collisions={collisions}")
print(f"race_total={race_total} lost={2*rounds - race_total} safe_total={safe_total}")

base_ms = 100.0
for s in (0.20, 0.04):
    print(f"serial_fraction={s:.2f} ceiling={round(1.0 / s, 3)}x")
    for p in (1, 2, 4, 8, 16):
        speedup = 1.0 / (s + (1.0 - s) / p)
        time_ms = base_ms / speedup
        print(f"  p={p:>2}: speedup={speedup:.3f}x time={time_ms:.1f}ms")
```

Expected output: `single interleaved increment: 1`, `single mutex increment: 2`, `race_total=1654 lost=346 safe_total=2000`, and speedup ceilings of `5.0x` for `s=0.20` (40.0 ms at `p=4`, 30.0 ms at `p=8`) and `25.0x` for `s=0.04` (28.0 ms at `p=4`, 16.0 ms at `p=8`).

## Where this shows up in LLMs

An LLM serving engine runs multiple CPU threads simultaneously for request scheduling, tokenisation, KV-cache allocation, and weight loading alongside GPU kernel launches. Mutexes protect shared request queues, atomics track shutdown flags and shared reference counts, and CPU inference kernels partition matrix rows across worker threads so cores rarely fight over the same lock or cache line.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why can two threads running count++ without synchronisation lose updates?",
      "options": [
        "C++ skips odd-numbered increments in multithreaded mode",
        "count++ compiles into separate read, add, and write steps that can interleave",
        "CPU threads cannot read the same memory address twice",
        "Mutexes always subtract one from shared counters"
      ],
      "answer": 1,
      "explain": "When both threads read the old value before either writes back, the second store overwrites the first thread's result."
    },
    {
      "q": "In the Amdahl's law worked example with serial fraction s = 0.20, what is the maximum theoretical speedup even with thousands of threads?",
      "options": [
        "10.0x",
        "20.0x",
        "25.0x",
        "5.0x"
      ],
      "answer": 3,
      "explain": "Speedup is bounded by 1 / s. When s = 0.20, 1 / 0.20 = 5.0x, because the 20 ms serial work never shrinks."
    },
    {
      "q": "Which approach avoids lock contention entirely inside a parallel reduction loop?",
      "options": [
        "Give each thread its own local accumulator and merge once at the end",
        "Lock a global mutex on every single element",
        "Store all thread counters adjacent to each other in one cache line",
        "Let threads write directly to one shared non-atomic float"
      ],
      "answer": 0,
      "explain": "Local accumulators remove sharing from the hot loop. Locking every element serialises the work, adjacent writes cause false sharing, and unsynchronised writes create a data race."
    },
    {
      "q": "How do you prevent deadlock when two threads must both acquire mutex A and mutex B?",
      "options": [
        "Unlock mutex A before reading its protected data",
        "Spawn a third thread to spin continuously",
        "Always acquire mutexes in the same fixed order (or use std::scoped_lock)",
        "Replace both mutexes with plain booleans"
      ],
      "answer": 2,
      "explain": "Deadlock happens when one thread holds A waiting for B while the other holds B waiting for A. A consistent locking order breaks the cycle."
    }
  ]
}
```
