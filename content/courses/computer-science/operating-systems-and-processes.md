---
title: "Operating systems and processes"
summary: "Processes isolate memory, threads share it to run work in parallel, and the scheduler switches between them under time and memory limits."
---

Every program you run competes with other programs for the same CPU cores, memory and network cards. The operating system sits in the middle, giving each program the illusion that it owns the machine while quietly slicing time and memory among them. Understanding those slices explains why some servers stall under load and why inference stacks split work across processes and threads.

Drag left and right in the sketch below to change the scheduler's time quantum from 2 ms to 20 ms. Watch the Gantt timeline redraw for three jobs (A needs 24 ms, B needs 6 ms, C needs 10 ms), with thin orange gaps marking 1 ms context switches. Small slices make short jobs finish sooner, yet too many switches burn CPU time on overhead.

```p5
// @title Round-robin scheduling and switch cost
// @height 310
// @caption Drag left and right to change the time quantum (2 to 20 ms).
function sketch(p, size) {
  var quantum = 4;
  var switchCost = 1;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    quantum = Math.round(p.constrain(p.map(p.mouseX, 24, p.width - 24, 2, 20), 2, 20));
  };
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      quantum = Math.round(p.constrain(p.map(p.mouseX, 24, p.width - 24, 2, 20), 2, 20));
    }
  };
  function simulate(q) {
    var rem = { A: 24, B: 6, C: 10 };
    var queue = ["A", "B", "C"];
    var segs = [];
    var done = {};
    var t = 0, last = null, switches = 0;
    while (queue.length > 0) {
      var name = queue.shift();
      if (last !== null && last !== name) {
        switches += 1;
        segs.push({ id: "SW", s: t, e: t + switchCost });
        t += switchCost;
      }
      var run = Math.min(q, rem[name]);
      segs.push({ id: name, s: t, e: t + run });
      t += run;
      rem[name] -= run;
      last = name;
      if (rem[name] > 0) { queue.push(name); } else { done[name] = t; }
    }
    var avgTurn = (done.A + done.B + done.C) / 3;
    return { segs: segs, total: t, switches: switches, util: 40 / t, avgTurn: avgTurn };
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var res = simulate(quantum);
    var L = 24, R = p.width - 24, W = R - L;
    var barY = 92, barH = 54;
    var scaleMax = Math.max(60, res.total);
    function X(t) { return L + (t / scaleMax) * W; }

    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Time quantum: " + quantum + " ms   |   Switches: " + res.switches + "   |   Total time: " + res.total + " ms", L, 20);
    p.fill(110, 118, 129);
    p.text("CPU utilisation: " + (res.util * 100).toFixed(1) + "%   |   Average turnaround: " + res.avgTurn.toFixed(2) + " ms", L, 44);

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= scaleMax; g += 10) {
      p.line(X(g), barY - 8, X(g), barY + barH + 10);
    }

    for (var i = 0; i < res.segs.length; i++) {
      var seg = res.segs[i];
      var sx = X(seg.s), sw = Math.max(2, X(seg.e) - sx);
      p.noStroke();
      if (seg.id === "A") { p.fill(36, 70, 216); }
      else if (seg.id === "B") { p.fill(14, 140, 122); }
      else if (seg.id === "C") { p.fill(20, 24, 31); }
      else { p.fill(255, 79, 31); }
      p.rect(sx, barY, sw, barH);
      if (seg.id !== "SW" && sw > 16) {
        p.fill(250, 250, 251);
        p.textAlign(p.CENTER, p.CENTER);
        p.text(seg.id, sx + sw / 2, barY + barH / 2);
      }
    }

    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (var t = 0; t <= scaleMax; t += 10) {
      p.text(t + " ms", X(t), barY + barH + 16);
    }

    var ly = 210;
    var items = [
      { label: "Process A (24 ms)", col: [36, 70, 216] },
      { label: "Process B (6 ms)", col: [14, 140, 122] },
      { label: "Process C (10 ms)", col: [20, 24, 31] },
      { label: "Context switch (1 ms)", col: [255, 79, 31] }
    ];
    for (var j = 0; j < items.length; j++) {
      var ix = L + (j % 2) * 200;
      var iy = ly + Math.floor(j / 2) * 28;
      p.fill(items[j].col[0], items[j].col[1], items[j].col[2]);
      p.rect(ix, iy + 2, 12, 12);
      p.fill(20, 24, 31);
      p.textAlign(p.LEFT, p.TOP);
      p.text(items[j].label, ix + 18, iy);
    }
  };
}
```

## The idea

A **process** is a running program with its own isolated virtual address space, open file descriptors and security permissions. Because virtual memory maps each process's addresses through a **page table** into physical RAM, a bug in one process cannot overwrite another process's heap. That isolation keeps crashes contained, yet creating processes and copying data between them is relatively expensive.

A **thread** is an execution path inside a process. Threads share the same heap and open files, while each keeps its own registers and call stack. Sharing memory makes communication fast, though it forces programmers to guard shared state with locks or message queues so two threads do not corrupt the same structure.

User programs cannot touch hardware directly. When a process reads a file, opens a socket or asks for memory, it issues a **system call** that transitions the CPU from user mode into privileged **kernel mode**. The kernel performs the action and returns control.

When more runnable threads exist than CPU cores, the scheduler interleaves them using a policy such as **round-robin**, where each task receives at most one **time quantum** before yielding. Switching between tasks requires a **context switch**: the kernel saves CPU registers, restores the next task's state and, across processes, swaps address-space mappings. That pause does no useful application work and can also cool CPU caches.

Memory and I/O shape throughput just as much as CPU time. If a thread performs **blocking I/O**, such as waiting for a network packet, the kernel parks that thread until data arrives. High-concurrency servers instead pair non-blocking sockets with kernel readiness notifications (often called an **event loop**), letting one thread juggle thousands of waiting connections without allocating a separate thread stack for each one.

## The formula

For $n$ jobs where job $i$ arrives at time $A_i$, needs CPU burst $B_i$ and finishes at time $C_i$, average turnaround time and CPU utilisation are:

$$
T_{\text{turn}} = \frac{1}{n} \sum_{i=1}^{n} (C_i - A_i), \qquad U = \frac{\sum_{i=1}^{n} B_i}{\sum_{i=1}^{n} B_i + s \cdot C_{\text{sw}}}
$$

Here $T_{\text{turn}}$ is the mean time from arrival to completion, $U$ is the fraction of elapsed time spent doing useful work, $s$ is the time cost of one context switch, and $C_{\text{sw}}$ is the total number of switches between distinct jobs. Waiting time for job $i$ is simply turnaround minus burst: $C_i - A_i - B_i$.

## The worked example

Consider an illustrative workload of three processes that all arrive at $t = 0$ in order A, B, C, with CPU bursts shown below and a context-switch cost of $s = 1$ ms. When only one unfinished process remains, the scheduler keeps running it without charging a switch between its consecutive slices.

| Process | Arrival (ms) | Burst (ms) | Completion, q = 4 ms | Completion, q = 10 ms |
|---|---|---|---|---|
| A | 0 | 24 | 48 | 43 |
| B | 0 | 6 | 22 | 17 |
| C | 0 | 10 | 35 | 28 |

With quantum $q = 4$ ms, the CPU runs slices A (0–4), B (5–9), C (10–14), A (15–19), B (20–22), C (23–27), A (28–32), C (33–35), and then finishes A with three consecutive slices (36–40, 40–44, 44–48). That causes $C_{\text{sw}} = 8$ context switches and stretches total time from $40$ ms to $48$ ms. Utilisation is $40 / 48 = 0.833$ (83.3%), average turnaround is $(48 + 22 + 35) / 3 = 35.0$ ms, and average waiting time is $(24 + 16 + 25) / 3 = 21.667$ ms.

Raising the quantum to $q = 10$ ms gives slices A (0–10), B (11–17), C (18–28), and A (29–43). Switches drop to $C_{\text{sw}} = 3$, total time drops to $43$ ms, and utilisation rises to $40 / 43 = 0.930$ (93.0%). Every process finishes sooner: average turnaround falls to $29.333$ ms and average waiting time falls to $16.0$ ms.

Memory overhead follows a similar pattern. Under illustrative defaults, giving 1,000 idle connections one thread each with a 1 MB stack reserves $1.0$ GB of virtual stack space, whereas tracking 1,000 coroutines with an 8 KB state object each uses $8.0$ MB.

## Code

This script reproduces the exact schedules, switch counts, utilisation and memory comparison.

```python
from collections import deque

def round_robin(processes, quantum, switch_cost):
    rem = {name: burst for name, arr, burst in processes}
    arrival = {name: arr for name, arr, burst in processes}
    burst_map = {name: burst for name, arr, burst in processes}
    q = deque(name for name, _, _ in processes)
    t, last, switches = 0, None, 0
    completion = {}
    while q:
        name = q.popleft()
        if last is not None and last != name:
            switches += 1
            t += switch_cost
        run = min(quantum, rem[name])
        t += run
        rem[name] -= run
        last = name
        if rem[name] > 0:
            q.append(name)
        else:
            completion[name] = t
    turnaround = {n: completion[n] - arrival[n] for n in completion}
    waiting = {n: turnaround[n] - burst_map[n] for n in completion}
    total_burst = sum(burst_map.values())
    return (
        completion, switches, t,
        total_burst / t,
        sum(turnaround.values()) / len(processes),
        sum(waiting.values()) / len(processes),
    )

procs = [("A", 0, 24), ("B", 0, 6), ("C", 0, 10)]
for q in (4, 10):
    comp, sw, total, util, avg_t, avg_w = round_robin(procs, q, switch_cost=1)
    print(f"q={q}: comp={comp}, sw={sw}, total={total}")
    print(f"     util={round(util, 3)}, avg_turn={round(avg_t, 3)}, avg_wait={round(avg_w, 3)}")

print("thread_mem_gb:", round(1000 * 1.0 / 1000, 3))
print("coroutine_mem_mb:", round(1000 * 8.0 / 1000, 3))
```

## Where this shows up in LLMs

API gateways for LLM products multiplex thousands of long-lived streaming connections on an event loop, because each connection spends most of its lifetime waiting for the next token over the network. CPU-heavy work such as batch tokenization or document parsing is pushed to separate worker processes (bypassing single-interpreter thread locks in runtimes like Python), while GPU kernels run asynchronously. When model weights or KV caches exceed physical RAM or GPU memory, virtual memory paging stalls throughput or triggers the operating system's out-of-memory killer to terminate the process.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which resource is isolated per process but shared across threads inside the same process?",
      "options": [
        "CPU register values during execution",
        "The thread call stack",
        "The virtual address space and heap",
        "The instruction pointer"
      ],
      "answer": 2,
      "explain": "Threads share the process's virtual address space, heap and open file descriptors, while each thread maintains its own registers, instruction pointer and stack."
    },
    {
      "q": "In the worked example with a 1 ms switch cost, why did raising the quantum from 4 ms to 10 ms raise CPU utilisation from 0.833 to 0.930?",
      "options": [
        "Fewer context switches reduced wasted overhead from 8 ms to 3 ms",
        "Process A's total burst shrunk when the quantum grew",
        "The scheduler skipped Process B at q = 10 ms",
        "Page tables stopped being used at q = 10 ms"
      ],
      "answer": 0,
      "explain": "Useful burst stayed 40 ms in both cases. Cutting context switches from 8 to 3 trimmed total elapsed time from 48 ms to 43 ms, raising 40/t from 0.833 to 0.930."
    },
    {
      "q": "Why do high-concurrency streaming servers prefer an event loop with non-blocking I/O over one thread per idle connection?",
      "options": [
        "Event loops bypass the operating system kernel completely",
        "Threads cannot open network sockets",
        "Non-blocking I/O eliminates network round-trip latency",
        "One thread can track many waiting sockets without allocating a stack for each"
      ],
      "answer": 3,
      "explain": "Waiting connections consume very little memory as state objects in an event loop, whereas reserving a fixed stack per thread multiplies memory cost across thousands of sockets."
    },
    {
      "q": "What happens when a user-space program needs to read a file or socket?",
      "options": [
        "It writes directly to the disk controller registers",
        "It issues a system call so the kernel performs the operation safely",
        "It disables virtual memory until the read finishes",
        "It doubles its time quantum automatically"
      ],
      "answer": 1,
      "explain": "Hardware access is restricted to kernel mode. A system call hands control to the kernel, which checks permissions, performs the I/O and returns the result."
    }
  ]
}
```
