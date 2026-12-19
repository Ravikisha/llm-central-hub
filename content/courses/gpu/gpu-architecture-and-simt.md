---
title: "GPU architecture and SIMT execution"
summary: "A GPU runs thousands of simple threads in lockstep groups of 32, so branches and memory access patterns decide its speed."
---

A CPU is built to make one thread finish as fast as possible. A GPU is built to make thousands of threads finish together. That design choice explains most of what makes GPU code fast or slow. It also explains why an `if` inside a loop can halve your speed even when the program computes the same numbers.

Drag across the strip below. The 32 lanes (the threads of one group, called a warp) split into two halves, and each half takes a different branch. Watch how the instruction count changes.

```p5
// @title Warp divergence: one branch, two passes
// @height 340
// @caption Drag across the strip to move the split between path A and path B. Watch the instruction issues and the share of lanes doing useful work.
function sketch(p, size) {
  var split = 16;
  var x0 = 30;
  function cellW() { return (p.width - 60) / 32; }
  function setSplit() {
    split = p.constrain(Math.round((p.mouseX - x0) / cellW()), 0, 32);
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = setSplit;
  p.mouseDragged = setSplit;
  function strip(y, isLit) {
    var w = cellW();
    for (var i = 0; i < 32; i++) {
      var c = isLit(i);
      if (c) p.fill(c[0], c[1], c[2]);
      else p.fill(20, 24, 31, 18);
      p.rect(x0 + i * w + 1, y, w - 2, 26, 3);
    }
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var cobalt = [36, 70, 216], teal = [14, 140, 122];
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.text("Lanes 0 to " + (split - 1) + " take path A. Lanes " + split + " to 31 take path B.", x0, 24);
    p.fill(110, 118, 129);
    p.text("The 32 lanes of one warp, coloured by the path they take", x0, 62);
    strip(70, function (i) { return i < split ? cobalt : teal; });
    if (split > 0) {
      p.fill(110, 118, 129);
      p.text("Pass 1: path A runs, only its lanes are active", x0, 128);
      strip(136, function (i) { return i < split ? cobalt : null; });
    }
    if (split < 32) {
      p.fill(110, 118, 129);
      p.text("Pass 2: path B runs, only its lanes are active", x0, 194);
      strip(202, function (i) { return i >= split ? teal : null; });
    }
    var groups = (split > 0 ? 1 : 0) + (split < 32 ? 1 : 0);
    var issues = groups * 10;
    var useful = 100 / groups;
    p.noStroke();
    p.fill(20, 24, 31);
    p.text("Instruction issues: " + issues + " (a uniform warp issues 10)", x0, 268);
    p.text("Lane slots doing useful work: " + useful.toFixed(0) + " percent", x0, 292);
  };
}
```

## Two designs for two goals

A CPU core is a large, clever machine. It has deep caches, predicts which way each branch will go, and reorders instructions to keep itself busy. A typical CPU has a few cores, and each one is built to finish a single thread quickly. This is a design for **latency**: how long one piece of work takes.

A GPU takes the opposite bet. Each core is small and simple, and the chip holds a very large number of them. Caches per core are small, and control logic is limited. The goal is **throughput**: how much total work finishes per second. No real chip figures are quoted here. Many simple units win when the work splits into many independent pieces, such as one piece per element of a large matrix.

## SIMT: one instruction, many threads

The GPU execution model is called **SIMT**, short for single instruction, multiple threads. The hardware groups threads into **warps**. In NVIDIA hardware, which is the vocabulary used in this course, a warp has 32 threads. The warp shares one instruction fetch and one decode. Each thread still has its own registers and its own data, so each thread computes on different numbers.

The 32 threads of a warp are called **lanes**. When the warp issues an instruction such as "add two registers", every lane performs that add on its own pair of values in the same cycle. Sharing one instruction stream keeps each lane small.

## Streaming multiprocessors

A GPU is organised into **streaming multiprocessors**, usually called SMs. An SM is a block of hardware that holds many lanes, a large register file, some shared memory, and one or more warp schedulers. The scheduler picks a ready warp each cycle and issues its next instruction. A GPU contains many SMs, and each SM can hold many warps at once. The exact counts differ by chip, and these are illustrative only.

## Warp divergence

Lanes in one warp run the same instruction, so what happens when an `if` splits them? The warp cannot run two instructions at once. Instead, the hardware runs one side of the branch with the lanes that took it active and the others masked off. Then it runs the other side with the first group masked off. The two passes happen one after the other. This is **warp divergence**.

The cost is simple to state. If every lane takes the same side, the warp runs one path. If the lanes split, the warp runs both paths, and the total instruction count grows with the number of distinct paths taken. In this simple model, the issues for a warp are

$$T_{\text{warp}} = \sum_{p \in \text{paths}} L_p$$

where $T_{\text{warp}}$ is the number of instruction issues, the sum runs over each distinct path $p$ that any lane takes, and $L_p$ is the number of instructions on that path. The real hardware schedules divergent paths with more flexibility than this, but the basic cost of running both sides is real. Divergence does not change the answer the program produces. It only makes the warp slower, because some lanes sit idle during each pass.

## Latency hiding by switching warps

Reading from global memory is slow. The data may take hundreds of cycles to arrive (an illustrative figure). A single warp that stops to wait would leave the SM idle for that time. The GPU avoids this by keeping many warps resident. When one warp is waiting on memory, the scheduler switches to another warp that is ready to run. With enough warps, the waits overlap and the arithmetic units stay busy. This is called **latency hiding**, and it is the reason a GPU wants far more threads than it has lanes.

## The memory hierarchy

GPU memory has layers, like the CPU, but the layers are arranged for many threads at once. Each layer is faster and smaller than the one below it.

- **Registers** belong to one thread. They are the fastest storage on the chip.
- **Shared memory** is on chip and shared by all threads of one block. The programmer controls what goes into it.
- **L2 cache** is on chip and shared across the whole GPU.
- **Global memory** is the large off-chip memory, built from DRAM or HBM. It holds the program's arrays and tensors, and it is the slowest layer.

A fast kernel moves data down this stack once, then reuses it from the faster layers many times.

## The worked example: a branch that splits a warp

Take a branch with an `if` and an `else`. Each side has 10 instructions.

- **Uniform warp.** All 32 lanes take the `if` side. The warp issues 10 instructions. Every lane is busy, so lane utilisation is 100 percent.
- **Split warp.** Lanes 0 to 15 take the `if` side and lanes 16 to 31 take the `else` side. The warp issues 10 instructions for the first pass and 10 for the second, a total of 20. Each pass has only 16 active lanes, so the warp uses 16 of its 32 lane slots in each pass. Utilisation is 50 percent.

The split warp costs twice the instruction issues of the uniform warp, for the same amount of useful work. The Python block below counts these cases, including a split by odd and even lanes, which also costs 20 issues.

```python
WARP = 32
PATH_LEN = {"A": 10, "B": 10}

def warp_issues(lane_paths):
    # One pass per distinct path taken by the lanes
    issues = 0
    for p in sorted(set(lane_paths)):
        issues += PATH_LEN[p]
    return issues

uniform_A = ["A"] * WARP
uniform_B = ["B"] * WARP
half = ["A"] * 16 + ["B"] * 16
parity = ["A" if lane % 2 == 0 else "B" for lane in range(WARP)]

cases = [("all lanes take A", uniform_A),
         ("all lanes take B", uniform_B),
         ("first half A, second half B", half),
         ("even lanes A, odd lanes B", parity)]
base = warp_issues(uniform_A)
for name, lanes in cases:
    n = warp_issues(lanes)
    print(f"{name}: issues {n}, slowdown vs uniform {n / base:.1f}x")

useful = 16 * 10 + 16 * 10
slots = warp_issues(half) * WARP
print("half-split lane utilisation:", round(useful / slots * 100, 1), "percent")
print("uniform lane utilisation:", round(WARP * 10 / (warp_issues(uniform_A) * WARP) * 100, 1), "percent")
```

Expected output:

```text
all lanes take A: issues 10, slowdown vs uniform 1.0x
all lanes take B: issues 10, slowdown vs uniform 1.0x
first half A, second half B: issues 20, slowdown vs uniform 2.0x
even lanes A, odd lanes B: issues 20, slowdown vs uniform 2.0x
half-split lane utilisation: 50.0 percent
uniform lane utilisation: 100.0 percent
```

The two uniform cases cost the same, because only one path runs. The two split cases cost double, whichever lanes take which side.

## Where this shows up in LLMs

Most LLM work on GPUs is matrix multiplication, attention and normalisation, and each runs as a kernel over thousands of threads. Those kernels are written to keep every lane of a warp on the same path, and to stage data in shared memory so that global memory is read as few times as possible. Code that branches on per-token conditions, such as variable-length sequences or masking, can suffer divergence unless it is arranged so that neighbouring lanes take the same path.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why can 32 threads in a warp share one instruction stream?",
      "options": [
        "Each thread has its own instruction decoder",
        "One fetch and decode serves all 32 lanes, which keeps the per-lane hardware small",
        "The threads run on 32 separate chips",
        "The compiler removes every branch before the code runs"
      ],
      "answer": 1,
      "explain": "SIMT shares one fetch and decode across the warp, so the lanes can be simple. Separate decoders per thread would remove the saving that makes the design work."
    },
    {
      "q": "A branch has 10 instructions on each side and splits a warp exactly in half. How many instruction issues does the warp need, compared with a uniform warp?",
      "options": [
        "10 issues, the same as uniform",
        "15 issues",
        "20 issues, twice the uniform count",
        "40 issues, four times the uniform count"
      ],
      "answer": 2,
      "explain": "Both paths run, one pass each, so 10 plus 10 gives 20. The 15 answer averages the two sides, which the hardware does not do: each pass costs the full length of its path."
    },
    {
      "q": "Why does a GPU keep many more warps resident than it has lanes?",
      "options": [
        "To switch to another ready warp while one waits on a slow memory read",
        "Because each thread needs its own copy of the GPU clock",
        "To make each individual thread run more slowly",
        "Because CPUs need fewer threads to be fast"
      ],
      "answer": 0,
      "explain": "Memory reads take many cycles, so spare warps fill the wait and keep the arithmetic units busy. The other answers do not describe how latency is hidden."
    },
    {
      "q": "Which memory layer is on chip and shared by all threads of one block?",
      "options": [
        "Global memory",
        "Host RAM on the CPU side",
        "Each thread's registers only",
        "Shared memory"
      ],
      "answer": 3,
      "explain": "Shared memory is the on-chip layer that a block of threads uses together. Global memory is off chip, and registers are private to one thread."
    }
  ]
}
```
