---
title: "Memory and garbage collection in Python"
summary: "Python tracks object references to free memory promptly, runs a cyclic collector for loops, and saves RAM with compact NumPy arrays."
---

A long-running data loader or inference server can slowly run out of RAM even when you think old values are gone. Knowing how Python stores objects and decides when to free them makes those leaks easy to spot. It also explains why a NumPy array holds the same numbers in a fraction of the memory used by a Python list.

Click the three buttons at the bottom of the sketch to attach or detach names `a` and `b`, or to link nodes `x` and `y` in a cycle. Watch each node's reference count change, and notice what happens when `a` and `b` are removed while the cycle stays linked.

```p5
// @title Reference counts and unreachable cycles
// @height 330
// @caption Click the buttons to toggle names a and b or the cycle between x and y.
function sketch(p, size) {
  var hasA = true;
  var hasB = false;
  var hasCycle = true;
  var swept = false;
  var btns = [];

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function layoutButtons() {
    var w = Math.min(132, (p.width - 60) / 4);
    var gap = 10;
    var total = w * 4 + gap * 3;
    var startX = (p.width - total) / 2;
    var y = p.height - 52;
    btns = [
      { id: "a", x: startX, y: y, w: w, h: 32, label: hasA ? "Drop name a" : "Bind name a" },
      { id: "b", x: startX + (w + gap), y: y, w: w, h: 32, label: hasB ? "Drop name b" : "Bind name b" },
      { id: "c", x: startX + (w + gap) * 2, y: y, w: w, h: 32, label: hasCycle ? "Break cycle" : "Link cycle" },
      { id: "g", x: startX + (w + gap) * 3, y: y, w: w, h: 32, label: "Run GC sweep" }
    ];
  }

  p.mousePressed = function () {
    layoutButtons();
    for (var i = 0; i < btns.length; i++) {
      var b = btns[i];
      if (p.mouseX >= b.x && p.mouseX <= b.x + b.w && p.mouseY >= b.y && p.mouseY <= b.y + b.h) {
        if (b.id === "a") { hasA = !hasA; swept = false; }
        if (b.id === "b") { hasB = !hasB; swept = false; }
        if (b.id === "c") { hasCycle = !hasCycle; swept = false; }
        if (b.id === "g") {
          if (!hasA && !hasB && hasCycle) { swept = true; }
        }
      }
    }
  };

  function drawNode(x, y, label, count, state) {
    var col = state === "freed" ? [110, 118, 129] : (state === "cycle" ? [255, 79, 31] : [14, 140, 122]);
    p.stroke(col[0], col[1], col[2]);
    p.strokeWeight(2.5);
    p.fill(250, 250, 251);
    p.circle(x, y, 76);
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.CENTER, p.CENTER);
    p.text(label, x, y - 9);
    p.fill(col[0], col[1], col[2]);
    p.text("refs: " + count, x, y + 11);
  }

  p.draw = function () {
    p.background(250, 250, 251);
    layoutButtons();
    var cx = p.width / 2;
    var nx = cx - 105;
    var ny = cx + 105;
    var rowY = 148;
    var refX = (hasA ? 1 : 0) + (hasB ? 1 : 0) + (hasCycle && !swept ? 1 : 0);
    var refY = (hasCycle && !swept ? 1 : 0);
    var orphanCycle = !hasA && !hasB && hasCycle && !swept;
    var freed = swept || (refX === 0 && refY === 0);
    var stateX = freed ? "freed" : (orphanCycle ? "cycle" : "live");
    var stateY = (swept || refY === 0) ? "freed" : (orphanCycle ? "cycle" : "live");
    if (swept) { refX = 0; refY = 0; }

    p.strokeWeight(2);
    if (hasA) {
      p.stroke(36, 70, 216);
      p.line(nx - 58, 66, nx - 26, rowY - 28);
      p.noStroke(); p.fill(36, 70, 216); p.textAlign(p.CENTER, p.BOTTOM);
      p.text("name a", nx - 64, 62);
    }
    if (hasB) {
      p.stroke(36, 70, 216);
      p.line(nx + 58, 66, nx + 26, rowY - 28);
      p.noStroke(); p.fill(36, 70, 216); p.textAlign(p.CENTER, p.BOTTOM);
      p.text("name b", nx + 64, 62);
    }
    if (hasCycle && !swept) {
      p.stroke(orphanCycle ? 255 : 20, orphanCycle ? 79 : 24, orphanCycle ? 31 : 31);
      p.line(nx + 38, rowY - 12, ny - 38, rowY - 12);
      p.line(ny - 38, rowY + 12, nx + 38, rowY + 12);
      p.noStroke(); p.fill(110, 118, 129); p.textAlign(p.CENTER, p.CENTER);
      p.text("peer", cx, rowY - 26);
      p.text("peer", cx, rowY + 26);
    }

    drawNode(nx, rowY, "Node x", refX, stateX);
    drawNode(ny, rowY, "Node y", refY, stateY);

    var status = freed
      ? "Both objects are freed and memory is reclaimed."
      : (orphanCycle
        ? "Unreachable cycle: refcount stays 1 until GC sweeps."
        : "Reachable from active names, so both nodes stay alive.");
    p.noStroke(); p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.CENTER, p.CENTER);
    p.text(status, cx, p.height - 92);

    for (var i = 0; i < btns.length; i++) {
      var b = btns[i];
      p.stroke(20, 24, 31, 30); p.strokeWeight(1); p.fill(250, 250, 251);
      p.rect(b.x, b.y, b.w, b.h, 6);
      p.noStroke(); p.fill(20, 24, 31); p.textAlign(p.CENTER, p.CENTER);
      p.text(b.label, b.x + b.w / 2, b.y + b.h / 2);
    }
  };
}
```

## Names, references and cycles

In Python, a variable is a label attached to an object in memory, not a box that copies the value. When you run `b = a`, both names point to the same object, and its **reference count** rises by one.

Standard CPython frees an object the instant its reference count drops to zero. That makes cleanup predictable for ordinary lists, dicts and tensors. Notice in the sketch that dropping both `a` and `b` frees `Node x` and `Node y` immediately when there is no cycle between them.

A **reference cycle** breaks that simple rule. If `x.peer = y` and `y.peer = x`, each node holds a reference to the other. Deleting `a` and `b` leaves both nodes unreachable from your program, yet each still has a reference count of 1. CPython solves this with a **cyclic garbage collector** (`gc` module) that periodically finds closed groups of container objects nothing else can reach and reclaims them.

Memory leaks in Python usually happen without cycles. Keeping old prompts, gradients or callback objects inside a global list or unbounded cache keeps their reference count above zero, so neither mechanism can free them. A **weak reference** (`weakref.ref`) lets you observe or cache an object without increasing its reference count.

## Compact arrays versus lists

Reference counting works on every Python object, and every object carries metadata such as its type and reference count. A Python list of numbers stores an array of pointers to separate number objects scattered across memory. A NumPy array packs the raw values side by side in one contiguous buffer:

$$
B = n \cdot s
$$

Here $B$ is the raw buffer size in bytes, $n$ is the number of elements, and $s$ is the byte width of one element (8 bytes for `float64`, 4 bytes for `float32`). That layout avoids per-element headers and lets CPU code scan values sequentially.

## Worked example

Consider three checks run on one machine (64-bit Windows build; exact header sizes vary across platforms and Python builds):

1. **Reference count trace.** Create `a = [1, 2, 3]`. Calling `sys.getrefcount(a)` reports `2` because passing `a` into `getrefcount` adds one temporary reference. After `b = a`, the count is `3`. Putting `a` inside `c = [a]` raises it to `4`. Running `del b` lowers it to `3`, and `del c` returns it to `2`.
2. **Reclaiming a cycle.** Link two `Node` objects `n1` and `n2` to each other, keep weak references `w1` and `w2`, and run `del n1, n2`. Right after deletion, `w1() is not None` and `w2() is not None` are both `True`, because the cycle keeps both alive. Calling `gc.collect()` reports `2` objects collected, and both weak references turn `None` (`False` for alive).
3. **Footprint of 1,000 floats.** A NumPy `float64` buffer holds $1000 \times 8 = 8{,}000$ raw bytes (`8,112` bytes including the small array header from `sys.getsizeof`). A `float32` array holds $1000 \times 4 = 4{,}000$ raw bytes (`4,112` total). A Python list holding 1,000 floats uses `8,856` bytes for the list header and pointer array, plus `24` bytes for each float object:

| Container (1,000 floats) | Calculation | Total bytes | Relative to `float64` |
|---|---|---|---|
| Python `list` of `float` | $8{,}856 + 1000 \times 24$ | 32,856 | 4.05x |
| NumPy `float64` | header + $1000 \times 8$ | 8,112 | 1.00x |
| NumPy `float32` | header + $1000 \times 4$ | 4,112 | 0.51x |

Relative to the `float32` array, the Python list takes `7.99x` as much memory for the same 1,000 numbers.

## Code

This reproduces the reference count trace, the cyclic collection check, and the byte counts from the table.

```python
import gc
import sys
import weakref
import numpy as np

# 1. Reference counting on a plain list
a = [1, 2, 3]
r1 = sys.getrefcount(a)  # includes 1 temporary reference from getrefcount
b = a
r2 = sys.getrefcount(a)
c = [a]
r3 = sys.getrefcount(a)
del b
r4 = sys.getrefcount(a)
del c
r5 = sys.getrefcount(a)
print("refcounts:", r1, r2, r3, r4, r5)


# 2. A reference cycle that refcounting alone cannot clear
class Node:
    def __init__(self, name):
        self.name = name
        self.peer = None


n1 = Node("x")
n2 = Node("y")
n1.peer = n2
n2.peer = n1
w1 = weakref.ref(n1)
w2 = weakref.ref(n2)

gc.collect()  # clear any unrelated garbage first
del n1, n2
print("alive right after del:", w1() is not None, w2() is not None)
collected = gc.collect()
print("objects collected:", collected)
print("alive after gc.collect:", w1() is not None, w2() is not None)

# 3. Memory footprint: 1,000 floats in a Python list vs NumPy arrays
n = 1000
py_list = [float(i) for i in range(n)]
list_header = sys.getsizeof(py_list)
float_bytes = sys.getsizeof(py_list[0])
list_total = list_header + n * float_bytes

arr64 = np.arange(n, dtype=np.float64)
arr32 = np.arange(n, dtype=np.float32)
print("list header bytes:", list_header)
print("single float bytes:", float_bytes)
print("list + floats total:", list_total)
print("numpy float64 nbytes:", arr64.nbytes, "getsizeof:", sys.getsizeof(arr64))
print("numpy float32 nbytes:", arr32.nbytes, "getsizeof:", sys.getsizeof(arr32))
print("ratio list_total / np64_getsizeof:", round(list_total / sys.getsizeof(arr64), 2))
print("ratio list_total / np32_getsizeof:", round(list_total / sys.getsizeof(arr32), 2))
```

Your exact header byte sizes may differ slightly on another operating system or build, but the order of values (`2 3 4 3 2`), the `2` collected cycle objects, and the roughly 4x to 8x gap between lists and NumPy arrays hold.

## Where this shows up in LLMs

Training loops and evaluation scripts leak memory quickly when someone accidentally appends tensors or response objects to a list outside the loop, keeping every reference alive. Custom hooks and graph objects can also form reference cycles that delay freeing scarce memory until a collection pass runs. Storing embeddings and weights in contiguous low-precision arrays avoids per-object headers and keeps multi-gigabyte models within hardware limits.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "After creating a = [1, 2, 3], why does sys.getrefcount(a) return 2 instead of 1?",
      "options": [
        "Lists always store a backup reference to themselves",
        "Python doubles reference counts for mutable objects",
        "The call to sys.getrefcount holds one temporary reference to its argument",
        "The garbage collector reserves one permanent slot per list"
      ],
      "answer": 2,
      "explain": "Passing a into sys.getrefcount binds a temporary parameter reference for the duration of the call, adding 1 to the count. Only the name a keeps the list alive once the call returns."
    },
    {
      "q": "Two Node objects point to each other through self.peer, and no external variable points to either. What happens right after del n1, n2?",
      "options": [
        "Both stay alive with a reference count of 1 until cyclic garbage collection runs",
        "Both are freed immediately because neither has a variable name",
        "Only n1 is freed and n2 stays alive",
        "Python raises a ReferenceError"
      ],
      "answer": 0,
      "explain": "Each node still holds a reference to the other, so neither count reaches zero on del alone. CPython's cyclic collector finds and frees unreachable cycles later."
    },
    {
      "q": "In the worked example, about how many times more memory does a Python list of 1,000 floats use than a NumPy float32 array?",
      "options": [
        "About 1x (nearly identical)",
        "About 2x",
        "About 4x",
        "About 8x"
      ],
      "answer": 3,
      "explain": "The Python list plus 1,000 float objects took 32,856 bytes versus 4,112 bytes for the NumPy float32 array, a ratio of 7.99x. About 4x is the comparison against float64, not float32."
    },
    {
      "q": "What is the main advantage of a weak reference (weakref.ref)?",
      "options": [
        "It compresses the target object in memory",
        "It lets you refer to an object without preventing Python from freeing it",
        "It pins the object so garbage collection never moves it",
        "It converts a list into a NumPy array automatically"
      ],
      "answer": 1,
      "explain": "A weak reference does not increment the object's reference count, which makes it useful for caches and checking whether an object was actually freed."
    }
  ]
}
```
