---
title: "Memory allocators for tensors"
summary: "Arena allocators replace repeated malloc calls with one slab and an aligned cursor that allocates tensors in constant time."
---

Calling `malloc` and `free` for every intermediate tensor inside a neural network forward pass wastes time. A general-purpose allocator searches free lists, guards shared state with locks, and can leave scattered gaps that prevent larger requests from fitting later. An arena allocator replaces all of that bookkeeping with one contiguous slab and a single moving cursor.

Drag left and right in the sketch below to change the byte alignment `A` across 1, 8, 16, 32 and 64 bytes for a 256-byte arena serving four tensor requests (30, 50, 20 and 60 bytes). Blue blocks hold the requested bytes, orange gaps show alignment padding, and the open tail is remaining free capacity.

```p5
// @title Bump arena packing and alignment padding
// @height 340
// @caption Drag left and right to change alignment A (1, 8, 16, 32, or 64 bytes) inside a 256-byte arena.
function sketch(p, size) {
  var aligns = [1, 8, 16, 32, 64];
  var alignIdx = 3;
  var requests = [30, 50, 20, 60];
  var capacity = 256;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function updateAlign() {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      alignIdx = Math.round(p.constrain(p.map(p.mouseX, 36, p.width - 36, 0, aligns.length - 1), 0, aligns.length - 1));
    }
  }

  p.mouseDragged = updateAlign;
  p.mousePressed = updateAlign;

  p.draw = function () {
    p.background(250, 250, 251);
    var A = aligns[alignIdx];
    var offset = 0;
    var blocks = [];
    var totalPad = 0;
    var payload = 0;

    for (var i = 0; i < requests.length; i++) {
      var sz = requests[i];
      var aligned = (offset + A - 1) & ~(A - 1);
      var pad = aligned - offset;
      var end = aligned + sz;
      blocks.push({ idx: i + 1, raw: offset, start: aligned, pad: pad, size: sz, end: end });
      totalPad += pad;
      payload += sz;
      offset = end;
    }

    var L = 28;
    var R = p.width - 28;
    var barW = R - L;
    var barY = 112;
    var barH = 66;

    function X(b) {
      return L + (b / capacity) * barW;
    }

    p.noStroke();
    p.textSize(13);
    p.textAlign(p.LEFT, p.CENTER);
    p.fill(20, 24, 31);
    p.text("Arena capacity: " + capacity + " B   |   Alignment A = " + A + " B", L, 28);
    p.fill(36, 70, 216);
    p.text("Payload: " + payload + " B   |   High-water mark: " + offset + " B (" + (100 * offset / capacity).toFixed(1) + "%)", L, 52);
    p.fill(255, 79, 31);
    p.text("Padding waste: " + totalPad + " B   |   Free tail: " + (capacity - offset) + " B", L, 74);

    p.fill(250, 250, 251);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.rect(L, barY, barW, barH, 3);

    for (var j = 0; j < blocks.length; j++) {
      var blk = blocks[j];
      if (blk.pad > 0) {
        p.noStroke();
        p.fill(255, 79, 31);
        p.rect(X(blk.raw), barY, Math.max(2, X(blk.start) - X(blk.raw)), barH);
      }
      if (j % 2 === 0) {
        p.fill(36, 70, 216);
      } else {
        p.fill(14, 140, 122);
      }
      p.stroke(250, 250, 251);
      p.strokeWeight(1);
      p.rect(X(blk.start), barY, X(blk.end) - X(blk.start), barH);

      var midX = (X(blk.start) + X(blk.end)) / 2;
      p.noStroke();
      p.fill(250, 250, 251);
      p.textAlign(p.CENTER, p.CENTER);
      p.text("T" + blk.idx, midX, barY + barH / 2 - 8);
      p.text(blk.size + "B", midX, barY + barH / 2 + 10);

      p.fill(110, 118, 129);
      p.textAlign(p.CENTER, p.TOP);
      p.text(blk.start, X(blk.start), barY + barH + 8);
    }

    p.noStroke();
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.TOP);
    p.text(capacity, R, barY + barH + 8);

    var tableY = barY + barH + 44;
    p.textAlign(p.LEFT, p.TOP);
    for (var m = 0; m < blocks.length; m++) {
      var row = blocks[m];
      p.fill(20, 24, 31);
      p.text(
        "T" + row.idx + ": " + row.size + " B at offset " + row.start + " (pad " + row.pad + " B, ends at " + row.end + ")",
        L,
        tableY + m * 20
      );
    }

    p.fill(110, 118, 129);
    p.text("Blue/teal: tensor payload. Orange: alignment padding.", L, tableY + 90);
  };
}
```

## Arena allocators and alignment

An arena (or bump) allocator requests one big buffer from the operating system once at startup and keeps an integer `offset` cursor starting at zero. Each allocation rounds `offset` up to the required alignment, hands back `base + aligned`, and moves `offset` to `aligned + size`. That takes constant $O(1)$ time with zero locks and zero metadata headers per tensor.

Hardware cares about alignment. Vector instructions (SIMD) and cache lines align neatly to power-of-two boundaries such as 16, 32 or 64 bytes. Rounding the start offset up guarantees each tensor begins on a clean boundary, at the cost of a small padding gap after the previous tensor. That small gap is internal padding waste. By contrast, external fragmentation happens when general-purpose allocators free scattered blocks whose total free bytes are large enough, yet no single contiguous gap fits the next tensor.

The trade-off is lifetime flexibility. A bump arena cannot free tensor 2 in the middle while tensor 3 and tensor 4 are still alive. Instead, you call `reset()` once the whole forward pass finishes and set `offset = 0` in one instruction. When buffers have different lifetimes, systems pair arenas with fixed-size block pools (free lists) that return freed slots without fragmenting the slab. In practice, many inference engines keep one scratchpad arena per worker thread so parallel requests never contend on a global allocator lock.

## The align-up formula

$$
\text{aligned} = \left\lceil \frac{\text{offset}}{A} \right\rceil \cdot A
$$

When $A$ is a power of two (such as 16, 32 or 64), C++ code replaces the division and ceiling with a fast bitmask:

$$
\text{aligned} = (\text{offset} + A - 1) \mathbin{\&} \neg(A - 1)
$$

Here $\text{offset}$ is the current byte cursor inside the arena, $A$ is the requested alignment boundary in bytes, and $\text{aligned}$ is the starting byte offset of the new tensor. The padding gap left behind is $\text{pad} = \text{aligned} - \text{offset}$.

```cpp
// Not runnable here: minimal constant-time bump arena in C++.
#include <cstddef>
#include <cstdint>

struct Arena {
  uint8_t* base;
  std::size_t capacity;
  std::size_t offset = 0;

  void* alloc(std::size_t size, std::size_t align) {
    std::size_t aligned = (offset + align - 1) & ~(align - 1);
    if (aligned + size > capacity) {
      return nullptr;  // out of arena space
    }
    offset = aligned + size;
    return base + aligned;
  }

  void reset() { offset = 0; }
};
```

## The worked example

Trace four illustrative tensor requests of sizes 30, 50, 20 and 60 bytes inside a 256-byte arena at alignment $A = 32$ bytes:

| Request | Size | Raw offset | Aligned start | Padding | End offset |
|---|---|---|---|---|---|
| T1 | 30 B | 0 | 0 | 0 B | 30 |
| T2 | 50 B | 30 | 32 | 2 B | 82 |
| T3 | 20 B | 82 | 96 | 14 B | 116 |
| T4 | 60 B | 116 | 128 | 12 B | 188 |

The useful payload is $30 + 50 + 20 + 60 = 160$ bytes, and alignment padding adds $0 + 2 + 14 + 12 = 28$ bytes. The high-water mark reaches 188 bytes out of 256 (73.4% of the arena), leaving 68 bytes free in the tail. A follow-up request for 80 bytes at alignment 32 returns `None` because $192 + 80 = 272 > 256$. The overhead ratio is $188 / 160 = 1.175$.

Now compare all four alignments for the exact same requests:

| Alignment $A$ | High-water mark | Total padding | Ratio (high-water / payload) |
|---|---|---|---|
| 1 B | 160 B | 0 B | 1.0 |
| 16 B | 188 B | 28 B | 1.175 |
| 32 B | 188 B | 28 B | 1.175 |
| 64 B | 252 B | 92 B | 1.575 |

For these tiny requests, 64-byte alignment wastes 92 bytes out of 252 (more than half as much again as the payload). On real tensors holding megabytes, a few dozen bytes of padding per tensor is negligible, so 64-byte alignment is practically free.

## Simulating the arena in Python

This block implements the exact `Arena` logic over a NumPy `uint8` buffer, prints the trace at `align = 32`, tests overflow and `reset()`, compares alignments 1, 16, 32 and 64, and compares creating fresh small arrays against slicing a preallocated slab (labelled machine-dependent).

```python
import time
import numpy as np

class Arena:
    def __init__(self, capacity):
        self.buf = np.zeros(capacity, dtype=np.uint8)
        self.capacity = capacity
        self.offset = 0

    def alloc(self, size, align):
        if align <= 0 or (align & (align - 1)) != 0:
            raise ValueError("align must be a power of two")
        aligned = (self.offset + align - 1) & ~(align - 1)
        pad = aligned - self.offset
        end = aligned + size
        if end > self.capacity:
            return None
        self.offset = end
        return aligned, pad, end

    def reset(self):
        self.offset = 0

requests = [30, 50, 20, 60]
capacity = 256
payload = sum(requests)

print("=== Detailed trace at align = 32 ===")
arena = Arena(capacity)
total_pad = 0
for idx, size in enumerate(requests, start=1):
    res = arena.alloc(size, 32)
    start, pad, end = res
    total_pad += pad
    print(f"req {idx} ({size}B): start={start}, pad={pad}, end={end}")
print(f"payload={payload}B, total_pad={total_pad}B, high_water={arena.offset}B, free={capacity - arena.offset}B")
print(f"utilization={round(100.0 * arena.offset / capacity, 1)}%, overhead_ratio={round(arena.offset / payload, 3)}")

# Overflow test
overflow = arena.alloc(80, 32)
print("overflow alloc(80, 32):", overflow)

# Reset test
arena.reset()
print("after reset offset:", arena.offset)

print("=== Alignment comparison ===")
for align in (1, 16, 32, 64):
    a = Arena(capacity)
    ok = True
    pad_sum = 0
    for size in requests:
        res = a.alloc(size, align)
        if res is None:
            ok = False
            break
        pad_sum += res[1]
    if ok:
        print(f"align={align:>2}: high_water={a.offset:>3}B, pad={pad_sum:>3}B, ratio={round(a.offset / payload, 3)}")
    else:
        print(f"align={align:>2}: OVERFLOW at offset {a.offset}B")

# Machine-dependent timing: many fresh allocations vs slicing one preallocated buffer
n_ops = 5000
slab = np.zeros(n_ops * 16, dtype=np.float32)

t0 = time.perf_counter()
total_a = 0
for _ in range(n_ops):
    buf = np.empty(16, dtype=np.float32)
    total_a += buf.size
t_fresh = (time.perf_counter() - t0) * 1000.0

t0 = time.perf_counter()
total_b = 0
cursor = 0
for _ in range(n_ops):
    buf = slab[cursor:cursor + 16]
    cursor += 16
    total_b += buf.size
t_arena = (time.perf_counter() - t0) * 1000.0

print(f"machine-dependent ms ({n_ops} slices): fresh_alloc={round(t_fresh, 3)}, arena_slice={round(t_arena, 3)}, ratio={round(t_fresh / max(t_arena, 1e-9), 2)}x")
```

## Where this shows up in LLMs

Inference runtimes preallocate scratchpad arenas for temporary activations inside a forward pass so decoding tokens never hits `malloc` on the hot path. For long-lived KV caches whose sequences arrive and finish at different times, serving engines use fixed-size block pools (paged attention) so freed blocks can be reused immediately without fragmenting memory.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Using the bitmask formula with offset = 30 and alignment A = 32, what is the aligned start offset?",
      "options": ["30", "31", "64", "32"],
      "answer": 3,
      "explain": "(30 + 31) & ~31 = 61 & ~31 = 32, leaving 2 bytes of padding after offset 30. Rounding up to 64 would skip an entire 32-byte block unnecessarily."
    },
    {
      "q": "What is the main limitation of a simple bump arena allocator?",
      "options": [
        "It cannot align pointers to powers of two",
        "It cannot free a single middle tensor early before resetting",
        "It requires a mutex lock on every allocation",
        "It only works for integer arrays"
      ],
      "answer": 1,
      "explain": "Because an arena only tracks one moving cursor, it reclaims space all at once with reset(). Individual early frees need a different design such as a block pool."
    },
    {
      "q": "In the worked example, how much total padding does alignment A = 64 bytes introduce?",
      "options": ["92 bytes", "28 bytes", "0 bytes", "64 bytes"],
      "answer": 0,
      "explain": "At A = 64, the high-water mark hits 252 bytes for 160 bytes of payload, so 252 - 160 = 92 bytes are spent on padding."
    },
    {
      "q": "Which allocator style suits a KV cache where concurrent requests start and finish at different times?",
      "options": [
        "Calling malloc for every single token vector",
        "A single global bump arena that never resets",
        "A pool of fixed-size blocks that can be recycled individually",
        "Stack allocation inside each attention layer"
      ],
      "answer": 2,
      "explain": "Fixed-size block pools avoid fragmentation while letting finished sequences return their memory immediately for new requests."
    }
  ]
}
```
