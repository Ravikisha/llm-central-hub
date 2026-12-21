---
title: "Move semantics and rvalue references"
summary: "Value categories and move constructors let C++ transfer ownership of heap buffers by copying pointers instead of duplicating data."
---

Returning a large tensor buffer from a function or storing it in a queue should not clone megabytes of floats. Copying allocates fresh memory and walks every byte, even when the source object is about to be destroyed on the next line. Move semantics let C++ steal the source buffer's internal pointer in a few bytes instead.

Use the toggle and step buttons in the sketch below to compare copying and moving a 16 MiB tensor buffer from `src` to `dst`. Watch peak memory double to 32 MiB during a copy, while a move transfers a 24-byte header, nulls out `src`, and keeps peak memory at 16 MiB.

```p5
// @title Copying versus moving a 16 MiB tensor buffer
// @height 340
// @caption Toggle Copy or Move, then click Next step to watch ownership and peak memory.
function sketch(p, size) {
  var isMove = false;
  var step = 0;
  var copySteps = [
    "Step 1/4: src owns a 16 MiB heap buffer (4,194,304 floats).",
    "Step 2/4: dst allocates a second 16 MiB heap buffer (peak: 32 MiB).",
    "Step 3/4: Copy all 4,194,304 floats from src buffer to dst buffer.",
    "Step 4/4: src destroyed, freeing its buffer. 16 MiB copied in total."
  ];
  var moveSteps = [
    "Step 1/4: src owns a 16 MiB heap buffer (header: ptr, size, cap = 24 B).",
    "Step 2/4: dst copies the 24-byte header and points to the same buffer.",
    "Step 3/4: src.data is set to nullptr, src.size = 0 (safe to destroy).",
    "Step 4/4: src destroyed (no-op on nullptr). Peak stayed 16 MiB."
  ];

  function btn(x, y, w, h) { return { x: x, y: y, w: w, h: h }; }
  function inR(mx, my, r) { return mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h; }

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  p.mousePressed = function () {
    if (inR(p.mouseX, p.mouseY, btn(24, 20, 88, 32))) { isMove = false; step = 0; }
    else if (inR(p.mouseX, p.mouseY, btn(120, 20, 88, 32))) { isMove = true; step = 0; }
    else if (inR(p.mouseX, p.mouseY, btn(p.width - 134, 20, 110, 32))) { step = (step + 1) % 4; }
  };

  function drawBtn(r, label, active, colR, colG, colB) {
    p.stroke(active ? colR : 20, active ? colG : 24, active ? colB : 31, active ? 255 : 30);
    p.strokeWeight(active ? 2 : 1);
    p.fill(active ? colR : 250, active ? colG : 250, active ? colB : 251, active ? 28 : 255);
    p.rect(r.x, r.y, r.w, r.h, 6);
    p.noStroke();
    p.fill(active ? colR : 20, active ? colG : 24, active ? colB : 31);
    p.textAlign(p.CENTER, p.CENTER);
    p.text(label, r.x + r.w / 2, r.y + r.h / 2);
  }

  p.draw = function () {
    p.background(250, 250, 251);
    p.textSize(13);
    drawBtn(btn(24, 20, 88, 32), "Copy", !isMove, 255, 79, 31);
    drawBtn(btn(120, 20, 88, 32), "Move", isMove, 14, 140, 122);
    drawBtn(btn(p.width - 134, 20, 110, 32), "Next step", true, 36, 70, 216);

    var bx = p.width - 216, bw = 188;
    // src handle
    var srcAlive = step < 3;
    p.stroke(20, 24, 31, 30); p.strokeWeight(1.5); p.fill(250, 250, 251);
    p.rect(28, 92, 132, 46, 5);
    p.noStroke(); p.fill(srcAlive ? 20 : 110, srcAlive ? 24 : 118, srcAlive ? 31 : 129);
    p.textAlign(p.CENTER, p.CENTER);
    p.text(srcAlive ? "src (header 24 B)" : "src (destroyed)", 94, 115);

    // dst handle
    var dstExists = step >= 1;
    p.stroke(dstExists ? 36 : 20, dstExists ? 70 : 24, dstExists ? 216 : 31, dstExists ? 255 : 30);
    p.strokeWeight(1.5); p.fill(dstExists ? 36 : 250, dstExists ? 70 : 250, dstExists ? 216 : 251, dstExists ? 18 : 255);
    p.rect(28, 178, 132, 46, 5);
    p.noStroke(); p.fill(dstExists ? 36 : 110, dstExists ? 70 : 118, dstExists ? 216 : 129);
    p.text(dstExists ? "dst (header 24 B)" : "dst (not created)", 94, 201);

    // buffer A
    var bufAAlive = (!isMove && step < 3) || isMove;
    if (bufAAlive) {
      p.stroke(isMove ? 14 : 255, isMove ? 140 : 79, isMove ? 122 : 31);
      p.strokeWeight(2);
      p.fill(isMove ? 14 : 255, isMove ? 140 : 79, isMove ? 122 : 31, 22);
      p.rect(bx, 86, bw, 58, 7);
      p.noStroke(); p.fill(20, 24, 31);
      p.text("Heap buffer A", bx + bw / 2, 106);
      p.fill(isMove ? 14 : 255, isMove ? 140 : 79, isMove ? 122 : 31);
      p.text("16.0 MiB", bx + bw / 2, 128);
    }

    // buffer B (copy mode)
    if (!isMove && step >= 1) {
      p.stroke(36, 70, 216); p.strokeWeight(2); p.fill(36, 70, 216, 22);
      p.rect(bx, 172, bw, 58, 7);
      p.noStroke(); p.fill(20, 24, 31);
      p.text("Heap buffer B", bx + bw / 2, 192);
      p.fill(36, 70, 216);
      p.text(step >= 2 ? "16.0 MiB (copied)" : "16.0 MiB (new)", bx + bw / 2, 214);
    }

    // arrows
    if (srcAlive && !(isMove && step >= 2)) {
      p.stroke(isMove ? 14 : 255, isMove ? 140 : 79, isMove ? 122 : 31);
      p.strokeWeight(2);
      p.line(160, 115, bx - 4, 115);
    } else if (isMove && step === 2) {
      p.noStroke(); p.fill(110, 118, 129); p.textAlign(p.LEFT, p.CENTER);
      p.text("nullptr", 168, 115);
    }
    if (dstExists) {
      p.stroke(36, 70, 216); p.strokeWeight(2);
      if (isMove) { p.line(160, 201, bx - 4, 128); }
      else { p.line(160, 201, bx - 4, 201); }
    }

    var liveMiB = (!isMove && (step === 1 || step === 2)) ? 32 : 16;
    p.noStroke(); p.textAlign(p.LEFT, p.CENTER);
    p.fill(20, 24, 31);
    p.text(isMove ? moveSteps[step] : copySteps[step], 24, p.height - 52);
    p.fill(liveMiB === 32 ? 255 : 14, liveMiB === 32 ? 79 : 140, liveMiB === 32 ? 31 : 122);
    p.text("Live heap memory right now: " + liveMiB + ".0 MiB", 24, p.height - 26);
  };
}
```

## Value categories and rvalue references

Every expression in C++ has a **value category**. Roughly, an **lvalue** names an object whose address you can take and that you expect to use again, such as a local variable `buf`. An **rvalue** is a temporary value about to disappear at the end of the statement, such as the return value of `make_tensor()`.

An **rvalue reference**, written `T&&`, binds only to rvalues. That lets a class provide two constructors side by side:

- `Buffer(const Buffer& other)` copies the heap bytes, used for lvalues you still need.
- `Buffer(Buffer&& other) noexcept` steals `other`'s pointer and nulls `other` out, used for rvalues about to expire.

```cpp
// Not runnable here: minimal move-enabled tensor buffer.
#include <cstddef>
#include <utility>

struct Buffer {
  float* data = nullptr;
  std::size_t size = 0;
  std::size_t cap = 0;

  Buffer(Buffer&& other) noexcept
      : data(other.data), size(other.size), cap(other.cap) {
    other.data = nullptr;
    other.size = 0;
    other.cap = 0;
  }
  ~Buffer() { delete[] data; }
};
```

## What `std::move` actually does

The name `std::move` misleads beginners: it moves zero bytes at runtime. It is a compile-time cast (`static_cast<T&&>`) that marks an lvalue as an rvalue so overload resolution selects the move constructor. The real pointer transfer happens inside `Buffer(Buffer&&)`.

Two rules keep moves safe and fast:

- **Leave moved-from objects valid.** Setting `other.data = nullptr` ensures `~Buffer()` does nothing instead of freeing the buffer `dst` now owns.
- **Mark move constructors `noexcept`.** When `std::vector<Buffer>` reallocates, it must keep the old array intact if an exception happens halfway through. If your move constructor lacks `noexcept`, `std::vector` silently falls back to copying every element.

For freshly constructed return values (`return Buffer{n};`), C++17 guarantees **copy elision**, building the object directly inside the caller's slot without running either a copy or a move.

## Transfer and peak-memory formulas

For a `float32` buffer holding $N$ elements (4 bytes each) managed by a small object header of $H$ bytes (typically 24 bytes for pointer, size, and capacity on 64-bit systems), transferring ownership once requires:

$$
B_{\text{copy}} = 4N, \qquad B_{\text{move}} = H
$$

$$
P_{\text{copy}} = 8N, \qquad P_{\text{move}} = 4N
$$

Here $B_{\text{copy}}$ and $B_{\text{move}}$ are bytes transferred on the hand-off, and $P_{\text{copy}}$ and $P_{\text{move}}$ are peak live heap bytes during the transfer. With $k$ hand-offs in a pipeline, copy bytes scale as $k \cdot 4N$ while move bytes stay $k \cdot H$.

## The worked example

Consider an activation tensor of shape $(1024, 4096)$ in `float32`: $N = 4{,}194{,}304$ floats, so one buffer is $16{,}777{,}216$ bytes (`16.0 MiB`). Its object header is $H = 24$ bytes.

Trace this buffer through a 4-stage illustrative pipeline (`embed`, `norm`, `attn`, `mlp`), which performs 3 hand-offs:

| Mode | Extra heap allocations | Float copies | Total bytes transferred | Peak heap (1 hand-off) |
|---|---|---|---|---|
| Copy (3 hand-offs) | 3 | 12,582,912 | 50,331,648 B (48.0 MiB) | 32.0 MiB |
| Move (3 hand-offs) | 0 | 0 | 72 B | 16.0 MiB |

Moving transfers `699,050.7x` fewer bytes than copying (`50,331,648 / 72`) and cuts peak heap usage in half during each hand-off.

Now test the `noexcept` rule on a `std::vector<Buffer>` holding 8 such `16.0 MiB` tensors during a reallocation:

- **Without `noexcept`:** `std::vector` falls back to copying all 8 buffers, moving `134,217,728` bytes (`128.0 MiB`).
- **With `noexcept`:** `std::vector` moves all 8 headers, transferring only `192` bytes (`8 * 24`).

## Simulating copies and moves in Python

This script reproduces the 4-stage pipeline and the 8-tensor vector reallocation numbers above.

```python
class TensorSim:
    def __init__(self, n_floats, header_bytes=24):
        self.n_floats = n_floats
        self.bytes = n_floats * 4
        self.header_bytes = header_bytes
        self.alive = True

def run_pipeline(handoffs, mode, n_floats):
    buf = TensorSim(n_floats)
    extra_allocs, bytes_moved, floats_copied = 0, 0, 0
    peak_bytes = buf.bytes
    for _ in range(handoffs):
        if mode == "copy":
            extra_allocs += 1
            bytes_moved += buf.bytes
            floats_copied += buf.n_floats
            peak_bytes = max(peak_bytes, buf.bytes * 2)
        else:
            bytes_moved += buf.header_bytes
            peak_bytes = max(peak_bytes, buf.bytes)
    return extra_allocs, bytes_moved, floats_copied, peak_bytes

rows, cols = 1024, 4096
n_floats = rows * cols
print(f"shape=({rows}, {cols}), floats={n_floats}, buf_bytes={n_floats * 4}, buf_mib={n_floats * 4 / 1024**2:.1f}")

c_res = run_pipeline(3, "copy", n_floats)
m_res = run_pipeline(3, "move", n_floats)
print(f"copy (3 hand-offs): allocs={c_res[0]}, bytes={c_res[1]} ({c_res[1] / 1024**2:.1f} MiB), floats={c_res[2]}, peak={c_res[3] / 1024**2:.1f} MiB")
print(f"move (3 hand-offs): allocs={m_res[0]}, bytes={m_res[1]} B, floats={m_res[2]}, peak={m_res[3] / 1024**2:.1f} MiB")
print(f"byte ratio (copy/move)={round(c_res[1] / m_res[1], 1)}x")

k = 8
buf_bytes = n_floats * 4
print(f"vector realloc ({k} tensors) without noexcept: {k * buf_bytes} B ({k * buf_bytes / 1024**2:.1f} MiB)")
print(f"vector realloc ({k} tensors) with noexcept: {k * 24} B")
```

## Where this shows up in LLMs

Inference runtimes pass multi-megabyte weight shards, KV-cache blocks, and activation buffers between disk loaders, request schedulers, and compute queues. Move-only ownership (such as `std::unique_ptr` or custom `Tensor` types with `noexcept` move constructors) makes those hand-offs constant-time and eliminates surprise allocation spikes under load.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What does std::move(x) do at runtime?",
      "options": [
        "It swaps x's heap buffer with nullptr immediately",
        "Nothing by itself; it is a compile-time cast to an rvalue reference",
        "It copies x into a temporary buffer and frees the original",
        "It locks a mutex around x for thread safety"
      ],
      "answer": 1,
      "explain": "std::move only performs a static_cast<T&&>. The actual pointer transfer happens inside the chosen move constructor or move assignment operator."
    },
    {
      "q": "Why should a custom Tensor move constructor be marked noexcept?",
      "options": [
        "To let the compiler allocate the tensor on the stack",
        "Because C++ forbids throwing from any function that takes &&",
        "To turn copy constructors off across the whole program",
        "So std::vector uses moves instead of falling back to copies during reallocation"
      ],
      "answer": 3,
      "explain": "To preserve the strong exception guarantee when growing its buffer, std::vector only moves elements if the move constructor is noexcept. Without it, reallocating 8 buffers of 16 MiB copies 128.0 MiB instead of transferring 192 B."
    },
    {
      "q": "In the 3-hand-off worked example on a 16.0 MiB buffer, what is the peak heap memory when moving instead of copying?",
      "options": ["16.0 MiB", "32.0 MiB", "48.0 MiB", "72 bytes"],
      "answer": 0,
      "explain": "Moving transfers ownership of the existing buffer without allocating a duplicate, so peak heap usage stays 16.0 MiB instead of rising to 32.0 MiB. 72 bytes is the total header data transferred across 3 moves."
    },
    {
      "q": "Why must a move constructor set other.data = nullptr after stealing the pointer?",
      "options": [
        "To double the capacity of the new buffer",
        "Because std::vector requires every moved-from object to hold a sentinel value of 1",
        "So destroying other does not free the buffer that dst now owns",
        "To trigger copy elision inside the caller"
      ],
      "answer": 2,
      "explain": "C++ still runs the destructor of the moved-from source object when it leaves scope. Deleting nullptr is a safe no-op, whereas leaving the stolen pointer causes a double-free."
    }
  ]
}
```
