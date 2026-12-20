---
title: "RAII and smart pointers"
summary: "RAII ties every buffer allocation to an object lifetime so C++ frees tensor memory automatically when scopes exit or errors occur."
---

Every tensor needs a chunk of heap memory while a model runs, and that memory must be freed once no layer needs it. In raw C++, forgetting a single `delete` on an error path leaks bytes on every request until the server runs out of RAM. Freeing the same buffer twice crashes the process immediately.

Click the two buttons inside the sketch below to clone and drop `std::shared_ptr` handles pointing to one 512 KiB tensor buffer. Watch the reference count climb when handles share the buffer and drop to zero when the last handle leaves scope, freeing the bytes automatically.

```p5
// @title Shared ownership of a tensor buffer
// @height 330
// @caption Click "Add handle" to share the buffer or "Drop handle" to simulate leaving scope.
function sketch(p, size) {
  var handles = 1;
  var maxHandles = 4;
  var bufKiB = 512;

  function btnRect(idx) {
    var w = 136;
    var h = 34;
    var y = 26;
    var x = idx === 0 ? 24 : 172;
    return { x: x, y: y, w: w, h: h };
  }

  function inRect(mx, my, r) {
    return mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h;
  }

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  p.mousePressed = function () {
    var bAdd = btnRect(0);
    var bDrop = btnRect(1);
    if (inRect(p.mouseX, p.mouseY, bAdd)) {
      if (handles < maxHandles) { handles++; }
    } else if (inRect(p.mouseX, p.mouseY, bDrop)) {
      if (handles > 0) { handles--; }
    }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    p.textSize(13);

    var bAdd = btnRect(0);
    var bDrop = btnRect(1);
    p.stroke(36, 70, 216);
    p.strokeWeight(1.5);
    p.fill(handles < maxHandles ? 36 : 250, handles < maxHandles ? 70 : 250, handles < maxHandles ? 216 : 251);
    p.rect(bAdd.x, bAdd.y, bAdd.w, bAdd.h, 6);
    p.noStroke();
    p.fill(handles < maxHandles ? 250 : 110, handles < maxHandles ? 250 : 118, handles < maxHandles ? 251 : 129);
    p.textAlign(p.CENTER, p.CENTER);
    p.text("Add handle (+1)", bAdd.x + bAdd.w / 2, bAdd.y + bAdd.h / 2);

    p.stroke(255, 79, 31);
    p.strokeWeight(1.5);
    p.fill(handles > 0 ? 255 : 250, handles > 0 ? 79 : 250, handles > 0 ? 31 : 251);
    p.rect(bDrop.x, bDrop.y, bDrop.w, bDrop.h, 6);
    p.noStroke();
    p.fill(handles > 0 ? 250 : 110, handles > 0 ? 250 : 118, handles > 0 ? 251 : 129);
    p.text("Drop handle (-1)", bDrop.x + bDrop.w / 2, bDrop.y + bDrop.h / 2);

    var names = ["buf", "attn_view", "res_view", "log_view"];
    var bx = p.width - 210;
    var by = 112;
    var bw = 186;
    var bh = 118;

    for (var i = 0; i < handles; i++) {
      var hy = 98 + i * 44;
      p.stroke(20, 24, 31, 30);
      p.strokeWeight(1.5);
      p.fill(250, 250, 251);
      p.rect(28, hy, 128, 32, 5);
      p.noStroke();
      p.fill(20, 24, 31);
      p.textAlign(p.CENTER, p.CENTER);
      p.text(names[i], 92, hy + 16);

      p.stroke(36, 70, 216);
      p.strokeWeight(2);
      p.line(156, hy + 16, bx - 6, by + bh / 2);
      p.noStroke();
      p.fill(36, 70, 216);
      p.circle(bx - 6, by + bh / 2, 7);
    }

    var alive = handles > 0;
    p.stroke(alive ? 14 : 255, alive ? 140 : 79, alive ? 122 : 31);
    p.strokeWeight(2);
    p.fill(alive ? 14 : 255, alive ? 140 : 79, alive ? 122 : 31, 25);
    p.rect(bx, by, bw, bh, 8);

    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.CENTER, p.CENTER);
    p.text(alive ? "Heap tensor buffer" : "Buffer freed", bx + bw / 2, by + 30);
    p.fill(alive ? 14 : 255, alive ? 140 : 79, alive ? 122 : 31);
    p.text("use_count = " + handles, bx + bw / 2, by + 58);
    p.fill(110, 118, 129);
    p.text("Live: " + (alive ? bufKiB : 0) + " KiB", bx + bw / 2, by + 86);

    p.textAlign(p.LEFT, p.CENTER);
    p.fill(110, 118, 129);
    var msg = alive
      ? "Copies share one allocation. No tensor bytes are duplicated."
      : "Last handle left scope. Destructor released all 512 KiB.";
    p.text(msg, 28, p.height - 26);
  };
}
```

## The idea: RAII and ownership

Resource Acquisition Is Initialization (RAII) is a simple C++ rule: acquire a resource inside a constructor, and release it inside the matching destructor. Because C++ guarantees destructors run when a stack variable leaves scope (including during early returns or exceptions), cleanup becomes automatic.

Smart pointers wrap a raw heap pointer in a small RAII object. Two cover almost all AI systems code:

- **`std::unique_ptr`** enforces exclusive ownership. Exactly one object owns the buffer at any moment. Copying is forbidden at compile time; transferring ownership requires an explicit `std::move`. It adds zero memory overhead compared to a raw pointer and zero reference-counting work.
- **`std::shared_ptr`** enforces shared ownership with a reference count $c$. Each copy increments $c$ atomically, and each destructor decrements $c$. Only when $c$ hits $0$ does the destructor free the underlying buffer.

Use `std::unique_ptr` by default for scratch buffers and layer state owned by one module. When a stage finishes and hands its output to the next stage, `std::move` transfers ownership cleanly in one pointer swap without touching the tensor bytes. Switch to `std::shared_ptr` only when multiple independent handles (such as a residual connection or a cached weight block) truly outlive one another. If two objects need to point at each other with `std::shared_ptr`, break the cycle by making one link a `std::weak_ptr`, which observes the buffer without keeping the reference count above zero.

Exception safety follows naturally from this pattern. Suppose a layer allocates a buffer, checks the input shape, and throws an exception when dimensions disagree. With a raw pointer, execution jumps past `delete[]` and the memory stays leaked for the lifetime of the server. With a smart pointer on the stack, C++ unwinds the stack and invokes the destructor automatically, freeing the buffer on every exit path without duplicated cleanup code.

## Memory formula

For a `float32` activation tensor of $r$ rows and $d$ columns, the heap allocation size in bytes is:

$$
B = r \cdot d \cdot 4
$$

Here $r$ is the row count, $d$ is the column count, and $4$ is the byte size of one `float32`. With $k$ shared handles pointing to the same buffer, total heap memory for the tensor data stays $B$ (not $k \cdot B$), plus a tiny control block holding the counter $c$.

## The worked example

Consider an activation tensor of shape $(256, 512)$ stored as `float32`. That holds $256 \times 512 = 131{,}072$ floats. Multiplying by 4 bytes gives $B = 524{,}288$ bytes, which equals $524{,}288 / 1024 = 512$ KiB (0.5 MiB).

Here is how C++ expresses both exclusive and shared ownership for that buffer:

```cpp
// Not runnable here: shows unique_ptr move and shared_ptr sharing.
#include <cstddef>
#include <memory>
#include <utility>

struct TensorBuffer {
  std::size_t count;
  std::unique_ptr<float[]> data;
  explicit TensorBuffer(std::size_t n)
      : count(n), data(std::make_unique<float[]>(n)) {}
};

void example() {
  // Exclusive ownership: move transfers ownership without copying data.
  auto scratch = std::make_unique<TensorBuffer>(256 * 512);
  auto moved = std::move(scratch);  // scratch is now nullptr

  // Shared ownership: all handles point to the same 512 KiB allocation.
  auto buf = std::make_shared<TensorBuffer>(256 * 512);
  {
    auto attn_view = buf;  // use_count: 2
    auto res_view = buf;   // use_count: 3
  }  // attn_view and res_view destroyed: use_count drops back to 1
}  // buf destroyed: use_count hits 0, buffer freed automatically
```

Trace a slightly longer lifetime where `res_view` escapes to the caller of `forward()`:

| Step | Event | `use_count` ($c$) | Live buffer (KiB) |
|---|---|---|---|
| 1 | `forward()` allocates `buf` | 1 | 512 |
| 2 | Copy handle to `attn_view` | 2 | 512 |
| 3 | Copy handle to `res_view` | 3 | 512 |
| 4 | Inner scope ends (`attn_view` dropped) | 2 | 512 |
| 5 | `forward()` returns (`buf` dropped) | 1 | 512 |
| 6 | Caller finishes (`res_view` dropped) | 0 | 0 |

Now contrast that with a raw `new float[]` pointer when an error triggers an early return at step 4 without calling `delete[]`. Each failed call leaks 512 KiB. Over 1,000 failed requests (an illustrative count), the server leaks $1{,}000 \times 512 = 512{,}000$ KiB, which equals $512{,}000 / 1024 = 500.0$ MiB.

## Simulating lifetimes in Python

Python uses its own garbage collector, but a small class can mirror C++ RAII lifetimes and print the exact reference counts and KiB totals from the table above.

```python
class SharedBuffer:
    def __init__(self, kib):
        self.kib = kib
        self.use_count = 0

    def acquire(self):
        self.use_count += 1

    def release(self):
        self.use_count -= 1

elements = 256 * 512
buf_bytes = elements * 4
buf_kib = buf_bytes // 1024
print(f"elements={elements}, bytes={buf_bytes}, kib={buf_kib}")

buf = SharedBuffer(buf_kib)
events = [
    ("allocate buf", "acquire"),
    ("copy attn_view", "acquire"),
    ("copy res_view", "acquire"),
    ("drop attn_view", "release"),
    ("drop buf", "release"),
    ("drop res_view", "release"),
]
for label, action in events:
    getattr(buf, action)()
    live = buf.kib if buf.use_count > 0 else 0
    print(f"{label:<16} use_count={buf.use_count} live_kib={live}")

failed_calls = 1000
leaked_kib = failed_calls * buf_kib
leaked_mib = leaked_kib / 1024
print(f"raw leak after {failed_calls} calls: {leaked_kib} KiB ({leaked_mib:.1f} MiB)")
```

Expected output: `elements=131072, bytes=524288, kib=512`, followed by `use_count` values `1, 2, 3, 2, 1, 0` with `live_kib` staying `512` until the last step drops it to `0`, and finally `raw leak after 1000 calls: 512000 KiB (500.0 MiB)`.

## Where this shows up in LLMs

An inference server allocates and recycles megabytes of KV cache blocks, scratch buffers, and tensor views on every request. Wrapping those buffers in `std::unique_ptr` and `std::shared_ptr` prevents memory leaks on cancelled requests and guarantees a buffer stays alive while an asynchronous kernel or residual branch still reads it. For multi-threaded serving, remember that `std::shared_ptr` updates its reference count atomically, so hot inner loops pass raw pointers or references instead of copying `shared_ptr` per element.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, how much heap tensor data is live when buf, attn_view and res_view all point to the same shared_ptr?",
      "options": ["1536 KiB", "512 KiB", "256 KiB", "0 KiB"],
      "answer": 1,
      "explain": "Copying a std::shared_ptr only copies a small pointer handle and increments use_count. The underlying 512 KiB float32 buffer is not duplicated."
    },
    {
      "q": "Which smart pointer should you choose for a temporary scratch buffer owned by one function?",
      "options": [
        "std::shared_ptr, because it always runs faster",
        "A raw new pointer with no delete",
        "std::unique_ptr, because it has exclusive ownership and zero reference-counting overhead",
        "No pointer at all; allocate gigabytes on the call stack"
      ],
      "answer": 2,
      "explain": "std::unique_ptr frees the buffer automatically when the function exits and avoids atomic reference counting. Stack space is small and unsuitable for large tensors."
    },
    {
      "q": "When does std::shared_ptr free its managed tensor buffer?",
      "options": [
        "Whenever the first handle leaves scope",
        "When a periodic garbage collector scans the heap",
        "Only when the program terminates",
        "Immediately when the last owning handle is destroyed and use_count reaches 0"
      ],
      "answer": 3,
      "explain": "C++ does not run a tracing garbage collector. The destructor of the final owning shared_ptr sees use_count drop to 0 and immediately releases the buffer."
    }
  ]
}
```
