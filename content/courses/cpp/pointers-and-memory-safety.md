---
title: "Pointers, lifetimes, and memory safety"
summary: "Pointers address raw bytes in memory, and strict bounds and lifetime rules prevent buffer overflows, dangling reads, and silent corruption."
---

A C++ pointer is just an integer holding a memory address, and the language trusts you to keep that address valid. Unlike Python, C++ does not check whether an array index is in bounds or whether a buffer has already been freed. One wrong offset can overwrite neighbouring data quietly, and a read after free can crash a serving process hours later.

Drag or click across the ten slots in the sketch below to move the pointer offset `i`. Slots 0 through 7 belong to an 8-element `float32` buffer starting at `0x1000`. Slots 8 and 9 sit in neighbouring memory holding another object's header. Toggle "Free buffer" to see what happens when the pointer outlives the memory it targets.

```p5
// @title Pointer offset, bounds, and lifetime
// @height 330
// @caption Drag or click slots to move index i. Toggle "Free buffer" to trigger a dangling pointer.
function sketch(p, size) {
  var idx = 0, alive = true, totalSlots = 10, bufLen = 8;
  function layout() { return { left: 28, cellW: (p.width - 56) / totalSlots, rowY: 112, cellH: 54 }; }
  function btnRect() { return { x: p.width - 156, y: 20, w: 128, h: 32 }; }
  function inRect(mx, my, r) { return mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h; }
  function setColor(isStroke, ok, alpha) {
    if (isStroke) {
      if (ok) { p.stroke(14, 140, 122); } else { p.stroke(255, 79, 31); }
    } else if (alpha !== undefined) {
      if (ok) { p.fill(14, 140, 122, alpha); } else { p.fill(255, 79, 31, alpha); }
    } else {
      if (ok) { p.fill(14, 140, 122); } else { p.fill(255, 79, 31); }
    }
  }
  function pickSlot(mx, my) {
    var g = layout();
    if (my >= g.rowY - 12 && my <= g.rowY + g.cellH + 12) {
      var s = Math.floor((mx - g.left) / g.cellW);
      if (s >= 0 && s < totalSlots) { idx = s; }
    }
  }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mousePressed = function () {
    if (inRect(p.mouseX, p.mouseY, btnRect())) { alive = !alive; return; }
    pickSlot(p.mouseX, p.mouseY);
  };
  p.mouseDragged = function () { pickSlot(p.mouseX, p.mouseY); };
  p.draw = function () {
    p.background(250, 250, 251);
    p.textSize(13);
    var g = layout(), b = btnRect(), addr = 0x1000 + idx * 4;
    var oob = idx >= bufLen, safe = alive && !oob;
    setColor(true, !alive);
    p.strokeWeight(1.5);
    setColor(false, !alive, 24);
    p.rect(b.x, b.y, b.w, b.h, 6);
    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.CENTER, p.CENTER);
    p.text(alive ? "Free buffer" : "Restore buffer", b.x + b.w / 2, b.y + b.h / 2);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("p + " + idx + "  ->  0x" + addr.toString(16) + " (" + addr + ")", g.left, 36);
    setColor(false, safe);
    p.text(!alive ? "Use-after-free: buffer was released" : (oob ? "Out of bounds: hits neighbour header" : "Valid float32 element inside buffer"), g.left, 64);
    p.fill(110, 118, 129);
    p.text("Allocated buffer (8 floats, 32 bytes)", g.left, g.rowY - 18);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text("Neighbour", g.left + totalSlots * g.cellW, g.rowY - 18);
    for (var s = 0; s < totalSlots; s++) {
      var x = g.left + s * g.cellW, isBuf = s < bufLen, isSel = s === idx;
      if (isSel) { setColor(false, safe, 45); setColor(true, safe); p.strokeWeight(2); }
      else if (!isBuf) { p.fill(36, 70, 216, 20); p.stroke(36, 70, 216); p.strokeWeight(1); }
      else { p.fill(250, 250, 251); if (alive) { p.stroke(20, 24, 31, 30); } else { p.stroke(110, 118, 129); } p.strokeWeight(1); }
      p.rect(x + 1, g.rowY, g.cellW - 2, g.cellH, 3);
      p.noStroke();
      if (isSel) { p.fill(20, 24, 31); } else { p.fill(110, 118, 129); }
      p.textAlign(p.CENTER, p.CENTER);
      p.text(isBuf ? (alive ? "[" + s + "]" : "freed") : (s === 8 ? "hdr" : "next"), x + g.cellW / 2, g.rowY + 20);
      p.text("+" + (s * 4), x + g.cellW / 2, g.rowY + 40);
    }
    var ax = g.left + (idx + 0.5) * g.cellW;
    setColor(true, safe);
    p.strokeWeight(2);
    p.line(ax, g.rowY + g.cellH + 34, ax, g.rowY + g.cellH + 6);
    p.noStroke();
    setColor(false, safe);
    p.triangle(ax - 5, g.rowY + g.cellH + 13, ax + 5, g.rowY + g.cellH + 13, ax, g.rowY + g.cellH + 4);
    p.textAlign(p.CENTER, p.TOP);
    p.fill(20, 24, 31);
    p.text("pointer p[" + idx + "]", p.constrain(ax, g.left + 44, p.width - g.left - 44), g.rowY + g.cellH + 40);
    p.textAlign(p.LEFT, p.CENTER);
    p.fill(110, 118, 129);
    p.text("Each float32 occupies 4 bytes. Base address is 0x1000 (4096).", g.left, p.height - 30);
  };
}
```

## Addresses, pointers, and references

Every byte in memory has a numeric address. A pointer `float* p` stores the address of a `float`, and a reference `float& r` is an alias that must bind to a live object when created and cannot be reseated later. Neither type carries the length of an array or records whether the underlying memory is still alive.

Pointer arithmetic automatically scales by the element size. Writing `p + 1` on a `float*` does not move by 1 byte; it moves forward by 4 bytes (the size of one `float32`). Indexing `p[i]` is simply shorthand for dereferencing `*(p + i)`.

## The address formula

For a contiguous array starting at byte address $b$ with element size $s$ bytes, element $i$ begins at:

$$
\operatorname{addr}(i) = b + i \cdot s
$$

Here $b$ is the base address in bytes, $i$ is the zero-based element index, and $s$ is `sizeof(T)` in bytes. An access is safe only when the buffer is still live and $0 \le i < n$, where $n$ is the number of allocated elements.

## The four classic memory bugs

A **buffer overflow** (out-of-bounds access) happens when $i < 0$ or $i \ge n$. Off-by-one loops (`i <= n` instead of `i < n`) are the most frequent cause. Writes past the end silently corrupt whatever sits next in memory.

A **use-after-free** (dangling pointer) happens when code keeps a pointer to a buffer that has already been released. Common traps include returning a pointer to a local stack variable (destroyed on function return) or keeping a raw view into a `std::vector` after a `push_back` reallocates its storage.

A **double free** releases the same heap allocation twice, corrupting the allocator's bookkeeping. A **null dereference** follows address zero (`nullptr`), which usually triggers an immediate crash. All four bugs produce undefined behaviour in C++: the program might crash, return nonsense, or appear to work until input sizes change.

## How C++ defends against them

Earlier in this course, smart pointers (`std::unique_ptr` and `std::shared_ptr`) addressed ownership and double frees. When a function merely borrows a contiguous slice without owning it, pass a `std::span<float>` instead of a raw pointer alone. A span bundles the pointer and the element count $n$ together, keeping bounds visible at every boundary.

Prefer references for non-null parameters, check indices with `.at()` where bounds depend on untrusted input, and never return views into stack locals. During testing, enable your compiler's address and undefined-behaviour sanitisers. They instrument every read and write to stop immediately on overflows, dangling reads, and invalid offsets, rather than letting corruption travel further.

## The worked example

Consider an 8-element `float32` buffer starting at illustrative base address $b = 4096$ (`0x1000`). Because each `float32` uses $s = 4$ bytes, the buffer takes $8 \times 4 = 32$ bytes, spanning `0x1000` through `0x101f` inclusive. Directly after it at address `4128` (`0x1020`) sits an unrelated 4-byte unsigned integer header (`uint32_t`) initialised to `42`.

| Index `i` | Formula `4096 + i * 4` | Byte address (hex) | Valid? |
|---|---|---|---|
| 0 | 4096 + 0 | 4096 (`0x1000`) | Yes |
| 2 | 4096 + 8 | 4104 (`0x1008`) | Yes |
| 7 | 4096 + 28 | 4124 (`0x101c`) | Yes (last element) |
| 8 | 4096 + 32 | 4128 (`0x1020`) | No (hits header) |
| 12 | 4096 + 48 | 4144 (`0x1030`) | No (16 bytes past end) |

Now trace an off-by-one bug that writes the float `1.0f` to index `8`. That write lands at `0x1020`. In IEEE 754 `float32`, the value `1.0f` is stored as the bit pattern `0x3f800000`. When the neighbouring code later reads its integer header from `0x1020`, `42` has quietly turned into `1065353216`.

```cpp
// Not runnable here: shows how an off-by-one write overflows a buffer.
void fill_bad(float* buf, int n) {
  for (int i = 0; i <= n; ++i) {  // Bug: should be i < n
    buf[i] = 1.0f;                // Writes past end when i == n
  }
}
```

## Verify the byte corruption in Python

This script models the 32-byte buffer followed by the 4-byte header using `bytearray` and `struct`, reproduces the exact address table and corrupted header integer, and checks bounds and lifetime with a small helper class.

```python
import struct

base = 0x1000  # 4096 bytes
n = 8
elem_size = 4

print("base:", base, hex(base))
print("buffer bytes:", n * elem_size, "end inclusive:", hex(base + n * elem_size - 1))

for i in [0, 2, 7, 8, 12]:
    addr = base + i * elem_size
    in_bounds = 0 <= i < n
    print(f"i={i:>2} addr={addr} ({hex(addr)}) in_bounds={in_bounds}")

# Simulate 32-byte float32 buffer + adjacent 4-byte uint32 header
mem = bytearray(36)
struct.pack_into("<8f", mem, 0, *[float(k) for k in range(n)])
initial_header = 42
struct.pack_into("<I", mem, 32, initial_header)
print("initial header:", struct.unpack_from("<I", mem, 32)[0])

# Buggy off-by-one write: i = 8 writes float32(1.0) into bytes 32..35
corrupt_val = 1.0
struct.pack_into("<f", mem, 8 * elem_size, corrupt_val)
after_header = struct.unpack_from("<I", mem, 32)[0]
print(f"after OOB write of {corrupt_val}f: header={after_header} ({hex(after_header)})")

class CheckedSpan:
    def __init__(self, count):
        self.count = count
        self.alive = True
        self.data = [float(k) for k in range(count)]

    def write(self, idx, value):
        if not self.alive:
            return "error: use-after-free"
        if idx < 0 or idx >= self.count:
            return f"error: out-of-bounds index {idx} (size {self.count})"
        self.data[idx] = value
        return "ok"

    def free(self):
        self.alive = False

span = CheckedSpan(n)
print("write(-1):", span.write(-1, 5.0))
print("write(8):", span.write(8, 1.0))
print("write(2):", span.write(2, 9.0))
span.free()
print("write(2) after free:", span.write(2, 3.0))
```

Expected output: `base: 4096 0x1000`, `buffer bytes: 32 end inclusive: 0x101f`, `i= 8 addr=4128 (0x1020) in_bounds=False`, `initial header: 42`, `after OOB write of 1.0f: header=1065353216 (0x3f800000)`, and the checked span rejects `-1`, `8`, and the write to `2` after `free()`.

## Where this shows up in LLMs

LLM runtimes pass raw device and host pointers across Python bindings, tokenisers, KV-cache page allocators, and custom kernels. A tensor view sliced with a wrong stride or kept after its backing buffer is recycled can corrupt neighbouring activations without throwing an exception in Python. Checking shapes at binding boundaries, passing sized spans, and running sanitiser builds on small test prompts catches these faults before deployment.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "For a float32 buffer starting at 0x1000 (4096), what byte address does element index 7 start at?",
      "options": ["4103 (0x1007)", "4128 (0x1020)", "4124 (0x101c)", "4110 (0x100e)"],
      "answer": 2,
      "explain": "Pointer arithmetic multiplies the index by sizeof(float32), which is 4 bytes: 4096 + 7 * 4 = 4124 (0x101c). Address 4128 is index 8, already past the end of an 8-element buffer."
    },
    {
      "q": "In the worked example, why did writing 1.0f at index 8 turn the adjacent uint32 header from 42 into 1065353216?",
      "options": [
        "Index 8 landed on the header bytes and wrote the IEEE 754 bit pattern 0x3f800000",
        "C++ automatically converted the float 1.0 into the integer 1065353216",
        "The allocator doubled the header value to warn about overflow",
        "Pointer arithmetic added 42 bytes to the header address"
      ],
      "answer": 0,
      "explain": "Memory stores raw bytes without type tags. The 4 bytes representing 1.0f (0x3f800000) overwrote the header at 0x1020, and reading those same bytes as a uint32 yields 1065353216."
    },
    {
      "q": "Which bug occurs when code holds a raw pointer into a std::vector after a push_back reallocates the vector?",
      "options": [
        "Double free",
        "Null dereference",
        "Stack overflow",
        "Use-after-free (dangling pointer)"
      ],
      "answer": 3,
      "explain": "Reallocation moves the elements to a new heap buffer and frees the old storage. Any raw pointer or view pointing at the old address now dangles."
    },
    {
      "q": "What is the main advantage of passing std::span<float> instead of float* to a helper function?",
      "options": [
        "It moves the array onto the stack automatically",
        "It keeps the pointer and element count together so bounds stay explicit",
        "It makes the buffer shared across threads with atomic reference counting",
        "It prevents the caller from ever freeing the memory"
      ],
      "answer": 1,
      "explain": "A raw pointer loses the array length at the call boundary. std::span carries both address and size without owning or copying the underlying bytes."
    }
  ]
}
```
