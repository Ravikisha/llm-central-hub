---
title: "NumPy strides and views"
summary: "NumPy stores an array as flat bytes plus shape and stride tuples, letting you reshape, transpose and slice without copying data."
---

When you transpose a large matrix or slice every second row in NumPy, the operation finishes almost instantly even when the array holds millions of numbers. NumPy does not move those numbers around in memory. Instead, it keeps one flat buffer of bytes and builds a new header with different instructions for reading it. That header is the difference between a **view** (zero bytes copied) and a **copy** (new memory allocated).

Click a view button in the sketch below to switch between the original 3-by-4 array, its transpose, a step slice and a flipped view. Hover over any cell in the top grid to highlight the exact slot it reads inside the flat 96-byte buffer at the bottom.

```p5
// @title Views share one flat byte buffer
// @height 370
// @caption Click a view button, then hover a cell to trace its byte offset into memory.
function sketch(p, size) {
  var modes = [
    { id: "orig", label: "Original", shape: [3, 4], strides: [32, 8], base: 0 },
    { id: "T", label: "Transpose .T", shape: [4, 3], strides: [8, 32], base: 0 },
    { id: "step", label: "Slice ::2, ::2", shape: [2, 2], strides: [64, 16], base: 0 },
    { id: "flip", label: "Flip :, ::-1", shape: [3, 4], strides: [32, -8], base: 24 }
  ];
  var active = 0;
  var btns = [];

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function layoutBtns() {
    var w = Math.min(126, (p.width - 56) / 4);
    var gap = 8;
    var sx = (p.width - (w * 4 + gap * 3)) / 2;
    btns = [];
    for (var i = 0; i < modes.length; i++) {
      btns.push({ x: sx + i * (w + gap), y: 14, w: w, h: 30, idx: i });
    }
  }

  p.mousePressed = function () {
    layoutBtns();
    for (var i = 0; i < btns.length; i++) {
      var b = btns[i];
      if (p.mouseX >= b.x && p.mouseX <= b.x + b.w && p.mouseY >= b.y && p.mouseY <= b.y + b.h) {
        active = b.idx;
      }
    }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    layoutBtns();
    var m = modes[active];
    p.textSize(13);
    for (var i = 0; i < btns.length; i++) {
      var b = btns[i];
      var on = i === active;
      p.stroke(on ? p.color(36, 70, 216) : p.color(20, 24, 31, 30));
      p.strokeWeight(1);
      p.fill(on ? p.color(36, 70, 216) : p.color(250, 250, 251));
      p.rect(b.x, b.y, b.w, b.h, 5);
      p.noStroke();
      p.fill(on ? p.color(250, 250, 251) : p.color(20, 24, 31));
      p.textAlign(p.CENTER, p.CENTER);
      p.text(modes[i].label, b.x + b.w / 2, b.y + b.h / 2);
    }

    var R = m.shape[0], C = m.shape[1];
    var slotW = Math.min(42, (p.width - 48) / 12);
    var bx = (p.width - slotW * 12) / 2, by = p.height - 86;
    var gridTop = 74, gridBot = by - 26;
    var cs = Math.min(44, (p.width - 80) / C, 160 / R, (gridBot - gridTop) / R);
    var gx = (p.width - cs * C) / 2;
    var gy = Math.round(gridTop + (gridBot - gridTop - cs * R) / 2);
    var hr = -1, hc = -1, hOff = -1;
    for (var r = 0; r < R; r++) {
      for (var c = 0; c < C; c++) {
        var cx = gx + c * cs, cy = gy + r * cs;
        if (p.mouseX >= cx && p.mouseX <= cx + cs && p.mouseY >= cy && p.mouseY <= cy + cs) {
          hr = r; hc = c; hOff = m.base + r * m.strides[0] + c * m.strides[1];
        }
      }
    }

    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.CENTER);
    p.text("shape (" + R + ", " + C + ")   strides (" + m.strides[0] + ", " + m.strides[1] + ") bytes", p.width / 2, 60);
    for (r = 0; r < R; r++) {
      for (c = 0; c < C; c++) {
        var off = m.base + r * m.strides[0] + c * m.strides[1];
        var val = Math.round(off / 8);
        var x = gx + c * cs, y = gy + r * cs;
        var sel = (r === hr && c === hc);
        p.stroke(sel ? p.color(255, 79, 31) : p.color(20, 24, 31, 30));
        p.fill(sel ? p.color(255, 79, 31) : p.color(250, 250, 251));
        p.rect(x + 2, y + 2, cs - 4, cs - 4, 4);
        p.noStroke();
        p.fill(sel ? p.color(250, 250, 251) : p.color(20, 24, 31));
        p.text(val, x + cs / 2, y + cs / 2);
      }
    }

    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.BOTTOM);
    p.text("Flat 96-byte buffer (12 int64 slots, 8 bytes each)", p.width / 2, by - 6);
    for (var k = 0; k < 12; k++) {
      var sx2 = bx + k * slotW;
      var hot = hOff === k * 8;
      p.stroke(hot ? p.color(255, 79, 31) : p.color(20, 24, 31, 30));
      p.fill(hot ? p.color(255, 79, 31) : p.color(250, 250, 251));
      p.rect(sx2 + 1, by, slotW - 2, 34, 3);
      p.noStroke();
      p.fill(hot ? p.color(250, 250, 251) : p.color(20, 24, 31));
      p.textAlign(p.CENTER, p.CENTER);
      p.text(k, sx2 + slotW / 2, by + 17);
      p.fill(110, 118, 129);
      p.text(k * 8, sx2 + slotW / 2, by + 46);
    }

    p.fill(hr >= 0 ? p.color(255, 79, 31) : p.color(110, 118, 129));
    p.textAlign(p.CENTER, p.CENTER);
    if (hr >= 0) {
      p.text("cell [" + hr + ", " + hc + "] -> offset " + m.base + " + " + hr + "*(" + m.strides[0] + ") + " + hc + "*(" + m.strides[1] + ") = " + hOff + " bytes", p.width / 2, p.height - 16);
    } else {
      p.text("Hover a grid cell to inspect its byte offset", p.width / 2, p.height - 16);
    }
  };
}
```

## The idea

Every NumPy `ndarray` has two parts. The first is a contiguous chunk of raw bytes in memory. The second is metadata describing how to interpret those bytes: the data type (`dtype`, with byte width `itemsize`), the `shape` (length of each axis) and the **strides** (how many bytes to jump in memory when you increment each index by one).

In row-major (C-contiguous) order, moving one column to the right steps forward by one element (`itemsize` bytes). Moving one row down skips an entire row (`columns * itemsize` bytes).

Because indexing is just arithmetic on strides, many common operations create a **view** that points at the same raw buffer:

- **Transpose** (`.T`) swaps the shape tuple and swaps the stride tuple.
- **Basic slicing** (`a[::2, ::2]`) multiplies the strides by the step size and shifts the starting pointer if the slice does not begin at zero.
- **Reversing** (`a[:, ::-1]`) flips the sign of a stride to negative and moves the starting pointer to the end of that row.
- **Sliding windows** (`sliding_window_view`) repeat a stride across two axes so adjacent windows overlap in memory.

A view is fast and saves RAM, but it carries two traps. First, mutating a view changes the original array and every other view sharing that buffer. Second, fancy indexing (passing a list of indices or a boolean mask) cannot be expressed as constant strides, so NumPy returns a **copy**. Reshaping a non-contiguous view, such as flattening a transposed matrix with `.reshape(12)`, also forces a copy when no single pair of strides matches the requested shape.

## The formula

To find the byte location of element $(i_0, i_1, \dots, i_{k-1})$ inside a $k$-dimensional array, NumPy multiplies each index by its stride and sums the results:

$$
\text{offset}(i_0, i_1, \dots, i_{k-1}) = b + \sum_{d=0}^{k-1} i_d \cdot s_d
$$

Here $b$ is the base byte offset where the view starts inside the underlying buffer, $i_d$ is the zero-based index along axis $d$, and $s_d$ is the stride in bytes along axis $d$. For a C-contiguous 2D array with $R$ rows, $C$ columns and element size $w$ bytes, $b = 0$, $s_0 = C \cdot w$, and $s_1 = w$.

## The worked example

Take `a = np.arange(12, dtype=np.int64).reshape(3, 4)`. Each `int64` holds 8 bytes, so the entire buffer uses $12 \times 8 = 96$ bytes.

| Array | Expression | Shape | Strides (bytes) | Shares memory? |
|---|---|---|---|---|
| `a` | base array | `(3, 4)` | `(32, 8)` | yes (owner) |
| `t` | `a.T` | `(4, 3)` | `(8, 32)` | `True` |
| `s` | `a[::2, ::2]` | `(2, 2)` | `(64, 16)` | `True` |
| `f` | `a[:, ::-1]` | `(3, 4)` | `(32, -8)` | `True` |
| `c` | `a[[0, 2], [1, 3]]` | `(2,)` | `(8,)` | `False` |

Check element `9` inside `a`: it sits at row 2, column 1, so its offset is $2 \times 32 + 1 \times 8 = 72$ bytes. In the transpose `t`, the shape and strides swap, so `t[1, 2]` computes $1 \times 8 + 2 \times 32 = 72$ bytes and reads the same value `9`. However, `t` is no longer C-contiguous (`C_CONTIGUOUS` is `False`; `F_CONTIGUOUS` is `True`).

In the step slice `s = a[::2, ::2]`, both strides double to `(64, 16)`. Thus `s[1, 1]` jumps to $1 \times 64 + 1 \times 16 = 80$ bytes and reads `10`. Setting `s[0, 0] = 99` writes directly to byte offset 0, so both `a[0, 0]` and `t[0, 0]` immediately read `99`, while the fancy-indexed copy `c[0]` stays `1`.

Calling `t.reshape(12)` forces a copy (`shares_memory` is `False`) because reading `t` in row-major order jumps around the buffer in a non-uniform pattern. By contrast, `sliding_window_view` over an 8-element `int64` token sequence with window size 3 produces shape `(6, 3)` and strides `(8, 8)`. Both axes step by 8 bytes, so six overlapping windows consume zero extra bytes.

## Try it in Python

This block reproduces every shape, stride, byte offset and memory-sharing check from the worked example.

```python
import numpy as np

a = np.arange(12, dtype=np.int64).reshape(3, 4)
print("a shape:", a.shape, "strides:", a.strides, "itemsize:", a.itemsize, "nbytes:", a.nbytes)

i, j = 2, 1
offset_a = i * a.strides[0] + j * a.strides[1]
print(f"a[{i},{j}] = {a[i, j]}, byte offset = {offset_a}")

t = a.T
print("t shape:", t.shape, "strides:", t.strides, "shares_memory:", np.shares_memory(a, t))
print("t C_CONTIGUOUS:", t.flags["C_CONTIGUOUS"], "F_CONTIGUOUS:", t.flags["F_CONTIGUOUS"])
print(f"t[1,2] = {t[1, 2]}, byte offset = {1 * t.strides[0] + 2 * t.strides[1]}")

s = a[::2, ::2]
print("s shape:", s.shape, "strides:", s.strides, "shares_memory:", np.shares_memory(a, s))
print(f"s[1,1] = {s[1, 1]}, byte offset = {1 * s.strides[0] + 1 * s.strides[1]}")

f = a[:, ::-1]
print("f shape:", f.shape, "strides:", f.strides, "shares_memory:", np.shares_memory(a, f))
print("f[0,0]:", f[0, 0], "f[0,3]:", f[0, 3])

c = a[[0, 2], [1, 3]]
print("fancy c:", c, "shares_memory:", np.shares_memory(a, c))

r_copy = t.reshape(12)
print("t.reshape(12) shares_memory:", np.shares_memory(a, r_copy))

s[0, 0] = 99
print("after s[0,0]=99 -> a[0,0]:", a[0, 0], "t[0,0]:", t[0, 0], "c[0]:", c[0])

tokens = np.arange(10, 18, dtype=np.int64)
win = np.lib.stride_tricks.sliding_window_view(tokens, window_shape=3)
print("win shape:", win.shape, "strides:", win.strides, "shares_memory:", np.shares_memory(tokens, win))
print("win[0]:", win[0], "win[5]:", win[5])
```

## Where this shows up in LLMs

PyTorch tensors and JAX arrays use the same stride-based model as NumPy. Reshaping a hidden-state tensor to split out attention heads and transposing axes before the attention matrix multiply are metadata operations that avoid moving gigabytes of activations. On the flip side, calling `.reshape()` or `.view()` after a transpose can either trigger a hidden copy or raise an error when strides are no longer contiguous, so checking memory layout matters when profiling inference and training loops.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "For a C-contiguous int64 array a of shape (3, 4), what are the strides of a.T in bytes?",
      "options": ["(32, 8)", "(8, 32)", "(24, 8)", "(8, 24)"],
      "answer": 1,
      "explain": "Transposing swaps the shape from (3, 4) to (4, 3) and swaps the strides from (32, 8) to (8, 32) without copying data. The options with 24 confuse the transposed column count with the original row width."
    },
    {
      "q": "In the worked example, what happens to a[0, 0] after running s[0, 0] = 99?",
      "options": [
        "a[0, 0] stays 0 because s is a slice copy",
        "NumPy raises a ValueError because s is read-only",
        "a[0, 0] becomes 99 because s shares the same 96-byte buffer",
        "Only t[0, 0] changes while a[0, 0] stays 0"
      ],
      "answer": 2,
      "explain": "Basic slicing like a[::2, ::2] creates a view pointing to the same underlying bytes, so writing through s mutates both a and t immediately."
    },
    {
      "q": "Which operation always allocates a new copy of the data?",
      "options": [
        "Fancy indexing with integer arrays, a[[0, 2], [1, 3]]",
        "Transposing with a.T",
        "Reversing columns with a[:, ::-1]",
        "Creating windows with sliding_window_view"
      ],
      "answer": 0,
      "explain": "Arbitrary index lists generally have no constant stride, so NumPy must copy the selected elements into a new buffer. Transposes, negative slices and sliding windows all keep constant strides."
    },
    {
      "q": "Why does a sliding window of size 3 over an 8-element int64 array have strides (8, 8)?",
      "options": [
        "Because NumPy copies each window into a 2D block",
        "Because each element is 4 bytes wide and repeated twice",
        "Because windows cannot overlap without negative strides",
        "Because moving to the next window or the next token inside a window both advance by one 8-byte element"
      ],
      "answer": 3,
      "explain": "Advancing one position along either axis shifts forward by a single int64 element (8 bytes). That lets six overlapping windows share the original 64-byte token buffer with zero extra memory."
    }
  ]
}
```
