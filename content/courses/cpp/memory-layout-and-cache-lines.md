---
title: "Memory layout and cache lines"
summary: "Contiguous arrays and tight structs fit more useful bytes into each cache line, so the CPU spends less time waiting on memory."
---

Modern CPUs do arithmetic much faster than they read main memory. When a program asks for a single 4-byte float, the CPU does not fetch 4 bytes. It fetches a whole cache line, commonly 64 bytes, because nearby bytes are likely to be needed next. How you arrange fields and arrays decides whether the other 60 bytes are useful data or wasted space.

Drag left and right across the sketch below to change the stride. It reads four `float32` elements starting at index 0 from a 64-element array arranged into four 64-byte cache lines. Watch how a small stride stays inside one line while a large stride pulls all four lines from memory for the same four numbers.

```p5
// @title Cache lines touched by a strided read
// @height 340
// @caption Drag left and right to change the stride from 1 to 16 and watch how many 64-byte cache lines are loaded.
function sketch(p, size) {
  var stride = 1;
  var cols = 16;
  var rows = 4;
  var reads = 4;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      stride = Math.round(p.constrain(p.map(p.mouseX, 24, p.width - 24, 1, 16), 1, 16));
    }
  };

  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      stride = Math.round(p.constrain(p.map(p.mouseX, 24, p.width - 24, 1, 16), 1, 16));
    }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    var accessed = {};
    var touched = {};
    var lineCount = 0;
    var idxList = [];
    for (var k = 0; k < reads; k++) {
      var idx = k * stride;
      accessed[idx] = true;
      idxList.push(idx);
      var line = Math.floor(idx / cols);
      if (!touched[line]) {
        touched[line] = true;
        lineCount++;
      }
    }

    var left = 72;
    var right = p.width - 24;
    var top = 66;
    var cellW = (right - left) / cols;
    var cellH = 38;
    var rowGap = 14;

    p.textSize(13);
    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("Stride: " + stride + " floats (" + (stride * 4) + " bytes)", left, 24);
    p.fill(36, 70, 216);
    p.text("Indices: " + idxList.join(", "), left, 44);

    for (var r = 0; r < rows; r++) {
      var y = top + r * (cellH + rowGap);
      if (touched[r]) {
        p.stroke(36, 70, 216);
        p.strokeWeight(2);
        p.noFill();
        p.rect(left - 3, y - 3, right - left + 6, cellH + 6, 4);
      }
      p.noStroke();
      p.fill(touched[r] ? 36 : 110, touched[r] ? 70 : 118, touched[r] ? 216 : 129);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text("Line " + r, left - 12, y + cellH / 2);

      for (var c = 0; c < cols; c++) {
        var id = r * cols + c;
        var x = left + c * cellW;
        if (accessed[id]) {
          p.fill(255, 79, 31);
        } else if (touched[r]) {
          p.fill(36, 70, 216, 45);
        } else {
          p.fill(250, 250, 251);
        }
        p.stroke(20, 24, 31, 30);
        p.strokeWeight(1);
        p.rect(x + 1, y, cellW - 2, cellH, 2);

        if (cellW >= 24) {
          p.noStroke();
          p.fill(accessed[id] ? 250 : 110, accessed[id] ? 250 : 118, accessed[id] ? 251 : 129);
          p.textAlign(p.CENTER, p.CENTER);
          p.text(id, x + cellW / 2, y + cellH / 2);
        }
      }
    }

    var bytesLoaded = lineCount * 64;
    var bytesUsed = reads * 4;
    var pct = (100 * bytesUsed / bytesLoaded).toFixed(1);
    var summaryY = top + rows * (cellH + rowGap) + 18;
    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.CENTER);
    p.text(
      "Cache lines loaded: " + lineCount + " (" + bytesLoaded + " bytes loaded, " + bytesUsed + " bytes used, " + pct + "%)",
      left,
      summaryY
    );
    p.fill(110, 118, 129);
    p.text("Orange: requested float32 (4 bytes). Blue outline: 64-byte cache line fetched.", left, summaryY + 22);
  };
}
```

## Why contiguous arrays are fast

A cache line is the smallest chunk moved between main memory and the CPU cache. For a 64-byte cache line and 4-byte `float32` values, one line holds exactly 16 numbers side by side.

When a loop walks a contiguous array at stride 1, the first read pays the memory miss and brings 16 floats into cache. The next 15 reads hit the cache directly. Hardware prefetchers also notice sequential addresses and fetch upcoming lines before the loop asks for them.

A strided loop breaks this pattern. If you jump by 16 floats on every step (such as reading a column of a row-major matrix with 16 columns), every single read lands in a different cache line. The CPU still moves 64 bytes each time, yet your code uses only 4 of them.

For an array of $n$ elements of size $b$ bytes read with stride $s$ elements into cache lines of size $L$ bytes, the number of cache lines spanned by a contiguous scan is:

$$
\text{lines} = \left\lceil \frac{n \cdot b}{L} \right\rceil
$$

Here $n$ is the element count, $b$ is bytes per element, and $L$ is the cache line size in bytes (typically 64). Keeping $b$ small and walking sequentially minimises $\text{lines}$.

## Struct layout and padding

The same byte-level rules govern C++ structs. CPUs require (or strongly prefer) each field to sit at a memory address divisible by its alignment, which for primitive types usually equals its size: 1 byte for `int8_t`, 4 bytes for `int32_t`, and 8 bytes for `int64_t`.

To satisfy those alignments, the compiler inserts silent padding bytes between fields and at the end of the struct. The final size is rounded up to a multiple of the largest field alignment so that every element inside an array stays properly aligned.

## The worked example

Consider a metadata struct that stores one tensor shard entry. It holds the exact same three fields in two different orders:

```cpp
// Not runnable here: illustrates C++ struct alignment and sizeof.
#include <cstdint>

struct Bad {
  int8_t flag;     // 1 byte
  int64_t offset;  // 8 bytes
  int32_t dim;     // 4 bytes
};

struct Good {
  int64_t offset;  // 8 bytes
  int32_t dim;     // 4 bytes
  int8_t flag;     // 1 byte
};
```

The raw field bytes add up to $1 + 8 + 4 = 13$ bytes in both structs. Now trace the byte offsets on a standard 64-bit platform where each type's alignment equals its size:

| Struct | Field order and padding | Total `sizeof` | Padding bytes |
|---|---|---|---|
| `Bad` | `flag` (0), 7 pad (1..7), `offset` (8..15), `dim` (16..19), 4 tail pad (20..23) | 24 bytes | 11 bytes |
| `Good` | `offset` (0..7), `dim` (8..11), `flag` (12), 3 tail pad (13..15) | 16 bytes | 3 bytes |

Ordering fields from largest to smallest eliminates 8 bytes of padding per struct. If you store 1,000 such structs in a contiguous `std::vector` (an illustrative count), `Bad` occupies $24{,}000$ bytes and spans $\lceil 24{,}000 / 64 \rceil = 375$ cache lines. `Good` occupies $16{,}000$ bytes and spans $\lceil 16{,}000 / 64 \rceil = 250$ cache lines. The ratio is $375 / 250 = 1.5$, meaning `Bad` drags 50% more cache lines across the memory bus for identical information.

## Simulating the counts in Python

This Python block does not time hardware caches. It computes the exact struct sizes from field alignments and counts the unique 64-byte cache lines touched when reading 64 `float32` values from a 1,024-element NumPy array at strides 1, 4, 8 and 16.

```python
import numpy as np

def struct_size(field_sizes):
    offset = 0
    max_align = 1
    for size in field_sizes:
        max_align = max(max_align, size)
        rem = offset % size
        if rem != 0:
            offset += size - rem
        offset += size
    tail = offset % max_align
    if tail != 0:
        offset += max_align - tail
    return offset

bad_fields = [1, 8, 4]
good_fields = [8, 4, 1]
bad_bytes = struct_size(bad_fields)
good_bytes = struct_size(good_fields)
print("Bad sizeof:", bad_bytes, "padding:", bad_bytes - sum(bad_fields))
print("Good sizeof:", good_bytes, "padding:", good_bytes - sum(good_fields))
print("Lines for 1000 Bad:", (bad_bytes * 1000 + 63) // 64)
print("Lines for 1000 Good:", (good_bytes * 1000 + 63) // 64)

# Simulate cache-line access counts on a 1024-element float32 array
arr = np.arange(1024, dtype=np.float32)
line_bytes = 64
reads = 64
useful_bytes = reads * arr.itemsize
for stride in (1, 4, 8, 16):
    indices = np.arange(reads) * stride
    line_ids = (indices * arr.itemsize) // line_bytes
    unique_lines = int(np.unique(line_ids).size)
    loaded_bytes = unique_lines * line_bytes
    used_pct = round(100.0 * useful_bytes / loaded_bytes, 2)
    print(f"stride {stride:>2}: lines={unique_lines:>2}, loaded={loaded_bytes:>4}B, used={used_pct}%")
```

Expected output: `Bad sizeof: 24 padding: 11`, `Good sizeof: 16 padding: 3`, `Lines for 1000 Bad: 375`, `Lines for 1000 Good: 250`, and for the strided reads: stride 1 touches 4 lines (256B loaded, 100.0% used), stride 4 touches 16 lines (1024B, 25.0%), stride 8 touches 32 lines (2048B, 12.5%), and stride 16 touches 64 lines (4096B, 6.25%).

## Where this shows up in LLMs

Transformer inference spends much of its time moving weights, activations and KV cache tensors between memory and compute units. Storing tensors as flat contiguous buffers, grouping related metadata without wasted padding, and walking the innermost dimension at stride 1 keeps those transfers efficient. When a tensor is transposed without copying, its strides change, and a naive kernel that walks the slow dimension can lose most of its memory bandwidth.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why is sizeof(Bad) equal to 24 bytes instead of 13 bytes?",
      "options": [
        "C++ adds a hidden 11-byte header to every struct",
        "Alignment padding fills 7 bytes after flag and 4 tail bytes after dim",
        "int64_t actually occupies 16 bytes on 64-bit CPUs",
        "The compiler rounds every struct up to a multiple of 24"
      ],
      "answer": 1,
      "explain": "offset requires 8-byte alignment, so 7 bytes follow flag. The total is then padded from 20 to 24 bytes so it is a multiple of 8, the largest field alignment."
    },
    {
      "q": "How many 4-byte float32 elements fit inside one 64-byte cache line?",
      "options": ["4", "8", "16", "64"],
      "answer": 2,
      "explain": "64 divided by 4 equals 16 contiguous float32 values per cache line. Reading 64 bytes for a single float wastes 60 bytes unless nearby elements are used."
    },
    {
      "q": "Reading 64 float32 elements at stride 16 touches how many unique 64-byte cache lines in the simulation?",
      "options": ["4", "16", "32", "64"],
      "answer": 3,
      "explain": "Each step jumps 16 elements, or 64 bytes, landing in a brand-new cache line every time. Stride 1 touches only 4 lines for the same 64 elements."
    }
  ]
}
```
