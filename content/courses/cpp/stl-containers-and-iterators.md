---
title: "STL containers and iterators"
summary: "How standard C++ containers arrange memory, trade lookup speed for cache locality, and share algorithms through iterators."
---

Picking a container in C++ decides more than big-O complexity. Two containers with the same linear scan cost can behave very differently on real hardware depending on whether elements sit side by side or live in scattered heap nodes. Iterators sit between containers and algorithms so one loop or sort works without knowing how bytes are laid out.

Click the three container buttons in the sketch below to compare `std::vector`, `std::deque`, and `std::list` holding 12 `float32` elements. Watch how contiguous storage keeps every element inside one 64-byte cache line, while chunked and node-based layouts add extra heap blocks and pointer links.

```p5
// @title Memory layout of three STL containers
// @height 340
// @caption Click vector, deque, or list to compare heap allocations and cache lines for 12 floats.
function sketch(p, size) {
  var mode = 0;
  var labels = ["std::vector", "std::deque", "std::list"];
  var notes = [
    "One contiguous block: 12 floats = 48 B, 1 heap allocation, 1 cache line (64 B).",
    "Fixed chunks (4 floats each here): 3 heap allocations, 1 chunk pointer table.",
    "One node per element: 12 heap allocations, prev/next pointers add 16 B per float."
  ];

  function btnRect(i) {
    var sx = (p.width - (3 * 114 + 2 * 12)) / 2;
    return { x: sx + i * 126, y: 20, w: 114, h: 32 };
  }
  function inR(mx, my, r) { return mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h; }

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  p.mousePressed = function () {
    for (var i = 0; i < 3; i++) {
      if (inR(p.mouseX, p.mouseY, btnRect(i))) { mode = i; return; }
    }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    p.textSize(13);

    for (var i = 0; i < 3; i++) {
      var r = btnRect(i), sel = i === mode;
      if (sel) { p.stroke(36, 70, 216); p.strokeWeight(2); p.fill(36, 70, 216, 28); }
      else { p.stroke(20, 24, 31, 30); p.strokeWeight(1); p.fill(250, 250, 251); }
      p.rect(r.x, r.y, r.w, r.h, 6);
      p.noStroke();
      if (sel) { p.fill(36, 70, 216); } else { p.fill(20, 24, 31); }
      p.textAlign(p.CENTER, p.CENTER);
      p.text(labels[i], r.x + r.w / 2, r.y + r.h / 2);
    }

    var L = 24, R = p.width - 24, W = R - L;
    if (mode === 0) {
      var cw = Math.min(44, (W - 20) / 12);
      var bx = (p.width - cw * 12) / 2, by = 118;
      p.stroke(14, 140, 122); p.strokeWeight(2); p.fill(14, 140, 122, 20);
      p.rect(bx - 6, by - 10, cw * 12 + 12, 62, 6);
      p.noStroke(); p.fill(14, 140, 122); p.textAlign(p.LEFT, p.BOTTOM);
      p.text("1 heap block (1 cache line, stride 1)", bx - 6, by - 14);
      for (var v = 0; v < 12; v++) {
        p.stroke(20, 24, 31, 30); p.strokeWeight(1); p.fill(36, 70, 216, 35);
        p.rect(bx + v * cw, by, cw - 2, 42, 3);
        p.noStroke(); p.fill(20, 24, 31); p.textAlign(p.CENTER, p.CENTER);
        p.text(v, bx + v * cw + (cw - 2) / 2, by + 21);
      }
      p.fill(110, 118, 129); p.textAlign(p.LEFT, p.TOP);
      p.text("Contiguous iterator: pointer arithmetic jumps straight to element k.", bx - 6, by + 64);
    } else if (mode === 1) {
      var mapY = 92, chunkY = 170;
      var chunkGap = 18;
      var chunkW = Math.min(180, (W - chunkGap * 2) / 3);
      var dx0 = (p.width - (3 * chunkW + 2 * chunkGap)) / 2;
      p.noStroke(); p.fill(110, 118, 129); p.textAlign(p.LEFT, p.CENTER);
      p.text("Map of chunk pointers", dx0, mapY - 12);
      for (var c = 0; c < 3; c++) {
        var cx = dx0 + c * (chunkW + chunkGap);
        var mx = cx + (chunkW - 76) / 2;
        p.stroke(255, 79, 31); p.strokeWeight(1.5); p.fill(255, 79, 31, 20);
        p.rect(mx, mapY, 76, 26, 4);
        p.noStroke(); p.fill(20, 24, 31); p.textAlign(p.CENTER, p.CENTER);
        p.text("ptr " + c, mx + 38, mapY + 13);
        p.stroke(255, 79, 31); p.strokeWeight(1.5);
        p.line(mx + 38, mapY + 26, cx + chunkW / 2, chunkY - 8);
        p.stroke(36, 70, 216); p.strokeWeight(1.5); p.fill(36, 70, 216, 18);
        p.rect(cx - 4, chunkY - 8, chunkW + 8, 56, 5);
        var cellW = chunkW / 4;
        for (var j = 0; j < 4; j++) {
          p.stroke(20, 24, 31, 30); p.strokeWeight(1); p.fill(250, 250, 251);
          p.rect(cx + j * cellW + 1, chunkY, cellW - 2, 40, 2);
          p.noStroke(); p.fill(20, 24, 31);
          p.text(c * 4 + j, cx + j * cellW + cellW / 2, chunkY + 20);
        }
      }
      p.noStroke(); p.fill(110, 118, 129); p.textAlign(p.LEFT, p.TOP);
      p.text("Random-access iterator: fast push_front/back, illustrative 4-float chunks.", dx0, chunkY + 60);
    } else {
      var cols = 4, cellNw = Math.min(118, (W - 3 * 22) / 4);
      var lx0 = (p.width - (cols * cellNw + (cols - 1) * 22)) / 2;
      var rows = 3, rh = 56;
      for (var n = 0; n < 12; n++) {
        var row = Math.floor(n / cols), col = n % cols;
        var nx = lx0 + col * (cellNw + 22);
        var ny = 82 + row * rh;
        p.stroke(255, 79, 31); p.strokeWeight(1.5); p.fill(255, 79, 31, 18);
        p.rect(nx, ny, cellNw, 36, 4);
        p.noStroke(); p.fill(20, 24, 31); p.textAlign(p.CENTER, p.CENTER);
        p.text("p|" + n + "|n", nx + cellNw / 2, ny + 18);
        if (n < 11) {
          p.stroke(110, 118, 129); p.strokeWeight(1.5);
          if (col < cols - 1) {
            p.line(nx + cellNw, ny + 18, nx + cellNw + 22, ny + 18);
          } else {
            p.line(nx + cellNw / 2, ny + 36, nx + cellNw / 2, ny + rh);
          }
        }
      }
      p.noStroke(); p.fill(110, 118, 129); p.textAlign(p.LEFT, p.TOP);
      p.text("Bidirectional iterator: scattered heap nodes, up to 12 cache lines.", lx0, 250);
    }

    p.noStroke(); p.fill(20, 24, 31); p.textAlign(p.LEFT, p.CENTER);
    p.text(notes[mode], L, p.height - 46);
    p.fill(110, 118, 129);
    p.text("Actual chunk sizes and allocator metadata depend on the standard library and OS.", L, p.height - 22);
  };
}
```

## Containers and memory trade-offs

The C++ Standard Template Library (STL) groups containers by how they store elements:

- **Sequence, contiguous (`std::array`, `std::vector`).** Elements sit tightly in memory with zero per-element pointers. Sequential scans stream through cache lines and vectorise cleanly. `std::vector` grows its heap buffer geometrically when capacity runs out, giving amortised constant-time `push_back`.
- **Sequence, chunked (`std::deque`).** Elements live in fixed-size blocks tracked by a small pointer map. Both ends support fast insertion without relocating existing chunks, at the cost of one extra pointer lookup on indexing.
- **Sequence, node-based (`std::list`).** Each element lives in its own heap node carrying `prev` and `next` pointers. Splicing and keeping pointers valid across inserts are cheap, yet scanning hops across scattered heap addresses.
- **Associative and unordered (`std::map`, `std::unordered_map`).** `std::map` stores sorted key-value pairs in a balanced tree (logarithmic lookup). `std::unordered_map` hashes keys into buckets for average constant-time lookup, though typical chained implementations also allocate one heap node per entry.

Default to `std::vector` whenever you do not need fast middle deletion, sorted iteration, or key-based lookup. Calling `reserve(n)` when the final count is roughly known skips every intermediate reallocation and copy.

## Iterators and invalidation

An iterator is a lightweight handle that points to an element inside a container and knows how to advance. Algorithms request only the weakest iterator category they need:

| Category | Operations supported | Example container | Typical algorithm |
|---|---|---|---|
| Forward | Read/write, `++` | `std::forward_list`, `std::unordered_map` | `std::find` |
| Bidirectional | Forward plus `--` | `std::list`, `std::map` | `std::reverse` |
| Random-access | Bidirectional plus `+ k`, `it[k]` | `std::deque` | `std::sort` |
| Contiguous | Random-access with adjacent memory | `std::vector`, `std::array` | Raw SIMD pointer scan |

This separation lets `std::find` scan a `std::vector` or a `std::list` with identical source code, while `std::sort` refuses `std::list` iterators because sorting needs random-access jumps.

Be careful with **iterator invalidation**. If a `std::vector` runs out of capacity during `push_back`, it allocates a larger buffer, moves elements over, and frees the old buffer. Every saved pointer, reference, or iterator into the old buffer immediately dangles. Node-based containers avoid invalidation on insert because existing nodes stay at fixed addresses.

## Cost formulas

For a doubly linked `std::list<T>` on a 64-bit platform (pointer size $p = 8$ bytes) where the node struct aligns to its largest field $a$:

$$
b_{\text{node}} = \left\lceil \frac{\text{sizeof}(T) + 2p}{a} \right\rceil \cdot a
$$

Here $\text{sizeof}(T)$ is the element size in bytes, $p$ is the pointer size (8 bytes on 64-bit platforms), and $a$ is the node alignment (8 bytes when pointers are the widest field). This formula counts only the node fields before any heap allocator header.

For `std::vector` growing by doubling capacity ($1, 2, 4, 8, \dots$) across $n \ge 2$ appends, the exact number of element copies triggered by reallocations is:

$$
C(n) = \sum_{k=0}^{m-1} 2^k = 2^m - 1, \qquad m = \lceil \log_2 n \rceil
$$

Here $m$ is the exponent of the final power-of-two capacity $2^m$, and $C(n)$ counts elements copied when migrating from each full buffer to the next.

## The worked example

Compare `std::vector<float>` and `std::list<float>` storing $n = 1{,}000$ `float32` values (4 bytes each) on a 64-bit platform with 64-byte cache lines:

1. **Reserved `std::vector<float>`:** payload is $1{,}000 \times 4 = 4{,}000$ bytes in 1 heap allocation. Scanning spans $\lceil 4{,}000 / 64 \rceil = 63$ cache lines (`4,032` bytes fetched), giving `99.21%` useful bytes per line.
2. **`std::list<float>` (before allocator metadata):** each node holds two 8-byte pointers plus a 4-byte float (`20` bytes) padded to an 8-byte boundary, so $b_{\text{node}} = 24$ bytes (`4` bytes of padding). Across 1,000 nodes that is `24,000` bytes (`6.0x` larger than the vector). In the worst case where every heap node lands in its own cache line, a scan touches `1,000` cache lines (`64,000` bytes fetched, `15.87x` more than the vector), leaving only `6.25%` useful bytes.
3. **Unreserved `push_back` doubling for $n = 1{,}000$:** starting at capacity 0, capacities grow through `1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024`. That takes `11` heap allocations (1 initial allocation plus 10 reallocations that copy existing items), triggering $1 + 2 + \dots + 512 = 1{,}023$ copies (`1.023` copies per appended element) and leaving `96` spare bytes unused. Calling `reserve(1000)` cuts that to `1` allocation, `0` copies, and `0` spare bytes.

| Container / pattern | Allocations | Payload bytes | Worst-case cache lines | Extra element copies |
|---|---|---|---|---|
| `std::vector<float>` with `reserve(1000)` | 1 | 4,000 | 63 | 0 |
| `std::vector<float>` without `reserve` | 11 | 4,096 | 63 | 1,023 |
| `std::list<float>` (node fields only) | 1,000 | 24,000 | 1,000 | 0 |

## Reproducing the counts in Python

This script checks the aligned node size, compares cache-line counts for `std::vector` and `std::list`, and traces every capacity-doubling step up to `n = 1000`.

```python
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

n = 1000
elem_bytes = 4
line_bytes = 64

vec_bytes = n * elem_bytes
vec_lines = (vec_bytes + line_bytes - 1) // line_bytes
vec_util = round(100.0 * vec_bytes / (vec_lines * line_bytes), 2)

node_fields = [8, 8, 4]  # prev ptr, next ptr, float32
node_bytes = struct_size(node_fields)
list_bytes = n * node_bytes
list_lines_worst = n
list_util_worst = round(100.0 * vec_bytes / (list_lines_worst * line_bytes), 2)

print(f"vector bytes={vec_bytes}, lines={vec_lines}, fetched={vec_lines * line_bytes}B, util={vec_util}%")
print(f"list node_sizeof={node_bytes}B (padding={node_bytes - sum(node_fields)}B)")
print(f"list total_payload={list_bytes}B, worst_lines={list_lines_worst}, fetched={list_lines_worst * line_bytes}B, util={list_util_worst}%")
print(f"ratios: payload={round(list_bytes / vec_bytes, 1)}x, worst_lines={round(list_lines_worst / vec_lines, 2)}x")

cap, size, allocs, copies = 0, 0, 0, 0
for _ in range(n):
    if size == cap:
        new_cap = 1 if cap == 0 else cap * 2
        copies += size
        cap = new_cap
        allocs += 1
    size += 1

print(f"no reserve: allocs={allocs}, total_copies={copies}, final_cap={cap}, spare_bytes={(cap - n) * elem_bytes}")
print(f"copies per element={round(copies / n, 3)}")
```

## Where this shows up in LLMs

Tokenisers and inference servers store token IDs, batch indices, and KV-cache block tables in `std::vector` with `reserve` so hot loops stay contiguous and skip allocator churn. Hash maps (`std::unordered_map`) handle vocabulary lookups and prefix-cache matching where average constant-time key lookup outweighs extra pointer chasing. When passing views into numeric kernels, engineers expose contiguous data as raw pointers or `std::span` rather than node-based containers.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does std::sort refuse iterators from std::list?",
      "options": [
        "std::list can only store strings",
        "std::list iterators cannot be incremented with ++",
        "std::sort requires random-access iterators, and std::list only provides bidirectional ones",
        "std::list automatically sorts elements on insert"
      ],
      "answer": 2,
      "explain": "std::list links scattered heap nodes so jumping ahead by k positions takes O(k) hops. std::sort needs random-access arithmetic, so std::list provides its own .sort() member instead."
    },
    {
      "q": "In the worked example for 1,000 floats, how many bytes does one std::list<float> node occupy before allocator metadata?",
      "options": ["24 bytes", "4 bytes", "16 bytes", "20 bytes"],
      "answer": 0,
      "explain": "Two 8-byte pointers plus one 4-byte float sum to 20 bytes. Alignment to 8 bytes adds 4 tail padding bytes, making sizeof equal to 24 bytes."
    },
    {
      "q": "What happens to a saved iterator into a std::vector when push_back exceeds capacity?",
      "options": [
        "It automatically tracks the new heap location",
        "It moves backward to index 0",
        "It stays valid until the program exits",
        "It becomes invalidated because the buffer may be reallocated and freed"
      ],
      "answer": 3,
      "explain": "Reallocation allocates a new buffer, moves elements over, and frees the old memory. Reading through the old iterator causes undefined behaviour."
    },
    {
      "q": "Appending 1,000 floats to an empty std::vector with doubling growth causes how many element copies from reallocations?",
      "options": ["0", "1,023", "500", "2,048"],
      "answer": 1,
      "explain": "Capacities double through 1, 2, 4, ..., 512, 1024. The copies sum to 1 + 2 + 4 + ... + 512 = 1,023, whereas reserve(1000) reduces copies to 0."
    }
  ]
}
```
