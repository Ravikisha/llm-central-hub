---
title: "Memory coalescing and shared-memory bank conflicts"
summary: "Coalesced global reads pack a warp into minimal memory transactions, while padded shared-memory layouts keep threads off the same bank."
---

A kernel can have high arithmetic intensity on paper and still run slowly if each warp fetches scattered bytes. Off-chip global memory (HBM) delivers data in fixed-size chunks, so sparse addresses pull in bytes that no thread uses. On-chip shared memory has its own traffic jam: if multiple threads in a warp hit different words inside the same memory bank at once, the hardware serves them one after another.

Drag left and right across the sketch below to change the shared-memory stride `s` (thread `t` reads word `t * s`). The 32 vertical columns are the 32 shared-memory banks. Teal cells mean a bank receives one word (no conflict), while orange stacks show multiple distinct words colliding on the same bank and forcing extra transactions.

```p5
// @title Shared-memory bank conflicts by warp stride
// @height 340
// @caption Drag or click across the canvas to switch stride s among 1, 2, 4, 8, 16, 32 and 33.
function sketch(p, size) {
  var strides = [1, 2, 4, 8, 16, 32, 33];
  var idx = 2;

  function pick() {
    var frac = p.constrain((p.mouseX - 36) / (p.width - 72), 0, 1);
    idx = p.constrain(Math.round(frac * (strides.length - 1)), 0, strides.length - 1);
  }

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = pick;
  p.mouseDragged = pick;

  p.draw = function () {
    p.background(250, 250, 251);
    var s = strides[idx];
    var counts = [];
    var b;
    for (b = 0; b < 32; b++) { counts[b] = 0; }
    for (var t = 0; t < 32; t++) { counts[(t * s) % 32]++; }
    var maxTx = 1;
    var active = 0;
    for (b = 0; b < 32; b++) {
      if (counts[b] > 0) { active++; }
      if (counts[b] > maxTx) { maxTx = counts[b]; }
    }

    var L = 36;
    var R = p.width - 36;
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    var note = s === 33 ? " (padded row stride)" : "";
    p.text("Stride s = " + s + note + "   |   Active banks: " + active + " of 32", L, 16);

    // Selector track
    var ty = 46;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(3);
    p.line(L, ty, R, ty);
    for (var i = 0; i < strides.length; i++) {
      var sx = p.map(i, 0, strides.length - 1, L, R);
      p.noStroke();
      if (i === idx) {
        p.fill(255, 79, 31);
      } else {
        p.fill(110, 118, 129);
      }
      p.circle(sx, ty, i === idx ? 13 : 7);
      p.textAlign(p.CENTER, p.TOP);
      p.text(String(strides[i]), sx, ty + 10);
    }

    // 32 bank columns
    var top = 88;
    var bottom = 268;
    var colW = (R - L) / 32;
    var maxBar = bottom - top;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(L, bottom, R, bottom);

    for (b = 0; b < 32; b++) {
      var x = L + b * colW;
      var c = counts[b];
      if (c > 0) {
        var h = Math.max(8, (c / maxTx) * (maxBar - 18));
        p.noStroke();
        if (c > 1) {
          p.fill(255, 79, 31);
        } else {
          p.fill(14, 140, 122);
        }
        p.rect(x + 2, bottom - h, colW - 4, h, 2);
        if (c > 1) {
          p.fill(20, 24, 31);
          p.textAlign(p.CENTER, p.BOTTOM);
          p.text(String(c), x + colW / 2, bottom - h - 2);
        }
      }
      if (b % 4 === 0 || b === 31) {
        p.noStroke();
        p.fill(110, 118, 129);
        p.textAlign(p.CENTER, p.TOP);
        p.text(String(b), x + colW / 2, bottom + 6);
      }
    }

    p.noStroke();
    if (maxTx === 1) {
      p.fill(14, 140, 122);
    } else {
      p.fill(255, 79, 31);
    }
    p.textAlign(p.LEFT, p.TOP);
    var label = maxTx === 1 ? "1 transaction (conflict-free)" : maxTx + " transactions (" + maxTx + "-way bank conflict)";
    p.text("Shared-memory cost: " + label, L, 296);
    p.fill(110, 118, 129);
    p.text("Bank index = (thread * stride) mod 32", L, 316);
  };
}
```

## Global memory coalescing

A warp contains 32 threads that execute a load instruction together. In a standard GPU memory system, global memory transfers happen in 32-byte **sectors**, grouped into 128-byte cache lines (four sectors per line). **Coalescing** happens when the 32 threads ask for addresses that fall tightly inside the minimum number of sectors.

When 32 threads read consecutive 4-byte floats starting at an aligned address, the warp needs $32 \times 4 = 128$ bytes. That fits into exactly 4 sectors (1 cache line), so every transferred byte is used. If instead each thread jumps by a stride $s$ (thread $t$ reads element $t \cdot s$), the requested bytes spread across more sectors. The memory system still fetches each touched 32-byte sector in full, wasting bandwidth on unwanted gaps.

Alignment matters too. Shifting a stride-1 read by a single 4-byte float moves the final thread into the next 32-byte sector and next 128-byte cache line. Exact sector and line merging depend on the GPU generation and cache settings, so the textbook rule stays simple: keep warp accesses contiguous and aligned to 128 bytes.

## Shared-memory bank conflicts

Shared memory is arranged into 32 independent **banks**, each 4 bytes wide in standard 32-bit mode. Consecutive 4-byte words cycle across the banks, so word index $i$ sits in bank $i \bmod 32$. All 32 banks can serve one thread each in the same cycle.

Two things can happen when a warp accesses shared memory:

- **Broadcast:** If several threads read the exact same word address, the hardware reads it once and broadcasts it to all of them with no penalty.
- **Bank conflict:** If $k$ threads access *different* word addresses that map to the same bank, the hardware serialises those requests into $k$ separate transactions (a $k$-way conflict).

For a warp reading 4-byte words at index $b + s \cdot t$ (with lane $t \in \{0, \dots, 31\}$, base offset $b$, and nonzero stride $s$), the conflict factor follows the greatest common divisor:

$$
\text{bank}(t) = (b + s \cdot t) \bmod 32, \qquad k = \gcd(s, 32)
$$

Here $\text{bank}(t)$ is the bank touched by lane $t$, $s$ is the stride in 4-byte words, $b$ is the starting word index, and $k$ is the worst-case number of distinct words landing on the same bank (transactions needed). When $s = 0$, every thread reads the same word, so broadcast gives 1 transaction instead of 32. When $s$ is odd, $\gcd(s, 32) = 1$, so every lane lands on a distinct bank.

## Padding away a column conflict

Matrix transpose and tiled matrix multiplication write rows into shared memory and read columns back out. A `float tile[32][32]` array has row stride 32, so reading down column 0 touches indices $0, 32, 64, \dots, 992$. Every one of those lands in bank 0, causing a 32-way conflict.

Adding a single unused column turns the declaration into `float tile[32][33]`. Row stride becomes 33, and since $\gcd(33, 32) = 1$, lane $t$ in column 0 now hits bank $(33t) \bmod 32 = t$. All 32 banks fire in parallel for both row and column reads. The snippet below is illustrative CUDA C and is not runnable here.

```text
// CUDA C, illustrative only. Not runnable here.
__global__ void transpose_padded(const float* in, float* out, int width) {
    __shared__ float tile[32][33];  // +1 column removes 32-way bank conflicts
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    // Coalesced global read, bank-conflict-free shared row write
    tile[threadIdx.y][threadIdx.x] = in[y * width + x];
    __syncthreads();
    int ox = blockIdx.y * 32 + threadIdx.x;
    int oy = blockIdx.x * 32 + threadIdx.y;
    // Bank-conflict-free shared column read, coalesced global write
    out[oy * width + ox] = tile[threadIdx.x][threadIdx.y];
}
```

## The worked example

Take a 32-thread warp reading 4-byte floats from base address 0 under the 32-byte sector model, where useful data is always $32 \times 4 = 128$ bytes:

| Stride $s$ (offset) | 32-byte sectors | 128-byte lines | Bytes moved | Useful % | Bank transactions |
|---|---|---|---|---|---|
| 1 (offset 0) | 4 | 1 | 128 | 100.0% | 1 |
| 1 (offset 1) | 5 | 2 | 160 | 80.0% | 1 |
| 2 (offset 0) | 8 | 2 | 256 | 50.0% | 2 |
| 4 (offset 0) | 16 | 4 | 512 | 25.0% | 4 |
| 8 (offset 0) | 32 | 8 | 1024 | 12.5% | 8 |
| 32 (offset 0) | 32 | 32 | 1024 | 12.5% | 32 |
| 33 (shared col) | n/a | n/a | n/a | n/a | 1 |

Look at stride 4: lane 0 reads byte 0, lane 1 reads byte 16, lane 2 reads byte 32, and lane 31 reads byte 496. Those 32 addresses touch 16 distinct 32-byte sectors (512 bytes transferred for 128 useful bytes, so 25.0% efficiency). In shared memory, $\gcd(4, 32) = 4$, so only 8 banks are active and each serves 4 distinct words (4 transactions).

For the `tile[32][32]` vs `tile[32][33]` matrix, reading row 0 uses 32 banks (1 transaction) in both layouts. Reading column 0 uses 1 bank (32 transactions) without padding and 32 banks (1 transaction) with padding. The extra column adds 32 floats, which is 128 bytes on top of 4,096 bytes (a 3.125% space overhead).

## Code

This Python simulation computes sector counts, cache-line counts, byte efficiency, bank conflicts, and the padding overhead for every case in the table.

```python
import math
import numpy as np

def global_read_stats(stride, offset_floats=0, warp_size=32, elem_bytes=4):
    lanes = np.arange(warp_size)
    addrs = (offset_floats + lanes * stride) * elem_bytes
    sectors = np.unique(addrs // 32)
    lines = np.unique(addrs // 128)
    useful = warp_size * elem_bytes
    moved = len(sectors) * 32
    return len(sectors), len(lines), moved, 100.0 * useful / moved

def bank_conflict_stats(word_indices, num_banks=32):
    banks = {}
    for idx in word_indices:
        b = int(idx) % num_banks
        banks.setdefault(b, set()).add(int(idx))
    return len(banks), max(len(w) for w in banks.values())

print("Global reads (32 threads, 4-byte floats):")
for s, off in [(1, 0), (1, 1), (2, 0), (4, 0), (8, 0), (32, 0)]:
    sec, lines, moved, eff = global_read_stats(s, off)
    print(f"  s={s:2d} off={off}: sectors={sec:2d}, lines={lines:2d}, bytes={moved:4d}, useful={round(eff, 1)}%")

print("Shared-memory bank conflicts:")
lanes = np.arange(32)
for s in [0, 1, 2, 4, 8, 16, 32, 33]:
    active, tx = bank_conflict_stats(lanes * s)
    g = 0 if s == 0 else math.gcd(s, 32)
    print(f"  s={s:2d}: active_banks={active:2d}, tx={tx:2d}, gcd(s,32)={g}")

for label, cols in [("tile[32][32]", 32), ("tile[32][33]", 33)]:
    row0 = [c for c in range(32)]
    col0 = [r * cols for r in range(32)]
    rb, rw = bank_conflict_stats(row0)
    cb, cw = bank_conflict_stats(col0)
    overhead = 100.0 * (32 * cols - 1024) / 1024
    print(f"  {label}: row0=(banks={rb}, tx={rw}), col0=(banks={cb}, tx={cw}), extra_bytes={(32*cols-1024)*4}, overhead={round(overhead, 3)}%")
```

## Where this shows up in LLMs

Row-wise operations such as RMSNorm, LayerNorm and softmax run fastest when adjacent threads read adjacent hidden-dimension elements so every HBM fetch is coalesced. In tiled matrix multiplication and FlashAttention kernels, tiles of $Q$, $K$, $V$ or weights sit in shared memory and are read along both rows and columns; compilers and libraries such as CUTLASS apply padding or XOR swizzling so those shared-memory reads stay free of bank conflicts. KV-cache tensor layouts also affect coalescing during attention decoding when threads walk across head dimensions or sequence positions.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the 32-byte sector model, how many bytes are transferred when a 32-thread warp reads 4-byte floats with stride 4 from offset 0?",
      "options": ["128 bytes", "256 bytes", "512 bytes", "1024 bytes"],
      "answer": 2,
      "explain": "Stride 4 spreads the 32 reads across 16 distinct 32-byte sectors, moving 16 * 32 = 512 bytes (25.0% useful). 128 bytes is the ideal stride-1 transfer."
    },
    {
      "q": "What happens in shared memory when all 32 threads in a warp read the exact same 4-byte word (stride 0)?",
      "options": ["The hardware broadcasts the word in 1 transaction", "It causes a 32-way bank conflict", "It splits into 4 transactions", "It reads from HBM instead"],
      "answer": 0,
      "explain": "Bank conflicts only happen when threads touch different words in the same bank. Reading the same address triggers a broadcast and completes in 1 transaction."
    },
    {
      "q": "Why does declaring a shared-memory tile as float tile[32][33] eliminate bank conflicts during column reads?",
      "options": ["It increases the number of banks from 32 to 33", "It forces every column into a single bank", "It moves the tile into registers", "Row stride 33 is coprime to 32, so gcd(33, 32) = 1 and each row hits the next bank"],
      "answer": 3,
      "explain": "With stride 33, thread t reads word 33t, which maps to bank (33t) mod 32 = t. That sends all 32 threads to 32 distinct banks at the cost of 128 extra bytes (3.125%)."
    },
    {
      "q": "How many 32-byte sectors does an aligned stride-1 warp read of 32 floats touch compared to a read shifted by 1 float?",
      "options": ["3 sectors versus 4 sectors", "4 sectors versus 5 sectors", "1 sector versus 2 sectors", "4 sectors versus 8 sectors"],
      "answer": 1,
      "explain": "Aligned bytes 0 to 124 sit in 4 sectors (1 cache line). Shifting by 4 bytes pushes the last float into byte 128, touching a 5th sector and a 2nd cache line."
    }
  ]
}
```
