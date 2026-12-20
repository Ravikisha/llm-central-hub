---
title: "Tensor cores and WMMA"
summary: "Tensor cores multiply small matrix tiles across a whole warp per instruction, while the WMMA API loads, multiplies and stores those distributed fragments."
---

A standard GPU core runs one scalar fused multiply-add per clock for one thread. A transformer spends most of its time multiplying matrices, so issuing scalar instructions one number at a time wastes instruction bandwidth and repeats shared-memory reads. Tensor cores solve this by multiplying small matrix tiles across an entire warp of 32 threads at once.

Drag left and right in the sketch below to change the square tile size $T$ from 1 to 64. Watch the arithmetic intensity bar climb while the FLOPs and input bytes grow together. A single scalar multiply-add moves four bytes for two FLOPs, whereas a $16 \times 16 \times 16$ warp tile moves 1,024 bytes for 8,192 FLOPs.

```p5
// @title Arithmetic intensity of square FP16 matrix tiles
// @height 320
// @caption Drag or click left and right to change the tile size T.
function sketch(p, size) {
  var choices = [1, 8, 16, 32, 64];
  var idx = 2;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateIdx() {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      idx = p.constrain(Math.floor(p.map(p.mouseX, 20, p.width - 20, 0, choices.length)), 0, choices.length - 1);
    }
  }
  p.mousePressed = updateIdx;
  p.mouseDragged = updateIdx;
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 24, T = 48, B = p.height - 62;
    var maxI = 36;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 32; g += 8) {
      var gy = B - (g / maxI) * (B - T);
      p.line(L, gy, R, gy);
      p.noStroke();
      p.fill(110, 118, 129);
      p.textSize(13);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(g, L - 8, gy);
      p.stroke(20, 24, 31, 30);
    }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);
    var slotW = (R - L) / choices.length;
    var barW = Math.min(64, slotW * 0.56);
    for (var i = 0; i < choices.length; i++) {
      var t = choices[i];
      var intensity = t / 2;
      var cx = L + slotW * (i + 0.5);
      var bh = Math.max(4, (intensity / maxI) * (B - T));
      p.noStroke();
      p.fill(i === idx ? 255 : 36, i === idx ? 79 : 70, i === idx ? 31 : 216);
      p.rect(cx - barW / 2, B - bh, barW, bh, 4);
      p.fill(20, 24, 31);
      p.textSize(13);
      p.textAlign(p.CENTER, p.BOTTOM);
      p.text(intensity.toFixed(1), cx, B - bh - 6);
      p.fill(i === idx ? 20 : 110, i === idx ? 24 : 118, i === idx ? 31 : 129);
      p.textAlign(p.CENTER, p.TOP);
      p.text("T=" + t, cx, B + 8);
    }
    var selT = choices[idx];
    var flops = 2 * selT * selT * selT;
    var bytes = 4 * selT * selT;
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("FP16 inputs, C in registers: " + selT + "x" + selT + "x" + selT + " does " + flops + " FLOPs on " + bytes + " bytes", L, 16);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    p.text("square tile dimension (T x T x T)", (L + R) / 2, B + 32);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("FLOPs/byte", 10, T - 12);
  };
}
```

## Warp-level matrix math

A tensor core executes a small matrix multiply-accumulate over a cooperative warp of 32 threads:

$$D = A B + C$$

Here $A$ has shape $M \times K$, $B$ has shape $K \times N$, and both the input accumulator $C$ and output $D$ have shape $M \times N$. On modern GPUs, $A$ and $B$ often hold low-precision values such as FP16 or BF16, while $C$ and $D$ accumulate in FP32 so small rounding errors do not compound across long dot products.

The arithmetic intensity of one tile step (when $C$ stays in registers across the $K$ loop) is:

$$\text{intensity} = \frac{2 M N K}{(M K + K N)\, b}$$

Here $2 M N K$ counts each multiply and each add as one FLOP, $M K + K N$ is the number of operand elements read from $A$ and $B$, and $b$ is the byte width per element ($b = 2$ for FP16). When $M = N = K = T$ and $b = 2$, the ratio simplifies to $T / 2$ FLOPs per byte. Doubling the tile dimension doubles the reuse of every operand byte.

## The WMMA API

CUDA exposes tensor cores in C++ through the Warp Matrix Multiply-Accumulate (WMMA) header, `nvcuda::wmma`. Instead of letting each thread index a single matrix entry, WMMA provides three collective operations across all 32 lanes of a warp:

1. **Declare fragments.** A `wmma::fragment` holds a slice of $A$, $B$, or the accumulator $C$ split across the warp's registers. The exact mapping from lane ID to row and column is hardware-defined and may change between GPU generations, so code should not assume `frag.x[0]` holds a particular element.
2. **Load tiles.** `wmma::load_matrix_sync` copies a tile from shared or global memory into the warp's fragments. Shared-memory leading dimensions generally need 16-byte alignment (8 FP16 elements) for fast, aligned transfers.
3. **Multiply and store.** `wmma::mma_sync` runs the tile product $D = AB + C$ across the warp, and `wmma::store_matrix_sync` writes $D$ back out.

Because the fragment layout is opaque, WMMA is safe and readable, though lower-level PTX instructions (`mma.sync`) are often used in tuned libraries when threads need direct register access between fused operations such as softmax and the next matmul.

## The worked example

Consider a single classic FP16 WMMA shape with $M = 16$, $N = 16$, and $K = 16$, accumulating into FP32 on a 32-thread warp:

| Quantity | Formula | Value |
|---|---|---|
| Total FMAs | $16 \times 16 \times 16$ | 4,096 |
| Total FLOPs | $2 \times 4{,}096$ | 8,192 |
| Elements per thread ($A$, $B$, or $C$) | $(16 \times 16) / 32$ | 8 |
| 32-bit registers per thread for $A$ or $B$ | $8 / 2$ (two FP16 per register) | 4 |
| 32-bit registers per thread for $C$ | $8$ (one FP32 per register) | 8 |
| FMAs per thread | $4{,}096 / 32$ | 128 |
| Input bytes ($A + B$ in FP16) | $(256 + 256) \times 2$ | 1,024 bytes |
| Arithmetic intensity | $8{,}192 / 1{,}024$ | 8.0 FLOPs/byte |

Now compare tile sizes with FP16 inputs: a $1 \times 1 \times 1$ scalar multiply-add runs 2 FLOPs on 4 bytes (0.5 FLOPs/byte). A $16 \times 16 \times 16$ tile reaches 8.0 FLOPs/byte, a $32 \times 32 \times 32$ tile reaches 16.0 FLOPs/byte, and a $64 \times 64 \times 64$ tile composed of several WMMA instructions in shared memory reaches 32.0 FLOPs/byte. On a seeded random $16 \times 16$ tile in Python below, accumulating in FP32 versus FP16 also shows a maximum absolute difference of 0.0039, illustrating why mixed precision keeps the accumulator in FP32.

## Code

This snippet shows the shape of a WMMA loop in CUDA C++ (for reading only; it requires an NVIDIA GPU to compile):

```text
wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
wmma::fill_fragment(c_frag, 0.0f);

for (int k = 0; k < K; k += 16) {
    wmma::load_matrix_sync(a_frag, A_smem + k, K);
    wmma::load_matrix_sync(b_frag, B_smem + k, K);
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
}
wmma::store_matrix_sync(C_out, c_frag, N, wmma::mem_row_major);
```

The Python block below reproduces every count and intensity figure from the worked example:

```python
import numpy as np

M, N, K = 16, 16, 16
warp_threads = 32
bytes_fp16 = 2

fmas = M * N * K
flops = 2 * fmas
elems_a = M * K
elems_b = K * N
elems_c = M * N

print("FMAs:", fmas, "FLOPs:", flops)
print("elements per thread (A, B, C):", elems_a // warp_threads, elems_b // warp_threads, elems_c // warp_threads)
print("32-bit regs per thread (A FP16, C FP32):", elems_a // warp_threads // 2, elems_c // warp_threads)
print("FMAs per thread:", fmas // warp_threads, "FLOPs per thread:", flops // warp_threads)

input_bytes = (elems_a + elems_b) * bytes_fp16
print("A+B bytes (FP16):", input_bytes)
print("intensity (FLOPs/byte):", round(flops / input_bytes, 3))

rng = np.random.default_rng(0)
A = rng.normal(size=(M, K)).astype(np.float16)
B = rng.normal(size=(K, N)).astype(np.float16)
C = rng.normal(size=(M, N)).astype(np.float32)
D_wmma = A.astype(np.float32) @ B.astype(np.float32) + C
D_fp16_acc = (A @ B).astype(np.float32) + C
print("max abs diff (FP32 acc vs FP16 acc):", round(float(np.max(np.abs(D_wmma - D_fp16_acc))), 4))

for T in (1, 16, 32, 64):
    tile_flops = 2 * T * T * T
    tile_bytes = (T * T + T * T) * bytes_fp16
    print(f"tile {T:2d}x{T:2d}x{T:2d}: FLOPs={tile_flops}, bytes={tile_bytes}, FLOPs/byte={round(tile_flops / tile_bytes, 3)}")
```

## Where this shows up in LLMs

Every linear projection ($Q, K, V, O$, and MLP layers) and every matrix multiply inside FlashAttention maps onto tensor core instructions. Training and prefill run large matrices that keep tensor cores saturated, which is why FP16, BF16, and FP8 shapes are chosen as multiples of 8 or 16. Small-batch decode often becomes memory-bandwidth bound instead, so tensor cores sit idle until batching or speculative decoding raises the arithmetic intensity.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does the WMMA API hide which thread owns which matrix element inside a fragment?",
      "options": [
        "Because tensor cores only support scalar operations",
        "Because the lane-to-element register layout is hardware-defined and can change across GPU generations",
        "Because shared memory cannot store matrix elements",
        "Because FP32 accumulators do not fit in registers"
      ],
      "answer": 1,
      "explain": "Using load_matrix_sync and store_matrix_sync lets the compiler map warp lanes to the layout each GPU architecture expects. Indexing frag.x[i] directly as a specific row and column breaks portability."
    },
    {
      "q": "In the 16 x 16 x 16 FP16 WMMA worked example, how many 32-bit registers per thread hold the FP32 accumulator C?",
      "options": [
        "4 registers",
        "16 registers",
        "8 registers",
        "32 registers"
      ],
      "answer": 2,
      "explain": "The 16 x 16 accumulator has 256 elements shared across 32 threads, giving 8 FP32 elements (8 32-bit registers) per thread. Four registers is the count for A or B, because two FP16 values pack into one 32-bit register."
    },
    {
      "q": "With FP16 inputs and C kept in registers, what is the arithmetic intensity of a 32 x 32 x 32 tile?",
      "options": [
        "16.0 FLOPs/byte",
        "8.0 FLOPs/byte",
        "32.0 FLOPs/byte",
        "4.0 FLOPs/byte"
      ],
      "answer": 0,
      "explain": "For a square FP16 tile T x T x T, intensity equals T / 2 FLOPs per byte. At T = 32, that is 65,536 FLOPs divided by 4,096 bytes, or 16.0 FLOPs/byte."
    },
    {
      "q": "Why do WMMA kernels commonly multiply FP16 inputs while keeping the accumulator in FP32?",
      "options": [
        "FP32 accumulators use less register space than FP16",
        "FP16 inputs cannot be loaded from shared memory",
        "FP32 accumulation runs faster only for batch size 1",
        "FP32 accumulation reduces rounding error across long dot products while keeping input bandwidth low"
      ],
      "answer": 3,
      "explain": "Reading A and B in FP16 halves memory traffic, and accumulating partial sums in FP32 preserves precision across the K dimension. FP32 uses twice the accumulator register space, not less."
    }
  ]
}
```
