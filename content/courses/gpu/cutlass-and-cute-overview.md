---
title: "CUTLASS and CuTe overview"
summary: "CUTLASS structures high-speed matrix multiplication into reusable tile templates, while CuTe models tensor layouts and thread partitioning with shape and stride algebra."
---

Writing a fast tensor-core matrix multiply by hand in CUDA is fragile. Every time a new GPU changes tile sizes, shared-memory copy instructions, or register layouts, thousands of lines of index math break. CUTLASS breaks a matrix multiply into composable C++ building blocks, and CuTe gives it a small mathematical language for describing how logical coordinates map to memory addresses.

Follow the hierarchy from top to bottom. Work starts as a full problem split into thread-block tiles, narrows to warp tiles, and finishes inside individual tensor-core instructions before the epilogue writes results back.

```mermaid
flowchart TB
  G["Device GEMM: M x N x K"] --> CTA["Thread block (CTA) tile: BM x BN, loops over K by BK"]
  CTA --> SM["Shared memory stage: tiles of A and B"]
  SM --> W["Warp tile: WM x WN x WK"]
  W --> MMA["MMA instruction tile: mm x mn x mk"]
  MMA --> EP["Epilogue: scale, bias, activation, store C"]
```

## The CUTLASS hierarchy

CUTLASS (CUDA Templates for Linear Algebra Subroutines) separates *what* a matrix multiplication computes from *how* each hardware level slices the work:

- **Device and grid level.** The full output matrix $C$ of shape $M \times N$ is split into thread-block (CTA) tiles of size $B_M \times B_N$. Each CTA walks along $K$ in steps of $B_K$.
- **Warp level.** Each CTA splits its tile across several warps. A warp owns a sub-tile of size $W_M \times W_N$ and reads fragments from shared memory into registers.
- **Instruction level.** Each warp covers its sub-tile by issuing hardware tensor-core instructions of size $m_m \times m_n \times m_k$ (for example, $16 \times 16 \times 16$).
- **Epilogue.** Once the $K$ loop ends, the epilogue transforms the register accumulator (applying alpha/beta scaling, bias, or activations) and stores it cleanly to global memory.

Because each layer is a template parameter, you can swap an instruction tile or fuse a custom epilogue without rewriting the surrounding tiling logic.

## CuTe layouts: shape and stride

Inside modern CUTLASS, memory indexing is handled by **CuTe**. Instead of writing ad-hoc pointer arithmetic like `row * lda + col`, CuTe describes any tensor mapping as a **Layout**: a pair `(Shape, Stride)`. For a two-dimensional coordinate $(i, j)$ with stride $(s_0, s_1)$, the linear memory offset is:

$$\operatorname{offset}(i, j) = i \cdot s_0 + j \cdot s_1$$

Here $i$ and $j$ are the logical row and column indices, $s_0$ is the step in memory when $i$ increases by 1, and $s_1$ is the step when $j$ increases by 1.

That one rule captures layout changes with zero data movement. A $4 \times 8$ row-major matrix uses shape `(4, 8)` and stride `(8, 1)`. A column-major matrix of the exact same shape uses stride `(1, 4)`. Swapping layouts, transposing, or slicing a tile becomes algebra on tuples rather than manual offset formulas.

## Hierarchical tiling

CuTe also allows **nested** shapes and strides, which is how it connects a global matrix directly to a CTA tile, warp tile, or thread slice. Splitting a $4 \times 8$ row-major matrix into $2 \times 2$ tiles rewrites every element index into a local coordinate $(i, j)$ inside a tile $(I, J)$:

$$\text{row} = 2I + i, \quad \text{col} = 2J + j$$

Plugging those into the row-major offset $8 \cdot \text{row} + \text{col}$ gives:

$$\operatorname{offset}((i, j), (I, J)) = 8i + 1j + 16I + 2J$$

So the tiled layout has shape `((2, 2), (2, 4))` and stride `((8, 1), (16, 2))`. The inner pair indexes elements inside one $2 \times 2$ tile, and the outer pair indexes which of the $2 \times 4$ tiles you are in. In CuTe, operations like `zipped_divide` derive this nested pair automatically and partition tensors cleanly across threads, warps, and shared-memory stages.

## The worked example

First, take an illustrative GEMM with $M = N = K = 1024$, CTA tile $128 \times 128 \times 32$, warp tile $64 \times 64 \times 32$, and MMA tile $16 \times 16 \times 16$:

| Level | Calculation | Count |
|---|---|---|
| CTA grid | $(1024 / 128) \times (1024 / 128)$ | $8 \times 8 = 64$ CTAs |
| $K$ iterations per CTA | $1024 / 32$ | 32 steps |
| Warps per CTA | $(128 / 64) \times (128 / 64)$ | $2 \times 2 = 4$ warps (128 threads) |
| MMA ops per warp per $B_K$ step | $(64/16) \times (64/16) \times (32/16)$ | 32 MMA ops |
| Total MMA ops per CTA | $4 \times 32 \times 32$ | 4,096 MMA ops |

Multiplying 4,096 MMA ops per CTA by 64 CTAs and by $2 \times 16^3 = 8{,}192$ FLOPs per MMA op equals $2 \times 1024^3$ FLOPs exactly.

Second, trace element $(2, 5)$ in a $4 \times 8$ matrix under three CuTe layouts:

- Row-major `(4, 8) : (8, 1)` gives $2 \cdot 8 + 5 \cdot 1 = 21$.
- Column-major `(4, 8) : (1, 4)` gives $2 \cdot 1 + 5 \cdot 4 = 22$.
- Tiled $2 \times 2$ row-major `((2, 2), (2, 4)) : ((8, 1), (16, 2))` places $(2, 5)$ at tile $(I = 1, J = 2)$ and local offset $(i = 0, j = 1)$, which gives $0 \cdot 8 + 1 \cdot 1 + 1 \cdot 16 + 2 \cdot 2 = 21$. It matches the flat row-major layout for every single element of the $4 \times 8$ matrix.

## Code

The Python block below verifies the CUTLASS hierarchy counts, the total FLOPs check, and every offset in the CuTe layout example:

```python
# Part 1: CUTLASS GEMM hierarchy counts
M, N, K = 1024, 1024, 1024
BM, BN, BK = 128, 128, 32
WM, WN, WK = 64, 64, 32
mm, mn, mk = 16, 16, 16

ctas_m, ctas_n = M // BM, N // BN
ctas = ctas_m * ctas_n
k_iters = K // BK
warps_m, warps_n = BM // WM, BN // WN
warps_per_cta = warps_m * warps_n
threads_per_cta = warps_per_cta * 32
mmas_per_warp_per_k = (WM // mm) * (WN // mn) * (WK // mk)
mmas_per_cta_total = warps_per_cta * mmas_per_warp_per_k * k_iters

print("CTA grid:", ctas_m, "x", ctas_n, "=", ctas)
print("K iterations per CTA:", k_iters)
print("warps per CTA:", warps_m, "x", warps_n, "=", warps_per_cta, f"({threads_per_cta} threads)")
print("MMA ops per warp per BK step:", mmas_per_warp_per_k)
print("total MMA ops per CTA:", mmas_per_cta_total)
print("total FLOPs check (vs 2MNK):", mmas_per_cta_total * ctas * 2 * mm * mn * mk == 2 * M * N * K)

# Part 2: CuTe Layout (Shape, Stride) offset calculation on a 4x8 matrix
rows, cols = 4, 8

def offset_2d(i, j, stride):
    return i * stride[0] + j * stride[1]

def offset_tiled(i, j, I, J):
    # Shape ((2, 2), (2, 4)), Stride ((8, 1), (16, 2))
    return i * 8 + j * 1 + I * 16 + J * 2

print("row-major (4,8):(8,1) at (2,5):", offset_2d(2, 5, (8, 1)))
print("col-major (4,8):(1,4) at (2,5):", offset_2d(2, 5, (1, 4)))
I, J, i, j = 2 // 2, 5 // 2, 2 % 2, 5 % 2
print(f"tiled at (({i},{j}),({I},{J})):", offset_tiled(i, j, I, J))
all_match = all(
    offset_tiled(r % 2, c % 2, r // 2, c // 2) == offset_2d(r, c, (8, 1))
    for r in range(rows) for c in range(cols)
)
print("tiled matches row-major everywhere:", all_match)
```

## Where this shows up in LLMs

High-performance attention kernels such as FlashAttention and fused quantized GEMM kernels in LLM inference engines are built on CUTLASS and CuTe. Instead of rewriting pointer math for each new precision or head dimension, kernel authors express shared-memory swizzling, tensor-core register ownership, and fused epilogues (like FP8 scaling or bias addition) as CuTe layout compositions.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In a CuTe layout, what defines the linear memory offset of a logical coordinate?",
      "options": [
        "Only the shape tuple, because all tensors are row-major",
        "The dot product of the coordinate with the stride tuple",
        "The byte width of the GPU register file",
        "The number of warps launched per CTA"
      ],
      "answer": 1,
      "explain": "A CuTe layout pairs a shape with a stride. The offset is the inner product of the coordinate and the stride, so switching row-major to column-major only changes the stride tuple."
    },
    {
      "q": "In the worked example (M=N=K=1024, CTA tile 128x128x32, warp tile 64x64x32), how many warps run inside each CTA?",
      "options": [
        "2 warps",
        "8 warps",
        "16 warps",
        "4 warps"
      ],
      "answer": 3,
      "explain": "The CTA tile is 128 x 128 and each warp handles 64 x 64, giving (128 / 64) x (128 / 64) = 2 x 2 = 4 warps (128 threads). Sixteen is the number of MMA ops along M and N inside one warp, not the warp count."
    },
    {
      "q": "For a 4 x 8 matrix with layout Shape (4, 8) and Stride (1, 4), what is the offset of element (2, 5)?",
      "options": [
        "22",
        "21",
        "13",
        "10"
      ],
      "answer": 0,
      "explain": "Offset is 2 * 1 + 5 * 4 = 22. The value 21 comes from the row-major stride (8, 1), not the column-major stride (1, 4)."
    },
    {
      "q": "What is the role of the CUTLASS epilogue?",
      "options": [
        "Splitting the global K dimension into chunks",
        "Choosing the GPU driver version at runtime",
        "Applying scaling, bias or activations to the register accumulator and storing C to global memory",
        "Loading raw input tiles of A and B from global memory into shared memory"
      ],
      "answer": 2,
      "explain": "After the main K loop finishes accumulating in registers, the epilogue transforms those values (such as scaling or bias fusion) and writes the result out cleanly. Input tile loads belong to the mainloop, not the epilogue."
    }
  ]
}
```
