---
title: "Tiled matrix multiplication"
summary: "Tiling loads a small block of each input into fast on-chip memory once and reuses it, which raises arithmetic intensity by the tile size."
---

Matrix multiplication is most of the arithmetic in a transformer, and a simple GPU version of it spends much of its time waiting for memory. Each output number reads a full row and a full column from main memory, and the same numbers get read again and again by different outputs. Tiling changes the order of the work so that a small block of each input is loaded once and reused many times.

Follow one tile through the diagram. It starts in main memory, is copied once into shared memory, is multiplied many times, and only the finished result is written back.

```mermaid
flowchart LR
  HBM["Global memory: full A and B"] -->|"load one T x T tile"| SM["Shared memory: tile of A, tile of B"]
  SM -->|"each element used T times"| REG["Registers: T x T accumulator for C"]
  REG -->|"write once"| OUT["Global memory: tile of C"]
```

## The naive version

In the simplest kernel, one thread computes one output number $C_{ij}$. To do that it reads row $i$ of $A$ and column $j$ of $B$, which is $N$ values from each. An $N \times N$ output has $N^2$ entries, so the kernel makes $2N^3$ element loads in total.

The waste is in the repeats. Element $A_{ik}$ is needed by every output in row $i$, which is $N$ outputs. Each of those outputs fetches it separately from main memory. The same happens for every element of $B$.

## Tiling and the reuse factor

Split each matrix into $T \times T$ tiles. An output tile is then a sum of tile products:

$$C_{IJ} = \sum_{K} A_{IK}\, B_{KJ}$$

Here $I$ and $J$ index output tiles, $K$ runs over the tiles along the shared dimension, and $A_{IK}$ and $B_{KJ}$ are $T \times T$ blocks. A thread block computes one output tile. For each $K$, it copies $A_{IK}$ and $B_{KJ}$ into shared memory, multiplies them, and adds the product into an accumulator held in registers. When the loop ends, it writes the accumulator to main memory once.

Now every loaded element does work for $T$ outputs instead of one. The total number of loads drops from $2N^3$ to $2N^3 / T$. The arithmetic stays at $2N^3$ FLOPs, so the arithmetic intensity, counted in FLOPs per element loaded, becomes $T$. The naive kernel sits at 1. A larger tile gives a higher intensity, up to the point where the tiles no longer fit in shared memory.

## The worked example

Take $N = 4$ and $T = 2$. Each matrix is a $2 \times 2$ grid of tiles, so there are four output tiles. Each output tile needs two tiles of $A$ (one per $K$ step) and two tiles of $B$:

| Output tile | A tiles needed | B tiles needed |
|---|---|---|
| (0, 0) | A(0,0), A(0,1) | B(0,0), B(1,0) |
| (0, 1) | A(0,0), A(0,1) | B(0,1), B(1,1) |
| (1, 0) | A(1,0), A(1,1) | B(0,0), B(1,0) |
| (1, 1) | A(1,0), A(1,1) | B(0,1), B(1,1) |

The naive count is $2 \times 4^3 = 128$ element loads. The tiled count works out per output tile: two $K$ steps, each loading one $A$ tile (4 elements) and one $B$ tile (4 elements), so 16 loads per output tile. Four output tiles give 64 loads. The ratio is $128 / 64 = 2 = T$. Each element of $A$ is now fetched twice instead of four times.

**Boundaries.** When $N$ is not a multiple of $T$, the last row and column of tiles is partly outside the matrix. Those lanes are masked off: they are not loaded and count as zero in the product, so they add nothing. With $N = 5$ and $T = 2$, there are three tiles per side, and the last tile of each side holds only one real row or column. The code below checks that this still gives exactly $A @ B$.

## Code

```python
import numpy as np

def naive_loads(N):
    # each output C[i, j] reads row i of A (N values) and column j of B (N values)
    return N * N * 2 * N

def in_range(rows, cols, r, c, T):
    # elements of the T x T tile at block (r, c) that lie inside the matrix
    h = max(0, min(T, rows - r * T))
    w = max(0, min(T, cols - c * T))
    return h * w

def tiled_matmul(A, B, T):
    N = A.shape[0]
    tiles = -(-N // T)                  # ceil(N / T) tiles along each side
    P = tiles * T                       # padded size, padding is zero
    Ap = np.zeros((P, P)); Ap[:N, :N] = A
    Bp = np.zeros((P, P)); Bp[:N, :N] = B
    C = np.zeros((P, P))
    loads = 0
    for I in range(tiles):
        for J in range(tiles):
            acc = np.zeros((T, T))      # accumulator for output tile (I, J)
            for K in range(tiles):
                a = Ap[I*T:(I+1)*T, K*T:(K+1)*T]   # tile A(I, K)
                b = Bp[K*T:(K+1)*T, J*T:(J+1)*T]   # tile B(K, J)
                loads += in_range(N, N, I, K, T) + in_range(N, N, K, J, T)
                acc += a @ b
            C[I*T:(I+1)*T, J*T:(J+1)*T] = acc
    return C[:N, :N], loads

A = np.arange(1, 17).reshape(4, 4).astype(float)
B = np.arange(16, 0, -1).reshape(4, 4).astype(float)

C, loads = tiled_matmul(A, B, 2)
print("tiled equals A @ B:", np.allclose(C, A @ B))
print("naive loads (N=4):", naive_loads(4))
print("tiled loads (N=4, T=2):", loads)
print("reuse factor, naive / tiled:", naive_loads(4) / loads)

rng = np.random.default_rng(0)
A5 = rng.integers(0, 10, size=(5, 5)).astype(float)
B5 = rng.integers(0, 10, size=(5, 5)).astype(float)
C5, loads5 = tiled_matmul(A5, B5, 2)
print("N=5, T=2 boundary equals A @ B:", np.allclose(C5, A5 @ B5))
print("N=5, T=2 tiled loads:", loads5)
```

Expected output: the tiled result equals `A @ B`, the naive count is 128, the tiled count is 64, and the reuse factor is 2.0. The $N = 5$ case also matches `A @ B`, with 150 tiled loads, since masked lanes are not counted.

## Where this shows up in LLMs

Every linear layer in a transformer is a matrix multiplication, so tiled kernels from libraries such as cuBLAS sit under most of a model's arithmetic. Fused attention kernels such as FlashAttention apply the same idea to the attention scores: they compute the scores tile by tile in on-chip memory, so the full score matrix never has to be written to main memory.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the main change that tiling makes to a naive matrix multiplication?",
      "options": [
        "It multiplies fewer numbers in total",
        "It uses lower precision for every number",
        "It loads each block of input into fast on-chip memory once and reuses it for several outputs",
        "It skips the output matrix and writes only the diagonal"
      ],
      "answer": 2,
      "explain": "Tiling does not change the arithmetic, which stays at 2N^3 FLOPs. It cuts the repeated loads from main memory. Lower precision changes bytes per number, not the reuse pattern."
    },
    {
      "q": "In the 4 x 4 example with 2 x 2 tiles, how many element loads does the tiled kernel make?",
      "options": [
        "64",
        "128",
        "32",
        "16"
      ],
      "answer": 0,
      "explain": "Each of the four output tiles takes two K steps of 8 loads each, giving 16 per output tile and 64 in total. The naive count of 128 is the tempting answer, but that is the naive kernel."
    },
    {
      "q": "Which input tiles does output tile (1, 0) need?",
      "options": [
        "B(0,1) and B(1,1)",
        "A(0,0) and A(0,1)",
        "B(1,0) and B(1,1)",
        "B(0,0) and B(1,0)"
      ],
      "answer": 3,
      "explain": "Output tile (I, J) needs A(I, K) and B(K, J) for each K. For (1, 0) that is A(1,0), A(1,1) from A, and B(0,0), B(1,0) from B, so the B tiles are column 0 of the tile grid."
    },
    {
      "q": "Suppose the tile size changes from 2 to 4 and everything else stays the same. Under this model, what is the arithmetic intensity?",
      "options": [
        "2 FLOP per element loaded",
        "4 FLOP per element loaded",
        "8 FLOP per element loaded",
        "16 FLOP per element loaded"
      ],
      "answer": 1,
      "explain": "Intensity equals the tile size T in this model, so T = 4 gives 4 FLOP per element loaded. The answer 16 comes from squaring T, which is the size of a tile, not the reuse per element."
    }
  ]
}
```
