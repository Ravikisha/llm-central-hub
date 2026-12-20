---
title: "Walking through a custom attention kernel"
summary: "A tiled attention kernel streams key and value tiles through shared memory and uses online softmax, avoiding the full score matrix in main memory."
---

Earlier lessons in this course covered tiling for matrix multiplication and the max-then-sum trick for stable softmax. Standard attention breaks both habits when run as separate kernels: it writes the entire $N \times N$ score matrix and probability matrix to main memory (HBM), even though those huge arrays are read once and thrown away. A fused, tiled attention kernel keeps one query tile on chip, streams keys and values through shared memory, and updates the softmax output on the fly.

Follow the flowchart below for one query tile $Q_i$. The query tile stays in fast on-chip memory for the entire loop, while each key and value tile is loaded once, scored, folded into the running state, and discarded.

```mermaid
flowchart TB
  Q["Load query tile Q_i once"] --> INIT["Init m = -inf, l = 0, o = 0"]
  INIT --> KV["Load next key/value tile K_j, V_j into shared memory"]
  KV --> S["Compute tile scores s = Q_i K_j^T / sqrt(d)"]
  S --> UPD["Update running max m, sum l, and rescaled output o"]
  UPD --> MORE{"More tiles?"}
  MORE -->|"yes"| KV
  MORE -->|"no"| NORM["Divide y = o / l and write to HBM"]
```

## Online softmax across tiles

This approach is the core idea of **FlashAttention** (Dao, Fu, Ermon, Rudra, and Ré, *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, 2022) and its unnormalised-numerator update in **FlashAttention-2** (Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*, 2023).

The puzzle is softmax. You cannot turn one tile of scores into final probabilities until you know the maximum score and the sum of exponentials across *all* tiles. Online softmax solves this by keeping three running numbers for each query row: the largest score seen so far ($m$), the running denominator ($\ell$), and the running unnormalised output vector ($\mathbf{o}$).

When a new tile of scores $\mathbf{s}_j$ and values $V_j$ arrives, the running max might jump upward. If it does, every exponential computed from earlier tiles used too small a max, so both $\ell$ and $\mathbf{o}$ are rescaled downward by a single correction factor $\alpha$ before adding the new tile's contribution.

$$m_{\text{new}} = \max(m, \max(\mathbf{s}_j)), \qquad \alpha = e^{m - m_{\text{new}}}$$

$$\mathbf{p}_j = e^{\mathbf{s}_j - m_{\text{new}}}, \qquad \ell_{\text{new}} = \alpha \ell + \sum_k p_{jk}, \qquad \mathbf{o}_{\text{new}} = \alpha \mathbf{o} + \mathbf{p}_j V_j$$

Here $m$ is the previous running max, $\mathbf{s}_j$ holds the scaled dot products for tile $j$, $\alpha$ rescales all previous tiles to the new max, $\mathbf{p}_j$ holds the new tile's shifted exponentials, $\ell$ tracks the running denominator, and $\mathbf{o}$ accumulates the weighted value vectors. Because $m - m_{\text{new}} \le 0$, $\alpha$ always lies in $(0, 1]$, so nothing overflows. Once the last tile finishes, a single divide $\mathbf{y} = \mathbf{o} / \ell$ produces the exact softmax attention output.

## A simplified CUDA kernel

The sketch below shows one block handling one query row (`q = blockIdx.x`), with `blockDim.x == d` (assuming power-of-two `d`). Each thread owns one output coordinate `o_acc` and collaborates with its block to load tiles of `Bc` keys and values into shared memory. It is a reference sketch only and does not run in this page.

```cpp
// Simplified CUDA reference kernel (illustrative, not runnable on this site).
// Assumes blockDim.x == d (power of 2) and one query row per block.
template <int BC, int D>
__global__ void tiled_attn_row(const float* Q, const float* K, const float* V,
                               float* O, int N, float scale) {
    __shared__ float K_tile[BC][D];
    __shared__ float V_tile[BC][D];
    __shared__ float red[D];
    __shared__ float scores[BC];
    __shared__ float p_tile[BC];
    __shared__ float alpha_sh, l_sh;

    int q = blockIdx.x;
    int t = threadIdx.x;
    float q_val = Q[q * D + t];
    float o_acc = 0.0f;
    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (int kv_start = 0; kv_start < N; kv_start += BC) {
        int tile_len = min(BC, N - kv_start);
        for (int k = 0; k < tile_len; ++k) {
            K_tile[k][t] = K[(kv_start + k) * D + t];
            V_tile[k][t] = V[(kv_start + k) * D + t];
        }
        __syncthreads();

        // Dot product for each key in the tile via tree reduction
        for (int k = 0; k < tile_len; ++k) {
            red[t] = q_val * K_tile[k][t];
            __syncthreads();
            for (int stride = D / 2; stride > 0; stride >>= 1) {
                if (t < stride) red[t] += red[t + stride];
                __syncthreads();
            }
            if (t == 0) scores[k] = red[0] * scale;
            __syncthreads();
        }

        // Thread 0 updates online softmax state for this row
        if (t == 0) {
            float m_tile = -INFINITY;
            for (int k = 0; k < tile_len; ++k) m_tile = fmaxf(m_tile, scores[k]);
            float m_new = fmaxf(m_i, m_tile);
            alpha_sh = expf(m_i - m_new);
            float sum_p = 0.0f;
            for (int k = 0; k < tile_len; ++k) {
                p_tile[k] = expf(scores[k] - m_new);
                sum_p += p_tile[k];
            }
            l_i = alpha_sh * l_i + sum_p;
            m_i = m_new;
            l_sh = l_i;
        }
        __syncthreads();

        o_acc *= alpha_sh;
        for (int k = 0; k < tile_len; ++k) {
            o_acc += p_tile[k] * V_tile[k][t];
        }
        __syncthreads();
    }
    O[q * D + t] = o_acc / l_sh;
}
```

Real high-speed kernels process a whole tile of `Br` query rows per block (so every loaded key and value tile is reused across `Br` queries), use warp-level shuffles instead of block reductions, and target matrix-multiply units. The control flow and online softmax update remain the same.

## The worked example

Trace one query $\mathbf{q} = (1, 0)$ with dimension $d = 2$ (scale $1 / \sqrt{2} \approx 0.707$) over $N = 4$ keys and values, split into two tiles of size $B_c = 2$:

- **Tile 0:** keys $(1, 0)$ and $(0, 1)$, values $(2, 0)$ and $(0, 4)$.
- **Tile 1:** keys $(2, 0)$ and $(1, 1)$, values $(1, 1)$ and $(3, 0)$.

| Tile | Scaled scores | $m_{\text{new}}$ | $\alpha$ | $\mathbf{p}_j$ | Running $\ell$ | Running $\mathbf{o}$ |
|---|---|---|---|---|---|---|
| 0 | (0.707, 0.000) | 0.707 | 0.000 | (1.000, 0.493) | 1.493 | (2.000, 1.972) |
| 1 | (1.414, 0.707) | 1.414 | 0.493 | (1.000, 0.493) | 2.229 | (3.465, 1.972) |

In tile 0, the previous max was $-\infty$, so $\alpha = 0$ and the accumulator starts fresh. In tile 1, the score $1.414$ beats $0.707$, so $\alpha = e^{0.707 - 1.414} = 0.493$ shrinks the tile 0 state before adding the new tile (computed with unrounded intermediates). Dividing at the end gives $(3.465, 1.972) / 2.229 = (1.554, 0.885)$, which matches full softmax attention exactly.

To see why avoiding the score matrix matters, take an illustrative head with sequence length $N = 4{,}096$ and 2 bytes per score. A full $N \times N$ score matrix takes $33.55\text{ MB}$ ($32.00\text{ MiB}$) of HBM per head, whereas a single $64 \times 64$ tile takes just $8{,}192$ bytes ($8\text{ KiB}$) on chip.

## Code

This NumPy script simulates the full two-level tiling loop (over query tiles `Br` and key/value tiles `Bc`), traces the worked example, checks partial boundary tiles on random data, and reports the memory sizes.

```python
import math
import numpy as np

def softmax(x):
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=-1, keepdims=True)

def naive_attention(Q, K, V):
    scale = 1.0 / math.sqrt(K.shape[-1])
    scores = (Q @ K.T) * scale
    probs = softmax(scores)
    return probs @ V, scores, probs

def tiled_attention(Q, K, V, Br, Bc, trace=False):
    N_q, d = Q.shape
    N_k = K.shape[0]
    scale = 1.0 / math.sqrt(d)
    O = np.zeros((N_q, d), dtype=float)

    for q_start in range(0, N_q, Br):
        q_end = min(q_start + Br, N_q)
        Q_tile = Q[q_start:q_end]
        rows = q_end - q_start
        m = np.full(rows, -np.inf)
        l = np.zeros(rows)
        o_acc = np.zeros((rows, d))

        for kv_start in range(0, N_k, Bc):
            kv_end = min(kv_start + Bc, N_k)
            K_tile = K[kv_start:kv_end]
            V_tile = V[kv_start:kv_end]

            scores = (Q_tile @ K_tile.T) * scale
            m_tile = scores.max(axis=1)
            m_new = np.maximum(m, m_tile)
            alpha = np.exp(m - m_new)
            p_tile = np.exp(scores - m_new[:, None])

            l = alpha * l + p_tile.sum(axis=1)
            o_acc = alpha[:, None] * o_acc + p_tile @ V_tile
            m = m_new

            if trace:
                print(f"tile [{kv_start}:{kv_end}]: scores={np.round(scores[0], 3)}, "
                      f"m_new={round(float(m[0]), 3)}, alpha={round(float(alpha[0]), 3)}, "
                      f"p={np.round(p_tile[0], 3)}, l={round(float(l[0]), 3)}, "
                      f"o_acc={np.round(o_acc[0], 3)}")

        O[q_start:q_end] = o_acc / l[:, None]
    return O

Q1 = np.array([[1.0, 0.0]])
K1 = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0], [1.0, 1.0]])
V1 = np.array([[2.0, 0.0], [0.0, 4.0], [1.0, 1.0], [3.0, 0.0]])

O_tiled = tiled_attention(Q1, K1, V1, Br=1, Bc=2, trace=True)
O_naive, S_naive, P_naive = naive_attention(Q1, K1, V1)
print("final tiled output:", np.round(O_tiled[0], 3))
print("naive output:      ", np.round(O_naive[0], 3))
print("exact match:       ", np.allclose(O_tiled, O_naive))

rng = np.random.default_rng(0)
Qr = rng.normal(size=(10, 4))
Kr = rng.normal(size=(10, 4))
Vr = rng.normal(size=(10, 4))
err = np.max(np.abs(tiled_attention(Qr, Kr, Vr, Br=3, Bc=4) - naive_attention(Qr, Kr, Vr)[0]))
print(f"boundary check (N=10, d=4, Br=3, Bc=4) max_err: {err:.2e}")

full_b = 4096 * 4096 * 2
tile_b = 64 * 64 * 2
print(f"full scores (N=4096, 2 B): {full_b/1e6:.2f} MB ({full_b/(1024**2):.2f} MiB)")
print(f"tile scores (64x64, 2 B):  {tile_b} B ({tile_b/1024:.0f} KiB)")
```

## Where this shows up in LLMs

Modern transformers use fused tiled attention kernels for both long-context prefill and training, where writing an $N \times N$ score matrix to HBM would exhaust memory bandwidth and capacity. The same online softmax trick powers decoding kernels that split long KV caches across multiple blocks and merge their partial `(m, l, o)` states at the end.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does a tiled attention kernel multiply the previous running sum l and accumulator o by alpha = exp(m - m_new)?",
      "options": [
        "To drop tokens from earlier tiles",
        "To scale the output by 1 / sqrt(d)",
        "To keep earlier tiles on the same maximum exponent base as the new tile",
        "To force every attention weight to be greater than 1"
      ],
      "answer": 2,
      "explain": "Earlier exponentials were shifted by the old max m. Multiplying by exp(m - m_new) converts exp(s - m) into exp(s - m_new), matching the new tile without re-reading old scores."
    },
    {
      "q": "In the worked example, why is alpha equal to 0.493 during tile 1?",
      "options": [
        "The running max rose from 0.707 to 1.414, so exp(0.707 - 1.414) = 0.493",
        "There are two tokens in each tile",
        "The first query value is 0.493",
        "The tile 1 sum of exponentials is 0.493"
      ],
      "answer": 0,
      "explain": "Tile 1 contains a larger score (1.414) than tile 0 (0.707). The difference is -0.707, and exp(-0.707) is approximately 0.493."
    },
    {
      "q": "When is the final division o / l performed in the CUDA kernel sketch?",
      "options": [
        "Inside every key/value tile iteration",
        "Before loading any keys or values",
        "Inside the tree reduction",
        "Once, after the loop over all key/value tiles has finished"
      ],
      "answer": 3,
      "explain": "Keeping o unnormalised during the loop avoids extra divisions per tile. One final divide by l_sh at the end gives the exact weighted average."
    },
    {
      "q": "With N = 4,096 and 2 bytes per score, roughly how large is a full N x N score matrix compared with a 64 x 64 tile?",
      "options": [
        "32 KiB vs 8 KiB",
        "32.00 MiB vs 8 KiB",
        "8 MiB vs 8 KiB",
        "32.00 MiB vs 32 KiB"
      ],
      "answer": 1,
      "explain": "4,096 * 4,096 * 2 bytes is 33.55 MB (32.00 MiB). A 64 * 64 * 2-byte tile is 8,192 bytes (8 KiB), which fits easily in on-chip shared memory."
    }
  ]
}
```
