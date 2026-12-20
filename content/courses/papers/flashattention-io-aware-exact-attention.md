---
title: "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"
summary: "Dao et al. (2022) tiled exact attention inside fast GPU SRAM with online softmax rescaling, avoiding writing the quadratic attention matrix to slow HBM."
---

Dao, Fu, Ermon, Rudra, and Ré, "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness" (2022, NeurIPS). Standard attention takes far longer than its arithmetic count alone predicts because GPUs spend much of their time moving the large $N \times N$ score matrix between slow memory and fast on-chip memory. This walkthrough explains the memory bottleneck, the tiled online softmax method, a step-by-step exact numerical check, a reproduction plan, and the paper's limits.

## The problem

A GPU has a sharp memory hierarchy: a huge but slower high-bandwidth memory (HBM), and a tiny but very fast on-chip SRAM next to the compute cores. Standard self-attention computes $S = Q K^{\top}$, writes $S$ to HBM, reads it back to compute softmax $P = \operatorname{softmax}(S)$, writes $P$ to HBM, and reads $P$ again to multiply by $V$.

For sequence length $N$, both $S$ and $P$ have $N^2$ entries per head. Reading and writing those intermediate matrices repeatedly makes standard attention **memory-bandwidth bound**: the compute units sit idle waiting for HBM transfers, and storing $P$ for backpropagation consumes $O(N^2)$ memory.

## The contribution

FlashAttention computes the **exact** same attention output as standard attention (no sparse approximation) while never writing the full $N \times N$ matrices $S$ or $P$ to HBM. It combines two ideas:

- **Tiling with online softmax:** split $Q$, $K$, and $V$ into small blocks that fit in SRAM, run softmax incrementally across key-value blocks, and rescale running outputs as new maxima arrive.
- **Recomputation in backward pass:** save only the output $O$ and two short per-row vectors ($m$ and $\ell$, both $O(N)$) instead of saving $P$. During backpropagation, recompute tiles of $S$ and $P$ on the fly inside SRAM.

As a result, memory drops from $O(N^2)$ to $O(N)$, and HBM traffic falls substantially.

## The method

Drag the slider in the sketch below left and right to change sequence length $N$. Watch how the blue standard FP16 attention matrix ($N \times N \times 2$ bytes) grows quadratically while the teal FlashAttention row-statistics bar ($2 N \times 4$ bytes in FP32) stays nearly flat along the baseline.

```p5
// @title Attention matrix vs FlashAttention statistics memory
// @height 330
// @caption Drag left and right to vary sequence length N from 512 to 8192.
function sketch(p, size) {
  var seqN = 4096;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    seqN = Math.round(p.constrain(p.map(p.mouseX, 40, p.width - 40, 512, 8192), 512, 8192) / 128) * 128;
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 66, R = p.width - 28, T = 44, B = p.height - 54;
    var maxN = 8192;
    var maxMB = (maxN * maxN * 2) / (1024 * 1024);
    function X(n) { return L + ((n - 512) / (maxN - 512)) * (R - L); }
    function Y(mb) { return B - (mb / maxMB) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) {
      var gy = T + (g / 4) * (B - T);
      p.line(L, gy, R, gy);
    }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 4; g++) {
      var lbl = Math.round(maxMB * (1 - g / 4));
      p.text(lbl + " MB", L - 8, T + (g / 4) * (B - T));
    }
    p.textAlign(p.CENTER, p.TOP);
    for (var t = 1024; t <= 8192; t += 2048) { p.text(t, X(t), B + 6); }
    p.text("sequence length N (one attention head)", (L + R) / 2, B + 26);

    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    var px = X(512), py = Y((512 * 512 * 2) / (1024 * 1024));
    for (var n = 640; n <= maxN; n += 128) {
      var nx = X(n), ny = Y((n * n * 2) / (1024 * 1024));
      p.line(px, py, nx, ny);
      px = nx;
      py = ny;
    }

    p.stroke(14, 140, 122);
    p.strokeWeight(3);
    p.line(X(512), Y(0), X(maxN), Y((2 * maxN * 4) / (1024 * 1024)));

    var stdMB = (seqN * seqN * 2) / (1024 * 1024);
    var flashKB = (2 * seqN * 4) / 1024;
    var sx = X(seqN), sy = Y(stdMB);
    p.stroke(255, 79, 31);
    p.strokeWeight(1.5);
    p.line(sx, sy, sx, B);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(sx, sy, 11);

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("N = " + seqN + " | FP16 matrix: " + stdMB.toFixed(1) + " MB | FP32 m, l: " + flashKB.toFixed(1) + " KB", L + 10, 14);
    p.fill(36, 70, 216);
    p.text("Standard N x N matrix (quadratic)", L + 10, T + 8);
    p.fill(14, 140, 122);
    p.text("FlashAttention m and l stats (linear)", L + 10, T + 26);
  };
}
```

Online softmax computes the exact softmax across tiles without seeing all scores at once. Suppose a query row has already processed previous tiles, giving running maximum $m$, running exponential sum $\ell$, and running normalized output $O$. When a new tile arrives with local maximum $m_{\text{tile}}$, local unnormalized sum $\ell_{\text{tile}} = \sum e^{s_j - m_{\text{tile}}}$, and local unnormalized value sum $\tilde{O}_{\text{tile}} = \sum e^{s_j - m_{\text{tile}}} v_j$, FlashAttention merges them as:

$$
m^{\text{new}} = \max(m, m_{\text{tile}})
$$

$$
\ell^{\text{new}} = e^{m - m^{\text{new}}} \ell + e^{m_{\text{tile}} - m^{\text{new}}} \ell_{\text{tile}}
$$

$$
O^{\text{new}} = \frac{e^{m - m^{\text{new}}} \ell \, O + e^{m_{\text{tile}} - m^{\text{new}}} \tilde{O}_{\text{tile}}}{\ell^{\text{new}}}
$$

Here $e^{m - m^{\text{new}}}$ rescales the old statistics to the new maximum, and $e^{m_{\text{tile}} - m^{\text{new}}}$ rescales the new tile. Because both terms share the same reference maximum $m^{\text{new}}$, the result matches a full single-pass softmax mathematically.

## The worked example

Take one query attending to 4 keys with pre-scaled dot-product scores $s = [1.2, 2.0, 0.5, 2.6]$ and value vectors $v_1 = (1, 0)$, $v_2 = (0, 2)$, $v_3 = (2, 1)$, $v_4 = (1, 3)$.

**Standard full pass:** the global max is $m = 2.6$. Exponentials $e^{s_i - 2.6}$ sum to $\ell = 1.918$. Dividing gives weights $(0.129, 0.286, 0.064, 0.521)$ and output $O = (0.778, 2.200)$.

**Tiled online pass (tile size 2):**

- **Tile 1 ($s = [1.2, 2.0]$):** $m_{\text{tile}} = 2.0$, exponentials $(0.449, 1.000)$, $\ell_{\text{tile}} = 1.449$, unnormalized value sum $(0.449, 2.000)$. Since nothing came before, $m = 2.0$, $\ell = 1.449$, and $O = (0.310, 1.380)$.
- **Tile 2 ($s = [0.5, 2.6]$):** $m_{\text{tile}} = 2.6$, exponentials $(0.122, 1.000)$, $\ell_{\text{tile}} = 1.122$, unnormalized value sum $(1.245, 3.122)$. The new max is $m^{\text{new}} = 2.6$, so old scale factor is $e^{2.0 - 2.6} = 0.549$ and new scale factor is $e^{2.6 - 2.6} = 1.000$.
- **Merge:** $\ell^{\text{new}} = 0.549 \times 1.449 + 1.000 \times 1.122 = 1.918$. Output becomes $O^{\text{new}} = (0.778, 2.200)$, matching standard attention with zero error (`max abs diff: 0.0`).

For an illustrative single head at $N = 4096$: storing the FP16 $N \times N$ attention matrix takes $4096^2 \times 2$ bytes = $32.0\text{ MB}$, while storing FP32 vectors $m$ and $\ell$ takes $2 \times 4096 \times 4$ bytes = $32.0\text{ KB}$, a $1024\times$ reduction.

## Try it in Python

This script reproduces the standard pass, the tile-by-tile online update, the zero-error check, and the $N = 4096$ memory comparison.

```python
import numpy as np

scores = np.array([1.2, 2.0, 0.5, 2.6])
V = np.array([[1.0, 0.0], [0.0, 2.0], [2.0, 1.0], [1.0, 3.0]])

# Standard single-pass attention
m_full = np.max(scores)
exp_full = np.exp(scores - m_full)
l_full = np.sum(exp_full)
probs = exp_full / l_full
o_full = probs @ V
print("standard m:", round(float(m_full), 3), "l:", round(float(l_full), 3))
print("standard probs:", np.round(probs, 3))
print("standard output:", np.round(o_full, 3))

# FlashAttention-style online tiled softmax (tile size 2)
m, l, o = -np.inf, 0.0, np.zeros(2)
for idx, start in enumerate([0, 2], start=1):
    s_tile, v_tile = scores[start:start + 2], V[start:start + 2]
    m_tile = float(np.max(s_tile))
    p_tile = np.exp(s_tile - m_tile)
    l_tile = float(np.sum(p_tile))
    o_tile_unnorm = p_tile @ v_tile

    m_new = max(m, m_tile)
    alpha = float(np.exp(m - m_new)) if np.isfinite(m) else 0.0
    beta = float(np.exp(m_tile - m_new))
    l_new = alpha * l + beta * l_tile
    o_new = (alpha * l * o + beta * o_tile_unnorm) / l_new
    m, l, o = m_new, l_new, o_new
    print(f"tile {idx}: m_tile={round(m_tile, 3)}, l_tile={round(l_tile, 3)}, m={round(m, 3)}, l={round(l, 3)}, o={np.round(o, 3)}")

print("max abs diff:", float(np.max(np.abs(o - o_full))))

N = 4096
mat_mb = (N * N * 2) / (1024 ** 2)
stats_kb = (2 * N * 4) / 1024
print("FP16 N x N matrix (MB):", round(mat_mb, 2))
print("FP32 m and l vectors (KB):", round(stats_kb, 2))
print("ratio (matrix / stats):", round((N * N * 2) / (2 * N * 4), 1))
```

## What to reproduce

To build intuition for IO-aware kernels:

1. **Implement tiled attention in NumPy.** Generalize the loop above to a matrix $Q \in \mathbb{R}^{N \times d}$ split into query blocks and key-value blocks, and assert `np.allclose` against standard attention.
2. **Test random tile sizes.** Verify the result stays numerically stable across tile sizes and extreme score scales.
3. **Add a causal mask inside the loop.** Skip tiles where every key index exceeds the largest query index in the current query block, mirroring the causal speedup.
4. **Move to a GPU kernel language.** Re-implement the same inner loop in a tiled GPU kernel and profile HBM bytes moved against an unfused implementation.

## Where the paper stops

FlashAttention reduces memory traffic and peak memory, but it does **not** reduce asymptotic floating-point operations: attention still costs $O(N^2 d)$ compute. Recomputing $S$ and $P$ during the backward pass actually performs extra FLOPs, which pays off because HBM bandwidth is much slower than raw math on modern GPUs. Optimal tile dimensions also depend on the SRAM capacity of the target GPU.

### Where this shows up in LLMs

Nearly every modern transformer training and serving stack relies on FlashAttention-style fused kernels (including later revisions built on the same tiling and online-softmax core). Without it, long-context training and serving would exhaust GPU memory on attention matrices long before running out of compute.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why is FlashAttention faster than standard attention even though it computes the exact same mathematical output?",
      "options": [
        "It drops half the query tokens",
        "It avoids repeatedly writing and reading the N x N score and probability matrices in slow HBM",
        "It replaces dot products with linear layers",
        "It skips the softmax completely"
      ],
      "answer": 1,
      "explain": "Standard attention is bottlenecked by HBM memory bandwidth. Keeping tiles in fast on-chip SRAM slashes HBM traffic while keeping the math exact."
    },
    {
      "q": "In the worked example with N = 4096, how much memory do the FP32 statistics vectors m and l use for one head?",
      "options": [
        "32.0 MB",
        "16.0 MB",
        "32.0 KB",
        "4.0 KB"
      ],
      "answer": 2,
      "explain": "Two FP32 vectors of length 4096 take 2 x 4096 x 4 = 32,768 bytes, which is 32.0 KB. The 32.0 MB figure is the full FP16 N x N attention matrix."
    },
    {
      "q": "What does FlashAttention do when a new tile has a larger local maximum than the previous running maximum?",
      "options": [
        "It rescales the running sum and output using exp(m - m_new) before adding the new tile",
        "It discards all earlier tiles",
        "It stops processing and returns the current tile only",
        "It saves the full matrix back to HBM"
      ],
      "answer": 0,
      "explain": "Multiplying previous accumulators by exp(m - m_new) shifts them into the same reference frame as the new maximum so the merged softmax stays exact."
    },
    {
      "q": "How does FlashAttention reduce memory during the backward pass?",
      "options": [
        "It freezes the query and key projections",
        "It stores the attention weights in INT4",
        "It does not differentiate through attention",
        "It saves only O, m, and l, and recomputes attention tiles inside SRAM"
      ],
      "answer": 3,
      "explain": "Saving the O(N) statistics lets the backward pass reconstruct tiles of S and P on the fly inside SRAM rather than storing the O(N^2) matrix."
    }
  ]
}
```
