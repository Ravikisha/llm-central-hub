---
title: "Research direction: memory-efficient attention"
summary: "Standard attention spends more time moving its score matrix through GPU memory than multiplying it. Tiling, online softmax and low-memory designs attack that bottleneck."
---

Self-attention multiplies queries and keys into an $n \times n$ score matrix, applies softmax, and multiplies by values. On modern GPUs, the arithmetic finishes fast, yet reading and writing that giant intermediate matrix between slow high-bandwidth memory (HBM) and fast on-chip SRAM dominates runtime. **Memory-efficient attention** redesigns both the algorithm and the architecture to shrink that memory traffic.

Drag left and right across the grid below to change the **query tile size** $B_r$ (from 32 to 256). The bars compare total illustrative HBM traffic for one attention head at sequence length $n = 4{,}096$ ($d = 64$, 2 bytes per value). Larger tiles keep more data in SRAM and slash HBM reloads.

```p5
// @title HBM memory traffic vs query tile size (n = 4,096)
// @height 340
// @caption Drag left and right to change tile size B_r from 32 to 256. Watch tiled traffic shrink while SRAM usage rises.
function sketch(p, size) {
  var Br = 64;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width) {
      var raw = p.map(p.mouseX, 30, p.width - 30, 32, 256);
      Br = p.constrain(Math.round(raw / 32) * 32, 32, 256);
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var n = 4096;
    var d = 64;
    var b = 2;
    var mib = 1024 * 1024;
    var naiveMiB = (4 * n * n * b + 4 * n * d * b) / mib;
    var tiledMiB = (2 * n * d * b + 2 * (n / Br) * n * d * b) / mib;
    var sramKiB = (Br * d * b * 3 + Br * Br * b) / 1024;
    var left = 68;
    var right = p.width - 28;
    var top = 56;
    var bottom = p.height - 62;
    var maxMiB = 150;
    function yFor(v) { return bottom - (v / maxMiB) * (bottom - top); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= maxMiB; g += 50) {
      p.line(left, yFor(g), right, yFor(g));
    }
    var barW = Math.min(120, (right - left) * 0.25);
    var x1 = left + (right - left) * 0.28;
    var x2 = left + (right - left) * 0.72;
    p.noStroke();
    p.fill(255, 79, 31);
    p.rect(x1 - barW / 2, yFor(naiveMiB), barW, bottom - yFor(naiveMiB));
    p.fill(14, 140, 122);
    p.rect(x2 - barW / 2, yFor(tiledMiB), barW, bottom - yFor(tiledMiB));
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.CENTER, p.BOTTOM);
    p.text(naiveMiB.toFixed(1) + " MiB", x1, yFor(naiveMiB) - 6);
    p.text(tiledMiB.toFixed(1) + " MiB", x2, yFor(tiledMiB) - 6);
    p.textAlign(p.CENTER, p.TOP);
    p.text("Naive attention", x1, bottom + 10);
    p.text("Tiled (B_r = " + Br + ")", x2, bottom + 10);
    p.fill(36, 70, 216);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Ratio: " + (naiveMiB / tiledMiB).toFixed(1) + "x less HBM traffic", left, 16);
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("Square tile SRAM: " + Math.round(sramKiB) + " KiB", right, 16);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= maxMiB; g += 50) {
      p.text(g, left - 8, yFor(g));
    }
    p.textAlign(p.CENTER, p.TOP);
    p.text("Illustrative single-head HBM bytes (d = 64, 16-bit floats)", (left + right) / 2, bottom + 32);
  };
}
```

## The idea

A standard GPU has two very different memories: large, slower **HBM** (gigabytes) and tiny, blazingly fast on-chip **SRAM** (hundreds of kilobytes per streaming multiprocessor). Naive attention computes $S = QK^\top$, writes $S$ to HBM, reads $S$ back to apply softmax into $P$, writes $P$ to HBM, reads $P$ back, and multiplies by $V$. Every step moves an $n \times n$ matrix across the slow wire.

**FlashAttention** (Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", 2022) computes the *exact* same mathematical result without ever materializing $S$ or $P$ in HBM. It loads small tiles of $Q$, $K$ and $V$ into SRAM, computes partial scores and outputs in place, and only writes the final output $O$ back to HBM.

The obstacle is softmax, which normally needs the maximum and the sum of exponentials across an entire row before producing any weight. **Online softmax** solves this by keeping three running statistics per query row inside SRAM:

- $m$: the largest score seen so far.
- $\ell$: the running sum of exponentials, shifted by $m$.
- $\mathbf{o}$: the running weighted average of values.

Whenever a new tile of keys produces a higher maximum, the algorithm rescales the old $\ell$ and $\mathbf{o}$ by $e^{m - m_{\text{new}}}$ and merges the new tile in a single pass. Beyond exact tiling, researchers explore sparse or sliding-window masks, sub-quadratic linear attention variants, low-precision kernels, and sequence-parallel ring schemes that split long sequences across multiple GPUs.

## The formula

When a new block of scores $\mathbf{s}_{\text{new}}$ with matching value rows $\mathbf{v}_{\text{new}, j}$ arrives, online softmax updates the state $(m, \ell, \mathbf{o})$ as follows:

$$
m_{\text{new}} = \max\!\big(m, \, \max(\mathbf{s}_{\text{new}})\big)
$$

$$
\ell_{\text{new}} = \ell \, e^{m - m_{\text{new}}} + \sum_j e^{s_{\text{new}, j} - m_{\text{new}}}
$$

$$
\mathbf{o}_{\text{new}} = \mathbf{o} \, \frac{\ell \, e^{m - m_{\text{new}}}}{\ell_{\text{new}}} + \frac{\sum_j e^{s_{\text{new}, j} - m_{\text{new}}} \, \mathbf{v}_{\text{new}, j}}{\ell_{\text{new}}}
$$

Here $m$ is the previous running maximum, $\ell$ is the previous denominator sum, $\mathbf{o}$ is the previous output vector, $e^{m - m_{\text{new}}}$ is the rescale factor (always in $(0, 1]$ so it never overflows), and the index $j$ runs over the keys inside the new tile.

## The worked example

The numbers below are illustrative. Take one query attending to four keys with scores `[1.0, 2.0, 3.0, 0.0]` and 2D value vectors `[1.0, 0.0]`, `[0.0, 2.0]`, `[2.0, 1.0]` and `[1.0, 3.0]`, split into two tiles of two keys each.

1. **Tile 1 (`[1.0, 2.0]`):**
   - $m_1 = 2.0$.
   - Shifted exponentials: $e^{1-2} = 0.368$ and $e^{2-2} = 1.000$.
   - $\ell_1 = 0.368 + 1.000 = 1.368$.
   - $\mathbf{o}_1 = (0.368 \cdot [1, 0] + 1.000 \cdot [0, 2]) / 1.368 = [0.2689, 1.4621]$.
2. **Tile 2 (`[3.0, 0.0]`):**
   - $m_2 = \max(2.0, 3.0) = 3.0$, so the rescale factor is $e^{2 - 3} = 0.368$.
   - New tile exponentials: $e^{3-3} = 1.000$ and $e^{0-3} = 0.050$.
   - $\ell_2 = 1.368 \times 0.368 + (1.000 + 0.050) = 1.553$.
   - $\mathbf{o}_2 = \mathbf{o}_1 \cdot (1.368 \times 0.368 / 1.553) + (1.000 \cdot [2, 1] + 0.050 \cdot [1, 3]) / 1.553 = [1.4070, 1.2139]$.

A standard one-shot softmax over all four scores gives $m = 3.0$, $\ell = 1.553$, weights `[0.0871, 0.2369, 0.6439, 0.0321]`, and output `[1.4070, 1.2139]`, matching the tiled pass to floating-point machine precision ($2.22 \times 10^{-16}$ difference).

Now compare illustrative single-head HBM traffic ($d = 64$, $b = 2$ bytes). Naive attention reads and writes both $S$ and $P$ ($4n^2 b$) plus $Q, K, V, O$ ($4ndb$), while tiled attention skips $S$ and $P$ in HBM and reloads $K$ and $V$ once per query block ($2ndb + 2(n / B_r)ndb$):

| Sequence length $n$ | Single $S$ matrix | Naive total HBM | Tiled ($B_r = 64$) | Tiled ($B_r = 128$) |
|---|---|---|---|---|
| 1,024 | 2.0 MiB | 8.5 MiB | 4.2 MiB (2.0x) | 2.2 MiB (3.8x) |
| 4,096 | 32.0 MiB | 130.0 MiB | 65.0 MiB (2.0x) | 33.0 MiB (3.9x) |
| 16,384 | 512.0 MiB | 2,056.0 MiB | 1,028.0 MiB (2.0x) | 516.0 MiB (4.0x) |

Doubling the tile size from 64 to 128 doubles the SRAM working set (for square Q, K, V and score tiles, from **32 KiB** to **80 KiB**), yet cuts HBM traffic roughly in half again.

## Code

This script verifies the two-tile online softmax against one-shot softmax and reproduces the HBM traffic table.

```python
import numpy as np

scores = np.array([1.0, 2.0, 3.0, 0.0])
V = np.array([[1.0, 0.0], [0.0, 2.0], [2.0, 1.0], [1.0, 3.0]])

# Standard one-shot softmax
m_full = np.max(scores)
e_full = np.exp(scores - m_full)
w_full = e_full / np.sum(e_full)
o_full = w_full @ V
print("one-shot m:", round(float(m_full), 3), "l:", round(float(np.sum(e_full)), 3))
print("one-shot weights:", np.round(w_full, 4), "output:", np.round(o_full, 4))

# Two-tile online softmax
m, l, o = -np.inf, 0.0, np.zeros(2)
for i, (st, vt) in enumerate([(scores[:2], V[:2]), (scores[2:], V[2:])], start=1):
    m_new = max(m, float(np.max(st)))
    scale = float(np.exp(m - m_new)) if np.isfinite(m) else 0.0
    p_tile = np.exp(st - m_new)
    l_new = l * scale + float(np.sum(p_tile))
    o_new = o * (l * scale / l_new) + (p_tile @ vt) / l_new
    print(f"tile {i}: m={m_new:.3f}, scale={scale:.3f}, p={np.round(p_tile, 3)}, l={l_new:.3f}, o={np.round(o_new, 4)}")
    m, l, o = m_new, l_new, o_new
print("max abs diff:", float(np.max(np.abs(o - o_full))))

# Illustrative HBM traffic (one head, d=64, 2 bytes)
b, d, mib = 2, 64, 1024 ** 2
for B_r in [64, 128]:
    print(f"B_r={B_r} (square SRAM {(3*B_r*d*b + B_r*B_r*b)//1024} KiB):")
    for n in [1024, 4096, 16384]:
        s_mat = n * n * b
        naive = 4 * n * n * b + 4 * n * d * b
        tiled = 2 * n * d * b + 2 * (n // B_r) * n * d * b
        print(f"  n={n:5d}: S={s_mat/mib:5.1f} MiB, naive={naive/mib:6.1f} MiB, "
              f"tiled={tiled/mib:6.1f} MiB, ratio={naive/tiled:.1f}x")
```

## Where this shows up in LLMs

Almost every modern LLM training and serving stack uses tiled, IO-aware attention kernels under the hood so long-context prompts do not run out of GPU memory or stall on HBM bandwidth. Note that exact tiling still performs $O(n^2)$ floating-point work; it removes the $O(n^2)$ memory footprint and reduces memory traffic. Open research pushes both directions further: custom kernels that overlap matrix math with memory loads, low-precision score arithmetic, sparse or hybrid state-space layers that break the quadratic compute wall, and multi-GPU attention that streams KV tiles in a ring.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the main bottleneck that tiled IO-aware attention eliminates?",
      "options": [
        "All matrix multiplications in the transformer",
        "Reading and writing the n by n score and probability matrices through slow HBM",
        "Storing token embeddings on the CPU",
        "The need to compute query and key vectors"
      ],
      "answer": 1,
      "explain": "Tiled attention still performs quadratic floating-point operations. Its huge speed and memory wins come from keeping intermediate scores inside fast on-chip SRAM instead of materializing them in HBM."
    },
    {
      "q": "Why does online softmax multiply previous statistics by exp(m - m_new) when a larger score arrives?",
      "options": [
        "To drop all earlier keys from the attention window",
        "To turn softmax into a linear dot product",
        "To shift the old maximum up to zero so the exponent stays positive",
        "To re-base the old shifted exponentials to the new maximum without re-reading earlier tiles"
      ],
      "answer": 3,
      "explain": "Because e^(s - m) * e^(m - m_new) = e^(s - m_new), one multiplication updates every earlier term at once, preserving exact softmax outputs."
    },
    {
      "q": "In the worked example, what is the running denominator l after Tile 1 and after Tile 2?",
      "options": [
        "1.000 after Tile 1 and 1.368 after Tile 2",
        "1.368 after Tile 1 and 1.553 after Tile 2",
        "2.000 after Tile 1 and 3.000 after Tile 2",
        "0.368 after Tile 1 and 1.000 after Tile 2"
      ],
      "answer": 1,
      "explain": "Tile 1 gives exp(-1) + exp(0) = 1.368. Tile 2 raises the max from 2 to 3, scaling 1.368 by 0.368 and adding exp(0) + exp(-3) to reach 1.553. Values 2.000 and 3.000 are the running maxima m."
    },
    {
      "q": "At n = 4,096 and d = 64 in the worked example, what happens to HBM traffic when B_r increases from 64 to 128?",
      "options": [
        "It drops from 65.0 MiB to 33.0 MiB while square tile SRAM rises from 32 KiB to 80 KiB",
        "It stays fixed at 130.0 MiB",
        "It doubles from 65.0 MiB to 130.0 MiB",
        "It drops to 0 MiB because nothing is read from HBM"
      ],
      "answer": 0,
      "explain": "Larger query tiles reduce how many times K and V must be reloaded from HBM, trading extra on-chip SRAM capacity for lower memory traffic."
    }
  ]
}
```
