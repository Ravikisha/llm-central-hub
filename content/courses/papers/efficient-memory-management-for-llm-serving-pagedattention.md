---
title: "Efficient Memory Management for Large Language Model Serving with PagedAttention"
summary: "Kwon et al. (2023) split the KV cache into fixed-size non-contiguous blocks using virtual-memory paging, cutting wasted GPU memory and enabling prefix sharing."
---

Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica, "Efficient Memory Management for Large Language Model Serving with PagedAttention" (2023), SOSP 2023. High-throughput LLM serving is limited by GPU memory capacity, mainly because each active request needs a dynamic key-value (KV) cache. Earlier systems stored each cache as a single contiguous buffer and wasted most of it. PagedAttention borrows virtual-memory paging from operating systems to cut that waste close to zero.

## The problem

An autoregressive request arrives with a prompt and generates tokens until it hits a stop symbol or length limit. Because the server does not know the final output length ahead of time, earlier serving systems pre-allocated a contiguous chunk of GPU memory sized for the maximum allowed length.

That strategy creates three kinds of waste: reserved slots that shorter requests never fill, internal fragmentation inside allocated chunks, and external fragmentation between buffers. In the paper's measurements, existing systems wasted roughly 60% to 80% of KV cache memory, capping batch size.

## The contribution

PagedAttention divides every request's KV cache into small, fixed-size **KV blocks**, each holding the keys and values for $B$ tokens. Just as an operating system maps virtual memory pages to scattered physical frames, a per-request **block table** maps logical KV blocks to non-contiguous physical blocks in a shared GPU pool.

Physical blocks are allocated on demand, so only the final block can have unused slots. That also enables zero-copy **memory sharing** across parallel completions via reference counts and copy-on-write. The authors built **vLLM** around these ideas, reporting 2x to 4x higher throughput than earlier baselines.

## The method

Drag left and right to vary block size $B$ across `{4, 8, 16, 32}` for an illustrative four-request batch with lengths `[100, 35, 210, 17]` and limit `512`. Compare the grey pre-allocation with teal used tokens and orange last-block waste.

```p5
// @title Contiguous vs paged KV cache waste
// @height 330
// @caption Drag left and right to change KV block size B between 4, 8, 16, and 32 tokens.
function sketch(p, size) {
  var blockSizes = [4, 8, 16, 32];
  var idx = 2; // Start at B = 16
  var lengths = [100, 35, 210, 17];
  var lMax = 512;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    var t = p.constrain(p.map(p.mouseX, 30, p.width - 30, 0, blockSizes.length - 0.01), 0, blockSizes.length - 0.01);
    idx = Math.floor(t);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var B = blockSizes[idx];
    var L = 96, R = p.width - 32;
    var barW = R - L;
    var totalActual = 0, totalPaged = 0;

    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("Block size B = " + B + " tokens (max length = " + lMax + ")", L, 18);
    p.fill(110, 118, 129);
    p.text("Teal: used tokens   Orange: last-block waste   Grey: pre-allocated unused", L, 38);

    for (var i = 0; i < lengths.length; i++) {
      var len = lengths[i];
      var paged = Math.ceil(len / B) * B;
      totalActual += len;
      totalPaged += paged;
      var y = 78 + i * 44;

      p.fill(20, 24, 31, 30);
      p.noStroke();
      p.rect(L, y, barW, 24, 4);

      var wPaged = (paged / lMax) * barW;
      p.fill(255, 79, 31);
      p.rect(L, y, wPaged, 24, 4);

      var wUsed = (len / lMax) * barW;
      p.fill(14, 140, 122);
      p.rect(L, y, wUsed, 24, 4);

      p.fill(20, 24, 31);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text("Req " + (i + 1) + " (" + len + ")", L - 10, y + 12);

      p.fill(110, 118, 129);
      p.textAlign(p.LEFT, p.CENTER);
      p.text("+" + (paged - len) + " wasted", L + wPaged + 8, y + 12);
    }

    var contigTotal = lengths.length * lMax;
    var pagedWaste = totalPaged - totalActual;
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Contiguous: " + contigTotal + " slots (" + (contigTotal - totalActual) + " wasted, " +
           (((contigTotal - totalActual) / contigTotal) * 100).toFixed(1) + "%)", L, 260);
    p.fill(14, 140, 122);
    p.text("Paged (B=" + B + "): " + totalPaged + " slots (" + pagedWaste + " wasted, " +
           ((pagedWaste / totalPaged) * 100).toFixed(1) + "% of paged)", L, 284);
  };
}
```

For a sequence of length $L$ and block size $B$, the number of allocated physical blocks is:

$$
n = \left\lceil \frac{L}{B} \right\rceil
$$

Here $\lceil \cdot \rceil$ rounds up to the nearest integer. Because every block before the last is full, internal fragmentation equals:

$$
W_{\text{int}} = n \cdot B - L = \left\lceil \frac{L}{B} \right\rceil \cdot B - L
$$

Notice that $0 \le W_{\text{int}} \le B - 1$ per request, regardless of how long the sequence grows. By contrast, contiguous pre-allocation to length $L_{\max}$ wastes $L_{\max} - L$ slots per request.

During attention for query vector $\mathbf{q}_i$ at position $i$, the custom kernel walks the request's block table to fetch physical blocks $(K_j, V_j)$ for $j = 1, \dots, \lceil i / B \rceil$. Each block holds $B$ key vectors and $B$ value vectors, and attention scores are normalized globally across all blocks before multiplying values:

$$
\mathbf{o}_i = \sum_{j=1}^{\lceil i/B \rceil} V_j \mathbf{a}_{ij}, \qquad \mathbf{a}_{ij} = \frac{\exp\!\left(K_j \mathbf{q}_i / \sqrt{d}\right)}{\sum_{t=1}^{\lceil i/B \rceil} \mathbf{1}^{\top}\exp\!\left(K_t \mathbf{q}_i / \sqrt{d}\right)}
$$

Here $d$ is the head dimension, $\mathbf{a}_{ij}$ is the length-$B$ slice of softmax weights for block $j$, and $\mathbf{1}^{\top}$ sums the exponentials within block $t$. Because the softmax denominator spans every block, the output is mathematically identical to standard contiguous attention.

When sequences share a prompt, their block tables point to the same physical blocks with a reference count. If one appends to a block with `ref_count > 1`, **copy-on-write** allocates one new block, copies its contents, decrements the old count, and appends safely.

## The worked example

Take an illustrative batch of four requests with actual lengths `[100, 35, 210, 17]` and maximum sequence length $L_{\max} = 512$:

- Total actual tokens: $100 + 35 + 210 + 17 = 362$.
- **Contiguous pre-allocation:** reserves $4 \times 512 = 2{,}048$ token slots, wasting $2{,}048 - 362 = 1{,}686$ slots (**82.3%** waste).
- **PagedAttention ($B = 16$):** needs $\lceil 100/16 \rceil + \lceil 35/16 \rceil + \lceil 210/16 \rceil + \lceil 17/16 \rceil = 7 + 3 + 14 + 2 = 26$ blocks, totaling $26 \times 16 = 416$ slots. Unused tail slots drop to $416 - 362 = 54$ (**13.0%** of paged slots, or **2.6%** of the naive 2,048-slot budget).

Compare block sizes on the same batch:

| Strategy | Blocks | Allocated slots | Wasted slots | % of allocated | % of contiguous budget |
|---|---|---|---|---|---|
| Contiguous ($L_{\max}=512$) | - | 2,048 | 1,686 | 82.3% | 82.3% |
| Paged ($B = 8$) | 48 | 384 | 22 | 5.7% | 1.1% |
| Paged ($B = 16$) | 26 | 416 | 54 | 13.0% | 2.6% |
| Paged ($B = 32$) | 14 | 448 | 86 | 19.2% | 4.2% |

Next check **prefix sharing** with $B = 16$: suppose 4 parallel samples share a 64-token prompt (4 full blocks) and each generates 32 unique tokens (2 blocks). Without sharing, serving needs $4 \times (4 + 2) = 24$ blocks. With shared prompt blocks, it needs $4 + 4 \times 2 = 12$ blocks, a **2.0x** reduction.

Finally, verify **non-contiguous attention**: split 4 tokens ($d = 2$) into two blocks of $B = 2$ stored out of order in a physical pool (logical block 0 at physical slot 3, logical block 1 at physical slot 1). With $\mathbf{q} = [1.0, 0.5]$, the scaled scores are $[0.7071, 0.3536, 1.0607, 0.1768]$, the global softmax weights are $[0.2692, 0.1890, 0.3834, 0.1584]$, and both standard and paged gathers output $[1.3970, 1.6813]$.

## Try it in Python

This script reproduces the fragmentation table, prefix-sharing block savings, and exactness check for non-contiguous block attention.

```python
import math
import numpy as np

lengths = [100, 35, 210, 17]
L_max = 512
total_tokens = sum(lengths)
contig_slots = len(lengths) * L_max
print(f"Actual tokens: {total_tokens} | Contiguous: {contig_slots} slots, waste={contig_slots - total_tokens} ({(contig_slots-total_tokens)/contig_slots*100:.1f}%)")

for B in [8, 16, 32]:
    blocks = [math.ceil(L / B) for L in lengths]
    slots = sum(blocks) * B
    waste = slots - total_tokens
    print(f"B={B:2d}: blocks={blocks} sum={sum(blocks)} slots={slots} waste={waste} ({waste/slots*100:.1f}% paged, {waste/contig_slots*100:.1f}% contig)")

# Prefix sharing with B = 16
p_blk, g_blk, samples = math.ceil(64 / 16), math.ceil(32 / 16), 4
no_share = samples * (p_blk + g_blk)
shared = p_blk + samples * g_blk
print(f"Prefix sharing: no_share={no_share} blocks, shared={shared} blocks, reduction={no_share/shared:.1f}x")

# Non-contiguous block-table attention check
def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)

q = np.array([1.0, 0.5])
K_log = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, -0.5]])
V_log = np.array([[2.0, 0.0], [0.0, 4.0], [1.0, 2.0], [3.0, 1.0]])
d = 2

scores_std = (K_log @ q) / math.sqrt(d)
w_std = softmax(scores_std)
out_std = w_std @ V_log

K_pool, V_pool = np.zeros((4, 2, 2)), np.zeros((4, 2, 2))
block_table = [3, 1]
K_pool[3], V_pool[3] = K_log[0:2], V_log[0:2]
K_pool[1], V_pool[1] = K_log[2:4], V_log[2:4]

blk_scores = [(K_pool[p] @ q) / math.sqrt(d) for p in block_table]
all_w = softmax(np.concatenate(blk_scores))
out_paged = sum(all_w[i*2:(i+1)*2] @ V_pool[p] for i, p in enumerate(block_table))
print("scaled scores:", np.round(scores_std, 4))
print("weights:      ", np.round(w_std, 4))
print("standard out: ", np.round(out_std, 4), "paged out:", np.round(out_paged, 4), "match:", np.allclose(out_std, out_paged))
```

## What to reproduce

To build a minimal simulation of PagedAttention:

1. **Write a block manager.** Track a free list of physical block IDs, a per-request logical-to-physical block table, and a `ref_count` table for copy-on-write forks.
2. **Verify block-wise attention.** Store KV slices at shuffled physical indices and confirm the gathered attention output matches contiguous attention to floating-point tolerance.
3. **Sweep block sizes.** Sample realistic skewed output lengths and plot the trade-off between tail waste (lower for small $B$) and block-table size (smaller for large $B$).

## Where the paper stops

Paging adds block-table indirection, so reading scattered blocks introduces slight scheduling and gather overhead compared with a contiguous read. Small blocks lower tail waste but grow block tables and hurt memory coalescing.

Paging does not shrink the live KV cache itself. When even paged memory fills, the engine must swap blocks to CPU memory or recompute them, adding tail latency.

### Where this shows up in LLMs

Virtual-memory KV paging is standard across production LLM serving engines. It lets operators batch more concurrent requests without over-provisioning, share prompts with zero duplication, and combine paging with grouped-query attention and prefix caching.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "With KV block size B = 16, what is the maximum number of wasted token slots inside a single request's allocated blocks?",
      "options": [
        "0 slots",
        "16 slots",
        "15 slots",
        "L_max minus 16 slots"
      ],
      "answer": 2,
      "explain": "Every block before the final block is full. The last block contains at least 1 token, so at most B - 1 = 15 slots can sit unused."
    },
    {
      "q": "In the worked example with lengths [100, 35, 210, 17] and block size B = 16, how many physical blocks are allocated in total?",
      "options": [
        "26 blocks",
        "22 blocks",
        "48 blocks",
        "14 blocks"
      ],
      "answer": 0,
      "explain": "Rounding each length up to multiples of 16 gives 7 + 3 + 14 + 2 = 26 blocks (416 slots). The 48-block and 14-block totals correspond to B = 8 and B = 32."
    },
    {
      "q": "What happens in PagedAttention when one request appends a token to a shared physical block whose ref_count is greater than 1?",
      "options": [
        "It overwrites the block in place for all sharing requests",
        "It drops the older prompt tokens to stay within B slots",
        "It converts the entire batch back to contiguous memory",
        "It copies that block to a free physical slot, decrements the old ref_count, and writes to the copy"
      ],
      "answer": 3,
      "explain": "Copy-on-write isolates the diverging sequence while keeping the original shared block intact for all other sequences pointing to it."
    },
    {
      "q": "How does PagedAttention ensure its output matches standard contiguous attention when blocks sit out of order?",
      "options": [
        "By sorting physical memory after every generated token",
        "By normalizing the softmax denominator globally across all blocks fetched via the block table",
        "By running a separate softmax per block and ignoring cross-block scores",
        "By restricting attention to the most recent physical block only"
      ],
      "answer": 1,
      "explain": "Because addition is commutative and the softmax denominator spans every key block in the sequence, fetching blocks through the block table yields mathematically identical outputs."
    }
  ]
}
```
