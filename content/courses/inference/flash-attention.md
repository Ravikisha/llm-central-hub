---
title: "FlashAttention and IO-aware attention"
summary: "FlashAttention computes exact attention in tiles with a running softmax, keeping the score matrix inside fast on-chip memory."
---

Attention is exact arithmetic, but on a GPU the bottleneck is often not arithmetic at all. It is moving numbers. For a long prompt, the naive algorithm writes a score matrix that is much larger than the inputs, reads it back, and writes it again. FlashAttention, from Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra and Christopher Ré's 2022 paper *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, reorders the same computation so that most of that traffic never happens.

The picture below shows the idea. The score matrix is split into tiles, and each tile is handled while it sits in fast on-chip memory.

```mermaid
flowchart LR
    Q["Q block i (kept on chip)"] --> S["scores for tile (i, j)"]
    KJ["K block j (read from HBM)"] --> S
    S --> M["update running max m and sum l"]
    M --> O["rescale O, add P_ij times V_j"]
    VJ["V block j (read from HBM)"] --> O
    O -->|next block j| KJ
    O --> OUT["write output rows i to HBM once"]
```

## Where the memory goes

Standard attention computes $S = QK^{\top}/\sqrt{d}$, which is an $N \times N$ matrix for a sequence of $N$ tokens. It then computes $P = \operatorname{softmax}(S)$ row by row, and finally $O = PV$. In a typical implementation, $S$ is written to high bandwidth memory (HBM), the large off-chip memory of the GPU. It is read back for the softmax, $P$ is written, and $P$ is read again for the final product.

The cost is the number of bytes moved, not the number of multiplications. Those bytes scale with $N^2$, while the inputs and outputs scale only with $N$. For $N = 4{,}096$ with 16-bit scores, one head's score matrix is $4{,}096 \times 4{,}096 \times 2 = 33{,}554{,}432$ bytes, which is 32 MiB, and it is written and read several times per head and per layer.

## The online softmax

Tiling is only possible if the softmax can be built from pieces. A softmax needs the maximum of the row, for numerical stability, and the sum of the exponentials. Neither is known until the whole row has been seen. The **online softmax** trick keeps a running maximum $m$ and a running sum $l$. When a new block of scores arrives with its own maximum $m_b$ and sum $l_b$, the old values are rescaled to the new maximum:

$$m_{\text{new}} = \max(m_{\text{old}}, m_b)$$

$$l_{\text{new}} = l_{\text{old}}\, e^{\,m_{\text{old}} - m_{\text{new}}} + l_b\, e^{\,m_b - m_{\text{new}}}$$

Here $e^{\,m_{\text{old}} - m_{\text{new}}}$ is the correction factor. It is at most 1, and it shrinks the old sum if a larger score has appeared. The output accumulator $O$ follows the same rule, so that after the last block, dividing $O$ by $l$ gives the exact softmax-weighted sum. Nothing is approximated. Only the order of the additions changes.

## The worked example

Take one query with four scores, $[1.0,\ 2.0,\ 3.0,\ 0.5]$, and four one-dimensional values, $[1,\ 2,\ 3,\ 4]$. Split the row into two blocks of two.

Block A has scores $[1.0, 2.0]$. Its maximum is $m_A = 2.0$. Its sum is $l_A = e^{-1} + 1 = 1.367879$. Its unnormalised output is $o_A = 1 \cdot e^{-1} + 2 \cdot 1 = 2.367879$.

Block B has scores $[3.0, 0.5]$. Its maximum is $m_B = 3.0$, so $l_B = 1 + e^{-2.5} = 1.082085$ and $o_B = 3 + 4 e^{-2.5} = 3.328340$.

Now merge. The new maximum is $3.0$. Block A's numbers must be rescaled by $e^{2.0 - 3.0} = 0.367879$. So $l = 1.367879 \times 0.367879 + 1.082085 = 1.585300$, and $o = 2.367879 \times 0.367879 + 3.328340 = 4.199434$. The output is $4.199434 / 1.585300 = 2.648984$.

The full softmax over all four scores gives the same answer, $2.648984$. Block B needed no correction because it held the maximum. If the blocks were fed in the other order, the correction would fall on the newer block instead, and the result would still match. Adding $l_A + l_B$ without the correction gives $2.449964$, which is wrong, and that is the mistake the correction prevents.

## Why it saves time

FlashAttention runs each block of queries against each block of keys and values inside on-chip SRAM. The score tile is never written to HBM. Only the final output rows, plus a small amount of per-row statistics for the backward pass, go back to slow memory. The total arithmetic is about the same as before, but the number of bytes moved drops sharply, and on modern GPUs the speed-up comes from that reduction. The memory needed for attention also grows linearly in $N$ instead of quadratically, because the full matrix is never stored.

The result is exact, so the model's outputs do not change. The savings come from the hardware, not from a shortcut in the mathematics.

## Code

This block runs the reference softmax and the two-block online merge, and checks that they agree.

```python
import math

def block_stats(scores, values):
    m = max(scores)
    weights = [math.exp(s - m) for s in scores]
    return m, sum(weights), sum(w * v for w, v in zip(weights, values))

scores = [1.0, 2.0, 3.0, 0.5]
values = [1.0, 2.0, 3.0, 4.0]

m, l, o = block_stats(scores, values)
print("full softmax weights:", [round(math.exp(s - m) / l, 4) for s in scores])
print("reference output:", round(o / l, 6))

blocks = [(scores[:2], values[:2]), (scores[2:], values[2:])]
m_run, l_run, o_run = -math.inf, 0.0, 0.0
for s, v in blocks:
    m_b, l_b, o_b = block_stats(s, v)
    print(f"block max {m_b}, block sum {l_b:.6f}")
    m_new = max(m_run, m_b)
    l_run = l_run * math.exp(m_run - m_new) + l_b * math.exp(m_b - m_new)
    o_run = o_run * math.exp(m_run - m_new) + o_b * math.exp(m_b - m_new)
    m_run = m_new

print("merged sum:", round(l_run, 6))
print("online output:", round(o_run / l_run, 6))
print("exact match:", abs(o_run / l_run - o / l) < 1e-12)
```

Expected output: full softmax weights 0.0854, 0.2321, 0.6308, 0.0518; reference output 2.648984; block maxima 2.0 and 3.0 with sums 1.367879 and 1.082085; merged sum 1.5853; online output 2.648984; exact match True.

## Where this shows up in LLMs

Most modern inference stacks use an IO-aware attention kernel, FlashAttention or a close relative, for prefill, because prompts are long and the score matrix would dominate memory. The same tiling idea is the starting point for kernels that also read a paged KV cache, which is the subject of the next lessons in this course.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the main reason FlashAttention is faster than standard attention on a GPU?",
      "options": [
        "It skips the softmax",
        "It approximates the scores with a smaller matrix",
        "It keeps score tiles in fast on-chip memory and avoids writing the full N by N matrix to HBM",
        "It drops tokens that receive low attention"
      ],
      "answer": 2,
      "explain": "The bottleneck is memory traffic. Tiling keeps the N by N scores on chip, and the output is still exact. Approximating or dropping tokens would change the result, which FlashAttention does not do."
    },
    {
      "q": "In the worked example, the second block holds the largest score. How is block A's partial sum treated when block B arrives?",
      "options": [
        "It is unchanged, because sums never need correction",
        "It is multiplied by 0.367879, which is e to the power of 2.0 minus 3.0",
        "It is discarded and recomputed from scratch",
        "It is multiplied by 3.0"
      ],
      "answer": 1,
      "explain": "The correction factor is e to the power of the old maximum minus the new maximum, here e to the power of minus 1, which is 0.367879. Leaving the sum unchanged is the mistake the rescaling prevents."
    },
    {
      "q": "Why does the online softmax need a running maximum at all?",
      "options": [
        "To keep the exponentials from overflowing, and to rescale partial sums when a larger score appears",
        "To sort the scores before the softmax",
        "To count how many tokens are in the sequence",
        "To decide which blocks to skip"
      ],
      "answer": 0,
      "explain": "Subtracting the maximum keeps the exponentials small. When a new maximum appears, earlier partial sums must be rescaled to it. The maximum does not sort or skip anything."
    },
    {
      "q": "A score matrix for one head has N by N entries. If N doubles, roughly how much does the standard score matrix's memory traffic grow?",
      "options": [
        "Doubles",
        "Stays the same",
        "Grows by a factor of eight",
        "Grows by a factor of four"
      ],
      "answer": 3,
      "explain": "The matrix has N squared entries, so doubling N multiplies its size by four. Doubling is the mistake of treating the matrix as if it grew linearly with N."
    }
  ]
}
```
