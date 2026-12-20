---
title: "Reductions and softmax kernels"
summary: "A sum of many numbers becomes a tree of pairwise additions, and softmax needs a max reduction first so that exp does not overflow."
---

Many GPU jobs end in a reduction: add up every number in a vector, find the largest value in a row, or average a column. Softmax, the step that turns attention scores into weights, is built from two reductions and one elementwise step. Doing these fast takes a different pattern from the matrix multiply in the last lesson, and getting them numerically right takes one extra trick.

Follow the arrows from the bottom of the diagram upward. Each box is a set of partial sums, and each arrow is one step where neighbouring values are added together.

```mermaid
flowchart TB
  A["Input: 3, 1, 4, 1, 5, 9, 2, 6"] --> B["Step 1: 4, 5, 14, 8"]
  B --> C["Step 2: 9, 22"]
  C --> D["Step 3: 31"]
```

## A sum as a tree

A single thread that adds a million numbers one after another needs a million steps. The additions can be arranged differently. Pair the values up and add each pair at the same time, then pair up the results and repeat. Each step halves the count, so eight values need three steps: 8 to 4, 4 to 2, and 2 to 1.

In general, $n$ values need about $\lceil \log_2 n \rceil$ steps. Here $n$ is the number of values, and $\log_2 n$ is how many times you can halve $n$ before reaching 1. A million values take 20 steps, because $2^{20} = 1{,}048{,}576$. The total work is still $n - 1$ additions. The tree does not reduce the work. It reduces the number of steps that must happen one after another, and every addition inside one step is independent, so many threads can do them at once.

## Reducing inside a block

A GPU groups threads into blocks, and the threads in one block share a fast on-chip memory called shared memory. A block-level reduction loads a chunk of the input into shared memory, then halves the number of active values each step. A barrier between steps makes sure no thread reads a partner's value before that partner has written it.

The block ends with one partial sum. A large input has many blocks, so each block writes one partial, and a second pass reduces those partials to the final answer. The sketch below shows the first pass. It is written in CUDA, so it is marked here as a reference only. It does not run in this page.

```text
// CUDA sketch, not runnable here. Assumes blockDim.x is a power of two.
__global__ void block_sum(const float* x, float* partial, int n) {
  __shared__ float buf[256];
  int tid = threadIdx.x;
  int i = blockIdx.x * blockDim.x + tid;
  buf[tid] = (i < n) ? x[i] : 0.0f;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) buf[tid] += buf[tid + s];
    __syncthreads();
  }
  if (tid == 0) partial[blockIdx.x] = buf[0];
}
// Second pass: run the same kernel over the partial array, with enough
// threads to hold all the partials in one block.
```

## Why softmax needs a max first

Softmax takes a vector of scores $x$ and returns weights that are positive and add up to 1:

$$\text{softmax}(x)_i = \frac{e^{x_i}}{\sum_{j} e^{x_j}}$$

Here $x_i$ is one score, $e$ is the base of the natural logarithm, and the sum over $j$ runs over every score in the same row. The problem is that $e^{x}$ grows very fast. In 32-bit floats, the largest representable number is about $3.4 \times 10^{38}$, which $e^{88}$ is already close to. Any score above about 88 makes $e^{x}$ overflow to infinity, and infinity divided by infinity is not a number.

The fix is to subtract the largest score $m$ from every score first. The answer does not change, because the factor $e^{-m}$ appears on the top and the bottom of the fraction and cancels. After subtraction, every exponent is zero or negative, so every $e^{x_i - m}$ lies between 0 and 1, and the sum is at least 1. Finding $m$ is itself a max reduction, so a stable softmax has three passes over a row: a max, a sum of exponentials, and a divide.

## The worked example

Take the scores $[2, 1, 0.1]$.

Computed naively, the exponentials are $e^{2} = 7.389$, $e^{1} = 2.718$ and $e^{0.1} = 1.105$. Their sum is 11.213. Dividing each by 11.213 gives $0.659$, $0.242$ and $0.099$.

Computed stably, the largest score is $m = 2$. Subtracting it gives $[0, -1, -1.9]$. The exponentials are now $1$, $0.368$ and $0.150$, with sum $1.517$. Dividing gives the same $0.659$, $0.242$ and $0.099$. Both routes agree on a small input. Only the stable one survives a large input, which the code below shows.

Now the tree sum of the eight values $[3, 1, 4, 1, 5, 9, 2, 6]$. Each row below is the list after one step, with each new value being the sum of a neighbouring pair from the row above.

| Step | Values | How they were made |
|---|---|---|
| Input | 3, 1, 4, 1, 5, 9, 2, 6 | the data |
| 1 | 4, 5, 14, 8 | 3+1, 4+1, 5+9, 2+6 |
| 2 | 9, 22 | 4+5, 14+8 |
| 3 | 31 | 9+22 |

Three steps, and the answer 31 matches a plain sum of the list.

## A fused softmax kernel

Written as separate kernels, softmax would read the scores, write the exponentials to main memory, read them back to sum, then read them again to divide. Each trip to main memory costs time, and the intermediate results are never used again.

A fused kernel does all of it in one place. One block takes one row of scores. It reads the row once into on-chip storage, whether registers or shared memory. It runs a max reduction using the tree pattern above. Then each thread computes its exponential of the score minus the max, and the block runs a sum reduction on those. Finally every value is divided by the sum, and the block writes the finished row to main memory once. Each row is read once and written once, and the intermediate exponentials never leave the chip. A row too long to hold on-chip needs a different scheme, which this lesson does not cover.

## Code

The block below reproduces both softmax routes, the overflow, and the tree sum with each step printed.

```python
import numpy as np

def softmax_naive(x):
    e = np.exp(x)
    return e / e.sum()

def softmax_stable(x):
    m = x.max()                 # the max reduction
    e = np.exp(x - m)
    return e / e.sum()

def tree_sum(values):
    # each step adds neighbours in pairs, so the count halves
    steps = []
    v = list(values)
    while len(v) > 1:
        v = [v[i] + v[i + 1] for i in range(0, len(v), 2)]
        steps.append(v)
    return v[0], steps

x = np.array([2.0, 1.0, 0.1])
print("naive:", softmax_naive(x).round(3))
print("stable:", softmax_stable(x).round(3))
print("same answer:", np.allclose(softmax_naive(x), softmax_stable(x)))

big = np.array([100.0, 99.0, 98.0], dtype=np.float32)
print("naive on big float32:", softmax_naive(big))
print("stable on big float32:", softmax_stable(big).round(3))

vals = [3, 1, 4, 1, 5, 9, 2, 6]
total, steps = tree_sum(vals)
for k, s in enumerate(steps, 1):
    print("step", k, s)
print("tree sum:", total, "numpy:", int(np.sum(vals)), "match:", total == np.sum(vals))
```

The naive version returns `nan` on the big input, because the exponentials overflow. The stable version returns valid weights. The tree sum prints three steps, ending at 31, and it matches NumPy.

## Where this shows up in LLMs

Attention computes a softmax over each row of scores, one row per query token, so a model runs this reduction many times for every layer and head. FlashAttention and similar kernels fuse the softmax with the matrix multiplies and keep a running max and running sum while they scan the keys, which is the same max-then-sum idea applied in pieces.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "How many steps does a pairwise tree sum need for 8 values?",
      "options": ["8", "3", "4", "2"],
      "answer": 1,
      "explain": "Each step halves the count, 8 to 4 to 2 to 1, so three steps. Four is the tempting answer, but it counts the intermediate lists rather than the steps that create them."
    },
    {
      "q": "Why does a stable softmax subtract the largest score from every score before taking exp?",
      "options": [
        "It keeps every exponent at zero or below, so no exp overflows",
        "It makes the weights add up to 2 instead of 1",
        "It removes the largest score from the output",
        "It makes the sum of exponentials smaller than the largest score"
      ],
      "answer": 0,
      "explain": "After subtracting the max, every exponent is zero or negative, so each exp is at most 1 and cannot overflow. The subtraction cancels in the fraction, so the weights do not change."
    },
    {
      "q": "In the tree sum of [3, 1, 4, 1, 5, 9, 2, 6], what are the values after step 1?",
      "options": ["4, 2, 5, 15", "9, 22", "31", "4, 5, 14, 8"],
      "answer": 3,
      "explain": "Step 1 adds neighbouring pairs: 3+1, 4+1, 5+9 and 2+6, giving 4, 5, 14, 8. The 9, 22 values are the output of step 2, which is the tempting mistake when you skip a step."
    },
    {
      "q": "In a fused softmax kernel, how many times is each row read from main memory?",
      "options": [
        "Three times, once for each pass",
        "Eight times, once per value",
        "Once",
        "Twice, once for the max and once for the exp"
      ],
      "answer": 2,
      "explain": "The row is read once into on-chip storage, and the max, exp-sum and divide all work on that copy. Three reads is what the unfused version costs, which is why fusion saves memory traffic."
    }
  ]
}
```
