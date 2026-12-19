---
title: "Self-attention"
summary: "Each token scores every other token for relevance, then takes a weighted mix of their values. One formula, run in parallel, drives the transformer."
---

A sentence is a set of tokens, and the meaning of one depends on the others. In "the bank by the river", *bank* means the edge of water because of *river*. Attention is the mechanism that lets each token look at the others and pull in what it needs.

## The three roles

Each token's vector is projected three ways, by learned matrices:

- **Query** $\mathbf{q}$: what this token is looking for.
- **Key** $\mathbf{k}$: what this token offers to be found by.
- **Value** $\mathbf{v}$: the content it hands over when chosen.

The score between two tokens is the dot product of one's query with the other's key. That is the same operation from the vectors lesson.

## Picture the flow

Read the diagram from the top. The token vectors split into three projections, the queries and keys meet to form scores, and the scores weight the values. Every arrow is a matrix multiplication, so the whole block runs as a few large matrix operations.

```mermaid
flowchart TB
    X["token vectors X (n x d)"] --> WQ["W_Q"]
    X --> WK["W_K"]
    X --> WV["W_V"]
    WQ --> Q["Q (n x d_k)"]
    WK --> K["K (n x d_k)"]
    WV --> V["V (n x d_v)"]
    Q --> S["scores = Q K^T / sqrt(d_k)"]
    K --> S
    S --> SM["softmax, row by row"]
    SM --> O["weights x V"]
    V --> O
    O --> Y["output (n x d_v)"]
```

## The formula

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^{\top}}{\sqrt{d_k}}\right) V
$$

Here $Q$, $K$ and $V$ are the matrices whose rows are the query, key and value vectors of each token. $K^{\top}$ is the transpose of $K$, so $Q K^{\top}$ holds every query-key dot product. $d_k$ is the length of a key vector. Three steps, read left to right:

1. $Q K^{\top}$ scores every query against every key. Entry $(i, j)$ says how much token $i$ wants token $j$.
2. Dividing by $\sqrt{d_k}$ keeps the scores from growing with dimension, so the softmax does not saturate.
3. The softmax turns each row into weights that sum to one, and the output for token $i$ is the weighted sum of the values.

> **Why the square root.** If the entries of $\mathbf{q}$ and $\mathbf{k}$ have unit variance, their dot product has variance $d_k$. Without the division, large dimensions push the softmax into near one-hot outputs, and gradients vanish.

## The worked example

Three tokens, "the", "river" and "bank", and two dimensions for each of $Q$, $K$ and $V$. Real models learn these vectors as $X W_Q$, $X W_K$ and $X W_V$. Here we set them by hand so the arithmetic stays short:

| Token | Query $\mathbf{q}$ | Key $\mathbf{k}$ | Value $\mathbf{v}$ |
|---|---|---|---|
| the | (1, 0) | (1, 0.5) | (1, 2) |
| river | (0, 1) | (0.5, 1) | (3, 0) |
| bank | (1, 1) | (0, 1) | (0, 4) |

Here $d_k = 2$, so the scale is $\sqrt{2} \approx 1.414$.

1. **Raw scores.** Each entry is a dot product of a query with a key. Row "the" is $(1 \cdot 1 + 0 \cdot 0.5, \ 1 \cdot 0.5 + 0 \cdot 1, \ 1 \cdot 0 + 0 \cdot 1) = (1, 0.5, 0)$. Row "river" is $(0.5, 1, 1)$ and row "bank" is $(1.5, 1.5, 1)$.
2. **Scale.** Divide every entry by 1.414. Row "the" becomes $(0.707, 0.354, 0)$, row "river" becomes $(0.354, 0.707, 0.707)$, and row "bank" becomes $(1.061, 1.061, 0.707)$.
3. **Softmax, row by row.** For row "river", exponentials are $e^{0.354} = 1.424$, $e^{0.707} = 2.028$ and $2.028$. They sum to $5.480$, so the weights are $0.260$, $0.370$ and $0.370$. Each row sums to one. The other rows give $(0.456, 0.320, 0.225)$ for "the" and $(0.370, 0.370, 0.260)$ for "bank".
4. **Weighted sum of values.** The output for "river" is $0.260 \cdot (1, 2) + 0.370 \cdot (3, 0) + 0.370 \cdot (0, 4) = (1.370, 2.000)$. The output for "the" is $(1.415, 1.809)$ and for "bank" is $(1.480, 1.780)$.

Notice that "river" gives itself and "bank" the same weight, 0.370 each, and gives "the" only 0.260. The output is a blend of all three value vectors, not a copy of one of them.

## The causal mask

A language model predicts the next token, so it must not look ahead. The usual fix is a mask. Before the softmax, set every score for a future token to $-\infty$. The softmax then gives those tokens weight exactly 0.

For the row of "river", the scores are $(0.354, 0.707, -\infty)$. The softmax over the first two entries gives $e^{0.354} / (e^{0.354} + e^{0.707}) = 0.413$ and $0.587$, and the third weight is 0. The output becomes $0.413 \cdot (1, 2) + 0.587 \cdot (3, 0) = (2.175, 0.825)$ when computed with the unrounded weights, and it differs from the unmasked output because "bank" is no longer visible. The row of "the" can only see itself, so its weight is 1 and its output is $(1, 2)$.

## Try it in Python

This reproduces every number in the worked example, including the masked version.

```python
import numpy as np

def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)   # subtract the row maximum for stability
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)

tokens = ["the", "river", "bank"]
Q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
K = np.array([[1.0, 0.5], [0.5, 1.0], [0.0, 1.0]])
V = np.array([[1.0, 2.0], [3.0, 0.0], [0.0, 4.0]])
d_k = K.shape[-1]

raw = Q @ K.T
print("raw scores QK^T:\n", raw)
scaled = raw / np.sqrt(d_k)
print("scaled by 1/sqrt(2):\n", scaled.round(3))

weights = softmax(scaled)
print("weights (row = query token):")
for t, row in zip(tokens, weights):
    print(f"  {t:>6}:", row.round(3))
print("row sums:", weights.sum(axis=1).round(3))
print("outputs:\n", (weights @ V).round(3))

# Causal mask: a token may only attend to itself and earlier tokens
future = np.triu(np.ones((3, 3), dtype=bool), k=1)
causal = softmax(np.where(future, -np.inf, scaled))
print("causal weights:")
for t, row in zip(tokens, causal):
    print(f"  {t:>6}:", row.round(3))
print("causal outputs:\n", (causal @ V).round(3))
```

## Why it is parallel

An RNN reads a sentence one step at a time. Attention computes every pairwise score in one matrix multiplication, so it runs well on GPUs. The price is quadratic cost in sequence length: $n$ tokens need an $n \times n$ score matrix. Much of modern architecture research is about paying that cost less.

## Where this shows up in LLMs

Every block of a decoder-only model such as GPT or Llama runs this formula, with a causal mask, once per head and once per layer. The score matrix you just built is the thing that grows with context length, and the KV cache exists so that keys and values are not recomputed at every generated token.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In attention, what does the query of token i compare against?",
      "options": ["The keys of all tokens", "The values of all tokens", "Its own value only", "The model weights"],
      "answer": 0,
      "explain": "Scores are query-key dot products. The values are only used after the weights are known."
    },
    {
      "q": "With the causal mask, what is the attention weight row for 'the' in the worked example?",
      "options": ["(0.456, 0.320, 0.225)", "(1, 0, 0)", "(0.5, 0.5, 0)", "(0.260, 0.370, 0.370)"],
      "answer": 1,
      "explain": "The first token can only see itself, so its only weight is 1. The unmasked row (0.456, 0.320, 0.225) is the tempting wrong answer, because it lets 'the' see future tokens."
    },
    {
      "q": "Why divide the scores by the square root of the key dimension?",
      "options": [
        "To make the output longer",
        "It is required by the tokenizer",
        "To normalise the input tokens",
        "To keep the softmax from saturating as the dimension grows"
      ],
      "answer": 3,
      "explain": "Dot products grow with dimension. Scaling keeps the softmax in a range where gradients still flow."
    },
    {
      "q": "What is the main cost of self-attention as sequence length n grows?",
      "options": ["Linear in n", "Constant", "Quadratic in n", "Logarithmic in n"],
      "answer": 2,
      "explain": "Every token scores every other token, which is an n by n matrix."
    }
  ]
}
```
