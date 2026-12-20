---
title: "Sentence-BERT"
summary: "Reimers and Gurevych (2019) turned BERT into a siamese bi-encoder so every sentence gets one reusable vector for fast similarity search."
---

Reimers and Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks" (2019). Plain BERT is strong at judging whether two sentences are similar when it reads both together, but terrible at searching a large collection. This paper modifies BERT's training setup so each sentence can be embedded once and compared with fast vector math.

## The problem

To compare two sentences with standard BERT (a cross-encoder), you concatenate them with a separator token and run the entire transformer on the pair. Every token in sentence A attends directly to every token in sentence B, which makes pairwise scoring accurate.

The cost explodes as soon as you have a collection. Searching for the most similar pair among $n$ sentences requires $n(n - 1) / 2$ full transformer forward passes. For ten thousand sentences, that is nearly fifty million forward passes. Simply averaging raw, unmodified BERT token vectors does not fix the issue either, because those raw embeddings are not trained to make cosine similarity reflect sentence meaning.

## The contribution

Sentence-BERT (SBERT) wraps BERT in a siamese network structure (two branches sharing the exact same weights) or a triplet structure (three branches sharing weights). Each sentence goes through the encoder independently, followed by a pooling layer (mean pooling over token vectors is the default) to produce one fixed-size vector.

Because the encoder is fine-tuned on labeled sentence pairs or triplets, the output space is organized so cosine similarity directly reflects semantic closeness. Once every sentence in a corpus is encoded in $n$ passes, comparing any pair is just a dot product between normalized vectors, turning hours of search into milliseconds.

## The method

Compare the two layouts from the top. In the cross-encoder, both sentences enter one transformer together. In Sentence-BERT, each sentence enters a shared-weight copy independently, gets pooled into a vector, and only meets the other sentence at the end.

```mermaid
flowchart TB
    A["sentence A"] --> BA["BERT (shared weights)"]
    B["sentence B"] --> BB["BERT (shared weights)"]
    BA --> PA["mean pooling -> u"]
    BB --> PB["mean pooling -> v"]
    PA --> CMP["cosine similarity or (u, v, |u - v|)"]
    PB --> CMP
```

During fine-tuning, the paper uses three main objectives depending on the dataset:

- **Classification objective.** For labeled pairs (such as entailment, contradiction or neutral), concatenate the two embeddings and their element-wise absolute difference, then pass through a linear layer and softmax:

$$
o = \operatorname{softmax}\!\left(W_t \cdot [u;\; v;\; |u - v|]\right)
$$

Here $u$ and $v$ are the pooled sentence vectors, $[u;\; v;\; |u - v|]$ concatenates them along the feature dimension (length $3d$), and $W_t$ is a learned classification matrix mapping $3d$ features to the number of classes.

- **Regression objective.** For pairs with continuous similarity scores, compute the cosine similarity between $u$ and $v$ and minimize mean squared error against the target score:

$$
\cos(u, v) = \frac{u \cdot v}{\|u\| \, \|v\|}
$$

Here $u \cdot v$ is the dot product and $\|u\|$, $\|v\|$ are the Euclidean norms of $u$ and $v$.

- **Triplet objective.** Given an anchor $a$, a positive match $p$ and a negative mismatch $n$, push the positive closer to the anchor than the negative by at least a margin $\epsilon$: $\max(\|a - p\| - \|a - n\| + \epsilon, 0)$.

At inference time, you drop the classification head and simply store $u$ and $v$ as reusable embeddings.

## The worked example

First, count the forward passes needed to find the single closest pair among $n = 10{,}000$ sentences:

- **Cross-encoder:** $n(n - 1) / 2 = 10{,}000 \times 9{,}999 / 2 = 49{,}995{,}000$ transformer forward passes.
- **Sentence-BERT (bi-encoder):** $n = 10{,}000$ forward passes to embed every sentence once, followed by fast pairwise cosine similarity over stored vectors.
- **Reduction factor:** $49{,}995{,}000 / 10{,}000 = 4{,}999.5$ times fewer transformer passes.

Next, trace mean pooling and cosine similarity on three tiny illustrative sentences, each with two 2D token vectors:

| Sentence | Token vectors | Mean-pooled vector | Norm |
|---|---|---|---|
| A | $[1, 0], [5, 0]$ | $u = [3, 0]$ | $3.0$ |
| B | $[2, 6], [4, 2]$ | $v = [3, 4]$ | $5.0$ |
| C | $[0, 1], [0, 5]$ | $w = [0, 3]$ | $3.0$ |

Compute the pairwise cosine similarities:

- $\cos(u, v) = (3 \cdot 3 + 0 \cdot 4) / (3 \cdot 5) = 9 / 15 = 0.6$.
- $\cos(v, w) = (3 \cdot 0 + 4 \cdot 3) / (5 \cdot 3) = 12 / 15 = 0.8$.
- $\cos(u, w) = (3 \cdot 0 + 0 \cdot 3) / (3 \cdot 3) = 0 / 9 = 0.0$.

Sentence B and Sentence C are the closest pair ($0.8$), while A and C are orthogonal ($0.0$). For the classification objective on $(u, v)$, the element-wise difference feature is $|u - v| = [|3 - 3|, |0 - 4|] = [0, 4]$.

## Try it in Python

This script checks the pair-count savings and reproduces the mean pooling, norms, cosine similarities and difference feature.

```python
import numpy as np

for n in [100, 10000]:
    pairs = n * (n - 1) // 2
    print(f"n={n}: cross-encoder={pairs}, bi-encoder={n}, ratio={pairs / n}")

A_tokens = np.array([[1.0, 0.0], [5.0, 0.0]])
B_tokens = np.array([[2.0, 6.0], [4.0, 2.0]])
C_tokens = np.array([[0.0, 1.0], [0.0, 5.0]])

u = A_tokens.mean(axis=0)
v = B_tokens.mean(axis=0)
w = C_tokens.mean(axis=0)

def cosine(x, y):
    return float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)))

print("pooled u, v, w:", u.tolist(), v.tolist(), w.tolist())
print("norms:", round(float(np.linalg.norm(u)), 3),
      round(float(np.linalg.norm(v)), 3),
      round(float(np.linalg.norm(w)), 3))
print("cos(u, v):", round(cosine(u, v), 3))
print("cos(v, w):", round(cosine(v, w), 3))
print("cos(u, w):", round(cosine(u, w), 3))
print("|u - v|:", np.abs(u - v).tolist())
```

Every output matches the hand calculation: `ratio=49.5` for `n=100`, `ratio=4999.5` for `n=10000`, cosines `0.6`, `0.8`, `0.0`, and `|u - v|: [0.0, 4.0]`.

## What to reproduce

You can verify the bi-encoder advantage on a small CPU- or laptop-GPU-friendly experiment.

1. **Pick a small pretrained encoder.** Use a compact transformer encoder as the shared backbone for two identical branches.
2. **Add mean pooling.** Average token embeddings while masking out padding tokens so short sentences are not diluted by pad vectors.
3. **Train with cosine regression.** Fine-tune on a small labeled sentence-similarity dataset using mean squared error against normalized gold scores.
4. **Compare against raw pooling and timing.** Measure rank correlation of cosine scores before and after fine-tuning, and time encoding $n$ sentences once versus scoring all pairs together.

## Where the paper stops

Because sentences A and B never attend to each other inside the transformer, a bi-encoder cannot model fine-grained token-to-token interactions the way a cross-encoder can. That trade-off shows up on subtle negation, wordplay or complex entailment.

A single fixed-size vector also compresses an entire paragraph or long document into the same number of dimensions as a short phrase, which can blur distinct facts inside long texts.

### Where this shows up in LLMs

Dense retrieval in RAG pipelines uses this exact bi-encoder pattern: documents are embedded once offline and stored in a vector index, and user queries are embedded on the fly for fast nearest-neighbor lookup. Because bi-encoders trade some accuracy for speed, production pipelines often pair them with a cross-encoder reranker over the top retrieved candidates.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why is a plain BERT cross-encoder slow for finding the most similar pair in a large collection of sentences?",
      "options": [
        "BERT cannot run on GPUs",
        "It must run a full forward pass for every pair, which grows quadratically as n(n - 1) / 2",
        "It uses cosine similarity instead of dot products",
        "It produces vectors that are too small"
      ],
      "answer": 1,
      "explain": "Because both sentences enter the encoder together, you cannot reuse a sentence's representation across pairs, leading to quadratic forward passes."
    },
    {
      "q": "Using the worked example vectors u = [3, 0], v = [3, 4] and w = [0, 3], which pair has the highest cosine similarity?",
      "options": [
        "A and B (0.6)",
        "A and C (0.0)",
        "B and C (0.8)",
        "All three pairs tie"
      ],
      "answer": 2,
      "explain": "cos(v, w) = 12 / (5 * 3) = 0.8, which beats cos(u, v) = 0.6 and cos(u, w) = 0.0."
    },
    {
      "q": "What does 'siamese network' mean in Sentence-BERT?",
      "options": [
        "Two encoder copies that share the exact same weights and process each sentence separately",
        "Two different model families trained on different languages",
        "A decoder connected to a convolutional image encoder",
        "Splitting a single sentence across two GPUs"
      ],
      "answer": 0,
      "explain": "Both sentences go through identical copies of the same encoder weights, producing comparable vectors in one shared embedding space."
    },
    {
      "q": "Why do RAG systems often put a cross-encoder reranker after a bi-encoder retriever?",
      "options": [
        "Bi-encoders cannot index more than 100 documents",
        "Cross-encoders do not require tokenizers",
        "Rerankers remove the need to embed documents",
        "Cross-encoders allow token-by-token attention across query and candidate, recovering accuracy lost by separate encoding"
      ],
      "answer": 3,
      "explain": "A bi-encoder narrows millions of passages down quickly, and a cross-encoder spends its quadratic attention budget only on a small shortlist."
    }
  ]
}
```
