---
title: "Encoder, decoder, encoder-decoder"
summary: "The same transformer blocks can be arranged three ways, and the arrangement, set mostly by which tokens each position may see, decides what a model is good at."
---

The same transformer block can be assembled in three ways. The choice depends on whether the model should read text, write text, or turn one text into another. The arrangement also decides what each token is allowed to see, and that single rule explains most of the differences between the families. Knowing which family a model belongs to tells you what it is built for before you run it.

Start at the top of the diagram. All three families are built from the same blocks, and they split by what each one is trained to produce.

```mermaid
flowchart TB
    S["Transformer blocks"] --> EO["Encoder-only: every token sees every token"]
    S --> DO["Decoder-only: each token sees only earlier tokens"]
    S --> ED["Encoder-decoder: read one sequence, write another"]
    EO --> EOU["Understanding: classify, tag, embed"]
    DO --> DOU["Generation: continue a text one token at a time"]
    ED --> EDU["Transformation: source text to target text"]
```

## The three families

**Encoder-only.** Every token attends to every other token in both directions. The model reads the whole input at once and produces a vector for each token. These vectors suit tasks where the answer depends on the full context: sentiment, tagging names and places, or producing a sentence embedding for search. BERT-style models are the standard example. They are often trained by hiding some tokens and predicting them from the rest.

**Decoder-only.** Each token may attend only to itself and to tokens before it. This is called causal attention. The model is trained to predict the next token, and it generates text by repeating that step, feeding each new token back in. GPT-style models are the standard example, and many current chat models use this family.

**Encoder-decoder.** An encoder reads the source sequence with full attention. A decoder writes the target sequence one token at a time, and it has two attention steps: causal attention over the target so far, and cross-attention that looks at the encoder's outputs. Translation and summarisation fit this shape well. T5-style models are the standard example, and they frame many tasks as text in, text out.

## The worked example: which tokens may see which

The four-token input "I love this film" makes the difference concrete. Positions are numbered 0 to 3. In the attention matrix, row $i$ is the query token and column $j$ is the key token. A 1 means token $i$ may attend to token $j$.

The encoder allows every entry:

$$
M_{\text{enc}} = \begin{bmatrix} 1 & 1 & 1 & 1 \\ 1 & 1 & 1 & 1 \\ 1 & 1 & 1 & 1 \\ 1 & 1 & 1 & 1 \end{bmatrix}
$$

The decoder allows only the entries on and below the diagonal:

$$
M_{\text{dec}} = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 1 & 1 & 0 & 0 \\ 1 & 1 & 1 & 0 \\ 1 & 1 & 1 & 1 \end{bmatrix}
$$

The masked entries are set to minus infinity before the softmax, so they get weight zero, and each row still sums to one over the tokens it may see. Take the token "love" at position 1. Its row allows positions 0 and 1 only. Suppose its raw scores are $1.0$ for "I", $0.0$ for "love", and $0.5$ and $0.2$ for the two blocked tokens. After masking, the two blocked scores vanish. The weights become $e^{1.0} / (e^{1.0} + e^{0.0}) = 0.731$ for "I" and $1 / (e^{1.0} + 1) = 0.269$ for "love".

Cross-attention has a different shape. If the decoder has produced 2 target tokens and the encoder read 4 source tokens, the score matrix is $2 \times 4$. Rows are target tokens, columns are source tokens, and the scores are the usual query-key products.

The code below prints both masks, reproduces the masked weights, and checks the cross-attention shape.

```python
import numpy as np

def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)

n = 4
encoder_mask = np.ones((n, n), dtype=int)
decoder_mask = np.tril(np.ones((n, n), dtype=int))
print("encoder mask (1 = may attend):")
print(encoder_mask)
print("decoder mask (1 = may attend):")
print(decoder_mask)

# Raw scores for the token "love" (row 1) over the four positions
scores = np.array([1.0, 0.0, 0.5, 0.2])
masked = np.where(decoder_mask[1] == 1, scores, -np.inf)
print("masked scores:", masked)
print("weights:", softmax(masked).round(3))

# Cross-attention: 2 target tokens (queries) against 4 source tokens (keys)
target_queries = np.ones((2, 3))
source_keys = np.ones((4, 3))
print("cross-attention score shape:", (target_queries @ source_keys.T).shape)
```

## Why the family matters

A decoder-only model cannot see the future, so it is trained on a task it can always do: predict what comes next. An encoder-only model can see the whole input, which makes its vectors richer for understanding but unsuited to writing one token at a time. An encoder-decoder model keeps the two jobs apart, which fits tasks where input and output are different texts. Many newer systems are decoder-only, partly because one training objective covers many tasks.

## Where this shows up in LLMs

When a chat model writes an answer, it is running a decoder-only stack, generating one token and then reading its own output. When a search system ranks documents, it often uses an encoder-only model to turn each text into a vector. Translation services have long used encoder-decoder designs. The mask is the difference, and the rest of the block stays the same.

```quiz
{
  "questions": [
    {
      "q": "Which family is the most natural choice for labelling the sentiment of a sentence?",
      "options": [
        "Decoder-only, because it generates text",
        "Encoder-only, because every token sees the whole sentence",
        "Encoder-decoder with no encoder",
        "None, because transformers cannot classify"
      ],
      "answer": 1,
      "explain": "A label depends on the whole sentence, and encoder-only models give every token full two-way context. Decoder-only models could classify, but they are built around predicting the next token."
    },
    {
      "q": "In the decoder mask above, which tokens may the token at position 1 (love) attend to?",
      "options": [
        "All four tokens",
        "Only itself",
        "Tokens 0 and 1",
        "Tokens 1 to 3"
      ],
      "answer": 2,
      "explain": "The second row of the decoder mask is 1 1 0 0, so position 1 sees positions 0 and 1. It cannot see later tokens, which is what makes next-token prediction possible."
    },
    {
      "q": "In the worked example, what are the attention weights over I and love for the token love?",
      "options": [
        "0.5 and 0.5",
        "0.269 and 0.731",
        "1.0 and 0.0",
        "0.731 and 0.269"
      ],
      "answer": 3,
      "explain": "The raw scores for I and love are 1.0 and 0.0, so the weights are e to the 1.0 over the sum, 0.731, and 1 over the sum, 0.269. The tempting 0.269 and 0.731 swaps the two scores."
    },
    {
      "q": "A decoder has produced 2 target tokens and the encoder read 4 source tokens. What is the shape of the cross-attention score matrix?",
      "options": [
        "2 x 4",
        "4 x 4",
        "2 x 2",
        "4 x 2"
      ],
      "answer": 0,
      "explain": "Rows are the target queries, of which there are 2, and columns are the source keys, of which there are 4. So the matrix is 2 x 4."
    }
  ]
}
```
