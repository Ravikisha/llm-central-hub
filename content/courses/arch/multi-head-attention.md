---
title: "Multi-head attention"
summary: "Run several attention heads side by side, each with its own projections, so the model can follow several kinds of relation at once."
---

One attention pattern can only express one kind of relationship at a time. In "the cat sat on the mat", a verb may need its subject while a word may need its neighbour. A single weighted average has to compromise between those needs. Multi-head attention runs several attention computations in parallel, each with its own projection matrices, and then combines their results.

Read the diagram from top to bottom. The same input enters every head, and each head has its own $W_Q$, $W_K$ and $W_V$. The heads run side by side, and their outputs are joined at the bottom.

```mermaid
flowchart TB
    X["Token vectors X (n x d_model)"] --> H1["Head 1: its own W_Q, W_K, W_V"]
    X --> H2["Head 2: its own W_Q, W_K, W_V"]
    H1 --> O1["Head 1 output (n x d_head)"]
    H2 --> O2["Head 2 output (n x d_head)"]
    O1 --> C["Concatenate (n x h d_head)"]
    O2 --> C
    C --> WO["Output projection W_O"]
    WO --> Y["Output (n x d_model)"]
```

## Several views of the same tokens

A head is one attention computation with its own projections. Every head reads the same token vectors, but each head looks at them through different matrices, so each one can score relations in a different way. One head might learn to pair verbs with their subjects, and another might learn to link words to close neighbours. Nobody assigns these roles. Training finds them, and researchers have found some heads with recognisable patterns, though many heads are harder to interpret.

The model width $d_{\text{model}}$ is split across $h$ heads, so each head works in $d_{\text{head}} = d_{\text{model}} / h$ dimensions. Several narrow heads cost about the same as one wide head, but they can represent several patterns.

## Shapes of the tensors

Keep track of shapes and the rest is bookkeeping. Here $n$ is the number of tokens.

| Tensor | Shape | Meaning |
| --- | --- | --- |
| $X$ | $n \times d_{\text{model}}$ | token vectors going in |
| $Q_i$, $K_i$ | $n \times d_{\text{head}}$ | queries and keys for head $i$ |
| $V_i$ | $n \times d_{\text{head}}$ | values for head $i$ |
| head $i$ output | $n \times d_{\text{head}}$ | what head $i$ returns |
| concatenated heads | $n \times (h \cdot d_{\text{head}})$ | heads placed side by side |
| $W_O$ | $(h \cdot d_{\text{head}}) \times d_{\text{model}}$ | mixes the heads together |
| output | $n \times d_{\text{model}}$ | same shape as the input |

$$
\operatorname{MultiHead}(X) = \operatorname{Concat}(\text{head}_1, \dots, \text{head}_h)\, W_O
$$

$$
\text{head}_i = \operatorname{Attention}(X W_i^{Q},\; X W_i^{K},\; X W_i^{V})
$$

$X$ is the matrix of token vectors. $W_i^{Q}$, $W_i^{K}$ and $W_i^{V}$ are the projection matrices of head $i$. $\operatorname{Concat}$ joins the head outputs along the feature axis, and $W_O$ is a learned matrix that mixes them back to the model width.

## The worked example

Three tokens, $n = 3$, with $d_{\text{model}} = 4$ and $h = 2$ heads, so $d_{\text{head}} = 2$. The input rows are:

- "the": $[1, 0, 1, 0]$
- "cat": $[0, 1, 0, 1]$
- "sat": $[1, 1, 0, 0]$

The projections are chosen to pick out coordinates, so every number can be checked by hand. Head 1 uses the first two coordinates for queries and keys, and the last two for values. Head 2 does the reverse: queries from the last two coordinates, keys and values from the first two.

**Head 1.** Queries and keys are $[1,0]$, $[0,1]$, $[1,1]$. Values are $[1,0]$, $[0,1]$, $[0,0]$.
For "the", the raw scores against all three keys are $1, 0, 1$. Dividing by $\sqrt{2} \approx 1.414$ gives $0.707, 0, 0.707$. The softmax turns these into weights $0.401, 0.198, 0.401$, which sum to one. The output is $0.401 \cdot [1,0] + 0.198 \cdot [0,1] + 0.401 \cdot [0,0] = [0.401, 0.198]$.
For "sat", the query is $[1,1]$, so the scores are $1, 1, 2$ before scaling. The weights are $0.248, 0.248, 0.503$, and the output is $[0.248, 0.248]$.

**Head 2.** Queries are $[1,0]$, $[0,1]$, $[0,0]$. Keys and values are $[1,0]$, $[0,1]$, $[1,1]$.
For "the", the weights are again $0.401, 0.198, 0.401$, so the output is $0.401 \cdot [1,0] + 0.198 \cdot [0,1] + 0.401 \cdot [1,1] = [0.802, 0.599]$.
For "sat", the query is $[0,0]$. Every score is zero, so every token gets weight $1/3$. The output is the average of the values, $[0.667, 0.667]$.

Joining the two heads gives one row per token:

| token | head 1 | head 2 | concatenated |
| --- | --- | --- | --- |
| the | $[0.401, 0.198]$ | $[0.802, 0.599]$ | $[0.401, 0.198, 0.802, 0.599]$ |
| cat | $[0.198, 0.401]$ | $[0.599, 0.802]$ | $[0.198, 0.401, 0.599, 0.802]$ |
| sat | $[0.248, 0.248]$ | $[0.667, 0.667]$ | $[0.248, 0.248, 0.667, 0.667]$ |

The code below reproduces these numbers. It sets $W_O$ to the identity so the concatenation is the output. In a trained model $W_O$ is learned and does real mixing.

```python
import numpy as np

def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)

tokens = ["the", "cat", "sat"]
X = np.array([[1, 0, 1, 0],
              [0, 1, 0, 1],
              [1, 1, 0, 0]], dtype=float)      # n = 3, d_model = 4

# One projection matrix per head (each 4 x 2)
W_Q = [np.array([[1, 0], [0, 1], [0, 0], [0, 0]], dtype=float),
       np.array([[0, 0], [0, 0], [1, 0], [0, 1]], dtype=float)]
W_K = [np.array([[1, 0], [0, 1], [0, 0], [0, 0]], dtype=float),
       np.array([[1, 0], [0, 1], [0, 0], [0, 0]], dtype=float)]
W_V = [np.array([[0, 0], [0, 0], [1, 0], [0, 1]], dtype=float),
       np.array([[1, 0], [0, 1], [0, 0], [0, 0]], dtype=float)]

heads = []
for h in range(2):
    Q, K, V = X @ W_Q[h], X @ W_K[h], X @ W_V[h]
    weights = softmax(Q @ K.T / np.sqrt(Q.shape[-1]))
    print(f"head {h + 1} attention weights:")
    for t, row in zip(tokens, weights):
        print(f"  {t:>4}: " + "  ".join(f"{w:.3f}" for w in row))
    heads.append(weights @ V)

concat = np.concatenate(heads, axis=-1)        # n x (h * d_head) = 3 x 4
W_O = np.eye(4)                                 # identity, so the numbers stay readable
print("concatenated heads:")
print((concat @ W_O).round(3))
print("output shape:", (concat @ W_O).shape)
```

Notice that the rows of each weight matrix still sum to one. Each head is an ordinary attention layer, and the only new step is the join at the end.

## Where this shows up in LLMs

Almost every transformer language model uses multi-head attention in each of its layers. Some newer designs change how keys and values are shared between heads to save memory during generation, but the idea of several parallel views stays the same.

```quiz
{
  "questions": [
    {
      "q": "Why does each head have its own projection matrices?",
      "options": [
        "So that each head can score relations in a different way",
        "So that the output is smaller than the input",
        "Because the softmax cannot run without them",
        "To reduce the number of tokens"
      ],
      "answer": 0,
      "explain": "Different projections let each head compare tokens along different features. Shrinking the output is not the purpose, and the softmax needs only scores, not learned matrices."
    },
    {
      "q": "In the worked example, what is the output of head 2 for the token sat?",
      "options": [
        "[1, 1]",
        "[0.667, 0.667]",
        "[0.802, 0.599]",
        "[0, 0]"
      ],
      "answer": 1,
      "explain": "The query of sat is zero, so every score is zero, every token gets weight one third, and the output is the average of the values. [1, 1] is only the value of sat by itself, which the zero query does not select."
    },
    {
      "q": "A model has n = 10 tokens, d_model = 64 and h = 8 heads. What is the shape of one head's output?",
      "options": [
        "10 x 64",
        "8 x 8",
        "10 x 8",
        "64 x 8"
      ],
      "answer": 2,
      "explain": "Each head works in d_head = 64 / 8 = 8 dimensions for each of the 10 tokens, so the output is 10 x 8. The concatenation of all eight heads is 10 x 64."
    },
    {
      "q": "What does the output projection W_O do?",
      "options": [
        "It computes the softmax over the heads",
        "It adds position information to each head",
        "It removes the heads that scored lowest",
        "It mixes the concatenated heads back to the model width"
      ],
      "answer": 3,
      "explain": "After concatenation the width is h times d_head, and W_O maps it back to d_model with learned weights. The other options describe steps that do not happen in this layer."
    }
  ]
}
```
