---
title: "Induction heads and circuits"
summary: "Two attention heads across consecutive layers cooperate to copy repeated patterns in context, forming a minimal transformer circuit for in-context learning."
---

If a prompt starts with "Mr. Dursley" and later contains "Mr.", a trained language model predicts "Dursley" even if it has never seen that name before. This pattern completion, `[A][B] ... [A] -> [B]`, does not live inside a single neuron or even a single layer. It is built by a two-head **circuit** whose halves communicate through the residual stream.

Read the diagram from left to right. A **previous-token head** in layer 0 shifts each token's identity forward by one position into a spare subspace of the residual stream. In layer 1, an **induction head** queries with the current token, finds the earlier position whose copied previous token matches, and copies that position's current token to the output.

```mermaid
flowchart LR
    T0["Input tokens: A, B, C, A"] --> L0["Layer 0: previous-token head"]
    L0 --> S0["Pos 0: A | none"]
    L0 --> S1["Pos 1: B | prev=A"]
    L0 --> S2["Pos 2: C | prev=B"]
    L0 --> S3["Pos 3: A | prev=C"]
    S3 --> Q["Layer 1 Q: current=A"]
    S1 --> K1["Layer 1 K: prev=A (match)"]
    S2 --> K2["Layer 1 K: prev=B"]
    Q --> ATT["Attention weights"]
    K1 --> ATT
    K2 --> ATT
    ATT --> OV["Layer 1 OV copies B"]
    OV --> OUT["Next-token logit boost: B"]
```

## The idea

Transformer layers read from and write to a shared vector per position called the **residual stream**. Elhage et al. ("A Mathematical Framework for Transformer Circuits", 2021) showed that each attention head splits cleanly into two independent linear jobs:

- The **QK circuit** decides *where* to look by scoring query vectors against key vectors.
- The **OV circuit** decides *what* to move by transforming the attended position's value vector and writing it back to the residual stream.

Two heads **compose** when a later head reads what an earlier head wrote. In **K-composition**, the later head's key matrix reads a subspace written by an earlier head. That is exactly how the induction circuit works:

1. Layer 0 holds a **previous-token head**. Position $j$ attends to position $j - 1$ and copies token $j - 1$ into a dedicated key subspace of position $j$'s residual vector.
2. Layer 1 holds an **induction head**. At the second occurrence of token `A`, its query looks for `A` in that previous-token subspace. The position holding `B` matches because its copied previous token is `A`.
3. The induction head's OV circuit then reads the current token at that matched position, which is `B`, and boosts the output logit for `B`.

Olsson et al. ("In-context Learning and Induction Heads", 2022) showed that induction heads emerge sharply during training alongside a sudden drop in loss on repeated sequences, suggesting they are a core driver of in-context learning.

## The formula

Using row vectors $\mathbf{x}_i \in \mathbb{R}^d$ for token position $i$ inside a residual matrix $X \in \mathbb{R}^{n \times d}$, a single attention head writes:

$$
s_{ij} = \beta \, (\mathbf{x}_i W_Q)(\mathbf{x}_j W_K)^\top = \beta \, \mathbf{x}_i W_{QK} \mathbf{x}_j^\top
$$

$$
a_{ij} = \operatorname{softmax}_j(s_{ij}), \qquad \Delta \mathbf{x}_i = \sum_{j \le i} a_{ij} \, (\mathbf{x}_j W_{OV})
$$

Here $W_Q$ and $W_K$ project into the query and key space, $W_{QK} = W_Q W_K^\top$ is the combined QK matrix, $W_{OV} = W_V W_O$ is the combined OV matrix (combining value and output projections), $\beta$ is a score scale (such as $1/\sqrt{d_k}$ or a sharper inverse temperature), $a_{ij}$ is the causal attention weight from position $i$ to earlier or current position $j$, and $\Delta \mathbf{x}_i$ is the vector added to the residual stream.

## The worked example

The numbers below are illustrative. Take a four-token vocabulary $\{A, B, C, D\}$ and the input sequence `[A, B, C, A]` at positions 0, 1, 2, 3. Give the residual stream $d = 8$ slots: slots 0 to 3 store the current token (one-hot), and slots 4 to 7 store the previous token (initially all zero).

After layer 0's previous-token head runs, position 0 stays zero in the previous-token slots, while positions 1, 2 and 3 carry the token before them:

| Position | Current token (slots 0..3) | Previous token (slots 4..7) |
|---|---|---|
| 0 | A: `(1, 0, 0, 0)` | none: `(0, 0, 0, 0)` |
| 1 | B: `(0, 1, 0, 0)` | A: `(1, 0, 0, 0)` |
| 2 | C: `(0, 0, 1, 0)` | B: `(0, 1, 0, 0)` |
| 3 | A: `(1, 0, 0, 0)` | C: `(0, 0, 1, 0)` |

Now run layer 1's induction head with score scale $\beta = 4$. $W_{Q1}$ reads slots 0..3, so the query at position 3 is `(1, 0, 0, 0)` (token `A`). $W_{K1}$ reads slots 4..7, giving keys `(0, 0, 0, 0)`, `(1, 0, 0, 0)`, `(0, 1, 0, 0)` and `(0, 0, 1, 0)` at positions 0 to 3.

1. **Raw QK scores at position 3:** `(0, 1, 0, 0)`. Only position 1 matches.
2. **Scaled scores ($\beta = 4$):** `(0, 4, 0, 0)`.
3. **Softmax weights:** $e^4 \approx 54.598$, and $e^4 + 3 e^0 \approx 57.598$. Position 1 gets weight $54.598 / 57.598 = 0.948$, and positions 0, 2 and 3 each get $1 / 57.598 = 0.017$.
4. **OV copy to logits:** $W_{OV1}$ copies slots 0..3 directly to the vocabulary logits. Position 3 receives the weighted average of the current tokens:
   - `A`: $0.017 + 0.017 = 0.035$ (computed with unrounded weights)
   - `B`: $0.948$
   - `C`: $0.017$
   - `D`: $0.000$
5. **Predicted distribution ($\beta = 4$):** softmax over those logits gives `B` probability $0.932$, while `A`, `C` and `D` sit at $0.024$, $0.023$ and $0.021$.

If we ablate layer 0 (leaving slots 4..7 empty), every raw score at position 3 is `0`. Attention flattens to `(0.25, 0.25, 0.25, 0.25)`, and the logit boost becomes `A: 0.5, B: 0.25, C: 0.25, D: 0.0`, copying the most frequent token `A` instead of `B`.

## Code

This script builds the exact two-layer circuit, runs the causal forward pass, and checks the effect of ablating layer 0.

```python
import numpy as np

vocab = ["A", "B", "C", "D"]
seq = [0, 1, 2, 0]  # A, B, C, A
n, d_tok, d = len(seq), 4, 8
beta = 4.0

def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

X0 = np.zeros((n, d))
for i, tok in enumerate(seq):
    X0[i, tok] = 1.0

# Layer 0: previous-token head copies slots 0..3 from (i - 1) to slots 4..7
prev_attn = np.zeros((n, n))
for i in range(1, n):
    prev_attn[i, i - 1] = 1.0
W_V0 = np.zeros((d, d_tok)); W_V0[0:4, 0:4] = np.eye(4)
W_O0 = np.zeros((d_tok, d)); W_O0[0:4, 4:8] = np.eye(4)
X1 = X0 + prev_attn @ (X0 @ (W_V0 @ W_O0))

# Layer 1: induction head queries current token, keys on previous token
W_Q1 = np.zeros((d, d_tok)); W_Q1[0:4, 0:4] = np.eye(4)
W_K1 = np.zeros((d, d_tok)); W_K1[4:8, 0:4] = np.eye(4)
W_OV1 = np.zeros((d, d_tok)); W_OV1[0:4, 0:4] = np.eye(4)

raw_scores = (X1 @ W_Q1) @ (X1 @ W_K1).T
future = np.triu(np.ones((n, n), dtype=bool), k=1)
A1 = softmax(np.where(future, -np.inf, raw_scores * beta))
logits = (A1 @ X1) @ W_OV1
probs = softmax(logits[3:4] * beta)[0]

print("raw scores row 3:", raw_scores[3].astype(int))
print("layer 1 attn row 3:", np.round(A1[3], 3))
print("logit boost:", {k: round(float(v), 3) for k, v in zip(vocab, logits[3])})
print("probs:", {k: round(float(v), 3) for k, v in zip(vocab, probs)})

# Ablate layer 0: pass X0 directly to layer 1 keys
raw_abl = (X1 @ W_Q1) @ (X0 @ W_K1).T
A1_abl = softmax(np.where(future, -np.inf, raw_abl * beta))
logits_abl = (A1_abl @ X0) @ W_OV1
print("ablated attn row 3:", np.round(A1_abl[3], 3))
print("ablated logits:", {k: round(float(v), 3) for k, v in zip(vocab, logits_abl[3])})
```

## Where this shows up in LLMs

Real language models contain families of induction heads spread across early and middle layers, including "fuzzy" versions that copy semantically related tokens rather than exact matches. Because they only require the repeated pattern to appear in the prompt, they let a frozen model adapt to new names, formatting templates and translation examples purely from context. When researchers run mechanistic interpretability ablations, checking whether an induction circuit is intact is often the first test of a model's copying behaviour.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the induction circuit, what is the job of the layer 0 previous-token head?",
      "options": [
        "Predict the final vocabulary probabilities directly",
        "Copy the previous token's identity into the current position's residual stream",
        "Delete duplicate tokens from the sequence",
        "Normalise the final logit vector"
      ],
      "answer": 1,
      "explain": "Layer 0 attaches the preceding token's information to each position so that layer 1's keys can match against what came *before* a candidate token."
    },
    {
      "q": "Which type of composition links the previous-token head to the induction head?",
      "options": [
        "Weight tying across vocabulary matrices",
        "Layer-norm rescaling",
        "Value-free masking",
        "K-composition, because layer 1's keys read what layer 0 wrote"
      ],
      "answer": 3,
      "explain": "The induction head reads the current token as its query and the layer-0 previous-token output as its key, which is K-composition."
    },
    {
      "q": "In the worked example on [A, B, C, A], which position receives the 0.948 attention weight from position 3?",
      "options": [
        "Position 1 (token B), because its previous-token slot stores A",
        "Position 0 (token A), because it is the first occurrence of A",
        "Position 2 (token C), because it is adjacent to position 3",
        "Position 3 (token A), because it attends to itself"
      ],
      "answer": 0,
      "explain": "Position 3 queries for A inside the previous-token slots. Only position 1 holds prev=A, so the head attends there and copies B."
    },
    {
      "q": "What happens in the worked example when layer 0 is ablated?",
      "options": [
        "Token B gets probability 1.0",
        "The softmax produces NaN values",
        "Attention flattens to 0.25 per position and token A gets the highest logit boost (0.5)",
        "Only position 2 receives attention"
      ],
      "answer": 2,
      "explain": "Without layer 0, every key slot is zero, so all four scores tie at 0. Uniform averaging over [A, B, C, A] boosts A twice (0.5) and B and C once each (0.25)."
    }
  ]
}
```
