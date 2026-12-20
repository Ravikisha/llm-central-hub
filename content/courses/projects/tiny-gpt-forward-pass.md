---
title: "Project: a tiny GPT forward pass"
summary: "Write a one-block GPT forward pass in numpy and test causality and valid next-token probabilities."
---

A GPT turns a list of token IDs into a probability for every possible next token, at every position. Libraries hide that in one function call. In this project you write the whole path yourself, using only numpy and random weights, so each step has a shape you can check by hand.

The model is deliberately small: a vocabulary of 8 tokens, a width of 8 numbers per token, one attention head and one block. It will not produce sensible text. It will produce the right shapes, and it will obey the rule that makes a GPT a language model, which is that a position can only see the positions before it.

## What you will build

A forward pass that takes a sequence of token IDs and returns a `(T, V)` array. Row $t$ is the distribution over the next token after seeing tokens $0$ to $t$. The model has a token embedding, a learned position embedding, one pre-norm transformer block (layer norm, causal self-attention, residual, MLP with GELU, residual), a final layer norm, a tied unembedding, and a softmax. The weights come from a seeded random generator, so every run prints the same numbers.

## The design

Data flows in one direction. Embeddings produce the starting vectors. The block adds information to them through two residual paths. The final layer norm and the tied unembedding turn each vector into eight scores, one per token, and the softmax turns the scores into probabilities.

```mermaid
flowchart TB
    A["token IDs (T)"] --> B["token embedding wte"]
    A --> C["position embedding wpe"]
    B --> D["add: x (T, D)"]
    C --> D
    D --> E["LayerNorm, causal attention"]
    E --> F["residual add"]
    F --> G["LayerNorm, MLP with GELU"]
    G --> H["residual add"]
    H --> I["final LayerNorm"]
    I --> J["logits = x times wte transposed"]
    J --> K["softmax over vocabulary"]
```

Three choices are worth knowing. The layer norm is applied before each sub-layer, which is the pre-norm arrangement, so the residual path carries the raw vectors unchanged. The attention mask sets future scores to negative infinity before the softmax, so their weights become exactly zero. The unembedding reuses the token embedding matrix, which is what "tied" means.

## Step by step

1. **Look up embeddings.** Pick row `tokens[t]` from the token table and add row `t` of the position table.
2. **Normalise.** Scale each vector to mean 0 and variance 1, then apply a learned gain and bias.
3. **Attend.** Project to queries, keys and values. Score every query against every key, scaled by $1/\sqrt{d}$. Mask the future. Take a softmax over each row, then mix the values.
4. **Add the residual.** Add the attention output back to the input vector.
5. **Run the MLP.** Normalise again, expand to four times the width, apply GELU, and project back down.
6. **Add the residual** again.
7. **Unembed.** Apply a final layer norm, multiply by the transpose of the token table, and take a softmax.

## The worked example

Take $T = 4$ tokens, width $d = 8$ and vocabulary $V = 8$. The input is `[1, 4, 2, 7]`. The table traces the shape of every intermediate value. Each row is one stage, and the numbers are the dimensions, so a shape error shows up as a mismatch in its column.

| step | operation | output shape |
| --- | --- | --- |
| 1 | token IDs | (4,) |
| 2 | `wte[tokens]` | (4, 8) |
| 3 | `wpe[:4]` | (4, 8) |
| 4 | sum of 2 and 3 | (4, 8) |
| 5 | LayerNorm 1 | (4, 8) |
| 6 | queries, keys, values (each `h @ W`) | (4, 8) each |
| 7 | scores `q @ k.T / sqrt(8)` | (4, 4) |
| 8 | mask and softmax (weights) | (4, 4), zeros above diagonal |
| 9 | weights `@ v`, then `@ Wo` | (4, 8) |
| 10 | residual add | (4, 8) |
| 11 | LayerNorm 2, then `@ W1` | (4, 32) |
| 12 | GELU, then `@ W2` | (4, 8) |
| 13 | residual add | (4, 8) |
| 14 | final LayerNorm | (4, 8) |
| 15 | logits `x @ wte.T` | (4, 8) |
| 16 | softmax over the 8 tokens | (4, 8) |

Read the last two rows to see the output. Each of the four rows has eight probabilities, and each row adds to 1. Row 0 is the distribution after seeing only token 1. Because the mask zeroes the weights above the diagonal in step 8, row 0 of the output would not change if tokens 2 to 4 were replaced. Step 8 is where the causal rule lives, so the tests check it directly.

## The code

This is the whole model, with its tests. Run it as it is. It prints the shapes, the row sums and the first row of probabilities, then runs the assertions. The last line is printed only if they all pass.

```python
import numpy as np

V, D, T_MAX = 8, 8, 8          # vocabulary size, model width, longest sequence
rng = np.random.default_rng(0)

def init(*shape):
    return rng.normal(0.0, 0.1, size=shape)

def make_params():
    return {
        "wte": init(V, D), "wpe": init(T_MAX, D),
        "Wq": init(D, D), "Wk": init(D, D), "Wv": init(D, D), "Wo": init(D, D),
        "W1": init(D, 4 * D), "b1": np.zeros(4 * D),
        "W2": init(4 * D, D), "b2": np.zeros(D),
        "ln1_g": np.ones(D), "ln1_b": np.zeros(D),
        "ln2_g": np.ones(D), "ln2_b": np.zeros(D),
        "lnf_g": np.ones(D), "lnf_b": np.zeros(D),
    }

def layer_norm(x, g, b, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return g * (x - mu) / np.sqrt(var + eps) + b

def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def causal_attention(h, p):
    T = h.shape[0]
    q, k, v = h @ p["Wq"], h @ p["Wk"], h @ p["Wv"]
    scores = q @ k.T / np.sqrt(D)
    future = np.triu(np.ones((T, T), dtype=bool), k=1)
    weights = softmax(np.where(future, -np.inf, scores))
    return (weights @ v) @ p["Wo"], weights

def block(x, p):
    attn, _ = causal_attention(layer_norm(x, p["ln1_g"], p["ln1_b"]), p)
    x = x + attn                                   # residual
    h = gelu(layer_norm(x, p["ln2_g"], p["ln2_b"]) @ p["W1"] + p["b1"])
    return x + (h @ p["W2"] + p["b2"])             # residual

def forward(tokens, p):
    T = len(tokens)
    x = p["wte"][tokens] + p["wpe"][:T]
    x = block(x, p)
    x = layer_norm(x, p["lnf_g"], p["lnf_b"])
    return softmax(x @ p["wte"].T)                 # tied unembedding

p = make_params()
tokens = [1, 4, 2, 7]
probs = forward(tokens, p)
print("probs shape:", probs.shape)
print("row sums:", np.round(probs.sum(axis=-1), 3))
print("first row:", np.round(probs[0], 3))
print("argmax per position:", probs.argmax(axis=-1).tolist())

# Tests
assert probs.shape == (4, V)
assert np.allclose(probs.sum(axis=-1), 1.0)
assert np.all(probs >= 0)
changed = forward([1, 4, 2, 5], p)                 # only the last token differs
assert np.allclose(probs[:3], changed[:3])         # causal: earlier rows unchanged
assert not np.allclose(probs[3], changed[3])       # last row does depend on it
x0 = p["wte"][tokens] + p["wpe"][:4]
_, w = causal_attention(layer_norm(x0, p["ln1_g"], p["ln1_b"]), p)
assert w.shape == (4, 4) and np.allclose(np.triu(w, 1), 0.0)
assert np.allclose(gelu(np.zeros(3)), 0.0)
assert forward([3], p).shape == (1, V)
print("all tests passed")
```

The causal test is the important one. Changing the final token must leave rows 0 to 2 exactly as they were, because those positions never look forward. If the mask were missing, that test would fail, and the model would be able to cheat during training by reading the answer.

## Extend it

1. Add a second attention head by splitting the width into two halves of 4, running attention on each, and concatenating before `Wo`.
2. Add a `generate` function that appends the argmax of the last row to the sequence and repeats for five steps.
3. Stack two blocks by making `block` take a list of parameter dictionaries and looping over it.

## Where this shows up in LLMs

Decoder-only language models such as GPT and Llama repeat this exact pre-norm block dozens of times with larger widths, multiple attention heads, and learned weights. Checking causality and probability normalization on a tiny forward pass catches the same indexing and masking bugs that break full-scale models.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What does the causal mask do in this forward pass?",
      "options": [
        "It sets future scores to negative infinity before the softmax, so their weights are zero",
        "It removes the last token from the input",
        "It normalises each row so that it sums to 1",
        "It adds the residual back after attention"
      ],
      "answer": 0,
      "explain": "Negative infinity becomes zero after the softmax, so no position can attend to a later one. Normalising rows is the softmax's own job, and the residual is a separate step."
    },
    {
      "q": "The input has T = 4 and d = 8. What is the shape of the attention weights in step 8 of the worked example?",
      "options": [
        "(4, 8)",
        "(8, 8)",
        "(4, 4)",
        "(1, 4)"
      ],
      "answer": 2,
      "explain": "Each of the four queries gets one weight per key, so the matrix is 4 by 4. The width 8 belongs to the values and projections, not the weights. The tempting (4, 8) confuses the weights with the output of step 9."
    },
    {
      "q": "The code uses tied unembedding. Which matrix produces the logits?",
      "options": [
        "A separate learned matrix of shape (8, 8)",
        "The attention output Wo",
        "The MLP matrix W1, transposed",
        "The token embedding matrix wte, transposed"
      ],
      "answer": 3,
      "explain": "Multiplying by wte transposed reuses the token table as the output layer, which is what tied means. A separate matrix would be untied, and W1 has the wrong shape for the job."
    },
    {
      "q": "Suppose you change the last input token and run the forward pass again. Which rows of the output are guaranteed to stay the same?",
      "options": [
        "Only the last row",
        "Every row except the last one",
        "None of them, because the softmax mixes every row",
        "All rows, because the weights are random"
      ],
      "answer": 1,
      "explain": "The last position is the only one that can see the changed token, so every earlier row is unchanged. The softmax works within each row, so it does not mix rows, and the random weights are fixed by the seed."
    }
  ]
}
```
