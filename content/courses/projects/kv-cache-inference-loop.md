---
title: "Project: an inference loop with a KV cache"
summary: "Generate tokens with and without a KV cache, prove both give identical outputs, and count how much attention work the cache saves."
---

A language model writes one token at a time, and each new token looks back at everything before it. The naive way to do that is to redo all the attention work for the whole prefix at every step. The KV cache avoids the repeated work by storing the keys and values of earlier tokens. In this project you build a tiny model, run greedy decoding both ways, and check that the cache changes the cost but not the answer.

## What you will build

A single-layer, single-head attention model with seeded random weights. It will generate 16 tokens greedily (always picking the highest-scoring next token) in two ways:

- **Recompute.** At every step, rebuild the keys and values for the whole prefix and run attention over all of them.
- **Cached.** At every step, compute the key and value for the one new token, append them to a cache, and attend over the cache.

The tests check that both versions produce the same tokens and the same logits, and they count the score computations each version performs.

## The design

```mermaid
flowchart LR
    T["newest token"] --> X["embed plus position"]
    X --> QKV["q, k, v for this token"]
    QKV --> C["append k and v to cache"]
    C --> S["scores: q against every cached k"]
    S --> A["softmax, then weighted sum of cached v"]
    A --> L["logits and argmax"]
    L -.->|"next step"| T
```

The loop is the same in both versions. What differs is where the keys and values come from: the recompute path builds them again for every prefix token, while the cached path reads them from the cache and adds one row.

## Step by step

1. Define the model. An embedding table maps each token id to a vector, and a position table adds where the token sits. Three weight matrices make the query, key and value. A final matrix turns the hidden vector into 20 logits, one per token.
2. Write the recompute path. Stack the embeddings of the whole prefix, compute all queries, keys and values, and fill a causal mask so each position sees only itself and earlier tokens. Count the valid scores, which is $n(n+1)/2$ for a prefix of length $n$.
3. Write the cached path. Compute only the newest key and value, append them to the cache, and score the newest query against every cached key. Count one score per cached key.
4. Pick the next token with `argmax` in both paths, append it, and repeat.
5. Compare. The tokens must match exactly, the logits must match with `np.allclose`, and the score counts must differ as the formulas predict.

## The worked example

Use the one-token prompt `[5]`. Track what the cache holds after each of the first three steps.

- **Step 1.** The prefix has one token, so the cache has one key and one value. Shapes: K is $(1, 16)$ and V is $(1, 16)$. The newest query scores one key, and the recompute path also scores one pair, so both count 1.
- **Step 2.** The model has produced token 19. The cache appends the key and value for token 19, so K and V are $(2, 16)$. The cached path scores 2 keys. The recompute path builds a $2 \times 2$ score grid and keeps 3 valid entries, because the causal mask removes the upper-right corner.
- **Step 3.** Token 7 is appended. K and V become $(3, 16)$. The cached path scores 3 keys, and the recompute path keeps 6 valid entries.

The cache grows by exactly one row per step, and the recompute cost grows with the square of the length. After 16 steps the totals are $\sum_{n=1}^{16} n(n+1)/2 = 816$ for recompute and $\sum_{n=1}^{16} n = 136$ for the cache. The cache does six times less score work here, and the gap widens as the answer gets longer. The generated tokens are 19, 7, 15, 19, and so on, and both paths produce that same sequence.

## The code

The code below is the complete project. It builds the model, runs both loops, prints the cache shapes for the first three steps and the score totals, and then runs the tests.

```python
import numpy as np

VOCAB, D, MAX_LEN, N_NEW = 20, 16, 32, 16
rng = np.random.default_rng(0)
E = rng.normal(0, 0.5, (VOCAB, D))             # token embedding table
P = rng.normal(0, 0.1, (MAX_LEN, D))           # position embedding table
Wq, Wk, Wv, Wo = (rng.normal(0, D ** -0.5, (D, D)) for _ in range(4))
Wu = rng.normal(0, D ** -0.5, (D, VOCAB))      # hidden vector -> logits

def embed(tok, pos):
    return E[tok] + P[pos]

def softmax(s):
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def generate_recompute(prompt, n_new):
    # No cache: every step rebuilds keys and values for the whole prefix.
    toks, logits_all, scores = list(prompt), [], 0
    for _ in range(n_new):
        n = len(toks)
        X = np.stack([embed(t, i) for i, t in enumerate(toks)])
        Q, K, V = X @ Wq, X @ Wk, X @ Wv
        S = Q @ K.T / np.sqrt(D)
        S[np.triu(np.ones((n, n), dtype=bool), 1)] = -np.inf   # causal mask
        scores += n * (n + 1) // 2                              # valid scores only
        H = X + (softmax(S) @ V) @ Wo
        logits = H[-1] @ Wu
        logits_all.append(logits)
        toks.append(int(np.argmax(logits)))
    return toks, logits_all, scores

def generate_cached(prompt, n_new):
    # KV cache: each step computes one key and one value and appends them.
    Kc, Vc = np.empty((0, D)), np.empty((0, D))
    toks, logits_all, scores, shapes = list(prompt), [], 0, []
    for _ in range(n_new):
        x = embed(toks[-1], len(toks) - 1)
        Kc = np.vstack([Kc, x @ Wk])
        Vc = np.vstack([Vc, x @ Wv])
        s = Kc @ (x @ Wq) / np.sqrt(D)
        scores += len(s)
        h = x + (softmax(s) @ Vc) @ Wo
        logits = h @ Wu
        logits_all.append(logits)
        shapes.append((Kc.shape, Vc.shape))
        toks.append(int(np.argmax(logits)))
    return toks, logits_all, scores, shapes

prompt = [5]
toks_r, logits_r, n_r = generate_recompute(prompt, N_NEW)
toks_c, logits_c, n_c, shapes = generate_cached(prompt, N_NEW)

for step, (k, v) in enumerate(shapes[:3], 1):
    print(f"step {step}: K {k}, V {v}")
print("tokens:", toks_c)
print("score computations, recompute:", n_r)
print("score computations, cached:", n_c)

assert toks_r == toks_c
for a, b in zip(logits_r, logits_c):
    assert np.allclose(a, b)
assert len(toks_c) == len(prompt) + N_NEW
assert n_r == 816 and n_c == 136
assert shapes[-1][0] == (N_NEW, D)
print("all tests passed")
```

Running it prints the shapes for steps 1 to 3, the token sequence, the two score totals (816 and 136), and `all tests passed`.

## Extend it

1. Add a second layer and check that the cache must then be kept per layer, which multiplies the memory per token.
2. Replace greedy argmax with sampling at a fixed temperature, seeded so the two paths still match.
3. Count the key and value projections as well as the scores, and show how the recompute path's cost grows with the prompt length.

## Where this shows up in LLMs

Every autoregressive LLM serving engine stores past keys and values per layer in a KV cache so each new token only projects itself and attends over the cached history. That turns decoding work per step from repeating the full prompt into appending one slice, making GPU memory the primary limit on batch size and context length.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why can the cached path compute only one new key and value per step?",
      "options": [
        "The model ignores earlier tokens after the first step",
        "The position table is recomputed instead",
        "The keys and values of earlier tokens do not change, so the cache already holds them",
        "The logits are stored instead of the keys"
      ],
      "answer": 2,
      "explain": "An earlier token's key and value depend only on that token and its position, so they stay the same. The model still attends to every earlier token, which is why the cache is needed at all."
    },
    {
      "q": "After step 2 of the worked example, how many valid scores has the recompute path counted in that step, and how many has the cached path counted?",
      "options": [
        "2 and 2",
        "3 and 2",
        "4 and 3",
        "6 and 3"
      ],
      "answer": 1,
      "explain": "With two tokens the causal mask keeps three valid entries, so the recompute path counts 3. The cached path scores the new query against two cached keys, so it counts 2. The tempting 4 ignores the mask."
    },
    {
      "q": "A student deletes the cache and makes the cached path recompute everything. What happens to the test results?",
      "options": [
        "The tokens differ, because the logits would be stale",
        "The assert on the token list fails for every prompt",
        "The printed shapes become (16, 16) at step 1",
        "The tokens stay the same, but the cached path's score count rises to 816"
      ],
      "answer": 3,
      "explain": "Without the cache the second path does the recompute work, so its count becomes the same 816. The weights and attention maths are unchanged, so the tokens and logits still match."
    },
    {
      "q": "The test compares logits with np.allclose instead of exact equality. Why?",
      "options": [
        "The two paths can differ by tiny floating-point rounding, because they multiply the same numbers in different groupings",
        "Exact equality is not defined for arrays",
        "The logits are random at every step",
        "allclose is faster than the == operator"
      ],
      "answer": 0,
      "explain": "The two paths perform the same arithmetic in a different order, so the results can differ in the last few bits. The tokens must match exactly, but the logits only need to be close."
    }
  ]
}
```
