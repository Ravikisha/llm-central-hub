---
title: "Project: build a MoE router"
summary: "Build a sparse Mixture-of-Experts top-k router with capacity limits and load-balancing loss, then measure token drops and expert balance in NumPy."
---

In a dense transformer, every token passes through the exact same feed-forward network. A sparse Mixture-of-Experts (MoE) layer replaces that single network with several parallel feed-forward sub-networks called experts, and uses a small learned router to send each token to only a few of them. That lets a model hold far more parameters while keeping compute per token small, provided tokens spread out instead of piling onto one favorite expert.

## What you will build

A pure-NumPy sparse MoE router and forward layer that scores tokens against $E$ experts, picks the top-$k$ experts per token, renormalizes the selected weights to sum to one, and enforces a fixed per-expert token capacity. It also records dropped overflow assignments, computes the auxiliary load-balancing loss, runs small two-layer ReLU experts only on their assigned tokens, and verifies that the sparse dispatch matches a direct naive reference loop.

## The design

Each token hidden state enters the router and receives one probability per expert. The router chooses the top $k$ experts, checks each expert's capacity limit, dispatches accepted tokens to the chosen experts, and combines their weighted outputs back into the token sequence.

```mermaid
flowchart LR
    X["token states X (T x d)"] --> G["gate logits: X W_g"]
    G --> P["softmax probabilities (T x E)"]
    P --> TK["top-k select and renormalize"]
    TK --> C{"expert under capacity?"}
    C -->|"yes"| E["run assigned expert MLP"]
    C -->|"no"| D["drop overflow assignment"]
    E --> O["weighted sum back to token"]
    TK --> L["auxiliary balance loss"]
```

Enforcing capacity turns dynamic routing into predictable memory and compute per expert. Notice that overflow dropping happens per assignment, not necessarily per token: a token can lose one expert choice or, if both chosen experts are already full, lose every expert update for that layer.

## Step by step

1. **Compute gate probabilities.** Multiply input states $X$ by the router matrix $W_g$ and apply softmax across the $E$ experts so each token row sums to one.
2. **Pick top-$k$ experts and renormalize.** For each token, take the $k$ indices with the highest probability using a stable sort, and divide those $k$ probabilities by their sum:
   $$w_{t, e} = \frac{p_{t, e}}{\sum_{e' \in \operatorname{TopK}(t)} p_{t, e'}}$$
   Here $t$ indexes the token, $e$ indexes an expert in that token's top-$k$ set $\operatorname{TopK}(t)$, $p_{t, e}$ is the raw softmax probability, and $w_{t, e}$ is the renormalized mixing weight.
3. **Compute expert capacity.** Set the maximum number of assignments each expert may accept to:
   $$\text{cap} = \max\!\left(1, \left\lceil \frac{C \cdot T \cdot k}{E} \right\rceil\right)$$
   Here $C$ is the capacity factor, $T$ is the number of tokens in the batch, $k$ is how many experts each token chooses, and $E$ is the total number of experts. Setting $C = 1.0$ leaves zero slack above a perfectly even split.
4. **Assign tokens and track drops.** Walk through rank-0 (first choice) assignments across all tokens first, then rank-1 (second choice) assignments. That priority order ensures every token gets a shot at its primary expert before secondary choices fill an expert's slots. Record any assignment that arrives after an expert hits `cap` in `dropped`.
5. **Compute the auxiliary load-balancing loss.** Measure how evenly tokens spread out with:
   $$\mathcal{L}_{\text{aux}} = E \sum_{e=1}^{E} f_e \cdot \bar{p}_e$$
   Here $f_e = \text{count}_e / (T \cdot k)$ is the fraction of intended top-$k$ assignments routed to expert $e$, and $\bar{p}_e = \frac{1}{T} \sum_{t=1}^{T} p_{t, e}$ is the mean softmax probability given to expert $e$. When every expert gets an equal share ($f_e = \bar{p}_e = 1/E$), the loss reaches its minimum of $1.0$. As routing collapses onto one expert, the loss climbs toward $E$.
6. **Dispatch, run experts, and combine.** For each expert with at least one accepted token, run its two-layer ReLU MLP only on that slice of tokens, multiply each output by its routing weight $w_{t, e}$, and accumulate the result into the output matrix with `np.add.at`.

## The worked example

Consider an illustrative batch of $T = 6$ tokens routed across $E = 4$ experts with `top_k = 2`. Four of the six tokens prefer expert 0 as their first choice, creating mild contention. After softmax and top-2 selection, the router produces these assignments:

| Token | Top-2 experts | Softmax probabilities (all 4 experts) | Renormalized weights |
| --- | --- | --- | --- |
| t0 | 0, 1 | 0.644, 0.237, 0.087, 0.032 | 0.731, 0.269 |
| t1 | 0, 2 | 0.585, 0.118, 0.238, 0.059 | 0.711, 0.289 |
| t2 | 0, 1 | 0.519, 0.258, 0.128, 0.095 | 0.668, 0.332 |
| t3 | 0, 1 | 0.414, 0.307, 0.092, 0.186 | 0.574, 0.426 |
| t4 | 1, 2 | 0.153, 0.509, 0.253, 0.084 | 0.668, 0.332 |
| t5 | 2, 3 | 0.092, 0.186, 0.414, 0.307 | 0.574, 0.426 |

Across the $6 \times 2 = 12$ total assignments, intended counts per expert are `[4, 4, 3, 1]`. Dividing by 12 gives routing fractions $f = [0.333, 0.333, 0.25, 0.083]$. Averaging each probability column over the 6 tokens gives $\bar{p} = [0.401, 0.269, 0.202, 0.127]$. Multiplying element-wise, summing, and scaling by $E = 4$ gives $\mathcal{L}_{\text{aux}} = 1.139$, slightly above the balanced minimum of `1.0`.

Now check capacity at $C = 1.0$: `cap = ceil(1.0 * 6 * 2 / 4) = 3` slots per expert.

- **Rank-0 pass.** Tokens `t0`, `t1`, and `t2` fill expert 0 (`3/3`). When `t3` asks for expert 0, it is full, so `(t3, e0)` is dropped. Token `t4` takes `1/3` of expert 1, and `t5` takes `1/3` of expert 2.
- **Rank-1 pass.** Token `t0` takes `2/3` of expert 1, `t1` takes `2/3` of expert 2, and `t2` fills expert 1 (`3/3`). When `t3` asks for expert 1, it is also full, so `(t3, e1)` is dropped too. Token `t4` fills expert 2 (`3/3`), and `t5` takes `1/3` of expert 3.

Token `t3` loses both of its assignments at $C = 1.0$ and would pass through only the residual connection. Raising the capacity factor to $C = 1.5$ lifts `cap` to `5` slots per expert and cuts dropped assignments from `2` to `0`.

## The code

Run the block below to reproduce every number from the worked example, compare balanced and collapsed auxiliary losses, run a full sparse MoE forward pass, and pass all assertions.

```python
import math
import numpy as np


def softmax(logits):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)


def route_tokens(logits, top_k=2, capacity_factor=1.0):
    """Route T tokens across E experts using top-k gating and expert capacity."""
    T, E = logits.shape
    if not (1 <= top_k <= E):
        raise ValueError("top_k must satisfy 1 <= top_k <= E")
    probs = softmax(logits)
    cap = max(1, math.ceil(capacity_factor * T * top_k / E))

    # For each token, pick top_k experts (highest probability first) and renormalize
    top_indices = np.argsort(-probs, axis=1, kind="stable")[:, :top_k]
    top_probs = np.take_along_axis(probs, top_indices, axis=1)
    weights = top_probs / top_probs.sum(axis=1, keepdims=True)

    # Track accepted assignments per expert; drop overflow beyond capacity
    assignments = [[] for _ in range(E)]  # list of (token_idx, weight)
    dropped = []                          # list of (token_idx, expert_idx)
    intended_counts = np.zeros(E, dtype=np.int64)

    for rank in range(top_k):
        for t in range(T):
            e = int(top_indices[t, rank])
            w = float(weights[t, rank])
            intended_counts[e] += 1
            if len(assignments[e]) < cap:
                assignments[e].append((t, w))
            else:
                dropped.append((t, e))

    # Auxiliary load-balancing loss: E * sum_e (f_e * p_bar_e)
    f = intended_counts / float(T * top_k)
    p_bar = probs.mean(axis=0)
    aux_loss = float(E * np.sum(f * p_bar))

    return {
        "probs": probs,
        "top_indices": top_indices,
        "weights": weights,
        "capacity": cap,
        "assignments": assignments,
        "dropped": dropped,
        "intended_counts": intended_counts,
        "f": f,
        "p_bar": p_bar,
        "aux_loss": aux_loss,
    }


def moe_forward(X, W_g, experts, top_k=2, capacity_factor=1.0):
    """Run sparse MoE layer: gate -> dispatch -> expert MLP -> weighted combine."""
    logits = X @ W_g
    route = route_tokens(logits, top_k=top_k, capacity_factor=capacity_factor)
    T, d = X.shape
    out = np.zeros((T, d), dtype=np.float64)

    for e, (W1, W2) in enumerate(experts):
        if not route["assignments"][e]:
            continue
        tok_ids = [t for t, _ in route["assignments"][e]]
        ws = np.array([w for _, w in route["assignments"][e]], dtype=np.float64)[:, None]
        h = np.maximum(0.0, X[tok_ids] @ W1)  # ReLU hidden layer
        y = h @ W2
        np.add.at(out, tok_ids, ws * y)

    return out, route


# Worked example: T=6 tokens, E=4 experts, top_k=2
logits = np.array([
    [2.0, 1.0, 0.0, -1.0],
    [1.8, 0.2, 0.9, -0.5],
    [1.5, 0.8, 0.1, -0.2],
    [1.2, 0.9, -0.3, 0.4],
    [0.2, 1.4, 0.7, -0.4],
    [-0.2, 0.5, 1.3, 1.0],
], dtype=np.float64)

r_tight = route_tokens(logits, top_k=2, capacity_factor=1.0)
print(f"capacity (C=1.0): {r_tight['capacity']}")
print("probs:")
for i, row in enumerate(r_tight["probs"]):
    print(f"  t{i}: {np.round(row, 3).tolist()}")
print("top-2 experts and renormalized weights:")
for i in range(logits.shape[0]):
    print(f"  t{i}: experts={r_tight['top_indices'][i].tolist()}, weights={np.round(r_tight['weights'][i], 3).tolist()}")
print("intended_counts:", r_tight["intended_counts"].tolist())
print("f (fraction routed):", np.round(r_tight["f"], 3).tolist())
print("p_bar (mean prob):  ", np.round(r_tight["p_bar"], 3).tolist())
print("aux_loss (worked):  ", round(r_tight["aux_loss"], 3))
print("dropped (C=1.0):    ", r_tight["dropped"])

r_roomy = route_tokens(logits, top_k=2, capacity_factor=1.5)
print(f"capacity (C=1.5): {r_roomy['capacity']}, dropped={len(r_roomy['dropped'])}")

# Compare perfectly balanced vs collapsed routing (T=4, E=4, top_k=1)
balanced_logits = np.zeros((4, 4))
for i in range(4):
    balanced_logits[i, i] = 10.0
r_bal = route_tokens(balanced_logits, top_k=1, capacity_factor=1.0)

collapsed_logits = np.tile(np.array([10.0, 0.0, 0.0, 0.0]), (4, 1))
r_col = route_tokens(collapsed_logits, top_k=1, capacity_factor=4.0)
print(f"aux_loss balanced:  {round(r_bal['aux_loss'], 3)}")
print(f"aux_loss collapsed: {round(r_col['aux_loss'], 3)}")

# Full MoE forward pass on seeded hidden states
rng = np.random.default_rng(0)
T, D, H, E = 6, 8, 12, 4
X = rng.normal(0, 1, (T, D))
W_g = rng.normal(0, 0.5, (D, E))
experts = [
    (rng.normal(0, 0.4, (D, H)), rng.normal(0, 0.4, (H, D)))
    for _ in range(E)
]

out_sparse, r_sparse = moe_forward(X, W_g, experts, top_k=2, capacity_factor=2.0)

# Direct naive reference (loop per token over its top-2 experts)
ref = np.zeros((T, D), dtype=np.float64)
for t in range(T):
    for rank in range(2):
        e = int(r_sparse["top_indices"][t, rank])
        w = float(r_sparse["weights"][t, rank])
        W1, W2 = experts[e]
        ref[t] += w * (np.maximum(0.0, X[t] @ W1) @ W2)

print(f"sparse forward shape: {out_sparse.shape}, dropped={len(r_sparse['dropped'])}, aux_loss={round(r_sparse['aux_loss'], 3)}")

# Tests
assert np.allclose(r_tight["probs"].sum(axis=1), 1.0)
assert np.allclose(r_tight["weights"].sum(axis=1), 1.0)
assert np.isclose(r_tight["f"].sum(), 1.0)
assert np.isclose(r_tight["p_bar"].sum(), 1.0)
assert r_tight["capacity"] == 3
assert len(r_tight["dropped"]) == 2
assert r_roomy["capacity"] == 5 and len(r_roomy["dropped"]) == 0
assert np.isclose(r_bal["aux_loss"], 1.0, atol=1e-3)
assert r_col["aux_loss"] > 3.9
assert r_tight["aux_loss"] > 1.0 and r_tight["aux_loss"] < 4.0
assert out_sparse.shape == (T, D)
assert len(r_sparse["dropped"]) == 0
assert np.allclose(out_sparse, ref)
print("all tests passed")
```

Notice the auxiliary loss bounds: `1.0` when perfectly balanced, `1.139` on the slightly skewed worked batch, `1.09` on the seeded forward pass, and `3.999` when every token collapses onto expert 0.

## Extend it

1. Add small Gaussian router jitter noise to the gate logits during training and measure how it reduces dropped assignments when one expert starts ahead.
2. Sort competing tokens for each expert by descending gate probability instead of token order so the router drops the lowest-confidence assignments first.
3. Add one always-on shared expert whose output is added to every token alongside the sparse top-$k$ experts, guaranteeing no token ever receives zero feed-forward update.

## Where this shows up in LLMs

Large sparse MoE language models use top-$k$ routing to scale total parameter count without multiplying per-token FLOPs or latency. Training setups combine the router's load-balancing penalty (or bias-based balancing updates) with capacity management across devices so parallel accelerators stay busy instead of waiting on one overloaded expert.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does the router renormalize the selected top-k probabilities instead of using the raw softmax values?",
      "options": [
        "So the selected expert weights sum to one and keep the layer's output scale stable",
        "Because raw softmax probabilities can be negative",
        "To lower the auxiliary load-balancing loss to zero",
        "To allow dropped tokens to bypass the capacity check"
      ],
      "answer": 0,
      "explain": "Keeping only k of E softmax entries leaves weights summing to less than 1. Renormalizing rescales the chosen weights to sum to 1 so the combined output does not shrink as E grows."
    },
    {
      "q": "In the worked example with T=6, E=4, top_k=2, and capacity factor C=1.0, what happens to token t3?",
      "options": [
        "It is routed to expert 3 as a fallback",
        "Both of its assignments, (t3, e0) and (t3, e1), are dropped because both experts hit capacity 3",
        "It keeps expert 0 and only loses expert 1",
        "It triggers a second softmax pass over experts 2 and 3"
      ],
      "answer": 1,
      "explain": "Tokens t0, t1, and t2 fill expert 0 during the rank-0 pass, and t4, t0, and t2 fill expert 1 before t3 arrives in the rank-1 pass. Neither expert has a slot left for t3."
    },
    {
      "q": "What value does the auxiliary load-balancing loss approach when every token in a 4-expert layer collapses onto a single expert?",
      "options": [
        "0.0",
        "0.25",
        "1.0",
        "4.0"
      ],
      "answer": 3,
      "explain": "With one expert receiving f = 1 and mean probability near 1, E * sum(f * p_bar) approaches E = 4. The perfectly balanced minimum is 1.0, not 0.0."
    },
    {
      "q": "Why does the assignment loop iterate over rank 0 for every token before rank 1?",
      "options": [
        "It reduces the expert weight matrix size by half",
        "It guarantees the auxiliary loss equals exactly 1.0",
        "It gives every token a chance at its top-choice expert before secondary choices fill up slots",
        "NumPy arrays can only be indexed by rank"
      ],
      "answer": 2,
      "explain": "Processing rank-0 choices first prevents one token's second choice from displacing another token's primary choice when capacity is tight."
    }
  ]
}
```
