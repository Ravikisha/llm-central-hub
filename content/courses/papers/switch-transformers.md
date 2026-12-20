---
title: "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity"
summary: "Fedus et al. (2021) simplified mixture-of-experts routing so each token visits a single expert, scaling total parameters far beyond per-token compute."
---

Fedus, Zoph, and Shazeer, "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity" (2021; JMLR 2022). In a dense transformer, adding parameters increases the compute cost of every single token. This walkthrough covers sparse expert routing, the single-expert Switch layer, the load-balancing loss, a worked calculation, a reproduction plan, and the paper's practical limits.

## The problem

Dense scaling ties model capacity directly to FLOPs per token. Doubling the feed-forward width doubles both parameter count and the arithmetic executed for every token during training and serving.

Mixture-of-Experts (MoE) layers break that coupling by replacing one dense feed-forward network (FFN) with $N$ parallel expert FFNs and activating only a small subset per token. Earlier MoE designs routed each token to $k \ge 2$ experts to preserve smooth gradients across routers, which added routing complexity, extra computation, and extra cross-device communication.

## The contribution

The Switch Transformer simplifies routing all the way down to **$k = 1$**: each token is dispatched to exactly one expert. That single change shrinks the router computation, cuts communication per token, and reduces the batch size each expert must buffer.

To keep every expert used evenly and avoid dropping tokens, the paper pairs the Switch layer with a differentiable auxiliary load-balancing loss, a fixed expert capacity buffer per batch, and careful mixed-precision handling (computing router logits in FP32 for stability).

## The method

Read the diagram from left to right. A token vector enters the router, which outputs a softmax distribution over $N$ experts and dispatches the token only to the highest-scoring expert. The chosen expert's output is multiplied by that routing probability so gradients still flow back to the router.

```mermaid
flowchart LR
    X["Token vector x"] --> R["Router softmax p(x)"]
    R --> A["Pick top-1 expert i = argmax p(x)"]
    A --> E1["Expert 1 (idle)"]
    A --> E2["Expert i (active FFN)"]
    A --> E3["Expert N (idle)"]
    E2 --> G["Scale by p_i(x)"]
    R --> G
    G --> Y["Output y = p_i(x) * E_i(x)"]
```

For $N$ experts and router weight matrix $W_r$, the gating probabilities and layer output are:

$$
p(x) = \operatorname{softmax}(W_r x), \qquad y = p_i(x) \cdot E_i(x), \quad i = \arg\max_j p_j(x)
$$

Because tokens could collapse onto one or two favored experts, training adds an auxiliary load-balancing loss weighted by hyperparameter $\alpha$ (the paper uses $\alpha = 0.01$):

$$
\mathcal{L}_{\text{aux}} = \alpha \cdot N \sum_{i=1}^{N} f_i \cdot P_i
$$

Here $f_i$ is the fraction of tokens actually dispatched to expert $i$, and $P_i$ is the average routing probability assigned to expert $i$ across the batch. Because $f_i$ and $P_i$ are summed together, the minimum occurs when both are uniform ($1/N$), giving $\mathcal{L}_{\text{aux}} = \alpha$.

To keep hardware batch shapes static, each expert accepts at most a fixed **expert capacity**:

$$
\text{capacity} = \left(\frac{\text{tokens per batch}}{N}\right) \times \text{capacity factor}
$$

Tokens arriving after an expert hits capacity overflow and skip straight to the next layer via the residual connection.

## The worked example

Consider an illustrative batch of $16$ tokens routed across $N = 4$ experts with $\alpha = 0.01$.

- **Balanced routing:** every expert receives $4$ tokens ($f = [0.25, 0.25, 0.25, 0.25]$) and average probabilities match ($P = [0.25, 0.25, 0.25, 0.25]$). Then $\sum f_i P_i = 0.25$, so $\mathcal{L}_{\text{aux}} = 0.01 \times 4 \times 0.25 = 0.01$.
- **Collapsed routing:** all $16$ tokens go to expert 0 ($f = [1.0, 0.0, 0.0, 0.0]$) with average router probabilities $P = [0.70, 0.10, 0.10, 0.10]$. Then $\sum f_i P_i = 0.70$, so $\mathcal{L}_{\text{aux}} = 0.01 \times 4 \times 0.70 = 0.028$ (nearly $3\times$ higher penalty).
- **Extreme collapse:** $P = [1.0, 0.0, 0.0, 0.0]$ raises $\mathcal{L}_{\text{aux}}$ to $0.04$.

For capacity with $16$ tokens and $N = 4$ experts: a capacity factor of $1.0$ allows $4$ tokens per expert (no slack for imbalance), $1.25$ allows $5$ tokens, and $1.5$ allows $6$ tokens.

Now compare parameters vs active weights in one Switch FFN layer (no biases) with $d_{\text{model}} = 512$, $d_{\text{ff}} = 2048$, and $N = 8$ experts:

- One dense FFN holds $2 \times 512 \times 2048 = 2{,}097{,}152$ weights.
- The router adds $512 \times 8 = 4{,}096$ weights.
- Total Switch FFN weights across all 8 experts: $8 \times 2{,}097{,}152 + 4{,}096 = 16{,}781{,}312$.
- Active weights used per token (1 expert + router): $2{,}101{,}248$.
- Total-to-active ratio: $16{,}781{,}312 / 2{,}101{,}248 = 7.986\times$ more capacity for essentially the same per-token FFN compute.

## Try it in Python

This script reproduces the auxiliary loss comparison, expert capacities, and parameter vs active-weight counts.

```python
import numpy as np

alpha, N = 0.01, 4
f_bal = np.array([0.25, 0.25, 0.25, 0.25])
P_bal = np.array([0.25, 0.25, 0.25, 0.25])
f_col = np.array([1.0, 0.0, 0.0, 0.0])
P_col = np.array([0.70, 0.10, 0.10, 0.10])
P_ext = np.array([1.0, 0.0, 0.0, 0.0])

print("balanced L_aux:", round(float(alpha * N * np.sum(f_bal * P_bal)), 4))
print("collapsed L_aux (P=[0.7,0.1,0.1,0.1]):", round(float(alpha * N * np.sum(f_col * P_col)), 4))
print("extreme collapse L_aux (P=[1,0,0,0]):", round(float(alpha * N * np.sum(f_col * P_ext)), 4))

batch_tokens = 16
for cf in [1.0, 1.25, 1.5]:
    print(f"CF={cf}: capacity={(batch_tokens / N) * cf}")

d_model, d_ff, n_experts = 512, 2048, 8
dense_ffn = 2 * d_model * d_ff
router_params = d_model * n_experts
total_switch = n_experts * dense_ffn + router_params
active = dense_ffn + router_params
print("dense FFN weights:", dense_ffn)
print("router weights:", router_params)
print("total Switch FFN weights (8 experts):", total_switch)
print("active weights per token:", active)
print("total / active ratio:", round(total_switch / active, 3))
```

## What to reproduce

To test Switch routing at laptop scale:

1. **Build a Switch layer.** Replace a small transformer's FFN with $N = 4$ identical FFN modules and a linear router outputting FP32 logits.
2. **Track routing balance.** Log the fraction of tokens sent to each expert per batch and the percentage of dropped tokens under capacity factor $1.0$ and $1.25$.
3. **Ablate $\alpha$.** Train once with $\alpha = 0$ (watch experts collapse onto one or two routes) and once with $\alpha = 0.01$ (watch dispatch stay balanced).
4. **Check validation loss vs active FLOPs.** Compare the sparse model against a dense baseline with the same per-token FFN compute.

## Where the paper stops

Low per-token compute does **not** mean low memory footprint. Every expert weight matrix still has to reside in device memory during both training and serving, which creates large memory capacity and multi-device all-to-all communication requirements.

Switch layers also introduce training stability risks in reduced precision (requiring FP32 router computation in the paper), and dropped tokens can hurt quality if capacity factors are too tight.

### Where this shows up in LLMs

Sparse Mixture-of-Experts architectures descended directly from this design (often choosing $k = 2$ or adding shared always-on experts alongside routed experts). They let frontier-scale language models store far more knowledge in parameters while keeping inference latency and training FLOPs per token manageable.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "How many experts does a single Switch layer route each token to?",
      "options": [
        "All N experts equally",
        "One expert (top-1 routing)",
        "Two experts (top-2 routing)",
        "Half of the experts"
      ],
      "answer": 1,
      "explain": "The central simplification of Switch Transformers is setting k = 1, sending each token to a single chosen expert to shrink routing and communication overhead."
    },
    {
      "q": "In the worked example with 16 tokens, 4 experts, and alpha = 0.01, what is L_aux when routing is perfectly balanced?",
      "options": [
        "0.028",
        "0.04",
        "0.0025",
        "0.01"
      ],
      "answer": 3,
      "explain": "When f_i = P_i = 0.25 for all 4 experts, the sum of f_i * P_i is 0.25, so 0.01 * 4 * 0.25 = 0.01. The value 0.028 corresponds to the collapsed example."
    },
    {
      "q": "Why does the Switch layer multiply the chosen expert's output by its routing probability p_i(x)?",
      "options": [
        "So gradients can flow back through the router weights during training",
        "To prevent the expert weights from overflowing FP32",
        "To drop tokens that exceed capacity",
        "To reduce the total parameter count"
      ],
      "answer": 0,
      "explain": "The argmax choice itself is not differentiable. Scaling the output by p_i(x) lets backpropagation adjust the router logits based on downstream loss."
    },
    {
      "q": "What is the main systems trade-off of replacing a dense FFN with an 8-expert Switch layer?",
      "options": [
        "Lower parameter count in exchange for higher FLOPs per token",
        "Elimination of all residual connections",
        "Much higher total memory footprint even though active FLOPs per token stay nearly constant",
        "No need to store router weights"
      ],
      "answer": 2,
      "explain": "Only one expert runs per token, keeping active compute near dense cost, but all 8 experts must still sit in memory (and communicate across devices when sharded)."
    }
  ]
}
```
