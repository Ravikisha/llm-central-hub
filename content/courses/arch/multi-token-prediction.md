---
title: "Multi-token prediction"
summary: "Extra output heads forecast several future tokens from one hidden state, giving the trunk richer training gradients and fast draft tokens at inference."
---

A standard decoder language model predicts only one token ahead at each position. That works well, yet a single target gives the hidden state little reason to plan past the immediate next word. Multi-token prediction keeps the same transformer trunk and attaches extra output heads that predict several future tokens at once.

## Picture the flow

Follow the diagram from the top. Input tokens pass once through the shared transformer trunk to produce hidden states. Each hidden state then feeds multiple lightweight heads, and all heads share the same unembedding matrix to score the vocabulary. During standard decoding, you can drop the extra heads or keep them to propose draft tokens for parallel verification.

```mermaid
flowchart TB
    X["input tokens x_1 ... x_t"] --> T["shared transformer trunk"]
    T --> H["hidden state h_t"]
    H --> P1["head 1 (W_1)"]
    H --> P2["head 2 (W_2)"]
    H --> P3["head 3 (W_3)"]
    P1 --> U["shared unembedding U"]
    P2 --> U
    P3 --> U
    U --> L1["loss on x_(t+1)"]
    U --> L2["loss on x_(t+2)"]
    U --> L3["loss on x_(t+3)"]
    L1 --> TOT["combined MTP loss"]
    L2 --> TOT
    L3 --> TOT
```

## The idea

In next-token training, the loss at position $t$ asks one question: what is $x_{t+1}$? Most of the compute goes into the trunk layers, while the final projection is a small share of the network. Multi-token prediction asks the same hidden state $h_t$ to support $n$ questions in parallel: what are $x_{t+1}$, $x_{t+2}$, and so on up to $x_{t+n}$?

Two common designs exist. In **parallel independent heads**, each head $k$ maps $h_t$ through its own small projection $W_k$ (often a single linear layer or one lightweight transformer layer) and then applies the shared unembedding matrix $U$. In **sequential (chained) heads**, head $k$ receives both the previous head's hidden state and the embedding of the actual token $x_{t+k-1}$ during training, keeping the causal chain intact for harder future steps.

Sharing the unembedding matrix keeps parameter overhead small. Even better, training systems do not need to store $n$ full logit tensors of size $T \times V$ in memory at the same time. They can run each head forward and backward one at a time, accumulating gradients into the trunk before moving to the next head.

Predicting further ahead forces the trunk to encode structure that spans multiple tokens, such as closing brackets, variable names, or multi-step phrases. At inference time, the extra heads also enable **self-speculative decoding**: head 1 predicts the next token, extra heads draft the following tokens quickly, and the main trunk verifies the whole draft in one parallel pass.

## The formula

For a sequence of length $T$ and a prediction horizon of $n$ future tokens:

$$
\mathcal{L}_{\text{MTP}} = \sum_{t=1}^{T-n} \sum_{k=1}^{n} w_k \left( -\log P_\theta(x_{t+k} \mid x_{1:t}) \right)
$$

Here $t$ is the current token position, $k$ is the lookahead step from $1$ to $n$, $x_{t+k}$ is the ground-truth token $k$ steps ahead, and $P_\theta(x_{t+k} \mid x_{1:t})$ is the probability assigned to that token by head $k$. The coefficient $w_k$ weights each lookahead step. Setting $w_k = 1$ gives the summed loss, while setting $w_k = 1/n$ averages across heads so the overall loss scale stays comparable to standard next-token training.

## The worked example

These numbers are illustrative, chosen so the arithmetic stays easy to check by hand. Suppose the vocabulary has three tokens, `{A, B, C}`, and the model predicts $n = 3$ future tokens from position $t$. The true upcoming tokens are $x_{t+1} = \text{B}$, $x_{t+2} = \text{C}$, and $x_{t+3} = \text{A}$.

| Head | Target | Logits `(A, B, C)` | Probabilities `(A, B, C)` | Loss $-\ln P(\text{target})$ |
|---|---|---|---|---|
| Head 1 ($x_{t+1}$) | B | `(0.5, 2.0, 0.2)` | `(0.161, 0.720, 0.119)` | `0.328` |
| Head 2 ($x_{t+2}$) | C | `(0.8, 0.4, 1.5)` | `(0.271, 0.182, 0.547)` | `0.604` |
| Head 3 ($x_{t+3}$) | A | `(1.2, 0.6, 0.9)` | `(0.437, 0.240, 0.324)` | `0.828` |

Notice how the uncertainty grows with lookahead distance. Head 1 is fairly confident about B (`0.720`), giving a standard next-token loss of `0.328`. Head 2 puts `0.547` on C (`loss = 0.604`), and head 3 puts only `0.437` on A (`loss = 0.828`).

- **Standard next-token loss** uses only head 1: `0.328`.
- **Summed MTP loss** adds all three heads: `0.328 + 0.604 + 0.828 = 1.761` (using full precision before rounding).
- **Mean MTP loss** averages across the three heads: `1.761 / 3 = 0.587`.

Now check the parameter overhead on an illustrative 24-layer model with hidden size $d = 2048$ and vocabulary $V = 32000$. Using the common estimate of about $12 d^2$ parameters per transformer block (attention plus MLP), the trunk holds roughly `1207.96` million parameters. The shared unembedding matrix $U$ has $d \times V = 65.54$ million parameters.

Adding three extra linear projection heads ($d \times d$ each) while sharing $U$ adds only `12.58` million parameters, which is `1.04%` of the trunk. If each extra head instead carried its own unshared copy of $U$, the overhead would jump to `209.19` million parameters, or `17.32%` of the trunk. That explains why sharing the unembedding matrix matters.

## Code

This script reproduces every loss and parameter count from the worked example.

```python
import numpy as np


def softmax(x):
    shifted = x - x.max()
    e = np.exp(shifted)
    return e / e.sum()


vocab = ["A", "B", "C"]
heads = [
    ("head 1 (x_{t+1})", np.array([0.5, 2.0, 0.2]), 1),
    ("head 2 (x_{t+2})", np.array([0.8, 0.4, 1.5]), 2),
    ("head 3 (x_{t+3})", np.array([1.2, 0.6, 0.9]), 0),
]

losses = []
for name, logits, target in heads:
    probs = softmax(logits)
    loss = float(-np.log(probs[target]))
    losses.append(loss)
    print(f"{name}: target={vocab[target]}, probs={np.round(probs, 3).tolist()}, loss={round(loss, 3)}")

print("standard next-token loss:", round(losses[0], 3))
print("mean MTP loss:", round(sum(losses) / len(losses), 3))
print("sum MTP loss:", round(sum(losses), 3))

# Illustrative parameter count comparison (shared vs unshared unembedding)
d, V, n_extra, L = 2048, 32000, 3, 24
trunk_params = L * 12 * d * d
unembed_params = d * V
extra_proj_params = n_extra * d * d
extra_unshared_params = n_extra * (d * d + unembed_params)
print("trunk approx params (M):", round(trunk_params / 1e6, 2))
print("unembedding params (M):", round(unembed_params / 1e6, 2))
print("extra 3 heads shared unembed (M):", round(extra_proj_params / 1e6, 2))
print("extra 3 heads share of trunk (%):", round(100 * extra_proj_params / trunk_params, 2))
print("extra 3 heads unshared unembed (M):", round(extra_unshared_params / 1e6, 2))
print("extra 3 heads unshared share of trunk (%):", round(100 * extra_unshared_params / trunk_params, 2))
```

## Where this shows up in LLMs

The paper *Better & Faster Large Language Models via Multi-token Prediction* (Gloeckle, Youbi Idrissi, Rozière, Lopez-Paz, and Synnaeve, 2024) trained decoder models with parallel heads and showed that predicting several tokens ahead helps on structured tasks like code generation while speeding up inference via speculative drafting. Recent open frontier models also attach sequential multi-token prediction modules during pretraining, keeping the main loss focused on next-token prediction while giving the backbone denser supervision and ready-made draft heads.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In multi-token prediction, why is the unembedding matrix usually shared across all extra heads?",
      "options": [
        "Each extra head cannot use softmax otherwise",
        "Sharing it keeps parameter overhead tiny compared with copying the full vocabulary matrix",
        "Unshared matrices prevent causal masking in the trunk",
        "Sharing eliminates the need to compute any cross-entropy loss"
      ],
      "answer": 1,
      "explain": "Because the vocabulary size is large, duplicating the d by V unembedding matrix adds heavy parameter cost (17.32% of the trunk in the worked example versus 1.04% when shared). Softmax and causal masking work either way."
    },
    {
      "q": "In the worked example, why is head 3's loss (0.828) larger than head 1's loss (0.328)?",
      "options": [
        "Head 3 uses a larger vocabulary",
        "Head 3 assigns a lower probability (0.437) to its target token A than head 1 assigns to B (0.720)",
        "Head 3 is multiplied by 3 before taking the logarithm",
        "Head 3 ignores the shared trunk hidden state"
      ],
      "answer": 1,
      "explain": "Negative log-likelihood grows when the model puts less probability on the true token. Distant tokens are naturally harder to predict, so head 3 is less confident. All three heads share the same three-token vocabulary and no factor of 3 is applied inside the individual loss."
    },
    {
      "q": "How does a training loop avoid running out of GPU memory when computing logits for n heads?",
      "options": [
        "It replaces all heads with random guesses",
        "It removes the trunk layers during the backward pass",
        "It processes each head forward and backward sequentially, accumulating gradients into the trunk",
        "It sets every weight w_k to zero"
      ],
      "answer": 2,
      "explain": "Processing heads one at a time means only one T by V logit tensor needs to stay live in memory at once. Setting w_k to zero would disable the extra heads entirely."
    },
    {
      "q": "How can extra prediction heads speed up inference after training?",
      "options": [
        "They can draft multiple upcoming tokens in parallel for the trunk to verify in one pass",
        "They permanently compress the KV cache to zero bytes",
        "They replace the tokenizer with whole-sentence IDs",
        "They remove the need to sample token probabilities"
      ],
      "answer": 0,
      "explain": "In self-speculative decoding, extra heads propose candidate continuations cheaply, and the main model checks them together in a single forward pass. The KV cache and tokenizer are still required."
    }
  ]
}
```
