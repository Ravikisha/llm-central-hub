---
title: "Capstone: small LLM from scratch"
summary: "Build a minimal character-level language model from tokenization and bigram baselines through causal loss checks and sampling."
---

Modern language models feel opaque until you assemble every piece yourself on a problem small enough to trace by hand. In this capstone, you construct a minimal autoregressive model from scratch: vocabulary construction, shifted training targets, a smoothed bigram baseline, a transformer forward pass, cross-entropy evaluation, and text sampling.

## Architecture flow

Start with the data path before optimizing anything. Every step converts raw text into integer token IDs, shifts targets by one position so the model predicts the next token, computes normalized probabilities over the vocabulary, and scores them with negative log-likelihood.

```mermaid
flowchart TB
    T["Raw text corpus"] --> V["Tokenizer + vocab (V)"]
    V --> P["Shifted pairs (x_t, x_{t+1})"]
    P --> B["Baseline: bigram counts"]
    P --> M["Model: embed + causal attention + MLP"]
    B --> L["Cross-entropy loss & PPL"]
    M --> L
    M --> S["Autoregressive sampler"]
    S --> O["Generated text sample"]
```

## Project scope

Target a character-level or tiny-subword corpus between 50 KB and 2 MB of plain text (such as public-domain prose, recipes, or synthetic structured logs). First build a pure-NumPy or standard-library baseline pipeline to lock in data splitting, loss calculation, and sampling. Then implement a single-layer or small multi-layer causal transformer block and train it until its held-out cross-entropy clearly beats both uniform random guessing and the smoothed bigram model.

Keep hardware demands modest. A tiny model with embedding dimension 32 to 64 and context length 32 to 64 characters can train in minutes on a laptop CPU once vectorized cleanly.

Out of scope for this capstone: distributed training, mixed-precision kernels, web scraping, and instruction tuning. Focus on mathematical correctness, clean tensor shapes, and reproducible checkpoints.

## Milestones

Verify each milestone with an automated assertion before moving to the next.

1. **Tokenizer and split.** Build a deterministic encoder and decoder with exact round-trip fidelity (`decode(encode(s)) == s`). Split the text into train and validation spans before counting statistics or forming windows, so validation stays leak-free.
2. **Baselines.** Compute the uniform random cross-entropy ($\ln V$) and a Laplace-smoothed bigram model's validation loss and perplexity. Record both numbers as your bar to beat.
3. **Causal model and gradient check.** Implement embeddings, causal self-attention with a strictly upper-triangular mask, and a feed-forward layer. Confirm that modifying future tokens in an input sequence never changes earlier logits.
4. **Training loop and sampling.** Run stochastic gradient descent or Adam on mini-batches, log train and validation loss every fixed number of steps, and generate 200-character samples at three temperatures (0.5, 1.0, and 1.5).

## Loss and perplexity

Average cross-entropy loss measures how surprised the model is by each true next token, and perplexity exponentiates that loss into an effective branching factor:

$$
\mathcal{L} = -\frac{1}{T} \sum_{t=1}^{T} \ln P(x_{t+1} \mid x_{\le t}), \qquad \text{PPL} = e^{\mathcal{L}}
$$

Here $T$ is the number of predicted transitions, $x_{t+1}$ is the true next token at step $t$, and $P(x_{t+1} \mid x_{\le t})$ is the probability assigned to it by the model. Lower $\mathcal{L}$ and lower $\text{PPL}$ mean better predictions. A uniform model over $V$ tokens scores $\mathcal{L} = \ln V$ and $\text{PPL} = V$.

## Worked example

Use the tiny illustrative string `"abaca"` with vocabulary `["a", "b", "c"]` ($V = 3$). Uniform guessing gives loss $\ln 3 \approx 1.099$ nats and perplexity $3.000$.

The string creates four shifted `(input, target)` pairs: `("a", "b")`, `("b", "a")`, `("a", "c")`, and `("c", "a")`. With Laplace smoothing ($\alpha = 1$), each transition probability is:

$$
P(y \mid x) = \frac{\text{count}(x, y) + 1}{\text{count}(x) + V}
$$

- After `"a"` (seen twice, denominator $2 + 3 = 5$): $P(a \mid a) = 1/5 = 0.200$, $P(b \mid a) = 2/5 = 0.400$, and $P(c \mid a) = 2/5 = 0.400$.
- After `"b"` (seen once, denominator $1 + 3 = 4$): $P(a \mid b) = 2/4 = 0.500$, $P(b \mid b) = 1/4 = 0.250$, and $P(c \mid b) = 1/4 = 0.250$.
- After `"c"` (seen once, denominator $1 + 3 = 4$): $P(a \mid c) = 2/4 = 0.500$, $P(b \mid c) = 1/4 = 0.250$, and $P(c \mid c) = 1/4 = 0.250$.

Evaluating the four true transitions gives $-\ln(0.4) \approx 0.916$ twice and $-\ln(0.5) \approx 0.693$ twice. Their average is $\mathcal{L} = \frac{1}{2}(\ln 2.5 + \ln 2) = \frac{1}{2}\ln 5 \approx 0.805$ nats, and the perplexity is $e^{\mathcal{L}} = \sqrt{5} \approx 2.236$. Even this minimal counter clearly beats the uniform ceiling of $1.099$ nats.

For parameter budgeting on an untied single-layer toy transformer with $V = 3$, hidden size $d = 4$, and feed-forward width $d_{\text{ff}} = 8$ (omitting biases and layer norms), you store $V d = 12$ embedding weights, $4 d^2 = 64$ attention projection weights, $2 d d_{\text{ff}} = 64$ MLP weights, and $d V = 12$ output weights: $152$ parameters total.

## Evaluation rubric

| Criterion | Meets expectations | Strong submission |
|---|---|---|
| Data and baselines | Leak-free split, exact tokenizer round-trip, uniform and bigram logged | Multiple context windows tested with matching token counts |
| Causal correctness | Upper-triangular mask applied before softmax | Automated test proves future-token edits leave earlier logits identical |
| Loss improvement | Final model beats uniform and bigram on validation loss | Learning curve plotted/logged with train vs validation gap analyzed |
| Sampling quality | Coherent local patterns generated with seeded temperature control | Side-by-side samples at $T = 0.5, 1.0, 1.5$ with repetition notes |

## What to hand in

Submit a clean directory containing:

- Source code for tokenization, baseline evaluation, model definition, training, and sampling.
- Unit tests checking tokenizer round-trip, probability row sums, and causal masking invariance.
- A concise experiment log reporting parameter count, validation loss and perplexity for uniform, bigram, and trained models, plus sample outputs at three temperatures.

## Common pitfalls and stretch goals

Most bugs in a from-scratch language model hide silently because gradient descent still pushes the loss downward even when the wiring is slightly wrong. Watch out for three traps. First, never forget to shift targets by one index; if the model receives token $x_t$ as both input and label, validation loss plummets artificially to near zero while generated text collapses into repetition. Second, apply the causal mask *before* softmax using a large negative value rather than zeroing weights afterward, or the remaining weights will no longer sum to one. Third, verify that your vocabulary is built strictly from the training split or handles unseen validation characters gracefully.

After your first model clearly beats the bigram baseline, consider one stretch goal:

- Implement weight tying between the input embedding table and the final output projection, then measure the parameter savings and validation loss change.
- Replace raw character tokenization with a tiny BPE tokenizer trained on your own corpus, keeping total character-level cross-entropy comparable so the comparison stays fair.
- Add a learning-rate warmup followed by cosine decay and compare the final validation loss curve against a constant learning rate.

## Python starter with assertions

This starter validates the tokenization round-trip, shifted pairs, Laplace-smoothed bigram table, exact cross-entropy loss, perplexity, and parameter budget from the worked example.

```python
import math
import numpy as np

text = "abaca"
vocab = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(vocab)}
itos = {i: ch for i, ch in enumerate(vocab)}

def encode(s):
    return [stoi[ch] for ch in s]

def decode(ids):
    return "".join(itos[i] for i in ids)

ids = encode(text)
assert decode(ids) == text

V = len(vocab)
xs, ys = ids[:-1], ids[1:]
counts = np.zeros((V, V), dtype=float)
for x, y in zip(xs, ys):
    counts[x, y] += 1.0

probs = (counts + 1.0) / (counts.sum(axis=1, keepdims=True) + V)
assert np.allclose(probs.sum(axis=1), 1.0)

nlls = [-math.log(probs[x, y]) for x, y in zip(xs, ys)]
loss = sum(nlls) / len(nlls)
ppl = math.exp(loss)
uniform_loss = math.log(V)

# Untied single-layer parameter budget without norms or biases
d, d_ff = 4, 8
params = V * d + 4 * d * d + 2 * d * d_ff + d * V

print("vocab:", vocab, "V:", V)
print("uniform loss:", round(uniform_loss, 3))
print("bigram loss:", round(loss, 3))
print("bigram ppl:", round(ppl, 3))
print("toy transformer params:", params)

assert round(uniform_loss, 3) == 1.099
assert abs(loss - 0.5 * math.log(5.0)) < 1e-9
assert abs(ppl - math.sqrt(5.0)) < 1e-9
assert loss < uniform_loss
assert params == 152
print("All starter assertions passed.")
```

## Where this shows up in LLMs

Large foundation models scale up the exact training contract implemented here: shifted next-token prediction, negative log-likelihood loss, strict causal masking, and baseline sanity checks. Checking that your model beats simple n-gram baselines and obeys causal invariance catches silent bugs before you spend compute on deeper layers or larger datasets.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why must you verify that changing token t+1 in the input leaves the logits at position t identical?",
      "options": [
        "To guarantee the tokenizer uses ASCII",
        "To reduce embedding memory by half",
        "To prevent data leakage through a broken causal mask",
        "To force perplexity below 1.0"
      ],
      "answer": 2,
      "explain": "An autoregressive model predicts token t+1 using only tokens up to t. If editing a future token changes earlier logits, the model is peeking ahead during training."
    },
    {
      "q": "In the worked example with text 'abaca' and Laplace smoothing, what is the bigram cross-entropy loss?",
      "options": ["0.805 nats", "1.099 nats", "2.236 nats", "0.500 nats"],
      "answer": 0,
      "explain": "The four transitions have probabilities 0.4, 0.5, 0.4, and 0.5, whose negative logs average to 0.5 * ln(5) ≈ 0.805 nats. 2.236 is the perplexity, and 1.099 is the uniform baseline."
    },
    {
      "q": "If a language model achieves a validation loss of ln(V) on a vocabulary of size V, what is its perplexity?",
      "options": ["0", "1", "sqrt(V)", "V"],
      "answer": 3,
      "explain": "Perplexity equals exp(loss). Since exp(ln(V)) = V, the model behaves no better than uniform random guessing."
    }
  ]
}
```
