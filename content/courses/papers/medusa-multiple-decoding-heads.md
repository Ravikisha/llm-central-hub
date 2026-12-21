---
title: "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads"
summary: "Cai et al. (2024) attach lightweight parallel prediction heads to a frozen LLM and verify candidate continuations together using tree attention."
---

Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, and Tri Dao, "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads" (2024). Generating text one token at a time leaves modern GPUs underused because each step reloads the model's weights for minimal arithmetic. Medusa speeds up decoding by adding small extra prediction heads directly to the model itself, avoiding the need to maintain a separate draft model.

## The problem

Autoregressive decoding is usually bottlenecked by memory bandwidth, not compute. Producing a single token requires reading billions of parameters from GPU memory into registers, so reading those weights once per token limits throughput and latency.

Standard speculative decoding solves this by letting a smaller draft model guess several future tokens and verifying them together in one target-model pass. However, finding a matching draft model with the same tokenizer, training it, and serving two models side by side adds significant engineering overhead.

## The contribution

Medusa replaces the separate draft model with $K$ lightweight decoding heads attached to the base model's last hidden state $\mathbf{h}_t$. While the original language-model head predicts token $x_{t+1}$, Medusa head $k$ predicts token $x_{t+k+1}$ in parallel. Each head is a small residual block (a linear layer, a SiLU activation, and a residual connection) followed by a vocabulary projection.

The paper proposes two training recipes:

- **Medusa-1**: freezes the base LLM and trains only the new heads. This preserves the original model's weights and is quick to fine-tune.
- **Medusa-2**: trains the backbone and heads together, improving draft accuracy at the cost of extra training care.

At inference time, Medusa organizes the heads' top candidates into a sparse tree, verifies all paths at once with **tree attention**, and accepts continuations with either exact greedy matching or a threshold rule called **typical acceptance**.

## The method

Drag left and right to blend the base model's next-token distribution from confident (low entropy) to uncertain (high entropy). Watch the teal bars stay accepted when they clear the orange dashed threshold $\tau = \min(\epsilon, \delta e^{-H})$.

```p5
// @title Typical acceptance threshold vs distribution entropy
// @height 330
// @caption Drag left and right to shift between the confident and uncertain distributions.
function sketch(p, size) {
  var blend = 0.0;
  var pSharp = [0.85, 0.08, 0.04, 0.03];
  var pFlat = [0.35, 0.30, 0.20, 0.15];
  var eps = 0.09, delta = 0.3;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      blend = p.constrain(p.map(p.mouseX, 56, p.width - 28, 0.0, 1.0), 0.0, 1.0);
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 60, R = p.width - 28, T = 56, B = p.height - 54;
    var probs = [];
    var H = 0.0;
    for (var i = 0; i < 4; i++) {
      var v = (1.0 - blend) * pSharp[i] + blend * pFlat[i];
      probs.push(v);
      H -= v * Math.log(v);
    }
    var dyn = delta * Math.exp(-H);
    var thresh = Math.min(eps, dyn);
    var yMax = 1.0;
    function Y(val) { return B - (val / yMax) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 1.01; g += 0.25) { p.line(L, Y(g), R, Y(g)); }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    var slotW = (R - L) / 4;
    var barW = slotW * 0.56;
    var accCount = 0;
    for (var j = 0; j < 4; j++) {
      var ok = probs[j] > thresh;
      if (ok) accCount++;
      var bx = L + j * slotW + (slotW - barW) / 2;
      var by = Y(probs[j]);
      p.noStroke();
      if (ok) { p.fill(14, 140, 122); } else { p.fill(110, 118, 129); }
      p.rect(bx, by, barW, B - by, 4);
      p.fill(20, 24, 31);
      p.textSize(13);
      p.textAlign(p.CENTER, p.BOTTOM);
      p.text(probs[j].toFixed(2), bx + barW / 2, by - 4);
      p.textAlign(p.CENTER, p.TOP);
      p.text("Token " + (j + 1), bx + barW / 2, B + 8);
    }

    var ty = Y(thresh);
    p.stroke(255, 79, 31);
    p.strokeWeight(2);
    for (var sx = L; sx < R; sx += 12) { p.line(sx, ty, Math.min(R, sx + 7), ty); }

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 1.01; g += 0.25) { p.text(g.toFixed(2), L - 8, Y(g)); }
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("H = " + H.toFixed(3) + " | delta*exp(-H) = " + dyn.toFixed(3) + " | thresh = " + thresh.toFixed(3) + " | accepted: " + accCount + "/4", L + 4, 14);
    p.fill(255, 79, 31);
    p.text("orange line: min(0.09, 0.3 * exp(-H))", L + 4, 34);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    p.text("drag left (confident) to right (uncertain)", (L + R) / 2, B + 30);
  };
}
```

In a **tree attention** pass, each candidate token is placed in a flat sequence with a custom binary mask $M$. Entry $M_{ij}$ equals 1 only when node $j$ is node $i$ itself or an ancestor of node $i$ along the candidate tree (plus the shared prompt prefix). That lets one forward pass score every branch without duplicating shared prefixes.

When sampling rather than decoding greedily, strict rejection sampling can discard reasonable drafts. Medusa's **typical acceptance** rule accepts a drafted token $x$ if its original-model probability passes a floor that loosens when the model is uncertain:

$$
p_{\text{orig}}(x \mid \text{prefix}) > \min\!\big(\epsilon,\; \delta \exp(-H(p_{\text{orig}}))\big)
$$

Here $p_{\text{orig}}$ is the base model's next-token probability distribution, $H(p_{\text{orig}}) = -\sum_v p_{\text{orig}}(v) \ln p_{\text{orig}}(v)$ is its Shannon entropy (in nats), $\epsilon$ is a hard probability floor, and $\delta$ scales the entropy-dependent term. Medusa picks the longest accepted prefix across all candidate paths and falls back to the base head's own token if needed.

## The worked example

First inspect **tree attention** for $K = 2$ Medusa heads proposing two candidates each: `a`, `b` from head 1 and `c`, `d` from head 2. Combining them gives four paths (`root -> a -> c`, `root -> a -> d`, `root -> b -> c`, `root -> b -> d`). Evaluating those paths separately needs `4 * 3 = 12` token positions. Merging shared prefixes into a tree needs only `7` nodes (`root`, `a`, `b`, `a->c`, `a->d`, `b->c`, `b->d`), a **1.71x** position reduction before counting the shared prompt.

In the `7 x 7` ancestor mask, node `a->c` attends to `root`, `a`, and itself, never to `b` or `a->d`:

| Query node | root | a | b | a->c | a->d | b->c | b->d |
|---|---|---|---|---|---|---|---|
| root | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| a | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| b | 1 | 0 | 1 | 0 | 0 | 0 | 0 |
| a->c | 1 | 1 | 0 | 1 | 0 | 0 | 0 |
| a->d | 1 | 1 | 0 | 0 | 1 | 0 | 0 |
| b->c | 1 | 0 | 1 | 0 | 0 | 1 | 0 |
| b->d | 1 | 0 | 1 | 0 | 0 | 0 | 1 |

Next check **typical acceptance** on two illustrative four-token distributions with illustrative settings $\epsilon = 0.09$ and $\delta = 0.3$:

1. **Confident distribution** `[0.85, 0.08, 0.04, 0.03]`: entropy is $H = 0.574$, so $\delta e^{-H} = 0.169$. Taking $\min(0.09, 0.169)$ yields threshold `0.090`, accepting only **1** token (`0.85`).
2. **Uncertain distribution** `[0.35, 0.30, 0.20, 0.15]`: entropy rises to $H = 1.335$, so $\delta e^{-H} = 0.079$. The threshold drops to `0.079`, accepting all **4** tokens.

Finally, for an illustrative acceptance rate where head 1 is accepted with probability `0.70` and head 2 is accepted (given head 1 passed) with probability `0.50`, each step yields $1 + 0.70 + (0.70 \times 0.50) = 2.05$ tokens on average. If tree verification adds an illustrative `1.15x` step cost, net speedup is $2.05 / 1.15 = 1.78\times$.

## Try it in Python

This script prints the 7-node tree attention mask, tests typical acceptance on both distributions, and computes the illustrative speedup.

```python
import math
import numpy as np

# 1. Tree topology for K = 2 Medusa heads with top-2 candidates each.
nodes = ["root", "a", "b", "a->c", "a->d", "b->c", "b->d"]
parents = [-1, 0, 0, 1, 1, 2, 2]
n = len(nodes)

mask = np.zeros((n, n), dtype=int)
for i in range(n):
    cur = i
    while cur != -1:
        mask[i, cur] = 1
        cur = parents[cur]

print("=== Tree attention mask (7 nodes vs 4*3=12 separate positions) ===")
print("      " + " ".join(f"{name:>4s}" for name in nodes))
for i, name in enumerate(nodes):
    print(f"{name:>4s}: " + " ".join(f"{mask[i, j]:4d}" for j in range(n)))
print(f"Tree nodes: {n} | Unshared 4 paths x 3 tokens: {4 * 3} | Ratio: {(4 * 3) / n:.2f}x")

# 2. Typical acceptance rule (illustrative epsilon=0.09, delta=0.3)
eps, delta = 0.09, 0.3
cases = [
    ("Confident (low entropy)", np.array([0.85, 0.08, 0.04, 0.03])),
    ("Uncertain (high entropy)", np.array([0.35, 0.30, 0.20, 0.15])),
]

print(f"\n=== Typical acceptance (eps={eps}, delta={delta}) ===")
for label, probs in cases:
    H = -float(np.sum(probs * np.log(probs)))
    dyn = delta * math.exp(-H)
    thresh = min(eps, dyn)
    accepted = probs > thresh
    print(f"{label}: H={H:.3f}, delta*exp(-H)={dyn:.3f}, thresh={thresh:.3f}")
    print(f"  probs={probs.tolist()}  accepted={accepted.tolist()}  count={int(accepted.sum())}")

# 3. Illustrative step speedup calculation
p_head1_ok = 0.70
p_head2_ok_given_1 = 0.50
expected_tokens = 1.0 + p_head1_ok + (p_head1_ok * p_head2_ok_given_1)
verify_overhead = 1.15
print(f"\nExpected tokens per step: {expected_tokens:.2f}")
print(f"With {verify_overhead:.2f}x step cost -> speedup: {expected_tokens / verify_overhead:.2f}x")
```

## What to reproduce

To build a minimal Medusa prototype:

1. **Attach extra heads.** Add two or three small residual linear blocks on top of a frozen transformer's last hidden state, trained to predict tokens shifted by `t + 2`, `t + 3`, and so on.
2. **Construct a tree mask.** Merge candidate continuations sharing a prefix and verify that the tree-masked forward pass produces the exact same logits per node as running each branch independently.
3. **Compare acceptance rules.** Measure average accepted tokens per step and output quality under greedy exact match versus typical acceptance across a few $(\epsilon, \delta)$ pairs.

## Where the paper stops

Because every Medusa head reads the same hidden state $\mathbf{h}_t$ independently, heads cannot condition on which specific token an earlier head actually chose. That independence limits prediction accuracy as you look further ahead.

Also, typical acceptance trades exact distributional equivalence for higher throughput when sampling. Applications that strictly require the base model's exact sampling distribution must stick with greedy matching or lossless speculative verification.

### Where this shows up in LLMs

Multi-head speculative drafting and tree attention appear across modern inference engines and multi-token-prediction training recipes. Later systems build directly on Medusa's tree mask while making the draft step autoregressive so later heads can see earlier drafted tokens.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the 7-node tree attention mask from the worked example, which tokens can node a->c attend to among the tree nodes?",
      "options": [
        "All seven nodes in the tree",
        "Only root, a, and a->c",
        "Only a->c and b->c",
        "Only root and a->c, skipping a"
      ],
      "answer": 1,
      "explain": "Tree attention restricts each node to itself and its ancestors along its own branch. Siblings like a->d and unrelated branches like b are masked out."
    },
    {
      "q": "Why does Medusa attach K extra heads to the base model instead of using a separate draft model?",
      "options": [
        "To eliminate the need to obtain, align, and serve a second model alongside the target LLM",
        "To shrink the vocabulary size during inference",
        "To replace self-attention inside the base model",
        "To make each token require a separate GPU"
      ],
      "answer": 0,
      "explain": "A separate draft model adds deployment and tokenizer-alignment complexity. Medusa heads reuse the base model's hidden state directly."
    },
    {
      "q": "In the worked example with epsilon = 0.09 and delta = 0.3, how many tokens pass typical acceptance in the uncertain distribution [0.35, 0.30, 0.20, 0.15]?",
      "options": [
        "1 token",
        "2 tokens",
        "3 tokens",
        "4 tokens"
      ],
      "answer": 3,
      "explain": "High entropy (1.335) pushes delta * exp(-H) down to 0.079, below 0.09, so the threshold becomes 0.079. Every token probability exceeds 0.079, so all 4 pass."
    },
    {
      "q": "What is a key limitation of Medusa's parallel decoding heads?",
      "options": [
        "They cannot be used with greedy decoding",
        "They double the prompt prefix KV cache",
        "Each head predicts independently from the same hidden state, so later heads cannot condition on earlier drafted tokens",
        "They require training from scratch on web-scale corpora"
      ],
      "answer": 2,
      "explain": "Because Medusa heads run in parallel off h_t, head 2 does not know which token head 1 picked. That limits accuracy compared with autoregressive drafting."
    }
  ]
}
```
