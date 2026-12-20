---
title: "Constrained decoding and sampling controls"
summary: "Logit masking, temperature, top-k, and top-p reshape next-token probabilities to keep LLM outputs diverse, reliable, and valid against a schema."
---

At each decode step, a language model produces one raw score, called a **logit**, for every token in its vocabulary. Sampling controls decide how sharply or loosely the server chooses among those scores. Constrained decoding goes a step further by blocking any token that would violate a required format, such as a JSON schema.

Drag left and right across the chart below to change **temperature** from 0.3 to 2.5. Click the toggle button in the top right to switch the **schema mask** on and off, and watch the invalid tokens (`draft` and `unknown`) drop to zero while the legal tokens absorb their probability mass.

```p5
// @title Temperature and schema masking on logits
// @height 360
// @caption Drag horizontally to vary temperature. Click the mask button to block invalid tokens.
function sketch(p, size) {
  var temp = 1.0;
  var masked = false;
  var tokens = ["open", "draft", "pending", "closed", "held", "unknown"];
  var logits = [3.0, 2.6, 2.2, 1.2, 0.6, 0.4];
  var valid = [true, false, true, true, true, false];
  var btnX = 0, btnY = 14, btnW = 144, btnH = 30;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function probs() {
    var scaled = [], m = -1e9, exps = [], sum = 0, out = [], i;
    for (i = 0; i < logits.length; i++) {
      var v = (masked && !valid[i]) ? -1e9 : logits[i] / temp;
      scaled.push(v);
      if (v > m && !(masked && !valid[i])) { m = v; }
    }
    for (i = 0; i < scaled.length; i++) {
      var e = (masked && !valid[i]) ? 0 : Math.exp(scaled[i] - m);
      exps.push(e);
      sum += e;
    }
    for (i = 0; i < exps.length; i++) { out.push(sum > 0 ? exps[i] / sum : 0); }
    return out;
  }
  function updateTemp() {
    var left = 84;
    temp = 0.3 + p.constrain((p.mouseX - left) / (p.width - left - 28), 0, 1) * 2.2;
  }
  function inCanvas() {
    return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height;
  }
  p.mousePressed = function () {
    if (p.mouseX >= btnX && p.mouseX <= btnX + btnW && p.mouseY >= btnY && p.mouseY <= btnY + btnH) {
      masked = !masked;
      return;
    }
    if (inCanvas()) { updateTemp(); }
  };
  p.mouseDragged = function () { if (inCanvas()) { updateTemp(); } };
  p.draw = function () {
    p.background(250, 250, 251);
    var left = 84, right = p.width - 28, barAreaW = right - left, ps = probs();
    btnX = right - btnW;
    p.textSize(13);
    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("Temperature: " + temp.toFixed(2), 20, btnY + btnH / 2);
    if (masked) { p.stroke(14, 140, 122); p.fill(14, 140, 122); } else { p.stroke(255, 79, 31); p.fill(250, 250, 251); }
    p.strokeWeight(1.5);
    p.rect(btnX, btnY, btnW, btnH, 6);
    p.noStroke();
    if (masked) { p.fill(250, 250, 251); } else { p.fill(20, 24, 31); }
    p.textAlign(p.CENTER, p.CENTER);
    p.text(masked ? "Schema mask: on" : "Schema mask: off", btnX + btnW / 2, btnY + btnH / 2);
    var top = 66, rowH = 38;
    for (var i = 0; i < tokens.length; i++) {
      var y = top + i * rowH;
      p.textAlign(p.RIGHT, p.CENTER);
      if (valid[i]) { p.fill(20, 24, 31); } else { p.fill(110, 118, 129); }
      p.text(tokens[i], left - 10, y + 12);
      p.fill(20, 24, 31, 30);
      p.noStroke();
      p.rect(left, y + 2, barAreaW - 56, 20, 3);
      var w = (barAreaW - 56) * ps[i];
      if (!valid[i]) { p.fill(255, 79, 31); } else { p.fill(36, 70, 216); }
      if (w > 0.5) { p.rect(left, y + 2, w, 20, 3); }
      p.textAlign(p.LEFT, p.CENTER);
      p.fill(20, 24, 31);
      p.text((ps[i] * 100).toFixed(1) + "%", left + barAreaW - 48, y + 12);
    }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(3);
    p.line(left, p.height - 46, right, p.height - 46);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(left + ((temp - 0.3) / 2.2) * barAreaW, p.height - 46, 12);
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("Blue = allowed by schema, orange = blocked token", left, p.height - 20);
  };
}
```

## How sampling controls shape the distribution

Before choosing a token, a decoder transforms raw logits into a probability distribution using **softmax**, then applies one or more sampling rules.

**Temperature** scales every logit before softmax. Values below 1 stretch the gaps between logits, pushing probability mass onto the top candidates and making outputs more predictable. Values above 1 shrink the gaps, flattening the distribution so lower-ranked tokens are drawn more often. As temperature approaches zero, decoding collapses to greedy selection of the single highest logit.

**Top-$k$ sampling** keeps only the $k$ highest-scoring tokens and sets all others to zero before renormalizing. It trims the long tail of unlikely tokens, though a fixed $k$ can be too narrow when the model is uncertain and too wide when one token dominates.

**Top-$p$ (nucleus) sampling** adapts the candidate count to confidence. It sorts tokens from highest to lowest probability and keeps the smallest prefix whose cumulative probability is at least $p$. When one token holds 90% probability and $p = 0.85$, only that token remains. When probability is spread across many words, the nucleus widens automatically.

## Constrained decoding and order of operations

Sampling controls reshape probabilities, but they never forbid a syntactically broken token. If a JSON field only accepts specific enum values, a low-temperature sample can still pick a plausible synonym outside the allowed list.

**Constrained decoding** enforces structure during generation. A parser tracks the current state of the output: a finite-state machine handles regular expressions and enums, while a pushdown automaton (a stack-based parser) handles nested structures such as JSON objects and arrays. At each step, the decoder checks which vocabulary tokens can legally follow the current prefix and sets every illegal token's logit to $-\infty$. Softmax assigns those blocked tokens probability exactly zero, and the surviving legal tokens renormalize so their probabilities sum to 1.

**Apply the mask before truncation.** Running top-$k$ or top-$p$ on unconstrained logits can discard valid tokens in favor of higher-scoring invalid ones. In extreme cases, the mask then leaves zero surviving candidates, or forces greedy selection on the single valid token that happened to rank near the top.

Constraint enforcement also carries a runtime cost. Scanning a large vocabulary against a parser at every decode step adds CPU latency. Serving engines keep this overhead small by precompiling transition bitmasks per parser state and caching masks across tokens that share a prefix. Finally, remember the boundary of what a mask can promise: grammar constraints guarantee valid syntax, not true or sensible values inside that syntax.

## The formulas

With raw logits $z_i$, temperature $T > 0$, and constraint mask $m_i$ ($m_i = 0$ if token $i$ is legal, and $m_i = -\infty$ otherwise), the masked softmax probability of token $i$ is:

$$
p_i = \frac{\exp\!\left((z_i + m_i) / T\right)}{\sum_j \exp\!\left((z_j + m_j) / T\right)}
$$

Here $j$ runs over all tokens in the vocabulary. Subtracting $\max_j (z_j + m_j)/T$ before taking exponentials leaves the probabilities unchanged while preventing numerical overflow.

For top-$p$ sampling on the masked probabilities, sort tokens descending as $p_{(1)} \ge p_{(2)} \ge \dots$ and keep the smallest prefix $S_p$ meeting the threshold:

$$
S_p = \min \left\{ S : \sum_{i \in S} p_{(i)} \ge p \right\}
$$

Every token outside $S_p$ receives probability zero, and each surviving token probability is divided by $\sum_{i \in S_p} p_i$ so the distribution sums to 1 again.

## The worked example

All logits below are **illustrative** scores for a six-token slice of a vocabulary right after the prefix `{"status": "`, where a JSON schema allows only `open`, `pending`, `closed`, and `held`. The tokens `draft` and `unknown` are illegal.

| Token | Logit $z_i$ | Schema | $T = 1.0$ (open) | $T = 0.5$ (open) | $T = 2.0$ (open) | Masked $T = 1.0$ |
|---|---|---|---|---|---|---|
| `open` | 3.0 | valid | 0.408 | 0.591 | 0.288 | 0.586 |
| `draft` | 2.6 | blocked | 0.274 | 0.266 | 0.236 | 0.000 |
| `pending` | 2.2 | valid | 0.183 | 0.119 | 0.193 | 0.263 |
| `closed` | 1.2 | valid | 0.067 | 0.016 | 0.117 | 0.097 |
| `held` | 0.6 | valid | 0.037 | 0.005 | 0.087 | 0.053 |
| `unknown` | 0.4 | blocked | 0.030 | 0.003 | 0.079 | 0.000 |

Notice how temperature reshapes the unconstrained distribution: halving $T$ to 0.5 lifts `open` from 0.408 to 0.591, while doubling $T$ to 2.0 pulls it down to 0.288 and lifts `unknown` from 0.030 to 0.079.

When the schema mask runs at $T = 1.0$, it eliminates `draft` and `unknown`, which together held 0.304 (30.4%) of the unconstrained probability mass. Renormalizing over the four valid tokens pushes `open` to 0.586, `pending` to 0.263, `closed` to 0.097, and `held` to 0.053.

Next, apply **top-$p$ = 0.85 after masking**:

1. Start with `open` (0.586). Cumulative mass is 0.586, below 0.85.
2. Add `pending` (0.263). Unrounded cumulative mass is **0.8499**, still just below 0.85.
3. Add `closed` (0.097). Cumulative mass reaches **0.947**, crossing the threshold.
4. Drop `held` and renormalize the three survivors by dividing by 0.947: `open` becomes **0.619**, `pending` becomes **0.278**, and `closed` becomes **0.102**.

Now compare the **wrong order**: apply top-$k = 2$ *before* the schema mask. The top two unconstrained tokens are `open` and `draft`. When the schema mask then blocks `draft`, only `open` survives, accidentally throwing away `pending`, `closed`, and `held` and collapsing sampling into greedy decoding.

## Code

This script reproduces every column of the table, the top-$p$ cutoff after masking, and the ordering bug.

```python
import numpy as np

tokens = ["open", "draft", "pending", "closed", "held", "unknown"]
logits = np.array([3.0, 2.6, 2.2, 1.2, 0.6, 0.4])
valid = np.array([True, False, True, True, True, False])

def softmax(z, temp=1.0, mask=None):
    scaled = z / temp
    if mask is not None:
        scaled = np.where(mask, scaled, -np.inf)
    shifted = scaled - np.max(scaled)
    exp_v = np.exp(shifted)
    return exp_v / np.sum(exp_v)

p_u1 = softmax(logits, temp=1.0)
p_u05 = softmax(logits, temp=0.5)
p_u20 = softmax(logits, temp=2.0)
p_m1 = softmax(logits, temp=1.0, mask=valid)

print("Unconstrained T=1.0 / T=0.5 / T=2.0 / Masked T=1.0:")
for t, a, b, c, d in zip(tokens, p_u1, p_u05, p_u20, p_m1):
    print(f"  {t:>8}: {round(float(a), 3)} / {round(float(b), 3)} / {round(float(c), 3)} / {round(float(d), 3)}")
print("blocked mass before mask:", round(float(p_u1[~valid].sum()), 3))

# Top-p = 0.85 applied AFTER masking
order = np.argsort(-p_m1)
cum = 0.0
keep = []
for idx in order:
    keep.append(idx)
    cum += p_m1[idx]
    if cum >= 0.85:
        break
kept_mass = p_m1[keep].sum()
print("open+pending unrounded:", round(float(p_m1[0] + p_m1[2]), 4))
print("top-p kept:", [tokens[i] for i in keep], "pre-renorm mass:", round(float(kept_mass), 3))
for i in keep:
    print(f"  {tokens[i]:>8}: renorm p={round(float(p_m1[i] / kept_mass), 3)}")

# Naive order: top-k = 2 BEFORE masking
top2 = np.argsort(-p_u1)[:2]
print("top-2 unconstrained:", [tokens[i] for i in top2])
print("valid left after naive order:", [tokens[i] for i in top2 if valid[i]])
```

## Where this shows up in LLMs

Structured output APIs and tool-calling endpoints rely on constrained decoding so downstream code can parse model replies reliably without fragile retry loops. Serving engines compile JSON schemas or regular expressions into state machines that emit token bitmasks in parallel with GPU forward passes. Extraction, classification, and code tasks typically pair low temperature with strict masks, while open-ended writing uses higher temperatures and top-$p$ sampling without rigid grammar limits. Even with masking enabled, production pipelines still validate outputs for semantic accuracy and policy rules.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What happens when you lower sampling temperature from 1.0 to 0.5 before applying softmax?",
      "options": [
        "All token probabilities become equal",
        "Illegal tokens are automatically masked out",
        "Gaps between logits widen, concentrating probability on higher-scoring tokens",
        "The total sum of probabilities drops below 1"
      ],
      "answer": 2,
      "explain": "Dividing logits by T = 0.5 doubles every difference before exponentiation, so top tokens absorb more mass. Softmax always sums to 1 and does not enforce syntax rules."
    },
    {
      "q": "Why should a grammar or schema mask be applied before top-k or top-p truncation?",
      "options": [
        "Truncating first can discard valid tokens in favor of higher-scoring illegal tokens",
        "Top-p cannot run on distributions that sum to 1",
        "Masking only works after greedy selection finishes",
        "Truncating first slows down GPU matrix multiplication"
      ],
      "answer": 0,
      "explain": "If illegal tokens sit near the top of the unconstrained scores, top-k or top-p keeps them and drops legal alternatives. Masking afterward removes the illegal ones and leaves too few valid choices."
    },
    {
      "q": "In the worked example, why is 'closed' kept when top-p = 0.85 runs after the schema mask?",
      "options": [
        "Because 'closed' has the second-highest logit",
        "Because 'draft' is kept in the nucleus",
        "Because top-p always keeps at least three tokens",
        "Because 'open' and 'pending' sum to 0.8499, just below 0.85"
      ],
      "answer": 3,
      "explain": "The nucleus takes the smallest prefix whose cumulative probability is at least 0.85. Since 0.586 + 0.263 is 0.8499 (unrounded), 'closed' (0.097) is added to reach 0.947 before renormalizing."
    },
    {
      "q": "What guarantee does schema-based constrained decoding provide, and what does it not provide?",
      "options": [
        "It guarantees factual accuracy, but not valid JSON syntax",
        "It guarantees valid syntax against the schema, not factual or semantic correctness",
        "It guarantees zero latency overhead during decode",
        "It guarantees uniform diversity across every valid token"
      ],
      "answer": 1,
      "explain": "A mask blocks tokens that break parser rules, ensuring valid syntax. It cannot verify whether the chosen valid value (such as 'open' vs 'closed') is true for the user's case."
    }
  ]
}
```
