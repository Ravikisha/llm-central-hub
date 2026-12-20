---
title: "Self-consistency and reflection"
summary: "Self-consistency votes across parallel reasoning paths; reflection critiques and revises one path across sequential rounds to fix errors."
---

A single reasoning pass can slip on a small arithmetic step or forget a constraint. Running the model more than once lets you spend extra test-time compute to catch mistakes. Two common patterns do this in opposite ways: self-consistency runs independent attempts in parallel and votes, while reflection revises one attempt step by step using feedback.

Drag left and right in the sketch below to change $p$, the chance that a single sampled path reaches the right answer. Watch how the majority-vote curves for $k = 5$ and $k = 11$ bend around the vertical dashed line at $p = 0.5$. Above 0.5, extra samples push accuracy upward. Below 0.5, voting actually makes the system less accurate.

```p5
// @title Majority vote accuracy vs single-path accuracy
// @height 340
// @caption Drag left and right to move single-path accuracy p between 0.2 and 0.9.
function sketch(p, size) {
  var singleP = 0.6;
  function comb(n, r) {
    var res = 1;
    for (var i = 1; i <= r; i++) { res = res * (n - r + i) / i; }
    return res;
  }
  function maj(k, prob) {
    var need = Math.floor((k + 1) / 2);
    var sum = 0;
    for (var j = need; j <= k; j++) {
      sum += comb(k, j) * Math.pow(prob, j) * Math.pow(1 - prob, k - j);
    }
    return sum;
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    singleP = p.constrain(p.map(p.mouseX, 56, p.width - 24, 0.2, 0.9), 0.2, 0.9);
  };
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      singleP = p.constrain(p.map(p.mouseX, 56, p.width - 24, 0.2, 0.9), 0.2, 0.9);
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 24, T = 28, B = p.height - 48;
    function X(v) { return L + v * (R - L); }
    function Y(v) { return B - v * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) {
      var gv = g * 0.25;
      p.line(L, Y(gv), R, Y(gv));
      p.line(X(gv), T, X(gv), B);
    }
    p.stroke(255, 79, 31);
    p.strokeWeight(1.5);
    p.line(X(0.5), T, X(0.5), B);

    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    var ks = [1, 5, 11];
    var cols = [p.color(110, 118, 129), p.color(36, 70, 216), p.color(14, 140, 122)];
    for (var c = 0; c < ks.length; c++) {
      p.stroke(cols[c]);
      p.strokeWeight(c === 0 ? 2 : 3);
      var px = X(0), py = Y(maj(ks[c], 0));
      for (var s = 0.02; s <= 1.001; s += 0.02) {
        var nx = X(Math.min(s, 1)), ny = Y(maj(ks[c], Math.min(s, 1)));
        p.line(px, py, nx, ny);
        px = nx; py = ny;
      }
      p.noStroke();
      p.fill(cols[c]);
      p.circle(X(singleP), Y(maj(ks[c], singleP)), 9);
    }

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 4; g++) { p.text((g * 0.25).toFixed(2), L - 8, Y(g * 0.25)); }
    p.textAlign(p.CENTER, p.TOP);
    for (g = 0; g <= 4; g++) { p.text((g * 0.25).toFixed(2), X(g * 0.25), B + 6); }
    p.text("Single-path accuracy p", (L + R) / 2, B + 26);

    p.textAlign(p.LEFT, p.CENTER);
    p.fill(20, 24, 31);
    p.text("p = " + singleP.toFixed(2), L + 12, T + 12);
    p.fill(110, 118, 129);
    p.text("k=1: " + maj(1, singleP).toFixed(3), L + 12, T + 30);
    p.fill(36, 70, 216);
    p.text("k=5: " + maj(5, singleP).toFixed(3), L + 12, T + 48);
    p.fill(14, 140, 122);
    p.text("k=11: " + maj(11, singleP).toFixed(3), L + 12, T + 66);
  };
}
```

## Two ways to spend test-time compute

**Self-consistency**, proposed by Wang et al., "Self-Consistency Improves Chain of Thought Reasoning in Language Models" (2023), builds on a simple observation: a hard problem often has several valid reasoning paths that arrive at the same answer, while careless mistakes scatter across different wrong answers. Instead of decoding greedily once, you sample $k$ independent chains at a non-zero temperature, extract only the final answer from each, and pick the most frequent answer.

Because the $k$ paths do not depend on each other, they can run in parallel. Latency stays close to a single generation, though total token usage scales linearly with $k$. Self-consistency works best when errors are mostly random slips and the answer is easy to normalize for voting, such as a number, label, or short expression.

**Reflection** (also called iterative refinement) runs sequentially. A model produces a draft, a critic or external tool inspects it and writes concrete feedback, and the model revises its draft. Two well-known versions are Self-Refine (Madaan et al., "Self-Refine: Iterative Refinement with Self-Feedback", 2023) and Reflexion (Shinn et al., "Reflexion: Language Agents with Verbal Reinforcement Learning", 2023), which stores verbal reflections in memory across episodes so an agent avoids repeating the same mistake.

Reflection shines when tasks have open-ended outputs (essays, code, plans) where exact-match voting makes little sense, or when an external checker (a compiler, unit tests, a schema validator) provides reliable error messages. Its main weakness is blind spots: if the model critiques itself with no external signal, it can talk itself out of a correct draft or repeat the same flaw politely.

## The majority-vote formula

For a yes-or-no task with an odd number $k$ of independent samples, each right with probability $p$, majority vote succeeds whenever at least $(k + 1) / 2$ samples are right:

$$
P_{\text{maj}}(k, p) = \sum_{j=(k+1)/2}^{k} \binom{k}{j} p^{j} (1 - p)^{k - j}
$$

Here $\binom{k}{j}$ counts how many ways exactly $j$ of the $k$ paths can be right, $p^{j}$ is the chance those $j$ paths succeed, and $(1 - p)^{k - j}$ is the chance the rest fail. Summing from $(k + 1) / 2$ to $k$ covers every majority outcome.

## The worked example

First, compute the exact binary majority-vote accuracy across four values of $p$ and four odd sample counts $k$:

| $p$ | $k = 1$ | $k = 3$ | $k = 5$ | $k = 11$ |
|---|---|---|---|---|
| 0.40 | 0.400 | 0.352 | 0.317 | 0.247 |
| 0.50 | 0.500 | 0.500 | 0.500 | 0.500 |
| 0.60 | 0.600 | 0.648 | 0.683 | 0.753 |
| 0.70 | 0.700 | 0.784 | 0.837 | 0.922 |

Notice the symmetry around $p = 0.50$. At $p = 0.60$, sampling 11 paths raises accuracy by 15.3 percentage points (from 0.600 to 0.753). At $p = 0.40$, the same 11 paths pull accuracy down from 0.400 to 0.247, because the wrong answer is already the more likely outcome.

Now trace an illustrative 5-sample self-consistency run on "What is 15% of 80 plus 6?" Three paths calculate `18` using different valid methods, one forgets `+ 6` and says `12`, and one miscalculates `0.15 * 80 = 14` and says `20`. The vote tally is `{18: 3, 12: 1, 20: 1}`, so `18` wins with 3 of 5 votes (0.60).

Compare the token budget (all counts illustrative). Five parallel samples of 200 input tokens and 180 output tokens each spend $5 \times 380 = 1,900$ tokens total. A 3-round reflection loop carries prior drafts and feedback forward in context:

- Round 1: 200 input + 180 draft + 90 feedback = 470 tokens.
- Round 2: 470 input + 170 revised draft + 80 feedback = 720 tokens.
- Round 3: 720 input + 160 final draft + 70 check = 950 tokens.

The 3-round reflection loop totals $470 + 720 + 950 = 2,140$ tokens, which is 1.126 times the 5-sample vote, and each round must wait for the previous round to finish.

## Code

This script computes the binomial majority-vote table, tallies the 5-sample trace, and compares the two token budgets.

```python
import math

def majority_prob(k, p):
    need = (k + 1) // 2
    total = 0.0
    for j in range(need, k + 1):
        total += math.comb(k, j) * (p ** j) * ((1 - p) ** (k - j))
    return total

print("Majority vote accuracy (binary, independent samples):")
for p in (0.40, 0.50, 0.60, 0.70):
    row = [f"k={k}: {majority_prob(k, p):.3f}" for k in (1, 3, 5, 11)]
    print(f"  p={p:.2f} -> " + ", ".join(row))

samples = [
    ("path 1", "0.15 * 80 = 12, 12 + 6 = 18", 18),
    ("path 2", "10% of 80 is 8, 5% is 4, 8 + 4 + 6 = 18", 18),
    ("path 3", "0.15 * 80 = 12, forgot + 6", 12),
    ("path 4", "0.15 * 80 = 14, 14 + 6 = 20", 20),
    ("path 5", "80 * 15 / 100 = 12, 12 + 6 = 18", 18),
]
counts = {}
for _, _, ans in samples:
    counts[ans] = counts.get(ans, 0) + 1
winner = max(counts, key=counts.get)
print("\nSelf-consistency counts:", counts)
print(f"Winner: {winner} ({counts[winner]}/{len(samples)} = {counts[winner]/len(samples):.2f})")

sc_tokens = 5 * (200 + 180)
rounds = [
    (200, 180, 90),
    (470, 170, 80),
    (720, 160, 70),
]
ref_tokens = sum(p + d + f for p, d, f in rounds)
print(f"\nSelf-consistency tokens: {sc_tokens}")
print(f"Reflection tokens: {ref_tokens}, per round: {[p + d + f for p, d, f in rounds]}")
print(f"Reflection / SC ratio: {ref_tokens / sc_tokens:.3f}")
```

## Where this shows up in LLMs

Evaluation harnesses and production pipelines often combine both ideas. Consensus sampling (sometimes paired with a learned reward model instead of plain majority vote) boosts accuracy on math and classification benchmarks with low latency overhead. Coding agents rely heavily on reflection grounded in real execution: run the tests, read the traceback, patch the file, and repeat until the tests pass or a round cap stops the loop.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In a binary task with independent samples where each path is right 40% of the time (p = 0.40), what happens as you increase k from 1 to 11?",
      "options": [
        "Accuracy rises toward 0.600",
        "Accuracy stays fixed at 0.400",
        "Accuracy drops from 0.400 to 0.247",
        "Accuracy jumps to 0.500"
      ],
      "answer": 2,
      "explain": "Because 0.40 is below 0.50, the wrong answer is more likely than the right one. Majority voting amplifies the more likely outcome, pushing accuracy down to 0.247 at k = 11."
    },
    {
      "q": "Why does the 3-round reflection loop cost more tokens per round than the previous round in the worked example?",
      "options": [
        "Each new round appends the earlier draft and feedback into the input context",
        "Reflection always doubles the model size",
        "Self-consistency shares tokens across parallel requests",
        "Critics cannot read short prompts"
      ],
      "answer": 0,
      "explain": "Sequential revision carries forward the original prompt, prior attempts, and critique text, so the input grows from 200 to 470 to 720 tokens across the three rounds."
    },
    {
      "q": "When is reflection usually stronger than self-consistency?",
      "options": [
        "When the output is a single number and you need minimal wall-clock latency",
        "When an automated tool such as a test suite can give concrete error feedback on open-ended output",
        "When you have no way to check whether a draft is good or bad",
        "When errors are purely random sampling noise on a yes-or-no question"
      ],
      "answer": 1,
      "explain": "Exact-match voting struggles on open-ended code or prose, while a concrete verifier gives reflection a reliable signal to fix mistakes across rounds."
    },
    {
      "q": "What is the main risk of self-reflection when there is no external verifier?",
      "options": [
        "It prevents the model from reading the prompt",
        "It forces all samples to run in parallel",
        "It requires an odd number of rounds",
        "The critic can miss the same blind spot as the drafter or talk the model out of a correct answer"
      ],
      "answer": 3,
      "explain": "Without grounded feedback from a tool or checker, a model judging its own output shares the same biases that caused the original mistake."
    }
  ]
}
```
