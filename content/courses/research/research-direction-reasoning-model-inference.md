---
title: "Research direction: reasoning-model inference"
summary: "Test-time compute trades longer token chains and parallel sampling for accuracy, making budget allocation and early stopping the central serving problems."
---

Reasoning models improve accuracy on hard tasks by spending extra tokens at inference time, either generating longer step-by-step traces or sampling several independent attempts and aggregating them. That shift moves the serving bottleneck away from prompt encoding and toward long, variable-length decoding chains. **Reasoning-model inference** studies how to turn extra generated tokens into reliable accuracy gains without letting latency and memory cost grow unchecked.

Drag left and right across the plot below to vary the **sample budget** $k$ (odd integers from $1$ to $15$) for an illustrative binary problem where a single reasoning trace succeeds with probability $p = 0.65$. Compare **pass@k** (cobalt, at least one trace is right) against **majority voting** (teal, more than half agree) and a harder problem with $p = 0.45$ (orange), where blind voting actually loses accuracy as $k$ grows.

```p5
// @title Majority vote vs pass@k across sample budgets
// @height 340
// @caption Drag left and right to change sample count k from 1 to 15 and inspect token cost.
function sketch(p, size) {
  var kSel = 5;
  var ks = [1, 3, 5, 7, 9, 11, 13, 15];
  function comb(n, r) {
    var num = 1, den = 1, i;
    for (i = 1; i <= r; i++) { num *= (n - i + 1); den *= i; }
    return num / den;
  }
  function maj(k, prob) {
    var sum = 0, start = Math.floor(k / 2) + 1, i;
    for (i = start; i <= k; i++) {
      sum += comb(k, i) * Math.pow(prob, i) * Math.pow(1 - prob, k - i);
    }
    return sum;
  }
  function passK(k, prob) { return 1 - Math.pow(1 - prob, k); }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width) {
      var idx = p.constrain(Math.round(p.map(p.mouseX, 56, p.width - 28, 0, ks.length - 1)), 0, ks.length - 1);
      kSel = ks[idx];
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var left = 64, right = p.width - 28, top = 54, bottom = p.height - 54;
    function xFor(k) { return left + ((k - 1) / 14) * (right - left); }
    function yFor(v) { return bottom - v * (bottom - top); }
    var g, i;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (g = 0; g <= 10; g += 2) { p.line(left, yFor(g / 10), right, yFor(g / 10)); }
    var series = [
      { col: p.color(36, 70, 216), fn: function (k) { return passK(k, 0.65); } },
      { col: p.color(14, 140, 122), fn: function (k) { return maj(k, 0.65); } },
      { col: p.color(255, 79, 31), fn: function (k) { return maj(k, 0.45); } }
    ];
    for (var s = 0; s < series.length; s++) {
      p.stroke(series[s].col);
      p.strokeWeight(2.5);
      p.noFill();
      p.beginShape();
      for (i = 0; i < ks.length; i++) { p.vertex(xFor(ks[i]), yFor(series[s].fn(ks[i]))); }
      p.endShape();
    }
    var bx = xFor(kSel);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1.5);
    p.line(bx, top, bx, bottom);
    p.noStroke();
    var pVal = passK(kSel, 0.65), m65 = maj(kSel, 0.65), m45 = maj(kSel, 0.45);
    p.fill(36, 70, 216); p.circle(bx, yFor(pVal), 9);
    p.fill(14, 140, 122); p.circle(bx, yFor(m65), 9);
    p.fill(255, 79, 31); p.circle(bx, yFor(m45), 9);
    p.stroke(20, 24, 31);
    p.strokeWeight(1);
    p.line(left, bottom, right, bottom);
    p.line(left, top, left, bottom);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 10; g += 2) { p.text((g * 10) + "%", left - 8, yFor(g / 10)); }
    p.textAlign(p.CENTER, p.TOP);
    for (i = 0; i < ks.length; i++) { p.text(ks[i], xFor(ks[i]), bottom + 6); }
    p.text("Sample budget k (traces, 400 tokens each)", (left + right) / 2, bottom + 28);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("k = " + kSel + " (" + (kSel * 400) + " gen tokens)", left, 14);
    p.textAlign(p.RIGHT, p.TOP);
    p.fill(36, 70, 216);
    p.text("pass@k " + Math.round(pVal * 100) + "%  maj(.65) " + Math.round(m65 * 100) + "%  maj(.45) " + Math.round(m45 * 100) + "%", right, 14);
  };
}
```

## Existing work and established algorithms

This section separates **published results** from **proposed ideas** and **unverified hypotheses**.

**Published results.** Prompting a model to emit intermediate steps before giving an answer substantially raises accuracy on arithmetic and multi-step reasoning (Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models", 2022). Sampling several independent reasoning chains and taking the majority answer improves reliability further (Wang et al., "Self-Consistency Improves Chain of Thought Reasoning in Language Models", 2023). Searching over branched intermediate steps lets a model backtrack from dead ends instead of committing to one greedy path (Yao et al., "Tree of Thoughts: Deliberate Problem Solving with Large Language Models", 2023).

Three serving patterns support these methods today:

- **Prefix KV-cache sharing**, which computes the prompt once and shares its keys and values across all parallel reasoning traces.
- **Consensus-based early stopping**, which cancels remaining traces as soon as enough votes agree on a single answer.
- **Verifier-guided reranking**, which scores completed or partial traces with a separate reward model or deterministic checker instead of blind voting.

## Open problems and hypotheses

Long reasoning chains often exhibit heavy-tailed lengths: easy prompts stop quickly, while a small fraction of loops run to the context limit and dominate batch latency. Moreover, a single wrong reasoning pattern can appear more often than the right answer, causing majority voting to reinforce errors as sampling grows.

- **Proposed idea (unverified hypothesis):** Lightweight confidence estimators trained on early hidden states could route easy prompts to single-trace decoding and reserve multi-trace search for uncertain items, lowering mean latency at fixed accuracy.
- **Proposed idea (unverified hypothesis):** Detecting repeated reasoning steps inside a decode loop and switching to a fresh branch could cut wasted tokens without harming final answer quality.
- **Open problem:** No general analytical law predicts when extra sequential thinking tokens beat spending the same token budget on parallel independent traces.

## The formula

For a simplified binary task where each independent trace is correct with probability $p$ (and otherwise chooses one dominant wrong answer), majority-vote accuracy over odd $k$ traces, `pass@k`, and total generated tokens at mean trace length $L_{\text{think}}$ are:

$$
P_{\text{maj}}(k, p) = \sum_{i = \lfloor k/2 \rfloor + 1}^{k} \binom{k}{i} p^i (1 - p)^{k - i}, \qquad P_{\text{pass@}k} = 1 - (1 - p)^k, \qquad T_{\text{gen}} = k \cdot L_{\text{think}}
$$

Here $k$ is the number of sampled traces, $\binom{k}{i}$ counts ways to get exactly $i$ correct traces, $P_{\text{maj}}$ is the chance that strictly more than half agree on the right answer, and $T_{\text{gen}}$ excludes the shared prompt length.

## The worked example

The numbers below are illustrative. Take $L_{\text{think}} = 400$ generated tokens per trace and a shared prompt of $200$ tokens:

| Budget $k$ | Gen tokens | `maj` ($p = 0.65$) | `pass@k` ($p = 0.65$) | `maj` ($p = 0.45$) |
|---|---|---|---|---|
| 1 | 400 | 0.650 | 0.650 | 0.450 |
| 3 | 1,200 | 0.718 | 0.957 | 0.425 |
| 5 | 2,000 | 0.765 | 0.995 | 0.407 |
| 9 | 3,600 | 0.828 | 1.000 | 0.379 |
| 15 | 6,000 | 0.887 | 1.000 | 0.346 |

When $p = 0.65$, raising $k$ from $1$ to $5$ multiplies generated tokens by $5\times$ but improves majority accuracy by $0.115$ (to $0.765$). When $p = 0.45$, majority accuracy actually falls from $0.450$ to $0.346$ at $k = 15$, even though `pass@k` reaches $1.000$.

Now simulate $200$ illustrative problems (seed `0`): $80$ easy ($p = 0.90$), $80$ medium ($p = 0.65$), and $40$ hard ($p = 0.35$), capped at $k = 5$ traces. Stopping as soon as either outcome hits $3$ votes matches `fixed_k5` exactly (`0.715` accuracy) while cutting mean generated tokens from `2000.0` down to `1514.0` (`mean_k = 3.79`). Stopping at $2$ votes cuts mean generated tokens further to `946.0` (`mean_k = 2.37`), with accuracy slipping to `0.695` and efficiency rising from `0.357` to `0.735` accuracy per thousand generated tokens.

## Code

This script reproduces the scaling table and the 200-problem early-stopping simulation.

```python
import math
import numpy as np

def maj_prob(k, p):
    half = k // 2 + 1
    return sum(math.comb(k, i) * (p ** i) * ((1.0 - p) ** (k - i)) for i in range(half, k + 1))

def pass_at_k(k, p):
    return 1.0 - ((1.0 - p) ** k)

print("=== Analytical scaling ===")
for p in (0.65, 0.45):
    print(f"p = {p}")
    for k in (1, 3, 5, 7, 9, 15):
        print(f"  k={k:>2}: maj={round(maj_prob(k, p), 3)}, pass@k={round(pass_at_k(k, p), 3)}, tokens={k*400}")

probs = np.array([0.90] * 80 + [0.65] * 80 + [0.35] * 40)
tokens_per_trace = 400
prompt_tokens = 200
max_k = 5

rng = np.random.default_rng(0)
outcomes = rng.random((len(probs), max_k)) < probs[:, None]

def simulate(target_votes=None):
    correct_count = 0
    total_traces = 0
    for row in outcomes:
        yes = 0
        no = 0
        for ok in row:
            total_traces += 1
            if ok:
                yes += 1
            else:
                no += 1
            if target_votes is not None and (yes >= target_votes or no >= target_votes):
                break
        if yes > no:
            correct_count += 1
    n = len(outcomes)
    acc = correct_count / n
    mean_k = total_traces / n
    mean_gen_tok = mean_k * tokens_per_trace
    mean_total_tok = prompt_tokens + mean_gen_tok
    eff = acc / (mean_gen_tok / 1000.0)
    return acc, mean_k, mean_gen_tok, mean_total_tok, eff

print("\n=== 200-problem simulation ===")
single_acc = float(outcomes[:, 0].mean())
print(f"single_trace (k=1): acc={round(single_acc, 3)}, mean_k=1.0, gen_tok=400.0, acc_per_1k_gen={round(single_acc / 0.4, 3)}")
for label, tv in [("fixed_k5", None), ("early_stop_3votes", 3), ("early_stop_2votes", 2)]:
    acc, mean_k, gen_tok, tot_tok, eff = simulate(target_votes=tv)
    print(f"{label}: acc={round(acc, 3)}, mean_k={round(mean_k, 2)}, gen_tok={round(gen_tok, 1)}, tot_tok={round(tot_tok, 1)}, acc_per_1k_gen={round(eff, 3)}")
```

## Implementation, benchmarks, and reproducibility

Evaluate reasoning inference policies along a **Pareto curve of accuracy versus total generated tokens**, not accuracy alone. Report mean and p99 latency, KV-cache peak memory, token budget distribution (including truncated loops), and accuracy split by difficulty tier. Fix sampling temperature, top-p, random seeds, prompt formatting, and answer-extraction rules across baselines. Good open contributions include trace-length predictors, verifier-aware cancellation rules, and KV-cache eviction policies tuned for long branching trees.

## Where this shows up in LLMs

Code synthesis, theorem proving, and multi-step math assistants all rely on extra inference-time tokens when a single forward pass falls short. In production serving stacks, parallel sampling shares the prompt KV cache, while continuous batching and early cancellation prevent easy queries from waiting behind the longest reasoning chain.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the binary scaling table, what happens to majority-vote accuracy as k grows from 1 to 15 when single-trace accuracy is p = 0.45?",
      "options": [
        "It climbs toward 1.000",
        "It falls from 0.450 to 0.346 while pass@k reaches 1.000",
        "It stays fixed at 0.450",
        "It equals pass@k at every value of k"
      ],
      "answer": 1,
      "explain": "When the wrong answer is more likely than the right one (p < 0.5), adding more blind votes amplifies the error. A reliable verifier could still exploit the high pass@k."
    },
    {
      "q": "Why does early stopping at 3 votes in the 200-problem simulation match fixed k = 5 accuracy identically?",
      "options": [
        "It runs 5 traces on every problem anyway",
        "It changes the sampling temperature after trace 3",
        "It removes all hard problems from the evaluation",
        "Once either outcome has 3 votes out of 5, the remaining 2 traces cannot change the majority winner"
      ],
      "answer": 3,
      "explain": "A majority of 5 is 3 votes. Stopping once a side hits 3 guarantees the exact same decision while saving 24.3% of generated tokens (1514.0 vs 2000.0)."
    },
    {
      "q": "Which serving mechanism avoids recomputing the prompt across k parallel reasoning traces?",
      "options": [
        "Prefix KV-cache sharing",
        "Disabling causal masking",
        "Raising the batch size limit to 1",
        "Setting sampling temperature to zero"
      ],
      "answer": 0,
      "explain": "All k traces start from the same prompt, so its keys and values can be computed once and reused by every branch."
    },
    {
      "q": "Why should reasoning-model evaluations plot accuracy against total generated tokens rather than reporting accuracy alone?",
      "options": [
        "Token counts determine the tokenizer vocabulary size",
        "Accuracy cannot be measured on coding tasks",
        "A method that gains 2 points by spending 5x more tokens can be strictly worse under a fixed latency or compute budget",
        "Generated tokens never affect serving memory"
      ],
      "answer": 2,
      "explain": "Comparing accuracy at matched compute reveals whether a decoding policy actually improves efficiency instead of simply buying points with extra tokens."
    }
  ]
}
```
