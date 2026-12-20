---
title: "Capstone: evaluation harness"
summary: "Build a repeatable evaluation harness with deterministic graders, paired comparisons, uncertainty checks, and regression gates."
---

Teams routinely ship worse prompts because they judge changes on five favorite examples by eye. In this capstone, you build a repeatable evaluation harness that versions test cases, scores outputs with clear graders, compares two runs item by item, and blocks regressions automatically when accuracy drops or uncertainty is too high to trust a win.

## Harness architecture

Read the pipeline from left to right. A fixed dataset feeds two candidate systems (a baseline and a new version). Each output passes through deterministic graders first and optional rubric checks second, writing structured per-item records to a log. A comparison script then joins both logs by item ID to report overall pass rates, paired wins and regressions, exact significance, and a pass/fail gate.

```mermaid
flowchart LR
    D["Versioned dataset (JSONL)"] --> A["Baseline run (A)"]
    D --> B["Candidate run (B)"]
    A --> GA["Graders (EM, F1, JSON)"]
    B --> GB["Graders (EM, F1, JSON)"]
    GA --> L["Per-item results log"]
    GB --> L
    L --> C["Paired diff (wins/regressions)"]
    C --> T["SE & McNemar test"]
    T --> G["CI gate (ship / hold)"]
```

## Project scope

Build a local Python harness that evaluates any two saved prediction files (from different prompts, temperatures, or models) against a labeled dataset of at least 30 items spanning at least three categories (for example: factual extraction, structured JSON formatting, and refusal or edge cases).

The harness must output:

- Per-item pass/fail scores and grader diagnostics.
- Per-category and overall pass rates with standard error.
- A paired contingency table counting both-pass, both-fail, improvements (fixed), and regressions (broken).
- An explicit gate decision (ship, hold, or reject) based on rules you declare in advance.

Out of scope for this capstone: live traffic dashboards, distributed task queues, and automated synthetic data generation. Using saved JSONL outputs keeps grading reproducible and fast so tests run in seconds.

## Milestones

Complete each stage in order and freeze your dataset before tuning Candidate B.

1. **Dataset and schema.** Author at least 30 test cases with unique IDs, category tags, input prompts, expected answers, and grading type. Check that no IDs repeat and every record validates against a required schema.
2. **Deterministic graders.** Implement text normalization for exact match, token-level F1 for short free-text answers, and schema checks for JSON outputs. Write unit tests covering punctuation, casing, extra whitespace, and malformed JSON.
3. **Paired comparison and uncertainty.** Join baseline and candidate logs on item ID. Compute pass-rate standard error, list every fixed and regressed item side by side, and calculate an exact two-sided McNemar $p$-value on the discordant pairs.
4. **Regression gate.** Define a clear release rule (for example: zero regressions on critical safety items, overall F1 delta $\ge 0$, and flag wins with $p \ge 0.05$ as inconclusive rather than proven). Run the harness on at least one real or simulated prompt change and verify the gate fires properly.

## Metrics and paired testing

When comparing two systems on the same $n$ items, pairing removes item-difficulty noise. Count $b$ (baseline failed, candidate passed) and $c$ (baseline passed, candidate failed). Under the null hypothesis that both systems are equally accurate, each discordant item favors either side with probability $0.5$. The exact two-sided McNemar $p$-value and pass-rate standard error are:

$$
\text{SE} = \sqrt{\frac{\hat{p}(1 - \hat{p})}{n}}, \qquad p = \min\!\left(1,\; 2 \sum_{k=0}^{\min(b, c)} \binom{b + c}{k} 0.5^{b + c}\right)
$$

Here $\hat{p}$ is the observed pass rate over $n$ items, $b$ is the number of fixes, $c$ is the number of regressions, and $p$ is the exact probability of seeing a split at least as lopsided as $(b, c)$ by chance alone. For partial string matching, token-level F1 equals $2 \cdot |P \cap G| / (|P| + |G|)$, where $P$ and $G$ are the predicted and gold token sets.

## Worked example

Consider an illustrative 10-item suite comparing baseline Prompt A against candidate Prompt B:

- Prompt A scores: `[1, 1, 0, 1, 0, 1, 0, 0, 1, 1]` -> **6 / 10 = 0.600**, $\text{SE} = \sqrt{0.6 \times 0.4 / 10} = 0.155$.
- Prompt B scores: `[1, 1, 1, 1, 0, 1, 1, 1, 1, 0]` -> **8 / 10 = 0.800**, $\text{SE} = \sqrt{0.8 \times 0.2 / 10} = 0.126$.

Comparing item by item yields 5 both-pass, 1 both-fail, $b = 3$ fixes (items 2, 6, and 7), and $c = 1$ regression (item 9). Although Prompt B appears $+0.200$ higher, only $b + c = 4$ items disagree. The exact two-sided McNemar $p$-value is:

$$
p = \frac{\binom{4}{0} + \binom{4}{1} + \binom{4}{3} + \binom{4}{4}}{2^4} = \frac{1 + 4 + 4 + 1}{16} = \frac{10}{16} = 0.625
$$

A naive engineer celebrates a 20-point jump. The harness flags the run as inconclusive ($p = 0.625$) and forces inspection of the single regression on item 9 before shipping.

For fuzzy grading, compare normalized prediction `"the red fox"` (3 tokens) against gold `"a red fox jumped"` (4 tokens). The overlap is `{"red", "fox"}` (2 tokens), so token F1 is $2 \times 2 / (3 + 4) = 4/7 \approx 0.571$.

## Evaluation rubric

| Criterion | Meets expectations | Strong submission |
|---|---|---|
| Dataset hygiene | 30+ unique items across 3 categories with schema validation | Dedicated holdout split untouched during prompt edits |
| Grader reliability | Normalized EM, token F1, and JSON checks with unit tests | Edge-case tests for empty strings, duplicates, and unicode punctuation |
| Statistical rigor | Standard error and paired contingency table reported | Exact McNemar $p$-value plus per-category breakdown |
| Actionable gate | Automated ship/hold/reject status with clear thresholds | Side-by-side diff of every regressed item saved to a report |

## What to hand in

Submit a self-contained repository containing:

- The versioned dataset file and two saved prediction files (baseline and candidate).
- The grader, paired-comparison, and gating modules plus unit tests.
- A short evaluation report showing overall and per-category scores, the contingency table, exact $p$-value, and a brief note explaining every regression found.

## Common pitfalls and stretch goals

Evaluation harnesses fail quietly when their tests are too forgiving or too noisy. The first trap is overfitting your prompt directly to the evaluation file: once you iterate ten times on the same small set, apparent gains reflect memorization rather than better general behavior. Keep a separate holdout slice untouched until your final check. The second trap is collapsing distinct failure modes into a single headline percentage, which hides catastrophic regressions on safety or JSON formatting inside an overall uptick on easier items. The third trap is treating a non-significant win on a tiny dataset as proof of improvement instead of gathering more examples or inspecting the exact disagreements.

Once the starter assertions and core harness pass cleanly, try one stretch goal:

- Add a JSON schema validator grader that separately reports syntax parse errors, missing required keys, and wrong field types so prompt authors know exactly what broke.
- Store per-item latency and token counts alongside correctness scores to surface quality-versus-cost trade-offs between candidate runs.
- Generate a Markdown summary diff automatically listing the exact prompt, gold answer, baseline output, and candidate output for every regressed case.

## Python starter with assertions

This starter implements normalized exact match, token F1, pass-rate standard error, paired counts, and the exact two-sided McNemar $p$-value, checking every figure from the worked example.

```python
import math

def normalize(text):
    return " ".join(text.lower().strip(" .!?").split())

def exact_match(pred, gold):
    return int(normalize(pred) == normalize(gold))

def token_f1(pred, gold):
    p_toks = set(normalize(pred).split())
    g_toks = set(normalize(gold).split())
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    overlap = len(p_toks & g_toks)
    return (2.0 * overlap) / (len(p_toks) + len(g_toks))

def std_error(scores):
    n = len(scores)
    p = sum(scores) / n
    return math.sqrt(p * (1.0 - p) / n)

def paired_counts(base, cand):
    both_pass = sum(a == 1 and b == 1 for a, b in zip(base, cand))
    both_fail = sum(a == 0 and b == 0 for a, b in zip(base, cand))
    fixed = sum(a == 0 and b == 1 for a, b in zip(base, cand))
    regressed = sum(a == 1 and b == 0 for a, b in zip(base, cand))
    return both_pass, both_fail, fixed, regressed

def exact_mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1))
    return min(1.0, 2.0 * tail * (0.5 ** n))

prompt_a = [1, 1, 0, 1, 0, 1, 0, 0, 1, 1]
prompt_b = [1, 1, 1, 1, 0, 1, 1, 1, 1, 0]

p_a = sum(prompt_a) / len(prompt_a)
p_b = sum(prompt_b) / len(prompt_b)
se_a = std_error(prompt_a)
se_b = std_error(prompt_b)
bp, bf, fixed, regressed = paired_counts(prompt_a, prompt_b)
pval = exact_mcnemar_p(fixed, regressed)
f1 = token_f1("the red fox", "a red fox jumped")

print(f"A: {p_a:.3f} (SE {se_a:.3f})")
print(f"B: {p_b:.3f} (SE {se_b:.3f})")
print(f"both_pass={bp} both_fail={bf} fixed={fixed} regressed={regressed}")
print(f"exact McNemar p: {pval:.3f}")
print(f"token F1: {f1:.3f}")

assert exact_match("  Paris. ", "paris") == 1
assert round(f1, 3) == 0.571
assert round(p_a, 3) == 0.600 and round(se_a, 3) == 0.155
assert round(p_b, 3) == 0.800 and round(se_b, 3) == 0.126
assert (bp, bf, fixed, regressed) == (5, 1, 3, 1)
assert round(pval, 3) == 0.625
print("All starter assertions passed.")
```

## Where this shows up in LLMs

Every serious model release and application team relies on automated eval harnesses to stop silent quality drift across prompt edits, quantization changes, and model swaps. Separating deterministic graders from subjective checks, inspecting paired regressions instead of aggregate averages alone, and quantifying uncertainty keeps iteration grounded in evidence.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why is Prompt B's +0.200 accuracy jump flagged as inconclusive?",
      "options": [
        "Because Prompt B regressed on every item",
        "Because exact match ignores punctuation",
        "Because with only 4 discordant pairs (3 fixed, 1 regressed), the exact McNemar p-value is 0.625",
        "Because standard error is always zero for binary outcomes"
      ],
      "answer": 2,
      "explain": "On a 10-item suite with 3 fixes and 1 regression, a 3-to-1 split or worse happens 10/16 = 62.5% of the time by chance under the null hypothesis."
    },
    {
      "q": "What is the main advantage of pairing baseline and candidate results by item ID?",
      "options": [
        "It exposes exact regressions and removes item-difficulty variance from the comparison",
        "It lets you run fewer test cases with zero uncertainty",
        "It eliminates the need for deterministic graders",
        "It guarantees the candidate always scores higher"
      ],
      "answer": 0,
      "explain": "Pairing isolates which specific items improved or broke between two runs, instead of hiding regressions behind an unchanged or higher average."
    },
    {
      "q": "What is the token F1 score between 'the red fox' and 'a red fox jumped'?",
      "options": ["0.500", "0.667", "0.750", "0.571"],
      "answer": 3,
      "explain": "The two token sets share 2 words ('red' and 'fox') out of 3 and 4 total words, giving F1 = 2 * 2 / (3 + 4) = 4 / 7 ≈ 0.571."
    }
  ]
}
```
