---
title: "Building evals that matter"
summary: "Useful evaluation suites stratify golden sets by risk, layer cheap deterministic graders before LLM judges, calibrate judges with kappa and gate releases per slice."
---

An evaluation score that stays green while users complain is worse than having no evaluation at all. That usually happens for one of three reasons: the test set only holds easy examples, the grader misses subtle errors, or a single headline average hides failures on rare, risky inputs. Building evals that matter means fixing all three together.

Trace the layered pipeline below. Every candidate change runs through fast code graders first, sends ambiguous cases to a calibrated judge, and checks every slice separately before passing the release gate.

```mermaid
flowchart TB
    G["Stratified golden set: common, edge, adversarial"] --> C["Run candidate system"]
    C --> D["Layer 1: deterministic graders (schema, regex, tests)"]
    D --> J["Layer 2: rubric LLM judge on open-ended traits"]
    J --> H["Human audit sample: calibrate with Cohen's kappa"]
    D --> R["Layer 3: slice-level regression gate in CI"]
    J --> R
    R -->|no slice drops| S["Allow release"]
    R -->|slice drops below floor| F["Inspect failing cases and fix"]
```

## Stratifying the golden set

Pulling 100 random logs from production fills a golden set mostly with easy, repetitive queries. A model that improves on common phrasing can quietly break rare edge cases or safety boundaries, leaving you confident in a number that missed the real risk.

Split your golden set into explicit **slices** (strata):

- **Common traffic:** everyday questions reflecting real user frequency.
- **Edge cases:** missing fields, ambiguous wording, multi-step instructions, long inputs.
- **Adversarial cases:** prompt injection attempts, unanswerable questions, policy boundaries.

Give each slice a minimum sample count even if those inputs are rare in live traffic. Every time a real bug reaches users, add that failing case to the matching slice so it cannot silently return later.

## The grader hierarchy

Prefer the cheapest, most reliable grader that actually measures the requirement. Running a slow LLM judge to check whether JSON parses wastes money and introduces variance where exact code gives a definite answer.

- **Deterministic graders first:** JSON schema checks, regex patterns, exact ID matching, SQL execution or unit tests for generated code. They are fast, free and reproducible.
- **Reference checks second:** compare outputs against known facts, required citations or expected tool-call arguments.
- **Rubric LLM judges third:** use a judge only for traits code cannot check (tone, faithfulness to context, completeness), using binary pass/fail criteria instead of vague 1-to-10 scales.

## Calibrating the judge with Cohen's kappa

Raw percentage agreement between an LLM judge and a human labeler can look deceptively high when one label dominates. Suppose 90 percent of outputs pass: a lazy judge that always prints "pass" scores 90 percent agreement without reading a single word.

**Cohen's kappa** removes the agreement expected by chance:

$$
\kappa = \frac{p_o - p_e}{1 - p_e}
$$

Here $p_o$ is the observed fraction of cases where human and judge agree, and $p_e$ is the fraction they would agree by random chance given their separate pass and fail rates:

$$
p_e = p_{H,\text{pass}}\, p_{J,\text{pass}} + p_{H,\text{fail}}\, p_{J,\text{fail}}
$$

A value of $\kappa = 1$ means perfect agreement, $\kappa = 0$ means agreement no better than chance, and negative values mean worse than chance. Low $\kappa$ tells you to tighten the rubric, add clear pass/fail examples or switch judges before trusting automated scores in continuous integration (CI).

## Gating releases per slice

In CI, combine a **per-slice regression gate** with a check on flipped cases. Never gate only on the overall average. Because common queries make up most of the set, they can easily mask a collapse on adversarial or edge cases. Set explicit floor thresholds per slice, block releases when a high-risk slice drops, and review the exact failing inputs before loosening any threshold.

## The worked example

All figures below are **illustrative**.

First, calibrate a judge against a human labeler on 20 golden cases:

| | Judge: pass | Judge: fail | Human total |
|---|---|---|---|
| **Human: pass** | 10 | 1 | 11 (0.55) |
| **Human: fail** | 3 | 6 | 9 (0.45) |
| **Judge total** | 13 (0.65) | 7 (0.35) | 20 |

- Observed agreement: $p_o = (10 + 6) / 20 = 0.800$.
- Chance agreement: $p_e = (0.55 \times 0.65) + (0.45 \times 0.35) = 0.3575 + 0.1575 = 0.515$.
- Cohen's kappa: $\kappa = (0.800 - 0.515) / (1 - 0.515) = 0.285 / 0.485 \approx 0.588$.
- Judge precision on "pass": $10 / 13 \approx 0.769$; recall on "pass": $10 / 11 \approx 0.909$.

Agreement looks respectable at 80 percent, yet $\kappa = 0.588$ is only moderate because the judge lets 3 failing outputs slip through as passes. Tightening the rubric before enabling CI gating is the right call.

Second, inspect a 100-case stratified eval suite:

| Slice (illustrative) | Cases | Passed | Slice pass rate |
|---|---|---|---|
| Common queries | 80 | 76 | 95.0% |
| Edge cases | 15 | 9 | 60.0% |
| Adversarial cases | 5 | 1 | 20.0% |
| **Overall average** | **100** | **86** | **86.0%** |

The headline 86.0 percent looks healthy, while 4 of 5 adversarial cases fail. A CI gate checking each slice separately catches that problem immediately.

## Code

```python
# Part 1: Calibrating an LLM judge against a human labeler (20 cases)
tp, fn = 10, 1   # human pass: judge pass, judge fail
fp, tn = 3, 6    # human fail: judge pass, judge fail
n = tp + fn + fp + tn

po = (tp + tn) / n
p_h_pass, p_h_fail = (tp + fn) / n, (fp + tn) / n
p_j_pass, p_j_fail = (tp + fp) / n, (fn + tn) / n
pe = p_h_pass * p_j_pass + p_h_fail * p_j_fail
kappa = (po - pe) / (1 - pe)

precision = tp / (tp + fp)
recall = tp / (tp + fn)
print("n:", n)
print("po:", round(po, 3), "pe:", round(pe, 3), "kappa:", round(kappa, 3))
print("judge precision:", round(precision, 3), "recall:", round(recall, 3))

# Part 2: Stratified golden set vs headline average
slices = [
    ("Common", 80, 76),
    ("Edge", 15, 9),
    ("Adversarial", 5, 1),
]
total_cases = sum(c for _, c, _ in slices)
total_pass = sum(p for _, _, p in slices)
print("\nSlice report:")
for name, cases, passed in slices:
    print(f"  {name:<12}: {passed}/{cases} ({round(passed / cases * 100, 1)}%)")
print(f"  {'Overall':<12}: {total_pass}/{total_cases} ({round(total_pass / total_cases * 100, 1)}%)")
```

## Where this shows up in LLMs

Mature engineering teams run fast deterministic graders on every pull request, reserve calibrated LLM judges for nightly or pre-release suites, and track pass rates separately by user segment and risk tier. Every production incident becomes one new regression case in the golden set.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why should deterministic code graders run before LLM judges in an evaluation pipeline?",
      "options": [
        "Code graders are better at judging creative writing tone",
        "Deterministic checks are fast, free and reproducible for format and factual constraints",
        "LLM judges cannot return pass or fail",
        "Code graders automatically calibrate Cohen's kappa"
      ],
      "answer": 1,
      "explain": "Using code for schema, regex or test checks reserves slower, noisier LLM judges only for traits that deterministic logic cannot verify."
    },
    {
      "q": "In the worked example (20 cases), observed agreement is 0.800 and chance agreement is 0.515. What is Cohen's kappa?",
      "options": ["0.285", "0.485", "0.588", "0.800"],
      "answer": 2,
      "explain": "Kappa is (0.800 - 0.515) / (1 - 0.515) = 0.285 / 0.485 = 0.588. The value 0.285 is only the numerator, and 0.485 is only the denominator."
    },
    {
      "q": "Why is an 86.0 percent overall pass rate misleading in the 100-case stratified example?",
      "options": [
        "86 percent is always a failing score",
        "The 80 common cases dominate the average and hide a 20.0 percent pass rate on adversarial cases",
        "Common queries should not be included in any golden set",
        "Edge cases always have higher variance than common cases"
      ],
      "answer": 1,
      "explain": "Weighted by volume, the 76 passes on common queries swamp the 4 failures out of 5 adversarial cases. Gating per slice prevents rare, risky failures from slipping through."
    },
    {
      "q": "Why is raw agreement alone unreliable when auditing an LLM judge?",
      "options": [
        "Raw agreement ignores chance agreement, which is high whenever one label dominates the dataset",
        "Raw agreement can only be computed on binary numbers",
        "Raw agreement always equals zero for imbalanced sets",
        "Raw agreement requires two human labelers per item"
      ],
      "answer": 0,
      "explain": "If 90 percent of cases pass, a trivial judge that predicts pass on everything gets 90 percent agreement. Cohen's kappa adjusts for that baseline chance agreement."
    }
  ]
}
```
