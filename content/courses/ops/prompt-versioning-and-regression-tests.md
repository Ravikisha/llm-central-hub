---
title: "Prompt versioning and regression tests"
summary: "Hash and version every prompt template like code, then run paired tests on a golden dataset to catch silent regressions hidden by average accuracy."
---

Teams routinely review code diffs for weeks yet edit a production system prompt in a web form with no version number and no test run. A single wording tweak can change refusal behavior, break JSON formatting or hurt ten older use cases while helping twelve new ones. Treating prompts as immutable, versioned artifacts paired with regression tests turns prompt edits into predictable releases.

Read the diagram from left to right. Every change to the prompt template, tool schema or decoding settings produces a new content hash, runs against a fixed golden set and passes a paired diff check before a production alias moves.

```mermaid
flowchart LR
    T["Prompt template and schema"] --> H["SHA-256 content hash"]
    H --> R["Immutable prompt registry"]
    R --> G["Golden test suite (N cases)"]
    G --> D["Paired diff: wins, losses, ties"]
    D -->|"checks pass"| A["Promote production alias"]
    D -->|"regression found"| B["Block and inspect losses"]
```

## Immutable prompt artifacts

A prompt in production is more than a sentence of text. It couples the template string, variable slots, few-shot examples, tool definitions and generation settings (such as temperature and maximum tokens). Change any piece and model behavior can shift.

Store every version under both a human label (for example `v1.4.0`) and a short cryptographic hash of the exact serialized content. Logs and traces then record the hash on every request, so you can always answer which exact prompt produced an answer weeks later. Never overwrite an existing version in place; publish a new entry and move an environment alias such as `prod` when it is approved.

## Deterministic checks and paired diffs

Run every candidate prompt against a **golden set**: a curated list of representative inputs paired with expected outputs or rules. Combine two layers of checks:

- **Deterministic checks** verify strict structure: valid JSON, required keys, enum values, citation tags or banned strings. They run in milliseconds and have zero grading variance.
- **Quality checks** score correctness or tone using labeled answers or a calibrated rubric when free-form text has many valid phrasings.

Never stop at aggregate accuracy alone. Compare the baseline and candidate **case by case** in a paired table with four counts: both pass ($a$), baseline passes and candidate fails ($b$, regressions), baseline fails and candidate passes ($c$, fixes) and both fail ($d$). A candidate can tie or slightly beat the baseline average while quietly breaking critical cases.

## The paired comparison formula

Given total test cases $N = a + b + c + d$, the net accuracy difference depends only on the discordant pairs $b$ and $c$:

$$\Delta = \text{acc}_{\text{new}} - \text{acc}_{\text{old}} = \frac{c - b}{N}$$

To check whether a small gap between fixes ($c$) and regressions ($b$) could be pure luck, use McNemar's test (with continuity correction):

$$\chi^2 = \frac{(|b - c| - 1)^2}{b + c}$$

Here $b$ is the number of regressions, $c$ is the number of fixes, $b + c$ is the total number of flipped cases and $\chi^2$ is the test statistic. Large $\chi^2$ (above roughly 3.84 at the 5% level) suggests a real difference rather than noise. When $b + c$ is small, the exact two-sided binomial test on $b$ versus $c$ gives a more reliable $p$-value.

## The worked example

Suppose you edit a support assistant prompt from `v1.4.0` to `v1.5.0` by adding the word "concisely", and test both versions on $N = 200$ golden cases (illustrative numbers):

| Outcome | Count | Meaning |
|---|---|---|
| Both pass ($a$) | 158 | Unchanged passing cases |
| `v1.4.0` passes, `v1.5.0` fails ($b$) | 11 | Regressions |
| `v1.4.0` fails, `v1.5.0` passes ($c$) | 13 | Fixes |
| Both fail ($d$) | 18 | Unchanged failing cases |

1. **Overall accuracy.** `v1.4.0` passes $(158 + 11) / 200 = 0.845$ (84.5%). `v1.5.0` passes $(158 + 13) / 200 = 0.855$ (85.5%). The net change is $+0.010$ (+1.0 percentage point).
2. **Hidden churn.** Looking at the headline gain misses the flips: $b + c = 11 + 13 = 24$ cases changed outcome, which is $24 / 200 = 0.12$ (12.0%) of the entire golden set.
3. **Significance check.** McNemar's statistic is $\chi^2 = (|11 - 13| - 1)^2 / 24 = 1 / 24 = 0.042$. The exact two-sided binomial $p$-value is 0.839. The apparent 1.0-point win is indistinguishable from noise, so you should inspect the 11 regressions manually before promoting.

## Code

This script hashes both templates with SHA-256 and reproduces every paired metric and test statistic.

```python
import hashlib
import math

template_v14 = "System: Answer in JSON with keys answer, source.\nQuestion: {q}"
template_v15 = "System: Answer concisely in JSON with keys answer, source.\nQuestion: {q}"

print("hash_v1.4.0", hashlib.sha256(template_v14.encode("utf-8")).hexdigest()[:8])
print("hash_v1.5.0", hashlib.sha256(template_v15.encode("utf-8")).hexdigest()[:8])

both_pass = 158
regressions = 11  # b: v1.4 passes, v1.5 fails
fixes = 13        # c: v1.4 fails, v1.5 passes
both_fail = 18

n = both_pass + regressions + fixes + both_fail
acc_v14 = (both_pass + regressions) / n
acc_v15 = (both_pass + fixes) / n
flips = regressions + fixes

chi2 = ((abs(regressions - fixes) - 1) ** 2) / flips

def exact_mcnemar_p(b, c):
    k_tot = b + c
    k_min = min(b, c)
    tail = sum(math.comb(k_tot, k) for k in range(k_min + 1)) / (2 ** k_tot)
    return min(1.0, 2.0 * tail)

print("total", n)
print("acc_v1.4.0", round(acc_v14, 3))
print("acc_v1.5.0", round(acc_v15, 3))
print("delta", round(acc_v15 - acc_v14, 3))
print("flips", flips)
print("flip_rate", round(flips / n, 3))
print("mcnemar_chi2", round(chi2, 3))
print("mcnemar_p_exact", round(exact_mcnemar_p(regressions, fixes), 3))
```

Expected output: `hash_v1.4.0 b7f02e1a`, `hash_v1.5.0 b839feac`, `total 200`, `acc_v1.4.0 0.845`, `acc_v1.5.0 0.855`, `delta 0.01`, `flips 24`, `flip_rate 0.12`, `mcnemar_chi2 0.042` and `mcnemar_p_exact 0.839`.

## Where this shows up in LLMs

Production assistants, code reviewers and extraction pipelines change prompts far more often than they swap base weights. Logging an immutable prompt hash alongside the model identifier keeps audits reproducible when a customer reports a bad reply. Paired regression suites also apply whenever a provider retires or updates a model snapshot behind an API alias.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why should production systems store a content hash alongside a semantic prompt version?",
      "options": [
        "Hashes make the prompt shorter to reduce input tokens",
        "Hashes uniquely identify the exact template, examples and settings used for each logged request",
        "Models require a hash prefix before generating JSON",
        "Hashes automatically fix formatting regressions"
      ],
      "answer": 1,
      "explain": "Even a one-word edit produces a completely different SHA-256 hash, preventing silent overwrites and ensuring traces point to the exact prompt that ran."
    },
    {
      "q": "In the worked example, v1.5.0 scores 85.5% versus 84.5% for v1.4.0. Why should you still hesitate to promote it blindly?",
      "options": [
        "It flipped 24 cases (12%) with 11 regressions and an exact McNemar p-value of 0.839, consistent with noise",
        "Any candidate below 95% accuracy is forbidden in McNemar's test",
        "Both versions failed on the exact same 18 cases",
        "A 1.0 percentage point gain always violates JSON schemas"
      ],
      "answer": 0,
      "explain": "The headline +1.0 point delta hides 11 broken cases and 13 fixed cases. With p = 0.839, the net gain is statistically indistinguishable from chance, so those 11 regressions need review."
    },
    {
      "q": "Which counts determine McNemar's test statistic when comparing two prompts on the same golden set?",
      "options": [
        "Both pass (a) and both fail (d)",
        "Only total dataset size N",
        "The number of ties divided by average token length",
        "Only the discordant pairs: regressions (b) and fixes (c)"
      ],
      "answer": 3,
      "explain": "Cases where both prompts agree carry no information about which prompt is better. Only the flipped cases b and c enter McNemar's formula."
    },
    {
      "q": "Which check belongs in the deterministic layer of a prompt regression suite?",
      "options": [
        "Judging whether an essay sounds empathetic",
        "Asking a second model if the answer feels helpful",
        "Validating JSON syntax, required keys and allowed enum values",
        "Estimating how many users will click a link"
      ],
      "answer": 2,
      "explain": "Deterministic checks test exact structural rules with zero grading noise and run in milliseconds before slower quality grading."
    }
  ]
}
```
