---
title: "Evaluation pipelines in CI"
summary: "Automated CI evaluation pipelines pair fast PR smoke checks with nightly full suites, pinned configs, replay caches and McNemar's paired test."
---

Writing a good golden set only helps if it runs automatically before bad changes reach users. Running every test on every commit, however, quickly turns slow and expensive, and noisy model outputs can block harmless pull requests. An evaluation pipeline in continuous integration (CI) balances speed, cost, reproducibility and statistical rigor.

Follow the flow below from pull request to release. Fast checks guard every push, while the full stratified suite runs on merge or on a nightly schedule and stores diffable run logs.

```mermaid
flowchart TB
    PR["Pull request opened"] --> PIN["Pin dataset, prompt, model and rubric hashes"]
    PIN --> CACHE["Check replay cache for unchanged prompts"]
    CACHE --> SMOKE["PR smoke tier: fast deterministic and high-risk cases"]
    SMOKE --> GATE1{"Hard failure or slice floor miss?"}
    GATE1 -->|yes| BLOCK["Block merge and post flipped cases"]
    GATE1 -->|no| MERGE["Merge to main"]
    MERGE --> FULL["Nightly full tier: stratified golden set"]
    FULL --> STAT["Paired comparison: McNemar's test vs baseline"]
    STAT --> STORE["Archive JSONL run log and update baseline"]
    STAT -->|significant drop| BLOCK
```

## Tiered triggers and cost control

Treat LLM evaluation like software testing: run the cheapest, sharpest checks often and the slow, expensive suite less frequently.

- **PR smoke tier:** runs on every pull request push. Keep it small, focusing on deterministic graders (JSON schema, required citations, exact tool arguments) and critical safety cases.
- **Nightly or release tier:** runs the full stratified golden set before releases or once a day. This catches subtle quality drift without stalling developers on every commit.
- **Replay cache:** hash the rendered prompt, model snapshot ID, temperature and parameters. If a code refactor produces the exact same request hash, reuse the stored response instead of paying to call the API again.

Also enforce a per-run token budget and bounded concurrency with exponential backoff on rate limits. A retry loop without a cap can burn a whole day's budget during a provider outage.

## Reproducibility and pinning

Comparing today's run against last week's fails if hidden inputs moved. Every CI run should record and pin four artifacts:

- **Dataset version:** commit hash or content digest of the golden set.
- **Model snapshot:** an exact dated model identifier rather than a floating alias.
- **Prompt and parameters:** rendered prompt template hash, temperature (often 0 for grading) and max output tokens.
- **Grader version:** exact judge rubric text and judge model snapshot.

Write one JSON Lines (JSONL) record per case containing the case ID, rendered input hash, output, grader scores, latency and token counts. That log makes it easy to inspect **flipped cases** (cases that changed from pass to fail or fail to pass) right inside a pull request comment.

## Handling flaky runs

Even at low temperature, LLM APIs and judge models can return slightly different outputs across runs. Separate infrastructure errors (timeouts, rate limits, malformed judge responses) from genuine model failures, and exit with a distinct status so engineers do not chase phantom regressions.

For borderline cases that flicker between pass and fail, run a small odd number of repeats, such as 3, and take the majority vote. Repeating only flaky or high-stakes cases controls cost while shrinking random noise.

## Paired gating with McNemar's test

The evaluation lesson showed that comparing two overlapping confidence intervals wastes statistical power on small sets. In CI, both baseline and candidate run on the **exact same inputs**, so you should compare them as paired binary outcomes.

Build a 2x2 table of the counts across all $n$ cases: $a$ (both pass), $b$ (baseline passes, candidate fails, called regressions), $c$ (baseline fails, candidate passes, called improvements), and $d$ (both fail). Cases where both agree ($a$ and $d$) cancel out; only the **discordant pairs** ($b + c$) tell you whether the two systems differ.

Under the null hypothesis that baseline and candidate are equally good, each flip is a fair coin toss. The exact two-sided McNemar $p$-value sums the binomial tail probabilities for observing at least as extreme a split between $b$ and $c$:

$$
p = \min\!\left(1,\; 2 \sum_{i=0}^{\min(b, c)} \binom{b + c}{i} 0.5^{\,b+c}\right)
$$

When $b + c$ is larger, the continuity-corrected chi-squared statistic gives a quick summary:

$$
\chi^2 = \frac{(|b - c| - 1)^2}{b + c}
$$

Here $b$ is the number of regressions, $c$ is the number of improvements, and $\binom{b+c}{i}$ is the binomial coefficient counting ways to pick $i$ flips out of $b + c$. A small $p$-value (commonly below 0.05) says the flip imbalance is unlikely to be chance. Note that statistical tests complement, rather than replace, hard floors on safety slices: even one regression on a critical security test should still block a release.

## The worked example

All figures below are **illustrative**. First, compare a candidate against baseline on the full 300-case nightly suite:

| | Candidate pass | Candidate fail |
|---|---|---|
| **Baseline pass** | 228 ($a$) | 6 ($b$, regressions) |
| **Baseline fail** | 18 ($c$, improvements) | 48 ($d$) |

- Baseline pass rate: $(228 + 6) / 300 = 0.780$ (78.0%).
- Candidate pass rate: $(228 + 18) / 300 = 0.820$ (82.0%), a gain of +4.0 percentage points.
- Discordant pairs: $b + c = 6 + 18 = 24$.
- Continuity-corrected statistic: $\chi^2 = (|6 - 18| - 1)^2 / 24 = 121 / 24 = 5.042$.
- Exact two-sided $p$-value: $0.0227$, which is below 0.05, so the improvement is unlikely to be noise.

Now contrast that with a 40-case PR smoke run producing $b = 2$ regressions and $c = 5$ improvements. Here $\chi^2 = 0.571$ and the exact $p$-value is $0.4531$. A small smoke set cannot prove small quality shifts; use it to catch deterministic breaks and critical regressions.

Next, check the CI budget at illustrative rates of 1.00 unit per million input tokens and 4.00 units per million output tokens. Suppose each case runs one generation call (1,200 input, 250 output = 0.0022 units) and one judge call (900 input, 60 output = 0.00114 units), totaling 0.00334 units per case. With 10 PR pushes per day:

- Full 300-case run on every push: $10 \times 300 \times 0.00334 = 10.02$ units/day (220.44 over 22 workdays).
- Tiered (40 smoke cases per push + 1 nightly 300-case run): $(400 + 300) \times 0.00334 = 2.338$ units/day (51.44 over 22 workdays), a **76.7% savings**.

Finally, taking a majority vote over 3 independent runs lifts a borderline case's single-run pass probability from $0.85$ to $3(0.85)^2(0.15) + (0.85)^3 = 0.939$.

## Code

This script reproduces the McNemar tests, tiered CI budget and majority-vote calculation using only the standard library.

```python
import math

def mcnemar_exact_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)

def mcnemar_chi2_cc(b, c):
    n = b + c
    return 0.0 if n == 0 else ((abs(b - c) - 1) ** 2) / n

a, b, c, d = 228, 6, 18, 48
n_total = a + b + c + d
base_rate = (a + b) / n_total
cand_rate = (a + c) / n_total
print("rates:", round(base_rate, 3), round(cand_rate, 3),
      "delta pp:", round((cand_rate - base_rate) * 100, 1))
print("full chi2:", round(mcnemar_chi2_cc(b, c), 3),
      "exact p:", round(mcnemar_exact_p(b, c), 4))

print("smoke chi2:", round(mcnemar_chi2_cc(2, 5), 3),
      "exact p:", round(mcnemar_exact_p(2, 5), 4))

c_in, c_out = 1.00, 4.00
gen_cost = (1200 * c_in + 250 * c_out) / 1_000_000
judge_cost = (900 * c_in + 60 * c_out) / 1_000_000
case_cost = gen_cost + judge_cost
print("per case gen/judge/total:", round(gen_cost, 5),
      round(judge_cost, 5), round(case_cost, 5))

always_full = 10 * 300 * case_cost
tiered = (10 * 40 + 300) * case_cost
print("daily full/tiered:", round(always_full, 3), round(tiered, 3),
      "saved pct:", round((1 - tiered / always_full) * 100, 1))
print("22d full/tiered:", round(always_full * 22, 2), round(tiered * 22, 2))

p = 0.85
p_maj3 = math.comb(3, 2) * (p ** 2) * (1 - p) + (p ** 3)
print("majority of 3:", round(p_maj3, 3))
```

## Where this shows up in LLMs

Any team shipping prompts, retrieval tweaks or fine-tuned adapters needs a CI gate that behaves like a trustworthy test suite. Pairing fast smoke tiers on pull requests with nightly McNemar checks and archived JSONL logs turns model updates from guesswork into routine releases. It also catches silent drift when a hosted provider updates a model behind an unpinned alias.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which counts determine the result of McNemar's paired test?",
      "options": [
        "Only the cases where both systems pass (a)",
        "Only the discordant pairs where the two systems disagree (b and c)",
        "Only the total number of cases (n)",
        "Only the cases where both systems fail (d)"
      ],
      "answer": 1,
      "explain": "When both systems agree, those cases give no evidence that one is better. McNemar's test checks whether the split between regressions (b) and improvements (c) differs from a fair coin toss."
    },
    {
      "q": "Why should a CI pipeline pin an exact dated model snapshot instead of a floating alias?",
      "options": [
        "Dated snapshots always have lower token prices",
        "Floating aliases cannot return JSON output",
        "Dated snapshots bypass API rate limits",
        "A floating alias can change silently between runs, invalidating baseline comparisons"
      ],
      "answer": 3,
      "explain": "Comparing a pull request against a previous run only works when the only thing that changed is your code or prompt. Unpinned aliases introduce hidden model drift."
    },
    {
      "q": "In the worked example, how should you interpret the 40-case PR smoke run with b = 2 regressions and c = 5 improvements?",
      "options": [
        "The difference (p = 0.4531) is too small to reject chance, so use the smoke tier for hard breaks rather than quality claims",
        "The candidate is proven better at p < 0.05",
        "The baseline is proven better because regressions happened",
        "The golden set must be deleted and rebuilt"
      ],
      "answer": 0,
      "explain": "With only 7 discordant pairs, the exact two-sided p-value is 0.4531, far above 0.05. Small smoke runs catch deterministic errors and safety floor violations, not subtle quality gains."
    },
    {
      "q": "Which change saves the most CI cost in the worked example without losing full coverage before releases?",
      "options": [
        "Removing the judge grader from all runs",
        "Running 3 repeats on every single case on every push",
        "Running 40 smoke cases per PR push and the full 300-case suite nightly (76.7% savings)",
        "Disabling the replay cache on unchanged prompts"
      ],
      "answer": 2,
      "explain": "Tiering drops daily cost from 10.02 to 2.338 units (51.44 vs 220.44 over 22 workdays) while still running all 300 cases every night."
    }
  ]
}
```
