---
title: "Project: build an eval regression gate"
summary: "Build a paired evaluation gate with exact McNemar p-values, paired bootstrap confidence intervals, and deterministic PASS/HOLD/FAIL rules for LLM releases."
---

A single average score on an evaluation suite hides two common traps. On a small test set, a two-point gain can be pure luck, while on a bigger set, a flat average can mask five newly broken items canceled out by five lucky fixes. An evaluation regression gate compares baseline and candidate runs on the exact same item IDs and turns the paired results into a clear CI decision. This project builds that gate with NumPy and Python's standard library.

## What you will build

A paired binary evaluation gate accepting two dictionaries mapping identical item IDs to pass/fail (`0` or `1`) scores. It computes the paired contingency table (both pass, both fail, gains, regressions), the accuracy delta, an exact two-sided McNemar binomial p-value using `math.comb`, a seeded paired bootstrap 95% confidence interval, and a deterministic `PASS`, `HOLD`, or `FAIL` decision under configurable thresholds.

In production LLM engineering, this gate runs in continuous integration whenever a prompt, retriever, quantization setting, or model checkpoint changes. Comparing runs item by item extracts far more signal than comparing two unpaired averages, because easy and hard items cancel out inside each pair.

## The design

Both runs share the same test IDs, allowing the gate to separate stable outcomes from discordant flips before applying statistical and policy checks.

```mermaid
flowchart LR
    B["baseline scores (0/1)"] --> A["align by exact item ID"]
    C["candidate scores (0/1)"] --> A
    A --> CT["gains & regressions counts"]
    A --> BS["paired bootstrap 95% CI"]
    CT --> MN["exact McNemar p-value"]
    CT --> POL["policy rules (delta, cap, p)"]
    MN --> POL
    BS --> POL
    POL --> OUT["PASS / HOLD / FAIL"]
```

Notice that policy thresholds run alongside statistical tests. Waiting strictly for $p < 0.05$ on a small golden set can wave through real regressions when statistical power is low.

## Step by step

1. **Validate alignment.** Require non-empty dictionaries with identical key sets and strictly binary (`0` or `1`) values. Raise a `ValueError` on mismatched IDs or bad scores so misaligned runs never silently compare apples to oranges.
2. **Build the paired counts.** Count four mutually exclusive buckets: both pass, both fail, **gains** (baseline `0`, candidate `1`), and **regressions** (baseline `1`, candidate `0`). Notice that the score delta depends solely on these discordant flips: $\Delta = (\text{gains} - \text{regressions}) / N$.
3. **Compute exact McNemar p-value.** Under the null hypothesis that gains and regressions are equally likely coin flips, let $n = \text{gains} + \text{regressions}$ and $k = \min(\text{gains}, \text{regressions})$. The exact two-sided p-value is:
   $$p = \min\!\left(1,\; 2 \sum_{i=0}^{k} \frac{\binom{n}{i}}{2^n}\right)$$
   Here $n$ is the total number of discordant pairs and $k$ is the smaller of gains or regressions. Using `math.comb` computes this exactly without needing SciPy.
4. **Compute the paired bootstrap CI.** Draw `n_boot` resamples of the paired differences $d_i = c_i - b_i \in \{-1, 0, +1\}$ with replacement using a seeded RNG. Take the mean of each resample and read the 2.5th and 97.5th percentiles for a 95% confidence interval.
5. **Apply gate policy.** Return `FAIL` if delta falls below `max_delta_drop`, if regressions exceed `max_regressions`, or if delta is negative with $p < \alpha$. Return `HOLD` if delta is negative and the CI crosses zero without breaching a hard cap. Otherwise return `PASS`.
6. **Verify on three scenarios.** Test a severe regression on 20 items, a clear win, and a single noisy flip, plus error-handling checks for empty and mismatched dictionaries.

## The worked example

Run three illustrative 20-item scenarios with policy `max_delta_drop = -0.05` and `max_regressions = 3`:

- **Scenario A (regression).** Both pass 10 items, both fail 4 items, candidate gains 1 item (`q16`), and candidate regresses on 5 items (`q11` through `q15`). Baseline accuracy is `15 / 20 = 0.75`, candidate accuracy is `11 / 20 = 0.55`, and delta is `-0.2`. There are $n = 6$ discordant pairs with $k = 1$, so the exact two-sided McNemar p-value is:
  $$p = 2 \cdot \frac{\binom{6}{0} + \binom{6}{1}}{2^6} = 2 \cdot \frac{1 + 6}{64} = \frac{14}{64} = 0.21875$$
  This result shows why p-value alone is dangerous on small suites: even a 20-point drop has $p = 0.21875$, above the usual `0.05` threshold. The paired bootstrap 95% CI spans `[-0.45, 0.001]`. Hard policy checks catch it immediately because `-0.2` breaches `-0.05` and `5` regressions exceed `3`, so the gate returns `FAIL`.
- **Scenario B (clear win).** Candidate gains 8 items with 0 regressions (`0.5` to `0.9`, delta `+0.4`). With $n = 8, k = 0$, the exact p-value is $2 / 256 = 0.00781$, the CI is `[0.2, 0.6]`, and the gate returns `PASS`.
- **Scenario C (noisy flip).** Candidate gains 1 item with 0 regressions (`0.7` to `0.75`, delta `+0.05`). With $n = 1, k = 0$, the exact p-value is `1.0`, the CI is `[0.0, 0.15]`, and the gate returns `PASS` (though you should not treat `p = 1.0` as proof of improvement).

| Scenario | Base | Cand | Delta | Gains | Reg | Exact p | 95% bootstrap CI | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A (regression) | 0.75 | 0.55 | -0.2 | 1 | 5 | 0.21875 | [-0.45, 0.001] | FAIL |
| B (clear win) | 0.5 | 0.9 | 0.4 | 8 | 0 | 0.00781 | [0.2, 0.6] | PASS |
| C (noisy flip) | 0.7 | 0.75 | 0.05 | 1 | 0 | 1.0 | [0.0, 0.15] | PASS |

## The code

Run the block below to evaluate all three scenarios, print the metrics and gate decisions, and verify exact p-values and input validation with assertions.

```python
import math
import numpy as np


def mcnemar_exact_p(gains, regressions):
    """Exact two-sided binomial test on discordant pairs (gains vs regressions)."""
    n = gains + regressions
    if n == 0:
        return 1.0
    k = min(gains, regressions)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(diffs, n_boot=2000, seed=0, alpha=0.05):
    """Paired bootstrap percentile CI for the mean score difference."""
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2))
    hi = float(np.quantile(boot_means, 1 - alpha / 2))
    return lo, hi


def evaluate_gate(
    baseline,
    candidate,
    max_delta_drop=-0.05,
    max_regressions=None,
    alpha=0.05,
    n_boot=2000,
    seed=0,
):
    if set(baseline.keys()) != set(candidate.keys()):
        raise ValueError("baseline and candidate must share the exact same item IDs")
    if not baseline:
        raise ValueError("eval sets must not be empty")

    ids = sorted(baseline.keys())
    b = np.array([int(baseline[i]) for i in ids], dtype=int)
    c = np.array([int(candidate[i]) for i in ids], dtype=int)
    if not np.all((b == 0) | (b == 1)) or not np.all((c == 0) | (c == 1)):
        raise ValueError("scores must be binary 0 or 1")

    both_pass = int(np.sum((b == 1) & (c == 1)))
    both_fail = int(np.sum((b == 0) & (c == 0)))
    gains = int(np.sum((b == 0) & (c == 1)))
    regressions = int(np.sum((b == 1) & (c == 0)))

    base_acc = float(b.mean())
    cand_acc = float(c.mean())
    delta = cand_acc - base_acc
    p_val = mcnemar_exact_p(gains, regressions)
    ci_lo, ci_hi = paired_bootstrap_ci(c - b, n_boot=n_boot, seed=seed, alpha=alpha)

    reasons = []
    if delta < max_delta_drop:
        reasons.append(f"delta {round(delta, 3)} below floor {max_delta_drop}")
    if max_regressions is not None and regressions > max_regressions:
        reasons.append(f"{regressions} regressions exceed cap {max_regressions}")
    if p_val < alpha and delta < 0:
        reasons.append(f"significant regression (p={round(p_val, 4)})")

    if reasons:
        decision = "FAIL"
    elif ci_lo < 0 and delta < 0:
        decision = "HOLD"
        reasons.append(f"negative point delta with CI crossing 0")
    else:
        decision = "PASS"

    return {
        "n": len(ids),
        "baseline_acc": base_acc,
        "candidate_acc": cand_acc,
        "delta": delta,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "gains": gains,
        "regressions": regressions,
        "p_value": p_val,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "decision": decision,
        "reasons": reasons,
    }


def make_run(pass_ids, total=20):
    return {f"q{i:02d}": int(i in pass_ids) for i in range(1, total + 1)}


# Worked example: 20 illustrative items
# Both pass: q01..q10, Regressions: q11..q15, Gain: q16, Both fail: q17..q20
base_a = make_run(set(range(1, 16)))
cand_a = make_run(set(range(1, 11)) | {16})

# Scenario B: clear improvement (8 gains, 0 regressions)
base_b = make_run(set(range(1, 11)))
cand_b = make_run(set(range(1, 19)))

# Scenario C: noisy single-item flip (1 gain, 0 regressions)
base_c = make_run(set(range(1, 15)))
cand_c = make_run(set(range(1, 16)))

for name, base, cand in [
    ("A (regression)", base_a, cand_a),
    ("B (clear win)", base_b, cand_b),
    ("C (noisy flip)", base_c, cand_c),
]:
    r = evaluate_gate(base, cand, max_delta_drop=-0.05, max_regressions=3)
    print(
        f"{name}: base={round(r['baseline_acc'], 3)} cand={round(r['candidate_acc'], 3)} "
        f"delta={round(r['delta'], 3)} gains={r['gains']} reg={r['regressions']} "
        f"p={round(r['p_value'], 5)} ci=[{round(r['ci_lo'], 3)}, {round(r['ci_hi'], 3)}] "
        f"-> {r['decision']}"
    )

# Tests
ra = evaluate_gate(base_a, cand_a, max_delta_drop=-0.05, max_regressions=3)
rb = evaluate_gate(base_b, cand_b, max_delta_drop=-0.05, max_regressions=3)
rc = evaluate_gate(base_c, cand_c, max_delta_drop=-0.05, max_regressions=3)

assert ra["both_pass"] == 10 and ra["both_fail"] == 4
assert ra["gains"] == 1 and ra["regressions"] == 5
assert math.isclose(ra["delta"], -0.20)
assert math.isclose(ra["p_value"], 14 / 64)
assert ra["decision"] == "FAIL"

assert rb["gains"] == 8 and rb["regressions"] == 0
assert math.isclose(rb["delta"], 0.40)
assert math.isclose(rb["p_value"], 2 / 256)
assert rb["decision"] == "PASS"

assert rc["gains"] == 1 and rc["regressions"] == 0
assert math.isclose(rc["p_value"], 1.0)
assert rc["decision"] == "PASS"

# Disjoint IDs and empty inputs must fail loudly
try:
    evaluate_gate({"q1": 1}, {"q2": 1})
    assert False, "expected ValueError for mismatched IDs"
except ValueError:
    pass

try:
    evaluate_gate({}, {})
    assert False, "expected ValueError for empty inputs"
except ValueError:
    pass

print("all tests passed")
```

Notice how `evaluate_gate` is model-agnostic: pass outputs from unit checks, exact-match QA, tool-call validators, or calibrated LLM-as-judge labels into the same function.

## Extend it

1. Add slice-level gating that runs `evaluate_gate` separately per category (for example, safety, math, and coding) and fails the build if any slice breaches its floor.
2. Support continuous scores in `[0, 1]` using the paired bootstrap CI while keeping exact McNemar for binary pass/fail slices.
3. Print the exact list of regressed item IDs alongside the decision so reviewers can inspect failures immediately without digging through logs.

## Where this shows up in LLMs

Model and prompt updates run inside automated CI/CD gates that compare a candidate against a baseline on frozen eval sets and critical slices before shipping. Pairing absolute floors with regression tolerances stops quiet quality drift while accounting for finite test-set noise.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does the gate align baseline and candidate scores by item ID instead of comparing two separate averages?",
      "options": [
        "Paired comparison isolates gains and regressions, removing shared item difficulty from the variance",
        "Item IDs are required to compute a floating-point mean",
        "Unpaired averages cannot be rounded to three decimal places",
        "Alignment automatically drops hard items from the eval set"
      ],
      "answer": 0,
      "explain": "Comparing the same items removes variation caused by different questions being easier or harder, so statistical tests and bootstrap intervals focus directly on the items that changed."
    },
    {
      "q": "In Scenario A of the worked example, why does the gate return FAIL even though the exact McNemar p-value is 0.21875?",
      "options": [
        "McNemar p-values must be greater than 0.5 to pass",
        "The bootstrap CI does not contain -0.2",
        "A small sample gives low statistical power, and the policy still trips on delta (-0.2 below -0.05) and regression count (5 above 3)",
        "The gate treats p = 0.21875 as smaller than alpha = 0.05"
      ],
      "answer": 2,
      "explain": "With only 6 discordant pairs, even a 5-to-1 drop does not reach p < 0.05. Combining exact tests with delta floors and regression caps prevents underpowered suites from hiding real drops."
    },
    {
      "q": "Which items affect the exact McNemar p-value?",
      "options": [
        "All items including ties where both pass or both fail",
        "Only the discordant pairs (gains and regressions)",
        "Only items where both models fail",
        "Only the first 10 items sorted alphabetically"
      ],
      "answer": 1,
      "explain": "McNemar tests whether discordant flips favor gains or regressions equally. Items where both runs agree cancel out of the difference and do not enter the binomial test."
    },
    {
      "q": "What does the gate return if baseline and candidate dictionaries do not contain the exact same item IDs?",
      "options": [
        "It silently ignores missing keys and averages the rest",
        "It fills missing items with 0",
        "It returns HOLD with a warning",
        "It raises a ValueError so misaligned runs cannot produce a misleading verdict"
      ],
      "answer": 3,
      "explain": "Dropping or zero-filling missing IDs would bias the paired delta. Failing loudly forces the caller to compare runs evaluated on the same test set."
    }
  ]
}
```
