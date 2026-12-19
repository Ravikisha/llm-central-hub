---
title: "Benchmarks and statistics"
summary: "A benchmark score is a sample, not a fact. Guard the test set, count your comparisons, and report intervals and paired differences so a small gain is not mistaken for a real one."
---

A leaderboard says model X scores 0.72 and model Y scores 0.71, so X is better. Is it? Both numbers came from a finite test set, one training run each, and a choice of metric. The difference of one hundredth may be real, or it may be the luck of which examples happened to be in the test set. Statistics is the discipline of telling those two cases apart.

This lesson covers four things that trip up most people: how the test set gets spoiled, how many comparisons you are quietly making, how wide the uncertainty around a score is, and why paired comparisons are more sensitive than unpaired ones.

```mermaid
flowchart TB
  S["Benchmark score on a finite test set"] --> C1["Contamination: test items seen in training?"]
  S --> C2["Selection: many models or settings tried?"]
  S --> U["Uncertainty: confidence interval over examples"]
  U --> P["Paired comparison: same examples for both models"]
  C1 --> R["Claim only what survives all four checks"]
  C2 --> R
  P --> R
```

## Guard the test set

A test set is useful only if the model has not seen it and you have not tuned on it. Contamination means test items leaked into training data, often through web scrapes that copied a benchmark's questions. Check for exact and near-duplicate matches between your training corpus and the test set. The second leak is selection: if you try twenty settings and report the best one on the test set, you have turned the test set into a validation set. Keep a separate validation split for choosing things, and touch the test set once.

## Multiple comparisons

Each comparison you make is a chance to be fooled. If you test 20 variants and each has a 5 percent chance of looking significant by luck alone, you expect about one false positive. The usual correction is to make the threshold stricter as you test more, for example by dividing the significance level $\alpha$ (commonly 0.05) by the number of comparisons $m$ (the Bonferroni correction):

$$
\alpha_{\text{per test}} = \frac{\alpha}{m}
$$

Here $m$ is the number of comparisons you made, and each one must reach $\alpha / m$ to count. The simpler habit is to write down, before you start, how many comparisons you plan to make, and to report the ones you ran, not only the winner.

## Confidence intervals

A confidence interval gives a range of values that the score plausibly takes, given the examples you tested on. A 95 percent bootstrap interval is built by resampling your test examples with replacement many times, recomputing the score each time, and taking the middle 95 percent of the results. It does not assume a particular distribution, which makes it a practical default.

## Paired tests

Two models are often scored on the same examples. That pairing is information. For each example you can ask: did model X get it right and model Y wrong? Compare the per-example differences rather than the two overall scores. Differences cancel out the examples that are easy or hard for both, so the paired comparison is usually much more sensitive than comparing two unpaired means.

## The worked example

Suppose you have ten accuracy scores from a model over ten random seeds. They are fictional: 0.71, 0.74, 0.69, 0.73, 0.70, 0.76, 0.72, 0.68, 0.75, 0.71. Their mean is 0.719. Reporting "0.719" alone hides how much it could move. Resampling those ten numbers with replacement, thousands of times, gives a 95 percent interval of roughly 0.70 to 0.74. (The exact printed values come from the code below.) A rival model at 0.72 sits inside that interval, so this comparison does not settle anything.

Now suppose both models were run on the same 500 test questions. Instead of comparing overall scores, you compute the per-question difference: +1 where model X is right and Y is wrong, -1 for the reverse, and 0 where they agree. If the average of those differences is clearly away from zero, you have a paired result, and it is usually more convincing than the unpaired overlap of the two intervals.

## Code: a bootstrap interval

The block below computes the mean and a 95 percent bootstrap interval for the ten fictional seed scores. The random generator is seeded so the output is the same every time.

```python
import numpy as np

scores = np.array([0.71, 0.74, 0.69, 0.73, 0.70, 0.76, 0.72, 0.68, 0.75, 0.71])
rng = np.random.default_rng(0)

n_boot = 10000
idx = rng.integers(0, len(scores), size=(n_boot, len(scores)))
boot_means = scores[idx].mean(axis=1)

low, high = np.percentile(boot_means, [2.5, 97.5])
print("mean:", round(scores.mean(), 3))
print("95% bootstrap interval:", round(low, 3), "to", round(high, 3))

# Paired version: per-question differences between two models (fictional).
diffs = np.array([1, 0, 0, -1, 0, 1, 0, 0, 1, 0, 0, 0, -1, 0, 1])
print("mean paired difference:", round(diffs.mean(), 3))
```

The bootstrap uses `rng.integers` to pick indices, so each resample is a set of positions into the original list. The paired block at the end shows the shape of the data you would collect: one signed entry per shared test question. In a real study you would use hundreds of questions, not fifteen.

## Where this shows up in LLMs

Language model benchmarks are small, shared, and heavily used, so contamination and selection are live problems. A reported gain of one point on a multiple-choice benchmark may fall inside the interval produced by changing the prompt template. When you read a model card, ask whether the score has an interval, whether the test set was used for tuning, and whether the comparison is paired. Those three questions separate a measured improvement from a leaderboard artefact.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why is a test set spoiled if you pick the best of twenty settings on it?",
      "options": ["It becomes too large", "Your choices were tuned to it, so its score is optimistic", "Twenty settings always cancel out", "The metric changes"],
      "answer": 1,
      "explain": "Choosing on the test set means the reported score reflects your selection as well as the model. Keep a validation split for choices and touch the test set once."
    },
    {
      "q": "In the worked example, why does a rival at 0.72 not settle the comparison?",
      "options": ["0.72 is too high", "It sits inside the 95 percent interval of the first model", "Seeds do not affect scores", "Bootstrap intervals are always wrong"],
      "answer": 2,
      "explain": "When a score lies inside the plausible range of the other, the data do not separate them. A larger or paired test would be needed before claiming a winner."
    },
    {
      "q": "What is the main advantage of a paired comparison?",
      "options": ["It needs fewer computer resources", "It removes the effect of examples that are easy or hard for both models", "It makes the interval narrower by design", "It works without a test set"],
      "answer": 1,
      "explain": "Per-example differences cancel out shared difficulty, so small real differences show up more clearly. The test set is still required."
    },
    {
      "q": "Testing twenty variants at a 5 percent threshold each, with no correction, implies what?",
      "options": ["No false positives at all", "About one false positive expected from chance alone", "The threshold is automatically corrected", "Exactly twenty real gains"],
      "answer": 0,
      "explain": "Twenty tests at 5 percent each give an expected one false positive by chance. Without a correction such as Bonferroni, the best-looking variant may be luck."
    }
  ]
}
```
