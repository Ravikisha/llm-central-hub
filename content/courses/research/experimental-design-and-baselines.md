---
title: "Experimental design and baselines"
summary: "Fair comparisons need matched compute, tuned baselines, clean held-out sets, and multiple random seeds so noise never passes for progress."
---

A single training run that beats a default baseline proves very little. Maybe the new method got lucky with random initialisation, maybe the baseline was barely tuned, or maybe the new model simply trained on more compute. Good experimental design removes those excuses before the run starts, so any remaining gap actually means something.

Read the pipeline from left to right. Data splits stay sealed, both models share the same compute budget and tuning effort, and the final decision compares the average score against the spread across seeds.

```mermaid
flowchart LR
  D["Data: train, val, sealed test"] --> B["Match compute and tuning budget"]
  B --> M1["Tuned baseline: 3 seeds"]
  B --> M2["Candidate method: 3 seeds"]
  M1 --> S["Compute mean, spread, and paired gap"]
  M2 --> S
  S --> J{"Gap clearly larger than spread?"}
  J -->|Yes| K["Report gain and touch test once"]
  J -->|No| N["Inconclusive: add seeds or simplify"]
```

## Fair comparisons and tuning

A baseline is the reference system you compare against. If you spend a week tuning the learning rate, batch size, and weight decay of your new method while leaving the baseline at library defaults, you are comparing tuning effort rather than ideas. Give every contender the same search budget and record how each setting was chosen.

Keep the evaluation code identical across runs. Even small differences in tokenization, stopping rules, or prompt formatting can shift a score by more than the method itself.

## Held-out sets

Split your data into three roles before training begins. The **training set** updates the weights. The **validation set** guides design choices, early stopping, and hyperparameter tuning. The **test set** is held out completely and scored once at the end.

Every time you inspect a test score and tweak the model, you quietly leak information from the test set into your design decisions. Over dozens of tweaks, the test score becomes an optimistic estimate of how the model will behave on unseen data.

## Random seeds and spread

Training is noisy. Changing the **random seed** alters initial weights, mini-batch ordering, and dropout masks, producing a different final score even when the code and data are unchanged. Running multiple seeds turns a point estimate into a small sample with a center and a spread.

Three seeds is a practical starting minimum for small experiments when compute is tight, though five or more give tighter estimates. When comparing two systems, examine both the average scores and the **paired differences** computed seed by seed (using the same seed for both methods).

## Compute matching

More compute almost always helps a model. If a new method uses twice the parameters, trains for twice as many steps, or runs extra inference passes, its score gain might come purely from extra work. Match the comparison on the constraint that matters for your question: total FLOPs, parameter count, token count, or wall-clock time. State which quantity you matched and report the others beside it.

## Mean and spread formulas

Given $k$ scores $x_1, x_2, \dots, x_k$ from $k$ random seeds, compute the sample mean $\bar{x}$ and sample standard deviation $s$:

$$
\bar{x} = \frac{1}{k}\sum_{i=1}^{k} x_i, \qquad s = \sqrt{\frac{1}{k - 1}\sum_{i=1}^{k} (x_i - \bar{x})^2}
$$

Here $k$ is the number of seeds, $x_i$ is the score from seed $i$, $\bar{x}$ is the average across seeds, and $s$ measures how widely the scores scatter around that average. Dividing by $k - 1$ (Bessel's correction) avoids underestimating spread on a small sample of runs.

## The worked example

All numbers below are illustrative validation accuracies (in percent) from three matched seeds under the same compute budget:

| System | Seed 0 | Seed 1 | Seed 2 | Mean $\bar{x}$ | Sample std $s$ | Range |
|---|---|---|---|---|---|---|
| Untuned baseline | 68.0 | 69.0 | 70.0 | 69.0 | 1.0 | 2.0 |
| Tuned baseline | 71.0 | 72.0 | 73.0 | 72.0 | 1.0 | 2.0 |
| Candidate method | 72.0 | 72.5 | 73.0 | 72.5 | 0.5 | 1.0 |

Compute each step by hand:

1. **Untuned baseline:** mean is $(68.0 + 69.0 + 70.0) / 3 = 69.0$. Deviations from the mean are $-1.0, 0.0, +1.0$. Squared sum is $2.0$. Dividing by $k - 1 = 2$ gives variance $1.0$, so $s = 1.0$.
2. **Tuned baseline:** mean is $(71.0 + 72.0 + 73.0) / 3 = 72.0$. By the same deviations, $s = 1.0$.
3. **Candidate method:** mean is $(72.0 + 72.5 + 73.0) / 3 = 72.5$. Deviations are $-0.5, 0.0, +0.5$. Squared sum is $0.5$. Dividing by $2$ gives variance $0.25$, so $s = 0.5$.
4. **Compare gaps:** against the untuned baseline, the candidate looks $+3.5$ points better ($72.5 - 69.0$). Against the tuned baseline, the gap shrinks to $+0.5$ points ($72.5 - 72.0$), which is smaller than the baseline's standard deviation of $1.0$, and the ranges overlap completely (the candidate's worst seed, $72.0$, sits below the tuned baseline's best seed, $73.0$).
5. **Paired differences** (candidate minus tuned baseline): $+1.0, +0.5, 0.0$. The mean paired difference is $+0.5$ with sample std $0.5$.

The honest conclusion is clear: tuning the baseline explained $3.0$ of the apparent $3.5$ point gain. The remaining $+0.5$ point edge is inconclusive with three seeds; you would run more seeds or test whether the candidate lowers variance before declaring a win.

## Code: compare three seeds fairly

This script reproduces every mean, sample standard deviation, range, gap, and paired difference in the table above.

```python
import numpy as np

untuned = np.array([68.0, 69.0, 70.0])
tuned = np.array([71.0, 72.0, 73.0])
candidate = np.array([72.0, 72.5, 73.0])

for name, scores in [("untuned", untuned), ("tuned", tuned), ("candidate", candidate)]:
    mean = scores.mean()
    std = scores.std(ddof=1)
    span = scores.max() - scores.min()
    print(f"{name:10s} mean={round(mean, 3)}  std={round(std, 3)}  range={round(span, 3)}")

naive_gap = candidate.mean() - untuned.mean()
fair_gap = candidate.mean() - tuned.mean()
print("naive gap (vs untuned):", round(naive_gap, 3))
print("fair gap (vs tuned):   ", round(fair_gap, 3))

paired = candidate - tuned
print("paired diffs:", paired.tolist())
print("paired mean:", round(paired.mean(), 3), "paired std:", round(paired.std(ddof=1), 3))
```

## Where this shows up in LLMs

Comparing language model variants is expensive, so teams are often tempted to run one seed, compare against an outdated baseline, or mix inference budgets such as extra chain-of-thought tokens. Even for API-based evaluation where weights are fixed, sampling temperature and prompt wording introduce variance that acts like seed noise. Matching compute, tuning baselines equally, guarding the test split, and reporting spread turn fragile leaderboard claims into dependable engineering findings.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "You tune your new method's learning rate across ten trials but leave the baseline at its default. What goes wrong?",
      "options": [
        "The test set automatically doubles in size",
        "You measure tuning effort alongside the method, inflating the apparent gain",
        "The random seed stops affecting accuracy",
        "The baseline uses fewer tokens"
      ],
      "answer": 1,
      "explain": "Fair comparisons give both systems similar tuning budgets. Leaving the baseline untuned makes part of the tuning gain look like a win for the new idea."
    },
    {
      "q": "In the worked example, how much of the apparent +3.5 point gain disappeared once the baseline was tuned?",
      "options": [
        "0.5 points",
        "1.0 point",
        "2.0 points",
        "3.0 points"
      ],
      "answer": 3,
      "explain": "The untuned baseline averaged 69.0 and the tuned baseline averaged 72.0, accounting for 3.0 points. Only 0.5 points remained between the tuned baseline and the candidate."
    },
    {
      "q": "Why does the sample standard deviation formula divide by k minus 1 instead of k?",
      "options": [
        "To avoid underestimating spread when computed from a small sample of seeds",
        "To make the average equal zero",
        "Because seed 0 is always ignored",
        "To guarantee the candidate wins"
      ],
      "answer": 0,
      "explain": "Because the sample mean is estimated from the same k runs, the deviations sit slightly closer to it than to the true mean. Dividing by k minus 1 corrects that downward bias."
    },
    {
      "q": "When should you score the held-out test set?",
      "options": [
        "After every hyperparameter trial to pick the best run",
        "During training to trigger early stopping",
        "Once, after all design and tuning choices are finalised on the validation set",
        "Before splitting off the validation set"
      ],
      "answer": 2,
      "explain": "Selecting hyperparameters or stopping points on the test set leaks information from it into your model choices. Use the validation set for iteration and touch the test set once."
    }
  ]
}
```
