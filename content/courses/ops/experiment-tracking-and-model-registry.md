---
title: "Experiment tracking and model registries"
summary: "Record each training run's code, data, settings, seed and metrics, then compare runs fairly and promote models through registry stages."
---

Six weeks after a training run, someone asks why the model in production is better than last month's. Nobody can say. The run was started from a laptop, the dataset was edited in place, and the settings existed only in a shell history. Experiment tracking fixes this. It writes down, for every training run, what went in and what came out, so a result can be explained and repeated.

The diagram shows how a finished run's record travels into a registry.

```mermaid
flowchart LR
    T["Training run"] --> R["Run record: code, data, settings, seed, metrics"]
    R --> C["Candidate"]
    C --> S["Staging: held-out tests"]
    S --> P["Production"]
    S --> X["Rejected"]
    P --> A["Archived previous version"]
```

## What a run must record

A training run is one execution of a training job with a fixed set of inputs. Five things decide what the run produces, so all five belong in the record.

The code version is the commit hash of the code that ran. The data version is a fixed name plus a hash of the exact dataset, so that "reviews-v3" always means the same bytes. The hyperparameters are the settings you choose before training, such as learning rate and batch size. The seed is the number that starts the random number generator, which sets the initial weights and the order of the training examples. The metrics are the numbers measured at the end, such as validation loss, which is the loss on examples the model did not train on.

A run record is structured data, not a note. Each field has a name, so you can filter every run by learning rate or sort them by validation loss.

## Comparing runs by a metric

Lower validation loss is better, so the simplest comparison picks the run with the smallest value. This works only if the runs used the same data version, and it works best when they share a seed. A shared seed means the two runs start from the same weights and see the examples in the same order, so the difference comes from the settings rather than the luck of the start.

A shared seed does not make one run trustworthy. It still measures a single outcome of the random process. To judge a configuration, run it with several seeds and report the mean and the spread. For $n$ runs with validation losses $x_1, \ldots, x_n$, the mean is

$$\bar{x} = \frac{1}{n} \sum_{i=1}^{n} x_i$$

where $\bar{x}$ is the average loss and the sum runs over all runs. The sample standard deviation is

$$s = \sqrt{\frac{1}{n-1} \sum_{i=1}^{n} \left(x_i - \bar{x}\right)^2}$$

where $s$ is the spread, the typical distance of a run from the mean. The $n-1$ corrects for estimating the mean from the same data.

## The worked example

Four configurations were trained, each with three seeds (0, 1 and 2). The numbers are illustrative.

| Config | Learning rate | Batch | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|---|
| A | 0.1 | 32 | 0.38 | 0.61 | 0.55 |
| B | 0.01 | 32 | 0.44 | 0.42 | 0.43 |
| C | 0.001 | 64 | 0.46 | 0.45 | 0.47 |
| D | 0.01 | 128 | 0.40 | 0.41 | 0.39 |

Start with the rule "pick the lowest seed 0 loss". That picks A, at 0.38. Now look at the other two seeds for A. They give 0.61 and 0.55, far worse. A's good result was a lucky seed, not a stable configuration.

Use a better rule: pick the lowest mean validation loss over the three seeds, and break ties with the smaller spread. For configuration D, the mean is $(0.40 + 0.41 + 0.39) / 3 = 0.400$. The deviations from the mean are 0, 0.01 and $-0.01$, so $s = \sqrt{0.0002 / 2} = 0.01$. For configuration A, the mean is $(0.38 + 0.61 + 0.55) / 3 = 0.513$ and the spread is about 0.119. A large learning rate is one plausible cause of that instability, but the record alone does not prove it.

So D wins. Its mean is the lowest, at 0.400, and its spread is 0.01. B and C have spreads of 0.01 too, with means of 0.430 and 0.460. The gap between A and D is far larger than the seed spread, so the decision is clear here.

The code below builds twelve run records, one per configuration and seed, and prints the comparison table.

```python
import statistics

# Illustrative validation losses: four configurations, three seeds each
configs = [
    {"name": "A", "lr": 0.1, "batch": 32, "losses": [0.38, 0.61, 0.55]},
    {"name": "B", "lr": 0.01, "batch": 32, "losses": [0.44, 0.42, 0.43]},
    {"name": "C", "lr": 0.001, "batch": 64, "losses": [0.46, 0.45, 0.47]},
    {"name": "D", "lr": 0.01, "batch": 128, "losses": [0.40, 0.41, 0.39]},
]

# One run record per (configuration, seed)
runs = []
for c in configs:
    for seed, loss in enumerate(c["losses"]):
        runs.append({
            "code_version": "git:4e2b9a1",
            "data_version": "reviews-v3",
            "hyperparameters": {"lr": c["lr"], "batch": c["batch"]},
            "seed": seed,
            "metrics": {"val_loss": loss},
        })

rows = []
for c in configs:
    vals = [r["metrics"]["val_loss"] for r in runs
            if r["hyperparameters"] == {"lr": c["lr"], "batch": c["batch"]}]
    rows.append((c["name"], c["lr"], c["batch"], vals[0],
                 statistics.mean(vals), statistics.stdev(vals)))

print(f"{'cfg':<4}{'lr':>7}{'batch':>7}{'seed0':>7}{'mean':>7}{'std':>7}")
for name, lr, b, s0, m, sd in rows:
    print(f"{name:<4}{lr:>7}{b:>7}{s0:>7.3f}{m:>7.3f}{sd:>7.3f}")

best_single = min(rows, key=lambda r: r[3])
best_mean = min(rows, key=lambda r: (round(r[4], 6), r[5]))
print("best by seed 0 alone:", best_single[0])
print("best by mean over 3 seeds:", best_mean[0])
print("run records stored:", len(runs))
```

Expected output: the table shows A with mean 0.513 and std 0.119, B with 0.430 and 0.010, C with 0.460 and 0.010, and D with 0.400 and 0.010. The best by seed 0 alone is A. The best by mean over three seeds is D. There are 12 run records.

## Reproducibility failure modes

Four failures make a result impossible to repeat. The first is an unrecorded data change. A file is edited in place, or a filter is changed, and the name stays the same. The fix is to hash the dataset and store the hash in the record.

The second is an unrecorded code change, usually uncommitted edits in the working folder. The fix is to refuse to log a run from a dirty tree, or to store the diff with the run.

The third is nondeterministic kernels. Some GPU operations add up numbers in an order that can change between runs, so the same seed gives slightly different losses. Record the hardware and library versions, and treat differences inside the seed spread as noise.

The fourth is a changed default. A library updates a setting you never wrote down. Record every setting, including the defaults.

## Model registries and promotion

A model registry is a catalogue of model versions. Each entry links to the run record that produced it. Versions move through stages. A candidate has finished training and passed basic checks. A staging version is evaluated on a held-out test set. A production version serves users, and an archived version is a former production version kept for rollback.

Promotion needs written rules. A reasonable rule is that a candidate moves to production only if its mean metric beats the current production model by more than the seed spread, passes the safety checks, and has a complete run record. Rollback is the same operation in reverse: point production back at the archived version.

## Where this shows up in LLMs

Fine-tuning a language model creates many runs, each with its own data mix and seed. Teams keep the same record for every checkpoint and compare checkpoints on a fixed evaluation set before promoting one.
## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A run used a dataset that someone edited in place under the same name. Which record field would reveal this?",
      "options": [
        "The data version, if it stores a hash of the file",
        "The seed, because seeds change when files change",
        "The learning rate, because a changed file needs a new rate",
        "The validation loss, because a changed file always raises it"
      ],
      "answer": 0,
      "explain": "A name alone does not identify bytes, so a hash in the data version field shows the change. The seed controls randomness, not file content, and a changed file does not always raise the loss."
    },
    {
      "q": "In the worked example, what is the mean validation loss of configuration D over its three seeds?",
      "options": [
        "0.380",
        "0.410",
        "0.390",
        "0.400"
      ],
      "answer": 3,
      "explain": "The three losses are 0.40, 0.41 and 0.39, which add to 1.20. Divided by 3 that is 0.400. The 0.390 is the seed 2 value alone, which is the wrong quantity."
    },
    {
      "q": "Two configurations were both trained with seed 0. Does this make a single-seed comparison reliable?",
      "options": [
        "Yes, a shared seed removes all the noise from the comparison",
        "No, a shared seed only pairs the starts, so one seed can still mislead and several seeds are needed",
        "Yes, as long as the learning rates are different",
        "No, because seeds cannot be stored in a run record"
      ],
      "answer": 1,
      "explain": "A shared seed makes the two runs start the same way, but the result still reflects one random outcome. Averaging several seeds is what shows whether a gap is real."
    },
    {
      "q": "A candidate beats production by 0.004 in validation loss, but the seed spread for the configuration is 0.010. Under the promotion rule in this lesson, what should happen?",
      "options": [
        "Promote it, because any decrease in loss counts",
        "Delete the current production model",
        "Keep it out of production, because the gap is smaller than the seed spread",
        "Remove its run record so the comparison is cleaner"
      ],
      "answer": 2,
      "explain": "The rule requires the gain to exceed the seed spread, and 0.004 is smaller than 0.010, so the gain could be noise. Deleting the production model or the run record would remove the evidence needed to decide."
    }
  ]
}
```
