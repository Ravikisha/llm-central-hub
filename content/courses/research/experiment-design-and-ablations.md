---
title: "Experiment design and ablations"
summary: "An experiment answers one question. State a hypothesis, keep everything else fixed, and use an ablation table to show which part of your method is responsible for the gain."
---

You have an idea that you think improves a model. You try it, the number goes up, and you are tempted to write it down. Stop before you do. A number going up tells you the new system scored higher. It does not tell you why. Experiment design is the set of habits that turns "it went up" into a claim you can defend.

The shape of a good experiment is a question, a comparison, and a list of things you held still.

```mermaid
flowchart LR
  H["Hypothesis: adding A improves accuracy"] --> C["Control: same data, seeds, budget"]
  C --> V["Change one thing: add A"]
  V --> M["Measure over several seeds"]
  M --> AB["Ablate: remove each part of the full method"]
  AB --> T{"Does each part earn its place?"}
  T -->|Yes| K["Keep it, report its effect"]
  T -->|No| X["Drop it, simplify the method"]
```

## State a hypothesis

A hypothesis is a claim that could be false. "Our method is better" is not a hypothesis, because it does not say better at what, or by how much, or why. "Adding a gating layer improves accuracy on the held-out set when training data is small" is one. It names a change, a metric, and a condition under which it should matter. Write it down before you run anything, so you cannot quietly move the goal after you see the results.

## Controls

A control is the run that shares everything with your experiment except the one thing you changed. The baseline is a control. So is a run with the new component switched off but the rest of the code unchanged. Controls protect you from a gain caused by something you did not mean to change, such as a longer training run, a different learning rate schedule, or a different number of parameters.

Give the baseline the same care you give your method. Tune its learning rate with the same budget. A baseline that was not tuned is the most common reason a paper's gain disappears on reading.

## Change one thing at a time

If you change three things and the result improves, you do not know which change helped, or whether one of them hurt while another helped more. Change one thing, measure, then decide. When you must change several things together, such as a new architecture with a new loss, treat that as a single bundled change and ablate it into parts later.

## Ablation tables

An ablation removes or disables one part of the full method and measures the drop. If removing a part hurts, the part contributes. If removing it does nothing, the part is decoration. The standard way to present this is a table with one row per configuration, including the baseline and the full method.

When two parts are both added, the effects may not add up. The gap between the combined gain and the sum of the separate gains is called an interaction. It can be the most interesting finding in the table.

## The worked example

Here is a fictional ablation. All numbers are invented for illustration and do not come from any real system. The metric is accuracy in percent, measured on the same held-out set with three seeds, and the table gives the mean.

| Configuration | Accuracy (%) | Gain over baseline |
|---|---|---|
| Baseline | 71.2 | 0.0 |
| Baseline plus A | 73.0 | +1.8 |
| Baseline plus B | 72.1 | +0.9 |
| Baseline plus A and B | 74.5 | +3.3 |

Read the table in steps. Component A adds 1.8 points alone. Component B adds 0.9 alone. If the two were independent, the combination should add $1.8 + 0.9 = 2.7$ points, giving 73.9. The observed combination is 74.5, which is 0.6 points higher than that. So A and B help each other a little. You can now write one sentence the table supports: "A contributes most of the gain, B adds a smaller, complementary improvement, and the two interact positively."

Notice what the table does not say. It does not say A is the reason the method works in general. It says A helps on this dataset, with this baseline, at this budget. The claim must match the evidence, and the evidence is one dataset.

## Code: compute the gains and the interaction

The block below recomputes the gains from the table and the interaction term. Use it to check your own tables before you publish them.

```python
import numpy as np

configs = {
    "baseline": 71.2,
    "A": 73.0,
    "B": 72.1,
    "A+B": 74.5,
}

base = configs["baseline"]
for name, acc in configs.items():
    print(f"{name:10s} gain: {round(acc - base, 2):+.2f}")

expected = (configs["A"] - base) + (configs["B"] - base)
interaction = (configs["A+B"] - base) - expected
print("sum of separate gains:", round(expected, 2))
print("interaction:", round(interaction, 2))

# Spread over seeds: the gain only counts if it is larger than the noise.
seed_scores_base = np.array([71.0, 71.4, 71.2])
seed_scores_a = np.array([72.8, 73.3, 72.9])
print("baseline std:", round(seed_scores_base.std(ddof=1), 3))
print("A std:", round(seed_scores_a.std(ddof=1), 3))
```

The seed scores in the last part are also fictional. They show the check you should make: the difference between the means (about 1.8) should be clearly larger than the spread inside each group (a few tenths).

## Where this shows up in LLMs

Modern model papers rely on ablations. A paper that changes the tokenizer, the data mixture, and the training schedule at once cannot tell a reader which change matters. Papers that separate these changes, and report the interaction, teach the field far more than a single headline score. When you read a language model paper, look for the ablation table first. If it is missing, the claim is weaker than the abstract makes it sound.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why is a baseline that was never tuned a problem?",
      "options": ["It runs too fast", "Reviewers cannot read it", "It uses too few parameters", "It makes the new method look better than it is"],
      "answer": 3,
      "explain": "A comparison is fair only when both sides get comparable effort. An untuned baseline inflates the gain, so the reader cannot tell how much of it is real."
    },
    {
      "q": "In the worked example, what is the interaction between A and B?",
      "options": ["Zero, because the numbers add up", "2.7 points, the sum of the separate gains", "0.6 points, the amount by which the combined gain exceeds the sum of the separate gains", "-0.6 points, because the combination is worse"],
      "answer": 2,
      "explain": "The separate gains sum to 2.7, but the combined gain is 3.3. The extra 0.6 is the interaction. You need the table, not just the combined row, to see it."
    },
    {
      "q": "A paper changes three things at once and reports one gain. What is the main weakness?",
      "options": ["You cannot tell which change caused the gain", "The paper is too short", "Three changes always cancel out", "The metric must be wrong"],
      "answer": 0,
      "explain": "With several changes bundled together, the gain has no clear cause. An ablation that separates them is what makes the claim specific."
    },
    {
      "q": "Which hypothesis is testable?",
      "options": ["Our method is better", "The idea is elegant", "The future belongs to gated models", "Adding a gating layer improves held-out accuracy when training data is small"],
      "answer": 3,
      "explain": "A testable hypothesis names a change, a metric, and a condition. The other options are opinions that no experiment can settle as written."
    }
  ]
}
```
