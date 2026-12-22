---
title: "ML engineer track"
summary: "A 12-week plan for engineers building, validating, calibrating, deploying and monitoring predictive models across tabular and neural data."
---

An ML engineer turns messy historical data into models that keep working after deployment. While much public attention focuses on large language models, production teams still rely on regression, classification, gradient boosting, calibration and honest data splits every day. Good ML engineering catches leakage before training, beats simple baselines fairly, and detects when live inputs shift away from training data.

Read the diagram from top to bottom. It captures the repeating loop an ML engineer owns, from data contracts and honest splits through monitoring and retraining triggers.

```mermaid
flowchart TB
    A["Data contracts and splits (python, computer-science)"] --> B["Baselines and features (math, ml)"]
    B --> C["Neural and text models (dl, nlp)"]
    C --> D["Calibration and eval (ml, research)"]
    D --> E["Serve and monitor drift (ops, ecosystem)"]
    E -->|"drift alert"| A
```

## The role

ML engineers combine statistical discipline with software engineering. They frame prediction targets carefully, prevent train-test leakage, engineer or select informative features, train simple baselines before trying complex architectures, verify probability calibration, package models behind versioned services, and watch live inputs for drift. They spend as much time debugging data pipelines and metric definitions as tuning model hyperparameters.

These habits translate directly to LLM work too. Evaluation splits, baseline comparisons, class imbalance checks and drift alerts apply whether your model scores fraud risk on a table or classifies support tickets with a transformer.

## What it covers in this site

This track links twelve existing course folders (listed here in plain text): `python` and `math` build NumPy workflows, linear algebra, calculus and probability. `ml` is the anchor course, covering linear and logistic regression, regularisation, honest validation splits, metrics, trees, boosting, clustering, feature engineering and calibration. `dl` extends those ideas to neural networks and backpropagation. `computer-science` supplies database, networking and distributed-systems basics. `ops` and `ecosystem` handle registries, data lineage, CI/CD, canary releases, data contracts and drift detection. `nlp`, `eng`, `research`, `projects` and `capstones` connect classical ML skills to text models, experiment hygiene and shipped services.

## Twelve-week study plan

This plan uses an illustrative pace of 9 hours per week, totalling 108 hours across 12 weeks. Keep a running notebook logging every split definition, baseline score and error bucket.

| Week | Hours | Course folders | Main output |
|---|---|---|---|
| 1 | 9 | `python`, `math` | Exploratory data script and probability drills |
| 2 | 9 | `ml` | Linear and logistic regression baselines |
| 3 | 9 | `ml` | Leak-free split and regularisation experiment |
| 4 | 9 | `ml` | Decision tree, ensemble and boosting comparison |
| 5 | 9 | `ml` | Feature preprocessing and calibration checks |
| 6 | 9 | `dl` | Feedforward classifier and training curves |
| 7 | 9 | `nlp` | TF-IDF vs embedding text-classification baseline |
| 8 | 9 | `computer-science` | Indexing, caching and service-latency notes |
| 9 | 9 | `ops`, `ecosystem` | Model registry, lineage and data-contract sketch |
| 10 | 9 | `ops`, `research` | Data-drift check and canary rollback checklist |
| 11 | 9 | `eng`, `capstones` | Versioned pipeline comparing baseline vs model |
| 12 | 9 | `capstones` | Serving container health checks and drift report |

Structure the schedule into three four-week checkpoints:

- **Weeks 1 to 4 (tabular core):** Lock in target definitions, leakage checks and simple baselines before trying boosted trees. Explain every split choice and held-out metric trade-off.
- **Weeks 5 to 8 (calibration, neural and systems):** Fit preprocessing inside cross-validation, check calibration, build one neural classifier and one text baseline, and trace service latency.
- **Weeks 9 to 12 (delivery and reliability):** Add lineage metadata, automated tests, health checks, a canary rollout plan and a drift alert on shifted inputs.

## The formulas

On binary classification tasks with uneven classes, accuracy hides failure modes. Use precision $P$, recall $R$ and their harmonic mean $F_1$:

$$
F_1 = \frac{2 \cdot P \cdot R}{P + R}
$$

Here $P = \text{TP} / (\text{TP} + \text{FP})$ measures how many predicted positives are truly positive, and $R = \text{TP} / (\text{TP} + \text{FN})$ measures how many true positives were caught. To judge whether predicted probabilities $p_i$ match outcomes $y_i \in \{0, 1\}$, compute the Brier score:

$$
\text{BS} = \frac{1}{n} \sum_{i=1}^{n} (p_i - y_i)^2
$$

Here $n$ is the number of examples. Lower Brier scores indicate better-calibrated probability estimates.

## The worked example

At 9 hours per week, 12 weeks total 108 study hours.

Now evaluate an illustrative 10-example binary validation slice at threshold 0.5:

- True labels: `[1, 1, 1, 1, 0, 0, 0, 0, 0, 0]`
- Predicted probabilities: `[0.90, 0.70, 0.40, 0.80, 0.60, 0.55, 0.10, 0.30, 0.15, 0.05]`

Applying threshold 0.5 produces 3 true positives (TP), 2 false positives (FP), 1 false negative (FN) and 4 true negatives (TN). Precision is $3 / (3 + 2) = 0.6$, recall is $3 / (3 + 1) = 0.75$, and $F_1 = 2 \cdot 0.6 \cdot 0.75 / (0.6 + 0.75) = 0.667$. Notice that recall looks stronger than precision because two negative examples crossed 0.5 (0.60 and 0.55). Averaging the squared probability errors across all 10 examples yields a Brier score of 0.129.

## Code

This script checks the 108-hour plan and reproduces every classification and calibration metric above.

```python
hours_per_week = 9
weeks = 12
total_hours = hours_per_week * weeks
print("ML track total hours:", total_hours)

y_true = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
p_pred = [0.90, 0.70, 0.40, 0.80, 0.60, 0.55, 0.10, 0.30, 0.15, 0.05]
threshold = 0.5
y_hat = [1 if p >= threshold else 0 for p in p_pred]

tp = sum(1 for yt, yh in zip(y_true, y_hat) if yt == 1 and yh == 1)
fp = sum(1 for yt, yh in zip(y_true, y_hat) if yt == 0 and yh == 1)
fn = sum(1 for yt, yh in zip(y_true, y_hat) if yt == 1 and yh == 0)
tn = sum(1 for yt, yh in zip(y_true, y_hat) if yt == 0 and yh == 0)

precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)
brier = sum((p - yt) ** 2 for p, yt in zip(p_pred, y_true)) / len(y_true)

print("Counts -> TP:", tp, "FP:", fp, "FN:", fn, "TN:", tn)
print("Precision:", round(precision, 3), "Recall:", round(recall, 3), "F1:", round(f1, 3))
print("Brier score:", round(brier, 3))
```

## Skills checklist

Check off each item once you can build or verify it without a tutorial.

**Modelling and validation**
- [ ] Build train, validation and test splits without target or temporal leakage, fitting scalers only on training folds.
- [ ] Ship a linear or logistic baseline before training boosted trees or neural networks.
- [ ] Pick metrics matching error costs (precision, recall, $F_1$ or Brier score) instead of raw accuracy.
- [ ] Plot calibration or compute Brier score, and choose a threshold tied to error impact.

**Systems and delivery**
- [ ] Track datasets, features, parameters and artefacts reproducibly (see MLflow and DVC walkthroughs in `ops`).
- [ ] Enforce data contracts so missing fields or bad types fail loudly before scoring.
- [ ] Serve a model with readiness checks, structured logs and a rollback switch.

**Monitoring and reliability**
- [ ] Track feature drift, prediction rates and delayed ground-truth labels.
- [ ] Slice errors by subgroup or time window so regressions do not hide in averages.

## Project ideas

- **Calibrated risk benchmark (`ml`):** Compare logistic regression, random forests and gradient boosting on an imbalanced dataset with a split audit, Brier scores and three error slices.
- **Text ticket router (`nlp`, `dl`, `ops`):** Compare TF-IDF against a compact neural classifier, then serve the winner behind a validated endpoint with health checks.
- **Drift and rollback drill (`ops`, `ecosystem`):** Replay a clean stream then a shifted batch (dropped feature, outliers), trigger a drift alert and rehearse rollback to the prior version.

## Capstone to build

Build a versioned binary or multiclass classification pipeline on a public dataset with strict train, validation and test splits. Benchmark a simple linear baseline against a gradient-boosted model or small neural network, inspect error slices, calibrate output probabilities, and wrap the winner in a containerised endpoint with health checks. Finish with a drift report comparing live-style shifted batches against the training distribution. Use `ml`, `ops` and `capstones` as reference material.

## Where this shows up in LLMs

Classical ML skills underpin modern LLM systems in subtle ways. Teams use calibrated classifiers for safety filtering, spam screening and model routing, and rely on honest splits, regression checks and drift monitoring whenever fine-tuned weights or user traffic evolve.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why is recall (0.75) higher than precision (0.6)?",
      "options": [
        "There are two false positives but only one false negative",
        "The Brier score is above 0.5",
        "The threshold was set to 0.9 instead of 0.5",
        "There are more positive labels than negative labels"
      ],
      "answer": 0,
      "explain": "With TP = 3, FP = 2 and FN = 1, precision (3/5 = 0.6) is dragged down by two false positives, while recall (3/4 = 0.75) loses only one missed positive. Positive labels actually make up only 4 of the 10 examples."
    },
    {
      "q": "What does a lower Brier score indicate about predicted probabilities?",
      "options": [
        "The model uses fewer parameters",
        "Training completed in fewer epochs",
        "The squared error between probabilities and true binary outcomes is smaller",
        "The model always predicts 0.5"
      ],
      "answer": 2,
      "explain": "Brier score averages (p_i - y_i)^2 across examples, so smaller values mean probabilities track actual outcomes more closely. Always predicting 0.5 yields 0.25, worse than the worked example's 0.129."
    },
    {
      "q": "Why should an ML engineer keep a simple linear baseline before tuning a complex model?",
      "options": [
        "Complex models cannot run without linear regression weights",
        "It reveals whether added complexity actually improves held-out performance",
        "It eliminates the need for a validation split",
        "It guarantees zero drift after deployment"
      ],
      "answer": 1,
      "explain": "A simple baseline verifies the pipeline end to end and sets a benchmark worth beating. It never removes the need for honest splits or drift monitoring."
    },
    {
      "q": "Which course folder in this site covers registries, CI/CD, canary releases and drift detection?",
      "options": [
        "hardware",
        "arch",
        "compilers",
        "ops"
      ],
      "answer": 3,
      "explain": "The ops folder focuses on running and watching models in production, including experiment tracking, registries, CI/CD, canary releases and drift detection."
    }
  ]
}
```
