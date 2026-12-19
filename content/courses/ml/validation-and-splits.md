---
title: "Validation and honest splits"
summary: "Hold data back for tuning and for a final test, and keep information from the test set out of every earlier step."
---

A model scored on the examples it learned from will look brilliant, and that score tells you very little. To judge a model honestly, you need examples it has never seen. The question this lesson answers is how to hold some examples back without cheating yourself.

## Three sets, three jobs

Look at the workflow below. Labelled data is split once, at the start, into three sets. Each has one job, and the test set is touched only at the very end.

```mermaid
flowchart TB
  A["All labelled data, shuffled"] --> B["Split once, at the start"]
  B --> C["Train set, 70%"]
  B --> D["Validation set, 15%"]
  B --> E["Test set, 15%, locked away"]
  C --> F["Fit model with a setting"]
  D --> G["Score each setting, keep the best"]
  F --> G
  G --> H["Refit on train and validation"]
  H --> I["Score once on the test set"]
  E --> I
```

The **training set** fits the weights. The **validation set** compares choices such as the polynomial degree or regularisation strength. Those choices are called **hyperparameters**, because you set them yourself rather than learn them from the training data. The **test set** gives one final, honest score, and you look at it once.

Why keep a separate validation set? If you pick the best hyperparameter by its test score, the test score is now flattered, because the test set helped choose the model. The validation set absorbs that selection so the test set stays clean.

## The idea of leakage

**Leakage** is any way that information from the validation or test set reaches training. It makes scores look better than the model deserves, and it is easy to do by accident. Common forms:

- Scaling or normalising the data with statistics (means, standard deviations) computed on all the data, before the split.
- The same example, or a near copy of it, appearing in both training and test sets.
- Features that are only known after the event you are predicting.
- Trying many settings and reporting the best test score.

The rule is simple: fit every step, including preprocessing, using the training set only. Then apply it unchanged to the other sets.

For time-ordered data, such as stock prices or user logs, a random shuffle also leaks, because the model would train on tomorrow to predict yesterday. There, the split must follow time: train on the past, test on the future.

## Worked example

Start with 1,000 labelled rows and split them 70, 15 and 15 per cent:

- Training: $0.70 \times 1000 = 700$ rows
- Validation: $0.15 \times 1000 = 150$ rows
- Test: $0.15 \times 1000 = 150$ rows

Check: $700 + 150 + 150 = 1000$.

Now the leakage. Suppose the training values are $2, 4, 6, 8$ and the test values are $10, 12$. A model that standardises its inputs subtracts the mean and divides by the standard deviation. The standard deviation here is the population form, the square root of the average squared deviation.

**Honest way**, using training data only:

- Mean: $(2 + 4 + 6 + 8) / 4 = 5.0$
- Deviations: $-3, -1, 1, 3$, squares $9, 1, 1, 9$, average $20 / 4 = 5$
- Standard deviation: $\sqrt{5} = 2.236$
- Test value 10 becomes $(10 - 5.0) / 2.236 = 2.236$

**Leaky way**, using all six values:

- Mean: $(2 + 4 + 6 + 8 + 10 + 12) / 6 = 42 / 6 = 7.0$
- Standard deviation: $\sqrt{70 / 6} = 3.416$
- Test value 10 becomes $(10 - 7.0) / 3.416 = 0.878$

The test set pulled the mean from 5.0 to 7.0, so the model sees a different scale. The honest version is the one that matches what would happen in production, where the future data is not available when you fit the scaler.

## Try it

The split and the leakage check in numpy. Press **Run**.

```python
import numpy as np

rng = np.random.default_rng(0)
idx = rng.permutation(1000)               # shuffle the row numbers
train_idx = idx[:700]
val_idx = idx[700:850]
test_idx = idx[850:]
print("sizes:", len(train_idx), len(val_idx), len(test_idx))

train = np.array([2.0, 4.0, 6.0, 8.0])
test = np.array([10.0, 12.0])

mu, sd = train.mean(), train.std()        # honest: training data only
print("honest mean, std:", round(mu, 3), round(sd, 3))
print("honest test value:", round((10 - mu) / sd, 3))

both = np.concatenate([train, test])
mu2, sd2 = both.mean(), both.std()        # leaky: uses the test data too
print("leaky mean, std:", round(mu2, 3), round(sd2, 3))
print("leaky test value:", round((10 - mu2) / sd2, 3))
```

## Where this shows up in LLMs

Language models are evaluated on held-out text, and developers keep benchmark questions out of training data as far as they can. When a model's answers match the test questions too closely, the usual suspect is leakage from training. The same three-set discipline applies at every scale.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "You pick the polynomial degree by its test score, then report that same test score. What is wrong?",
      "options": ["Nothing, the test set is for tuning", "The score is now optimistic, because the test set helped choose the model", "Test sets must be larger than training sets", "Validation sets are unnecessary"],
      "answer": 1,
      "explain": "Choosing by test score uses the test set in the selection, so the reported score is flattered. Tuning belongs on the validation set. The tempting wrong answer treats the test set as a tuning tool."
    },
    {
      "q": "Which of these is a hyperparameter?",
      "options": ["A weight of a linear model", "The learning rate", "The prediction for one example", "The gradient at one point"],
      "answer": 1,
      "explain": "A hyperparameter is a setting you choose before training, such as the learning rate, the degree or lambda. Weights and gradients are computed during training."
    },
    {
      "q": "Using the worked example, what is the honest standardised value of the test point 10?",
      "options": ["0.878", "2.236", "3.416", "7.0"],
      "answer": 1,
      "explain": "The honest mean is 5.0 and the standard deviation is 2.236, so (10 - 5) / 2.236 = 2.236. The leaky answer 0.878 comes from using the test data in the mean."
    },
    {
      "q": "Why should time-ordered data not be shuffled before splitting?",
      "options": ["Shuffling is not allowed", "Shuffling makes the test set empty", "Future rows would leak into training, so the test would not test forecasting", "Time series have no test set"],
      "answer": 2,
      "explain": "A shuffled split lets the model learn from later rows and predict earlier ones. A time-based split keeps the test set in the future, which is what forecasting requires."
    }
  ]
}
```
