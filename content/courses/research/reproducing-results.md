---
title: "Reproducing a result"
summary: "A result you cannot rerun is a story. Fix the seeds, versions and splits, then run the experiment several times and report the spread, not one lucky number."
---

You read a paper that reports 74 percent accuracy. You run the released code and get 69. Is the paper wrong, is your code wrong, or did you run something slightly different? Reproduction is the work of answering that question. It is less glamorous than inventing a method, and it is where most hidden mistakes in machine learning are found.

Reproduction has a simple shape. You take the same inputs, run the same steps, and compare the outputs. Each word in that sentence hides a decision.

```mermaid
flowchart TB
  A["Pin the environment: versions, hardware"] --> B["Fix the data: exact files and splits"]
  B --> C["Fix the randomness: seeds for every source"]
  C --> D["Run the experiment N times"]
  D --> E["Report mean and standard deviation"]
  E --> F{"Does the paper fall inside the spread?"}
  F -->|Yes| G["Reproduced within noise"]
  F -->|No| H["Look for the cause before claiming anything"]
```

## Pin the environment

Record the Python version, the library versions, the CUDA version if you use a GPU, and the commit of the code you ran. A new minor version of a numerical library can change a default, and a changed default can move a result. Write these into a file next to your results. Future you will need them.

## Fix the data and the splits

Many "irreproducible" results come from the data. The paper may say "we use the standard split", but there are several standard splits. Check whether the test set was used for model selection. Check whether duplicates leaked between train and test. Keep a copy of the exact files you used and a hash of each, so you can prove later that two runs saw the same bytes.

## Fix the randomness

Randomness enters through the weight initialization, the order of training examples, dropout, data augmentation, and sometimes the hardware itself. Set a seed for each source. In Python with NumPy, use a generator object, not the global state:

```python
rng = np.random.default_rng(seed)
```

A fixed seed makes one run repeatable. It does not make the result true. One seed gives you one sample from a distribution of outcomes.

## Report the spread

The honest report of a stochastic experiment is a mean and a standard deviation over several seeds, usually at least five. A single run tells you nothing about how much the number would move if you had chosen another seed. If the paper's gain is smaller than the spread across seeds, the gain is not yet established.

Use the sample standard deviation (divide by $n-1$, not $n$) and say how many runs you used. The mean $\bar{x}$ and sample standard deviation $s$ over $n$ runs are:

$$
\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i, \qquad s = \sqrt{\frac{1}{n-1}\sum_{i=1}^{n}(x_i - \bar{x})^2}
$$

Here $x_i$ is the score from run $i$, and $n$ is the number of runs.

## The worked example

Suppose a paper reports a test error of 0.10 for its method, and you run it five times. Your five test errors are 0.12, 0.11, 0.13, 0.12 and 0.14. (These are fictional numbers, chosen to show the arithmetic.) Their mean is $0.124$ and their sample standard deviation is about $0.011$. The paper's 0.10 lies about two standard deviations below your mean.

Two conclusions follow. The gap between your run and the paper is larger than your own noise, so something differs: a data split, a setting, or a bug. Also, the paper reports one number with no spread, so you cannot tell whether its 0.10 was a typical run or its best one. Either way, you now have a concrete thing to investigate, which is more useful than "it didn't match".

## Code: five seeds, mean and spread

The block below runs the same small experiment with five seeds. The task is fitting a line to noisy data by gradient descent. The data are synthetic, so the numbers mean nothing outside this example. The structure is what matters: one function that takes a seed, a loop over seeds, and a summary at the end.

```python
import numpy as np

def make_data(rng, n):
    x = rng.uniform(-1, 1, size=n)
    y = 2.0 * x + 0.5 + rng.normal(0, 0.3, size=n)
    return x, y

def run_experiment(seed):
    rng = np.random.default_rng(seed)     # every random draw comes from this generator
    x_train, y_train = make_data(rng, 160)
    x_test, y_test = make_data(rng, 40)
    w, b, lr = 0.0, 0.0, 0.1
    for _ in range(500):
        err = (w * x_train + b) - y_train
        w -= lr * 2 * np.mean(err * x_train)
        b -= lr * 2 * np.mean(err)
    return np.mean((w * x_test + b - y_test) ** 2)

scores = np.array([run_experiment(seed) for seed in range(5)])
print("test MSE per seed:", np.round(scores, 4))
print("mean:", round(scores.mean(), 4))
print("std (n-1):", round(scores.std(ddof=1), 4))
```

Notice `ddof=1`, which gives the sample standard deviation. Notice that the test data come from the same generator as the training data, so changing the seed changes both. Running the block twice should print identical lines, which is the first check of any reproduction.

## Where this shows up in LLMs

Large language model results are expensive to rerun, so most papers report one training run. That is a reason to read their claims more carefully, not less. When a model card reports a benchmark score, ask which evaluation harness, prompt format, and decoding setting produced it. Small changes in those can move a score by more than the gain a paper claims.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "You rerun a paper's code and get a different number from one run. What should you do first?",
      "options": ["Report the paper as wrong", "Increase the learning rate", "Delete the baseline", "Pin versions, data and seeds, then run several seeds"],
      "answer": 3,
      "explain": "Before you can judge a difference, you must control the sources of change. Several seeds show the noise. Changing the method without controls only adds new variables."
    },
    {
      "q": "Why use the sample standard deviation with divisor n minus 1?",
      "options": ["It corrects for estimating the mean from the same runs", "It is always larger, so results look safer", "NumPy requires it", "It makes the mean match the paper"],
      "answer": 0,
      "explain": "The mean is estimated from the same runs, which uses up one degree of freedom. Dividing by n minus 1 gives an unbiased estimate of the spread. NumPy's default divisor is n, so you must ask for ddof=1."
    },
    {
      "q": "In the worked example, the paper's 0.10 sits about two standard deviations below your mean. What does that suggest?",
      "options": ["The paper is certainly fraudulent", "Your seeds are wrong", "A real difference, such as a data or setting mismatch, that needs investigating", "Nothing, because a single number is always precise"],
      "answer": 2,
      "explain": "A gap bigger than your own run-to-run noise is a signal, not proof of error. It tells you to look for a difference in setup. It does not tell you who is right."
    }
  ]
}
```
