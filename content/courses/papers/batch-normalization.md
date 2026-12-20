---
title: "Batch Normalization"
summary: "Ioffe and Szegedy (2015) normalized activations across each mini-batch with learned scale and shift parameters to stabilize and speed up deep training."
---

Ioffe and Szegedy, "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift" (2015). Training deep neural networks used to require tiny learning rates and careful weight initialization because activations drifted wildly as layers updated. This paper inserted a simple normalization step inside the network itself.

## The problem

Every layer in a neural network reads the outputs of the layers before it. During training, earlier layers update their weights on every step, so the distribution of inputs reaching each deeper layer keeps shifting. The authors called this shift internal covariate shift and argued it forces optimizers to use small learning rates and slow down training.

Simply whitening every layer's full dataset activations after each step would be far too expensive, because computing covariance matrices over the whole dataset is impractical and breaks standard backpropagation if done outside the computation graph.

## The contribution

Batch Normalization (BatchNorm) makes two pragmatic simplifications. First, it normalizes each feature independently using only the mean and variance of the current mini-batch, rather than the full dataset. Second, it adds a learned scale $\gamma$ and shift $\beta$ to each feature so the layer does not lose representational power. If a feature really works best unnormalized, the optimizer can recover the original values.

At inference time, no mini-batch is required. Instead, the layer switches to fixed running estimates of the mean and variance collected during training, keeping predictions deterministic and independent of other examples in the request.

## The method

Read the diagram from the top. Notice the split between training and inference: training uses the current mini-batch statistics, while inference uses the frozen running averages collected earlier.

```mermaid
flowchart TB
    X["layer activations x"] --> MODE{"training or inference?"}
    MODE -->|"training"| BS["batch mean mu_B and var sigma_B^2"]
    MODE -->|"inference"| RS["running mean and running var"]
    BS --> NORM["normalize: (x - mu) / sqrt(var + eps)"]
    RS --> NORM
    NORM --> AFF["scale and shift: gamma * x_hat + beta"]
    AFF --> Y["output y"]
```

For a single feature over a mini-batch $B = \{x_1, \dots, x_m\}$ of size $m$:

$$
\mu_B = \frac{1}{m} \sum_{i=1}^{m} x_i, \qquad \sigma_B^2 = \frac{1}{m} \sum_{i=1}^{m} (x_i - \mu_B)^2
$$

$$
\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y_i = \gamma \hat{x}_i + \beta
$$

Here $\mu_B$ is the mini-batch mean, $\sigma_B^2$ is the mini-batch variance, $\epsilon$ is a tiny positive constant (such as $10^{-5}$) added for numerical stability against dividing by zero, $\hat{x}_i$ is the normalized activation, and $\gamma$ and $\beta$ are learned per-feature scale and shift parameters. Note that the batch variance divides by $m$ when normalizing the batch.

Because the normalization step is differentiable with respect to every $x_i$, $\gamma$ and $\beta$, gradients flow straight through the mean and variance calculations during backpropagation.

## The worked example

Trace one feature across a mini-batch of four examples: $x = [3, 9, 11, 17]$. Use $\epsilon = 0$ for clean mental arithmetic, then verify with $\epsilon = 10^{-5}$ in Python.

1. **Batch mean.** $\mu_B = (3 + 9 + 11 + 17) / 4 = 40 / 4 = 10.0$.
2. **Batch variance.** Deviations from $10.0$ are $[-7, -1, 1, 7]$. Squaring gives $[49, 1, 1, 49]$, which sum to $100$. Dividing by $m = 4$ gives $\sigma_B^2 = 25.0$, so $\sigma_B = 5.0$.
3. **Normalize.** Subtract $10.0$ and divide by $5.0$:

| Example | $x_i$ | $x_i - \mu_B$ | $\hat{x}_i$ | $y_i$ ($\gamma = 2, \beta = 3$) |
|---|---|---|---|---|
| 1 | 3.0 | -7.0 | -1.4 | 0.2 |
| 2 | 9.0 | -1.0 | -0.2 | 2.6 |
| 3 | 11.0 | 1.0 | 0.2 | 3.4 |
| 4 | 17.0 | 7.0 | 1.4 | 5.8 |

Check the normalized values: their mean is $(-1.4 - 0.2 + 0.2 + 1.4) / 4 = 0.0$, and their variance is $(1.96 + 0.04 + 0.04 + 1.96) / 4 = 1.0$.

4. **Scale and shift.** With learned parameters $\gamma = 2.0$ and $\beta = 3.0$, the outputs $y = 2.0 \hat{x} + 3.0$ are $[0.2, 2.6, 3.4, 5.8]$. Their mean is $3.0 = \beta$ and their variance is $4.0 = \gamma^2$.
5. **Identity recovery.** If the network sets $\gamma = \sigma_B = 5.0$ and $\beta = \mu_B = 10.0$, then $y = 5.0 \hat{x} + 10.0 = [3.0, 9.0, 11.0, 17.0]$, recovering the input exactly.

## Try it in Python

This script reproduces every number in the table using $\epsilon = 10^{-5}$ and checks the identity recovery.

```python
import numpy as np

x = np.array([3.0, 9.0, 11.0, 17.0])
eps = 1e-5

mu = x.mean()
var = ((x - mu) ** 2).mean()          # divide by m, not m - 1
x_hat = (x - mu) / np.sqrt(var + eps)

print("batch mean:", round(float(mu), 3))
print("batch var:", round(float(var), 3))
print("x_hat:", x_hat.round(3))
print("x_hat mean:", round(float(x_hat.mean()), 3))
print("x_hat var:", round(float(x_hat.var()), 3))

gamma, beta = 2.0, 3.0
y = gamma * x_hat + beta
print("y (gamma=2, beta=3):", y.round(3))
print("y mean:", round(float(y.mean()), 3), "y var:", round(float(y.var()), 3))

# Identity recovery
y_id = np.sqrt(var + eps) * x_hat + mu
print("identity recovery:", y_id.round(3))
```

Adding $\epsilon = 10^{-5}$ changes $\sqrt{25 + \epsilon}$ only in the sixth decimal place, so every printed value matches the table to three decimals.

## What to reproduce

To see why BatchNorm matters in practice, test it on a small deep network with deliberately aggressive learning rates.

1. **Build a baseline.** Train a 6-layer MLP with ReLU activations on a small classification task, without normalization. Sweep learning rates to find where training slows down or diverges.
2. **Add BatchNorm.** Insert a BatchNorm layer before each activation and re-run the same learning-rate sweep. Compare how fast training loss falls.
3. **Check train versus eval mode.** Evaluate the trained model one example at a time with running statistics enabled, then mistakenly run it in training mode on a batch of size 1 to see outputs collapse.
4. **Test small batches.** Lower the mini-batch size to 2 or 4 and watch how noisy batch statistics affect validation loss.

## Where the paper stops

BatchNorm depends directly on batch size. When batches are tiny (for example during large-model memory constraints), batch means and variances become noisy and hurt training. It also behaves differently between training and inference, which is a common source of subtle bugs when someone forgets to switch modes.

Later research also questioned the paper's original explanation: smoothing of the optimization objective may explain much of BatchNorm's speed-up, rather than reducing internal covariate shift alone.

### Where this shows up in LLMs

Transformers do not use BatchNorm. Variable sequence lengths, small micro-batches and autoregressive decoding make cross-batch statistics awkward. Instead, transformers normalize across the feature dimension of each single token independently using LayerNorm or RMSNorm, which behaves identically in training and inference and works for batch size 1.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does Batch Normalization add learned parameters gamma and beta after normalizing to zero mean and unit variance?",
      "options": [
        "So the layer can recover any needed scale and shift, including the identity mapping",
        "To eliminate the need for backpropagation",
        "To store the running mean and variance",
        "To guarantee every output stays between 0 and 1"
      ],
      "answer": 0,
      "explain": "Forcing activations strictly to zero mean and unit variance could hurt what the layer represents. Learned gamma and beta let training undo the normalization if needed."
    },
    {
      "q": "In the worked example with x = [3, 9, 11, 17], gamma = 2 and beta = 3, what are the mean and variance of the output y?",
      "options": [
        "Mean 0.0 and variance 1.0",
        "Mean 10.0 and variance 25.0",
        "Mean 2.0 and variance 9.0",
        "Mean 3.0 and variance 4.0"
      ],
      "answer": 3,
      "explain": "After normalizing x_hat to mean 0 and variance 1, multiplying by gamma = 2 multiplies variance by gamma^2 = 4, and adding beta = 3 shifts the mean to 3."
    },
    {
      "q": "What statistics does Batch Normalization use during inference?",
      "options": [
        "Only the mean and variance of the single test example",
        "Fixed running mean and variance estimates collected during training",
        "Freshly randomized mean and variance",
        "Zero mean and zero variance"
      ],
      "answer": 1,
      "explain": "Using running statistics keeps inference deterministic and independent of other inputs in the batch."
    },
    {
      "q": "Why do modern LLMs prefer LayerNorm or RMSNorm over BatchNorm?",
      "options": [
        "BatchNorm has too many extra parameters per token",
        "LayerNorm cannot be differentiated",
        "LayerNorm and RMSNorm normalize each token independently, avoiding batch-size dependence and train-eval mismatch",
        "BatchNorm cannot be applied to linear layers"
      ],
      "answer": 2,
      "explain": "Sequence lengths vary and decoding often runs with tiny batches, so normalizing across features within each token avoids cross-example dependence."
    }
  ]
}
```
