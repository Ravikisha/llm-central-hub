---
title: "Normalisation and regularisation"
summary: "Normalisation keeps the numbers inside a network in a stable range, and regularisation stops the network from memorising its training data. Batch norm, layer norm, dropout and weight decay do this in different ways."
---

Deep networks have two chronic problems. The first is that the numbers flowing through the layers drift: their averages and spreads change as the weights change, so each layer is always chasing a moving target. The second is that a large network can learn its training examples by heart and then fail on new ones. **Normalisation** fixes the first problem and **regularisation** fixes the second. This lesson covers the four techniques you will meet most often.

The diagram shows the difference between the two normalisation methods. They average over different things, and that choice decides everything about how they behave.

```mermaid
flowchart LR
  M["Activations: 3 samples by 3 features"] --> BN["Batch norm: average each feature down the batch"]
  M --> LN["Layer norm: average each sample across its features"]
  BN --> BNs["One mean and variance per column"]
  LN --> LNs["One mean and variance per row"]
```

## Batch norm and layer norm

Both methods do the same arithmetic. Subtract a mean, divide by a standard deviation, then apply a learned scale $\gamma$ and shift $\beta$. The only question is which numbers form the group that gets averaged.

**Batch norm** averages each feature across the samples in the batch. Think of a column of the activation table: its mean and spread come from every example that was processed together. It works well for images and for large batches, but it depends on the batch, so it behaves differently when you train on small batches or run one example at a time.

**Layer norm** averages across the features of one sample. It looks only at a single row, so it does not care about the other examples in the batch. This is why transformers use it: language inputs have varying lengths, and a single sentence can be processed on its own.

The formula for a group of values $x_1, \dots, x_m$ is

$$
\hat{x}_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \varepsilon}}, \qquad y_i = \gamma\,\hat{x}_i + \beta
$$

where $\mu$ is the group mean, $\sigma^2$ is the group variance, $\varepsilon$ is a tiny constant (about $10^{-5}$) that prevents division by zero, and $\gamma$ and $\beta$ are learned scale and shift values. Before training, $\gamma = 1$ and $\beta = 0$.

## The worked example

Take a batch of three samples, each with three features. Rows are samples and columns are features:

$$
X = \begin{pmatrix} 1 & 2 & 3 \\ 3 & 4 & 8 \\ 5 & 9 & 6 \end{pmatrix}
$$

For **batch norm**, look at the first column, the values $1, 3, 5$. Their mean is 3 and their variance is $\frac{(1-3)^2 + (3-3)^2 + (5-3)^2}{3} = \frac{8}{3} \approx 2.667$. The first sample becomes $(1 - 3) / \sqrt{2.667} \approx -1.2247$. The same process on every column gives the batch norm table in the code below. Each column now has mean 0 and standard deviation 1.

For **layer norm**, look at the first row, the values $1, 2, 3$. Their mean is 2 and their variance is $\frac{2}{3} \approx 0.667$. So the first row becomes $(-1.2247,\ 0,\ 1.2247)$. The second row, $3, 4, 8$, has mean 5 and variance $\frac{14}{3}$, and becomes $(-0.9258,\ -0.4629,\ 1.3887)$. Each row now has mean 0 and standard deviation 1, regardless of the other rows.

Notice that the first sample's first value is $-1.2247$ under both methods. The methods agree there only by coincidence of the numbers chosen. Everywhere else they differ, because they group the numbers differently.

## Dropout

**Dropout** regularises by switching off units at random. During training, each activation is kept with probability $p$ (here 0.5) and set to zero otherwise. The survivors are scaled up by $1/p$, so the expected total stays the same:

$$
\tilde{h}_j = \frac{m_j\, h_j}{p}, \qquad m_j \sim \text{Bernoulli}(p)
$$

Here $m_j$ is a mask that is 1 for a kept unit and 0 for a dropped one, and $h_j$ is the original activation. The scaling is why the method is called "inverted" dropout: nothing special has to happen at test time, when all units are used. Because no unit can rely on any specific neighbour being present, the network learns redundant, more general features.

## Weight decay

**Weight decay** adds a penalty that grows with the size of the weights. The update step becomes $w \leftarrow w - \eta\,(\nabla L + \lambda w)$, where $\eta$ is the learning rate and $\lambda$ is the decay strength. Each step shrinks every weight slightly toward zero, which discourages the network from fitting noise with huge weights. Take $w = 2.0$, gradient $0.5$, $\eta = 0.1$ and $\lambda = 0.01$. The step is $2.0 - 0.1 \times (0.5 + 0.01 \times 2.0) = 2.0 - 0.052 = 1.948$.

## Try it

The batch norm and layer norm tables, a dropout draw, and a weight decay step. Press **Run**.

```python
import numpy as np

# A batch of 3 samples with 3 features each (rows are samples)
X = np.array([[1.0, 2.0, 3.0],
              [3.0, 4.0, 8.0],
              [5.0, 9.0, 6.0]])
eps = 1e-5

# Batch norm: statistics per feature, down the batch (axis 0)
bn = (X - X.mean(axis=0)) / np.sqrt(X.var(axis=0) + eps)

# Layer norm: statistics per sample, across its features (axis 1)
ln = (X - X.mean(axis=1, keepdims=True)) / np.sqrt(X.var(axis=1, keepdims=True) + eps)

print("batch norm:\n", np.round(bn, 4))
print("layer norm:\n", np.round(ln, 4))
print("layer norm row stds:", np.round(ln.std(axis=1), 4))

# Inverted dropout: keep each unit with probability 0.5, scale survivors by 2
rng = np.random.default_rng(0)
h = np.array([1.0, 2.0, 3.0, 4.0])
keep = 0.5
mask = rng.random(h.shape) < keep
print("dropout mask:", mask.astype(int))
print("dropout output:", h * mask / keep)

# Averaged over many draws, dropout keeps the expected mean
means = [(h * (rng.random(h.shape) < keep) / keep).mean() for _ in range(10000)]
print("mean over 10000 draws:", round(float(np.mean(means)), 2))

# Weight decay step
w, grad, lr, lam = 2.0, 0.5, 0.1, 0.01
print("weight after decayed step:", round(w - lr * (grad + lam * w), 4))
```

## Where this shows up in LLMs

Transformers apply layer norm before or after each attention and feed-forward block, which keeps the residual stream at a stable scale across dozens of layers. Dropout is common in smaller models and fine-tuning runs, and weight decay is almost universal in large-model training, usually through the AdamW optimiser.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the main difference between batch norm and layer norm?",
      "options": ["Batch norm uses a different learning rate", "Batch norm averages each feature across the batch; layer norm averages across the features of one sample", "Layer norm has no mean", "Batch norm removes weights"],
      "answer": 1,
      "explain": "Both subtract a mean and divide by a standard deviation. Batch norm groups values down a column (one feature across samples), and layer norm groups values across a row (one sample across features), so layer norm does not depend on batch size."
    },
    {
      "q": "A feature across a batch has values 2, 4 and 6. What is its batch-norm mean?",
      "options": ["0", "4", "2", "12"],
      "answer": 0,
      "explain": "The mean is 4, so the centred values are -2, 0 and 2. Batch norm subtracts the mean, so the output mean is 0. The tempting 4 is the raw mean, which batch norm removes."
    },
    {
      "q": "Why does inverted dropout multiply the kept units by 1 / p?",
      "options": ["To make the weights larger", "To keep the expected total activation the same as without dropout", "To speed up the forward pass", "To remove the bias"],
      "answer": 1,
      "explain": "If only a fraction p of units survive, the total would shrink on average. Dividing survivors by p restores the expected total, so the network needs no change at test time."
    },
    {
      "q": "With w = 2.0, gradient 0.5, learning rate 0.1 and decay 0.01, what is the weight after one step?",
      "options": ["1.9", "1.948", "2.052", "1.95"],
      "answer": 1,
      "explain": "The step is 2.0 minus 0.1 times (0.5 plus 0.01 times 2.0), which is 2.0 minus 0.052, giving 1.948. The tempting 1.95 rounds too early, and 2.052 adds the decay instead of subtracting it."
    }
  ]
}
```
