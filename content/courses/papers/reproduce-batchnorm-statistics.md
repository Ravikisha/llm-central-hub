---
title: "Reproduce BatchNorm training and inference statistics"
summary: "Trace how BatchNorm switches from live mini-batch statistics during training to exponential running averages at inference, verified in NumPy."
---

One of the most common bugs in deep learning code is forgetting to switch Batch Normalization between training mode and evaluation mode. This lesson walks through the exact statistics tracked across two consecutive mini-batches, computes the running averages by hand, and reproduces the train-versus-inference split in NumPy.

Read the diagram from left to right. During training, each mini-batch normalizes itself with its own live mean and variance while also nudging the stored running averages. At inference time, those running averages are frozen and used to normalize every incoming input independently.

```mermaid
flowchart LR
    B1["batch 1 (live stats)"] --> N1["normalize with batch 1"]
    B1 -->|"momentum m"| RM["running_mean and running_var"]
    B2["batch 2 (live stats)"] --> N2["normalize with batch 2"]
    B2 -->|"momentum m"| RM
    RM -->|"freeze at eval"| INF["inference input x_test"]
    INF --> OUT["(x_test - running_mean) / sqrt(running_var + eps)"]
```

## The update rules

In training mode, a mini-batch $B = \{x_1, \dots, x_m\}$ of size $m$ computes its own mean and biased variance:

$$
\mu_B = \frac{1}{m} \sum_{i=1}^{m} x_i, \qquad \sigma_B^2 = \frac{1}{m} \sum_{i=1}^{m} (x_i - \mu_B)^2
$$

It normalizes the batch with $\mu_B$ and $\sigma_B^2$, and simultaneously updates the running estimates using a smoothing weight (momentum) $\eta$, commonly $\eta = 0.1$:

$$
\mu_{\text{run}} \leftarrow (1 - \eta)\,\mu_{\text{run}} + \eta\,\mu_B, \qquad \sigma_{\text{run}}^2 \leftarrow (1 - \eta)\,\sigma_{\text{run}}^2 + \eta\,\sigma_B^2
$$

Here $\mu_{\text{run}}$ starts at $0.0$ and $\sigma_{\text{run}}^2$ starts at $1.0$. Notice that this convention places weight $\eta$ on the *new* batch, which matches common deep learning libraries. Note also that some frameworks apply Bessel's correction (dividing by $m - 1$ instead of $m$) when updating $\sigma_{\text{run}}^2$, while still dividing by $m$ when normalizing the batch itself. Both are checked in the script below.

In evaluation (inference) mode, the running estimates are frozen and applied to every single input:

$$
\hat{x} = \frac{x - \mu_{\text{run}}}{\sqrt{\sigma_{\text{run}}^2 + \epsilon}}
$$

## The worked example

Trace one feature over two mini-batches of size $m = 4$, using $\eta = 0.1$, $\gamma = 1.0$, $\beta = 0.0$ and $\epsilon = 0$ for clean mental math. Start with $\mu_{\text{run}} = 0.0$ and $\sigma_{\text{run}}^2 = 1.0$.

**Batch 1:** $x_1 = [6.0, 6.0, 14.0, 14.0]$.
- Mean: $\mu_1 = (6 + 6 + 14 + 14) / 4 = 10.0$.
- Deviations: $[-4, -4, 4, 4]$, squared: $[16, 16, 16, 16]$, sum $= 64$.
- Biased batch variance: $\sigma_1^2 = 64 / 4 = 16.0$, so $\sigma_1 = 4.0$.
- Training outputs: $(x_1 - 10.0) / 4.0 = [-1.0, -1.0, 1.0, 1.0]$.
- Running updates:
  - $\mu_{\text{run}} = 0.9 \cdot 0.0 + 0.1 \cdot 10.0 = 1.0$.
  - $\sigma_{\text{run}}^2 = 0.9 \cdot 1.0 + 0.1 \cdot 16.0 = 2.5$.

**Batch 2:** $x_2 = [12.0, 16.0, 24.0, 28.0]$.
- Mean: $\mu_2 = (12 + 16 + 24 + 28) / 4 = 20.0$.
- Deviations: $[-8, -4, 4, 8]$, squared: $[64, 16, 16, 64]$, sum $= 160$.
- Biased batch variance: $\sigma_2^2 = 160 / 4 = 40.0$, so $\sigma_2 = \sqrt{40} \approx 6.325$.
- Training outputs: $[-1.265, -0.632, 0.632, 1.265]$.
- Running updates:
  - $\mu_{\text{run}} = 0.9 \cdot 1.0 + 0.1 \cdot 20.0 = 2.9$.
  - $\sigma_{\text{run}}^2 = 0.9 \cdot 2.5 + 0.1 \cdot 40.0 = 2.25 + 4.0 = 6.25$ (exact square: $\sqrt{6.25} = 2.5$).

| Stage | Batch mean | Batch var (biased) | Running mean | Running var (biased) |
|---|---|---|---|---|
| Initial | - | - | 0.0 | 1.0 |
| After batch 1 | 10.0 | 16.0 | 1.0 | 2.5 |
| After batch 2 | 20.0 | 40.0 | 2.9 | 6.25 |

**Inference on a single test input** $x_{\text{test}} = 5.4$:
- **Eval mode (correct):** uses frozen $\mu_{\text{run}} = 2.9$ and $\sigma_{\text{run}} = 2.5$, giving $(5.4 - 2.9) / 2.5 = 1.0$.
- **Train mode on batch size 1 (bug):** computes batch mean $5.4$ and batch variance $0.0$, giving $(5.4 - 5.4) / \sqrt{\epsilon} = 0.0$. Every single input collapses to zero.

If your library uses unbiased variance (dividing by $m - 1 = 3$) for `running_var`, batch 1 has $64 / 3 \approx 21.333$ (running var `3.033`) and batch 2 has $160 / 3 \approx 53.333$ (running var `8.063`).

## Try it in Python

This NumPy script implements a minimal BatchNorm layer with explicit `training` mode, reproduces every number in the table, demonstrates the batch-size-1 bug, and checks Bessel's correction.

```python
import numpy as np

class SimpleBatchNorm1d:
    def __init__(self, momentum=0.1, eps=1e-5, unbiased_running_var=False):
        self.momentum = momentum
        self.eps = eps
        self.unbiased_running_var = unbiased_running_var
        self.running_mean = 0.0
        self.running_var = 1.0

    def forward(self, x, training=True):
        if training:
            mu = float(x.mean())
            var = float(((x - mu) ** 2).mean())            # biased, for normalization
            var_run = float(((x - mu) ** 2).sum() / (len(x) - 1)) if (self.unbiased_running_var and len(x) > 1) else var
            self.running_mean = (1.0 - self.momentum) * self.running_mean + self.momentum * mu
            self.running_var = (1.0 - self.momentum) * self.running_var + self.momentum * var_run
            return (x - mu) / np.sqrt(var + self.eps), mu, var
        else:
            return (x - self.running_mean) / np.sqrt(self.running_var + self.eps), self.running_mean, self.running_var

b1 = np.array([6.0, 6.0, 14.0, 14.0])
b2 = np.array([12.0, 16.0, 24.0, 28.0])
x_test = np.array([5.4])

bn = SimpleBatchNorm1d(momentum=0.1, eps=1e-5, unbiased_running_var=False)
for idx, batch in enumerate([b1, b2], start=1):
    y, mu, var = bn.forward(batch, training=True)
    print(f"batch {idx}: mu={mu:.1f}, var={var:.1f}, y={y.round(3).tolist()}")
    print(f"  running_mean={bn.running_mean:.3f}, running_var={bn.running_var:.3f}")

y_eval, _, _ = bn.forward(x_test, training=False)
print("eval mode x_test=5.4:", round(float(y_eval[0]), 3))

# Bug demo: running train mode on batch size 1
bn_bug = SimpleBatchNorm1d(momentum=0.1, eps=1e-5)
y_bug, _, _ = bn_bug.forward(x_test, training=True)
print("buggy train mode x_test=5.4:", round(float(y_bug[0]), 3))

# Bessel-corrected running_var check
bn_u = SimpleBatchNorm1d(momentum=0.1, eps=1e-5, unbiased_running_var=True)
bn_u.forward(b1, training=True)
print("unbiased running_var after batch 1:", round(bn_u.running_var, 3))
bn_u.forward(b2, training=True)
print("unbiased running_var after batch 2:", round(bn_u.running_var, 3))
```

## Checklist for a full reproduction

When integrating or auditing BatchNorm in a real training loop, check each point:

- [ ] **Mode toggle:** verify your script explicitly switches to `eval` before validation and inference, and back to `train` afterward.
- [ ] **No buffer drift in eval:** confirm that running mean and variance do not change when you pass validation data through the layer.
- [ ] **Momentum convention:** check whether your framework defines $\eta$ as the weight on the *new* batch (`(1 - eta) * run + eta * batch`) or the *old* running buffer, since libraries differ.
- [ ] **Variance estimator:** verify whether `running_var` uses biased ($1/m$) or unbiased ($1/(m - 1)$) variance, and match that convention when comparing two implementations.
- [ ] **Batch size 1 safety:** confirm eval mode works identically for a single input and for a batch containing that input alongside random other inputs.
- [ ] **Warm-up gap:** notice in our example that after just two batches, `running_mean` is only `2.9` even though the true batch means were `10.0` and `20.0`. Full training needs enough batches for running buffers to catch up.

## Where this shows up in LLMs

Tracing this train-versus-eval state split explains why language models prefer LayerNorm and RMSNorm. Because transformers normalize across features inside each token separately, they have no running buffers, no momentum hyperparameter to tune, and no risk of collapsing outputs when serving one prompt at a time.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "With initial running_mean = 0.0 and momentum = 0.1 (weighting the new batch), what is running_mean after batch 1 (mean 10.0) and batch 2 (mean 20.0)?",
      "options": [
        "15.0",
        "1.0 then 2.9",
        "10.0 then 20.0",
        "0.9 then 2.7"
      ],
      "answer": 1,
      "explain": "After batch 1: 0.9 * 0 + 0.1 * 10 = 1.0. After batch 2: 0.9 * 1.0 + 0.1 * 20 = 2.9."
    },
    {
      "q": "Using the frozen stats after batch 2 (running_mean = 2.9, running_var = 6.25), what does eval mode return for x_test = 5.4?",
      "options": [
        "0.0",
        "2.5",
        "1.0",
        "5.4"
      ],
      "answer": 2,
      "explain": "sqrt(6.25) = 2.5, so (5.4 - 2.9) / 2.5 = 2.5 / 2.5 = 1.0."
    },
    {
      "q": "What happens if you mistakenly leave BatchNorm in training mode and pass a single test example [5.4]?",
      "options": [
        "The output collapses to 0.0 because the batch mean equals the example itself",
        "It raises an error because variance is negative",
        "It uses the running mean automatically",
        "It outputs 5.4 unchanged"
      ],
      "answer": 0,
      "explain": "For a batch of size 1, mu = x and x - mu = 0, so every activation normalizes to zero (plus beta if nonzero)."
    },
    {
      "q": "Why does running_mean lag well behind 15.0 after just two batches of means 10.0 and 20.0?",
      "options": [
        "Because epsilon shrinks the mean",
        "Because running_var was initialized to 1.0",
        "Because batch 2 had higher variance",
        "Because momentum 0.1 keeps 90% of the initial zero estimate on each step"
      ],
      "answer": 3,
      "explain": "Exponential moving averages decay initial values slowly when momentum is small; after two steps, 0.9^2 = 81% of the initial 0.0 remains."
    }
  ]
}
```
