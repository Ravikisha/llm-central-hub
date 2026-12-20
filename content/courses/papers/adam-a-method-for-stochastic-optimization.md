---
title: "Adam: A Method for Stochastic Optimization"
summary: "Kingma and Ba (2014) combined moving averages of gradients and squared gradients with bias correction for adaptive per-parameter updates."
---

Kingma and Ba, "Adam: A Method for Stochastic Optimization" (2014). Training deep networks with plain stochastic gradient descent uses one global step size for every parameter, even when some coordinates have huge gradients and others barely move. Adam tracks each parameter's recent gradient direction and scale separately so every weight gets an adapted step.

## The problem

Mini-batch gradients are noisy and differ wildly in magnitude across parameters. A single learning rate that is small enough to stop high-curvature coordinates from exploding is often too tiny to move flat coordinates quickly. Methods that accumulate all past squared gradients solve the scale mismatch, but their learning rates decay monotonically and can stall late in training.

What optimization needs is a per-parameter rule that adapts smoothly to recent gradient history, remembers consistent directions across noisy batches, and stays well behaved during the very first steps.

## The contribution

Adam (Adaptive Moment Estimation) keeps two exponential moving averages for every parameter: a first moment estimate $m_t$ tracking the mean gradient (momentum), and a second raw moment estimate $v_t$ tracking the uncentered variance (squared gradient magnitude).

Because both averages start at zero, their early values are biased toward zero. Adam adds explicit bias-correction denominators so the first few steps are properly scaled. The paper recommends default hyperparameters $\alpha = 0.001$, $\beta_1 = 0.9$, $\beta_2 = 0.999$ and $\epsilon = 10^{-8}$, and notes that the effective step is roughly invariant to multiplying all gradients by a constant factor.

## The method

Follow the diagram from top to bottom for one step $t$ on a parameter $\theta$. The new gradient splits into two moving averages, each is bias-corrected, and their ratio scales the parameter update.

```mermaid
flowchart TB
    G["gradient g_t"] --> M["first moment m_t (decay beta_1)"]
    G --> V["second moment v_t (decay beta_2)"]
    M --> MH["bias-corrected m_hat = m_t / (1 - beta_1^t)"]
    V --> VH["bias-corrected v_hat = v_t / (1 - beta_2^t)"]
    MH --> UPD["step = alpha * m_hat / (sqrt(v_hat) + eps)"]
    VH --> UPD
    UPD --> TH["theta_t = theta_(t-1) - step"]
```

Initializing $m_0 = 0$ and $v_0 = 0$, the updates at step $t = 1, 2, \dots$ are

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$

$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}
$$

$$
\theta_t = \theta_{t-1} - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

Here $g_t$ is the gradient at step $t$, $\beta_1$ and $\beta_2$ are exponential decay rates between $0$ and $1$, $\alpha$ is the learning rate, $\epsilon$ is a tiny constant preventing division by zero, and all vector operations ($g_t^2$, square root, division) run element by element.

The ratio $\hat{m}_t / \sqrt{\hat{v}_t}$ acts like a signal-to-noise check. When gradients point consistently in one direction, $\hat{m}_t$ is close in magnitude to $\sqrt{\hat{v}_t}$ and the step approaches $\pm \alpha$. When gradients oscillate around zero, $\hat{m}_t$ cancels out while $\hat{v}_t$ stays large, automatically shrinking the step.

## The worked example

Trace two steps on a single scalar parameter starting at $\theta_0 = 0.0$ with constant gradient $g_1 = g_2 = 2.0$. Use clean hyperparameters $\alpha = 0.1$, $\beta_1 = 0.9$, $\beta_2 = 0.99$ and $\epsilon = 10^{-8}$.

| Step $t$ | $m_t$ | $v_t$ | $\hat{m}_t$ | $\hat{v}_t$ | Update | $\theta_t$ |
|---|---|---|---|---|---|---|
| 1 | 0.20 | 0.0400 | 2.0 | 4.0 | 0.100 | -0.100 |
| 2 | 0.38 | 0.0796 | 2.0 | 4.0 | 0.100 | -0.200 |

At step 1, $m_1 = 0.9(0) + 0.1(2) = 0.2$ and $v_1 = 0.99(0) + 0.01(4) = 0.04$. Dividing by $1 - 0.9 = 0.1$ and $1 - 0.99 = 0.01$ recovers $\hat{m}_1 = 2.0$ and $\hat{v}_1 = 4.0$. The step is $0.1 \times 2.0 / (2.0 + 10^{-8}) \approx 0.100$.

At step 2, $m_2 = 0.9(0.2) + 0.1(2) = 0.38$ and $v_2 = 0.99(0.04) + 0.01(4) = 0.0796$. Dividing by $1 - 0.9^2 = 0.19$ and $1 - 0.99^2 = 0.0199$ again recovers $\hat{m}_2 = 2.0$ and $\hat{v}_2 = 4.0$, giving $\theta_2 = -0.200$.

Now test two key properties at step 1:

- **Scale invariance.** Multiply the gradient by 10 to $g_1 = 20.0$. Then $\hat{m}_1 = 20.0$ and $\sqrt{\hat{v}_1} = 20.0$, so the step stays $0.100$.
- **Why bias correction matters.** Switch $\beta_2$ to the paper's default $0.999$ with $g_1 = 2.0$. Then $m_1 = 0.2$ and $v_1 = 0.004$. Without bias correction, the ratio $m_1 / \sqrt{v_1} = 0.2 / \sqrt{0.004} = \sqrt{10} \approx 3.162$, more than three times too large. With bias correction, $\hat{m}_1 / \sqrt{\hat{v}_1} = 2.0 / 2.0 = 1.000$.

## Try it in Python

This script reproduces the two-step table, checks scale invariance and compares the step-1 ratio with and without bias correction.

```python
import numpy as np

def adam_step(theta, m, v, g, t, alpha=0.1, b1=0.9, b2=0.99, eps=1e-8):
    m = b1 * m + (1.0 - b1) * g
    v = b2 * v + (1.0 - b2) * (g ** 2)
    m_hat = m / (1.0 - b1 ** t)
    v_hat = v / (1.0 - b2 ** t)
    step = alpha * m_hat / (np.sqrt(v_hat) + eps)
    return theta - step, m, v, m_hat, v_hat, step

theta, m, v = 0.0, 0.0, 0.0
for t, g in [(1, 2.0), (2, 2.0)]:
    theta, m, v, mh, vh, step = adam_step(theta, m, v, g, t)
    print(f"t={t} m={m:.2f} v={v:.4f} m_hat={mh:.1f} v_hat={vh:.1f} step={step:.3f} theta={theta:.3f}")

# Scale invariance: 10x gradient gives the same step
_, _, _, _, _, step_10x = adam_step(0.0, 0.0, 0.0, 20.0, 1)
print("step with g=20.0:", round(float(step_10x), 3))

# Bias correction check with paper default b2 = 0.999
b1, b2, g = 0.9, 0.999, 2.0
m1, v1 = (1.0 - b1) * g, (1.0 - b2) * (g ** 2)
print("uncorrected ratio m1/sqrt(v1):", round(float(m1 / np.sqrt(v1)), 3))
print("corrected ratio m_hat1/sqrt(v_hat1):", round(float((m1 / (1 - b1)) / np.sqrt(v1 / (1 - b2))), 3))
```

Running it confirms the exact values from the table, `step with g=20.0: 0.1`, uncorrected ratio `3.162`, and corrected ratio `1.0`.

## What to reproduce

To see Adam in action beyond a single scalar, move to a small ill-conditioned problem before trying a neural network.

1. **Implement Adam from scratch.** Code the five equations directly in NumPy with no optimizer library.
2. **Test on a 2D elongated quadratic.** Compare Adam against plain SGD starting from the same point. Record both the path and the loss at each step.
3. **Toggle bias correction.** Run the same starting point with and without the $(1 - \beta^t)$ denominators and inspect the first 10 steps.
4. **Move to a tiny classifier.** Train a small MLP on synthetic or handwritten-digit data, logging loss curves across several learning rates.

## Where the paper stops

Adam adds memory overhead: storing $m_t$ and $v_t$ triples the optimizer memory compared with bare SGD (two extra floats per parameter). The original convergence proof also contained a subtle flaw noted in later work, showing that Adam can fail to converge on certain carefully constructed convex problems when $v_t$ shrinks too fast.

In addition, Adam treats weight decay by adding it directly into the gradient. Later research showed that coupling weight decay with adaptive scaling weakens regularization, which led to AdamW decoupling weight decay from the adaptive update.

### Where this shows up in LLMs

Large language models are trained almost universally with AdamW, a direct descendant of this algorithm. The memory needed to hold Adam's $m_t$ and $v_t$ states for every parameter is one of the main reasons pretraining and full fine-tuning consume far more GPU memory than storing the model weights alone.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What do the two moving averages m_t and v_t estimate in Adam?",
      "options": [
        "The model weights and the learning rate",
        "The first moment (mean) of gradients and the second raw moment (squared gradients)",
        "The training loss and the validation loss",
        "The minimum and maximum parameter values"
      ],
      "answer": 1,
      "explain": "m_t tracks the exponentially weighted average of gradients, and v_t tracks the exponentially weighted average of squared gradients."
    },
    {
      "q": "Why does Adam divide m_t and v_t by (1 - beta_1^t) and (1 - beta_2^t)?",
      "options": [
        "Because m_0 and v_0 start at zero, so early moving averages are biased toward zero",
        "To force the learning rate to reach zero after 100 steps",
        "To keep gradients strictly positive",
        "To make every parameter share the exact same update"
      ],
      "answer": 0,
      "explain": "Starting at zero pulls early averages toward zero, especially when beta_2 is 0.999. Bias correction removes that initialization bias."
    },
    {
      "q": "In the worked example with beta_1 = 0.9, beta_2 = 0.999 and g_1 = 2.0, what happens if you skip bias correction on step 1?",
      "options": [
        "The update becomes exactly zero",
        "The ratio drops to 0.316",
        "The ratio jumps to about 3.162 instead of 1.000",
        "Nothing changes at step 1"
      ],
      "answer": 2,
      "explain": "m_1 / sqrt(v_1) = 0.2 / sqrt(0.004) = sqrt(10), roughly 3.162. With bias correction, m_hat_1 / sqrt(v_hat_1) = 2.0 / 2.0 = 1.000."
    },
    {
      "q": "How much optimizer state does Adam store per parameter beyond the parameter itself?",
      "options": [
        "Zero extra values",
        "One extra value",
        "Four extra values",
        "Two extra values (m and v)"
      ],
      "answer": 3,
      "explain": "Adam keeps both the first moment m and the second moment v for every parameter, which is a major memory cost in large models."
    }
  ]
}
```
