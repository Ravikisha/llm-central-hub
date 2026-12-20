---
title: "Project: build a LoRA adapter from scratch"
summary: "Implement a low-rank adapter on a frozen numpy linear layer, check the parameter savings and zero-init property, and train it on a regression task."
---

Full fine-tuning updates every weight in a pretrained model, which means storing gradients and optimizer states for billions of parameters. Yet the task-specific adjustment needed for many downstream problems has low intrinsic rank. Low-Rank Adaptation (LoRA) keeps the pretrained matrix frozen and adds a trainable product of two thin matrices, cutting the trainable parameter count sharply while adding zero inference latency once merged.

In this project you implement a LoRA-wrapped linear layer in numpy, verify its output, merged weight matrix, and gradients against hand-computed values, and train it on a synthetic regression task.

## What you will build

A LoRA adapter module in one Python script. It implements `lora_forward`, `lora_loss_and_grads`, `merge_weights`, and `train_lora`. The tests check parameter savings, the zero-initialisation property (step zero matches the frozen base layer exactly), analytical gradients against central finite differences, frozen-weight immutability, merged-weight equivalence, and convergence on a rank-2 regression task.

In modern LLMs, LoRA adapters are typically attached to attention query, key, value, and output projections (and often MLP projections). One pretrained base model sits in memory while many small adapter files swap in for different tasks, languages, or customers.

## The design

The base layer $W_0$ runs unchanged on the input. Alongside it, a narrow bottleneck compresses the input to rank $r$ via $A$, expands it back via $B$, multiplies by the fixed scale factor $\alpha / r$, and adds the result to the base output.

```mermaid
flowchart LR
    X["input X (N x d_in)"] --> W0["frozen base W_0 (d_in x d_out)"]
    X --> A["trainable A (d_in x r)"]
    A --> H["rank-r bottleneck H (N x r)"]
    H --> B["trainable B (r x d_out), init 0"]
    B --> SC["scale by alpha / r"]
    W0 --> ADD["sum + b_0"]
    SC --> ADD
    ADD --> Y["output Y_hat (N x d_out)"]
```

Initialising $B$ to zero while drawing $A$ from a small random distribution solves two problems at once. At step zero the adapter adds exactly zero, so training starts from the intact pretrained model. At the same time, $A$ is already non-zero, so the gradient with respect to $B$ is non-zero right away and symmetry breaks cleanly on the first step.

## Step by step

1. **Compute the forward pass.** Using row-vector batches $X$ of shape $(N, d_{\text{in}})$, frozen weight $W_0$ of shape $(d_{\text{in}}, d_{\text{out}})$, frozen bias $b_0$ of shape $(d_{\text{out}},)$, and adapter factors $A$ of shape $(d_{\text{in}}, r)$ and $B$ of shape $(r, d_{\text{out}})$:
   $$\hat{Y} = X W_0 + \frac{\alpha}{r}\, (X A) B + b_0$$
   Here $r$ is the adapter rank, $\alpha$ is the scaling hyperparameter, and $s = \alpha / r$ is the fixed scale factor.
2. **Count trainable parameters.** The frozen matrix holds $d_{\text{in}} d_{\text{out}}$ numbers, while LoRA trains only $r (d_{\text{in}} + d_{\text{out}})$. For a $1024 \times 1024$ layer at rank $r = 8$, that drops from 1,048,576 parameters to 16,384, just 1.5625% of the layer.
3. **Compute MSE loss and gradients.** Using mean squared error averaged across all $N \cdot d_{\text{out}}$ output entries:
   $$\mathcal{L} = \frac{1}{N d_{\text{out}}} \sum_{i=1}^{N}\sum_{j=1}^{d_{\text{out}}} (\hat{Y}_{ij} - Y_{ij})^2$$
   Let $G = \frac{2}{N d_{\text{out}}}(\hat{Y} - Y)$ and $H = X A$. Holding $W_0$ and $b_0$ frozen, the adapter gradients are:
   $$\frac{\partial \mathcal{L}}{\partial B} = s\, H^\top G, \qquad \frac{\partial \mathcal{L}}{\partial A} = s\, X^\top (G B^\top)$$
4. **Notice the first step.** When $B = 0$, the gradient $\partial \mathcal{L} / \partial A$ is identically zero on step 1 while $\partial \mathcal{L} / \partial B$ updates $B$. From step 2 onward, both factors train together.
5. **Merge for inference.** After training, fold the low-rank update straight into the base matrix:
   $$W_{\text{merged}} = W_0 + \frac{\alpha}{r}\, A B$$
   Inference then runs one matrix multiplication with no adapter overhead.

## The worked example

Use a small $4 \times 4$ layer with rank $r = 1$ and $\alpha = 2$, so $s = \alpha / r = 2.0$ (illustrative values chosen for exact arithmetic). The frozen layer holds 16 weights while the adapter holds $1 \times (4 + 4) = 8$. Let:

- $x = [1.0,\ 0.0,\ -1.0,\ 2.0]$
- $W_0 = I_4$ (the $4 \times 4$ identity matrix) and $b_0 = [0, 0, 0, 0]$
- $A = [[1.0], [0.0], [0.0], [0.5]]$ (shape $4 \times 1$)
- $B = [[0.5,\ -0.5,\ 0.25,\ 0.0]]$ (shape $1 \times 4$)
- Target $y^* = [3.0,\ -1.0,\ 1.0,\ 2.0]$

| Step | Calculation | Result |
| --- | --- | --- |
| Base output $x W_0$ | $[1, 0, -1, 2] I_4$ | $[1.0,\ 0.0,\ -1.0,\ 2.0]$ |
| Bottleneck $h = x A$ | $1(1) + 0 + 0 + 2(0.5)$ | $[2.0]$ |
| Scaled update $s h B$ | $2.0 \times 2.0 \times [0.5, -0.5, 0.25, 0.0]$ | $[2.0,\ -2.0,\ 1.0,\ 0.0]$ |
| Full output $\hat{y}$ | $x W_0 + s h B$ | $[3.0,\ -2.0,\ 0.0,\ 2.0]$ |
| Error $e = \hat{y} - y^*$ | $[3, -2, 0, 2] - [3, -1, 1, 2]$ | $[0.0,\ -1.0,\ -1.0,\ 0.0]$ |
| MSE loss $\mathcal{L}$ | $(0 + 1 + 1 + 0) / 4$ | $0.5$ |

Now check the gradients. $G = \frac{2}{4} e = [0.0,\ -0.5,\ -0.5,\ 0.0]$, so:

- $\partial \mathcal{L} / \partial B = s h^\top G = 2.0 \times 2.0 \times [0.0, -0.5, -0.5, 0.0] = [[0.0,\ -2.0,\ -2.0,\ 0.0]]$.
- $G B^\top = (-0.5)(-0.5) + (-0.5)(0.25) = 0.25 - 0.125 = 0.125$.
- $\partial \mathcal{L} / \partial A = s x^\top (G B^\top) = 0.25 \cdot x^\top = [[0.25],\ [0.0],\ [-0.25],\ [0.5]]$.

Merging gives $W_{\text{merged}} = I_4 + 2 A B$. Multiplying $x W_{\text{merged}}$ returns $[3.0,\ -2.0,\ 0.0,\ 2.0]$, matching the unmerged forward pass exactly.

## The code

Run the block below. It verifies the worked example and central finite-difference gradients, then trains a rank-2 LoRA adapter on an $8 \times 8$ frozen linear layer whose target shift is a synthetic rank-2 matrix.

```python
import numpy as np

def lora_forward(X, W0, b0, A, B, alpha):
    r = A.shape[1]
    scale = alpha / r
    H = X @ A
    Y_hat = X @ W0 + scale * (H @ B) + b0
    return H, Y_hat

def lora_loss_and_grads(X, Y, W0, b0, A, B, alpha):
    r = A.shape[1]
    scale = alpha / r
    H, Y_hat = lora_forward(X, W0, b0, A, B, alpha)
    err = Y_hat - Y
    loss = float(np.mean(err ** 2))
    G = (2.0 / err.size) * err
    dB = scale * (H.T @ G)
    dA = scale * (X.T @ (G @ B.T))
    return loss, dA, dB

def merge_weights(W0, A, B, alpha):
    r = A.shape[1]
    return W0 + (alpha / r) * (A @ B)

def train_lora(X, Y, W0, b0, r=2, alpha=4.0, lr=0.05, steps=300, seed=0):
    rng = np.random.default_rng(seed)
    d_in, d_out = W0.shape
    A = rng.normal(0.0, 0.2, size=(d_in, r))
    B = np.zeros((r, d_out))

    mA, vA = np.zeros_like(A), np.zeros_like(A)
    mB, vB = np.zeros_like(B), np.zeros_like(B)
    b1, b2, eps = 0.9, 0.999, 1e-8

    losses = []
    first_dA_zero = False
    first_dB_nonzero = False
    for t in range(1, steps + 1):
        loss, dA, dB = lora_loss_and_grads(X, Y, W0, b0, A, B, alpha)
        losses.append(loss)
        if t == 1:
            first_dA_zero = bool(np.allclose(dA, 0.0))
            first_dB_nonzero = bool(np.linalg.norm(dB) > 0.0)

        mA = b1 * mA + (1.0 - b1) * dA
        vA = b2 * vA + (1.0 - b2) * (dA ** 2)
        mB = b1 * mB + (1.0 - b1) * dB
        vB = b2 * vB + (1.0 - b2) * (dB ** 2)
        A = A - lr * (mA / (1.0 - b1 ** t)) / (np.sqrt(vA / (1.0 - b2 ** t)) + eps)
        B = B - lr * (mB / (1.0 - b1 ** t)) / (np.sqrt(vB / (1.0 - b2 ** t)) + eps)

    return A, B, losses, first_dA_zero, first_dB_nonzero

# 1. Worked example check
x_ex = np.array([[1.0, 0.0, -1.0, 2.0]])
W0_ex = np.eye(4)
b0_ex = np.zeros(4)
A_ex = np.array([[1.0], [0.0], [0.0], [0.5]])
B_ex = np.array([[0.5, -0.5, 0.25, 0.0]])
y_ex = np.array([[3.0, -1.0, 1.0, 2.0]])

h_ex, yhat_ex = lora_forward(x_ex, W0_ex, b0_ex, A_ex, B_ex, alpha=2.0)
loss_ex, dA_ex, dB_ex = lora_loss_and_grads(x_ex, y_ex, W0_ex, b0_ex, A_ex, B_ex, alpha=2.0)
W_merged_ex = merge_weights(W0_ex, A_ex, B_ex, alpha=2.0)

print("worked h:", h_ex[0].round(3))
print("worked y_hat:", yhat_ex[0].round(3))
print("worked loss:", round(loss_ex, 3))
print("worked dB:", dB_ex[0].round(3))
print("worked dA:", dA_ex[:, 0].round(3))

# Finite-difference check on A[0, 0] and B[0, 1]
delta = 1e-5
Ap, Am = A_ex.copy(), A_ex.copy()
Ap[0, 0] += delta
Am[0, 0] -= delta
num_dA00 = (
    lora_loss_and_grads(x_ex, y_ex, W0_ex, b0_ex, Ap, B_ex, 2.0)[0]
    - lora_loss_and_grads(x_ex, y_ex, W0_ex, b0_ex, Am, B_ex, 2.0)[0]
) / (2 * delta)
Bp, Bm = B_ex.copy(), B_ex.copy()
Bp[0, 1] += delta
Bm[0, 1] -= delta
num_dB01 = (
    lora_loss_and_grads(x_ex, y_ex, W0_ex, b0_ex, A_ex, Bp, 2.0)[0]
    - lora_loss_and_grads(x_ex, y_ex, W0_ex, b0_ex, A_ex, Bm, 2.0)[0]
) / (2 * delta)
print("num grads dA[0,0], dB[0,1]:", round(num_dA00, 3), round(num_dB01, 3))

# 2. Training regression test: 8x8 base layer with rank-2 task shift
rng = np.random.default_rng(0)
d_in, d_out, r = 8, 8, 2
W0 = rng.normal(0.0, 0.5, size=(d_in, d_out))
b0 = rng.normal(0.0, 0.1, size=d_out)
W0_orig, b0_orig = W0.copy(), b0.copy()

delta_true = rng.normal(0.0, 0.5, size=(d_in, 2)) @ rng.normal(0.0, 0.5, size=(2, d_out))
X = rng.normal(size=(120, d_in))
Y = X @ (W0 + delta_true) + b0

# Zero-init property check
_, y_init = lora_forward(X, W0, b0, rng.normal(0.0, 0.2, size=(d_in, r)), np.zeros((r, d_out)), alpha=4.0)
assert np.allclose(y_init, X @ W0 + b0)

A, B, hist, dA_zero, dB_nonzero = train_lora(X, Y, W0, b0, r=r, alpha=4.0, lr=0.05, steps=300, seed=0)
W_merged = merge_weights(W0, A, B, alpha=4.0)
_, y_final = lora_forward(X, W0, b0, A, B, alpha=4.0)
base_params = d_in * d_out
lora_params = r * (d_in + d_out)
print("params base vs lora:", base_params, "vs", lora_params)
print("loss init vs final: ", round(hist[0], 4), "vs", round(hist[-1], 6))

# Tests
assert np.allclose(h_ex, [[2.0]])
assert np.allclose(yhat_ex, [[3.0, -2.0, 0.0, 2.0]])
assert np.allclose(x_ex @ W_merged_ex, yhat_ex)
assert abs(loss_ex - 0.5) < 1e-12
assert np.allclose(dB_ex, [[0.0, -2.0, -2.0, 0.0]])
assert np.allclose(dA_ex, [[0.25], [0.0], [-0.25], [0.5]])
assert abs(float(dA_ex[0, 0]) - num_dA00) < 1e-5
assert abs(float(dB_ex[0, 1]) - num_dB01) < 1e-5

assert lora_params < base_params
assert dA_zero and dB_nonzero
assert np.array_equal(W0, W0_orig) and np.array_equal(b0, b0_orig)
assert np.allclose(y_final, X @ W_merged + b0)
assert hist[-1] < 0.05 * hist[0]
print("all tests passed")
```

For a $1024 \times 1024$ matrix, training rank 8 updates only 16,384 weights instead of 1,048,576, yet calling `merge_weights` leaves a single $1024 \times 1024$ matrix at serving time.

## Extend it

1. Train rank-1, rank-2, and rank-4 adapters on a full-rank target shift and print final loss alongside trainable parameter count to plot the expressivity curve.
2. Add a small weight-decay penalty to `A` and `B` inside `lora_loss_and_grads` and compare generalisation on a held-out test split with noisy targets.
3. Implement `swap_adapter` to keep one frozen base layer $W_0$ and serve predictions for two separate regression tasks by passing different `(A, B)` pairs.

## Where this shows up in LLMs

Low-rank adapters let teams fine-tune large pretrained models for many downstream tasks while keeping one frozen base copy in memory and storing only small adapter weights per task. Merging the low-rank update back into the base matrix removes extra latency during inference.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does LoRA initialise B to zeros while initialising A randomly?",
      "options": [
        "So the adapter contributes zero at step 0 while keeping dL/dB non-zero to start learning",
        "Because numpy cannot multiply two random matrices",
        "So the base matrix W_0 gets overwritten on step 1",
        "To force the rank r to equal 1"
      ],
      "answer": 0,
      "explain": "Setting B to zero guarantees the initial output matches the pretrained base layer exactly. Keeping A non-zero ensures the gradient with respect to B is non-zero on step 1; if both started at zero, gradients would stay zero forever."
    },
    {
      "q": "In the worked example with x = [1, 0, -1, 2], W_0 = I_4, alpha = 2, and r = 1, what is the full output y_hat?",
      "options": [
        "[1.0, 0.0, -1.0, 2.0]",
        "[2.0, -1.0, -0.5, 2.0]",
        "[3.0, -2.0, 0.0, 2.0]",
        "[3.0, -1.0, 1.0, 2.0]"
      ],
      "answer": 2,
      "explain": "The bottleneck h = x A equals 2.0, and scaling by alpha / r = 2.0 gives an adapter update of 4.0 * B = [2.0, -2.0, 1.0, 0.0]. Adding that to the base output [1.0, 0.0, -1.0, 2.0] yields [3.0, -2.0, 0.0, 2.0]."
    },
    {
      "q": "How many trainable parameters does a rank-8 LoRA adapter add to a 1024 x 1024 linear layer?",
      "options": [
        "8,192",
        "16,384",
        "65,536",
        "1,048,576"
      ],
      "answer": 1,
      "explain": "The two factors A (1024 x 8) and B (8 x 1024) hold r * (d_in + d_out) = 8 * 2048 = 16,384 parameters, which is 1.5625% of the 1,048,576 base weights."
    },
    {
      "q": "Why can a trained LoRA adapter run with zero extra matrix multiplications at inference time?",
      "options": [
        "Because B is set back to zero before serving",
        "Because the optimizer drops the base matrix W_0",
        "Because attention ignores linear layers during inference",
        "Because W_0 and (alpha / r) * A B can be summed into a single merged weight matrix"
      ],
      "answer": 3,
      "explain": "Since both the base layer and the adapter are linear, distributivity lets you compute W_merged = W_0 + (alpha / r) * (A @ B) once after training and serve a single matrix multiply."
    }
  ]
}
```
