---
title: "Deep Residual Learning (ResNet)"
summary: "He et al. (2016) added identity skip connections so deep networks learn residual corrections and train cleanly without degradation."
---

He, Zhang, Ren and Sun, "Deep Residual Learning for Image Recognition" (2016). Earlier convolutional networks improved as depth increased, but eventually stacking more plain layers made both training error and test error worse. This paper diagnosed that optimization problem and solved it with a single addition: a parameter-free skip connection around each block.

## The problem

You might expect a deeper network to match a shallower one on the training set: in theory, the extra layers could simply copy their inputs and leave the function unchanged. In practice, plain deep networks trained with standard optimizers suffer from a degradation problem. Past a certain depth, accuracy saturates and then drops sharply, even on the training data itself.

That rules out overfitting as the cause, because overfitting lowers training error while raising test error. Here the solver simply fails to find good weights, not even the trivial identity mapping across the added layers.

## The contribution

Instead of asking a stack of layers to learn a full target mapping $H(x)$ from scratch, the paper asks it to learn the residual difference $F(x) = H(x) - x$. The block then adds the original input back, outputting $y = F(x) + x$.

Adding $x$ directly costs zero extra parameters and almost zero compute. If an identity mapping happens to be close to optimal, the optimizer only needs to push the weights inside $F(x)$ toward zero, which is much easier than steering nonlinear layers to act like a clean pass-through. For very deep networks, the paper also introduces bottleneck blocks using narrow-wide projections to keep compute manageable.

## The method

Read the diagram from the top. The input $x$ splits into two paths: the left branch computes the learned residual $F(x)$ through stacked layers, and the right branch carries $x$ unchanged straight to the addition.

```mermaid
flowchart TB
    X["input x"] --> L1["weight layer and ReLU"]
    L1 --> L2["weight layer"]
    L2 --> ADD["element-wise add: F(x) + x"]
    X -->|"identity shortcut"| ADD
    ADD --> OUT["ReLU and output y"]
```

In symbols, a basic residual block computes

$$
y = F(x, \{W_i\}) + x
$$

Here $x$ is the block input, $y$ is the block output, and $F(x, \{W_i\})$ is the residual branch parameterized by weights $\{W_i\}$. When the dimensions of $x$ and $F(x)$ differ (for example when changing channel width or stride), a linear projection $W_s x$ matches their shapes.

The gradient explains why deep residual stacks train cleanly. Differentiating a single block gives

$$
\frac{\partial y}{\partial x} = I + \frac{\partial F}{\partial x}
$$

Here $I$ is the identity matrix. Because of that additive $I$, the backward signal has a direct highway to earlier layers even when the Jacobian $\frac{\partial F}{\partial x}$ is small. In a plain stack, gradients must multiply through every layer's weights, so small weights cause the signal to shrink exponentially with depth.

## The worked example

Compare a four-layer plain stack against a four-layer residual stack using tiny scalar layers with weight $w = 0.1$, representative of small weights near initialization. Start with input $x_0 = 2.0$.

In the plain stack, $x_{k+1} = w \cdot x_k$, so each layer multiplies the signal and gradient by $0.1$. In the residual stack, $x_{k+1} = x_k + w \cdot x_k = (1 + w) x_k$, so each layer multiplies by $1.1$.

| Layer $k$ | Plain $x_k$ | Residual $x_k$ | Plain $\partial x_k / \partial x_0$ | Residual $\partial x_k / \partial x_0$ |
|---|---|---|---|---|
| 0 | 2.0 | 2.0 | 1.0 | 1.0 |
| 1 | 0.2 | 2.2 | 0.1 | 1.1 |
| 2 | 0.02 | 2.42 | 0.01 | 1.21 |
| 3 | 0.002 | 2.662 | 0.001 | 1.331 |
| 4 | 0.0002 | 2.9282 | 0.0001 | 1.4641 |

Look at layer 4. The plain stack crushes the gradient down to $0.0001$, making early weights nearly blind to the loss. The residual stack keeps the gradient at $1.4641$, because expanding $(1 + w)^4 = 1 + 4w + 6w^2 + 4w^3 + w^4$ leaves a constant $1$ term unaffected by $w$.

If the residual weights are set to exact zero ($w = 0$), the plain stack outputs $0$ with gradient $0$, whereas the residual stack outputs $x_0 = 2.0$ with gradient $1.0$. For a concrete 2D vector example, if $x = [1.0, 2.0]$ and the learned residual is $F(x) = [0.2, -0.4]$, then $y = x + F(x) = [1.2, 1.6]$.

## Try it in Python

This script reproduces the four-layer comparison, the zero-weight identity check and the 2D vector block.

```python
import numpy as np

x0 = 2.0
w = 0.1
layers = 4

plain_x, res_x = x0, x0
plain_g, res_g = 1.0, 1.0
print("k  plain_x  res_x   plain_g  res_g")
print(0, plain_x, "   ", res_x, "   ", plain_g, "    ", res_g)

for k in range(1, layers + 1):
    plain_x *= w
    res_x *= (1.0 + w)
    plain_g *= w
    res_g *= (1.0 + w)
    print(k, round(plain_x, 4), round(res_x, 4), round(plain_g, 4), round(res_g, 4))

# Zero-weight identity check: w = 0
print("zero-weight plain x4:", x0 * (0.0 ** layers), "grad:", 0.0 ** layers)
print("zero-weight res x4:", x0 * (1.0 ** layers), "grad:", 1.0 ** layers)

# 2D vector residual block
x = np.array([1.0, 2.0])
Fx = np.array([0.2, -0.4])
print("vector y = x + F(x):", (x + Fx).round(3))
```

The final row prints `4 0.0002 2.9282 0.0001 1.4641`, matching the table exactly, and the vector output is `[1.2 1.6]`.

## What to reproduce

You do not need a large image dataset to see degradation and how shortcuts fix it.

1. **Build a plain stack.** Create a deep MLP or small CNN with 12 to 20 layers using standard activation functions and no skip connections, trained on a small image classification dataset.
2. **Build the matching residual stack.** Add identity skip connections around every pair of layers while keeping layer widths, optimizer, learning rate and total parameter count the same.
3. **Compare training error, not just test error.** Plot both training loss and validation accuracy over epochs. Verify that the deeper plain model trains worse than a shallower plain model, confirming degradation.
4. **Ablate zero initialization.** Initialize the final weight layer of each residual branch near zero and observe how early training starts smoothly from an identity pass-through.

## Where the paper stops

ResNet explains the empirical degradation issue and shows identity shortcuts solve it, but the original paper does not provide a complete theoretical proof of why residual loss surfaces are easier to optimize. It focuses on supervised vision tasks with convolutional layers and pairs residual blocks closely with batch normalization.

Also, adding skip connections keeps gradients from vanishing in the toy case above, yet if residual branches have weights much larger than zero, signals and gradients can still grow across dozens of layers unless normalization or careful scaling keeps the branch variance controlled.

### Where this shows up in LLMs

Every transformer block uses residual connections around both multi-head attention and the feed-forward network. Modern decoder-only models treat the residual stream as a shared communication bus where each layer reads from the stream and adds a small update back onto it.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What defines the degradation problem that motivated ResNet?",
      "options": [
        "Adding more plain layers lowers training error while raising test error",
        "Adding more plain layers eventually raises both training error and test error",
        "Skip connections double the parameter count of every block",
        "Very shallow networks cannot represent nonlinear functions"
      ],
      "answer": 1,
      "explain": "Degradation is an optimization failure where even training error gets worse with depth. Option A describes overfitting, which is a different problem."
    },
    {
      "q": "In the four-layer worked example with w = 0.1, what is the gradient ratio between the residual stack and the plain stack at layer 4?",
      "options": [
        "About 14,641 times larger in the residual stack",
        "Exactly equal in both stacks",
        "About 1.46 times larger in the plain stack",
        "Zero in the residual stack"
      ],
      "answer": 0,
      "explain": "The residual gradient is 1.4641 and the plain gradient is 0.0001, so 1.4641 / 0.0001 = 14,641. Multiplying by 0.1 four times crushes the plain gradient."
    },
    {
      "q": "If the optimal function for a residual block is the identity mapping x, what must the residual branch F(x) learn?",
      "options": [
        "F(x) = x",
        "F(x) = 1",
        "F(x) = 0",
        "F(x) = -x"
      ],
      "answer": 2,
      "explain": "Because y = F(x) + x, setting F(x) = 0 gives y = x directly. Pushing weights toward zero is easier than fitting an identity across nonlinear layers."
    }
  ]
}
```
