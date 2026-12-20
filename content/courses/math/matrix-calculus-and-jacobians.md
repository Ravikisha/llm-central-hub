---
title: "Matrix calculus and Jacobians"
summary: "A neural layer is a function of many numbers. Its Jacobian and gradients say how the output moves, and backpropagation chains them."
---

A neural network is a long chain of functions, and training means asking how a single number at the end, the loss, changes when you nudge a weight near the start. The answer comes from calculus, but the inputs and outputs are lists of numbers and grids of weights, not single values. Matrix calculus is the bookkeeping that keeps those shapes straight. This lesson builds it up from one picture.

```mermaid
flowchart LR
  x["x: 3 numbers"] -->|"multiply by W"| y["y = Wx: 2 numbers"]
  y -->|"sum of squares"| L["L: one number"]
  L -.->|"dL/dy = 2y"| y
  y -.->|"dL/dx = W^T dL/dy"| x
```

Read the solid arrows left to right. That is the forward pass: the input goes through the layer, then into the loss. The dashed arrows point right to left. They carry the gradient, which tells each piece how much the loss would change if that piece moved. Backpropagation is nothing more than following the dashed arrows.

## Functions of many numbers

Let $f$ be a function that takes a vector with $n$ entries and returns a vector with $m$ entries. Write it as $f: \mathbb{R}^n \to \mathbb{R}^m$. Its **Jacobian** is the table of every partial derivative:

$$
J_{ij} = \frac{\partial f_i}{\partial x_j}
$$

Here $J$ is an $m$ by $n$ matrix. Row $i$ belongs to output $f_i$, and column $j$ belongs to input $x_j$. The entry $J_{ij}$ says how fast output $i$ changes when input $j$ changes and everything else is held still. A Jacobian is a matrix of local slopes, one for each pair of input and output.

When the output is a single number, $m = 1$, the Jacobian is one row. Its transpose is a column vector called the **gradient**, written $\nabla_x L$. The gradient has one entry per input, and it points in the direction in which the loss grows fastest.

## Linear layers

A linear layer computes $y = Wx + b$. Here $x$ is the input vector, $W$ is the weight matrix, $b$ is the bias vector, and $y$ is the output. The bias adds a constant, so its derivative with respect to $x$ is zero, and we can ignore it when computing gradients with respect to $x$ and $W$.

The Jacobian of $y$ with respect to $x$ is just $W$. That is special to linear maps: their slopes are the same everywhere. The loss depends on $y$, so the chain rule links the two:

$$
\frac{\partial L}{\partial x} = W^\top \frac{\partial L}{\partial y}
$$

Here $\partial L / \partial y$ is the **upstream gradient**, the signal arriving from later in the network. $W^\top$ is the transpose of $W$, which swaps its rows and columns. Multiplying by $W^\top$ carries the signal back to the input.

The gradient with respect to the weights has a neat form. Entry $W_{ij}$ affects only output $y_i$, and it multiplies input $x_j$. So its derivative is the upstream signal for output $i$ times input $j$:

$$
\frac{\partial L}{\partial W_{ij}} = \frac{\partial L}{\partial y_i} \, x_j
$$

Put all the entries together and this is an outer product. The gradient with respect to $W$ is the column $\partial L / \partial y$ times the row $x^\top$.

## The chain rule as a product of Jacobians

For a chain of functions, $z = g(y)$ and $y = f(x)$, the chain rule says the Jacobian of the whole thing is the product of the Jacobians of the parts:

$$
J_{z \leftarrow x} = J_{z \leftarrow y} \, J_{y \leftarrow x}
$$

Each Jacobian is a matrix, so the product is also a matrix, and the order matters. To find the gradient of a scalar loss, we multiply from the output backwards. Start with the gradient at the loss, then multiply by the transpose of each Jacobian on the way down. That is backpropagation. It is the chain rule applied from the output backwards, which avoids building huge Jacobians for the whole network. Each step needs only the layer's input, which the forward pass already computed, and the upstream gradient.

## The worked example

Take the weight matrix and input

$$
W = \begin{pmatrix} 1 & 0 & 2 \\ -1 & 3 & 1 \end{pmatrix}, \qquad x = \begin{pmatrix} 1 \\ 2 \\ -1 \end{pmatrix}
$$

The loss is $L = y_1^2 + y_2^2$, the sum of squares of the outputs.

1. Forward pass. $y_1 = 1 \cdot 1 + 0 \cdot 2 + 2 \cdot (-1) = -1$ and $y_2 = (-1) \cdot 1 + 3 \cdot 2 + 1 \cdot (-1) = 4$. So $y = (-1, 4)$ and $L = 1 + 16 = 17$.
2. Upstream gradient. For a sum of squares, $\partial L / \partial y_i = 2 y_i$. That gives $\partial L / \partial y = (-2, 8)$.
3. Gradient with respect to $W$. Take the outer product of $(-2, 8)$ with $x = (1, 2, -1)$. Row one is $(-2, -4, 2)$ and row two is $(8, 16, -8)$.
4. Gradient with respect to $x$. Multiply by $W^\top$. The first entry is $1 \cdot (-2) + (-1) \cdot 8 = -10$. The second is $0 \cdot (-2) + 3 \cdot 8 = 24$. The third is $2 \cdot (-2) + 1 \cdot 8 = 4$. So $\partial L / \partial x = (-10, 24, 4)$.

Check one entry by hand. Nudge $W_{11}$ from $1$ to $1.001$. Then $y_1$ rises by $0.001 \cdot x_1 = 0.001$, so $y_1$ becomes $-0.999$. The loss changes by $\partial L / \partial y_1$ times that change, which is $-2 \cdot 0.001 = -0.002$. Directly, $L$ goes from $17$ to $16.998$, a drop of $0.002$. The slope is $-2$, which matches the table.

The code below does the same calculation with numpy and then checks every entry with finite differences. A finite difference nudges one number by a tiny amount $h$ and measures the change in the loss, $(L(\theta + h) - L(\theta - h)) / 2h$. It does not use any calculus rules, so it is a good independent check.

```python
import numpy as np

# A 2 by 3 weight matrix and a 3-vector input
W = np.array([[1., 0., 2.], [-1., 3., 1.]])
x = np.array([1., 2., -1.])

def loss(W, x):
    y = W @ x
    return np.sum(y ** 2)

y = W @ x
print("y =", y)
print("L =", loss(W, x))

# Analytic gradients from the chain rule
g = 2 * y                  # dL/dy, the upstream gradient
dW = np.outer(g, x)        # dL/dW = (dL/dy) x^T
dx = W.T @ g               # dL/dx = W^T (dL/dy)
print("dL/dy =", g)
print("dL/dW =")
print(dW)
print("dL/dx =", dx)

# Finite-difference check: nudge each entry by h and watch L change
h = 1e-6
num_dW = np.zeros_like(W)
for i in range(W.shape[0]):
    for j in range(W.shape[1]):
        Wp = W.copy(); Wp[i, j] += h
        Wm = W.copy(); Wm[i, j] -= h
        num_dW[i, j] = (loss(Wp, x) - loss(Wm, x)) / (2 * h)

num_dx = np.zeros_like(x)
for j in range(x.size):
    xp = x.copy(); xp[j] += h
    xm = x.copy(); xm[j] -= h
    num_dx[j] = (loss(W, xp) - loss(W, xm)) / (2 * h)

print("finite-difference dL/dW =")
print(np.round(num_dW, 3))
print("finite-difference dL/dx =", np.round(num_dx, 3))
print("largest gap, dW:", round(float(np.max(np.abs(num_dW - dW))), 6))
print("largest gap, dx:", round(float(np.max(np.abs(num_dx - dx))), 6))
```

The printed gaps are zero to six decimal places, so the chain-rule formulas agree with the finite differences.

## Where this shows up in LLMs

Almost every layer in a transformer is a linear map followed by something nonlinear, so the two gradient formulas above run constantly during training. Attention is built from projections. For a matrix $X$ with one row per token, a query projection $Q = XW_Q$ has gradients $\partial L / \partial W_Q = X^\top (\partial L / \partial Q)$ and $\partial L / \partial X = (\partial L / \partial Q) W_Q^\top$. These are the same two rules, with the batch of tokens sitting in the rows. Frameworks such as PyTorch apply these rules automatically, which is why a model's training code rarely writes them out.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A function maps a 4-vector to a 3-vector. What shape is its Jacobian?",
      "options": ["4 by 3", "3 by 4", "3 by 3", "4 by 4"],
      "answer": 1,
      "explain": "The Jacobian has one row per output and one column per input, so it is 3 by 4. The 4 by 3 option is the transpose, which is the right shape for the backward pass but not the Jacobian itself."
    },
    {
      "q": "In the worked example, the loss is 17 and the upstream gradient is (-2, 8). What is the gradient with respect to the weight entry W_21, the entry in row 2, column 1?",
      "options": ["-2", "-1", "8", "16"],
      "answer": 2,
      "explain": "W_21 belongs to output 2 and input 1, so its gradient is dL/dy_2 times x_1, which is 8 times 1, giving 8. The -2 option is the gradient for W_11, the top-left entry, which is a different slot in the same table."
    },
    {
      "q": "Why does backpropagation multiply by W transpose, rather than W, when moving the gradient to the input?",
      "options": ["Because the gradient with respect to x has one entry per input, and the transpose maps the output-sized gradient back to input size", "Because the loss is always a sum of squares", "Because W is always symmetric", "Because the bias term needs a transpose"],
      "answer": 0,
      "explain": "W maps inputs to outputs, so the upstream gradient lives in output space. W transpose maps it back to input space, which is where dL/dx must live. Symmetry is not assumed, and the bias plays no part in this step."
    },
    {
      "q": "A layer computes y = Wx, and the gradient dL/dy is a vector with 5 entries. The input x has 3 entries. What is the shape of dL/dW?",
      "options": ["3 by 5", "5 by 3", "5 by 5", "3 by 3"],
      "answer": 1,
      "explain": "The gradient with respect to W is the outer product of dL/dy (5 entries) and x (3 entries), so it has the shape of W, which is 5 by 3. The 3 by 5 option swaps the order and would not match W."
    }
  ]
}
```
