---
title: "Backpropagation"
summary: "Backpropagation computes how much every weight in a network should change, by applying the chain rule backwards from the loss to each weight."
---

A network makes a prediction, and the prediction is wrong by some amount. The **loss** is one number that measures how wrong. To improve, we need to know, for every weight in the network, whether increasing it makes the loss go up or down, and by how much. That is a gradient for each weight, and there may be millions of them. **Backpropagation** is the method that computes all of them in one backward sweep through the network.

Start with the picture. The graph shows every calculation the network makes, with the loss at the far right. The backward pass walks this graph from right to left.

```mermaid
flowchart LR
  x["Input x"] --> z1["z1 = W1 x + b1"]
  W1["W1, b1"] --> z1
  z1 --> h["h = sigmoid(z1)"]
  h --> z2["z2 = W2 h + b2"]
  W2["W2, b2"] --> z2
  z2 --> a2["a2 = sigmoid(z2)"]
  a2 --> L["L = 0.5 (a2 - y)^2"]
  y["Target y"] --> L
```

Each box is one operation. Gradients flow back along the arrows, and at every box they are multiplied by that box's local slope. The network you see here is the 2-2-1 network from the feedforward lesson, with the same weights, so the numbers will match.

## The chain rule

The idea needs one rule from calculus. If a quantity $L$ depends on $z$, and $z$ depends on $w$, then the effect of $w$ on $L$ is the product of the two effects:

$$
\frac{\partial L}{\partial w} = \frac{\partial L}{\partial z}\,\frac{\partial z}{\partial w}
$$

Here $\partial L / \partial w$ is the **gradient** of the loss with respect to the weight $w$, which says how much $L$ changes for a tiny change in $w$. The left side is what we want. The right side is a product of two local slopes, each easy to compute on its own. Backpropagation applies this rule to every box in the graph, starting at the loss and moving left.

For the loss we use $L = \tfrac{1}{2}(a_2 - y)^2$, where $a_2$ is the network output and $y$ is the target. The sigmoid has a convenient slope: if $a = \sigma(z)$, then $\sigma'(z) = a(1 - a)$. You only need the output $a$ to get the slope, not $z$ again.

## The worked example

Use the same numbers as the feedforward lesson, with target $y = 1$. Inputs $x = (1.0, 0.5)$, hidden weights $\mathbf{W}_1 = \begin{pmatrix} 0.1 & 0.4 \\ -0.2 & 0.3 \end{pmatrix}$ with $\mathbf{b}_1 = (0.0, 0.1)$, and output weights $\mathbf{W}_2 = (0.5, -0.6)$ with $b_2 = 0.2$.

First the forward pass, which the backward pass needs to reuse. The hidden values are $h = (0.574443,\ 0.512497)$, the pre-activation output is $z_2 = 0.179723$, and the output is $a_2 = 0.544810$. The loss is $L = \tfrac{1}{2}(0.544810 - 1)^2 = 0.103599$.

Now go backwards, one box at a time.

| Step | Local slope or rule | Value |
|---|---|---|
| Loss to output | $\partial L / \partial a_2 = a_2 - y$ | $-0.455190$ |
| Output sigmoid | $\partial a_2 / \partial z_2 = a_2(1 - a_2)$ | $0.247992$ |
| Output pre-activation | $\delta_2 = \partial L / \partial z_2$ (product of the two above) | $-0.112883$ |
| Output weights | $\partial L / \partial W_2 = \delta_2 \cdot h$ | $(-0.064845,\ -0.057852)$ |
| Output bias | $\partial L / \partial b_2 = \delta_2$ | $-0.112883$ |
| Back into hidden | $\partial L / \partial h = W_2^\top \delta_2$ | $(-0.056442,\ 0.067730)$ |
| Hidden sigmoid | $h(1 - h)$ | $(0.244458,\ 0.249844)$ |
| Hidden pre-activation | $\delta_1 = \partial L / \partial h \cdot h(1-h)$ | $(-0.013798,\ 0.016922)$ |
| Hidden weights | $\partial L / \partial \mathbf{W}_1 = \delta_1 \, x^\top$ | $\begin{pmatrix} -0.013798 & -0.006899 \\ 0.016922 & 0.008461 \end{pmatrix}$ |
| Hidden bias | $\partial L / \partial \mathbf{b}_1 = \delta_1$ | $(-0.013798,\ 0.016922)$ |

Read the table as a relay. Each row reuses the $\delta$ from the row above, and the $h$ and $x$ values from the forward pass. The output weight $W_2$ is needed to push the error back into the hidden layer, which is why the backward pass runs in reverse.

The signs tell a story. The gradient on $b_2$ is negative, so raising the output bias would lower the loss. The network predicts 0.545 and the target is 1, so it should go up. A gradient descent step subtracts a small multiple of each gradient, which moves every weight in the direction that reduces the loss.

## Checking the gradient

Hand-derived gradients are easy to get subtly wrong. A **finite-difference check** tests them. Nudge one weight up by a tiny amount $\varepsilon$, measure the loss change, nudge it down, and divide by the total change:

$$
\frac{\partial L}{\partial w} \approx \frac{L(w + \varepsilon) - L(w - \varepsilon)}{2\varepsilon}
$$

Here $\varepsilon$ is a tiny step, about $10^{-6}$. The numerical slope and the analytic gradient should agree to many decimal places. If they do not, the backward pass has a bug. For this network the code below finds that every gradient matches its finite-difference estimate to within about $10^{-11}$, which confirms the table.

## Try it

The backward pass in numpy, followed by the finite-difference check for every parameter. Press **Run**. The assertion at the end fails loudly if any gradient is wrong.

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

X = np.array([1.0, 0.5])
y = 1.0
W1 = np.array([[0.1, 0.4], [-0.2, 0.3]])
b1 = np.array([0.0, 0.1])
W2 = np.array([[0.5, -0.6]])
b2 = np.array([0.2])

def loss_with(W1, b1, W2, b2):
    h = sigmoid(W1 @ X + b1)
    a2 = sigmoid(W2 @ h + b2)
    return 0.5 * (a2[0] - y) ** 2

def backward(W1, b1, W2, b2):
    h = sigmoid(W1 @ X + b1)
    a2 = sigmoid(W2 @ h + b2)
    dz2 = (a2 - y) * a2 * (1 - a2)          # delta at the output
    dW2 = np.outer(dz2, h)
    db2 = dz2
    dh = W2.T @ dz2                          # push the error back to the hidden layer
    dz1 = dh * h * (1 - h)                   # delta at the hidden layer
    dW1 = np.outer(dz1, X)
    db1 = dz1
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

def numeric(name, eps=1e-6):
    params = {"W1": W1, "b1": b1, "W2": W2, "b2": b2}
    grad = np.zeros_like(params[name])
    it = np.nditer(params[name], flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        plus = {k: v.copy() for k, v in params.items()}
        minus = {k: v.copy() for k, v in params.items()}
        plus[name][idx] += eps
        minus[name][idx] -= eps
        grad[idx] = (loss_with(**plus) - loss_with(**minus)) / (2 * eps)
    return grad

analytic = backward(W1, b1, W2, b2)
for name in ["W1", "b1", "W2", "b2"]:
    diff = np.max(np.abs(analytic[name] - numeric(name)))
    print(name, np.round(analytic[name], 6).tolist(), "max diff:", float(f"{diff:.1e}"))
    assert diff < 1e-6, name

print("loss:", round(float(loss_with(W1, b1, W2, b2)), 6))
```

## Where this shows up in LLMs

Training a large language model is this same procedure at enormous scale. The network predicts the next token, the loss measures how surprising the true token was, and backpropagation computes a gradient for every parameter, often billions of them. Modern frameworks build the computation graph automatically, so you rarely write the backward pass by hand, but the chain rule running right to left is still what happens.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the chain rule dL/dw = (dL/dz)(dz/dw), what does the product tell you?",
      "options": ["How a tiny change in w changes L, built from local slopes", "The new value of w", "The learning rate", "The number of layers"],
      "answer": 0,
      "explain": "The product chains two local effects: how L responds to z, and how z responds to w. Multiplying them gives the total effect of w on L, which is the gradient."
    },
    {
      "q": "A sigmoid output is a = 0.8. What is its slope with respect to its input, da/dz?",
      "options": ["0.8", "0.2", "0.16", "0.64"],
      "answer": 2,
      "explain": "The sigmoid slope is a times (1 minus a), which is 0.8 times 0.2 = 0.16. Using 0.8 or 0.2 alone ignores the factor from the other side of the curve."
    },
    {
      "q": "In the worked example, the output bias gradient is negative. What does that mean for training?",
      "options": ["Lowering b2 reduces the loss", "Raising b2 reduces the loss", "The loss is zero", "The weights must be reset"],
      "answer": 1,
      "explain": "A negative gradient means the loss falls as the parameter rises. Gradient descent then moves b2 upwards. Subtracting the gradient is what moves the parameter the right way."
    },
    {
      "q": "What is the purpose of the finite-difference check?",
      "options": ["To choose the learning rate", "To speed up training", "To initialise the weights", "To compare the analytic gradient against a numerical slope and catch bugs"],
      "answer": 3,
      "explain": "The numerical slope is computed by brute force from the loss alone, so if it matches the hand-derived gradient, the backward pass is probably correct. The tempting answer about speed confuses this check with an optimisation."
    }
  ]
}
```
