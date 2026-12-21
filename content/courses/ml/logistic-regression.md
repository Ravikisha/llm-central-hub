---
title: "Logistic regression and classification"
summary: "Classification predicts a probability with a sigmoid curve, and the decision boundary is where that probability crosses one half."
---

Sometimes the answer is a category rather than a number: spam or not, approve or decline, cat or dog. A straight line can still do the work, as long as you turn its output into a probability. **Logistic regression** does exactly that.

## Move the boundary

Drag either black handle. The line between them is the **decision boundary**. Orange dots are class 1 and blue dots are class 0. The background shading is the model's probability of class 1: strong orange means confident class 1, strong blue means confident class 0, and the faint middle is close to 0.5. The counter in the corner shows how many dots are on the wrong side.

```p5
// @title Move the boundary
// @height 340
// @caption Drag either black handle to rotate and move the boundary. Shading shows the sigmoid probability of class 1 (orange).
function sketch(p, size) {
  var pts = [[2, 5, 1], [3, 8, 1], [4, 6, 1], [2, 7, 1], [5, 8, 1],
             [6, 3, 0], [7, 2, 0], [8, 4, 0], [5, 2, 0], [8, 7, 0]];
  var P = { x: 1, y: 3 }, Q = { x: 9, y: 6 }, drag = null;
  function S() { return (Math.min(p.width, p.height) - 60) / 10; }
  function ox() { return (p.width - 10 * S()) / 2; }
  function X(x) { return ox() + x * S(); }
  function Y(y) { return p.height - 30 - y * S(); }
  function wx(mx) { return (mx - ox()) / S(); }
  function wy(my) { return (p.height - 30 - my) / S(); }
  function dist(x, y) {
    var dx = Q.x - P.x, dy = Q.y - P.y, L = Math.hypot(dx, dy);
    return (-dy * (x - P.x) + dx * (y - P.y)) / L;
  }
  function sig(z) { return 1 / (1 + Math.exp(-z)); }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mousePressed = function () {
    if (Math.hypot(p.mouseX - X(P.x), p.mouseY - Y(P.y)) < 20) drag = P;
    else if (Math.hypot(p.mouseX - X(Q.x), p.mouseY - Y(Q.y)) < 20) drag = Q;
  };
  p.mouseDragged = function () {
    if (drag) { drag.x = wx(p.mouseX); drag.y = wy(p.mouseY); }
  };
  p.mouseReleased = function () { drag = null; };
  p.draw = function () {
    p.background(250, 250, 251);
    var cell = 14, gx, gy, i;
    p.noStroke();
    for (gx = 30; gx < p.width - 30; gx += cell) {
      for (gy = 30; gy < p.height - 30; gy += cell) {
        var pr = sig(2 * dist(wx(gx + cell / 2), wy(gy + cell / 2)));
        if (pr > 0.5) p.fill(255, 79, 31, (pr - 0.5) * 120);
        else p.fill(36, 70, 216, (0.5 - pr) * 120);
        p.rect(gx, gy, cell, cell);
      }
    }
    var dx = Q.x - P.x, dy = Q.y - P.y;
    p.stroke(20, 24, 31); p.strokeWeight(2);
    p.line(X(P.x - 2 * dx), Y(P.y - 2 * dy), X(Q.x + 2 * dx), Y(Q.y + 2 * dy));
    var wrong = 0;
    p.stroke(255); p.strokeWeight(1.5);
    for (i = 0; i < pts.length; i++) {
      var x = pts[i][0], y = pts[i][1], label = pts[i][2];
      if ((dist(x, y) > 0 ? 1 : 0) !== label) wrong++;
      if (label === 1) p.fill(255, 79, 31); else p.fill(36, 70, 216);
      p.circle(X(x), Y(y), 12);
    }
    p.noStroke(); p.fill(20, 24, 31);
    p.circle(X(P.x), Y(P.y), 14); p.circle(X(Q.x), Y(Q.y), 14);
    p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("Misclassified: " + wrong + " of " + pts.length, 14, 12);
  };
}
```

## The idea

Start with a linear score, the same dot product you met in the vectors lesson. With weights $\mathbf{w}$ and a bias $b$, the score for an input $\mathbf{x}$ is

$$
z = \mathbf{w} \cdot \mathbf{x} + b
$$

Here $z$ can be any real number. To turn it into a probability, pass it through the **sigmoid** function:

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

The sigmoid squashes any number into the range between 0 and 1. Large positive $z$ gives a value near 1, large negative $z$ gives a value near 0, and $z = 0$ gives exactly $0.5$. The model's probability that the label is 1 is $p = \sigma(z)$.

The **decision boundary** is the set of inputs where $z = 0$, because that is where $p = 0.5$. In two dimensions it is a straight line. The rule is: predict class 1 when $p > 0.5$, which is the same as $z > 0$.

To train the model, we need a loss that punishes confident wrong answers. For one example with true label $y$ (either 0 or 1), the **log loss** is

$$
L = -\bigl[\, y \log p + (1 - y) \log(1 - p) \,\bigr]
$$

Its gradient with respect to the weights is $(p - y)\,\mathbf{x}$, which means gradient descent can update the weights with the same loop used for linear regression. Solving the sigmoid for $z$ also gives a helpful interpretation: $z = \ln\bigl(p / (1 - p)\bigr)$, the **log-odds** of class 1. Each weight therefore tells you how much a one-unit increase in that feature shifts the log-odds, which makes the model easy to read. Unlike squared error on probabilities, log loss grows steep when a confident prediction is wrong, so the gradient stays informative during training.

## Worked example

Take weights $\mathbf{w} = (1.5, -1)$ and bias $b = 0.5$. Two inputs, both with true label 1.

**Point A**, $\mathbf{x} = (2, 1)$:

- $z = 1.5 \times 2 + (-1) \times 1 + 0.5 = 2.5$
- $p = \sigma(2.5) = 1 / (1 + e^{-2.5}) = 1 / 1.0821 = 0.924$
- Loss: $-\log(0.924) = 0.079$

The model is confident and correct, so the loss is small.

**Point B**, $\mathbf{x} = (0, 3)$:

- $z = 0 + (-1) \times 3 + 0.5 = -2.5$
- $p = \sigma(-2.5) = 1 / (1 + e^{2.5}) = 1 / 13.18 = 0.076$
- Loss: $-\log(0.076) = 2.579$

The model is confident and wrong. It gave the true class a probability of only 0.076, so the loss is large.

The gradient for point B is $(p - y)\mathbf{x} = (0.076 - 1)(0, 3) = (0, -2.772)$. Gradient descent subtracts a multiple of this, so the second weight goes up. That makes $z$ larger for point B, which is the correction we want.

## Try it

The same numbers in numpy. Press **Run**.

```python
import numpy as np

w = np.array([1.5, -1.0])
b = 0.5
X = np.array([[2.0, 1.0], [0.0, 3.0]])   # point A, point B
y = np.array([1.0, 1.0])                 # both true label 1

z = X @ w + b
p = 1 / (1 + np.exp(-z))
loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
grad_B = (p[1] - y[1]) * X[1]            # gradient of the loss for point B

print("z:", np.round(z, 3))
print("p:", np.round(p, 3))
print("loss:", np.round(loss, 3))
print("gradient for point B:", np.round(grad_B, 3))
```

## Where this shows up in LLMs

A language model ends with a softmax, which is the sigmoid idea extended to many classes. It turns a score for each possible next token into a probability, and training uses the same log loss on the true next token. Logistic regression is the simplest model with that structure.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the value of the sigmoid at z = 0?",
      "options": ["0", "1", "0.5", "It is undefined"],
      "answer": 2,
      "explain": "The sigmoid of zero is 1 divided by 1 plus e to the power of 0, which is 1 divided by 2. A common wrong answer is 0, which is the sigmoid of a large negative number."
    },
    {
      "q": "Point B in the worked example has true label 1 and a loss of 2.579. Why is the loss so large?",
      "options": ["The model gave the true class a low probability, so minus log p is large", "The loss of a negative z is negative", "The bias is positive", "The weights are positive"],
      "answer": 0,
      "explain": "Log loss grows as the probability given to the true class shrinks. Point B got 0.076 for class 1, which is confidently wrong, so the penalty is big."
    },
    {
      "q": "Where is the decision boundary?",
      "options": ["Where p = 1", "Where z = 0", "Where the weights are zero", "Where x = 0"],
      "answer": 1,
      "explain": "Setting z = 0 gives p = 0.5, the point where the model is undecided. Where x = 0 only matters when the bias is also zero, which is not a general rule."
    },
    {
      "q": "For point B, the gradient on the second weight is negative. What does gradient descent do to that weight?",
      "options": ["Decreases it", "Leaves it unchanged", "Sets it to zero", "Increases it"],
      "answer": 3,
      "explain": "Gradient descent subtracts the learning rate times the gradient. Subtracting a negative number raises the weight, which makes z larger for point B."
    }
  ]
}
```
