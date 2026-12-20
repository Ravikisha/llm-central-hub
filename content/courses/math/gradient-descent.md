---
title: "Gradients and gradient descent"
summary: "A model is a function with millions of knobs. The gradient says which way each knob should turn, and descent turns them a little at a time."
---

Training a model means choosing its parameters so that a **loss** is small. The loss is one number that says how wrong the model is on its examples. Nobody can guess millions of good parameters by hand, so training searches for them. The search uses the slope of the loss, and this lesson shows how.

Picture the loss as a surface with hills and valleys. Each set of parameters is a position on the ground, and the height at that position is the loss. Training means walking downhill.

## A surface with two valleys

The curve below is a toy loss with two valleys. Where you start decides which one you fall into. Click the panel to place the ball. Use the up and down arrow keys (with the pointer over the panel) to change the **learning rate**: how big each step is.

```p5
// @title Gradient descent on a double well
// @height 360
// @caption Too large a learning rate and the ball overshoots between the valleys. Too small and it crawls. Click to restart from another point.
function sketch(p, size) {
  var lr = 0.08, w = -2.1, trail = [];
  var X0 = -2.5, X1 = 2.5, Y0 = -2.6, Y1 = 2.2;
  function f(x) { return 0.25 * x * x * x * x - 1.5 * x * x + 0.5 * x; }
  function df(x) { return x * x * x - 3 * x + 0.5; }
  function sx(x) { return (x - X0) / (X1 - X0) * p.width; }
  function sy(y) { return p.height - (y - Y0) / (Y1 - Y0) * p.height; }
  function inside() {
    return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height;
  }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.keyPressed = function () {
    if (!inside()) return;
    if (p.keyCode === p.UP_ARROW) lr = Math.min(0.5, lr + 0.01);
    if (p.keyCode === p.DOWN_ARROW) lr = Math.max(0.005, lr - 0.01);
    return false;
  };
  p.mousePressed = function () {
    if (!inside()) return;
    w = X0 + p.mouseX / p.width * (X1 - X0);
    trail = [];
  };
  p.draw = function () {
    p.background(250, 250, 251);
    p.stroke(20, 24, 31, 28); p.strokeWeight(1);
    for (var g = -2; g <= 2; g++) p.line(sx(g), 0, sx(g), p.height);
    p.stroke(36, 70, 216); p.strokeWeight(2.5); p.noFill();
    p.beginShape();
    for (var x = X0; x <= X1; x += 0.02) p.vertex(sx(x), sy(f(x)));
    p.endShape();
    if (Math.abs(df(w)) > 1e-4 && Math.abs(w) < 5) {
      trail.push({ x: w, y: f(w) });
      if (trail.length > 160) trail.shift();
      w -= lr * df(w);
    }
    p.noStroke();
    p.fill(36, 70, 216);
    for (var i = 0; i < trail.length; i++) {
      p.circle(sx(trail[i].x), sy(trail[i].y), 3 + i / trail.length * 3);
    }
    p.fill(255, 79, 31);
    p.circle(sx(w), sy(f(w)), 14);
    p.fill(20, 24, 31); p.textSize(14); p.textAlign(p.LEFT, p.TOP);
    p.text("learning rate " + lr.toFixed(3) + "   position w = " + w.toFixed(2), 14, 12);
    p.fill(110, 118, 129); p.textSize(12);
    p.text("up and down arrows: learning rate.  click: restart", 14, 34);
  };
}
```

The ball always rolls the same way: it moves toward lower ground, and it slows as the ground flattens. With a small learning rate it creeps. With a large one it can fly over the valley floor and land higher up the far side.

## The idea

The **gradient** is the slope of the loss. For a single parameter, it says how much the loss rises when that parameter rises a tiny amount. A positive slope means the loss rises to the right, so the lowest point lies to the left. A negative slope means the reverse.

The rule is therefore to step the other way. If the slope is positive, decrease the parameter. If it is negative, increase it. The step size should be proportional to the slope, so steep ground gives big steps and flat ground gives small ones. Near a valley floor the slope is almost zero, so the ball slows down on its own.

## The update rule

For one parameter $w$ and a loss $L(w)$, gradient descent repeats one line:

$$
w \leftarrow w - \eta\, \frac{\partial L}{\partial w}
$$

Here $\leftarrow$ means "replace with". $\eta$ (eta) is the **learning rate**, a positive number you choose. The derivative $\partial L / \partial w$ is the slope at the current $w$. Subtracting it moves you downhill, and $\eta$ decides how far.

A model has billions of parameters, so $w$ becomes a vector $\mathbf{w}$. The derivative becomes the **gradient** $\nabla L$, which holds one partial derivative per parameter. A partial derivative is the slope along one coordinate while the others are held still. The rule stays the same, applied to every coordinate at once:

$$
\mathbf{w} \leftarrow \mathbf{w} - \eta\, \nabla L(\mathbf{w})
$$

## The worked example

Take a two-parameter loss, $L(x, y) = x^2 + 3y^2$. It is a bowl with its lowest point at $(0, 0)$, where the loss is zero. The gradient has two parts:

$$
\frac{\partial L}{\partial x} = 2x, \qquad \frac{\partial L}{\partial y} = 6y
$$

Start at $(x, y) = (2, 1)$ with learning rate $\eta = 0.1$.

**Step 1.** The loss here is $4 + 3 = 7$. The gradient is $(2 \cdot 2, \; 6 \cdot 1) = (4, 6)$. Update each coordinate: $x = 2 - 0.1 \times 4 = 1.6$ and $y = 1 - 0.1 \times 6 = 0.4$. The new point is $(1.6, 0.4)$, and its loss is $2.56 + 0.48 = 3.04$. The loss fell from 7 to 3.04.

**Step 2.** The gradient at $(1.6, 0.4)$ is $(3.2, 2.4)$. Update: $x = 1.6 - 0.1 \times 3.2 = 1.28$ and $y = 0.4 - 0.1 \times 2.4 = 0.16$. The new point is $(1.28, 0.16)$, with loss $1.6384 + 0.0768 = 1.7152$.

The two steps went 7, then 3.04, then 1.715. Each step is smaller than the last, because the gradient shrinks as the ball nears the bottom.

**The learning rate.** Look at what one step does to each coordinate alone. The $x$ update is $x \leftarrow x - \eta \cdot 2x = (1 - 2\eta)\,x$. The $y$ update is $y \leftarrow (1 - 6\eta)\,y$. Each step multiplies the coordinate by a fixed factor. Run 20 steps with three rates:

- $\eta = 0.1$: factors 0.8 and 0.4. After 20 steps the loss is about 0.0005. Converging.
- $\eta = 0.01$: factors 0.98 and 0.94. After 20 steps the loss is still 2.035. Converging, but slowly.
- $\eta = 0.5$: the $y$ factor is $1 - 3 = -2$. The $y$ value doubles and flips sign every step. After 20 steps, $y = 2^{20} = 1{,}048{,}576$ and the loss is about $3.3 \times 10^{12}$. Diverging.

The factor for $y$ must have size less than 1, so $|1 - 6\eta| < 1$. That holds only for $0 < \eta < 1/3$. The steep direction, $y$, sets the limit, even though the shallow direction, $x$, would tolerate much more. One learning rate has to serve every direction at once, and that is why it is hard to pick.

## Try it in Python

This reproduces the two steps, the learning-rate comparison, and the two valleys. Press **Run**.

```python
import numpy as np

def L(x, y):
    return x * x + 3 * y * y

def grad(x, y):
    return np.array([2 * x, 6 * y])

# Two steps by hand
w = np.array([2.0, 1.0])
lr = 0.1
for step in range(1, 3):
    g = grad(*w)
    w = w - lr * g
    print("step", step, "grad", g, "new point", np.round(w, 4), "loss", round(L(*w), 4))

# Learning rate comparison after 20 steps
for lr in [0.01, 0.1, 0.5]:
    w = np.array([2.0, 1.0])
    for _ in range(20):
        w = w - lr * grad(*w)
    print(f"lr {lr}: point {np.round(w, 3)}, loss {L(*w):.4g}")

# The double well from the picture
def f(w):
    return 0.25 * w**4 - 1.5 * w**2 + 0.5 * w

def df(w):
    return w**3 - 3 * w + 0.5

def descend(w, lr, steps=50):
    for _ in range(steps):
        w = w - lr * df(w)
    return w

for start, lr in [(-2.1, 0.05), (2.1, 0.05)]:
    w = descend(start, lr)
    print(f"start {start:+.1f}, lr {lr:.2f} -> w = {w:+.3f}, loss = {f(w):.3f}")
```

## Where this shows up in LLMs

Language models are trained by gradient descent. The loss measures how badly the model predicts the next token, and backpropagation computes its gradient with respect to billions of weights. Practical optimizers such as Adam are variants of the update above, and pretraining runs often raise the learning rate over the first steps, then decay it. That schedule is the same trade-off you just saw, between steps too large to settle and steps too small to finish.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "At the current point the gradient of a parameter is positive. Which way should that parameter move?",
      "options": ["Down, to decrease the loss", "Up, to increase the loss", "It does not move", "Randomly"],
      "answer": 0,
      "explain": "The gradient points uphill. Subtracting it moves the parameter downhill, where the loss is smaller."
    },
    {
      "q": "For L(x, y) = x² + 3y² with learning rate 0.1, the y value is multiplied by 0.4 each step. What happens to y over many steps?",
      "options": ["It doubles every step", "It shrinks toward 0", "It stays fixed at 1", "It grows without limit"],
      "answer": 1,
      "explain": "The y update is y times (1 minus 6 times 0.1), which is y times 0.4. The value shrinks toward 0, the bottom. At a rate of 0.5 the factor is -2, so the value doubles in size and flips sign each step."
    },
    {
      "q": "Starting from (2, 1) on the bowl with learning rate 0.1, what is the loss after two steps?",
      "options": ["7.0", "3.04", "0.0", "1.7152"],
      "answer": 3,
      "explain": "The loss after step 1 is 3.04. The second step moves to (1.28, 0.16), where the loss is 1.7152. The value 3.04 is the loss after one step, not two."
    },
    {
      "q": "A smooth loss sits at a minimum. What is its gradient there?",
      "options": ["Large and positive", "Large and negative", "Zero", "Undefined"],
      "answer": 2,
      "explain": "A minimum is flat, so the slope is zero. Descent stops moving when it reaches one. Large and positive would mean a steep climb, not a bottom."
    }
  ]
}
```
