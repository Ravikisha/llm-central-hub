---
title: "Reproduce Adam on a toy quadratic"
summary: "Step-by-step plan to implement Adam from scratch on an elongated 2D quadratic, verify each equation by hand, and inspect the trajectory."
---

Before using Adam inside a deep network, verify your implementation on a tiny problem where you can check every single number by hand. An elongated 2D quadratic is the classic test bed because its two axes have very different curvatures, exposing the difference between adaptive updates and plain gradient descent.

Drag left and right in the sketch below to change the learning rate $\alpha$. Watch how the cobalt Adam path moves smoothly toward the origin $(0, 0)$ while the orange plain-SGD path bounces sharply across the steep vertical valley or flies off the plot at larger step sizes.

```p5
// @title Adam vs plain SGD on f(x, y) = x^2 + 10 y^2
// @height 340
// @caption Drag left and right to change learning rate alpha from 0.05 to 0.50.
function sketch(p, size) {
  var alpha = 0.25;
  var PL = 46, PR = 20, PT = 28, PB = 42;
  var xMin = -2.4, xMax = 2.4, yMin = -1.4, yMax = 1.4;
  function inside() { return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height; }
  function X(x) { return PL + (x - xMin) / (xMax - xMin) * (p.width - PL - PR); }
  function Y(y) { return p.height - PB - (y - yMin) / (yMax - yMin) * (p.height - PT - PB); }
  function setAlpha(mx) {
    alpha = p.constrain(p.map(mx, PL, p.width - PR, 0.05, 0.5), 0.05, 0.5);
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { if (inside()) setAlpha(p.mouseX); };
  p.mouseDragged = function () { if (inside()) setAlpha(p.mouseX); };
  p.keyPressed = function () {
    if (!inside()) return;
    if (p.keyCode === p.LEFT_ARROW) { alpha = Math.max(0.05, alpha - 0.02); return false; }
    if (p.keyCode === p.RIGHT_ARROW) { alpha = Math.min(0.5, alpha + 0.02); return false; }
  };
  function traceAdam(lr) {
    var pts = [{ x: 2.0, y: 1.0 }];
    var x = 2.0, y = 1.0, mx = 0, my = 0, vx = 0, vy = 0;
    var b1 = 0.9, b2 = 0.999, eps = 1e-8;
    for (var t = 1; t <= 16; t++) {
      var gx = 2 * x, gy = 20 * y;
      mx = b1 * mx + (1 - b1) * gx;
      my = b1 * my + (1 - b1) * gy;
      vx = b2 * vx + (1 - b2) * gx * gx;
      vy = b2 * vy + (1 - b2) * gy * gy;
      var mhx = mx / (1 - Math.pow(b1, t));
      var mhy = my / (1 - Math.pow(b1, t));
      var vhx = vx / (1 - Math.pow(b2, t));
      var vhy = vy / (1 - Math.pow(b2, t));
      x -= lr * mhx / (Math.sqrt(vhx) + eps);
      y -= lr * mhy / (Math.sqrt(vhy) + eps);
      pts.push({ x: x, y: y });
    }
    return pts;
  }
  function traceSGD(lr) {
    var pts = [{ x: 2.0, y: 1.0 }];
    var x = 2.0, y = 1.0;
    for (var t = 1; t <= 16; t++) {
      x -= lr * 2 * x;
      y -= lr * 20 * y;
      if (Math.abs(x) > 10 || Math.abs(y) > 10) break;
      pts.push({ x: x, y: y });
    }
    return pts;
  }
  function drawPath(pts, r, g, b) {
    p.stroke(r, g, b);
    p.strokeWeight(2.5);
    for (var i = 1; i < pts.length; i++) {
      var x0 = p.constrain(X(pts[i - 1].x), PL, p.width - PR);
      var y0 = p.constrain(Y(pts[i - 1].y), PT, p.height - PB);
      var x1 = p.constrain(X(pts[i].x), PL, p.width - PR);
      var y1 = p.constrain(Y(pts[i].y), PT, p.height - PB);
      p.line(x0, y0, x1, y1);
    }
    p.noStroke();
    p.fill(r, g, b);
    for (var j = 0; j < pts.length; j++) {
      var px = X(pts[j].x), py = Y(pts[j].y);
      if (px >= PL && px <= p.width - PR && py >= PT && py <= p.height - PB) {
        p.circle(px, py, 6);
      }
    }
  }
  p.draw = function () {
    p.background(250, 250, 251);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(PL, Y(0), p.width - PR, Y(0));
    p.line(X(0), PT, X(0), p.height - PB);
    p.noFill();
    var levels = [1, 4, 9, 14];
    for (var i = 0; i < levels.length; i++) {
      var c = levels[i];
      var rx = Math.sqrt(c) / (xMax - xMin) * (p.width - PL - PR) * 2;
      var ry = Math.sqrt(c / 10) / (yMax - yMin) * (p.height - PT - PB) * 2;
      p.ellipse(X(0), Y(0), rx, ry);
    }
    drawPath(traceSGD(alpha), 255, 79, 31);
    drawPath(traceAdam(alpha), 36, 70, 216);
    p.noStroke();
    p.fill(14, 140, 122);
    p.circle(X(0), Y(0), 8);
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("alpha = " + alpha.toFixed(2) + " (16 steps)", PL + 6, PT - 20);
    p.fill(36, 70, 216);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("blue: Adam", p.width - PR, PT - 22);
    p.fill(255, 79, 31);
    p.text("orange: plain SGD", p.width - PR, PT - 4);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.BOTTOM);
    p.text("x coordinate (start at 2.0, 1.0; minimum at 0, 0)", (PL + p.width - PR) / 2, p.height - 6);
  };
}
```

## The objective and formulas

Our toy objective is the anisotropic quadratic

$$
f(x, y) = x^2 + 10 y^2, \qquad \nabla f(x, y) = (2x,\; 20y)
$$

Here $x$ and $y$ are the two scalar parameters in $\theta = (x, y)$, and the unique minimum sits at $(0, 0)$ with $f(0, 0) = 0$. The $y$ axis curves ten times more steeply than the $x$ axis.

Starting from $\theta_0 = (2.0, 1.0)$, $m_0 = (0, 0)$ and $v_0 = (0, 0)$, each Adam step $t \ge 1$ runs:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$

$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \qquad \theta_t = \theta_{t-1} - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

Here $g_t = \nabla f(\theta_{t-1})$ is the gradient, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\alpha = 0.5$ and $\epsilon = 10^{-8}$.

## The worked example

Compute steps 1 and 2 by hand before running the code so you have exact reference values to assert against.

**Step 0.** $\theta_0 = (2.0, 1.0)$, $f(\theta_0) = 4.0 + 10.0 = 14.0$.

**Step 1.** The gradient is $g_1 = (4.0, 20.0)$.
- $m_1 = (0.4, 2.0)$, $v_1 = (0.016, 0.4)$.
- Bias denominators are $1 - 0.9 = 0.1$ and $1 - 0.999 = 0.001$.
- $\hat{m}_1 = (4.0, 20.0)$ and $\hat{v}_1 = (16.0, 400.0)$, so $\sqrt{\hat{v}_1} = (4.0, 20.0)$.
- Both coordinates take a step of $0.5 \times 1.0 = 0.5$ (to eight decimals), giving $\theta_1 = (1.5, 0.5)$ and $f(\theta_1) = 2.25 + 2.5 = 4.75$.

**Step 2.** The gradient is $g_2 = (3.0, 10.0)$.
- $m_2 = (0.66, 2.80)$ and $v_2 = (0.024984, 0.4996)$.
- Dividing by $1 - 0.9^2 = 0.19$ and $1 - 0.999^2 = 0.001999$ yields $\hat{m}_2 \approx (3.474, 14.737)$ and $\hat{v}_2 \approx (12.498, 249.925)$.
- Updating $\theta_1$ gives $\theta_2 \approx (1.009, 0.034)$ and $f(\theta_2) \approx 1.029$.

Now compare two sanity checks at step 1:
- **Plain SGD at $\alpha = 0.5$:** $\theta_1 = (2.0 - 2.0, 1.0 - 10.0) = (0.0, -9.0)$, exploding to loss $810.0$. Even at $\alpha = 0.1$, SGD moves to $(1.6, -1.0)$ with loss $12.56$.
- **Adam without bias correction at $\alpha = 0.5$:** $m_1 / \sqrt{v_1} = \sqrt{10} \approx 3.162$ per coordinate, overshooting to $(0.419, -0.581)$.

## Try it in Python

This runnable reproduction implements Adam directly from the equations, checks steps 1 and 2 against explicit scalar expressions, prints the trajectory and verifies both sanity checks.

```python
import numpy as np

def loss(theta):
    return float(theta[0] ** 2 + 10.0 * theta[1] ** 2)

def grad(theta):
    return np.array([2.0 * theta[0], 20.0 * theta[1]])

def run_adam(steps=20, alpha=0.5, b1=0.9, b2=0.999, eps=1e-8, bias_correct=True):
    theta = np.array([2.0, 1.0])
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    history = [(0, theta.copy(), loss(theta))]
    for t in range(1, steps + 1):
        g = grad(theta)
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * (g ** 2)
        if bias_correct:
            m_use = m / (1.0 - b1 ** t)
            v_use = v / (1.0 - b2 ** t)
        else:
            m_use, v_use = m, v
        theta = theta - alpha * m_use / (np.sqrt(v_use) + eps)
        history.append((t, theta.copy(), loss(theta)))
    return history

hist = run_adam(steps=20, alpha=0.5)
print("t    x       y       loss")
for t, th, l in hist:
    if t in (0, 1, 2, 5, 10, 15, 20):
        print(f"{t:<3d} {th[0]:>6.3f}  {th[1]:>6.3f}  {l:>6.3f}")

# Explicit check against step 1 and step 2 hand math
assert np.allclose(hist[1][1], [1.5, 0.5], atol=1e-6)
assert abs(hist[1][2] - 4.75) < 1e-6
print("step 1 matches hand math: True")
print("step 2 (x, y, loss):", round(float(hist[2][1][0]), 3),
      round(float(hist[2][1][1]), 3), round(hist[2][2], 3))

# Plain SGD sanity checks at step 1
for lr in (0.5, 0.1):
    th_sgd = np.array([2.0, 1.0]) - lr * grad(np.array([2.0, 1.0]))
    print(f"SGD alpha={lr} step 1:", th_sgd.round(3).tolist(), "loss:", round(loss(th_sgd), 3))

# Adam without bias correction at step 1
no_bc = run_adam(steps=1, alpha=0.5, bias_correct=False)
print("no-bias-correction step 1:", no_bc[1][1].round(3).tolist())
```

## Checklist for a full reproduction

When you move from this 2D check to a full deep-learning optimizer reproduction, verify every item below:

- [ ] **Gradient check:** verify your loss gradient against finite differences before debugging the optimizer.
- [ ] **State shape and dtype:** confirm $m$ and $v$ match the parameter shape and stay in float32 (or higher) even during mixed-precision training.
- [ ] **Step counter:** ensure $t$ starts at $1$, never $0$ (which divides by zero in $1 - \beta^t$), and increments once per optimizer step, not once per micro-batch.
- [ ] **Epsilon placement:** add $\epsilon$ *after* taking $\sqrt{\hat{v}_t}$, matching the paper, not inside the square root.
- [ ] **Comparison against a reference:** compare the first 10 steps on a real mini-batch against your framework's built-in Adam implementation to confirm matching trajectories within floating-point tolerance.
- [ ] **Weight decay separation:** if training a real model, verify whether you intend coupled L2 regularization (original Adam) or decoupled weight decay (AdamW).

## Where this shows up in LLMs

During LLM pretraining, gradients across embeddings, attention projections and normalization gains vary by orders of magnitude. Adam's per-parameter scaling keeps updates steady across all of them, and checking a toy implementation by hand catches subtle bugs (like wrong step counter or misplaced $\epsilon$) before they silently waste a large training run.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In f(x, y) = x^2 + 10 y^2 starting at (2.0, 1.0), why does plain SGD explode at alpha = 0.5 while Adam drops the loss?",
      "options": [
        "Adam divides each coordinate's momentum by its root-mean-square gradient, keeping the step near alpha on both axes",
        "Adam ignores the gradient of y completely",
        "Plain SGD cannot compute derivatives of polynomials",
        "Adam switches to exact matrix inversion"
      ],
      "answer": 0,
      "explain": "At (2, 1), the y gradient is 20, so plain SGD with alpha = 0.5 jumps by -10 to y = -9. Adam scales by 1/20 and moves by -0.5."
    },
    {
      "q": "After step 1 of Adam on the worked example (alpha = 0.5, beta_1 = 0.9, beta_2 = 0.999), what is the loss f(theta_1)?",
      "options": [
        "14.0",
        "1.029",
        "810.0",
        "4.75"
      ],
      "answer": 3,
      "explain": "Step 1 lands at (1.5, 0.5), giving 1.5^2 + 10 * 0.5^2 = 2.25 + 2.5 = 4.75."
    },
    {
      "q": "What happens in Adam if your implementation forgets to start the step counter t at 1 and leaves t = 0?",
      "options": [
        "It reproduces SGD with momentum",
        "Bias correction divides by 1 - beta^0 = 0, producing NaN or infinity",
        "It runs twice as fast",
        "The learning rate automatically halves"
      ],
      "answer": 1,
      "explain": "Any nonzero beta raised to the power 0 equals 1, so the denominator 1 - beta^0 is exact zero."
    },
    {
      "q": "In the no-bias-correction check at step 1 with beta_1 = 0.9, beta_2 = 0.999 and alpha = 0.5, why does Adam overshoot the origin in y?",
      "options": [
        "Because m_1 = 0 at step 1",
        "Because the gradient of y is negative",
        "Because m_1 / sqrt(v_1) equals sqrt(10), roughly 3.162, making the step about 1.581 instead of 0.5",
        "Because epsilon is too large"
      ],
      "answer": 2,
      "explain": "Starting from y = 1.0, stepping by 1.581 lands at y = -0.581 on the far side of zero."
    }
  ]
}
```
