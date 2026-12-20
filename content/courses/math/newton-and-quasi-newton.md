---
title: "Newton's method and quasi-Newton"
summary: "Newton's method fits a local parabola using curvature to jump straight toward a minimum, and quasi-Newton methods approximate that curvature cheaply."
---

Gradient descent only looks at the slope where you stand. In a narrow valley, steep walls force a small step size, so progress along the flat floor slows to a crawl. Second-order methods fix this by measuring **curvature**, how fast the slope itself changes, and rescaling each direction automatically.

Drag left and right in the sketch below to move the starting point $x_0$ along the cobalt curve. At each point, the teal curve shows the local parabola that matches the function's height, slope and curvature. Newton's method ignores the real curve and jumps straight to the bottom of that teal parabola.

```p5
// @title Local parabola and one Newton step
// @height 340
// @caption Drag left and right to move x0. The orange dot shows where one Newton step lands.
function sketch(p, size) {
  var x0 = 2.0;
  var X0 = -1.2, X1 = 2.4, Y0 = -1.0, Y1 = 5.0;
  function f(x) { return 0.25 * x * x * x * x + 0.5 * x * x - x; }
  function df(x) { return x * x * x + x - 1; }
  function d2f(x) { return 3 * x * x + 1; }
  function inside() {
    return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height;
  }
  function sx(x) { return 48 + (x - X0) / (X1 - X0) * (p.width - 68); }
  function sy(y) { return (p.height - 42) - (y - Y0) / (Y1 - Y0) * (p.height - 66); }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (!inside()) return;
    x0 = p.constrain(X0 + (p.mouseX - 48) / (p.width - 68) * (X1 - X0), -1.0, 2.2);
  };
  p.mousePressed = function () {
    if (!inside()) return;
    x0 = p.constrain(X0 + (p.mouseX - 48) / (p.width - 68) * (X1 - X0), -1.0, 2.2);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = -1; g <= 2; g++) {
      p.line(sx(g), 24, sx(g), p.height - 42);
    }
    for (var gy = 0; gy <= 4; gy++) {
      p.line(48, sy(gy), p.width - 20, sy(gy));
    }
    p.stroke(20, 24, 31);
    p.line(48, sy(0), p.width - 20, sy(0));
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.noFill();
    p.beginShape();
    for (var x = X0; x <= X1; x += 0.03) {
      p.vertex(sx(x), sy(f(x)));
    }
    p.endShape();
    var g0 = df(x0);
    var h0 = d2f(x0);
    var x1 = x0 - g0 / h0;
    function q(x) { return f(x0) + g0 * (x - x0) + 0.5 * h0 * (x - x0) * (x - x0); }
    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    p.beginShape();
    for (var t = X0; t <= X1; t += 0.03) {
      var qy = q(t);
      if (qy >= Y0 - 0.5 && qy <= Y1 + 0.5) p.vertex(sx(t), sy(qy));
    }
    p.endShape();
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1.5);
    p.line(sx(x1), sy(q(x1)), sx(x1), sy(f(x1)));
    p.noStroke();
    p.fill(20, 24, 31);
    p.circle(sx(x0), sy(f(x0)), 10);
    p.fill(255, 79, 31);
    p.circle(sx(x1), sy(f(x1)), 11);
    p.fill(14, 140, 122);
    p.circle(sx(x1), sy(q(x1)), 8);
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("x0 = " + x0.toFixed(2) + "   next x1 = " + x1.toFixed(2) + "   f''(x0) = " + h0.toFixed(2), 56, 12);
    p.fill(110, 118, 129);
    p.text("cobalt: true curve   teal: local parabola   orange: Newton step", 56, p.height - 28);
  };
}
```

## The idea

A tangent line only tells you which way is downhill. A parabola also tells you how quickly the slope bends back up, so it predicts where the slope will hit zero.

When the function is steep and bends sharply, the curvature is large and Newton takes a cautious step. When the function is flat and bends gently, the curvature is small and Newton takes a confident leap. In multiple dimensions, the curvature is a matrix called the **Hessian**, which holds all second partial derivatives.

If the loss really is a quadratic bowl, the local model is exact and Newton hits the minimum in a single step. On smooth curves that are only roughly quadratic near the bottom, Newton still converges far faster than gradient descent.

## The formula

In one dimension, Newton's method jumps to the minimum of the second-order Taylor approximation around $x_t$:

$$
x_{t+1} = x_t - \frac{f'(x_t)}{f''(x_t)}
$$

Here $x_t$ is the current point, $f'(x_t)$ is the first derivative (slope), and $f''(x_t)$ is the second derivative (curvature).

For a vector of parameters $\mathbf{w}$ and a loss $L(\mathbf{w})$, the slope becomes the gradient $\nabla L(\mathbf{w})$ and the curvature becomes the Hessian matrix $H(\mathbf{w})$:

$$
\mathbf{w}_{t+1} = \mathbf{w}_t - H(\mathbf{w}_t)^{-1}\,\nabla L(\mathbf{w}_t)
$$

Here $H^{-1}$ is the inverse of the Hessian. Notice that Newton has no learning rate hyperparameter when the local model is trustworthy.

## The quasi-Newton shortcut

For $n$ parameters, the Hessian has $n^2$ entries, and inverting it costs roughly $O(n^3)$ work. **Quasi-Newton** methods avoid both costs by building an approximation $B_t^{-1}$ to the inverse Hessian directly from the changes in position and gradient between steps.

Define the step $\mathbf{s}_t = \mathbf{w}_{t+1} - \mathbf{w}_t$ and the gradient change $\mathbf{y}_t = \nabla L(\mathbf{w}_{t+1}) - \nabla L(\mathbf{w}_t)$. The **BFGS** rule (named after Broyden, Fletcher, Goldfarb and Shanno) updates the inverse Hessian estimate so that it matches the curvature observed along $\mathbf{s}_t$:

$$
B_{t+1}^{-1} = (I - \rho_t \mathbf{s}_t \mathbf{y}_t^{\top})\, B_t^{-1}\, (I - \rho_t \mathbf{y}_t \mathbf{s}_t^{\top}) + \rho_t \mathbf{s}_t \mathbf{s}_t^{\top}
$$

Here $I$ is the identity matrix and $\rho_t = 1 / (\mathbf{y}_t^{\top} \mathbf{s}_t)$. Whenever the curvature condition $\mathbf{y}_t^{\top} \mathbf{s}_t > 0$ holds and $B_t^{-1}$ is symmetric positive definite, $B_{t+1}^{-1}$ stays symmetric positive definite too. A practical variant called **L-BFGS** avoids storing the full matrix by keeping only the last few $(\mathbf{s}_t, \mathbf{y}_t)$ pairs.

## The worked example

First, run Newton on the 1D curve from the sketch, $f(x) = 0.25x^4 + 0.5x^2 - x$, with $f'(x) = x^3 + x - 1$ and $f''(x) = 3x^2 + 1$, starting at $x_0 = 2.0$:

| Step | $x_t$ | $f(x_t)$ | $f'(x_t)$ | $f''(x_t)$ |
|---|---|---|---|---|
| 0 | 2.0000 | 4.0000 | 9.0000 | 13.0000 |
| 1 | 1.3077 | 0.2784 | 2.5439 | 6.1302 |
| 2 | 0.8927 | -0.3355 | 0.6041 | 3.3908 |
| 3 | 0.7145 | -0.3941 | 0.0794 | 2.5317 |
| 4 | 0.6832 | -0.3954 | 0.0021 | 2.4003 |

In four steps, the slope drops from $9.0$ to $0.0021$. Near the minimum, the number of accurate digits roughly doubles each step, a behavior called quadratic convergence.

Next, try the elongated 2D bowl $L(x, y) = x^2 + 10y^2$ from $\mathbf{w}_0 = (2, 1)$, where the loss is $14.0$. The gradient is $\nabla L = (2x, 20y) = (4, 20)$, and the Hessian is constant:

$$
H = \begin{pmatrix} 2 & 0 \\ 0 & 20 \end{pmatrix}, \qquad H^{-1} = \begin{pmatrix} 0.5 & 0 \\ 0 & 0.05 \end{pmatrix}
$$

One Newton step gives $\mathbf{w}_1 = (2, 1) - (0.5 \cdot 4,\; 0.05 \cdot 20) = (0, 0)$, with loss $0.0$. By comparison, five steps of gradient descent with learning rate $0.08$ only reach $(0.8364, -0.0778)$, still leaving loss $0.7601$.

Now run one BFGS update on the same bowl starting with $B_0^{-1} = I$ and taking step size $\alpha = 0.08$ along $\mathbf{p}_0 = -B_0^{-1}\mathbf{g}_0 = (-4, -20)$:

1. The step is $\mathbf{s}_0 = (-0.32, -1.6)$, landing at $\mathbf{w}_1 = (1.68, -0.6)$ with loss $6.4224$.
2. The new gradient is $\mathbf{g}_1 = (3.36, -12.0)$, so $\mathbf{y}_0 = \mathbf{g}_1 - \mathbf{g}_0 = (-0.64, -32.0)$.
3. The inner product is $\mathbf{s}_0^{\top}\mathbf{y}_0 = 51.4048$, giving $\rho_0 = 0.019453$.
4. Plugging into the BFGS formula yields the diagonal entries $1.0337$ and $0.0502$ (with off-diagonal $-0.0107$). Even from one fixed step, BFGS estimated the steep $y$ curvature inverse as $0.0502$, nearly matching the true $0.05$.
5. Using a full step $\alpha = 1$ with $B_1^{-1}$ moves to $(-1.9214, 0.0384)$, cutting loss to $3.7065$ and almost cancelling the $y$ error. When paired with an exact line search on this quadratic, BFGS hits $(0, 0)$ in just two steps.

## Try it in Python

This reproduces the 1D Newton table, the 2D Newton jump, and the BFGS update.

```python
import numpy as np

# 1D Newton on f(x) = 0.25*x^4 + 0.5*x^2 - x
def f(x): return 0.25 * x**4 + 0.5 * x**2 - x
def df(x): return x**3 + x - 1.0
def d2f(x): return 3.0 * x**2 + 1.0

x = 2.0
print("1D Newton:")
for k in range(5):
    print(f"  step {k}: x={x:.4f}, f={f(x):.4f}, f'={df(x):.4f}, f''={d2f(x):.4f}")
    x = x - df(x) / d2f(x)

# 2D bowl L(x, y) = x^2 + 10*y^2
def L(w): return w[0]**2 + 10.0 * w[1]**2
def grad_L(w): return np.array([2.0 * w[0], 20.0 * w[1]])
H = np.array([[2.0, 0.0], [0.0, 20.0]])

w0 = np.array([2.0, 1.0])
w_newton = w0 - np.linalg.solve(H, grad_L(w0))
print("2D Newton step 1:", np.round(w_newton, 4), "loss:", round(L(w_newton), 4))

w_gd = w0.copy()
for _ in range(5):
    w_gd = w_gd - 0.08 * grad_L(w_gd)
print("GD after 5 steps:", np.round(w_gd, 4), "loss:", round(L(w_gd), 4))

# One BFGS update with fixed alpha = 0.08
I = np.eye(2)
B_inv = I.copy()
g0 = grad_L(w0)
s0 = -0.08 * (B_inv @ g0)
w1 = w0 + s0
g1 = grad_L(w1)
y0 = g1 - g0
rho = 1.0 / (y0 @ s0)
B_inv1 = (I - rho * np.outer(s0, y0)) @ B_inv @ (I - rho * np.outer(y0, s0)) + rho * np.outer(s0, s0)
print("BFGS w1:", np.round(w1, 4), "loss1:", round(L(w1), 4))
print("s0.y0:", round(float(s0 @ y0), 4), "rho:", round(float(rho), 6))
print("BFGS H_inv_1:\n", np.round(B_inv1, 4))
w2 = w1 - B_inv1 @ g1
print("BFGS w2 (alpha=1):", np.round(w2, 4), "loss2:", round(L(w2), 4))

# Exact line search BFGS reaches (0, 0) in 2 steps
w = w0.copy()
B_inv = I.copy()
for k in range(1, 3):
    g = grad_L(w)
    p = -B_inv @ g
    alpha = -(g @ p) / (p @ H @ p)
    s = alpha * p
    w_new = w + s
    y = grad_L(w_new) - g
    rho = 1.0 / (y @ s)
    B_inv = (I - rho * np.outer(s, y)) @ B_inv @ (I - rho * np.outer(y, s)) + rho * np.outer(s, s)
    print(f"exact-ls BFGS step {k}: alpha={alpha:.4f}, w={np.round(w_new, 4)}, loss={L(w_new):.3e}")
    w = w_new
```

## Where this shows up in LLMs

A model with billions of parameters cannot store or invert a full Hessian matrix, because $n^2$ entries would require far more memory than any cluster has. L-BFGS still appears in smaller tasks like logistic regression, reward-model calibration, and temperature scaling, where the parameter count is modest. For full transformer training, practical optimizers borrow the core idea of curvature scaling through cheap approximations, such as diagonal scaling in Adam and block-wise preconditioners that operate per weight matrix.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does Newton's method jump to (0, 0) in one step on L(x, y) = x^2 + 10y^2?",
      "options": [
        "The learning rate is automatically set to 0.08",
        "The second-order Taylor model matches a quadratic bowl exactly",
        "The gradient at (2, 1) already points directly at (0, 0)",
        "The Hessian is always equal to the identity matrix"
      ],
      "answer": 1,
      "explain": "Because the loss is already a quadratic, its local parabola matches the entire surface with zero error, so jumping to the parabola's vertex hits the true minimum immediately. The gradient (4, 20) does not point at (0, 0) because it scales y ten times as strongly as x."
    },
    {
      "q": "In the 1D worked example, what is x1 after the first Newton step from x0 = 2.0?",
      "options": ["1.3077", "0.8927", "0.6832", "1.6800"],
      "answer": 0,
      "explain": "At x0 = 2.0, the slope is 9.0 and the curvature is 13.0, so x1 = 2.0 - 9.0 / 13.0 = 1.3077. The value 0.8927 is step 2, and 0.6832 is step 4."
    },
    {
      "q": "What condition must hold for a BFGS update to preserve positive definiteness of the inverse Hessian estimate?",
      "options": [
        "The learning rate must exceed 1",
        "The previous loss must be negative",
        "The inner product of step s and gradient change y must be positive",
        "The gradient must be zero"
      ],
      "answer": 2,
      "explain": "The curvature condition s^T y > 0 ensures the function curves upward along the step direction, keeping rho positive and preserving positive definiteness. If the gradient is zero, you have already reached a stationary point and there is no step to update from."
    },
    {
      "q": "Why is full Newton's method not used to pretrain large language models?",
      "options": [
        "It cannot handle negative gradients",
        "Storing and inverting an n by n Hessian is far too expensive when n is in the billions",
        "It requires labelled text data",
        "It only works in one dimension"
      ],
      "answer": 1,
      "explain": "The Hessian grows quadratically with parameter count and inverting it grows cubically. Large-scale training therefore relies on diagonal or structured approximations instead of the full Hessian."
    }
  ]
}
```
