---
title: "Directional derivatives and gradient fields"
summary: "Directional derivatives measure slope along any direction, gradient fields stand perpendicular to level sets, and the implicit function theorem differentiates constraints."
---

Training a model means stepping through a high-dimensional space of weights, yet partial derivatives only look along the coordinate axes. To predict how a loss changes when you move diagonally, you need the **directional derivative**. Stack those local steepest-ascent arrows at every point and you get a **gradient field**, which always stands perpendicular to the contour curves called **level sets**. And when a constraint ties variables together in an equation you cannot easily solve for one variable, the **implicit function theorem** still gives you its derivative.

Drag or click inside the sketch below to aim the cobalt unit vector $\mathbf{u}$ from the orange point $(1, 0.5)$ on the bowl $f(x, y) = x^2 + 2y^2$. The teal arrow is the gradient $\nabla f(1, 0.5) = (2, 2)$, the faint ellipses are level sets, and the grey line is tangent to the level set through $(1, 0.5)$. Watch the directional slope peak when $\mathbf{u}$ aligns with the teal arrow and drop to zero along the grey tangent line.

```p5
// @title Level sets and directional slope
// @height 360
// @caption Drag or click to rotate the unit direction u around (1, 0.5). Watch the slope peak along the gradient and hit zero along the tangent.
function sketch(p, size) {
  var ang = Math.atan2(0.8, 0.6);
  var ax = 1.0, ay = 0.5;
  function inside() {
    return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height;
  }
  function layout() {
    var top = 40, bot = 36, side = 28;
    var sc = Math.min((p.width - 2 * side) / 4.4, (p.height - top - bot) / 3.0);
    return { cx: p.width / 2, cy: top + (p.height - top - bot) / 2, sc: sc };
  }
  function setAngle() {
    if (!inside()) return;
    var L = layout();
    var dx = (p.mouseX - L.cx) / L.sc - ax;
    var dy = (L.cy - p.mouseY) / L.sc - ay;
    if (dx * dx + dy * dy > 1e-4) ang = Math.atan2(dy, dx);
  }
  function arrow(x1, y1, x2, y2, head) {
    p.line(x1, y1, x2, y2);
    var a = Math.atan2(y2 - y1, x2 - x1);
    p.line(x2, y2, x2 - head * Math.cos(a - 0.45), y2 - head * Math.sin(a - 0.45));
    p.line(x2, y2, x2 - head * Math.cos(a + 0.45), y2 - head * Math.sin(a + 0.45));
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = setAngle;
  p.mouseDragged = setAngle;
  p.draw = function () {
    p.background(250, 250, 251);
    var L = layout();
    function sx(x) { return L.cx + x * L.sc; }
    function sy(y) { return L.cy - y * L.sc; }
    // Axes
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(sx(-2.1), sy(0), sx(2.1), sy(0));
    p.line(sx(0), sy(-1.4), sx(0), sy(1.4));
    // Level sets x^2 + 2y^2 = c
    var levels = [0.5, 1.5, 3.0, 4.5];
    p.noFill();
    for (var li = 0; li < levels.length; li++) {
      var c = levels[li];
      if (c === 1.5) {
        p.stroke(110, 118, 129);
        p.strokeWeight(1.8);
      } else {
        p.stroke(20, 24, 31, 30);
        p.strokeWeight(1.0);
      }
      p.beginShape();
      for (var k = 0; k <= 72; k++) {
        var t = (k / 72) * Math.PI * 2;
        p.vertex(sx(Math.sqrt(c) * Math.cos(t)), sy(Math.sqrt(c / 2) * Math.sin(t)));
      }
      p.endShape(p.CLOSE);
    }
    // Gradient field arrows (normalized length)
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var gx = -1.8; gx <= 1.81; gx += 0.6) {
      for (var gy = -1.2; gy <= 1.21; gy += 0.6) {
        var vx = 2 * gx, vy = 4 * gy;
        var m = Math.sqrt(vx * vx + vy * vy);
        if (m < 0.05) continue;
        var len = 0.22 * Math.min(1, m / 3.0);
        arrow(sx(gx), sy(gy), sx(gx + len * vx / m), sy(gy + len * vy / m), 4);
      }
    }
    // Tangent line to level set f = 1.5 at (1, 0.5): slope -1
    p.stroke(110, 118, 129);
    p.strokeWeight(1.4);
    p.line(sx(ax - 0.85), sy(ay + 0.85), sx(ax + 0.85), sy(ay - 0.85));
    // Gradient at a = (1, 0.5), scaled to fit inside canvas
    var gmag = Math.sqrt(8);
    p.stroke(14, 140, 122);
    p.strokeWeight(2.6);
    arrow(sx(ax), sy(ay), sx(ax + 0.85 * 2 / gmag), sy(ay + 0.85 * 2 / gmag), 8);
    // Unit direction vector u
    var ux = Math.cos(ang), uy = Math.sin(ang);
    var slope = 2 * ax * ux + 4 * ay * uy;
    p.stroke(36, 70, 216);
    p.strokeWeight(2.6);
    arrow(sx(ax), sy(ay), sx(ax + 0.72 * ux), sy(ay + 0.72 * uy), 8);
    // Points
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(sx(ax), sy(ay), 10);
    // Readout
    p.textSize(13);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("u (" + ux.toFixed(2) + ", " + uy.toFixed(2) + ")  slope " + slope.toFixed(2), 14, 12);
    p.fill(14, 140, 122);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("max 2.83", p.width - 14, 12);
    p.textAlign(p.CENTER, p.BOTTOM);
    p.fill(110, 118, 129);
    p.text("grey: tangent   teal: gradient   cobalt: u", p.width / 2, p.height - 10);
  };
}
```

## Partial derivatives

For a scalar function $f: \mathbb{R}^n \to \mathbb{R}$, holding every coordinate except $x_i$ fixed turns $f$ into a single-variable curve. The **partial derivative** along the $i$-th standard basis vector $\mathbf{e}_i$ is its slope:

$$
\frac{\partial f}{\partial x_i}(\mathbf{a}) = \lim_{h \to 0} \frac{f(\mathbf{a} + h\mathbf{e}_i) - f(\mathbf{a})}{h}
$$

Here $\mathbf{a} \in \mathbb{R}^n$ is the evaluation point, $h$ is a small real step, and $\mathbf{e}_i$ has a $1$ in entry $i$ and $0$ elsewhere. The vector collecting all partial derivatives is the **gradient** $\nabla f(\mathbf{a})$, which you met in [Gradients and gradient descent](/courses/math/gradient-descent).

One subtle trap matters in theory. A function can have every partial derivative at $\mathbf{a}$ and still fail to be continuous or differentiable there, because partials only probe axis-aligned lines. A clean sufficient condition is continuous differentiability ($C^1$): if all partial derivatives of $f$ exist and are continuous in an open neighborhood of $\mathbf{a}$, then $f$ is differentiable at $\mathbf{a}$.

## Directional derivatives

To measure slope in any direction, replace $\mathbf{e}_i$ with a unit vector $\mathbf{u} \in \mathbb{R}^n$ satisfying $\|\mathbf{u}\| = 1$. The **directional derivative** of $f$ at $\mathbf{a}$ along $\mathbf{u}$ is

$$
D_{\mathbf{u}} f(\mathbf{a}) = \lim_{h \to 0} \frac{f(\mathbf{a} + h\mathbf{u}) - f(\mathbf{a})}{h}
$$

When $f$ is differentiable at $\mathbf{a}$, this limit equals a dot product (reviewed in [Vectors and the dot product](/courses/math/vectors-and-dot-products)):

$$
D_{\mathbf{u}} f(\mathbf{a}) = \nabla f(\mathbf{a}) \cdot \mathbf{u} = \|\nabla f(\mathbf{a})\| \cos \theta
$$

Here $\theta$ is the angle between $\nabla f(\mathbf{a})$ and $\mathbf{u}$. Using a unit vector ensures the rate is measured per unit distance, not per step of arbitrary length.

Because $|\cos \theta| \le 1$, the Cauchy-Schwarz inequality gives $-\|\nabla f(\mathbf{a})\| \le D_{\mathbf{u}} f(\mathbf{a}) \le \|\nabla f(\mathbf{a})\|$. If $\nabla f(\mathbf{a}) \neq \mathbf{0}$, three directions stand out:

- Steepest ascent: $\mathbf{u} = \nabla f(\mathbf{a}) / \|\nabla f(\mathbf{a})\|$, giving slope $+\|\nabla f(\mathbf{a})\|$.
- Steepest descent: $\mathbf{u} = -\nabla f(\mathbf{a}) / \|\nabla f(\mathbf{a})\|$, giving slope $-\|\nabla f(\mathbf{a})\|$.
- Zero slope: any unit $\mathbf{u}$ orthogonal to $\nabla f(\mathbf{a})$, giving $D_{\mathbf{u}} f(\mathbf{a}) = 0$.

## Gradient fields

Evaluating $\nabla f$ at every point of a domain $U \subseteq \mathbb{R}^n$ defines a **gradient field**, a map $\mathbf{F}: U \to \mathbb{R}^n$ with $\mathbf{F}(\mathbf{x}) = \nabla f(\mathbf{x})$. At each point, it attaches an arrow pointing uphill with length proportional to the local steepness.

A vector field that arises as the gradient of some scalar function $f$ is called **conservative**, and $f$ is its **potential function**. In optimization, training follows the negative gradient field $-\nabla L(\mathbf{w})$, which points downhill everywhere except at critical points where $\nabla L = \mathbf{0}$. Not every vector field is a gradient field; a pure swirling field cannot be written as $\nabla f$, a distinction the vector calculus lesson makes precise using curl.

## Level sets

For a constant $c \in \mathbb{R}$, the **level set** of $f$ at height $c$ is

$$
S_c = \{ \mathbf{x} \in \mathbb{R}^n : f(\mathbf{x}) = c \}
$$

In two dimensions, level sets are contour curves; in three dimensions, they are surfaces. Suppose $f$ is $C^1$ and $\gamma(t)$ is any differentiable curve lying inside $S_c$ with $\gamma(0) = \mathbf{a}$. Then $f(\gamma(t)) = c$ is constant, so the chain rule gives

$$
0 = \left.\frac{d}{dt} f(\gamma(t))\right|_{t=0} = \nabla f(\mathbf{a}) \cdot \gamma'(0)
$$

Whenever $\nabla f(\mathbf{a}) \neq \mathbf{0}$, the gradient is perpendicular to every tangent vector $\gamma'(0)$ of the level set. That is why the teal gradient arrow meets the grey tangent line at a right angle in the sketch. [Lagrange multipliers and KKT conditions](/courses/math/lagrange-and-kkt) relies on this exact orthogonality: at a constrained optimum, the objective gradient must align with the constraint level set's normal.

## Implicit differentiation and the implicit function theorem

Often a constraint is written as an equation $F(x, y) = 0$ rather than an explicit formula $y = g(x)$. If a differentiable curve $y = g(x)$ satisfies $F(x, g(x)) = 0$, the chain rule gives

$$
\frac{\partial F}{\partial x} + \frac{\partial F}{\partial y} \frac{dy}{dx} = 0 \quad \Longrightarrow \quad \frac{dy}{dx} = -\frac{\partial F / \partial x}{\partial F / \partial y}
$$

provided $\partial F / \partial y \neq 0$.

The **implicit function theorem** guarantees when such a local function actually exists and is smooth. Let $F: \mathbb{R}^{n + m} \to \mathbb{R}^m$ be $C^1$ on an open set containing $(\mathbf{a}, \mathbf{b})$, with $F(\mathbf{a}, \mathbf{b}) = \mathbf{0}$. Write its Jacobian (from [Matrix calculus and Jacobians](/courses/math/matrix-calculus-and-jacobians)) in blocks $[D_{\mathbf{x}} F \;\; D_{\mathbf{y}} F]$. If the $m \times m$ square matrix $D_{\mathbf{y}} F(\mathbf{a}, \mathbf{b})$ is invertible, then there exist open neighborhoods $U$ of $\mathbf{a}$ and $V$ of $\mathbf{b}$ and a unique $C^1$ function $\mathbf{g}: U \to V$ such that $\mathbf{g}(\mathbf{a}) = \mathbf{b}$ and $F(\mathbf{x}, \mathbf{g}(\mathbf{x})) = \mathbf{0}$ for all $\mathbf{x} \in U$. Its Jacobian is

$$
D\mathbf{g}(\mathbf{x}) = -\bigl[D_{\mathbf{y}} F(\mathbf{x}, \mathbf{g}(\mathbf{x}))\bigr]^{-1} D_{\mathbf{x}} F(\mathbf{x}, \mathbf{g}(\mathbf{x}))
$$

If $D_{\mathbf{y}} F(\mathbf{a}, \mathbf{b})$ is singular (or zero in one variable), the conclusion can fail: a circle $x^2 + y^2 - 1 = 0$ has $F_y = 2y = 0$ at $(1, 0)$, where the tangent is vertical and no single-valued function $y = g(x)$ exists around that point.

## The worked example

Use the illustrative function $f(x, y) = x^2 + 2y^2$ at $\mathbf{a} = (1, 0.5)$. Its height is $f(1, 0.5) = 1 + 0.5 = 1.5$.

1. **Partials and gradient.** $\partial f / \partial x = 2x = 2$ and $\partial f / \partial y = 4y = 2$, so $\nabla f(1, 0.5) = (2, 2)$ and $\|\nabla f(1, 0.5)\| = \sqrt{8} \approx 2.828$.
2. **Directional derivatives.** Compare four unit vectors ($\|\mathbf{u}\| = 1$):

| Direction $\mathbf{u}$ | Role | $\nabla f(\mathbf{a}) \cdot \mathbf{u}$ |
|---|---|---|
| $(0.6, 0.8)$ | tilted direction | $2(0.6) + 2(0.8) = 2.800$ |
| $(1/\sqrt{2}, 1/\sqrt{2})$ | steepest ascent | $\sqrt{8} \approx 2.828$ |
| $(-1/\sqrt{2}, 1/\sqrt{2})$ | level-set tangent | $0.000$ |
| $(-1/\sqrt{2}, -1/\sqrt{2})$ | steepest descent | $-\sqrt{8} \approx -2.828$ |

3. **Implicit differentiation on the level set.** Set $F(x, y) = x^2 + 2y^2 - 1.5 = 0$. At $(1, 0.5)$, $F_x = 2$ and $F_y = 2 \neq 0$, so the implicit function theorem applies and gives $dy/dx = -2 / 2 = -1$. Directly solving for the upper branch gives $y = \sqrt{(1.5 - x^2)/2}$. Stepping to $x = 1.01$ gives $y = 0.489847$, a secant slope of $(0.489847 - 0.5) / 0.01 = -1.015$, approaching $-1$ as the step shrinks. At $(\sqrt{1.5}, 0) \approx (1.225, 0)$, $F_y = 0$ and the theorem no longer applies.

## Try it in Python

This script reproduces every number above and verifies the directional derivatives with central finite differences.

```python
import numpy as np

def f(p):
    return p[0] ** 2 + 2.0 * p[1] ** 2

def grad_f(p):
    return np.array([2.0 * p[0], 4.0 * p[1]])

a = np.array([1.0, 0.5])
g = grad_f(a)
print("f(a):", round(float(f(a)), 3))
print("grad f(a):", g.tolist(), "norm:", round(float(np.linalg.norm(g)), 3))

h = 1e-6
dirs = [
    ("u1 (0.6, 0.8)", np.array([0.6, 0.8])),
    ("u2 steepest", np.array([1.0, 1.0]) / np.sqrt(2.0)),
    ("u3 tangent", np.array([-1.0, 1.0]) / np.sqrt(2.0)),
    ("u4 descent", np.array([-1.0, -1.0]) / np.sqrt(2.0)),
]
for name, u in dirs:
    dot_val = float(np.dot(g, u))
    fd_val = float((f(a + h * u) - f(a - h * u)) / (2.0 * h))
    print(f"{name:14s}: dot={round(dot_val, 3)}, fd={round(fd_val, 3)}")

# Implicit function theorem on F(x, y) = x^2 + 2y^2 - 1.5 = 0
def g_upper(x):
    return np.sqrt((1.5 - x ** 2) / 2.0)

Fx, Fy = 2.0 * a[0], 4.0 * a[1]
print("IFT dy/dx:", round(-Fx / Fy, 3))
y_next = float(g_upper(a[0] + 0.01))
print("y(1.01):", round(y_next, 6), "secant:", round((y_next - a[1]) / 0.01, 3))
fd_y = float((g_upper(a[0] + h) - g_upper(a[0] - h)) / (2.0 * h))
print("central fd dy/dx:", round(fd_y, 6))
print("singular point x:", round(float(np.sqrt(1.5)), 3), "Fy:", 0.0)
```

## Where this shows up in LLMs

Directional derivatives are the scalar case of **Jacobian-vector products** used in forward-mode automatic differentiation and in sharpness-aware training, where optimizers check how fast the loss rises along a worst-case weight perturbation. The implicit function theorem lets training differentiate straight through an equilibrium point or the solution of an inner optimization layer (such as a constrained solver or fixed-point layer) by inverting one Jacobian block at the solution instead of backpropagating through hundreds of unrolled iterations.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "For a differentiable function f with nonzero gradient at a, along which unit vector u is the directional derivative largest?",
      "options": [
        "Any vector perpendicular to the gradient",
        "The unit vector pointing opposite to the gradient",
        "The unit vector pointing in the same direction as the gradient",
        "The first coordinate axis e_1"
      ],
      "answer": 2,
      "explain": "Because D_u f(a) = ||grad f(a)|| cos(theta), the maximum occurs at cos(theta) = 1, when u points along the gradient. A perpendicular vector gives slope zero."
    },
    {
      "q": "In the worked example on f(x, y) = x^2 + 2y^2 at (1, 0.5), what is the slope dy/dx of the level set x^2 + 2y^2 = 1.5?",
      "options": [
        "-1",
        "1",
        "2",
        "0"
      ],
      "answer": 0,
      "explain": "Implicit differentiation gives dy/dx = -F_x / F_y = -2 / 2 = -1. Choosing +1 misses the minus sign from moving F_x to the other side of F_x + F_y (dy/dx) = 0."
    },
    {
      "q": "Why does the gradient always meet a smooth level set at a right angle when the gradient is nonzero?",
      "options": [
        "Because partial derivatives are always equal on a contour",
        "Because every curve stays inside the level set only if f has constant height along it",
        "Because the Hessian matrix is always diagonal",
        "Because f(gamma(t)) is constant, so the chain rule forces grad f(a) . gamma'(0) = 0"
      ],
      "answer": 3,
      "explain": "Differentiating f(gamma(t)) = c gives grad f(a) . gamma'(0) = 0, so the gradient is orthogonal to every tangent vector of the level set. The Hessian need not be diagonal, and partials need not match."
    },
    {
      "q": "What condition in the implicit function theorem fails for x^2 + 2y^2 - 1.5 = 0 at (sqrt(1.5), 0)?",
      "options": [
        "F is not continuous at that point",
        "The partial derivative F_y is zero, so it is not invertible",
        "F(a, b) is not equal to zero",
        "The partial derivative F_x is zero"
      ],
      "answer": 1,
      "explain": "At (sqrt(1.5), 0), F_y = 4y = 0, so we cannot divide by F_y or locally express y as a smooth function of x. F is smooth and equals zero there, and F_x is nonzero."
    }
  ]
}
```
