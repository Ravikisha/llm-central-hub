---
title: "Convexity and conditioning"
summary: "Convexity guarantees every local minimum is global, while stationary points and Hessians distinguish minima from saddle points."
---

Why does [gradient descent](/courses/math/gradient-descent) glide straight to the exact answer on some problems, stall at a poor solution on others, or bounce slowly down a narrow valley? Two geometric properties explain most of that behaviour: **convexity** determines whether there are false bottoms, and **conditioning** determines how elongated the bowl is. This lesson covers convexity, global versus local minima and saddle points; [Strong convexity and gradient descent convergence](/courses/math/strong-convexity-and-gd-convergence) continues with curvature bounds, condition numbers and exact convergence rates.

Drag left and right in the sketch below to move the blend weight $t$ from $0$ to $1$ between $x = -1$ and $y = 1$. The teal segment is the chord connecting the two points on the graph, and the orange dot marks the curve at $t x + (1 - t) y$. Click "Switch curve" at top right to toggle between the convex bowl $x^2$ (always on or below the chord) and the non-convex double well $x^4 - 2x^2$ (which bulges above the chord).

```p5
// @title Chord test for convexity
// @height 340
// @caption Drag left and right to move t from 0 to 1. Click "Switch curve" to compare x^2 and x^4 - 2x^2.
function sketch(p, size) {
  var t = 0.5;
  var convex = true;
  var xA = -1.0, xB = 1.0;
  function f(x) {
    return convex ? x * x : x * x * x * x - 2 * x * x;
  }
  function inside() {
    return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height;
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () {
    if (!inside()) return;
    if (p.mouseX >= p.width - 122 && p.mouseY <= 38) {
      convex = !convex;
      return;
    }
    t = p.constrain(p.map(p.mouseX, 52, p.width - 24, 0, 1), 0, 1);
  };
  p.mouseDragged = function () {
    if (!inside()) return;
    t = p.constrain(p.map(p.mouseX, 52, p.width - 24, 0, 1), 0, 1);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 52, R = p.width - 24, T = 48, B = p.height - 42;
    var xMin = -1.5, xMax = 1.5, yMin = -1.4, yMax = 2.4;
    function X(x) { return L + ((x - xMin) / (xMax - xMin)) * (R - L); }
    function Y(y) { return B - ((y - yMin) / (yMax - yMin)) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var gy = -1; gy <= 2; gy++) p.line(L, Y(gy), R, Y(gy));
    p.stroke(20, 24, 31);
    p.line(L, Y(0), R, Y(0));
    p.line(X(0), T, X(0), B);

    // Curve (cobalt)
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.noFill();
    p.beginShape();
    for (var i = 0; i <= 120; i++) {
      var xx = xMin + (i / 120) * (xMax - xMin);
      p.vertex(X(xx), Y(p.constrain(f(xx), yMin, yMax)));
    }
    p.endShape();

    // Chord between xA and xB (teal)
    var yA = f(xA), yB = f(xB);
    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    p.line(X(xA), Y(yA), X(xB), Y(yB));

    // Active convex combination point
    var xm = t * xA + (1 - t) * xB;
    var yCurve = f(xm);
    var yChord = t * yA + (1 - t) * yB;
    p.stroke(255, 79, 31);
    p.strokeWeight(1.5);
    p.line(X(xm), Y(yCurve), X(xm), Y(yChord));

    p.noStroke();
    p.fill(14, 140, 122);
    p.circle(X(xA), Y(yA), 7);
    p.circle(X(xB), Y(yB), 7);
    p.circle(X(xm), Y(yChord), 8);
    p.fill(255, 79, 31);
    p.circle(X(xm), Y(yCurve), 9);

    // Toggle button
    p.stroke(20, 24, 31, 30);
    p.fill(250, 250, 251);
    p.rect(p.width - 118, 8, 98, 24, 4);
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.CENTER, p.CENTER);
    p.text("Switch curve", p.width - 69, 20);

    var ok = yCurve <= yChord + 1e-6;
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text(
      (convex ? "x^2" : "x^4 - 2x^2") +
      "   t = " + t.toFixed(2) +
      "   curve " + yCurve.toFixed(2) +
      " vs chord " + yChord.toFixed(2) +
      (ok ? " (below)" : " (above!)"),
      L, 12
    );
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (var yl = -1; yl <= 2; yl++) p.text(yl, L - 8, Y(yl));
    p.textAlign(p.CENTER, p.TOP);
    p.text("-1", X(-1), B + 6);
    p.text("0", X(0), B + 6);
    p.text("1", X(1), B + 6);
    p.text("cobalt: curve   teal: chord   orange: f(t x + (1 - t) y)", (L + R) / 2, B + 23);
  };
}
```

## Convex sets and functions

A set $C \subseteq \mathbb{R}^d$ is **convex** if for all $\mathbf{x}, \mathbf{y} \in C$ and $t \in [0, 1]$, the segment point $t\mathbf{x} + (1 - t)\mathbf{y}$ stays in $C$. A ball, a box and $\mathbb{R}^d$ are convex; a hollow ring is not.

A function $f : C \to \mathbb{R}$ on a convex set $C$ is **convex** if its chord lies on or above its graph:

$$
f\big(t\mathbf{x} + (1 - t)\mathbf{y}\big) \le t f(\mathbf{x}) + (1 - t) f(\mathbf{y})
$$

for all $\mathbf{x}, \mathbf{y} \in C$ and $t \in [0, 1]$. It is **strictly convex** if the inequality is strict for $\mathbf{x} \neq \mathbf{y}$ and $t \in (0, 1)$.

For smoother $f$ on an open convex set $C$, two tests are easier to check (Boyd and Vandenberghe, *Convex Optimization*, 2004):

- **First-order condition ($f$ differentiable):** $f$ is convex iff $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^{\top}(\mathbf{y} - \mathbf{x})$ for all $\mathbf{x}, \mathbf{y} \in C$. Every tangent plane sits beneath the graph.
- **Second-order condition ($f \in C^2$):** $f$ is convex iff the Hessian satisfies $\nabla^2 f(\mathbf{x}) \succeq 0$ for all $\mathbf{x} \in C$, meaning all eigenvalues are non-negative (see [Positive definite matrices and covariance](/courses/math/positive-definite-and-covariance)).

Here $\nabla f(\mathbf{x})$ is the gradient and $\nabla^2 f(\mathbf{x})$ is the symmetric $d \times d$ matrix of second partial derivatives.

## Convex versus non-convex objectives

Linear regression, logistic regression and L2-regularised linear models are convex. Non-negative sums and affine compositions preserve convexity, so quadratic penalties keep these objectives bowl-shaped.

Neural networks are **non-convex**. Composing nonlinear activations and multiplying weight matrices breaks the chord condition, creating multiple basins, plateaus and symmetries (swapping two hidden neurons leaves the loss unchanged). Convex theory still guides deep learning because smooth losses look locally quadratic, as in [Taylor series and approximations](/courses/math/taylor-series-and-approximations).

## Local minima, global minima and saddle points

On $C$, $\mathbf{x}^*$ is a **global minimum** if $f(\mathbf{x}^*) \le f(\mathbf{x})$ for all $\mathbf{x} \in C$, and a **local minimum** if this holds within some ball $\|\mathbf{x} - \mathbf{x}^*\|_2 < r$. For differentiable $f$ on an open set, $\nabla f(\mathbf{x}) = \mathbf{0}$ marks a **stationary point**: a minimum, maximum or **saddle point** (curving up in some directions and down in others).

**Convex optimality theorem.** For convex $f$ on a convex set $C$, every local minimum is global. If $f$ is differentiable on an open convex set $C$, then $\nabla f(\mathbf{x}^*) = \mathbf{0}$ is necessary and sufficient for global optimality. Strict convexity makes any global minimum unique.

For non-convex $f \in C^2$ at a stationary point $\mathbf{x}^*$, the **second-derivative test** uses $\nabla^2 f(\mathbf{x}^*)$: positive definite ($\succ 0$) gives a strict local minimum; indefinite (both positive and negative eigenvalues) gives a saddle point. For $g(x, y) = x^2 - y^2$, $(0, 0)$ has gradient $(0, 0)$ and Hessian $\operatorname{diag}(2, -2)$, making it a saddle point. In high dimensions, requiring every eigenvalue to be positive makes saddle points far more common than isolated poor local minima.

## The worked example

Two quick checks verify the saddle-point and chord tests in Python:

- **Saddle point.** For $g(x, y) = x^2 - y^2$, the Hessian at $(0, 0)$ is $\operatorname{diag}(2, -2)$. Its eigenvalues are $-2.0$ and $2.0$ (opposite signs), confirming an indefinite Hessian and therefore a saddle point.
- **Chord check.** Evaluate at $x = -1$, $y = 1$ and $t = 0.5$ (midpoint $0$). For convex $x^2$, the midpoint value is $0.000 \le 1.000$ (chord). For non-convex $x^4 - 2x^2$, the midpoint value is $0.000 > -1.000$ (chord), violating convexity.

## Try it in Python

This reproduces the saddle-point eigenvalues and the chord checks above.

```python
import numpy as np

H_saddle = np.array([[2.0, 0.0], [0.0, -2.0]])
print("=== Saddle point g(x, y) = x^2 - y^2 ===")
print("  H eigvals:", np.linalg.eigvalsh(H_saddle).round(3).tolist())

x, y, t = -1.0, 1.0, 0.5
mid = t * x + (1.0 - t) * y
print("\n=== Convexity chord check (x=-1, y=1, t=0.5) ===")
print(f"  x^2: f(mid) = {mid**2:.3f}, chord = {t*x**2 + (1-t)*y**2:.3f}")
print(f"  x^4 - 2x^2: h(mid) = {mid**4 - 2*mid**2:.3f}, chord = {t*(x**4 - 2*x**2) + (1-t)*(y**4 - 2*y**2):.3f}")
```

## Where this shows up in LLMs

Transformer loss surfaces are strongly non-convex, with many symmetries and saddle points where the gradient vanishes without reaching a minimum. Even so, smooth basins behave locally like convex bowls. Next, [Strong convexity and gradient descent convergence](/courses/math/strong-convexity-and-gd-convergence) shows how curvature bounds and the condition number control training speed in those bowls.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "For a differentiable convex function on an open convex set, what does grad f(x*) = 0 guarantee?",
      "options": [
        "x* could still be a saddle point",
        "x* is a global minimum",
        "x* is a local maximum",
        "The condition number equals 1"
      ],
      "answer": 1,
      "explain": "Convexity forces the tangent plane at x* to sit below the entire graph. A zero gradient gives a flat tangent plane, so f(y) >= f(x*) for every y in the domain."
    },
    {
      "q": "A stationary point has Hessian eigenvalues +2 and -2. How is it classified?",
      "options": [
        "Strict local minimum",
        "Strict local maximum",
        "Global minimum",
        "Saddle point"
      ],
      "answer": 3,
      "explain": "One positive and one negative eigenvalue mean the Hessian is indefinite: the function curves upward in one direction and downward in the other, like g(x, y) = x^2 - y^2."
    },
    {
      "q": "In the chord check at x = -1, y = 1 and t = 0.5, why does h(x) = x^4 - 2x^2 fail the convexity test?",
      "options": [
        "Its midpoint value 0.000 is strictly greater than its chord value -1.000",
        "Its midpoint value 0.000 is less than its chord value 1.000",
        "Because h(-1) and h(1) are negative",
        "Because t = 0.5 is not allowed in the definition of convexity"
      ],
      "answer": 0,
      "explain": "Convexity requires f(t x + (1 - t) y) <= t f(x) + (1 - t) f(y) for all x, y and t in [0, 1]. Here 0.000 > -1.000, so the curve sits above its chord."
    }
  ]
}
```
