---
title: "Taylor series and approximations"
summary: "Taylor's theorem replaces a smooth curve with a polynomial built from local derivatives, explaining linear steps, curvature corrections and why small learning rates work."
---

Most functions inside a neural network, such as exponentials, logarithms and loss surfaces, bend in ways that make exact algebra awkward. Zoom in closely on any smooth curve, though, and it looks flat like a straight line. Zoom slightly further out, and it looks like a parabola. Taylor series turn that geometric fact into a recipe for approximating any smooth function using only its derivatives at one point.

Drag left and right in the sketch below to change the polynomial degree $n$ from 0 to 5. The cobalt curve is the true function $e^x$, the signal-orange curve is its Taylor polynomial $P_n(x)$ centered at $x_0 = 0$, and the vertical gap at $x = 1.5$ shows the approximation error shrinking as more terms are added.

```p5
// @title Taylor polynomials approximating e^x around x = 0
// @height 340
// @caption Drag left and right to change the polynomial degree from 0 to 5. Watch the gap at x = 1.5 shrink.
function sketch(p, size) {
  var deg = 1;
  var xMin = -2.2, xMax = 2.4;
  var yMin = -0.5, yMax = 7.5;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      deg = Math.round(p.constrain(p.map(p.mouseX, 50, p.width - 50, 0, 5), 0, 5));
    }
  };

  function fact(k) {
    var r = 1;
    for (var i = 2; i <= k; i++) { r *= i; }
    return r;
  }

  function taylorExp(x, n) {
    var s = 0;
    for (var k = 0; k <= n; k++) { s += Math.pow(x, k) / fact(k); }
    return s;
  }

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 52, R = p.width - 24, T = 26, B = p.height - 44;
    function X(x) { return L + ((x - xMin) / (xMax - xMin)) * (R - L); }
    function Y(y) { return B - ((y - yMin) / (yMax - yMin)) * (B - T); }

    // Grid and axes
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 7; g += 2) { p.line(L, Y(g), R, Y(g)); }
    for (var gx = -2; gx <= 2; gx += 1) { p.line(X(gx), T, X(gx), B); }
    p.stroke(20, 24, 31);
    p.line(L, Y(0), R, Y(0));
    p.line(X(0), T, X(0), B);

    // Axis ticks
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 6; g += 2) { p.text(g, L - 8, Y(g)); }
    p.textAlign(p.CENTER, p.TOP);
    for (gx = -2; gx <= 2; gx += 1) { p.text(gx, X(gx), Y(0) + 6); }

    // True e^x curve (cobalt)
    p.noFill();
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.beginShape();
    for (var x = xMin; x <= xMax; x += 0.05) {
      var yv = Math.exp(x);
      if (yv <= yMax + 0.5) { p.vertex(X(x), Y(yv)); }
    }
    p.endShape();

    // Taylor polynomial (signal)
    p.stroke(255, 79, 31);
    p.strokeWeight(2.5);
    p.beginShape();
    for (x = xMin; x <= xMax; x += 0.05) {
      var pv = taylorExp(x, deg);
      if (pv >= yMin - 0.5 && pv <= yMax + 0.5) { p.vertex(X(x), Y(pv)); }
    }
    p.endShape();

    // Error segment at x = 1.5
    var qx = 1.5;
    var trueQ = Math.exp(qx);
    var approxQ = taylorExp(qx, deg);
    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    p.line(X(qx), Y(trueQ), X(qx), Y(p.constrain(approxQ, yMin, yMax)));
    p.noStroke();
    p.fill(36, 70, 216);
    p.circle(X(qx), Y(trueQ), 8);
    p.fill(255, 79, 31);
    p.circle(X(qx), Y(p.constrain(approxQ, yMin, yMax)), 8);

    // Center marker
    p.fill(20, 24, 31);
    p.circle(X(0), Y(1), 7);

    // Legend / readout
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("Degree n = " + deg + " (drag left/right)", L + 12, T + 4);
    p.fill(36, 70, 216);
    p.text("e^x at 1.5 = " + trueQ.toFixed(3), L + 12, T + 28);
    p.fill(255, 79, 31);
    p.text("P_" + deg + "(1.5) = " + approxQ.toFixed(3), L + 12, T + 50);
    p.fill(14, 140, 122);
    p.text("abs error = " + Math.abs(trueQ - approxQ).toFixed(3), L + 12, T + 72);
  };
}
```

## The idea

A Taylor polynomial matches a function at a chosen anchor point $x_0$ one feature at a time:

- **Degree 0** matches the height $f(x_0)$: a flat constant.
- **Degree 1** also matches the slope $f'(x_0)$: the tangent line.
- **Degree 2** also matches the curvature $f''(x_0)$: the best-fitting parabola.
- Higher degrees match the rate of change of the curvature, and so on.

Each extra term multiplies by $(x - x_0)^n / n!$. When the step $|x - x_0|$ is small, raising it to higher powers makes the remainder shrink rapidly, so a linear or quadratic approximation works very well nearby. When the step is large, the polynomial bends away from the true curve, which is the same reason a large learning rate can overshoot a loss valley.

## The formulas

For a smooth scalar function $f$ expanded around anchor point $x_0$:

$$
P_n(x) = \sum_{k=0}^{n} \frac{f^{(k)}(x_0)}{k!} (x - x_0)^k
$$

Here $f^{(k)}(x_0)$ is the $k$-th derivative of $f$ evaluated at $x_0$, $k!$ is $k$ factorial, and $(x - x_0)$ is the displacement from the anchor.

In multiple dimensions, a loss function $L(\mathbf{w})$ expanded around current weights $\mathbf{w}_0$ up to second order reads:

$$
L(\mathbf{w}_0 + \Delta \mathbf{w}) \approx L(\mathbf{w}_0) + \nabla L(\mathbf{w}_0)^{\top} \Delta \mathbf{w} + \frac{1}{2} \Delta \mathbf{w}^{\top} H(\mathbf{w}_0) \Delta \mathbf{w}
$$

Here $\Delta \mathbf{w}$ is the weight update vector, $\nabla L(\mathbf{w}_0)$ is the gradient (all first derivatives), and $H(\mathbf{w}_0)$ is the Hessian matrix (all second derivatives). Gradient descent drops the Hessian term and steps along $-\nabla L$; Newton's method keeps the Hessian term and jumps straight to the bottom of the local parabola.

## The worked example

First, approximate $f(x) = e^x$ around $x_0 = 0$ and evaluate at $x = 0.5$. Because every derivative of $e^x$ equals $1$ at $x_0 = 0$, the term added at degree $k$ is simply $0.5^k / k!$. The true value is $e^{0.5} \approx 1.648721$.

| Degree $n$ | Added term | $P_n(0.5)$ | Absolute error |
|---|---|---|---|
| 0 | $1.000000$ | $1.000000$ | $0.648721$ |
| 1 | $0.500000$ | $1.500000$ | $0.148721$ |
| 2 | $0.125000$ | $1.625000$ | $0.023721$ |
| 3 | $0.020833$ | $1.645833$ | $0.002888$ |
| 4 | $0.002604$ | $1.648438$ | $0.000284$ |

Each added term cuts the error by roughly a factor of five to ten at $x = 0.5$.

Next, apply a second-order Taylor approximation to the softplus activation $s(x) = \ln(1 + e^x)$ around $x_0 = 0$. We have $s(0) = \ln 2 \approx 0.6931$, first derivative $s'(0) = \sigma(0) = 0.5$, and second derivative $s''(0) = \sigma(0)(1 - \sigma(0)) = 0.25$. Dividing $0.25$ by $2!$ gives $0.125$, so:

$$
s(x) \approx \ln 2 + 0.5x + 0.125x^2
$$

At $x = 0.5$, the true softplus is $0.9741$ and the parabola gives $0.9744$ (error $0.0003$). At $x = 1.0$, true is $1.3133$ and parabola is $1.3181$ (error $0.0049$). By $x = 2.0$, the error grows to $0.0662$ as the parabola bends away from softplus's linear tail.

Finally, minimize $f(w) = e^w - 2w$ (true minimum at $w^* = \ln 2 \approx 0.6931$, $f(w^*) \approx 0.6137$) starting from $w_0 = 0$. There $f(0) = 1.0$, $f'(0) = -1.0$ and $f''(0) = 1.0$. One Newton step sets $w_1 = w_0 - f'(0)/f''(0) = 1.0$, lowering the loss to $0.7183$. A gradient descent step with learning rate $0.5$ moves to $w_1 = 0.5$, lowering the loss to $0.6487$.

## Code

This script reproduces the $e^{0.5}$ table, the softplus quadratic fit and the one-step comparison between Newton and gradient descent.

```python
import math

x = 0.5
true_val = math.exp(x)
print(f"e^0.5 true = {true_val:.6f}")

partial = 0.0
for n in range(5):
    term = (x ** n) / math.factorial(n)
    partial += term
    print(f"degree {n}: term={term:.6f}, P_{n}(0.5)={partial:.6f}, err={abs(true_val - partial):.6f}")

print("\nSoftplus vs degree-2 Taylor around 0:")
for z in (0.0, 0.5, 1.0, 2.0):
    tv = math.log(1.0 + math.exp(z))
    av = math.log(2.0) + 0.5 * z + 0.125 * z * z
    print(f"x={z}: true={tv:.4f}, T2={av:.4f}, err={abs(tv - av):.4f}")

print("\nOptimising f(w) = e^w - 2w from w0 = 0:")
w0 = 0.0
f = lambda w: math.exp(w) - 2.0 * w
grad = math.exp(w0) - 2.0
hess = math.exp(w0)
w_star = math.log(2.0)
w_newton = w0 - grad / hess
w_gd = w0 - 0.5 * grad
print(f"true min w*={w_star:.4f}, f(w*)={f(w_star):.4f}")
print(f"w0=0: f={f(w0):.4f}, f'={grad:.4f}, f''={hess:.4f}")
print(f"Newton w1={w_newton:.4f}, f(w1)={f(w_newton):.4f}")
print(f"GD(0.5) w1={w_gd:.4f}, f(w1)={f(w_gd):.4f}")
```

## Where this shows up in LLMs

Every step of gradient descent rests on a first-order Taylor expansion: moving a tiny distance along the negative gradient is guaranteed to lower the loss, while stepping too far breaks the linear assumption and causes divergence. Second-order optimisers, trust-region rules and natural gradient methods keep the quadratic term to account for curvature across parameters. Local Taylor reasoning also justifies fast approximations of smooth activations and safe small-argument branches inside log-sum-exp and softmax implementations.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the Taylor approximation of e^x around 0, why does the degree-2 term divide by 2! = 2?",
      "options": [
        "Because the derivative of x^2 brings down a factor of 2, so dividing by 2! makes P_2''(0) match f''(0)",
        "Because e^x is an even function",
        "To keep the approximation below the true curve",
        "Because x = 0.5 equals 1/2"
      ],
      "answer": 0,
      "explain": "Differentiating (f''(0)/2!) * x^2 twice leaves f''(0) exactly. Without dividing by k!, the k-th derivative of the polynomial would be k! times too large."
    },
    {
      "q": "Using the worked example for e^0.5, what is the degree-2 Taylor approximation P_2(0.5)?",
      "options": ["1.500", "1.646", "1.625", "1.648"],
      "answer": 2,
      "explain": "Adding the degree 0, 1 and 2 terms gives 1.0 + 0.5 + (0.5^2)/2 = 1.0 + 0.5 + 0.125 = 1.625."
    },
    {
      "q": "Why did the quadratic approximation to softplus have a larger error at x = 2.0 than at x = 0.5?",
      "options": [
        "Softplus is undefined at x = 2.0",
        "The approximation is anchored at x = 0, and higher-order error grows quickly as |x - x_0| increases",
        "The first derivative of softplus is negative at x = 2.0",
        "The parabola was computed with the wrong sign"
      ],
      "answer": 1,
      "explain": "Taylor polynomials are local. Higher-order remainder terms scale with |x - x_0|^3 and beyond, so the fit degrades as you move away from the anchor point."
    },
    {
      "q": "How does gradient descent relate to the multivariate Taylor expansion of the loss L(w)?",
      "options": [
        "It computes all derivatives up to degree 4",
        "It replaces the gradient with the identity matrix",
        "It matches the loss exactly for any step size",
        "It uses only the first-order (linear) term, so it stays reliable only for small steps"
      ],
      "answer": 3,
      "explain": "Gradient descent ignores the Hessian curvature term. Because the linear model diverges from the curved loss for large steps, the learning rate must remain small."
    }
  ]
}
```
