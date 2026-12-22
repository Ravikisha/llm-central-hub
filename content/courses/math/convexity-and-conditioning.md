---
title: "Convexity and conditioning"
summary: "Convexity guarantees every local minimum is global, while strong convexity and the condition number govern how fast gradient descent converges."
---

Why does [gradient descent](/courses/math/gradient-descent) glide straight to the exact answer on some problems, stall at a poor solution on others, or zig-zag slowly down a narrow valley? Two geometric properties explain most of that behaviour: **convexity** determines whether there are false bottoms, and **conditioning** determines how elongated the bowl is.

Drag left and right in the sketch below to vary the condition number $\kappa$ from $1$ to $20$. The contours show the quadratic bowl $f(x, y) = \frac{1}{2}(x^2 + \kappa y^2)$, starting from $(2, 1)$ with the optimal fixed step size $\eta = 2 / (\kappa + 1)$. At $\kappa = 1$, the contours are circles and descent reaches the minimum in a single step. As $\kappa$ grows, the bowl stretches into a narrow trench and the iterates bounce between the steep walls.

```p5
// @title Conditioning and zig-zagging in gradient descent
// @height 340
// @caption Drag left and right to change kappa from 1 to 20. Higher kappa stretches the bowl and slows convergence.
function sketch(p, size) {
  var kappa = 10;
  var maxSteps = 12;
  function inside() {
    return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height;
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (!inside()) return;
    kappa = p.constrain(p.map(p.mouseX, 24, p.width - 24, 1, 20), 1, 20);
  };
  p.mousePressed = function () {
    if (!inside()) return;
    kappa = p.constrain(p.map(p.mouseX, 24, p.width - 24, 1, 20), 1, 20);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 24, R = p.width - 24, T = 44, B = p.height - 40;
    var cx = (L + R) / 2;
    var cy = (T + B) / 2;
    var sc = Math.min((R - L) / 4.8, (B - T) / 2.8);
    function sx(x) { return cx + x * sc; }
    function sy(y) { return cy - y * sc; }
    function inBox(px, py) {
      return px >= L && px <= R && py >= T && py <= B;
    }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(L, cy, R, cy);
    p.line(cx, T, cx, B);

    // Contour ellipses: x^2 + kappa * y^2 = r2
    var levels = [0.25, 1.0, 2.25, 4.0, 6.25];
    for (var k = 0; k < levels.length; k++) {
      var rx = Math.sqrt(levels[k]);
      var ry = Math.sqrt(levels[k] / kappa);
      p.stroke(20, 24, 31, 30);
      p.strokeWeight(1);
      for (var i = 0; i < 90; i++) {
        var a0 = (i / 90) * Math.PI * 2;
        var a1 = ((i + 1) / 90) * Math.PI * 2;
        var x0 = sx(rx * Math.cos(a0)), y0 = sy(ry * Math.sin(a0));
        var x1 = sx(rx * Math.cos(a1)), y1 = sy(ry * Math.sin(a1));
        if (inBox(x0, y0) && inBox(x1, y1)) p.line(x0, y0, x1, y1);
      }
    }

    // Optimal fixed-step gradient descent path
    var eta = 2.0 / (kappa + 1.0);
    var rho = (kappa - 1.0) / (kappa + 1.0);
    var x = 2.0, y = 1.0;
    var pts = [[x, y]];
    for (var s = 0; s < maxSteps; s++) {
      x = x - eta * x;
      y = y - eta * kappa * y;
      pts.push([x, y]);
    }
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    for (var j = 0; j < pts.length - 1; j++) {
      p.line(sx(pts[j][0]), sy(pts[j][1]), sx(pts[j + 1][0]), sy(pts[j + 1][1]));
    }
    p.noStroke();
    p.fill(14, 140, 122);
    p.circle(sx(0), sy(0), 10);
    p.fill(255, 79, 31);
    p.circle(sx(pts[0][0]), sy(pts[0][1]), 9);
    var last = pts[pts.length - 1];
    p.fill(36, 70, 216);
    p.circle(sx(last[0]), sy(last[1]), 8);

    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text(
      "kappa = " + kappa.toFixed(1) +
      "   optimal step = " + eta.toFixed(3) +
      "   contraction rho = " + rho.toFixed(3),
      L, 14
    );
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text(
      "orange: start (2, 1)   cobalt: 12 steps   teal: minimum (0, 0)   drag to change kappa",
      L, p.height - 12
    );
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

## Strong convexity and smoothness

Two curvature bounds quantify how fast gradient descent moves on an open convex set $C$ (with $0 < m \le L$):

- **$m$-strong convexity ($f$ differentiable):** $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^{\top}(\mathbf{y} - \mathbf{x}) + \frac{m}{2}\|\mathbf{y} - \mathbf{x}\|_2^2$ for all $\mathbf{x}, \mathbf{y} \in C$.
- **$L$-smoothness ($f$ differentiable):** $\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\|_2 \le L\|\mathbf{x} - \mathbf{y}\|_2$, which implies $f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^{\top}(\mathbf{y} - \mathbf{x}) + \frac{L}{2}\|\mathbf{y} - \mathbf{x}\|_2^2$.

Here $m$ and $L$ lower- and upper-bound curvature, and $\|\cdot\|_2$ is the Euclidean norm. For $f \in C^2$, both conditions together are equivalent to $m I \preceq \nabla^2 f(\mathbf{x}) \preceq L I$ for all $\mathbf{x} \in C$, where $I$ is the identity matrix.

## Condition number

The **condition number** is the ratio of sharpest to flattest curvature:

$$
\kappa = \frac{L}{m} \ge 1.
$$

For a quadratic $\frac{1}{2}\mathbf{x}^{\top} A \mathbf{x} + \mathbf{b}^{\top}\mathbf{x}$ with symmetric positive definite $A$, $\kappa = \lambda_{\max}(A) / \lambda_{\min}(A)$. At $\kappa = 1$, level sets are spheres; at larger $\kappa$, they are ellipses with semi-axis ratio $\sqrt{\kappa}$. Adding L2 regularisation $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ ($\lambda > 0$) adds $\lambda I$ to the Hessian, cutting $\kappa$ to $(L + \lambda) / (m + \lambda)$.

## Convergence of gradient descent

For fixed-step gradient descent $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta \nabla f(\mathbf{x}_k)$ on $\mathbb{R}^d$ with a minimiser $\mathbf{x}^*$ (Nesterov, *Introductory Lectures on Convex Optimization*, 2004):

**Convex, $L$-smooth.** For $0 < \eta \le 1/L$ and every $k \ge 1$,

$$
f(\mathbf{x}_k) - f(\mathbf{x}^*) \le \frac{\|\mathbf{x}_0 - \mathbf{x}^*\|_2^2}{2 \eta k}.
$$

At $\eta = 1/L$, excess loss falls at the sublinear rate $O(1/k)$.

**Strongly convex, $L$-smooth.** With $0 < m \le L$ and $\eta = 1/L$,

$$
\|\mathbf{x}_k - \mathbf{x}^*\|_2^2 \le \left(1 - \frac{1}{\kappa}\right)^k \|\mathbf{x}_0 - \mathbf{x}^*\|_2^2, \qquad f(\mathbf{x}_k) - f(\mathbf{x}^*) \le \frac{L}{2}\left(1 - \frac{1}{\kappa}\right)^k \|\mathbf{x}_0 - \mathbf{x}^*\|_2^2.
$$

With the optimal step $\eta^* = 2 / (L + m)$, distance shrinks linearly by

$$
\|\mathbf{x}_k - \mathbf{x}^*\|_2 \le \rho^k \|\mathbf{x}_0 - \mathbf{x}^*\|_2, \qquad \rho = \frac{\kappa - 1}{\kappa + 1}.
$$

Steps to shrink relative distance to $\varepsilon$ grow roughly linearly with $\kappa$. [Momentum and Nesterov acceleration](/courses/math/momentum-and-nesterov) improve this dependence toward $\sqrt{\kappa}$.

## The worked example

Compare two illustrative quadratics starting at $\mathbf{x}_0 = (2, 1)$, so $\mathbf{x}^* = (0, 0)$ and $\|\mathbf{x}_0 - \mathbf{x}^*\|_2 = \sqrt{5} \approx 2.236$:

- **Well-conditioned:** $f_1(x, y) = \frac{1}{2}(x^2 + 2y^2)$ has $m = 1$, $L = 2$ and $\kappa = 2$. Optimal step $\eta^* = 2/3 \approx 0.6667$ gives $\rho = 1/3 \approx 0.3333$.
- **Ill-conditioned:** $f_2(x, y) = \frac{1}{2}(x^2 + 10y^2)$ has $m = 1$, $L = 10$ and $\kappa = 10$. Optimal step $\eta^* = 2/11 \approx 0.1818$ gives $\rho = 9/11 \approx 0.8182$.

At step 1 on $f_2$, the gradient is $(2, 10)$, so $\mathbf{x}_1 = (2, 1) - \frac{2}{11}(2, 10) = (1.6364, -0.8182)$, with distance $1.8295$ (exactly $\frac{9}{11}\sqrt{5}$) and loss $4.6860$. The table summarises both runs alongside the $\kappa = 1$ ideal:

| Problem | $\kappa$ | $\eta^*$ | $\rho$ | Step 1 loss | Step 2 loss | Step 10 loss | Steps to dist $\le 0.01$ |
|---|---|---|---|---|---|---|---|
| Spherical | 1 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1 |
| $f_1$ | 2 | 0.6667 | 0.3333 | 0.3333 | 0.0370 | 0.0000 | 5 |
| $f_2$ | 10 | 0.1818 | 0.8182 | 4.6860 | 3.1369 | 0.1265 | 27 |

Adding L2 regularisation $\frac{\lambda}{2}(x^2 + y^2)$ with $\lambda = 2.0$ to $f_2$ changes $m$ to $3.0$ and $L$ to $12.0$. The condition number drops from $10$ to $4.0$, $\rho$ drops from $0.8182$ to $0.6000$, and steps to reach distance $0.01$ drop from $27$ to $11$.

Using the standard step size $\eta = 1/L = 0.1$ on $f_2$ illustrates both convergence bounds. At step 10, the actual squared distance is $0.4863$, well below the strong-convexity bound $5(1 - 0.1)^{10} = 1.7434$, and the actual loss is $0.2432$, well below the convex bound $5 / (2 \cdot 0.1 \cdot 10) = 2.5000$.

Finally, check the chord condition at $x = -1$, $y = 1$, $t = 0.5$: for convex $x^2$, the midpoint value is $0.000 \le 1.000$ (chord); for non-convex $x^4 - 2x^2$, the midpoint value is $0.000 > -1.000$ (chord), violating convexity.

## Try it in Python

This reproduces every number from the worked example, including the saddle-point eigenvalues and chord checks.

```python
import math
import numpy as np

w0 = np.array([2.0, 1.0])
print("=== Optimal step size GD: eta = 2 / (L + m) ===")
for k in [1.0, 2.0, 10.0]:
    m, L = 1.0, k
    eta = 2.0 / (L + m)
    rho = (k - 1.0) / (k + 1.0)
    w = w0.copy()
    print(f"\nkappa = {k:.0f}, eta = {eta:.4f}, rho = {rho:.4f}")
    for step in range(1, 11):
        g = np.array([w[0], k * w[1]])
        w = w - eta * g
        loss = 0.5 * (w[0]**2 + k * w[1]**2)
        dist = float(np.linalg.norm(w))
        if step in (1, 2, 5, 10):
            print(
                f"  step {step:2d}: w = ({w[0]:+.4f}, {w[1]:+.4f}), "
                f"dist = {dist:.4f}, loss = {loss:.4f}"
            )
    w = w0.copy()
    steps_to_tol = 0
    while float(np.linalg.norm(w)) > 0.01 and steps_to_tol < 500:
        g = np.array([w[0], k * w[1]])
        w = w - eta * g
        steps_to_tol += 1
    bound = math.ceil(math.log(0.01 / float(np.linalg.norm(w0))) / math.log(rho)) if rho > 0 else 1
    print(f"  steps to dist <= 0.01: actual = {steps_to_tol}, theoretical bound = {bound}")

print("\n=== Standard step size GD: eta = 1 / L on kappa = 10 ===")
k = 10.0
eta = 1.0 / k
w = w0.copy()
d0_sq = float(np.dot(w0, w0))
for step in range(1, 11):
    w = w - eta * np.array([w[0], k * w[1]])
    loss = 0.5 * (w[0]**2 + k * w[1]**2)
    dist_sq = float(np.dot(w, w))
    sc_bound = ((1.0 - 1.0 / k) ** step) * d0_sq
    cvx_bound = d0_sq / (2.0 * eta * step)
    if step in (1, 5, 10):
        print(
            f"  step {step:2d}: dist^2 = {dist_sq:.4f} (SC bound {sc_bound:.4f}), "
            f"loss = {loss:.4f} (convex bound {cvx_bound:.4f})"
        )

print("\n=== L2 regularisation on f2 (lambda = 2.0) ===")
lam = 2.0
m_reg, L_reg = 1.0 + lam, 10.0 + lam
k_reg = L_reg / m_reg
rho_reg = (k_reg - 1.0) / (k_reg + 1.0)
eta_reg = 2.0 / (L_reg + m_reg)
w = w0.copy()
steps_reg = 0
while float(np.linalg.norm(w)) > 0.01 and steps_reg < 500:
    w = w - eta_reg * np.array([m_reg * w[0], L_reg * w[1]])
    steps_reg += 1
print(
    f"  m_reg = {m_reg:.1f}, L_reg = {L_reg:.1f}, kappa_reg = {k_reg:.1f}, "
    f"eta_reg = {eta_reg:.4f}, rho_reg = {rho_reg:.4f}, steps to 0.01 = {steps_reg}"
)

H_saddle = np.array([[2.0, 0.0], [0.0, -2.0]])
print("\n=== Saddle point g(x, y) = x^2 - y^2 ===")
print("  H eigvals:", np.linalg.eigvalsh(H_saddle).round(3).tolist())

x, y, t = -1.0, 1.0, 0.5
mid = t * x + (1.0 - t) * y
print("\n=== Convexity chord check (x=-1, y=1, t=0.5) ===")
print(f"  x^2: f(mid) = {mid**2:.3f}, chord = {t*x**2 + (1-t)*y**2:.3f}")
print(f"  x^4 - 2x^2: h(mid) = {mid**4 - 2*mid**2:.3f}, chord = {t*(x**4 - 2*x**2) + (1-t)*(y**4 - 2*y**2):.3f}")
```

## Where this shows up in LLMs

Transformer loss surfaces are strongly non-convex, yet conditioning governs almost every practical training choice. Input scaling, residual connections and normalisation layers keep activation scales balanced so the effective Hessian stays better conditioned across depth. Weight decay shifts curvature upward like L2 regularisation, and adaptive optimisers such as [AdamW](/courses/math/adam-and-adamw-derivation) rescale coordinates individually to counter directions with wildly different curvature.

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
      "q": "In the worked example, how did adding L2 regularisation with lambda = 2.0 change f2(x, y) = 0.5(x^2 + 10y^2)?",
      "options": [
        "kappa fell from 10 to 4, and steps to reach distance 0.01 fell from 27 to 11",
        "kappa stayed at 10 because lambda shifts both eigenvalues equally",
        "kappa rose from 10 to 12, slowing convergence",
        "It made the problem non-convex"
      ],
      "answer": 0,
      "explain": "Adding 2.0 to both eigenvalues changes their ratio from 10/1 = 10 to 12/3 = 4. That lowers the contraction factor from 0.8182 to 0.6000 and cuts the required steps from 27 to 11."
    },
    {
      "q": "What is the main difference between the convergence guarantee for a convex L-smooth function and an m-strongly convex L-smooth function?",
      "options": [
        "Neither converges with a constant step size",
        "Strong convexity diverges when eta = 1/L",
        "Strong convexity gives geometric (linear) decay governed by kappa, whereas plain convexity gives O(1/k)",
        "Plain convexity converges in one step"
      ],
      "answer": 2,
      "explain": "A lower curvature bound m > 0 prevents flat valleys, letting the error shrink by a constant factor (1 - 1/kappa) each step rather than decaying only as 1/k."
    }
  ]
}
```
