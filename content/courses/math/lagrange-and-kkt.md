---
title: "Lagrange multipliers and KKT conditions"
summary: "Lagrange multipliers and KKT conditions turn hard boundary constraints into optimality tests by balancing the loss slope against constraint walls."
---

Unconstrained optimization stops wherever the gradient is zero. Many real problems add a wall: probabilities must sum to one, a weight vector must stay inside a fixed radius, or a fine-tuned policy must stay close to a reference model. At the best allowed point, the slope of the loss does not have to be zero, because the wall holds you back.

Drag left and right in the sketch below to change the radius $r$ of the allowed circle. The goal is to get as close as possible to the cobalt target point $(2, 1.5)$ without leaving the circle. Watch the orange solution point, the gradient of the distance loss $\nabla f$, and the outward wall normal $\nabla g$.

```p5
// @title Constrained minimization on a disk
// @height 340
// @caption Drag left and right to shrink or grow the allowed circle radius r.
function sketch(p, size) {
  var r = 1.2;
  var tx = 2.0, ty = 1.5;
  function inside() {
    return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height;
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (!inside()) return;
    r = p.constrain(p.map(p.mouseX, 20, p.width - 20, 0.4, 3.2), 0.4, 3.2);
  };
  p.mousePressed = function () {
    if (!inside()) return;
    r = p.constrain(p.map(p.mouseX, 20, p.width - 20, 0.4, 3.2), 0.4, 3.2);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var topPad = 36;
    var botPad = 34;
    var sidePad = 24;
    var scale = Math.min((p.width - 2 * sidePad) / 7.5, (p.height - topPad - botPad) / 7.0);
    var cx = p.width / 2 - 0.45 * scale;
    var cy = topPad + (p.height - topPad - botPad) / 2 + 0.2 * scale;
    function sx(x) { return cx + x * scale; }
    function sy(y) { return cy - y * scale; }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(20, cy, p.width - 20, cy);
    p.line(cx, topPad, cx, p.height - botPad);
    p.noFill();
    p.stroke(14, 140, 122);
    p.strokeWeight(2.5);
    p.circle(cx, cy, 2 * r * scale);
    var dist = Math.sqrt(tx * tx + ty * ty);
    var active = dist > r;
    var wx = active ? tx * (r / dist) : tx;
    var wy = active ? ty * (r / dist) : ty;
    var lam = active ? (dist / r - 1) : 0;
    // Contour circle passing through solution
    var radF = Math.sqrt((wx - tx) * (wx - tx) + (wy - ty) * (wy - ty));
    if (radF > 0.02) {
      p.stroke(36, 70, 216, 120);
      p.strokeWeight(1.5);
      p.circle(sx(tx), sy(ty), 2 * radF * scale);
    }
    // Draw arrows at solution when active
    if (active) {
      var gx = wx / r, gy = wy / r; // unit outward normal
      p.stroke(14, 140, 122);
      p.strokeWeight(2.5);
      p.line(sx(wx), sy(wy), sx(wx + 0.75 * gx), sy(wy + 0.75 * gy));
      p.stroke(36, 70, 216);
      p.strokeWeight(2.5);
      p.line(sx(wx), sy(wy), sx(wx - 0.75 * gx), sy(wy - 0.75 * gy));
    }
    p.noStroke();
    p.fill(36, 70, 216);
    p.circle(sx(tx), sy(ty), 11);
    p.fill(255, 79, 31);
    p.circle(sx(wx), sy(wy), 12);
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    var status = active ? "active boundary" : "interior (inactive)";
    p.text("r = " + r.toFixed(2) + "   lambda = " + lam.toFixed(2) + "   " + status, 16, 12);
    p.fill(110, 118, 129);
    p.text("cobalt: target (2, 1.5) and grad f   teal: allowed circle and grad g", 16, p.height - 26);
  };
}
```

## The idea

When the target lies outside the circle, you walk toward it until you hit the rim. You cannot slide sideways along the rim to get any closer because, at the optimum, the loss gradient $\nabla f$ points straight back into the circle and the outward wall normal $\nabla g$ points straight out.

That geometric alignment is the whole idea behind **Lagrange multipliers**. The multiplier $\lambda$ measures the pushback from the wall: how tightly the constraint binds.

With an **inequality constraint** $g(\mathbf{w}) \le 0$, there are two possibilities:

- The constraint is **active** ($g(\mathbf{w}^*) = 0$): the optimum sits on the wall, and the wall pushes back ($\lambda \ge 0$).
- The constraint is **inactive** ($g(\mathbf{w}^*) < 0$): the optimum sits strictly inside the allowed region, so the wall does nothing ($\lambda = 0$).

## The Lagrangian and KKT conditions

To minimize $f(\mathbf{w})$ subject to an inequality constraint $g(\mathbf{w}) \le 0$, combine them into one function called the **Lagrangian**:

$$
\mathcal{L}(\mathbf{w}, \lambda) = f(\mathbf{w}) + \lambda\, g(\mathbf{w})
$$

Here $f(\mathbf{w})$ is the objective to minimize, $g(\mathbf{w}) \le 0$ is the constraint, and $\lambda$ is the Lagrange multiplier.

The **Karush-Kuhn-Tucker (KKT)** conditions list four requirements that an optimal point $(\mathbf{w}^*, \lambda^*)$ satisfies under standard regularity assumptions:

1. **Stationarity:** $\nabla_{\mathbf{w}} f(\mathbf{w}^*) + \lambda^* \nabla_{\mathbf{w}} g(\mathbf{w}^*) = \mathbf{0}$. The objective slope and the scaled wall normal cancel.
2. **Primal feasibility:** $g(\mathbf{w}^*) \le 0$. The point is allowed.
3. **Dual feasibility:** $\lambda^* \ge 0$. A wall for $g \le 0$ can only push inward, never pull you outside.
4. **Complementary slackness:** $\lambda^* g(\mathbf{w}^*) = 0$. Either the point touches the wall ($g = 0$) or the multiplier is zero ($\lambda = 0$).

Minimizing $\mathcal{L}(\mathbf{w}, \lambda)$ over $\mathbf{w}$ for a fixed $\lambda \ge 0$ produces the **dual function** $q(\lambda)$. Maximizing $q(\lambda)$ over $\lambda \ge 0$ gives the dual problem, which always provides a lower bound on the true minimum, and matches it exactly for well-behaved convex problems.

For equality constraints $h(\mathbf{w}) = 0$, you add a multiplier term $\nu h(\mathbf{w})$ where $\nu$ may have either sign, because the point must stay on the surface from both sides.

## The worked example

Minimize squared distance to $(2, 1.5)$ inside a disk of radius $r$:

$$
f(x, y) = (x - 2)^2 + (y - 1.5)^2 \quad \text{subject to} \quad g(x, y) = x^2 + y^2 - r^2 \le 0
$$

The gradients are $\nabla f = (2(x - 2),\, 2(y - 1.5))$ and $\nabla g = (2x,\, 2y)$. The unconstrained target $(2, 1.5)$ has norm $\sqrt{4 + 2.25} = 2.5$.

**Case 1: $r = 1$ (active wall).** Because $2.5 > 1$, the target lies outside the circle. Setting stationarity to zero gives $(x - 2) + \lambda x = 0$ and $(y - 1.5) + \lambda y = 0$, so:

$$
(x, y) = \frac{(2, 1.5)}{1 + \lambda}
$$

To sit on the rim $x^2 + y^2 = 1$, we need $2.5 / (1 + \lambda) = 1$, so $\lambda^* = 1.5$ and $\mathbf{w}^* = (0.8, 0.6)$. Check all four KKT rules:

- Stationarity: $\nabla f = (-2.4, -1.8)$ and $\lambda^* \nabla g = 1.5 \cdot (1.6, 1.2) = (2.4, 1.8)$, summing to $(0, 0)$.
- Primal feasibility: $0.8^2 + 0.6^2 - 1^2 = 0 \le 0$.
- Dual feasibility: $\lambda^* = 1.5 \ge 0$.
- Complementary slackness: $1.5 \times 0 = 0$.

The optimal objective value is $f^* = (0.8 - 2)^2 + (0.6 - 1.5)^2 = 2.25$. Notice that the dual function $q(\lambda)$ rises from $0.0$ at $\lambda = 0$, peaks at exactly $2.25$ when $\lambda = 1.5$, and falls to $1.688$ by $\lambda = 3.0$.

**Case 2: $r = 3$ (inactive wall).** Now the target $(2, 1.5)$ sits strictly inside the circle because $g = 6.25 - 9 = -2.75 < 0$. By complementary slackness, $\lambda^* = 0$. Stationarity becomes $\nabla f = (0, 0)$, giving $\mathbf{w}^* = (2, 1.5)$ and $f^* = 0$.

| Radius $r$ | Solution $(x^*, y^*)$ | $\lambda^*$ | $f^*$ | $g^*$ |
|---|---|---|---|---|
| 0.5 | (0.400, 0.300) | 4.000 | 4.000 | 0.000 |
| 1.0 | (0.800, 0.600) | 1.500 | 2.250 | 0.000 |
| 2.0 | (1.600, 1.200) | 0.250 | 0.250 | 0.000 |
| 2.5 | (2.000, 1.500) | 0.000 | 0.000 | 0.000 |
| 3.0 | (2.000, 1.500) | 0.000 | 0.000 | -2.750 |

As $r$ shrinks from $2.0$ to $0.5$, the multiplier grows from $0.250$ to $4.000$: the tighter the wall, the harder it pushes back.

## Try it in Python

This checks all four KKT conditions across five radii and evaluates the dual function for $r = 1$.

```python
import numpy as np

target = np.array([2.0, 1.5])
dist = np.linalg.norm(target)

def f(w): return float(np.sum((w - target) ** 2))
def grad_f(w): return 2.0 * (w - target)
def g(w, r): return float(np.sum(w ** 2) - r ** 2)
def grad_g(w): return 2.0 * w

print(f"target norm: {dist:.3f}")
for r in [0.5, 1.0, 2.0, 2.5, 3.0]:
    if dist <= r:
        w, lam = target.copy(), 0.0
    else:
        w, lam = target * (r / dist), dist / r - 1.0
    stat = grad_f(w) + lam * grad_g(w)
    gv = g(w, r)
    print(f"r={r:.1f}: w=({w[0]:.3f}, {w[1]:.3f}), lam={lam:.3f}, "
          f"f={f(w):.3f}, g={gv:.3f}, stat={np.round(stat, 6)}, lam*g={lam*gv:.4f}")

print("\nDual objective for r = 1.0:")
for lam in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]:
    w_lam = target / (1.0 + lam)
    q = f(w_lam) + lam * g(w_lam, 1.0)
    print(f"  lam={lam:.1f}: w=({w_lam[0]:.3f}, {w_lam[1]:.3f}), q(lam)={q:.3f}")
```

## Where this shows up in LLMs

Equality constraints produce the softmax distribution itself: maximizing entropy subject to probabilities summing to one and matching a target average energy yields the exponential form of softmax. In alignment with reinforcement learning, bounding how far a policy drifts from a reference model using a KL-divergence constraint converts via a Lagrange multiplier into the familiar KL penalty coefficient. Similarly, weight decay corresponds to adding a soft Lagrangian penalty for a norm bound on model parameters.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "When an inequality constraint g(w) <= 0 is strictly inactive at the optimum (g(w*) < 0), what must its Lagrange multiplier be?",
      "options": [
        "Zero",
        "Strictly positive",
        "Strictly negative",
        "Equal to f(w*)"
      ],
      "answer": 0,
      "explain": "Complementary slackness states that lambda * g(w*) = 0. Since g(w*) is nonzero (negative), lambda must be 0, meaning the wall exerts no force."
    },
    {
      "q": "In the worked example with radius r = 1.0, what are the optimal solution and multiplier?",
      "options": [
        "w = (2.0, 1.5), lambda = 0.0",
        "w = (0.4, 0.3), lambda = 4.0",
        "w = (0.8, 0.6), lambda = 1.5",
        "w = (1.6, 1.2), lambda = 0.25"
      ],
      "answer": 2,
      "explain": "Scaling the target (2, 1.5) of norm 2.5 down to radius 1 gives (0.8, 0.6) and lambda = 2.5 / 1.0 - 1 = 1.5. The pair (0.4, 0.3) and 4.0 is for radius 0.5."
    },
    {
      "q": "Why does dual feasibility require lambda >= 0 for an inequality constraint g(w) <= 0?",
      "options": [
        "Because negative multipliers cannot be stored in floating point",
        "Because f(w) is always positive",
        "Because g(w) is always zero at the solution",
        "Because the constraint wall can only push inward against the objective gradient, not pull outward"
      ],
      "answer": 3,
      "explain": "If lambda were negative, the Lagrangian would reward violating the constraint instead of penalizing it. The stationarity balance requires grad f = -lambda grad g, so grad f points into the feasible set while grad g points out."
    },
    {
      "q": "Which KKT value grows as the allowed circle shrinks from radius 2.0 to radius 0.5 in the worked example?",
      "options": [
        "The value of g(w*)",
        "The optimal multiplier lambda*",
        "The residual of stationarity",
        "The product lambda* times g(w*)"
      ],
      "answer": 1,
      "explain": "For r = 2.0, lambda* = 0.250; for r = 1.0, lambda* = 1.500; for r = 0.5, lambda* = 4.000. Both g(w*) and lambda* g(w*) stay equal to zero while the wall is active."
    }
  ]
}
```
