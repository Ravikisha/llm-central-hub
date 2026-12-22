---
title: "Dynamical systems"
summary: "State spaces, flows, fixed points, linearisation, and eigenvalues explain when continuous and discrete rules settle, oscillate, or diverge."
---

A dynamical system maps the current state to the next state. It can tick discretely, like a recurrent network, or continuously, as in [Differential equations from first principles](/courses/math/differential-equations-intro). Trajectory geometry reveals when systems settle, oscillate, or diverge. This lesson covers state spaces, fixed points and linearisation; [Limit cycles, chaos and neural ODEs](/courses/math/limit-cycles-chaos-and-neural-odes) continues with periodic loops, sensitivity to initial conditions and deep-learning connections.

Drag left and right in the sketch below to vary the damping parameter $\gamma$ from $-0.6$ to $2.4$ for the damped oscillator $\dot{x} = y$, $\dot{y} = -x - \gamma y$. The faint grey dashes show the vector field, the cobalt curve traces a trajectory from the orange starting point, and the origin changes colour from orange (unstable) to teal (stable) as $\gamma$ crosses zero. Watch the eigenvalues flip sign as the spiral turns inward, then stops oscillating at $\gamma = 2$.

```p5
// @title Phase portrait of a damped linear oscillator
// @height 360
// @caption Drag left and right to change damping gamma from -0.6 to 2.4. Click inside the plot to pick a starting state.
function sketch(p, size) {
  var gamma = 0.6;
  var x0 = 1.1;
  var y0 = 0.2;
  var lim = 2.0;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateGamma() {
    gamma = p.constrain(p.map(p.mouseX, 44, p.width - 24, -0.6, 2.4), -0.6, 2.4);
  }
  p.mousePressed = function () {
    if (p.mouseX < 0 || p.mouseX > p.width || p.mouseY < 0 || p.mouseY > p.height) {
      return;
    }
    var L = 44, R = p.width - 24, T = 44, B = p.height - 38;
    if (p.mouseX >= L && p.mouseX <= R && p.mouseY >= T && p.mouseY <= B) {
      var nx = p.map(p.mouseX, L, R, -lim, lim);
      var ny = p.map(p.mouseY, B, T, -lim, lim);
      if (Math.hypot(nx, ny) > 0.15) {
        x0 = nx;
        y0 = ny;
      }
    }
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateGamma();
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 44, R = p.width - 24, T = 44, B = p.height - 38;
    function X(x) { return L + ((x + lim) / (2 * lim)) * (R - L); }
    function Y(y) { return B - ((y + lim) / (2 * lim)) * (B - T); }

    // Vector field
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var i = 0; i <= 10; i++) {
      for (var j = 0; j <= 8; j++) {
        var gx = -lim + (i / 10) * (2 * lim);
        var gy = -lim + (j / 8) * (2 * lim);
        var vx = gy;
        var vy = -gx - gamma * gy;
        var m = Math.hypot(vx, vy);
        if (m > 0.01) {
          var sx = (vx / m) * 0.11;
          var sy = (vy / m) * 0.11;
          p.line(X(gx - sx), Y(gy - sy), X(gx + sx), Y(gy + sy));
        }
      }
    }

    // Axes
    p.line(L, Y(0), R, Y(0));
    p.line(X(0), T, X(0), B);

    // RK4 trajectory
    var x = x0, y = y0, h = 0.05;
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.noFill();
    p.beginShape();
    for (var k = 0; k < 220; k++) {
      if (Math.abs(x) > lim * 1.15 || Math.abs(y) > lim * 1.15) {
        break;
      }
      p.vertex(X(p.constrain(x, -lim, lim)), Y(p.constrain(y, -lim, lim)));
      var k1x = y, k1y = -x - gamma * y;
      var k2x = y + 0.5 * h * k1y, k2y = -(x + 0.5 * h * k1x) - gamma * (y + 0.5 * h * k1y);
      var k3x = y + 0.5 * h * k2y, k3y = -(x + 0.5 * h * k2x) - gamma * (y + 0.5 * h * k2y);
      var k4x = y + h * k3y, k4y = -(x + h * k3x) - gamma * (y + h * k3y);
      x += (h / 6) * (k1x + 2 * k2x + 2 * k3x + k4x);
      y += (h / 6) * (k1y + 2 * k2y + 2 * k3y + k4y);
    }
    p.endShape();

    p.noStroke();
    if (gamma > 0.03) {
      p.fill(14, 140, 122);
    } else if (gamma < -0.03) {
      p.fill(255, 79, 31);
    } else {
      p.fill(110, 118, 129);
    }
    p.circle(X(0), Y(0), 10);
    p.fill(255, 79, 31);
    p.circle(X(x0), Y(y0), 8);

    // Label eigenvalues and regime
    var disc = gamma * gamma - 4;
    var eigText = "";
    if (disc < 0) {
      eigText = (-gamma / 2).toFixed(2) + " +- " + (Math.sqrt(-disc) / 2).toFixed(2) + "i";
    } else {
      var l1 = (-gamma + Math.sqrt(disc)) / 2;
      var l2 = (-gamma - Math.sqrt(disc)) / 2;
      eigText = l1.toFixed(2) + ", " + l2.toFixed(2);
    }
    var regime = gamma < -0.03 ? "unstable focus" : (gamma > 2 ? "stable node" : (gamma > 0.03 ? "stable focus" : "center"));
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("gamma = " + gamma.toFixed(2) + "   (" + regime + ")", L, 10);
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("eigs: " + eigText, R, 10);
    p.textAlign(p.CENTER, p.TOP);
    p.text("position x", (L + R) / 2, B + 12);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text("y", L - 10, (T + B) / 2);
  };
}
```

## State and flows

The **state** $\mathbf{x} \in \mathbb{R}^d$ holds all numbers needed to determine the future evolution uniquely. The space of all possible states is the **state space** (or phase space). An autonomous dynamical system takes one of two forms:

$$
\mathbf{x}_{k+1} = F(\mathbf{x}_k) \quad \text{(discrete time)}, \qquad \frac{d\mathbf{x}}{dt} = f(\mathbf{x}) \quad \text{(continuous time)}
$$

Here $F : \mathbb{R}^d \to \mathbb{R}^d$ is an update map applied at integer steps $k$, and $f : \mathbb{R}^d \to \mathbb{R}^d$ is a velocity vector field assigning a direction to every point. Autonomous means the rule does not depend explicitly on time $t$.

For a continuous system whose vector field $f$ is locally Lipschitz (smooth enough that trajectories cannot split), the Picard-Lindelöf theorem guarantees a unique solution through every initial state $\mathbf{x}_0$. The **flow** $\Phi_t(\mathbf{x}_0)$ maps a starting state $\mathbf{x}_0$ to the state reached after time $t$. Whenever trajectories exist for all times, the flow obeys two group laws:

$$
\Phi_0(\mathbf{x}) = \mathbf{x}, \qquad \Phi_{t+s}(\mathbf{x}) = \Phi_t(\Phi_s(\mathbf{x}))
$$

Here $t$ and $s$ are elapsed times. Advancing by $s$ and then by $t$ lands in the exact same spot as advancing once by $t + s$. Plotting trajectories for many starting points gives a **phase portrait**, like the sketch above.

## Fixed points and stability

A **fixed point** (equilibrium) $\mathbf{x}^*$ stays put forever: $f(\mathbf{x}^*) = \mathbf{0}$ in continuous time, or $F(\mathbf{x}^*) = \mathbf{x}^*$ in discrete time. Finding fixed points tells you where a system can rest; **stability** tells you whether nearby states stay close or run away:

- **Lyapunov stable:** for every $\varepsilon > 0$, there exists $\delta > 0$ such that starting within $\|\mathbf{x}_0 - \mathbf{x}^*\| < \delta$ keeps $\|\mathbf{x}(t) - \mathbf{x}^*\| < \varepsilon$ for all $t \ge 0$.
- **Asymptotically stable:** Lyapunov stable, and nearby trajectories actually converge to the fixed point: $\lim_{t \to \infty} \mathbf{x}(t) = \mathbf{x}^*$.
- **Unstable:** not Lyapunov stable; some arbitrarily close perturbations move away beyond a fixed distance.

A frictionless pendulum swinging around the bottom is Lyapunov stable (it stays nearby on closed loops) without being asymptotically stable. Adding friction makes the bottom asymptotically stable.

## Linearisation and eigenvalues

Near a smooth fixed point $\mathbf{x}^*$, let $\mathbf{u} = \mathbf{x} - \mathbf{x}^*$ be a small perturbation. A first-order expansion (see [Taylor series and approximations](/courses/math/taylor-series-and-approximations) and [Matrix calculus and Jacobians](/courses/math/matrix-calculus-and-jacobians)) keeps only the Jacobian matrix $J = Df(\mathbf{x}^*)$:

$$
\dot{\mathbf{u}} \approx J\mathbf{u} \quad \text{(continuous)}, \qquad \mathbf{u}_{k+1} \approx J\mathbf{u}_k \quad \text{(discrete)}
$$

Here $J$ is the $d \times d$ matrix of partial derivatives $\partial f_i / \partial x_j$ evaluated at $\mathbf{x}^*$ (or $\partial F_i / \partial x_j$ for discrete maps). Because linear systems evolve along the eigenvectors of $J$ (see [Eigenvectors and what they keep](/courses/math/eigenvectors)), each eigenvalue $\lambda$ controls growth or decay:

- **Continuous time ($\dot{\mathbf{u}} = J\mathbf{u}$):** modes scale like $e^{\lambda t}$. The fixed point is asymptotically stable if $\operatorname{Re}(\lambda_i) < 0$ for every eigenvalue, and unstable if any eigenvalue has $\operatorname{Re}(\lambda_i) > 0$.
- **Discrete time ($\mathbf{u}_{k+1} = J\mathbf{u}_k$):** modes scale like $\lambda^k$. The fixed point is asymptotically stable if $|\lambda_i| < 1$ for every eigenvalue, and unstable if any eigenvalue has $|\lambda_i| > 1$.

In two continuous dimensions, the eigenvalue pattern classifies every generic equilibrium: two negative real eigenvalues form a **stable node**, opposite-sign real eigenvalues form a **saddle**, complex conjugates with negative real part form a **stable focus** (inward spiral), positive real part gives an **unstable focus** (outward spiral), and purely imaginary eigenvalues give a **center** (closed ellipses).

> **Hartman-Grobman theorem.** Assume $f$ is $C^1$ near a fixed point $\mathbf{x}^*$. If $\mathbf{x}^*$ is **hyperbolic**, meaning no eigenvalue of $J = Df(\mathbf{x}^*)$ has $\operatorname{Re}(\lambda) = 0$ (or, in discrete time, no eigenvalue has $|\lambda| = 1$ or $\lambda = 0$), then the nonlinear system near $\mathbf{x}^*$ is topologically conjugate to its linearisation: it preserves the exact qualitative picture of spirals, nodes, and saddles.

When an eigenvalue lies on the boundary ($\operatorname{Re}(\lambda) = 0$, such as the center at $\gamma = 0$), linearisation is inconclusive: higher-order nonlinear terms can turn a linear center into a slow inward or outward spiral.

## The worked example

One small calculation (verified in Python) illustrates these stability regimes:

**Damped oscillator ($\dot{x} = y$, $\dot{y} = -x - \gamma y$).** Here $J = \begin{pmatrix} 0 & 1 \\ -1 & -\gamma \end{pmatrix}$ has trace $-\gamma$ and determinant $1$. At $\gamma = 0.6$, eigenvalues $-0.3000 \pm 0.9539i$ form a stable focus; RK4 from $(1, 0)$ to $t = 5$ gives $x = -0.0573$, $y = 0.2335$, $r = 0.2404$ (near the decay factor $e^{-1.5} = 0.2231$). At $\gamma = -0.6$, eigenvalues $+0.3000 \pm 0.9539i$ form an unstable focus and $r$ grows to $4.9767$.

## Try it in Python

This script checks the oscillator eigenvalues and RK4 integration.

```python
import math
import numpy as np

# Damped linear oscillator: x' = y, y' = -x - gamma * y
for gamma in (0.6, -0.6):
    J = np.array([[0.0, 1.0], [-1.0, -gamma]])
    eigs = np.linalg.eigvals(J)
    e_str = ", ".join(f"{e.real:.4f}{e.imag:+.4f}j" for e in eigs)
    print(f"Oscillator gamma={gamma}: trace={np.trace(J):.1f}, det={np.linalg.det(J):.1f}, eigs=[{e_str}]")

def rk4_osc(x0, y0, gamma, h, steps):
    x, y = x0, y0
    for _ in range(steps):
        def f(u, v): return v, -u - gamma * v
        k1x, k1y = f(x, y)
        k2x, k2y = f(x + 0.5 * h * k1x, y + 0.5 * h * k1y)
        k3x, k3y = f(x + 0.5 * h * k2x, y + 0.5 * h * k2y)
        k4x, k4y = f(x + h * k3x, y + h * k3y)
        x += (h / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)
        y += (h / 6.0) * (k1y + 2 * k2y + 2 * k3y + k4y)
    return x, y

x5, y5 = rk4_osc(1.0, 0.0, 0.6, 0.05, 100)
print("Damped (gamma=0.6) at t=5: x=", round(x5, 4), "y=", round(y5, 4), "r=", round(math.hypot(x5, y5), 4))
print("Envelope exp(-1.5):", round(math.exp(-1.5), 4))
xu, yu = rk4_osc(1.0, 0.0, -0.6, 0.05, 100)
print("Growing (gamma=-0.6) at t=5: r=", round(math.hypot(xu, yu), 4))
```

## Where this shows up in AI and LLMs

Linear-time state-space models keep transition eigenvalues inside the unit circle (discrete) or left half-plane (continuous) to preserve memory without exploding activations. Stability eigenvalues also explain training loss spikes: large learning rates push Euler steps past the stability boundary even when continuous gradient flow descends smoothly. Next, [Limit cycles, chaos and neural ODEs](/courses/math/limit-cycles-chaos-and-neural-odes) extends these tools to nonlinear oscillations, chaos, RNNs and neural ODEs.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the damped linear oscillator example, what is the fixed point type when gamma = 0.6?",
      "options": [
        "Stable node",
        "Unstable saddle",
        "Stable focus",
        "Non-hyperbolic center"
      ],
      "answer": 2,
      "explain": "At gamma = 0.6, the eigenvalues are -0.3000 +- 0.9539i. Complex conjugates with strictly negative real part produce an inward spiral, called a stable focus."
    },
    {
      "q": "When does the Hartman-Grobman theorem guarantee that linearisation preserves the local qualitative flow of a nonlinear ODE?",
      "options": [
        "When the fixed point is hyperbolic, with no eigenvalue having real part zero",
        "For every fixed point of every smooth ODE",
        "Only when all eigenvalues are purely imaginary",
        "Only in one dimension"
      ],
      "answer": 0,
      "explain": "Hyperbolicity (Re(lambda) != 0 in continuous time) rules out boundary cases like centers, where higher-order nonlinear terms can change stability."
    },
    {
      "q": "In a discrete-time linearised system such as an RNN step, what eigenvalue condition ensures a fixed point is asymptotically stable?",
      "options": [
        "Every eigenvalue has real part less than 0",
        "At least one eigenvalue equals 1",
        "The determinant of the Jacobian is negative",
        "Every eigenvalue has magnitude strictly less than 1"
      ],
      "answer": 3,
      "explain": "Discrete iterations multiply each eigenmode by lambda^k, so decay requires |lambda| < 1. The condition Re(lambda) < 0 applies to continuous-time ODEs, not discrete maps."
    }
  ]
}
```
