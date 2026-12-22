---
title: "Limit cycles, chaos and neural ODEs"
summary: "Isolated periodic orbits, sensitive dependence on initial conditions, and continuous-time neural architectures build directly on phase-space dynamics."
---

In [Dynamical systems](/courses/math/dynamical-systems), eigenvalues around fixed points explained when nearby states settle down or spiral away. Nonlinear systems can do more: trajectories can lock onto an isolated periodic loop, wander unpredictably without ever repeating, or act as the continuous limit of a deep neural network.

Drag left and right in the sketch below to vary the bifurcation parameter $\mu$ from $-0.5$ to $1.8$ for the Hopf normal form $\dot{r} = r(\mu - r^2)$, $\dot{\theta} = 1$. The cobalt path starts inside at $r_0 = 0.25$ and the orange path starts outside at $r_0 = 1.55$. When $\mu \le 0$, both spiral straight into the teal origin. Once $\mu > 0$, the origin turns orange (unstable) and both paths converge onto the dashed teal limit cycle at radius $r^* = \sqrt{\mu}$.

```p5
// @title Hopf normal form limit cycle
// @height 360
// @caption Drag left and right to change mu from -0.5 to 1.8. Both paths approach the circle r = sqrt(mu) when mu > 0.
function sketch(p, size) {
  var mu = 1.0;
  var lim = 1.7;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      mu = p.constrain(p.map(p.mouseX, 44, p.width - 24, -0.5, 1.8), -0.5, 1.8);
    }
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      mu = p.constrain(p.map(p.mouseX, 44, p.width - 24, -0.5, 1.8), -0.5, 1.8);
    }
  };
  function drawOrbit(r0, theta0, col, cx, cy, sc) {
    var r = r0, th = theta0, h = 0.04;
    p.stroke(col[0], col[1], col[2]);
    p.strokeWeight(2);
    p.noFill();
    p.beginShape();
    for (var i = 0; i < 240; i++) {
      var px = cx + r * Math.cos(th) * sc;
      var py = cy - r * Math.sin(th) * sc;
      p.vertex(px, py);
      var k1 = r * (mu - r * r);
      var r2 = r + 0.5 * h * k1;
      var k2 = r2 * (mu - r2 * r2);
      var r3 = r + 0.5 * h * k2;
      var k3 = r3 * (mu - r3 * r3);
      var r4 = r + h * k3;
      var k4 = r4 * (mu - r4 * r4);
      r = Math.max(0, r + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4));
      th += h;
    }
    p.endShape();
    p.noStroke();
    p.fill(col[0], col[1], col[2]);
    p.circle(cx + r0 * Math.cos(theta0) * sc, cy - r0 * Math.sin(theta0) * sc, 8);
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 36, R = p.width - 36, T = 42, B = p.height - 34;
    var cx = (L + R) / 2;
    var cy = (T + B) / 2;
    var sc = Math.min(R - L, B - T) / (2 * lim);

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(cx - lim * sc, cy, cx + lim * sc, cy);
    p.line(cx, cy - lim * sc, cx, cy + lim * sc);

    // Dashed teal limit cycle at r = sqrt(mu) when mu > 0
    if (mu > 0.01) {
      var rStar = Math.sqrt(mu);
      p.stroke(14, 140, 122);
      p.strokeWeight(1.8);
      for (var s = 0; s < 64; s += 2) {
        var a0 = (s / 64) * Math.PI * 2;
        var a1 = ((s + 1) / 64) * Math.PI * 2;
        p.line(
          cx + rStar * Math.cos(a0) * sc, cy - rStar * Math.sin(a0) * sc,
          cx + rStar * Math.cos(a1) * sc, cy - rStar * Math.sin(a1) * sc
        );
      }
    }

    drawOrbit(0.25, 0.3, [36, 70, 216], cx, cy, sc);
    drawOrbit(1.55, 2.2, [255, 79, 31], cx, cy, sc);

    p.noStroke();
    p.fill(mu > 0.01 ? 255 : 14, mu > 0.01 ? 79 : 140, mu > 0.01 ? 31 : 122);
    p.circle(cx, cy, 9);

    p.textSize(13);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    var label = mu > 0.01 ? "limit cycle r* = " + Math.sqrt(mu).toFixed(2) : "origin attracts all paths";
    p.text("mu = " + mu.toFixed(2) + "   (" + label + ")", L, 12);
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("cobalt: r0 = 0.25 (inside)   orange: r0 = 1.55 (outside)   dashed teal: r*", L, p.height - 8);
  };
}
```

## Limit cycles

A **limit cycle** is an *isolated* closed periodic trajectory. Unlike a linear center (where every radius forms a closed loop), a nearby trajectory approaching a stable limit cycle spirals onto that single loop from both inside and outside.

A clean model is the polar Hopf normal form with bifurcation parameter $\mu \in \mathbb{R}$:

$$
\dot{r} = r(\mu - r^2), \qquad \dot{\theta} = 1
$$

Here $r \ge 0$ is the radius and $\theta$ is the angle rotating at unit speed. When $\mu \le 0$, $\dot{r} < 0$ for all $r > 0$, so every trajectory decays to the origin. When $\mu > 0$, the origin becomes unstable and an attracting limit cycle appears at radius $r^* = \sqrt{\mu}$: inside ($r < \sqrt{\mu}$), $\dot{r} > 0$ pushes outward; outside ($r > \sqrt{\mu}$), $\dot{r} < 0$ pulls inward.

## Chaos and sensitivity

A deterministic system exhibits **chaos** when bounded trajectories stay aperiodic and display **sensitive dependence on initial conditions**: tiny differences between two starting points amplify exponentially until the trajectories look unrelated.

For a one-dimensional discrete map $x_{n+1} = F(x_n)$, the **Lyapunov exponent** $\lambda_L$ measures the average exponential rate at which infinitesimal perturbations separate:

$$
\lambda_L = \lim_{N \to \infty} \frac{1}{N} \sum_{n=0}^{N-1} \ln |F'(x_n)|
$$

Here $F'(x_n)$ is the local derivative along the orbit. If $\lambda_L < 0$, nearby trajectories converge (stable fixed point or cycle). If $\lambda_L > 0$, perturbations grow roughly like $|\delta x_n| \approx |\delta x_0| e^{\lambda_L n}$, signaling chaos.

The **logistic map** $x_{n+1} = r x_n (1 - x_n)$ on $[0, 1]$ shows every regime as the parameter $r$ rises: a stable fixed point for $1 < r < 3$, a period-2 cycle above $r = 3$, further period doublings, and full chaos at $r = 4.0$, where $\lambda_L = \ln 2 \approx 0.693$.

## The worked example

Two small calculations (verified in Python) illustrate limit cycles and chaos:

1. **Hopf limit cycle ($\mu = 1$, $r(0) = 0.2$).** Solving $\dot{r} = r(1 - r^2)$ gives $r(t) = (1 + (r_0^{-2} - 1)e^{-2t})^{-1/2}$. At $t = 2$, exact and RK4 both yield $0.8335$; by $t = 5$, $r = 0.9995$ hugs $r^* = 1$.
2. **Logistic map ($x_0 = 0.2$).** At $r = 2.5$, $x_{20}$ converges to $x^* = 0.6$ with $F'(0.6) = -0.5$ and $\lambda_L = \ln(0.5) = -0.693$. At $r = 3.2$, the orbit alternates between $0.513$ and $0.7995$. At $r = 4.0$, shifting $x_0$ by $10^{-6}$ grows to $0.00091$ at step 10 and $0.7886$ at step 20; the 5,000-step Lyapunov estimate is $0.694$, matching $\ln 2 = 0.693$.

## Try it in Python

This script checks the Hopf limit cycle, logistic map chaos and the 20-step gradient scaling factors used below.

```python
import math

# 1. Hopf normal form limit cycle: r' = r(mu - r^2)
mu, r0 = 1.0, 0.2
r_exact = math.sqrt(mu / (1.0 + (mu / (r0 ** 2) - 1.0) * math.exp(-2.0 * mu * 2.0)))
r = r0
h = 0.01
for _ in range(200):
    def fr(rv): return rv * (mu - rv * rv)
    k1 = fr(r)
    k2 = fr(r + 0.5 * h * k1)
    k3 = fr(r + 0.5 * h * k2)
    k4 = fr(r + h * k3)
    r += (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
r5_hopf = math.sqrt(mu / (1.0 + (mu / (r0 ** 2) - 1.0) * math.exp(-2.0 * mu * 5.0)))
print("Hopf exact r(2):", round(r_exact, 4), "RK4 r(2):", round(r, 4), "exact r(5):", round(r5_hopf, 4))

# 2. Logistic map x_{n+1} = r x_n (1 - x_n)
def logistic_run(r_val, x0, steps):
    x = x0
    xs = [x]
    for _ in range(steps):
        x = r_val * x * (1.0 - x)
        xs.append(x)
    return xs

print("Logistic r=2.5 x_20:", round(logistic_run(2.5, 0.2, 20)[-1], 6),
      "f'(0.6):", round(2.5 - 5.0 * 0.6, 3),
      "Lyap:", round(math.log(0.5), 3))
print("Logistic r=3.2 last 4:", [round(v, 4) for v in logistic_run(3.2, 0.2, 100)[-4:]])

xa = logistic_run(4.0, 0.2, 25)
xb = logistic_run(4.0, 0.2 + 1e-6, 25)
print("Logistic r=4.0 diff n=10:", round(abs(xa[10] - xb[10]), 6),
      "n=20:", round(abs(xa[20] - xb[20]), 4))

x = 0.2
for _ in range(200):
    x = 4.0 * x * (1.0 - x)
lyap_sum = 0.0
for _ in range(5000):
    lyap_sum += math.log(max(abs(4.0 * (1.0 - 2.0 * x)), 1e-15))
    x = 4.0 * x * (1.0 - x)
print("Logistic r=4.0 Lyapunov est:", round(lyap_sum / 5000, 3), "ln(2):", round(math.log(2.0), 3))
print("0.8^20:", round(0.8 ** 20, 4), "1.2^20:", round(1.2 ** 20, 3))
```

## Connection to RNNs, gradient flow, and neural ODEs

Three pillars of deep learning are dynamical systems written in parameterised form:

- **Recurrent neural networks (RNNs).** A vanilla RNN updates its hidden state as a discrete-time map $\mathbf{h}_{t+1} = \tanh(W_h \mathbf{h}_t + W_x \mathbf{x}_t + \mathbf{b})$. Backpropagating gradients through $T$ steps multiplies the step Jacobians $J_t = \operatorname{diag}(1 - \mathbf{h}_{t+1}^2) W_h$. Even for a scalar factor, $0.8^{20} = 0.0115$ shrinks to near zero (vanishing gradients) while $1.2^{20} = 38.338$ blows up (exploding gradients).
- **Gradient flow.** Taking the learning rate to zero turns gradient descent (see [Gradients and gradient descent](/courses/math/gradient-descent)) into the continuous ODE $\dot{\theta} = -\nabla L(\theta)$. Along any trajectory, $\frac{d}{dt} L(\theta(t)) = -\|\nabla L(\theta)\|^2 \le 0$, so loss strictly decreases away from critical points. The Jacobian at a critical point $\theta^*$ is $-H(\theta^*)$, the negative Hessian: local minima with all positive Hessian eigenvalues have negative Jacobian eigenvalues (stable fixed points), while saddle points have mixed signs.
- **Neural ODEs.** A residual block computes $\mathbf{h}_{k+1} = \mathbf{h}_k + f(\mathbf{h}_k, \theta_k)$, which matches one Euler step of size $h = 1$. Chen, Rubanova, Bettencourt, and Duvenaud (2018), *Neural Ordinary Differential Equations*, replace discrete layers with $\dot{\mathbf{h}}(t) = f_\theta(\mathbf{h}(t), t)$ integrated from $t_0$ to $t_1$ by an adaptive ODE solver, using the adjoint sensitivity method to compute parameter gradients in constant memory with respect to solver depth.

## Where this shows up in AI and LLMs

Flow-matching and diffusion samplers integrate learned vector fields from noise to data using ODE solvers inspired by neural ODEs. Understanding eigenvalue products through depth also guides modern state-space and recurrent architectures, explaining why unbounded products explode while contractive steps forget long-range context.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the logistic map at r = 4.0, what does the estimated Lyapunov exponent of about 0.694 indicate?",
      "options": [
        "The orbit settles onto a period-2 limit cycle",
        "Nearby trajectories separate exponentially, indicating chaos",
        "All trajectories converge to x* = 0.6",
        "The map has no fixed points anywhere in [0, 1]"
      ],
      "answer": 1,
      "explain": "A positive Lyapunov exponent means infinitesimal perturbations amplify like exp(lambda_L * n). At r = 4.0 the exact value is ln(2) = 0.693, whereas the stable fixed point at r = 2.5 has negative Lyapunov exponent -0.693."
    },
    {
      "q": "For the Hopf normal form r' = r(mu - r^2) with mu = 4, what happens to trajectories starting at r = 0.5 and r = 3.0?",
      "options": [
        "Both spiral inward to the origin r = 0",
        "The inner one collapses to 0 and the outer one escapes to infinity",
        "Both oscillate on separate closed circles at their starting radii",
        "Both approach the same attracting limit cycle at radius r* = 2"
      ],
      "answer": 3,
      "explain": "When mu > 0, the attracting limit cycle lies at r* = sqrt(mu) = 2. Inside (r < 2), r' > 0 pushes outward; outside (r > 2), r' < 0 pulls inward."
    },
    {
      "q": "Why does backpropagating through 20 steps of a scalar recurrence with factor 0.8 vs 1.2 cause training problems?",
      "options": [
        "0.8^20 shrinks to 0.0115 (vanishing) while 1.2^20 grows to 38.338 (exploding)",
        "Both factors converge to 1.0 after 20 steps",
        "0.8^20 becomes negative and flips the gradient sign",
        "1.2^20 equals 24.0, which is linear in the number of steps"
      ],
      "answer": 0,
      "explain": "Repeatedly multiplying Jacobians compounds exponentially with sequence length T, causing gradients to vanish for factors below 1 and explode for factors above 1."
    }
  ]
}
```
