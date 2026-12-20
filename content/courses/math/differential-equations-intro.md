---
title: "Differential equations from first principles"
summary: "An ordinary differential equation relates a quantity to its rate of change, letting us predict trajectories with Euler and Runge-Kutta steps."
---

Many systems do not tell you directly where they will be tomorrow; they only tell you how fast they are changing right now. A cooling cup of coffee loses heat in proportion to its temperature above the room. An optimizer moves parameters opposite to the local slope. An ordinary differential equation (ODE) writes that rule down, and a numerical solver turns the rule into a step-by-step path.

Drag left and right in the sketch below to change the step size $h$ from 0.1 to 1.6. The faint grey dashes show the local slope field, the direction any solution must follow at that point. The teal curve is the exact exponential decay $y(t) = e^{-t}$. The cobalt polyline traces Euler's method starting at $(0, 1)$, and the orange vertical bar shows the error at the final step near $t = 2$. Notice how large steps overshoot the curve and flatten into error.

```p5
// @title Slope field and Euler step size
// @height 350
// @caption Drag left and right to change Euler step size h from 0.1 to 1.6.
function sketch(p, size) {
  var h = 0.5;
  var tMax = 2.0;
  var yMax = 1.25;
  var yMin = -0.75;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    h = p.constrain(p.map(p.mouseX, 48, p.width - 24, 0.1, 1.6), 0.1, 1.6);
  };
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      h = p.constrain(p.map(p.mouseX, 48, p.width - 24, 0.1, 1.6), 0.1, 1.6);
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 48, R = p.width - 24, T = 34, B = p.height - 42;
    function X(t) { return L + (t / tMax) * (R - L); }
    function Y(y) { return B - ((y - yMin) / (yMax - yMin)) * (B - T); }

    // Axes
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(L, Y(0), R, Y(0));
    p.line(L, T, L, B);

    // Slope field for dy/dt = -y
    for (var ti = 0; ti <= 10; ti++) {
      for (var yi = 0; yi <= 8; yi++) {
        var tg = (ti / 10) * tMax;
        var yg = yMin + (yi / 8) * (yMax - yMin);
        var slope = -yg;
        var dx = 0.08;
        var dy = slope * dx;
        var len = Math.sqrt(dx * dx + dy * dy);
        dx = (dx / len) * 0.065;
        dy = (dy / len) * 0.065;
        p.line(X(tg - dx), Y(yg - dy), X(tg + dx), Y(yg + dy));
      }
    }

    // Exact curve exp(-t)
    p.noFill();
    p.stroke(14, 140, 122);
    p.strokeWeight(2.5);
    p.beginShape();
    for (var i = 0; i <= 100; i++) {
      var ts = (i / 100) * tMax;
      p.vertex(X(ts), Y(Math.exp(-ts)));
    }
    p.endShape();

    // Euler path
    var t = 0, y = 1;
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    var pts = [{ t: t, y: y }];
    while (t < tMax - 0.001) {
      var step = Math.min(h, tMax - t);
      y = y + step * (-y);
      t = t + step;
      pts.push({ t: t, y: y });
    }
    for (var j = 1; j < pts.length; j++) {
      p.line(X(pts[j - 1].t), Y(pts[j - 1].y), X(pts[j].t), Y(pts[j].y));
    }
    p.noStroke();
    p.fill(36, 70, 216);
    for (var k = 0; k < pts.length; k++) {
      p.circle(X(pts[k].t), Y(p.constrain(pts[k].y, yMin, yMax)), 6);
    }

    // Error bar at t = 2
    var exactEnd = Math.exp(-tMax);
    var eulerEnd = pts[pts.length - 1].y;
    var err = Math.abs(eulerEnd - exactEnd);
    p.stroke(255, 79, 31);
    p.strokeWeight(3);
    p.line(X(tMax), Y(exactEnd), X(tMax), Y(p.constrain(eulerEnd, yMin, yMax)));
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(X(tMax), Y(p.constrain(eulerEnd, yMin, yMax)), 9);

    // Labels
    p.textSize(13);
    p.fill(14, 140, 122);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Exact: exp(-t)", L + 6, 8);
    p.fill(36, 70, 216);
    p.textAlign(p.CENTER, p.TOP);
    p.text("Euler h = " + h.toFixed(2), (L + R) / 2, 8);
    p.fill(255, 79, 31);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("Error at t=2: " + err.toFixed(3), R, 8);

    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (var xLab = 0; xLab <= 2; xLab += 0.5) {
      p.text(xLab.toFixed(1), X(xLab), B + 8);
    }
    p.text("time t", (L + R) / 2, B + 24);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text("1.0", L - 8, Y(1.0));
    p.text("0.0", L - 8, Y(0.0));
  };
}
```

## The idea

An ODE connects an unknown function $y(t)$ to its derivative $\frac{dy}{dt}$. Because the equation only pins down the *slope*, infinitely many curves solve it, one for each starting height. Specifying an initial value $y(t_0) = y_0$ selects a single trajectory through the slope field.

Simple linear equations like decay have closed-form answers. Most interesting equations in physics and machine learning do not, so we march forward in small steps of size $h$.

**Euler's method** takes the simplest possible shortcut: read the slope at your current spot and walk straight along it for distance $h$. Because a curving path bends away from its tangent line, each step drifts slightly. On a convex curve like $e^{-t}$, the slope gets gentler as you move right, so following the steep starting slope always drops you below the true curve.

**Runge-Kutta methods** fix that drift by peeking ahead. The midpoint method (second-order Runge-Kutta, or RK2) takes a half-step to estimate the slope in the middle of the interval, then uses that better slope for the full move. Fourth-order Runge-Kutta (RK4) blends four slope probes (start, two midpoints, and end) to stay remarkably tight even at large step sizes.

Step size also controls **stability**. For $\frac{dy}{dt} = -y$, each Euler step multiplies $y$ by $(1 - h)$. When $h > 2$, that multiplier exceeds 1 in magnitude, so the solution flips sign and explodes instead of decaying.

## The formulas

A first-order initial value problem states the rule and the starting point:

$$
\frac{dy}{dt} = f(t, y), \qquad y(t_0) = y_0
$$

Here $y$ is the state we track, $t$ is time (or a continuous path variable), $f(t, y)$ gives the instantaneous rate of change, and $y_0$ is the starting value at $t_0$.

Euler's method advances the state by one step of size $h$:

$$
y_{n+1} = y_n + h\,f(t_n, y_n)
$$

The midpoint method (RK2) evaluates the slope at the start and again halfway across the step:

$$
k_1 = f(t_n, y_n), \qquad k_2 = f\!\left(t_n + \frac{h}{2},\, y_n + \frac{h}{2}k_1\right), \qquad y_{n+1} = y_n + h\,k_2
$$

Here $k_1$ is the starting slope, $k_2$ is the midpoint slope estimate, and $h$ is the step size. Global error shrinks like $O(h)$ for Euler, $O(h^2)$ for midpoint, and $O(h^4)$ for RK4.

## The worked example

Solve the decay equation $\frac{dy}{dt} = -y$ starting from $y(0) = 1$, advancing to $t = 1$. The exact solution is $y(t) = e^{-t}$, so $y(0.5) = 0.606531$ and $y(1.0) = 0.367879$.

Use two steps of size $h = 0.5$:

- **Euler.** Step 1: $y_1 = 1 + 0.5(-1) = 0.5$. Step 2: $y_2 = 0.5 + 0.5(-0.5) = 0.25$. Error at $t = 1$ is $|0.25 - 0.367879| = 0.117879$.
- **Midpoint (RK2).** Step 1: $k_1 = -1$, $k_2 = -(1 - 0.25) = -0.75$, so $y_1 = 1 + 0.5(-0.75) = 0.625$. Step 2: $k_1 = -0.625$, $k_2 = -(0.625 - 0.15625) = -0.46875$, so $y_2 = 0.625 + 0.5(-0.46875) = 0.390625$. Error is $0.022746$, more than five times smaller than Euler.
- **RK4.** Same two steps give $y_1 = 0.606771$ and $y_2 = 0.368171$, an error of only $0.000291$.

| Method ($h = 0.5$) | $y(0.5)$ | $y(1.0)$ | Error at $t = 1$ |
|---|---|---|---|
| Exact | 0.606531 | 0.367879 | 0.000000 |
| Euler | 0.500000 | 0.250000 | 0.117879 |
| Midpoint (RK2) | 0.625000 | 0.390625 | 0.022746 |
| RK4 | 0.606771 | 0.368171 | 0.000291 |

Now halve the step size to $h = 0.25$ (four steps to reach $t = 1$). Euler's error drops from $0.117879$ to $0.051473$, a ratio of $2.29$ (roughly linear). Midpoint's error drops from $0.022746$ to $0.004650$, a ratio of $4.892$ (roughly quadratic, $2^2 = 4$).

Finally, try an unstable step size $h = 2.5$ with Euler: $y$ jumps from $1.0$ to $-1.5$, then $2.25$, then $-3.375$, doubling in alternating sign every step.

## Code

This script runs Euler, midpoint, and RK4 on the decay ODE and checks both step-halving convergence and the unstable $h = 2.5$ case.

```python
import math

def f(t, y):
    return -y

def solve(method, y0, h, steps):
    t, y = 0.0, y0
    path = [(t, y)]
    for _ in range(steps):
        if method == "euler":
            y = y + h * f(t, y)
        elif method == "midpoint":
            k1 = f(t, y)
            k2 = f(t + h / 2, y + (h / 2) * k1)
            y = y + h * k2
        elif method == "rk4":
            k1 = f(t, y)
            k2 = f(t + h / 2, y + (h / 2) * k1)
            k3 = f(t + h / 2, y + (h / 2) * k2)
            k4 = f(t + h, y + h * k3)
            y = y + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h
        path.append((round(t, 4), y))
    return path

exact_1 = math.exp(-1.0)
print("exact y(0.5):", round(math.exp(-0.5), 6))
print("exact y(1.0):", round(exact_1, 6))

for m in ("euler", "midpoint", "rk4"):
    p = solve(m, 1.0, 0.5, 2)
    print(f"{m:8s} h=0.5: y(0.5)={round(p[1][1], 6)}, y(1.0)={round(p[2][1], 6)}, err={round(abs(p[2][1] - exact_1), 6)}")

e_big = abs(solve("euler", 1.0, 0.5, 2)[-1][1] - exact_1)
e_small = abs(solve("euler", 1.0, 0.25, 4)[-1][1] - exact_1)
print("euler    h=0.25: y(1.0)=", round(solve("euler", 1.0, 0.25, 4)[-1][1], 6), "err=", round(e_small, 6), "ratio=", round(e_big / e_small, 3))

m_big = abs(solve("midpoint", 1.0, 0.5, 2)[-1][1] - exact_1)
m_small = abs(solve("midpoint", 1.0, 0.25, 4)[-1][1] - exact_1)
print("midpoint h=0.25: y(1.0)=", round(solve("midpoint", 1.0, 0.25, 4)[-1][1], 6), "err=", round(m_small, 6), "ratio=", round(m_big / m_small, 3))

print("euler h=2.5:", [(t, round(y, 3)) for t, y in solve("euler", 1.0, 2.5, 3)])
```

## Where this shows up in LLMs

Training a neural network with gradient descent is literally Euler's method applied to the gradient flow ODE $\frac{d\theta}{dt} = -\nabla L(\theta)$, where the learning rate is the step size $h$. Choosing too large a learning rate triggers the same overshoot and divergence you saw at $h = 2.5$. Outside text generation, diffusion and flow-matching models integrate learned ODEs with Euler or Runge-Kutta solvers to turn random noise into images, audio, and video in a handful of steps.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "For dy/dt = -y with y(0) = 1, why does Euler's method underestimate the exact value at t = 1?",
      "options": [
        "The initial condition is negative",
        "The slope gets shallower over time, so holding the steeper starting slope drops below the curve",
        "Euler's method adds a random error at every step",
        "The exact curve grows upward instead of decaying"
      ],
      "answer": 1,
      "explain": "At t = 0 the slope is -1, which is steeper than at any later time on exp(-t). Stepping straight along that initial tangent pulls the estimate underneath the curving trajectory."
    },
    {
      "q": "In the worked example with h = 0.5, how much smaller is the midpoint (RK2) error than Euler's error at t = 1?",
      "options": [
        "About 5 times smaller (0.022746 versus 0.117879)",
        "The exact same error",
        "About 400 times smaller",
        "Midpoint has a larger error than Euler"
      ],
      "answer": 0,
      "explain": "Midpoint gives 0.390625 (error 0.022746) while Euler gives 0.25 (error 0.117879). That is roughly a 5x improvement at h = 0.5, while RK4 drops the error to 0.000291 (about 400x smaller)."
    },
    {
      "q": "What happens to Euler's method on dy/dt = -y when the step size h is set to 2.5?",
      "options": [
        "It hits the exact solution in one step",
        "It stops moving after the first step",
        "It oscillates in sign and grows larger at every step",
        "It converges smoothly to zero"
      ],
      "answer": 2,
      "explain": "Each step multiplies y by (1 - h) = -1.5, so the state goes 1.0, -1.5, 2.25, -3.375. Stability for dy/dt = -y requires |1 - h| < 1, meaning h < 2."
    },
    {
      "q": "When you halve the step size h for a second-order method like midpoint (RK2), roughly how should the global error change?",
      "options": [
        "It stays constant",
        "It drops by a factor of about 2",
        "It doubles",
        "It drops by a factor of about 4"
      ],
      "answer": 3,
      "explain": "Because RK2 has global error O(h^2), halving h divides the error by roughly 2^2 = 4. In our worked example, the ratio was 4.892 as h went from 0.5 to 0.25."
    }
  ]
}
```
