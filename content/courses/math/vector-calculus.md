---
title: "Vector calculus"
summary: "Divergence, curl, and the Laplacian describe how vector fields expand, spin, and curve, powering line integrals, the divergence theorem, diffusion, and flow models."
---

A vector field attaches an arrow to every point in space. Calculus splits its local motion into expansion (**divergence**), rotation (**curl**), and curvature relative to neighbors (**the Laplacian**). Two integral theorems connect these local measures to sums along curves and across boundaries, powering diffusion and flow models.

Drag left and right to blend the 2D field from an outward source ($\theta = 0$), through a counterclockwise swirl ($\theta = \pi/2$), to an inward sink ($\theta = \pi$). The cobalt circle is the unit disk, teal ticks mark outward normals, and orange arrows show the field. Watch **flux** track divergence while **circulation** tracks curl.

```p5
// @title Divergence versus curl on a disk
// @height 360
// @caption Drag left and right to morph the field from source (high divergence) to swirl (high curl) to sink (negative divergence).
function sketch(p, size) {
  var theta = 0.55;
  function inside() {
    return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height;
  }
  function updateTheta() {
    if (!inside()) return;
    theta = p.constrain(p.map(p.mouseX, 28, p.width - 28, 0, Math.PI), 0, Math.PI);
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
  p.mousePressed = updateTheta;
  p.mouseDragged = updateTheta;
  p.draw = function () {
    p.background(250, 250, 251);
    var top = 46, bot = 52, side = 28;
    var sideLen = Math.min(p.width - 2 * side, p.height - top - bot);
    var cx = p.width / 2, cy = top + (p.height - top - bot) / 2;
    var sc = sideLen / 3.2;
    function sx(x) { return cx + x * sc; }
    function sy(y) { return cy - y * sc; }
    var c = Math.cos(theta), s = Math.sin(theta);
    // Grid field arrows
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1.1);
    for (var gx = -1.4; gx <= 1.41; gx += 0.46) {
      for (var gy = -1.4; gy <= 1.41; gy += 0.46) {
        var vx = c * gx - s * gy;
        var vy = c * gy + s * gx;
        var m = Math.sqrt(vx * vx + vy * vy);
        if (m < 0.05) continue;
        var len = 0.24 * Math.min(1.0, m / 1.1);
        arrow(sx(gx), sy(gy), sx(gx + len * vx / m), sy(gy + len * vy / m), 4);
      }
    }
    // Unit circle boundary
    p.noFill();
    p.stroke(36, 70, 216);
    p.strokeWeight(2);
    p.circle(cx, cy, 2 * sc);
    // 8 sample points on unit circle: normal (teal) and field F (orange)
    for (var i = 0; i < 8; i++) {
      var phi = (i / 8) * Math.PI * 2;
      var px = Math.cos(phi), py = Math.sin(phi);
      p.stroke(14, 140, 122);
      p.strokeWeight(1.6);
      p.line(sx(px), sy(py), sx(px + 0.22 * px), sy(py + 0.22 * py));
      var fx = c * px - s * py, fy = c * py + s * px;
      p.stroke(255, 79, 31);
      p.strokeWeight(2.4);
      arrow(sx(px), sy(py), sx(px + 0.42 * fx), sy(py + 0.42 * fy), 6);
    }
    var div = 2 * c, curl = 2 * s;
    var flux = 2 * Math.PI * c, circ = 2 * Math.PI * s;
    // Readout bar
    p.noStroke();
    p.textSize(13);
    p.fill(14, 140, 122);
    p.textAlign(p.LEFT, p.TOP);
    p.text("div " + div.toFixed(2) + ", flux " + flux.toFixed(2), 14, 12);
    p.fill(255, 79, 31);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("curl " + curl.toFixed(2) + ", circ " + circ.toFixed(2), p.width - 14, 12);
    // Slider track
    var syTrack = p.height - 26;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(3);
    p.line(side, syTrack, p.width - side, syTrack);
    var thumbX = p.map(theta, 0, Math.PI, side, p.width - side);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(thumbX, syTrack, 11);
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("source", side, syTrack - 6);
    p.textAlign(p.CENTER, p.BOTTOM);
    p.text("swirl", p.width / 2, syTrack - 6);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("sink", p.width - side, syTrack - 6);
  };
}
```

## Divergence

Let $\mathbf{F}: U \to \mathbb{R}^d$ be a $C^1$ vector field with components $(F_1, \dots, F_d)$ on an open set $U \subseteq \mathbb{R}^d$. Its **divergence** is a scalar field:

$$
\nabla \cdot \mathbf{F} = \sum_{i=1}^{d} \frac{\partial F_i}{\partial x_i} = \operatorname{tr}(J_{\mathbf{F}})
$$

Here $J_{\mathbf{F}}$ is the Jacobian matrix of $\mathbf{F}$ (from [Matrix calculus and Jacobians](/courses/math/matrix-calculus-and-jacobians)), and $\operatorname{tr}$ is its trace, the sum of diagonal entries.

Divergence measures net outward expansion per unit volume. At a source where arrows spread out, $\nabla \cdot \mathbf{F} > 0$. At a sink where arrows pile inward, $\nabla \cdot \mathbf{F} < 0$. An incompressible field (such as a pure swirl) has $\nabla \cdot \mathbf{F} = 0$: whatever enters a tiny box leaves it at the same rate.

## Curl

**Curl** measures local spinning motion. For a $C^1$ vector field $\mathbf{F} = (F_1, F_2, F_3)$ in $\mathbb{R}^3$, curl is a vector field pointing along the local axis of rotation (by the right-hand rule), with length proportional to the spin rate:

$$
\nabla \times \mathbf{F} = \left(\frac{\partial F_3}{\partial y} - \frac{\partial F_2}{\partial z},\;\; \frac{\partial F_1}{\partial z} - \frac{\partial F_3}{\partial x},\;\; \frac{\partial F_2}{\partial x} - \frac{\partial F_1}{\partial y}\right)
$$

In two dimensions, setting $F_3 = 0$ and dropping $z$-dependence leaves the single vertical component, called the **2D scalar curl**: $\frac{\partial F_2}{\partial x} - \frac{\partial F_1}{\partial y}$. Positive values mean counterclockwise spin.

If $f$ is a $C^2$ scalar function, Clairaut's theorem guarantees that mixed second partials agree ($\frac{\partial^2 f}{\partial x \partial y} = \frac{\partial^2 f}{\partial y \partial x}$), which implies an essential identity:

$$
\nabla \times (\nabla f) = \mathbf{0}
$$

Every smooth gradient field is curl-free (irrotational). Conversely, if a field has nonzero curl, it cannot be the gradient of any scalar potential.

## The Laplacian

For a $C^2$ scalar function $f: U \to \mathbb{R}$, the **Laplacian** applies divergence to the gradient field:

$$
\Delta f = \nabla^2 f = \nabla \cdot (\nabla f) = \sum_{i=1}^{d} \frac{\partial^2 f}{\partial x_i^2} = \operatorname{tr}(H_f)
$$

Here $H_f$ is the Hessian matrix of second partial derivatives. Geometrically, the Laplacian compares $f(\mathbf{x})$ with the average value of $f$ on a tiny sphere around $\mathbf{x}$. At a smooth peak, neighbors sit lower than the center, so $\Delta f \le 0$ (strictly negative at a non-degenerate peak). At a valley floor, neighbors sit higher, so $\Delta f \ge 0$ (strictly positive at a non-degenerate valley). That averaging property drives the heat (or diffusion) equation $\frac{\partial p}{\partial t} = D \Delta p$ with diffusivity $D > 0$: peaks flatten out and density spreads smoothly into low regions.

## Line integrals

Given a continuous vector field $\mathbf{F}$ and a piecewise $C^1$ curve $\mathbf{r}: [a, b] \to \mathbb{R}^d$, the **line integral** adds up the component of $\mathbf{F}$ aligned with the path:

$$
\int_C \mathbf{F} \cdot d\mathbf{r} = \int_a^b \mathbf{F}(\mathbf{r}(t)) \cdot \mathbf{r}'(t)\,dt
$$

Here $\mathbf{r}'(t)$ is the curve's velocity vector. In physics, this is the work done by a force along $C$; when $C$ is a closed loop, it is called **circulation**.

The **fundamental theorem of line integrals** states that if $\mathbf{F} = \nabla f$ for a $C^1$ scalar function $f$ on an open set containing $C$, then the integral depends only on the endpoints:

$$
\int_C \nabla f \cdot d\mathbf{r} = f(\mathbf{r}(b)) - f(\mathbf{r}(a))
$$

In particular, the closed-loop integral of any gradient field is zero. A swirling field with nonzero curl breaks path independence and produces nonzero circulation around a loop.

## The divergence theorem

The **divergence theorem** (Gauss-Ostrogradsky theorem) links the interior expansion of a field to its total outward flow across the boundary. Let $\Omega \subset \mathbb{R}^d$ be a bounded region with piecewise smooth boundary $\partial \Omega$ and outward unit normal $\mathbf{n}$. If $\mathbf{F}$ is $C^1$ on an open neighborhood of $\overline{\Omega}$, then

$$
\iint_{\partial \Omega} \mathbf{F} \cdot \mathbf{n}\,dS = \iiint_{\Omega} (\nabla \cdot \mathbf{F})\,dV
$$

In two dimensions, the surface integral becomes a boundary curve integral and the volume integral becomes an area integral: $\oint_{\partial \Omega} \mathbf{F} \cdot \mathbf{n}\,ds = \iint_{\Omega} (\nabla \cdot \mathbf{F})\,dA$. Its circulation twin in two dimensions is **Green's theorem**, which equates counterclockwise circulation $\oint_{\partial \Omega} \mathbf{F} \cdot d\mathbf{r}$ to the area integral of the 2D scalar curl.

## Diffusion and flow models

Continuous generative models transport a noise distribution $p_0$ to a data distribution $p_1$ over time $t$:

- **Continuity equation.** Conservation of probability mass under velocity $\mathbf{v}_t$ yields $\frac{\partial p_t}{\partial t} + \nabla \cdot (p_t \mathbf{v}_t) = 0$ via the divergence theorem.
- **Fokker-Planck equation.** Adding noise of scale $g(t)$ to drift $\mathbf{f}$ introduces a Laplacian diffusion term: $\frac{\partial p_t}{\partial t} = -\nabla \cdot (p_t \mathbf{f}) + \frac{g(t)^2}{2} \Delta p_t$.
- **Continuous normalizing flows.** Along an ODE $\dot{\mathbf{x}} = \mathbf{v}_t(\mathbf{x})$ (see [Differential equations from first principles](/courses/math/differential-equations-intro)), log-density changes by $\frac{d}{dt} \log p_t(\mathbf{x}(t)) = -\nabla \cdot \mathbf{v}_t(\mathbf{x}(t))$. Exact divergence costs $d$ backward passes in dimension $d$, so likelihood evaluation uses trace estimators, while flow matching regresses conditional velocities directly.
- **Score-based models.** The score $\mathbf{s}(\mathbf{x}) = \nabla_{\mathbf{x}} \log p(\mathbf{x})$ is a gradient field, so exact scores have zero curl. In score matching, integrating by parts with the divergence theorem (with decaying boundary terms) removes the unknown data score, leaving an objective with $\nabla \cdot \mathbf{s}$ and $\|\mathbf{s}\|^2$.

## The worked example

Consider the illustrative 2D field $\mathbf{F}(x, y) = (2x - y,\; x + 3y)$ on the unit disk $\Omega = \{x^2 + y^2 \le 1\}$.

1. **Divergence and curl.** $\nabla \cdot \mathbf{F} = 2 + 3 = 5$ everywhere, and the 2D scalar curl is $1 - (-1) = 2$ everywhere. Because curl is nonzero, $\mathbf{F}$ is not a gradient field.
2. **Divergence theorem check.** Integrating $\nabla \cdot \mathbf{F} = 5$ over the unit disk (area $\pi$) gives $5\pi \approx 15.708$. On the boundary $\mathbf{r}(\theta) = (\cos\theta, \sin\theta)$ with outward normal $\mathbf{n} = (\cos\theta, \sin\theta)$, $\mathbf{F} \cdot \mathbf{n} = 2\cos^2\theta + 3\sin^2\theta$. Integrating from $0$ to $2\pi$ yields $2\pi + 3\pi = 5\pi \approx 15.708$, matching exactly.
3. **Circulation versus a gradient field.** Along the unit circle, $\mathbf{r}'(\theta) = (-\sin\theta, \cos\theta)$, and $\mathbf{F} \cdot \mathbf{r}' = 1 + \sin\theta\cos\theta$, whose integral over $[0, 2\pi]$ is $2\pi \approx 6.283$ (matching Green's theorem: curl $2$ times area $\pi$). By contrast, the gradient field $\mathbf{G} = \nabla \phi = (2x, 4y)$ for $\phi(x, y) = x^2 + 2y^2$ has curl $0$, closed-loop integral $0$, and line integral from $(0, 0)$ to $(1, 1)$ equal to $\phi(1, 1) - \phi(0, 0) = 3.0$ along both the straight line and the parabola $y = x^2$.
4. **Laplacian of a 2D Gaussian.** For $p(x, y) = \frac{1}{2\pi} e^{-(x^2+y^2)/2}$, $\log p$ has score $(-x, -y)$ and divergence $\Delta \log p = -2$. For the density itself, $\Delta p = p(x^2 + y^2 - 2)$. At the peak $(0, 0)$, $\Delta p = -1/\pi \approx -0.318$ (negative, flattening the peak). At $(2, 0)$ in the tail, $\Delta p \approx 0.043$ (positive, lifting the tail).

## Try it in Python

This script reproduces every integral, curl, divergence, and Laplacian value using finite differences and midpoint quadrature.

```python
import numpy as np

def F(x, y):
    return np.array([2.0 * x - y, x + 3.0 * y])

def div_fd(field, x, y, h=1e-6):
    return float((field(x + h, y)[0] - field(x - h, y)[0]) / (2 * h)
                 + (field(x, y + h)[1] - field(x, y - h)[1]) / (2 * h))

def curl_fd(field, x, y, h=1e-6):
    return float((field(x + h, y)[1] - field(x - h, y)[1]) / (2 * h)
                 - (field(x, y + h)[0] - field(x, y - h)[0]) / (2 * h))

print("div F:", round(div_fd(F, 0.3, -0.4), 3), "curl F:", round(curl_fd(F, 0.3, -0.4), 3))

# Unit circle integrals (midpoint rule)
N = 4000
th = (np.arange(N) + 0.5) * (2.0 * np.pi / N)
dth = 2.0 * np.pi / N
cx, cy = np.cos(th), np.sin(th)
Fx, Fy = 2.0 * cx - cy, cx + 3.0 * cy

flux = float(np.sum((Fx * cx + Fy * cy) * dth))
circ = float(np.sum((Fx * (-cy) + Fy * cx) * dth))
print("flux:", round(flux, 3), "5*pi:", round(5.0 * np.pi, 3))
print("circ:", round(circ, 3), "2*pi:", round(2.0 * np.pi, 3))

# Conservative field G = grad(x^2 + 2y^2)
def G(x, y):
    return np.array([2.0 * x, 4.0 * y])

t = (np.arange(N) + 0.5) / N
dt = 1.0 / N
w_line = float(np.sum((2.0 * t + 4.0 * t) * dt))
w_para = float(np.sum((2.0 * t + 4.0 * (t ** 2) * (2.0 * t)) * dt))
loop_G = float(np.sum((2.0 * cx * (-cy) + 4.0 * cy * cx) * dth))
print("curl G:", round(curl_fd(G, 0.3, -0.4), 6) + 0.0)
print("work line:", round(w_line, 3), "parabola:", round(w_para, 3), "loop:", round(loop_G, 6) + 0.0)

# Laplacian of 2D standard Gaussian density and log-density
def gauss2d(x, y):
    return (1.0 / (2.0 * np.pi)) * np.exp(-0.5 * (x ** 2 + y ** 2))

def log_gauss2d(x, y):
    return -np.log(2.0 * np.pi) - 0.5 * (x ** 2 + y ** 2)

def lap_fd(fn, x, y, h=1e-4):
    return float((fn(x + h, y) - 2 * fn(x, y) + fn(x - h, y)) / (h ** 2)
                 + (fn(x, y + h) - 2 * fn(x, y) + fn(x, y - h)) / (h ** 2))

print("lap log p (0,0):", round(lap_fd(log_gauss2d, 0.0, 0.0), 3))
print("lap p (0,0):", round(lap_fd(gauss2d, 0.0, 0.0), 3), "-1/pi:", round(-1.0 / np.pi, 3))
print("lap p (2,0):", round(lap_fd(gauss2d, 2.0, 0.0), 3), "exact:", round(float(gauss2d(2.0, 0.0) * 2.0), 3))
```

## Where this shows up in LLMs

While autoregressive LLMs output tokens directly without solving spatial PDEs, diffusion and flow-matching models built on top of text encoders generate images, audio, and video using continuity, Fokker-Planck, and score-matching equations. Inside discrete text modeling itself, graph Laplacians govern spectral clustering and smoothing over token or citation graphs, and the instantaneous change-of-variables divergence formula underpins exact likelihood calculations in continuous latent-space models.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A vector field has positive divergence everywhere inside a closed disk. What does the divergence theorem say about the net outward flux across the boundary?",
      "options": [
        "It is strictly zero",
        "It is strictly negative",
        "It is strictly positive",
        "It equals the circulation around the boundary"
      ],
      "answer": 2,
      "explain": "The divergence theorem equates outward boundary flux to the integral of divergence over the interior. Integrating a positive quantity over a positive area gives a positive flux."
    },
    {
      "q": "In the worked example, F(x, y) = (2x - y, x + 3y) on the unit disk has what flux and circulation?",
      "options": [
        "Flux 2*pi and circulation 5*pi",
        "Flux 5*pi and circulation 2*pi",
        "Flux 5*pi and circulation 0",
        "Flux 0 and circulation 2*pi"
      ],
      "answer": 1,
      "explain": "Divergence is 2 + 3 = 5, so flux is 5*pi (about 15.708). Scalar curl is 1 - (-1) = 2, so circulation is 2*pi (about 6.283). The first option swaps them."
    },
    {
      "q": "Why must the exact score function s(x) = grad log p(x) of a C^2 positive density have zero curl?",
      "options": [
        "Because probability densities always sum to one",
        "Because the divergence theorem cancels the derivatives",
        "Because the score is always constant",
        "Because the curl of any C^2 gradient field vanishes identically"
      ],
      "answer": 3,
      "explain": "By Clairaut's theorem, mixed second partial derivatives are equal, so curl(grad f) = 0 identically. Learned score networks are not always exact gradients, so they can exhibit nonzero curl."
    },
    {
      "q": "In a continuous normalizing flow dx/dt = v_t(x), which operator updates log p_t(x(t)) along a trajectory?",
      "options": [
        "The negative divergence of v_t",
        "The curl of v_t",
        "The norm of v_t",
        "The line integral of v_t"
      ],
      "answer": 0,
      "explain": "The instantaneous change-of-variables formula is d/dt log p_t(x(t)) = -div v_t(x(t)). Expanding velocity spreads probability out and lowers log-density, while contracting velocity concentrates it."
    }
  ]
}
```
