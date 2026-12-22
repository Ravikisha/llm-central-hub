---
title: "Integration and multiple integrals"
summary: "Integrals accumulate area, volume and probability, linking derivatives, coordinate changes via the Jacobian determinant, and expectations in machine learning."
---

A derivative measures an instantaneous rate of change; an integral reverses that view and accumulates tiny contributions into a total. In machine learning, continuous probabilities, normalizing constants, expected losses, and coordinate transforms all depend on single and multiple integrals.

Drag left and right in the sketch to change the number of midpoint rectangles $n$ from 2 to 40 under $f(x) = 3x^2$ on $[0, 2]$. Watch the sum converge toward the exact area of $8.000$.

```p5
// @title Midpoint Riemann sum under 3x^2
// @height 340
// @caption Drag left or right to change the rectangle count n from 2 to 40.
function sketch(p, size) {
  var n = 4;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function inside() {
    return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height;
  }
  function fn(x) { return 3 * x * x; }
  p.mouseDragged = function () {
    if (!inside()) return;
    n = Math.round(p.constrain(p.map(p.mouseX, 56, p.width - 24, 2, 40), 2, 40));
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 24, T = 56, B = p.height - 44;
    var xMin = 0, xMax = 2, yMin = 0, yMax = 12.5;
    function X(x) { return L + ((x - xMin) / (xMax - xMin)) * (R - L); }
    function Y(y) { return B - ((y - yMin) / (yMax - yMin)) * (B - T); }
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    for (var g = 0; g <= 12; g += 3) { p.line(L, Y(g), R, Y(g)); }
    p.stroke(20, 24, 31);
    p.line(L, Y(0), R, Y(0));
    p.line(L, T, L, B);
    var dx = (xMax - xMin) / n;
    var total = 0;
    for (var i = 0; i < n; i++) {
      var xL = xMin + i * dx;
      var xM = xL + dx * 0.5;
      var h = fn(xM);
      total += h * dx;
      p.noFill(); p.stroke(14, 140, 122); p.strokeWeight(1.5);
      p.rect(X(xL), Y(h), X(xL + dx) - X(xL), Y(0) - Y(h));
      p.noStroke(); p.fill(255, 79, 31);
      p.circle(X(xM), Y(h), n <= 20 ? 6 : 4);
    }
    p.noFill(); p.stroke(36, 70, 216); p.strokeWeight(2.5);
    p.beginShape();
    for (var s = 0; s <= 100; s++) {
      var xv = xMin + (s / 100) * (xMax - xMin);
      p.vertex(X(xv), Y(fn(xv)));
    }
    p.endShape();
    p.noStroke(); p.fill(110, 118, 129); p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 12; g += 3) { p.text(g, L - 8, Y(g)); }
    p.textAlign(p.CENTER, p.TOP);
    for (var tx = 0; tx <= 2; tx += 0.5) { p.text(tx.toFixed(1), X(tx), B + 6); }
    p.text("x", (L + R) / 2, B + 24);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("n = " + n + " rectangles   sum = " + total.toFixed(4) + "   exact = 8.0000", L, 12);
    p.fill(110, 118, 129);
    p.text("abs error = " + Math.abs(8 - total).toFixed(4) + "   (drag left or right to refine)", L, 32);
  };
}
```

## The Riemann integral

Divide a closed, bounded interval $[a, b]$ into $n$ subintervals with endpoints $a = x_0 < x_1 < \dots < x_n = b$ and widths $\Delta x_i = x_i - x_{i-1}$. Choose any sample point $x_i^* \in [x_{i-1}, x_i]$ and form the **Riemann sum** $\sum_{i=1}^n f(x_i^*) \Delta x_i$.

If this sum converges to a unique finite number $I$ regardless of the sample points whenever the mesh size $\max_i \Delta x_i \to 0$, then $f$ is **Riemann integrable** on $[a, b]$ and

$$
\int_a^b f(x)\,dx = \lim_{\max \Delta x_i \to 0} \sum_{i=1}^n f(x_i^*) \Delta x_i
$$

Here $\int_a^b$ denotes signed area (regions below the axis count negatively). A sufficient condition is that $f$ is continuous on $[a, b]$, or bounded on $[a, b]$ with finitely many discontinuities. The integral is linear in $f$ and additive over adjacent intervals: $\int_a^b = \int_a^c + \int_c^b$.

## The fundamental theorem of calculus

The **Fundamental Theorem of Calculus (FTC)** connects differentiation and integration. Both parts assume $f$ is continuous on $[a, b]$:

- **Part 1 (accumulation):** define $F(x) = \int_a^x f(t)\,dt$ for $x \in [a, b]$. Then $F$ is continuous on $[a, b]$, differentiable on $(a, b)$, and $F'(x) = f(x)$.
- **Part 2 (evaluation):** if $F$ is any antiderivative on $[a, b]$ with $F'(x) = f(x)$ on $(a, b)$ and $F$ continuous on $[a, b]$, then

$$
\int_a^b f(x)\,dx = F(b) - F(a)
$$

In probability, Part 1 says a continuous cumulative distribution function $F(x) = \int_{-\infty}^x p(t)\,dt$ differentiates back to the density $p(x)$ wherever $p$ is continuous.

## Double and triple integrals

In two dimensions, partition a rectangle $R = [a, b] \times [c, d]$ into tiny boxes of area $\Delta x\,\Delta y$ and sum $f(x_i^*, y_j^*) \Delta x\,\Delta y$. The limit is the **double integral** $\iint_R f(x, y)\,dA$, representing signed volume under the surface $z = f(x, y)$.

By **Fubini's theorem**, if $f$ is continuous on $R$ (more generally, Lebesgue integrable with $\iint_R |f|\,dA < \infty$), the double integral equals either **iterated integral**:

$$
\iint_R f(x, y)\,dA = \int_c^d \!\left(\int_a^b f(x, y)\,dx\right) dy = \int_a^b \!\left(\int_c^d f(x, y)\,dy\right) dx
$$

For a non-rectangular region, the inner bounds depend on the outer variable. Extending to three variables gives a **triple integral** $\iiint_B \rho(x, y, z)\,dV$, such as computing the total mass of a solid box $B$ with density $\rho$.

## Change of variables and the Jacobian determinant

In one dimension, substituting $x = g(u)$ rescales widths by $|g'(u)|$. In higher dimensions, let $T: U \to V$ be a continuously differentiable ($C^1$) bijection between open regions in $\mathbb{R}^d$ with a $C^1$ inverse (so its Jacobian determinant is nonzero on $U$). Then, for any integrable $f$ on $V$,

$$
\int_V f(\mathbf{x})\,d\mathbf{x} = \int_U f(T(\mathbf{u}))\,|\det J_T(\mathbf{u})|\,d\mathbf{u}
$$

Here $J_T(\mathbf{u})$ is the Jacobian matrix of $T$ (defined in [Matrix calculus and Jacobians](/courses/math/matrix-calculus-and-jacobians)), and $|\det J_T(\mathbf{u})|$ measures local volume distortion (introduced in [Matrices as transformations](/courses/math/matrices-as-transformations)).

Two classic cases illustrate this factor:

- **Polar coordinates** $(r, \theta) \mapsto (r\cos\theta, r\sin\theta)$ with $r > 0, \theta \in (0, 2\pi)$: $\det J_T = r(\cos^2\theta + \sin^2\theta) = r$, so $dx\,dy = r\,dr\,d\theta$.
- **Spherical coordinates** $(\rho, \phi, \theta)$ with polar angle $\phi \in (0, \pi)$: $|\det J_T| = \rho^2 \sin\phi$, so $dx\,dy\,dz = \rho^2\sin\phi\,d\rho\,d\phi\,d\theta$.

## Expectation as an integral

A continuous random variable $X$ has a **probability density function (PDF)** $p(x) \ge 0$ with $\int_{-\infty}^\infty p(x)\,dx = 1$. Its **expectation** and the expectation of any measurable transform $g(X)$ (requiring $\int |g(x)| p(x)\,dx < \infty$) are integrals:

$$
\mathbb{E}[X] = \int_{-\infty}^{\infty} x\,p(x)\,dx, \qquad \mathbb{E}[g(X)] = \int_{-\infty}^{\infty} g(x)\,p(x)\,dx
$$

The variance is $\operatorname{Var}(X) = \mathbb{E}[(X - \mathbb{E}[X])^2] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$. In $\mathbb{R}^d$, the single integral becomes a multiple integral $\mathbb{E}[g(\mathbf{X})] = \int_{\mathbb{R}^d} g(\mathbf{x}) p(\mathbf{x})\,d\mathbf{x}$. For an invertible transform $\mathbf{Y} = T(\mathbf{X})$, change of variables preserves total probability mass: $p_Y(\mathbf{y}) = p_X(T^{-1}(\mathbf{y}))\,|\det J_{T^{-1}}(\mathbf{y})|$. See [Gaussian distributions](/courses/math/gaussian-distributions) and [Monte Carlo and importance sampling](/courses/math/monte-carlo-and-importance-sampling) for high-dimensional examples.

## The worked example

**1D integral and FTC.** For $f(x) = 3x^2$ on $[0, 2]$, an antiderivative is $F(x) = x^3$, so FTC Part 2 gives $2^3 - 0^3 = 8.000000$. Midpoint Riemann sums with $n = 2, 4, 8, 64$ give $7.500000$, $7.875000$, $7.968750$, and $7.999512$: doubling $n$ cuts the error by a factor of four. By FTC Part 1 at $x = 1.5$, $F'(1.5) \approx 6.750000 = 3(1.5)^2$.

**Double integral via polar Jacobian.** Integrate $e^{-(x^2+y^2)}$ over the unit disk $D$ ($r \le 1$). Using $dx\,dy = r\,dr\,d\theta$:

$$
\iint_D e^{-(x^2+y^2)}\,dx\,dy = \int_0^{2\pi}\!\int_0^1 e^{-r^2} r\,dr\,d\theta = \pi(1 - e^{-1}) \approx 1.985865
$$

A $200 \times 200$ Cartesian grid gives $1.986310$ (error $0.000445$), while a polar grid gives $1.985874$ (error $0.000009$). At $(r = 0.5, \theta = \pi/3)$, $\det J_T = 0.500000$.

**Triple integral.** The mass of $[0, 1]^3$ with density $x + y + z$ is $\int_0^1\!\int_0^1\!\int_0^1 (x+y+z)\,dx\,dy\,dz = 0.5 + 0.5 + 0.5 = 1.500000$.

**Expectation and density transform.** For $X \sim \operatorname{Uniform}(0, 2)$ with $p(x) = 0.5$, $\int p(x)\,dx = 1.000000$, $\mathbb{E}[X] = 1.000000$, $\mathbb{E}[X^2] = 4/3 \approx 1.333333$, and $\operatorname{Var}(X) = 1/3 \approx 0.333333$. Setting $Y = 2X + 1$ maps $[0, 2]$ to $[1, 5]$ with $|dx/dy| = 0.5$, so $p_Y(y) = 0.25$, total probability stays $1.000000$, and $\mathbb{E}[Y] = 3.000000$.

## Try it in Python

```python
import numpy as np

def f1(x):
    return 3.0 * x * x

exact_1d = 8.0
print(f"1D integral of 3x^2 on [0,2]: exact = {exact_1d:.6f}")
for n in (2, 4, 8, 64):
    dx = 2.0 / n
    mids = np.linspace(dx / 2.0, 2.0 - dx / 2.0, n)
    approx = float(np.sum(f1(mids)) * dx)
    print(f"  n={n:>2d}: midpoint_sum={approx:.6f}, abs_err={abs(approx - exact_1d):.6f}")

def F_num(x, n=2000):
    dx = x / n
    mids = np.linspace(dx / 2.0, x - dx / 2.0, n)
    return float(np.sum(f1(mids)) * dx)

h = 1e-4
print(f"FTC Part 1 at x=1.5: F'(1.5)~{(F_num(1.5 + h) - F_num(1.5 - h)) / (2 * h):.6f}, f(1.5)={f1(1.5):.6f}")

exact_disk = float(np.pi * (1.0 - np.exp(-1.0)))
print(f"\nDouble integral on unit disk: polar exact = {exact_disk:.6f}")
m = 200
edges = np.linspace(-1.0, 1.0, m + 1)
c = 0.5 * (edges[:-1] + edges[1:])
dx = 2.0 / m
X, Y = np.meshgrid(c, c)
mask = (X * X + Y * Y) <= 1.0
cart = float(np.sum(np.exp(-(X[mask] ** 2 + Y[mask] ** 2))) * dx * dx)
print(f"  Cartesian grid (200x200): approx={cart:.6f}, abs_err={abs(cart - exact_disk):.6f}")

nr = 200
dr = 1.0 / nr
rc = np.linspace(dr / 2.0, 1.0 - dr / 2.0, nr)
pol = float(np.sum(np.exp(-(rc ** 2)) * rc) * dr * 2.0 * np.pi)
print(f"  Polar radial grid (200 bins, exact in theta): approx={pol:.6f}, abs_err={abs(pol - exact_disk):.6f}")

r0, t0 = 0.5, np.pi / 3.0
J = np.array([[np.cos(t0), -r0 * np.sin(t0)], [np.sin(t0), r0 * np.cos(t0)]])
print(f"  Jacobian det at (r=0.5, theta=pi/3): {np.linalg.det(J):.6f}")

k = 20
cg = (np.arange(k) + 0.5) / k
Xg, Yg, Zg = np.meshgrid(cg, cg, cg, indexing="ij")
print(f"\nTriple integral on [0,1]^3: exact=1.500000, grid={float(np.sum(Xg + Yg + Zg) / (k ** 3)):.6f}")

n_int = 2000
dx_u = 2.0 / n_int
xs = np.linspace(dx_u / 2.0, 2.0 - dx_u / 2.0, n_int)
px = np.full_like(xs, 0.5)
ex = float(np.sum(xs * px) * dx_u)
ex2 = float(np.sum((xs ** 2) * px) * dx_u)
print(f"\nUniform(0,2): int={float(np.sum(px) * dx_u):.6f}, E[X]={ex:.6f}, E[X^2]={ex2:.6f}, Var={ex2 - ex**2:.6f}")

dy = 4.0 / n_int
ys = np.linspace(1.0 + dy / 2.0, 5.0 - dy / 2.0, n_int)
py = np.full_like(ys, 0.25)
print(f"Y=2X+1: int={float(np.sum(py) * dy):.6f}, E[Y]={float(np.sum(ys * py) * dy):.6f}")
```

## Where this shows up in AI and ML

Training objectives are expectations written as integrals over data distributions, including cross-entropy and KL divergence (see [KL divergence and maximum likelihood](/courses/math/kl-divergence-and-mle)). Normalizing flows apply the multivariate change-of-variables formula directly, choosing invertible layers whose Jacobian determinant is fast to compute. Because high-dimensional integrals quickly defeat grid-based Riemann sums, modern systems approximate them with Monte Carlo sampling.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "When does Fubini's theorem allow swapping the order of integration on a bounded rectangle?",
      "options": [
        "Only when f(x, y) is strictly positive everywhere",
        "When f is continuous (or more generally absolutely integrable) on the rectangle",
        "Only when the rectangle is a square",
        "For every function, including those that diverge"
      ],
      "answer": 1,
      "explain": "Continuity on a closed bounded rectangle (or finite integral of |f|) guarantees both iterated integrals exist and match."
    },
    {
      "q": "In the worked example, why is the polar integrand exp(-r^2) * r instead of exp(-r^2)?",
      "options": [
        "Because the upper limit of r is 1",
        "Because theta runs from 0 to 2*pi",
        "Because exp(-r^2) is negative without r",
        "Because the Jacobian determinant of polar coordinates is r, scaling each area element"
      ],
      "answer": 3,
      "explain": "Polar grid cells grow wider as radius r increases. Multiplying by |det J| = r accounts for that area stretch."
    },
    {
      "q": "If X ~ Uniform(0, 2) and Y = 2X + 1, what is the probability density p_Y(y) on [1, 5]?",
      "options": ["0.25", "0.50", "1.00", "2.00"],
      "answer": 0,
      "explain": "Stretching the interval from length 2 to length 4 multiplies the density by |dx/dy| = 1/2, turning 0.50 into 0.25 so the total area stays 1."
    },
    {
      "q": "According to the Fundamental Theorem of Calculus Part 1, if f is continuous and F(x) = integral from a to x of f(t) dt, what is F'(x)?",
      "options": ["F(x) - f(a)", "f'(x)", "f(x)", "0"],
      "answer": 2,
      "explain": "Differentiating the accumulated area up to x recovers the height of the curve at x, namely f(x)."
    }
  ]
}
```
