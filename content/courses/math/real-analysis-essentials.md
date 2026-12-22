---
title: "Real analysis essentials: convergence, compactness, and Lipschitz continuity"
summary: "Sequences, completeness, compactness, uniform convergence, and Lipschitz continuity explain when optimization iterates settle, minima exist, and neural networks stay stable."
---

Optimization produces long sequences of parameter vectors. Before trusting them, we ask three questions: do iterates settle on a limit, does a minimum exist, and do small input changes stay small? Real analysis answers each with exact theorems and conditions.

Drag left and right in the sketch below to vary $n$ from 1 to 40. The cobalt curve is $f_n(x) = x^n$ on $[0, 1]$. The teal dot at $x = 0.85$ drops toward zero, while the orange dot at $x_n = 0.5^{1/n}$ slides right and stays stuck at height 0.50.

```p5
// @title Pointwise versus uniform convergence of x^n
// @height 340
// @caption Drag left and right to change n from 1 to 40. The teal max on [0, 0.85] drops to zero while the orange point stays at height 0.5.
function sketch(p, size) {
  var n = 8;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateN() {
    var L = Math.max(52, p.width * 0.08);
    var R = p.width - 24;
    n = Math.round(p.constrain(p.map(p.mouseX, L, R, 1, 40), 1, 40));
  }
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateN();
    }
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateN();
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = Math.max(52, p.width * 0.08);
    var R = p.width - 24;
    var T = 56;
    var B = p.height - 46;
    function X(x) { return L + x * (R - L); }
    function Y(y) { return B - y * (B - T); }

    p.noStroke();
    p.fill(14, 140, 122, 20);
    p.rect(X(0), T, X(0.85) - X(0), B - T);

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) {
      var gv = g * 0.25;
      p.line(L, Y(gv), R, Y(gv));
    }
    p.line(X(0.85), T, X(0.85), B);

    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    p.stroke(110, 118, 129);
    p.strokeWeight(2);
    p.line(X(0), Y(0), X(0.99), Y(0));

    p.noFill();
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.beginShape();
    for (var i = 0; i <= 160; i++) {
      var xv = i / 160;
      p.vertex(X(xv), Y(Math.pow(xv, n)));
    }
    p.endShape();

    var xHalf = Math.pow(0.5, 1 / n);
    var ySub = Math.pow(0.85, n);
    p.stroke(255, 79, 31, 140);
    p.strokeWeight(1.5);
    p.line(X(xHalf), Y(0), X(xHalf), Y(0.5));
    p.stroke(14, 140, 122, 160);
    p.line(X(0.85), Y(0), X(0.85), Y(ySub));

    p.noStroke();
    p.fill(14, 140, 122);
    p.circle(X(0.85), Y(ySub), 9);
    p.fill(255, 79, 31);
    p.circle(X(xHalf), Y(0.5), 9);
    p.fill(20, 24, 31);
    p.circle(X(1), Y(1), 7);
    p.fill(250, 250, 251);
    p.stroke(110, 118, 129);
    p.strokeWeight(1.5);
    p.circle(X(1), Y(0), 7);

    p.noStroke();
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("n = " + n + "   f_n(x) = x^n", L, 12);
    p.fill(14, 140, 122);
    p.text("max on [0, 0.85]: " + ySub.toFixed(3), L + 145, 12);
    p.fill(255, 79, 31);
    p.text("x_n at height 0.50: " + xHalf.toFixed(3) + "   sup on [0, 1): 1.000", L, 32);

    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 4; g++) {
      p.text((g * 0.25).toFixed(2), L - 8, Y(g * 0.25));
    }
    p.textAlign(p.CENTER, p.TOP);
    for (var tx = 0; tx <= 4; tx++) {
      p.text((tx * 0.25).toFixed(2), X(tx * 0.25), B + 7);
    }
    p.text("input x on [0, 1]", (L + R) / 2, B + 26);
  };
}
```

## Sequences and convergence

A real **sequence** $(x_n)_{n=1}^{\infty}$ maps positive integers to $\mathbb{R}$. It **converges** to $L \in \mathbb{R}$, written $\lim_{n \to \infty} x_n = L$, if for every $\varepsilon > 0$ there exists $N \in \mathbb{N}$ such that $|x_n - L| < \varepsilon$ for all $n \ge N$. Here $\varepsilon$ is the tolerance, $N$ is the cutoff index, and $|x_n - L|$ is the error. Convergent limits are unique. In $\mathbb{R}^d$, replace $|x_n - L|$ with a norm $\|x_n - L\|$ (see [Norms, projections and Gram-Schmidt](/courses/math/norms-projections-and-gram-schmidt)).

The **monotone convergence theorem** avoids naming $L$ upfront: every non-decreasing real sequence bounded above converges to its least upper bound $\sup_n x_n$, and every non-increasing sequence bounded below converges to its greatest lower bound. A non-negative loss that decreases each step must therefore converge to some floor, even when parameters keep drifting.

## Cauchy sequences and completeness

A sequence $(x_n)$ is **Cauchy** if for every $\varepsilon > 0$ there exists $N \in \mathbb{N}$ such that $|x_m - x_n| < \varepsilon$ for all $m, n \ge N$. Here $m$ and $n$ are indices past $N$. Every convergent sequence is Cauchy. A metric space is **complete** if every Cauchy sequence converges to a point inside that space.

The reals $\mathbb{R}$ (and $\mathbb{R}^d$ under any norm) are complete, while the rationals $\mathbb{Q}$ are not. The Babylonian sequence $a_0 = 1$, $a_{k+1} = \frac{1}{2}(a_k + 2/a_k)$ stays in $\mathbb{Q}$ and is Cauchy, yet its limit $\sqrt{2}$ lies outside $\mathbb{Q}$.

Completeness powers the **Banach fixed-point theorem**. Let $(X, d)$ be a nonempty complete metric space and $T : X \to X$ a **contraction** with constant $q \in [0, 1)$, so $d(T(x), T(y)) \le q\,d(x, y)$ for all $x, y \in X$. Then $T$ has a unique fixed point $x^* \in X$ with $T(x^*) = x^*$, the iteration $x_{k+1} = T(x_k)$ converges from any $x_0 \in X$, and:

$$
d(x_k, x^*) \le \frac{q^k}{1 - q}\,d(x_1, x_0)
$$

Here $d$ is the metric, $q$ is the contraction factor, and $k$ is the step count.

## Compactness

A subset $K \subseteq \mathbb{R}^d$ is **compact** if every open cover of $K$ admits a finite subcover. In Euclidean space $\mathbb{R}^d$, two theorems turn this into a practical test:

- **Heine-Borel:** $K \subseteq \mathbb{R}^d$ is compact if and only if it is closed (contains its limit points) and bounded (fits in a finite ball).
- **Bolzano-Weierstrass (sequential compactness):** $K \subseteq \mathbb{R}^d$ is compact if and only if every sequence in $K$ has a subsequence converging in $K$.

Finite dimension is required: the closed unit ball in an infinite-dimensional Hilbert space is closed and bounded but not compact.

By the **extreme value theorem**, any continuous $f : K \to \mathbb{R}$ on a nonempty compact set $K$ attains both its global minimum and maximum inside $K$. That explains why norm constraints guarantee a minimizer, whereas $e^{-x}$ on $\mathbb{R}$ approaches $0$ without ever reaching it.

## Uniform convergence

A sequence of functions $f_n : S \to \mathbb{R}$ converges **pointwise** to $f$ if $\lim_{n \to \infty} f_n(x) = f(x)$ for each fixed $x \in S$. It converges **uniformly** to $f$ on $S$ if the worst-case gap vanishes:

$$
\lim_{n \to \infty} \sup_{x \in S} |f_n(x) - f(x)| = 0
$$

Here $\sup_{x \in S}$ is the supremum over $S$. In the sketch, $f_n(x) = x^n$ converges pointwise on $[0, 1]$ to $0$ for $x < 1$ and $1$ at $x = 1$. That limit is discontinuous because convergence is not uniform on $[0, 1)$: at $x_n = 0.5^{1/n}$, $f_n(x_n) = 0.5$, and the supremum stays $1$. On the compact subinterval $[0, 0.85]$, the worst-case error is $0.85^n \to 0$, so convergence is uniform.

If each $f_n$ is continuous and $f_n \to f$ uniformly on $S$, then $f$ is continuous (the **uniform limit theorem**), and on $[a, b]$ we may swap limit and integral: $\lim_{n \to \infty} \int_a^b f_n(x)\,dx = \int_a^b f(x)\,dx$. Uniform bounds across hypothesis classes also drive [Statistical learning theory](/courses/math/statistical-learning-theory).

## Lipschitz continuity

A map $f : X \to Y$ between normed spaces is **$L$-Lipschitz** ($L \ge 0$) if for all $x, y \in X$:

$$
\|f(x) - f(y)\|_Y \le L\,\|x - y\|_X
$$

Here $\|\cdot\|_X$ and $\|\cdot\|_Y$ are norms, and $L$ bounds the maximum stretch. Every Lipschitz map is uniformly continuous, though not every continuous map is Lipschitz (for example, $\sqrt{x}$ on $[0, 1]$).

- **Derivative test:** if $f : C \to \mathbb{R}$ is differentiable on a convex set $C \subseteq \mathbb{R}^d$, it is $L$-Lipschitz in $\ell_2$ iff $\|\nabla f(x)\|_2 \le L$ for all $x \in C$.
- **Composition:** if $f$ is $L_f$-Lipschitz and $g$ is $L_g$-Lipschitz, then $g \circ f$ is $(L_g L_f)$-Lipschitz.
- **$L$-smoothness:** if $\nabla f$ is $L$-Lipschitz, a convex $L$-smooth loss with a minimizer descends and converges under [Gradients and gradient descent](/courses/math/gradient-descent) for fixed step size $0 < \eta < 2/L$, while $\eta > 2/L$ can diverge.

## Worked example

1. **Cauchy sequence in $\mathbb{Q}$.** Babylonian iteration for $\sqrt{2}$ gives $a_0 = 1$, $a_1 = 3/2 = 1.500000$, $a_2 = 17/12 \approx 1.416667$, and $a_3 = 577/408 \approx 1.414216$ ($a_3^2 \approx 2.000006$, error $\approx 0.000002$).
2. **Banach fixed point.** On $[0, 1]$, $T(x) = \cos(x)$ maps $[0, 1]$ into itself with contraction factor $q = \sin(1) \approx 0.8415 < 1$. From $x_0 = 0$, $x_1 = 1$, $x_2 \approx 0.540302$, $x_6 \approx 0.701369$, approaching $x^* \approx 0.739085$. The bound at $k = 6$ is $q^6 / (1 - q) \approx 2.239371$, well above $|x_6 - x^*| \approx 0.0377$.
3. **Uniform versus pointwise convergence.** For $f_n(x) = x^n$:

| $n$ | $f_n(0.90)$ | $\sup_{[0, 0.85]} |f_n|$ | $\sup_{[0, 1)} |f_n|$ | $\int_0^1 x^n\,dx$ |
|---|---|---|---|---|
| 1 | 0.9000 | 0.8500 | 1.0000 | 0.5000 |
| 5 | 0.5905 | 0.4437 | 1.0000 | 0.1667 |
| 10 | 0.3487 | 0.1969 | 1.0000 | 0.0909 |
| 20 | 0.1216 | 0.0388 | 1.0000 | 0.0476 |
| 40 | 0.0148 | 0.0015 | 1.0000 | 0.0244 |

4. **Lipschitz composition.** For $f(x) = \sigma(3\tanh(2x + 0.5))$, $|\tanh'| \le 1$ gives $L_h = 2$, and $|\sigma'| \le 0.25$ gives $L_g = 0.75$. The product bound $L \le 1.500$ matches the maximum observed slope $1.500$ on $[-3, 3]$ (attained at $x = -0.25$).
5. **$L$-smooth gradient descent.** For $f(x) = 2x^2$, $f'(x) = 4x$, so $L = 4$ and $2/L = 0.500$. From $x_0 = 1.0$: $\eta = 0.30$ shrinks ($1.0000, -0.2000, 0.0400, -0.0080, 0.0016, -0.0003$), $\eta = 0.25$ stops at $0.0000$ in one step, $\eta = 0.50$ oscillates ($1.0000, -1.0000, \dots$), and $\eta = 0.60$ diverges ($1.0000, -1.4000, 1.9600, -2.7440, 3.8416, -5.3782$).

## Code

```python
import math
import numpy as np

print("=== 1. Babylonian sequence for sqrt(2) (Cauchy in Q) ===")
a = 1.0
for k in range(5):
    print(f"k={k}: a_k={a:.6f}, a_k^2={a*a:.6f}, |a_k - sqrt(2)|={abs(a - math.sqrt(2)):.6f}")
    a = 0.5 * (a + 2.0 / a)

print("\n=== 2. Banach fixed point for T(x) = cos(x) on [0, 1] ===")
q = math.sin(1.0)
x0 = 0.0
d0 = abs(math.cos(x0) - x0)
x = x0
print(f"contraction constant q = sin(1) = {q:.4f}")
for k in range(7):
    x_next = math.cos(x)
    step = abs(x_next - x)
    bound = (q ** k / (1.0 - q)) * d0
    print(f"k={k}: x_k={x:.6f}, |x_(k+1)-x_k|={step:.6f}, a_priori_bound={bound:.6f}")
    x = x_next

xf = x
for _ in range(200):
    xf = math.cos(xf)
print(f"fixed point x* = {xf:.6f}, cos(x*) = {math.cos(xf):.6f}")

print("\n=== 3. Pointwise vs uniform convergence: f_n(x) = x^n ===")
for n in (1, 5, 10, 20, 40):
    print(
        f"n={n:2d}: f_n(0.90)={0.9**n:.4f}, sup_[0,0.85]={0.85**n:.4f}, "
        f"sup_[0,1)=1.0000, int_0^1={1.0/(n+1):.4f}"
    )

print("\n=== 4. Lipschitz constant of a composed 2-layer scalar map ===")
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def net(z):
    return sigmoid(3.0 * np.tanh(2.0 * z + 0.5))

zs = np.linspace(-3.0, 3.0, 6001)
max_slope = float(np.max(np.abs(np.diff(net(zs)) / np.diff(zs))))
print(f"upper bound L_h * L_g = {2.0 * 0.75:.3f}, max observed |slope| = {max_slope:.3f}")

print("\n=== 5. L-smooth gradient descent on f(x) = 2x^2 (L = 4) ===")
L = 4.0
print(f"stability limit 2/L = {2.0 / L:.3f}")
for eta in (0.25, 0.30, 0.50, 0.60):
    xs = [1.0]
    for _ in range(5):
        xs.append(xs[-1] - eta * 4.0 * xs[-1])
    print(f"eta={eta:.2f}: " + ", ".join(f"{v:.4f}" for v in xs))
```

## Where this shows up in LLMs

Deep transformers compose dozens of layers; residual connections, normalization, and spectral constraints keep layer Lipschitz constants from multiplying into exploding activations or gradients. Gradient clipping caps step size when curvature spikes, and $L$-smoothness justifies warmup schedules. Contraction mappings explain convergence of Bellman operators in reinforcement learning, and Lipschitz duality anchors [Optimal transport and Wasserstein distance](/courses/math/optimal-transport-and-wasserstein).

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does the Babylonian sequence for sqrt(2) fail to converge inside the rational numbers Q?",
      "options": [
        "Its terms grow toward infinity",
        "It is Cauchy, but Q is not complete, so its limit sqrt(2) is missing from Q",
        "It alternates between two rational numbers forever",
        "It is not a sequence of real numbers"
      ],
      "answer": 1,
      "explain": "Every term is rational and the gaps between terms shrink to zero, so the sequence is Cauchy. Because Q lacks irrational limits like sqrt(2), it fails completeness."
    },
    {
      "q": "In the worked example with f_n(x) = x^n, why is convergence uniform on [0, 0.85] but not on [0, 1)?",
      "options": [
        "f_n(x) is discontinuous on [0, 1)",
        "The integral over [0, 1] diverges",
        "On [0, 0.85] the worst-case error 0.85^n shrinks to 0, while on [0, 1) the supremum stays equal to 1",
        "Pointwise convergence fails at x = 0.5"
      ],
      "answer": 2,
      "explain": "Uniform convergence requires the supremum of |f_n(x) - f(x)| over the entire domain to vanish. On [0, 1), you can always pick x close enough to 1 that x^n stays near 1, whereas on [0, 0.85] the maximum is bounded by 0.85^n."
    },
    {
      "q": "For f(x) = 2x^2 (so f'(x) = 4x and L = 4), what happens to gradient descent from x_0 = 1.0 when step size eta = 0.60?",
      "options": [
        "It diverges with alternating sign because eta exceeds 2/L = 0.50",
        "It hits x = 0 in one step",
        "It converges monotonically to 0",
        "It oscillates forever between 1 and -1"
      ],
      "answer": 0,
      "explain": "Each step multiplies x by 1 - 4(0.60) = -1.40, so the magnitude grows every iteration (1.0, -1.4, 1.96, -2.744). Exact oscillation between 1 and -1 happens at eta = 0.50, and one-step convergence happens at eta = 0.25."
    },
    {
      "q": "Which hypothesis guarantees that a continuous real-valued function attains both a global minimum and a global maximum on a subset K of R^d?",
      "options": [
        "K is open and connected",
        "K is finite only",
        "f is differentiable everywhere",
        "K is nonempty and compact (closed and bounded in R^d)"
      ],
      "answer": 3,
      "explain": "By the extreme value theorem and Heine-Borel, continuity on a nonempty closed and bounded subset of R^d guarantees the minimum and maximum are attained inside K. Open or unbounded sets can leave extrema unattained."
    }
  ]
}
```
