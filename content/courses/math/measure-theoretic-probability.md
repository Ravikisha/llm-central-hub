---
title: "Measure-theoretic probability: sigma-algebras, Lebesgue integration, and Radon-Nikodym derivatives"
summary: "Sigma-algebras, measures, Lebesgue integration, and Radon-Nikodym derivatives put discrete sums, continuous densities, expectations, and likelihood ratios on one foundation."
---

Introductory probability separates discrete sums from continuous integrals. That split breaks on hybrid variables, such as a ReLU output that puts half its mass on exact zero and spreads the rest smoothly above zero. Measure theory unifies discrete, continuous, and mixed probability in one framework.

Drag left and right below to vary $m$, the number of horizontal output levels from 2 to 16. The **Lebesgue integral** slices the vertical value axis into height bands and measures the domain set $A_k$ landing in each band. Watch the orange band highlight one height level splitting across both peaks.

```p5
// @title Lebesgue horizontal slicing and simple functions
// @height 340
// @caption Drag left and right to change the number of horizontal levels m. Watch the simple-function integral approach the curve's area.
function sketch(p, size) {
  var m = 6;
  var samples = 240;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function f(x) {
    var a = 0.85 * Math.exp(-Math.pow((x - 0.34) / 0.14, 2));
    var b = 0.65 * Math.exp(-Math.pow((x - 0.72) / 0.13, 2));
    return a + b;
  }
  function updateM() {
    var L = Math.max(52, p.width * 0.08);
    var R = p.width - 24;
    m = Math.round(p.constrain(p.map(p.mouseX, L, R, 2, 16), 2, 16));
  }
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateM();
    }
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateM();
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

    var kStar = Math.floor(m / 2);
    var yLoStar = kStar / m;
    var dx = 1 / samples;
    var trueArea = 0;
    var simpleArea = 0;
    var starMeas = 0;

    p.noStroke();
    for (var i = 0; i < samples; i++) {
      var xm = (i + 0.5) * dx;
      var val = f(xm);
      trueArea += val * dx;
      var k = Math.min(m - 1, Math.floor(val * m));
      var yk = k / m;
      simpleArea += yk * dx;
      var x0 = X(i * dx);
      var w = X((i + 1) * dx) - x0 + 0.6;
      if (yk > 0) {
        p.fill(36, 70, 216, 48);
        p.rect(x0, Y(yk), w, B - Y(yk));
      }
      if (k === kStar) {
        starMeas += dx;
        p.fill(255, 79, 31, 130);
        p.rect(x0, Y(yLoStar), w, B - Y(yLoStar));
        p.fill(255, 79, 31, 210);
        p.rect(x0, B - 5, w, 5);
      }
    }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= m; g++) {
      p.line(L, Y(g / m), R, Y(g / m));
    }

    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    p.noFill();
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.beginShape();
    for (i = 0; i <= samples; i++) {
      var xv = i / samples;
      p.vertex(X(xv), Y(f(xv)));
    }
    p.endShape();

    p.noStroke();
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("m = " + m + " levels   simple sum: " + simpleArea.toFixed(3) + "   area: " + trueArea.toFixed(3), L, 12);
    p.fill(255, 79, 31);
    p.text("highlighted band y_k = " + yLoStar.toFixed(2) + "   measure lambda(A_k) = " + starMeas.toFixed(3), L, 32);

    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (var yt = 0; yt <= 4; yt++) {
      p.text((yt * 0.25).toFixed(2), L - 8, Y(yt * 0.25));
    }
    p.textAlign(p.CENTER, p.TOP);
    for (var xt = 0; xt <= 4; xt++) {
      p.text((xt * 0.25).toFixed(2), X(xt * 0.25), B + 7);
    }
    p.text("domain x on [0, 1] (orange bar marks level set A_k)", (L + R) / 2, B + 26);
  };
}
```

## Sigma-algebras and measurable spaces

Given a sample space $\Omega$, assigning a consistent length to *every* subset of $[0, 1]$ is impossible (non-measurable sets exist under the axiom of choice). Instead, we select a collection $\mathcal{F}$ of valid events called a **$\sigma$-algebra**:

1. $\Omega \in \mathcal{F}$.
2. If $A \in \mathcal{F}$, then $A^c = \Omega \setminus A \in \mathcal{F}$.
3. If $A_1, A_2, \dots \in \mathcal{F}$, then $\bigcup_{n=1}^{\infty} A_n \in \mathcal{F}$.

Hence $\emptyset \in \mathcal{F}$ and $\mathcal{F}$ is closed under countable intersections. The pair $(\Omega, \mathcal{F})$ is a **measurable space**. On $\mathbb{R}$, the **Borel $\sigma$-algebra** $\mathcal{B}(\mathbb{R})$ is the smallest $\sigma$-algebra containing all open intervals. Intuitively, $\mathcal{F}$ encodes what information an observer can distinguish.

## Measures and probability spaces

A **measure** $\mu : \mathcal{F} \to [0, \infty]$ satisfies $\mu(\emptyset) = 0$ and **countable additivity**: for pairwise disjoint $A_1, A_2, \dots \in \mathcal{F}$,

$$
\mu\!\left(\bigcup_{n=1}^{\infty} A_n\right) = \sum_{n=1}^{\infty} \mu(A_n)
$$

Here $A_n$ are disjoint events and $\mu(A_n)$ is each event's size. The triple $(\Omega, \mathcal{F}, \mu)$ is a **measure space**. It is **$\sigma$-finite** if $\Omega$ is a countable union of sets with finite measure. When $\mu(\Omega) = 1$, we write $P$ and call $(\Omega, \mathcal{F}, P)$ a **probability space** (see [Probability axioms and joint distributions](/courses/math/probability-axioms-and-joint-distributions)).

Three measures dominate ML: **counting measure** $\mu_{\text{count}}(A) = |A|$, **Lebesgue measure** $\lambda$ with $\lambda([a, b]) = b - a$, and **Dirac measure** $\delta_{x_0}(A) = 1$ if $x_0 \in A$ else $0$. A statement holds **$\mu$-almost everywhere** (**almost surely** for $P$) if exceptions lie in a set $N \in \mathcal{F}$ with $\mu(N) = 0$.

## Measurable functions and random variables

A map $f : (\Omega, \mathcal{F}) \to (S, \mathcal{G})$ is **measurable** if $f^{-1}(B) \in \mathcal{F}$ for every $B \in \mathcal{G}$, ensuring events involving $f$ have well-defined measures. A real **random variable** is an $(\mathcal{F}, \mathcal{B}(\mathbb{R}))$-measurable function $X : \Omega \to \mathbb{R}$. Its **pushforward measure** (law) on $(\mathbb{R}, \mathcal{B}(\mathbb{R}))$ is:

$$
P_X(B) = P(X^{-1}(B)) = P(X \in B)
$$

Here $B \in \mathcal{B}(\mathbb{R})$ is a Borel set, and $P_X$ places probability directly on $\mathbb{R}$.

## The Lebesgue integral

Instead of partitioning the domain axis like Riemann integration, Lebesgue integration partitions the **value axis** into heights and weights each height by its preimage's measure. It proceeds in three steps:

1. **Simple functions:** for $s = \sum_{k=1}^{m} a_k \mathbf{1}_{A_k}$ with $a_k \ge 0$ and disjoint $A_k \in \mathcal{F}$, set $\int_\Omega s\,d\mu = \sum_{k=1}^{m} a_k\,\mu(A_k)$ (with $0 \cdot \infty = 0$).
2. **Non-negative measurable $f \ge 0$:** define $\int_\Omega f\,d\mu = \sup \{ \int_\Omega s\,d\mu : 0 \le s \le f,\; s \text{ simple} \}$.
3. **General integrable $f$:** split $f = f^+ - f^-$ with $f^\pm = \max(\pm f, 0)$. If $\int |f|\,d\mu < \infty$, write $f \in L^1(\mu)$ and set $\int f\,d\mu = \int f^+\,d\mu - \int f^-\,d\mu$.

Two theorems justify swapping limits and integrals:

- **Monotone convergence (MCT):** if measurable $0 \le f_1 \le f_2 \le \dots$ increases pointwise to $f$, then $\lim_{n \to \infty} \int f_n\,d\mu = \int f\,d\mu$.
- **Dominated convergence (DCT):** if measurable $f_n \to f$ $\mu$-a.e. and $|f_n| \le g$ $\mu$-a.e. for some integrable $g \ge 0$, then $\lim_{n \to \infty} \int f_n\,d\mu = \int f\,d\mu$.

DCT underpins differentiating under an expectation in policy-gradient and variational training.

## Expectation

For integrable $X$ on $(\Omega, \mathcal{F}, P)$, **expectation** is the Lebesgue integral:

$$
\mathbb{E}[X] = \int_\Omega X(\omega)\,dP(\omega) = \int_{\mathbb{R}} x\,dP_X(x)
$$

Here $P$ is the base probability measure and $P_X$ is the law of $X$. By the same change-of-variables rule, $\mathbb{E}[g(X)] = \int_{\mathbb{R}} g(x)\,dP_X(x)$. One formula covers discrete sums, continuous densities, and mixed laws.

## Densities as Radon-Nikodym derivatives

A measure $\nu$ is **absolutely continuous** with respect to $\mu$ ($\nu \ll \mu$) if $\mu(A) = 0$ implies $\nu(A) = 0$ for every $A \in \mathcal{F}$. By the **Radon-Nikodym theorem**, if $\mu, \nu$ are $\sigma$-finite and $\nu \ll \mu$, there is a measurable $h : \Omega \to [0, \infty)$ (unique $\mu$-a.e.) such that for all $A \in \mathcal{F}$:

$$
\nu(A) = \int_A h\,d\mu
$$

We call $h = \frac{d\nu}{d\mu}$ the **Radon-Nikodym derivative**. Special cases include:

- **PDF:** $p(x) = \frac{dP_X}{d\lambda}(x)$ when $P_X \ll \lambda$. A Dirac mass $\delta_0$ fails $\delta_0 \ll \lambda$ (since $\lambda(\{0\}) = 0$ while $\delta_0(\{0\}) = 1$), so it has no PDF.
- **PMF:** $p(k) = \frac{dP_X}{d\mu_{\text{count}}}(k)$ on countable spaces.
- **Likelihood ratio:** when $P \ll Q$ and $g \in L^1(P)$, $\mathbb{E}_P[g(X)] = \mathbb{E}_Q[g(X)\frac{dP}{dQ}(X)]$. If both have densities $p, q$ against a shared measure, $\frac{dP}{dQ} = p/q$ where $q > 0$.

## Worked example

1. **Coarse versus fine $\sigma$-algebra.** For a fair four-sided die $\Omega = \{1, 2, 3, 4\}$ with parity $\sigma$-algebra $\mathcal{G} = \{\emptyset, \{1, 3\}, \{2, 4\}, \Omega\}$, $Y(\omega) = \omega \bmod 2$ is $\mathcal{G}$-measurable ($Y^{-1}(\{1\}) = \{1, 3\} \in \mathcal{G}$), whereas $X(\omega) = \omega^2$ is not ($X^{-1}(\{1\}) = \{1\} \notin \mathcal{G}$). Over $2^\Omega$, $\mathbb{E}[X] = 7.500$ both directly and via $P_X$.
2. **Lebesgue simple function.** For $f(x) = x^2$ on $[0, 1]$ with $m = 4$ value bands, $A_k = [\sqrt{k/4}, \sqrt{(k+1)/4})$:

| Band $k$ | Height $y_k$ | Level set $A_k$ | $\lambda(A_k)$ | Term $y_k \lambda(A_k)$ |
|---|---|---|---|---|
| 0 | 0.00 | $[0.0000, 0.5000)$ | 0.5000 | 0.0000 |
| 1 | 0.25 | $[0.5000, 0.7071)$ | 0.2071 | 0.0518 |
| 2 | 0.50 | $[0.7071, 0.8660)$ | 0.1589 | 0.0795 |
| 3 | 0.75 | $[0.8660, 1.0000)$ | 0.1340 | 0.1005 |

Measures sum to $1.0000$. The unrounded simple integral is $0.2317$ (rounded column entries sum to $0.2318$). Refining $m$ gives $0.3052$ ($m = 16$), $0.3259$ ($m = 64$), and $0.3314$ ($m = 256$), approaching $1/3 \approx 0.3333$.
3. **Mixed ReLU law.** Let $Z \sim \operatorname{Uniform}(-1, 1)$ and $Y = \max(0, Z)$, so $P_Y = 0.5\,\delta_0 + 0.5\,\lambda|_{(0, 1]}$. Against $\mu = \delta_0 + \lambda$, $dP_Y/d\mu = 0.5\,\mathbf{1}_{[0, 1]}$, giving $\mathbb{E}[Y] = 0.250$. Across 200,000 draws, the zero fraction is $0.5017$ and the mean is $0.2488$.
4. **Radon-Nikodym ratios.** For discrete $P = (0.5, 0.3, 0.2)$ and $Q = (0.25, 0.5, 0.25)$, $\frac{dP}{dQ} = (2.0, 0.6, 0.8)$ and $\mathbb{E}_Q[\frac{dP}{dQ}] = 1.000$. With $g = (1, 4, 10)$, $\mathbb{E}_P[g] = \mathbb{E}_Q[g\frac{dP}{dQ}] = 3.700$, and $D_{\mathrm{KL}}(P \| Q) = 0.1487$ nats. For $P = \mathcal{N}(1, 1)$ and $Q = \mathcal{N}(0, 1)$, $\frac{dP}{dQ}(x) = \exp(x - 0.5)$ gives $1.0000$ at $x = 0.5$ and $4.4817$ at $x = 2.0$, with $\int \frac{dP}{dQ}\,dQ = 1.000000$ and $\int x\,\frac{dP}{dQ}\,dQ = 1.000000$.

## Code

```python
import math
import numpy as np

print("=== 1. Finite sigma-algebra and pushforward expectation ===")
omega = np.array([1, 2, 3, 4], dtype=float)
P_omega = np.full(4, 0.25)
X = omega ** 2
E_direct = float(np.sum(X * P_omega))
vals, counts = np.unique(X, return_counts=True)
P_X = counts / len(omega)
E_push = float(np.sum(vals * P_X))
print(f"X values: {vals.tolist()}, P_X: {P_X.tolist()}")
print(f"E[X] direct = {E_direct:.3f}, E[X] pushforward = {E_push:.3f}")

print("\n=== 2. Lebesgue simple-function approximation for f(x) = x^2 on [0, 1] ===")
def simple_lower_integral(m):
    total = 0.0
    rows = []
    for k in range(m):
        y_lo, y_hi = k / m, (k + 1) / m
        x_lo, x_hi = math.sqrt(y_lo), math.sqrt(y_hi)
        meas = x_hi - x_lo
        contrib = y_lo * meas
        total += contrib
        rows.append((k, y_lo, x_lo, x_hi, meas, contrib))
    return total, rows

total4, rows4 = simple_lower_integral(4)
meas_sum = 0.0
for k, y_lo, x_lo, x_hi, meas, contrib in rows4:
    meas_sum += meas
    print(f"k={k}: y_k={y_lo:.2f}, A_k=[{x_lo:.4f}, {x_hi:.4f}), lambda(A_k)={meas:.4f}, term={contrib:.4f}")
print(f"sum lambda(A_k) = {meas_sum:.4f}, simple integral (m=4) = {total4:.4f}")

for m in (4, 16, 64, 256):
    tot, _ = simple_lower_integral(m)
    print(f"m={m:3d}: integral(s_m) = {tot:.4f}, gap to 1/3 = {1.0/3.0 - tot:.4f}")

print("\n=== 3. Mixed measure: Y = max(0, Z), Z ~ Uniform(-1, 1) ===")
rng = np.random.default_rng(0)
y = np.maximum(0.0, rng.uniform(-1.0, 1.0, size=200000))
print("analytic P(Y=0) = 0.500, E[Y] = 0.250")
print(f"simulated (200k): frac(Y=0) = {float(np.mean(y == 0.0)):.4f}, mean(Y) = {float(np.mean(y)):.4f}")

print("\n=== 4. Discrete Radon-Nikodym derivative dP/dQ ===")
P = np.array([0.5, 0.3, 0.2])
Q = np.array([0.25, 0.5, 0.25])
r = P / Q
g = np.array([1.0, 4.0, 10.0])
print("dP/dQ =", [round(float(v), 3) for v in r])
print(f"E_Q[dP/dQ] = {float(np.sum(Q * r)):.3f}")
print(f"E_P[g] = {float(np.sum(P * g)):.3f}, E_Q[g * dP/dQ] = {float(np.sum(Q * g * r)):.3f}")
print(f"KL(P || Q) = {float(np.sum(P * np.log(r))):.4f} nats")

print("\n=== 5. Continuous Radon-Nikodym derivative: N(1,1) vs N(0,1) ===")
def rn_gauss(x):
    return np.exp(x - 0.5)

print(f"dP/dQ(0.5) = {float(rn_gauss(0.5)):.4f}, dP/dQ(2.0) = {float(rn_gauss(2.0)):.4f}")
xs = np.linspace(-8.0, 8.0, 16001)
q_pdf = np.exp(-0.5 * xs ** 2) / math.sqrt(2.0 * math.pi)
trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
print(
    f"integral (dP/dQ) dQ = {float(trap(q_pdf * rn_gauss(xs), xs)):.6f}, "
    f"integral x*(dP/dQ) dQ = {float(trap(xs * q_pdf * rn_gauss(xs), xs)):.6f}"
)
```

## Where this shows up in LLMs

The general [KL divergence](/courses/math/kl-divergence-and-mle) is $D_{\mathrm{KL}}(P \| Q) = \int \ln \frac{dP}{dQ}\,dP$ when $P \ll Q$ (else $+\infty$). When generative models occupy disjoint manifolds, $P \not\ll Q$, so KL is infinite (and [Jensen-Shannon divergence](/courses/math/jensen-shannon-divergence-and-perplexity) saturates), motivating [Optimal transport and Wasserstein distance](/courses/math/optimal-transport-and-wasserstein). In RLHF and off-policy reinforcement learning, importance ratios are discrete Radon-Nikodym derivatives $\pi_\theta(a \mid s) / \pi_{\text{old}}(a \mid s)$.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the four-sided die example with parity sigma-algebra G = {empty, {1, 3}, {2, 4}, Omega}, why is X(omega) = omega^2 not G-measurable?",
      "options": [
        "Its preimage X^{-1}({1}) = {1} is not in G",
        "Its values exceed 4",
        "It takes non-negative values only",
        "The die is not uniform"
      ],
      "answer": 0,
      "explain": "Measurability requires every Borel set's preimage to lie in the sigma-algebra G. Because {1} is not a member of G, G cannot resolve whether X equals 1."
    },
    {
      "q": "Why does a mixed ReLU variable Y = max(0, Z) with Z ~ Uniform(-1, 1) fail to have an ordinary PDF with respect to Lebesgue measure lambda?",
      "options": [
        "Y is unbounded above",
        "Lebesgue measure assigns 0 to the singleton {0}, whereas P_Y({0}) = 0.5, violating absolute continuity",
        "The mean of Y does not exist",
        "Y is not a measurable function of Z"
      ],
      "answer": 1,
      "explain": "A PDF is a Radon-Nikodym derivative dP_Y / d lambda, which exists only when P_Y is absolutely continuous with respect to lambda. Because Y puts mass 0.5 on a point of zero length, you need a dominating measure such as delta_0 + lambda."
    },
    {
      "q": "In the Lebesgue simple-function table for f(x) = x^2 on [0, 1] with m = 4 levels, which band contributes the largest share to the lower integral?",
      "options": [
        "k = 0 (y_0 = 0.00)",
        "k = 1 (y_1 = 0.25)",
        "k = 2 (y_2 = 0.50)",
        "k = 3 (y_3 = 0.75)"
      ],
      "answer": 3,
      "explain": "Band k = 3 has the smallest domain measure (0.1340), yet multiplying by height 0.75 yields 0.1005, beating k = 2 (0.0795), k = 1 (0.0518), and k = 0 (0.0000)."
    },
    {
      "q": "In the discrete Radon-Nikodym example, if P << Q and g is integrable under P, which identity lets you compute E_P[g] using samples from Q?",
      "options": [
        "E_P[g] = E_Q[g] + E_Q[dP/dQ]",
        "E_P[g] = E_Q[g / (dP/dQ)]",
        "E_P[g] = E_Q[g * (dP/dQ)]",
        "E_P[g] = E_Q[log(dP/dQ)]"
      ],
      "answer": 2,
      "explain": "By the Radon-Nikodym change-of-measure formula, multiplying g by the likelihood ratio dP/dQ reweights expectations under Q to equal expectations under P (giving 3.700 in both calculations)."
    }
  ]
}
```
