---
title: "Ensembles, averaging, and double descent"
summary: "Averaging correlated predictors cuts variance down to a correlation floor, while minimum-norm interpolation explains why error can fall again past p = n."
---

The [bias-variance decomposition](/courses/math/bias-variance-decomposition) splits expected squared error into squared bias, variance, and irreducible noise, and shows how ridge regularisation trades a small bias for a larger variance drop. This lesson applies that exact same decomposition to two modern ideas: why averaging models cuts variance without adding bias, and why overparameterised models can defy the classical U-shaped error curve past the interpolation threshold.

Drag left and right across the sketch below to vary the pairwise correlation $\rho$ between ensemble members from $0$ to $1$ (with single-model variance fixed at $v = 0.305$). The cobalt curve plots ensemble variance as the number of models $B$ grows from $1$ to $20$, and the teal curve shows the uncorrelated ideal $\rho = 0$ for comparison. Watch the dashed orange floor $\rho v$ rise as the models grow more correlated, capping what averaging can achieve.

```p5
// @title Ensemble variance versus size B and correlation rho
// @height 340
// @caption Drag left and right to change pairwise correlation rho from 0 to 1.
function sketch(p, size) {
  var rho = 0.5;
  var v = 0.305;
  var maxB = 20;

  function ensVar(B, r) {
    return r * v + ((1.0 - r) / B) * v;
  }
  function updateRho() {
    var L = Math.max(52, p.width * 0.09), R = p.width - 24;
    rho = p.constrain(p.map(p.mouseX, L, R, 0.0, 1.0), 0.0, 1.0);
  }
  function inside() { return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height; }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { if (inside()) updateRho(); };
  p.mouseDragged = function () { if (inside()) updateRho(); };

  p.draw = function () {
    p.background(250, 250, 251);
    var L = Math.max(52, p.width * 0.09), R = p.width - 24;
    var T = 62, B = p.height - 48;
    var yMax = 0.34;
    function X(b) { return L + ((b - 1) / (maxB - 1)) * (R - L); }
    function Y(val) { return B - (val / yMax) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 3; g++) {
      var gv = g * 0.1;
      p.line(L, Y(gv), R, Y(gv));
    }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    // Correlation floor (dashed signal orange)
    var floor = rho * v;
    p.stroke(255, 79, 31);
    p.strokeWeight(1.8);
    for (var dx = L; dx < R - 4; dx += 12) {
      p.line(dx, Y(floor), Math.min(dx + 6, R), Y(floor));
    }

    // Ideal rho = 0 curve (teal)
    p.noFill();
    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    p.beginShape();
    for (var b0 = 1; b0 <= maxB; b0 += 0.25) {
      p.vertex(X(b0), Y(ensVar(b0, 0)));
    }
    p.endShape();

    // Current rho curve (cobalt)
    p.stroke(36, 70, 216);
    p.strokeWeight(2.8);
    p.beginShape();
    for (var b1 = 1; b1 <= maxB; b1 += 0.25) {
      p.vertex(X(b1), Y(ensVar(b1, rho)));
    }
    p.endShape();

    // Highlight B = 1, 5, 20
    var marks = [1, 5, 20];
    for (var i = 0; i < marks.length; i++) {
      var mb = marks[i];
      p.noStroke();
      p.fill(36, 70, 216);
      p.circle(X(mb), Y(ensVar(mb, rho)), 8);
    }

    // Labels
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("rho = " + rho.toFixed(2) + "   single-model v = 0.305   var(B=20) = " + ensVar(20, rho).toFixed(3), L, 12);
    p.fill(255, 79, 31);
    p.text("floor rho * v = " + floor.toFixed(3), L, 34);
    p.fill(14, 140, 122);
    p.text("ideal rho = 0", L + 160, 34);

    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 3; g++) {
      p.text((g * 0.1).toFixed(1), L - 8, Y(g * 0.1));
    }
    p.textAlign(p.CENTER, p.TOP);
    var ticks = [1, 5, 10, 15, 20];
    for (var t = 0; t < ticks.length; t++) {
      p.text(ticks[t], X(ticks[t]), B + 6);
    }
    p.text("ensemble size B", (L + R) * 0.5, B + 26);
  };
}
```

## Averaging and ensembles

Unlike regularisation, averaging reduces variance without adding bias. Suppose we average $B$ identically distributed predictors $\hat{f}_1, \dots, \hat{f}_B$ that share the same expectation $\bar{f}(x_0)$, the same variance $v = \operatorname{Var}(\hat{f}_b(x_0))$, and pairwise correlation $\rho = \operatorname{Corr}(\hat{f}_a(x_0), \hat{f}_b(x_0))$ for all $a \neq b$. Set $\hat{f}_{\text{avg}}(x_0) = \frac{1}{B} \sum_{b=1}^{B} \hat{f}_b(x_0)$.

By linearity of expectation, $\mathbb{E}[\hat{f}_{\text{avg}}(x_0)] = \bar{f}(x_0)$, so bias is completely unchanged. Expanding the variance of the average yields $B$ diagonal terms equal to $v$ and $B(B - 1)$ off-diagonal covariance terms equal to $\rho v$:

$$
\operatorname{Var}\!\left(\hat{f}_{\text{avg}}(x_0)\right) = \frac{B v + B(B - 1)\rho v}{B^2} = \rho v + \frac{1 - \rho}{B} v
$$

The second term vanishes as $B$ grows, while the first term $\rho v$ sets an irreducible correlation floor. Decorrelating ensemble members lowers $\rho$ and pushes that floor down, as explored hands-on in [bagging and random forests walkthrough](/courses/ml/bagging-and-random-forests-walkthrough).

## The double descent caveat

Classical bias-variance intuition assumes that increasing parameter count $p$ always pushes variance upward. That assumption fails past the **interpolation threshold** $p = n$, as shown by Belkin, Hsu, Ma, and Mandal ("Reconciling modern machine-learning practice and the classical bias-variance trade-off", 2019).

The bias-variance identity itself remains true at every $p$. What breaks is monotonicity of variance. For a fixed full-rank design matrix $X \in \mathbb{R}^{n \times p}$, the minimum-$\ell_2$-norm estimator $\hat{\beta} = X^+ y$ (where $X^+$ is the Moore-Penrose pseudoinverse) has exact conditional bias and variance:

$$
\operatorname{Bias}\!\left(x_0^\top \hat{\beta}\right) = x_0^\top (X^+ X - I)\beta,
\qquad
\operatorname{Var}\!\left(x_0^\top \hat{\beta}\right) = \sigma^2 \left\|(X^+)^\top x_0\right\|_2^2
$$

Here $X^+ X$ is the orthogonal projection onto the row space of $X$. When $p \approx n$, the smallest positive singular value $\sigma_{\min}(X)$ tends to sit near zero, so $\|X^+\|_2 = 1/\sigma_{\min}(X)$ spikes and amplifies label noise $\sigma^2$ enormously. Past $p > n$, extra columns widen the matrix and raise $\sigma_{\min}(X)$ again, cutting variance back down. At the same time, $X^+ X$ is no longer the identity, so any signal component in the null space of $X$ creates nonzero bias. For random-feature experiments and the neural tangent kernel view, see [neural tangent kernel and double descent](/courses/dl/neural-tangent-kernel-and-double-descent).

## Worked example

1. **Ensemble averaging.** Averaging $B = 1, 5, 20$ estimators with $\operatorname{Bias}^2 = 0.265$, $v = 0.305$, and $\sigma^2 = 1.0$ (from the $\lambda = 1.0$ ridge row in [Bias-variance decomposition](/courses/math/bias-variance-decomposition)) leaves bias fixed while shrinking variance to $(0.305, 0.061, 0.015)$ when $\rho = 0$ (MSE dropping to $1.280$), and only to $(0.305, 0.183, 0.160)$ when $\rho = 0.5$ (correlation floor $0.1525$, asymptotic MSE $1.4175$).
2. **Exact conditional double descent.** With $n = 12$, $\sigma^2 = 0.25$, true signal supported on the first four features, and one seeded random design pool:

| $p$ | $\sigma_{\min}(X)$ | $\operatorname{Bias}^2$ | Variance | Total MSE |
|---|---|---|---|---|
| 4 | 1.266 | 0.000 | 0.084 | 0.334 |
| 10 | 0.467 | 0.000 | 0.246 | 0.496 |
| 12 | 0.365 | 0.000 | 0.558 | 0.808 |
| 14 | 0.681 | 0.069 | 0.142 | 0.461 |
| 24 | 0.962 | 0.458 | 0.013 | 0.721 |
| 40 | 2.984 | 0.683 | 0.002 | 0.935 |

Total MSE peaks at $p = n = 12$ because $\sigma_{\min}(X)$ dips to $0.365$, then drops at $p = 14$ as $\sigma_{\min}(X)$ rises to $0.681$ and cuts variance nearly fourfold. Here the extra features past $p = 4$ carry pure noise, so the null-space projection steadily raises $\operatorname{Bias}^2$ as $p$ keeps growing.

## Try it in Python

This NumPy script reproduces the averaging comparison and the exact double-descent table.

```python
import numpy as np

# 1. Ensemble averaging (using lambda = 1.0 ridge bias2 and variance)
th_b2 = 0.265
th_v = 0.305
sigma2 = 1.0
for rho in [0.0, 0.5]:
    vals = [round(rho * th_v + (1.0 - rho) * th_v / B, 3) for B in [1, 5, 20]]
    mses_ens = [round(th_b2 + vv + sigma2, 3) for vv in vals]
    print(f"avg rho={rho}: var={vals}, mse={mses_ens}")
print("floor at rho=0.5:", round(0.5 * th_v, 4), "asymptotic MSE:", round(th_b2 + 0.5 * th_v + sigma2, 4))

# 2. Exact conditional bias-variance across p = n = 12
rng_dd = np.random.default_rng(7)
n_dd, sig2_dd, d_full = 12, 0.25, 40
beta_full = np.zeros(d_full); beta_full[:4] = 0.5
x0_full = np.zeros(d_full); x0_full[:4] = 0.5
X_pool = rng_dd.normal(size=(n_dd, d_full))
f0_dd = float(x0_full @ beta_full)
for p in [4, 10, 12, 14, 24, 40]:
    Xp = X_pool[:, :p]
    Xp_pinv = np.linalg.pinv(Xp)
    s_min = float(np.linalg.svd(Xp, compute_uv=False)[-1])
    mean_pred = float(x0_full[:p] @ (Xp_pinv @ (X_pool @ beta_full)))
    b2_dd = (mean_pred - f0_dd) ** 2
    v_dd = float(sig2_dd * np.sum((Xp_pinv.T @ x0_full[:p]) ** 2))
    print(f"p={p:2d}: s_min={s_min:5.3f}, bias2={b2_dd:5.3f}, var={v_dd:5.3f}, mse={b2_dd+v_dd+sig2_dd:5.3f}")
```

## Where this shows up in AI and ML systems

Ensembling checkpoints, weight averaging, and self-consistency decoding (sampling multiple reasoning paths and aggregating them) all rely on reducing variance without raising bias, provided the samples are not strongly correlated. Meanwhile, modern language models train with far more parameters than individual batches and regularise implicitly through stochastic optimisation, so double descent cautions against judging generalisation from raw parameter count alone.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "You average B = 20 identically distributed models with single-model variance v = 0.305 and pairwise correlation rho = 0.5. What limits further improvement as B increases?",
      "options": [
        "Squared bias doubles with B",
        "The irreducible noise vanishes",
        "The variance drops to 0.305 / B",
        "The correlation floor rho * v = 0.1525 remains even as B approaches infinity"
      ],
      "answer": 3,
      "explain": "The formula rho * v + (1 - rho) * v / B approaches rho * v = 0.1525 as B grows. Only when rho = 0 does variance shrink like v / B toward zero."
    },
    {
      "q": "In the exact double-descent table (n = 12), why does total MSE fall from 0.808 at p = 12 to 0.461 at p = 14?",
      "options": [
        "Squared bias drops to zero at p = 14",
        "The smallest singular value rebounds from 0.365 to 0.681, cutting variance sharply",
        "The test noise variance becomes smaller",
        "The bias-variance identity stops holding past p = n"
      ],
      "answer": 1,
      "explain": "The decomposition stays exact at every p. Past the interpolation threshold, the wider matrix improves the smallest singular value from 0.365 to 0.681, dropping variance from 0.558 to 0.142 while adding only 0.069 of squared bias."
    },
    {
      "q": "In the minimum-norm estimator beta_hat = X^+ y, why does squared bias become nonzero when p > n?",
      "options": [
        "Because X^+ X is no longer the identity matrix, so any component of beta in the null space of X is dropped",
        "Because the test noise variance increases when p > n",
        "Because averaging predictors increases bias",
        "Because the smallest singular value equals zero for all p > n"
      ],
      "answer": 0,
      "explain": "For p > n, X^+ X projects onto the n-dimensional row space of X. Signal components orthogonal to that space lie in the null space and contribute to the bias term x0^T (X^+ X - I) beta."
    }
  ]
}
```
