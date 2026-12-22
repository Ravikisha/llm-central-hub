---
title: "Bias-variance decomposition"
summary: "Expected squared error splits into squared bias, variance and irreducible noise, explaining underfitting, overfitting and ridge regularisation."
---

Every supervised model faces two distinct sources of prediction error on unseen inputs. It can be systematically wrong because its assumptions are too rigid, or it can swing wildly when the training sample changes. The bias-variance decomposition turns that intuition into an exact identity for squared error, showing precisely what regularisation changes. For ensemble averaging and the modern double descent caveat, continue to [Ensembles, averaging, and double descent](/courses/math/ensembles-and-double-descent).

Drag left and right in the sketch below to vary the ridge penalty $\lambda$ from $0$ to $10$ for our two-feature worked example. Watch the cobalt variance curve drop sharply as $\lambda$ grows, while the orange squared-bias curve rises slowly from zero. Because squared bias starts flat at $\lambda = 0$, a small positive penalty pulls the dark total error curve below its unregularised value.

```p5
// @title Bias, variance and irreducible noise for ridge regression
// @height 340
// @caption Drag left and right to change lambda from 0 to 10 and locate the minimum MSE.
function sketch(p, size) {
  var lam = 0.5;
  var d1 = 10.0, d2 = 2.0, b1 = 2.0, b2 = 1.0, sig2 = 1.0;

  function metrics(l) {
    var bias = (-l / (d1 + l)) * b1 + (-l / (d2 + l)) * b2;
    var biasSq = bias * bias;
    var v = sig2 * (d1 / ((d1 + l) * (d1 + l)) + d2 / ((d2 + l) * (d2 + l)));
    return { biasSq: biasSq, variance: v, total: biasSq + v + sig2 };
  }

  function updateLam() {
    var L = p.width * 0.11;
    var R = p.width * 0.94;
    lam = p.constrain(p.map(p.mouseX, L, R, 0.0, 10.0), 0.0, 10.0);
  }

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateLam();
    }
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateLam();
    }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    var L = p.width * 0.11, R = p.width * 0.94;
    var T = p.height * 0.18, B = p.height * 0.82;
    var yMax = 4.6;
    function X(l) { return L + (l / 10.0) * (R - L); }
    function Y(v) { return B - (Math.min(v, yMax) / yMax) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) { p.line(L, Y(g), R, Y(g)); }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    // Irreducible noise floor
    p.stroke(110, 118, 129);
    p.strokeWeight(1.5);
    for (var dx = L; dx < R - 4; dx += 12) { p.line(dx, Y(sig2), Math.min(dx + 6, R), Y(sig2)); }

    function plotCurve(key, r, gr, bl, w) {
      p.noFill();
      p.stroke(r, gr, bl);
      p.strokeWeight(w);
      p.beginShape();
      for (var s = 0; s <= 10.01; s += 0.1) { p.vertex(X(s), Y(metrics(s)[key])); }
      p.endShape();
    }
    plotCurve("biasSq", 255, 79, 31, 2.5);
    plotCurve("variance", 36, 70, 216, 2.5);
    plotCurve("total", 20, 24, 31, 3);

    var cur = metrics(lam);
    var best = metrics(0.466);
    p.stroke(14, 140, 122);
    p.strokeWeight(1.5);
    p.line(X(lam), T, X(lam), B);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(X(lam), Y(cur.biasSq), 8);
    p.fill(36, 70, 216);
    p.circle(X(lam), Y(cur.variance), 8);
    p.fill(20, 24, 31);
    p.circle(X(lam), Y(cur.total), 10);
    p.fill(14, 140, 122);
    p.circle(X(0.466), Y(best.total), 8);

    p.textSize(13);
    p.textAlign(p.LEFT, p.CENTER);
    p.fill(20, 24, 31);
    p.text("lambda = " + lam.toFixed(2) + "   total MSE = " + cur.total.toFixed(3), L, p.height * 0.06);
    p.fill(255, 79, 31);
    p.text("bias^2 = " + cur.biasSq.toFixed(3), L, p.height * 0.12);
    p.fill(36, 70, 216);
    p.text("variance = " + cur.variance.toFixed(3), L + (R - L) * 0.28, p.height * 0.12);
    p.fill(110, 118, 129);
    p.text("noise = 1.000", L + (R - L) * 0.56, p.height * 0.12);
    p.fill(14, 140, 122);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text("min at 0.47", R, p.height * 0.06);

    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 4; g++) { p.text(g, L - 8, Y(g)); }
    p.textAlign(p.CENTER, p.TOP);
    for (var tick = 0; tick <= 10; tick += 2) { p.text(tick, X(tick), B + 6); }
    p.text("ridge penalty lambda", (L + R) / 2, p.height * 0.91);
  };
}
```

## Deriving the decomposition

Fix a test input $x_0$ and suppose the target obeys

$$
y_0 = f(x_0) + \varepsilon_0
$$

Here $f(x_0)$ is the true conditional mean $\mathbb{E}[y_0 \mid x_0]$, and $\varepsilon_0$ is random label noise with mean $\mathbb{E}[\varepsilon_0] = 0$ and finite variance $\operatorname{Var}(\varepsilon_0) = \sigma^2$. A learning algorithm consumes a random training set $\mathcal{D}$ of size $n$ and outputs a fitted predictor $\hat{f}_{\mathcal{D}}$.

Assume three conditions:
1. We measure loss with squared error $(y_0 - \hat{f}_{\mathcal{D}}(x_0))^2$.
2. The test noise $\varepsilon_0$ is independent of the training set $\mathcal{D}$ (so $\mathbb{E}[\varepsilon_0 \hat{f}_{\mathcal{D}}(x_0)] = 0$).
3. Both $\hat{f}_{\mathcal{D}}(x_0)$ and $\varepsilon_0$ have finite second moments, so every expectation below exists.

Let $\bar{f}(x_0) = \mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(x_0)]$ denote the average prediction across repeated draws of the training set. Write the error by adding and subtracting $f(x_0)$ and $\bar{f}(x_0)$:

$$
y_0 - \hat{f}_{\mathcal{D}}(x_0) = \underbrace{\bigl(f(x_0) - \bar{f}(x_0)\bigr)}_{-\operatorname{Bias}} + \underbrace{\bigl(\bar{f}(x_0) - \hat{f}_{\mathcal{D}}(x_0)\bigr)}_{\text{random deviation}} + \underbrace{\varepsilon_0}_{\text{noise}}
$$

Square this sum and take the expectation $\mathbb{E}_{\mathcal{D}, \varepsilon_0}[\cdot]$ over both the training set and the test noise. Three squared terms remain, and all three cross terms vanish:

- The two cross terms involving $\varepsilon_0$ are zero because $\varepsilon_0$ is independent of $\mathcal{D}$ and satisfies $\mathbb{E}[\varepsilon_0] = 0$.
- The cross term between the bias and random deviation is $2(f(x_0) - \bar{f}(x_0))\,\mathbb{E}_{\mathcal{D}}[\bar{f}(x_0) - \hat{f}_{\mathcal{D}}(x_0)]$. Since $f(x_0) - \bar{f}(x_0)$ is constant with respect to $\mathcal{D}$ and $\mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(x_0)] = \bar{f}(x_0)$, this cross term equals zero.

What survives is the **bias-variance decomposition** (discussed in the neural-network context by Geman, Bienenstock, and Doursat, "Neural Networks and the Bias/Variance Dilemma", 1992):

$$
\mathbb{E}_{\mathcal{D}, \varepsilon_0}\!\left[\bigl(y_0 - \hat{f}_{\mathcal{D}}(x_0)\bigr)^2\right]
= \underbrace{\bigl(\bar{f}(x_0) - f(x_0)\bigr)^2}_{\operatorname{Bias}^2(\hat{f}_{\mathcal{D}}(x_0))}
+ \underbrace{\mathbb{E}_{\mathcal{D}}\!\left[\bigl(\hat{f}_{\mathcal{D}}(x_0) - \bar{f}(x_0)\bigr)^2\right]}_{\operatorname{Var}_{\mathcal{D}}(\hat{f}_{\mathcal{D}}(x_0))}
+ \underbrace{\sigma^2}_{\text{irreducible noise}}
$$

Here $\operatorname{Bias}^2$ measures how far the average fitted model lands from the true function, $\operatorname{Var}$ measures how sensitively the prediction fluctuates across training sets, and $\sigma^2$ is the irreducible noise floor that no estimator can beat. Taking an outer expectation over random test inputs $x_0$ preserves the exact same three-way split. Note that this additive identity holds strictly for squared error; losses such as 0-1 error or cross-entropy do not split this cleanly.

## Underfitting and overfitting

Notice that bias and variance are properties of the *training procedure* across possible datasets $\mathcal{D}$, not of a single fitted model evaluated on one row.

- **Underfitting (high bias, low variance):** A restricted model family, such as a straight line fitted to a curved signal, produces nearly the same prediction on every sample. Variance is small, yet $\bar{f}(x_0)$ misses $f(x_0)$ systematically, leaving large $\operatorname{Bias}^2$.
- **Overfitting (low bias, high variance):** An overly flexible model tracks random fluctuations in whichever sample $\mathcal{D}$ it receives. Its average fit can lie close to $f(x_0)$, but individual fits swing widely, inflating $\operatorname{Var}$.

For a finite-sample view linking empirical error, sample size and hypothesis-class capacity without relying on squared loss, see [statistical learning theory](/courses/math/statistical-learning-theory). For an interactive polynomial example of fitting noise, see [overfitting and regularisation](/courses/ml/overfitting-and-regularisation).

## Regularisation and bias-variance trade-off

Regularisation deliberately adds a small bias to win a larger drop in variance. Ridge regression gives an exact closed-form proof. Suppose a fixed design matrix $X \in \mathbb{R}^{n \times p}$ has orthogonal columns satisfying $X^\top X = \operatorname{diag}(d_1, \dots, d_p)$ with $d_j > 0$, where $d_j$ is the squared norm of column $j$ (see [regression and correlation](/courses/math/regression-and-correlation) and [orthogonality, QR and matrix norms](/courses/math/orthogonality-qr-and-matrix-norms)). Under the linear model $y = X\beta + \varepsilon$ with independent zero-mean noise of variance $\sigma^2$, the ridge estimator with penalty $\lambda \ge 0$ is $\hat{\beta}_\lambda = (X^\top X + \lambda I)^{-1} X^\top y$.

Because $X^\top X$ is diagonal, each coordinate shrinks independently by $\frac{d_j}{d_j + \lambda}$:

$$
\operatorname{Bias}\!\left(x_0^\top \hat{\beta}_\lambda\right) = -\sum_{j=1}^{p} \frac{\lambda}{d_j + \lambda} x_{0,j} \beta_j,
\qquad
\operatorname{Var}\!\left(x_0^\top \hat{\beta}_\lambda\right) = \sigma^2 \sum_{j=1}^{p} \frac{d_j}{(d_j + \lambda)^2} x_{0,j}^2
$$

Here $x_{0,j}$ and $\beta_j$ are the $j$-th entries of the test input and true weight vector. At $\lambda = 0$, the ordinary least-squares estimator is unbiased, and $\operatorname{Bias}^2(\lambda)$ grows quadratically in $\lambda$ for small $\lambda$, so its derivative at $\lambda = 0$ is **zero**. Meanwhile, the derivative of variance at $\lambda = 0$ is

$$
\left.\frac{d}{d\lambda}\operatorname{Var}\!\left(x_0^\top \hat{\beta}_\lambda\right)\right|_{\lambda = 0} = -2\sigma^2 \sum_{j=1}^{p} \frac{x_{0,j}^2}{d_j} < 0
$$

whenever $\sigma^2 > 0$ and $x_0 \neq 0$. Therefore, a sufficiently small positive $\lambda$ always reduces expected squared error strictly below unregularised least squares. Directions with small $d_j$ (weak data support) get shrunk hardest and contribute the biggest variance drop.

## Worked example

Consider our diagonal design with $d = (10, 2)$, true weights $\beta = (2, 1)$, noise variance $\sigma^2 = 1.0$, and test point $x_0 = (1, 1)$, so $f(x_0) = 3.0$. At $\lambda = 0$, the variance slope is $-2(1)(1/10 + 1/2) = -1.2$.

| $\lambda$ | Bias | $\operatorname{Bias}^2$ | Variance | Noise | Total MSE |
|---|---|---|---|---|---|
| 0.0 | 0.000 | 0.000 | 0.600 | 1.000 | 1.600 |
| 0.5 | -0.295 | 0.087 | 0.411 | 1.000 | 1.498 |
| 1.0 | -0.515 | 0.265 | 0.305 | 1.000 | 1.570 |
| 2.0 | -0.833 | 0.694 | 0.194 | 1.000 | 1.889 |
| 5.0 | -1.381 | 1.907 | 0.085 | 1.000 | 2.992 |
| 10.0 | -1.833 | 3.361 | 0.039 | 1.000 | 4.400 |

Expected MSE drops from $1.600$ at $\lambda = 0$ to a minimum of $1.497$ at $\lambda \approx 0.466$ (where $\operatorname{Bias}^2 = 0.077$ and $\operatorname{Var} = 0.420$). Across 20,000 simulated training sets at $\lambda = 1.0$, Monte Carlo estimates give $\operatorname{Bias}^2 = 0.267$, $\operatorname{Var} = 0.306$, and MSE $= 1.578$, closely matching the analytic values $0.265$, $0.305$, and $1.570$.

## Try it in Python

This NumPy script reproduces the ridge table and the Monte Carlo check.

```python
import numpy as np

# 1. Analytical ridge regression bias-variance decomposition
d = np.array([10.0, 2.0])
beta = np.array([2.0, 1.0])
sigma2 = 1.0
x0 = np.array([1.0, 1.0])
f0 = float(x0 @ beta)

def ridge_bv(lam):
    shrink = d / (d + lam)
    bias_pred = float(x0 @ ((shrink - 1.0) * beta))
    bias2 = bias_pred ** 2
    var = float(sigma2 * np.sum((d / (d + lam) ** 2) * (x0 ** 2)))
    return bias_pred, bias2, var, bias2 + var + sigma2

print("f(x0) =", round(f0, 3), "sigma^2 =", round(sigma2, 3))
for lam in [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]:
    b, b2, v, m = ridge_bv(lam)
    print(f"lam={lam:4.1f} | bias={b:6.3f} | bias2={b2:5.3f} | var={v:5.3f} | mse={m:5.3f}")

grid = np.linspace(0.0, 10.0, 10001)
mses = [ridge_bv(l)[3] for l in grid]
best_idx = int(np.argmin(mses))
b, b2, v, m = ridge_bv(float(grid[best_idx]))
print("best_lam =", round(float(grid[best_idx]), 3), "min_MSE =", round(m, 3),
      "bias2 =", round(b2, 3), "var =", round(v, 3))
print("d(var)/d(lam) at lam=0:", round(float(-2.0 * sigma2 * np.sum((x0 ** 2) / d)), 3))

# 2. Monte Carlo verification at lam = 1.0
rng = np.random.default_rng(0)
X = np.zeros((10, 2))
X[:, 0] = 1.0
X[0, 1] = 1.0
X[1, 1] = -1.0
lam_mc = 1.0
M = np.linalg.solve(X.T @ X + lam_mc * np.eye(2), X.T)
n_trials = 20000
Y_train = (X @ beta)[None, :] + rng.normal(0.0, np.sqrt(sigma2), size=(n_trials, 10))
preds = (Y_train @ M.T) @ x0
y0 = f0 + rng.normal(0.0, np.sqrt(sigma2), size=n_trials)
th_b, th_b2, th_v, th_m = ridge_bv(lam_mc)
print("MC lam=1.0 -> bias2:", round(float((preds.mean() - f0) ** 2), 3),
      "var:", round(float(preds.var()), 3),
      "mse:", round(float(np.mean((y0 - preds) ** 2)), 3))
```

## Where this shows up in AI and ML systems

Weight decay and dropout trade a small increase in bias for lower parameter variance during neural network training. The same decomposition also explains why averaging multiple models reduces error and why modern overparameterised models behave differently from classical textbook curves; continue to [Ensembles, averaging, and double descent](/courses/math/ensembles-and-double-descent).

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which assumptions are required to drop the cross terms in the bias-variance decomposition?",
      "options": [
        "Gaussian features and a linear model",
        "Zero irreducible noise and a finite hypothesis class",
        "Squared error loss, test noise with zero mean independent of the training set, and finite second moments",
        "Unbiased estimators only"
      ],
      "answer": 2,
      "explain": "The exact additive split requires squared error loss, test noise independent of the training set with mean zero, and finite second moments. It does not require Gaussian features, linearity, zero noise, or unbiasedness."
    },
    {
      "q": "In the ridge worked example, why is total MSE lower at lambda = 0.5 (1.498) than at lambda = 0 (1.600)?",
      "options": [
        "Variance drops by 0.189 while squared bias rises by only 0.087",
        "Irreducible noise drops when lambda is positive",
        "The model becomes unbiased at lambda = 0.5",
        "The design matrix becomes singular at lambda = 0"
      ],
      "answer": 0,
      "explain": "At lambda = 0 the derivative of squared bias is zero while the derivative of variance is -1.2, so moving to lambda = 0.5 cuts variance much faster than it adds squared bias. Irreducible noise stays fixed at 1.000."
    },
    {
      "q": "A straight line is fitted to a strongly curved signal with moderate label noise. Which error profile typically dominates?",
      "options": [
        "Low bias and high variance (overfitting)",
        "High bias and low variance (underfitting)",
        "Zero bias and zero variance",
        "Negative irreducible noise"
      ],
      "answer": 1,
      "explain": "A restricted model family such as a line changes little from sample to sample (low variance), yet its average prediction misses the true curved function systematically (high squared bias)."
    }
  ]
}
```
