---
title: "Regression and correlation"
summary: "Fit straight lines with least squares, inspect residuals and R squared, compare Pearson and Spearman correlation, and avoid mistaking association for causation."
---

Suppose you want to predict how long an LLM takes to answer from the length of its prompt, or check whether a higher embedding similarity predicts a higher human rating. Both problems ask how two numbers move together. Least squares fits the best straight line for prediction, while correlation summarises how tightly two variables track each other.

Drag the orange point up and down in the sketch below (you can also move it left and right). That point represents the longest prompt in our six-point illustrative latency dataset. Watch the cobalt least-squares line tilt toward the outlier, watch the orange residual bars grow, and compare Pearson $r$ with Spearman $\rho$ when you drag the point straight upward without changing its rank order.

```p5
// @title Least squares line, residuals, and correlation
// @height 360
// @caption Drag the orange point to see how one outlier bends least squares and Pearson r while Spearman rho keeps the rank order.
function sketch(p, size) {
  var xs = [1, 2, 3, 4, 5, 6];
  var ys = [13, 16, 20, 31, 34, 42];
  var dragging = false;
  var xMin = 0.5, xMax = 6.8, yMin = 0, yMax = 88;
  function layout() {
    return { L: 50, R: p.width - 24, T: 46, B: p.height - 46 };
  }
  function toX(x, g) { return g.L + ((x - xMin) / (xMax - xMin)) * (g.R - g.L); }
  function toY(y, g) { return g.B - ((y - yMin) / (yMax - yMin)) * (g.B - g.T); }
  function fromX(px, g) { return xMin + ((px - g.L) / (g.R - g.L)) * (xMax - xMin); }
  function fromY(py, g) { return yMin + ((g.B - py) / (g.B - g.T)) * (yMax - yMin); }
  function mean(arr) {
    var s = 0;
    for (var i = 0; i < arr.length; i++) s += arr[i];
    return s / arr.length;
  }
  function pearson(a, b) {
    var ma = mean(a), mb = mean(b), num = 0, da = 0, db = 0;
    for (var i = 0; i < a.length; i++) {
      num += (a[i] - ma) * (b[i] - mb);
      da += (a[i] - ma) * (a[i] - ma);
      db += (b[i] - mb) * (b[i] - mb);
    }
    if (da < 1e-9 || db < 1e-9) return 0;
    return num / Math.sqrt(da * db);
  }
  function avgRanks(arr) {
    var idx = [];
    for (var i = 0; i < arr.length; i++) idx.push(i);
    idx.sort(function (a, b) { return arr[a] - arr[b]; });
    var ranks = [];
    var k = 0;
    while (k < idx.length) {
      var j = k;
      while (j + 1 < idx.length && arr[idx[j + 1]] === arr[idx[k]]) j++;
      var avg = 0.5 * (k + j) + 1;
      for (var m = k; m <= j; m++) ranks[idx[m]] = avg;
      k = j + 1;
    }
    return ranks;
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () {
    var g = layout();
    var px = toX(xs[5], g), py = toY(ys[5], g);
    if (p.dist(p.mouseX, p.mouseY, px, py) < 28) dragging = true;
  };
  p.mouseDragged = function () {
    if (!dragging) return;
    var g = layout();
    xs[5] = p.constrain(fromX(p.mouseX, g), 0.8, 6.5);
    ys[5] = p.constrain(fromY(p.mouseY, g), 2, 84);
  };
  p.mouseReleased = function () { dragging = false; };
  p.draw = function () {
    p.background(250, 250, 251);
    var g = layout();
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var gy = 0; gy <= 80; gy += 20) p.line(g.L, toY(gy, g), g.R, toY(gy, g));
    p.stroke(20, 24, 31);
    p.line(g.L, g.B, g.R, g.B);
    p.line(g.L, g.T, g.L, g.B);

    var mx = mean(xs), my = mean(ys), sxx = 0, sxy = 0, syy = 0;
    for (var i = 0; i < xs.length; i++) {
      sxx += (xs[i] - mx) * (xs[i] - mx);
      sxy += (xs[i] - mx) * (ys[i] - my);
      syy += (ys[i] - my) * (ys[i] - my);
    }
    var b1 = sxx > 1e-9 ? sxy / sxx : 0;
    var b0 = my - b1 * mx;
    var ssRes = 0;
    for (i = 0; i < xs.length; i++) {
      var e = ys[i] - (b0 + b1 * xs[i]);
      ssRes += e * e;
    }
    var r2 = syy > 1e-9 ? 1 - ssRes / syy : 0;
    var rVal = pearson(xs, ys);
    var rhoVal = pearson(avgRanks(xs), avgRanks(ys));

    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    var xa = xMin, ya = b0 + b1 * xa, xb = xMax, yb = b0 + b1 * xb;
    if (Math.abs(b1) > 1e-9 && (ya < yMin || ya > yMax)) { ya = p.constrain(ya, yMin, yMax); xa = (ya - b0) / b1; }
    if (Math.abs(b1) > 1e-9 && (yb < yMin || yb > yMax)) { yb = p.constrain(yb, yMin, yMax); xb = (yb - b0) / b1; }
    p.line(toX(xa, g), toY(ya, g), toX(xb, g), toY(yb, g));

    for (i = 0; i < xs.length; i++) {
      var yh = b0 + b1 * xs[i];
      p.stroke(255, 79, 31);
      p.strokeWeight(2);
      p.line(toX(xs[i], g), toY(ys[i], g), toX(xs[i], g), toY(yh, g));
      p.noStroke();
      if (i === 5) { p.fill(255, 79, 31); } else { p.fill(20, 24, 31); }
      p.circle(toX(xs[i], g), toY(ys[i], g), i === 5 ? 13 : 8);
    }

    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("slope = " + b1.toFixed(2) + "   R^2 = " + r2.toFixed(3) + "   r = " + rVal.toFixed(3) + "   rho = " + rhoVal.toFixed(3), g.L, 20);
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (gy = 0; gy <= 80; gy += 20) p.text(gy, g.L - 8, toY(gy, g));
    p.textAlign(p.CENTER, p.TOP);
    for (var gx = 1; gx <= 6; gx++) p.text(gx, toX(gx, g), g.B + 7);
    p.text("prompt length (hundreds of tokens)", (g.L + g.R) / 2, g.B + 26);
  };
}
```

## Least squares

Given paired observations $(x_1, y_1), \dots, (x_n, y_n)$, simple linear regression models the target as $\hat{y}_i = \beta_0 + \beta_1 x_i$, where $\beta_0$ is the intercept and $\beta_1$ is the slope. **Ordinary least squares (OLS)** picks $(\hat{\beta}_0, \hat{\beta}_1)$ to minimise the sum of squared vertical errors:

$$
\min_{\beta_0, \beta_1} \sum_{i=1}^{n} \bigl(y_i - (\beta_0 + \beta_1 x_i)\bigr)^2
$$

Setting both partial derivatives to zero gives the unique closed-form solution, provided the inputs are not all identical ($S_{xx} > 0$):

$$
\hat{\beta}_1 = \frac{S_{xy}}{S_{xx}}, \qquad \hat{\beta}_0 = \bar{y} - \hat{\beta}_1 \bar{x}
$$

Here $\bar{x}$ and $\bar{y}$ are the sample means, $S_{xx} = \sum_{i=1}^{n}(x_i - \bar{x})^2$ is the sum of squared deviations in $x$, and $S_{xy} = \sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})$ measures how $x$ and $y$ vary together.

For multiple features arranged as rows of a design matrix $X$ (including a column of ones for the intercept), the objective is $\|y - X\beta\|_2^2$. Setting its gradient to zero yields the **normal equations**, $X^\top X \hat{\beta} = X^\top y$. When $X$ has full column rank, $X^\top X$ is invertible and $\hat{\beta} = (X^\top X)^{-1} X^\top y$ is the unique minimiser. Geometrically, $X\hat{\beta}$ is the orthogonal projection of $y$ onto the column space of $X$, a view developed in [Norms, projections and Gram-Schmidt](/courses/math/norms-projections-and-gram-schmidt).

Under the **Gauss-Markov theorem**, if the true relationship is linear ($y = X\beta + \varepsilon$), errors have conditional mean zero ($\mathbb{E}[\varepsilon \mid X] = 0$), finite constant variance ($\operatorname{Var}(\varepsilon_i \mid X) = \sigma^2 < \infty$), and zero correlation across observations ($\operatorname{Cov}(\varepsilon_i, \varepsilon_j \mid X) = 0$ for $i \neq j$), and $X$ has full column rank, then $\hat{\beta}$ has the smallest variance among all linear unbiased estimators. Note that normality of $\varepsilon$ is not required for that result.

## Residuals

The **residual** for observation $i$ is the observed value minus the prediction:

$$
e_i = y_i - \hat{y}_i
$$

When an intercept is included in OLS, the normal equations enforce two exact identities: the residuals sum to zero ($\sum_i e_i = 0$) and are orthogonal to every input column ($\sum_i x_i e_i = 0$).

Because residuals estimate the unobserved errors $\varepsilon_i$, plotting them against $\hat{y}_i$ reveals model flaws. A U-shape signals missing curvature, a widening fan signals non-constant variance, and a single tall bar flags an outlier with high influence. Squaring the errors penalises large misses heavily, which is why dragging the orange point upward swings the fitted line so sharply.

## R squared

The **coefficient of determination**, $R^2$, measures the fraction of variance in $y$ captured by the model. Define three sums of squares:

$$
SS_{\text{tot}} = \sum_{i=1}^{n}(y_i - \bar{y})^2, \qquad SS_{\text{reg}} = \sum_{i=1}^{n}(\hat{y}_i - \bar{y})^2, \qquad SS_{\text{res}} = \sum_{i=1}^{n}(y_i - \hat{y}_i)^2
$$

Because OLS with an intercept makes residuals orthogonal to fitted values, the cross term vanishes and $SS_{\text{tot}} = SS_{\text{reg}} + SS_{\text{res}}$. That gives:

$$
R^2 = 1 - \frac{SS_{\text{res}}}{SS_{\text{tot}}} = \frac{SS_{\text{reg}}}{SS_{\text{tot}}}
$$

When OLS includes an intercept and is evaluated on training data, $R^2$ lies between $0$ and $1$. On held-out test data or in a model with no intercept, $SS_{\text{res}}$ can exceed $SS_{\text{tot}}$ and $R^2$ can turn negative, meaning the model predicts worse than simply guessing $\bar{y}$. High $R^2$ also does not prove linearity; always inspect residuals.

## Pearson and Spearman correlation

**Pearson correlation** $r$ normalises covariance (see [Positive definite matrices and covariance](/courses/math/positive-definite-and-covariance)) by the product of the two standard deviations, assuming both variables have nonzero variance:

$$
r = \frac{S_{xy}}{\sqrt{S_{xx} S_{yy}}}
$$

Here $S_{yy} = SS_{\text{tot}}$. By Cauchy-Schwarz, $-1 \le r \le 1$, where $+1$ and $-1$ indicate points lying exactly on an upward or downward straight line. In simple linear regression with an intercept, $R^2 = r^2$ identically.

**Spearman rank correlation** $\rho$ replaces each raw value with its rank (using average ranks when values tie) and then computes Pearson correlation on the ranks. It detects any *monotonic* relationship, even a steep curve like $y = e^x$, and resists vertical outliers that preserve order. Only when there are **no tied ranks** does it simplify to the shortcut:

$$
\rho = 1 - \frac{6 \sum_{i=1}^{n} d_i^2}{n(n^2 - 1)}
$$

Here $d_i$ is the difference between the rank of $x_i$ and the rank of $y_i$.

## Correlation is not causation

A high $r$ or $\rho$ only tells you that $x$ and $y$ move together in the sample. It cannot distinguish three very different causal stories:

- **Direct causation:** changing $x$ moves $y$.
- **Reverse causation:** changing $y$ moves $x$.
- **Confounding:** a hidden common cause $z$ drives both $x$ and $y$.

In the Python example below, $z$ drives both $x$ and $y$ while $x$ has zero direct effect on $y$. The raw correlation reaches $0.897$, yet once you regress out $z$, the residual correlation collapses to $0.061$. To reason rigorously about interventions and confounders, continue to [Causal inference and do-calculus](/courses/math/causal-inference-intro).

## The worked example

Consider an **illustrative** dataset of $n = 6$ requests comparing prompt length $x$ (hundreds of tokens) with latency $y$ (milliseconds):

| $i$ | $x_i$ | $y_i$ | $\hat{y}_i$ | Residual $e_i$ |
|---|---|---|---|---|
| 1 | 1 | 13 | 11 | $+2$ |
| 2 | 2 | 16 | 17 | $-1$ |
| 3 | 3 | 20 | 23 | $-3$ |
| 4 | 4 | 31 | 29 | $+2$ |
| 5 | 5 | 34 | 35 | $-1$ |
| 6 | 6 | 42 | 41 | $+1$ |

Step by step:

- **Means and sums:** $\bar{x} = 3.5$, $\bar{y} = 26.0$, $S_{xx} = 17.5$, $S_{xy} = 105.0$, and $S_{yy} = 650.0$.
- **Line:** $\hat{\beta}_1 = 105.0 / 17.5 = 6.0$ ms per 100 tokens, and $\hat{\beta}_0 = 26.0 - 6.0 \times 3.5 = 5.0$ ms.
- **Residuals:** $[2, -1, -3, 2, -1, 1]$, summing to $0.0$, with $\sum x_i e_i = 0.0$.
- **Fit:** $SS_{\text{res}} = 20.0$, $SS_{\text{reg}} = 630.0$, $SS_{\text{tot}} = 650.0$, so $R^2 = 630 / 650 = 0.9692$.
- **Correlations:** Pearson $r = 105 / \sqrt{17.5 \times 650} = 0.9845$ (and $r^2 = 0.9692 = R^2$). Both $x$ and $y$ increase in lockstep, so Spearman $\rho = 1.0$.

Now move the last point from $y_6 = 42$ to $80$ (as in the sketch). The slope nearly doubles to $11.4286$, the intercept drops to $-7.6667$, Pearson $r$ falls to $0.863$, and Spearman $\rho$ stays at $1.0$.

## Code

This NumPy script reproduces every number above, tests a nonlinear curve and tied ranks, and demonstrates a confounded correlation.

```python
import numpy as np

x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
y = np.array([13.0, 16.0, 20.0, 31.0, 34.0, 42.0])
n = len(x)

x_bar, y_bar = x.mean(), y.mean()
sxx = np.sum((x - x_bar) ** 2)
sxy = np.sum((x - x_bar) * (y - y_bar))
syy = np.sum((y - y_bar) ** 2)

b1 = sxy / sxx
b0 = y_bar - b1 * x_bar
X = np.column_stack([np.ones(n), x])
beta_ne = np.linalg.solve(X.T @ X, X.T @ y)

y_hat = b0 + b1 * x
res = y - y_hat
ss_tot = np.sum((y - y_bar) ** 2)
ss_reg = np.sum((y_hat - y_bar) ** 2)
ss_res = np.sum(res ** 2)
r_squared = 1.0 - ss_res / ss_tot

def pearson(a, b):
    da = a - a.mean()
    db = b - b.mean()
    return float(np.sum(da * db) / np.sqrt(np.sum(da ** 2) * np.sum(db ** 2)))

def avg_ranks(arr):
    order = np.argsort(arr, kind="mergesort")
    sorted_arr = arr[order]
    ranks = np.empty(len(arr), dtype=float)
    i = 0
    while i < len(arr):
        j = i
        while j + 1 < len(arr) and sorted_arr[j + 1] == sorted_arr[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks

print("x_bar =", round(float(x_bar), 3), "y_bar =", round(float(y_bar), 3))
print("S_xx =", round(float(sxx), 3), "S_xy =", round(float(sxy), 3), "S_yy =", round(float(syy), 3))
print("b1 =", round(float(b1), 4), "b0 =", round(float(b0), 4), "normal_eq_match =", np.allclose([b0, b1], beta_ne))
print("y_hat =", np.round(y_hat, 3).tolist())
print("residuals =", np.round(res, 3).tolist(), "sum =", round(float(res.sum()), 6), "dot_x =", round(float(np.dot(x, res)), 6))
print("SS_tot =", round(float(ss_tot), 3), "SS_reg =", round(float(ss_reg), 3), "SS_res =", round(float(ss_res), 3))
print("R^2 =", round(float(r_squared), 4), "Pearson r =", round(pearson(x, y), 4), "r^2 =", round(pearson(x, y) ** 2, 4))
print("Spearman rho =", round(pearson(avg_ranks(x), avg_ranks(y)), 4))

y_out = np.array([13.0, 16.0, 20.0, 31.0, 34.0, 80.0])
b1_out = np.sum((x - x_bar) * (y_out - y_out.mean())) / sxx
b0_out = y_out.mean() - b1_out * x_bar
print("Outlier y6=80: b1 =", round(float(b1_out), 4), "b0 =", round(float(b0_out), 4), "r =", round(pearson(x, y_out), 4), "rho =", round(pearson(avg_ranks(x), avg_ranks(y_out)), 4))

y_nl = np.exp(x)
print("Nonlinear y=exp(x): r =", round(pearson(x, y_nl), 4), "rho =", round(pearson(avg_ranks(x), avg_ranks(y_nl)), 4))

t_x = np.array([1.0, 2.0, 2.0, 4.0])
t_y = np.array([10.0, 20.0, 30.0, 40.0])
print("Tied ranks: rx =", avg_ranks(t_x).tolist(), "rho =", round(pearson(avg_ranks(t_x), avg_ranks(t_y)), 4))

rng = np.random.default_rng(0)
z = rng.normal(0.0, 1.0, 200)
xc = 1.5 * z + rng.normal(0.0, 0.5, 200)
yc = 1.5 * z + rng.normal(0.0, 0.5, 200)
bx = np.sum((z - z.mean()) * (xc - xc.mean())) / np.sum((z - z.mean()) ** 2)
by = np.sum((z - z.mean()) * (yc - yc.mean())) / np.sum((z - z.mean()) ** 2)
rx = xc - (xc.mean() + bx * (z - z.mean()))
ry = yc - (yc.mean() + by * (z - z.mean()))
print("Confounded corr(X,Y) =", round(pearson(xc, yc), 4), "residual corr(X,Y|Z) =", round(pearson(rx, ry), 4))
```

## Where this shows up in AI and ML

Linear regression is the workhorse baseline for tabular prediction, scaling-law fits (on log-transformed loss and compute), and linear probes that test whether a neural network layer encodes a concept linearly. Evaluation teams report both Pearson $r$ and Spearman $\rho$ when checking whether automated LLM judges or embedding similarities agree with human preference rankings, because rank correlation rewards correct ordering even on a curved rubric scale. Residual plots help diagnose latency models and systematic failure modes across prompt lengths.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, when y6 jumps from 42 to 80, why does Spearman rho stay at 1.0 while Pearson r drops from 0.9845 to 0.863?",
      "options": [
        "Spearman ignores the largest data point automatically",
        "Moving y6 upward keeps its rank as the largest value, while Pearson measures linear closeness to a straight line",
        "Pearson correlation only works when R squared exceeds 0.95",
        "Spearman always equals 1.0 for datasets with six points"
      ],
      "answer": 1,
      "explain": "Spearman converts values to ranks before correlating, so keeping y6 above y5 leaves every rank unchanged. Pearson uses raw magnitudes and drops sharply when a point pulls away from the line."
    },
    {
      "q": "For ordinary least squares with an intercept, which identity always holds for the residuals on the training data?",
      "options": [
        "Every residual is positive",
        "The residuals sum to 1",
        "The residuals sum to 0 and have zero dot product with x",
        "R squared equals the slope"
      ],
      "answer": 2,
      "explain": "Setting the partial derivatives with respect to the intercept and slope to zero forces sum(e) = 0 and sum(x * e) = 0. Individual residuals can be positive or negative."
    },
    {
      "q": "When can R squared legitimately become negative?",
      "options": [
        "When evaluated on held-out test data where predictions perform worse than predicting the mean",
        "Whenever Pearson r is negative",
        "Only when the number of points is odd",
        "Never, because R squared is a squared number"
      ],
      "answer": 0,
      "explain": "Because R^2 = 1 - SS_res / SS_tot, it drops below zero whenever SS_res exceeds SS_tot, which can happen on unseen data or without an intercept. A negative Pearson r still squares to a positive R^2 on training data."
    },
    {
      "q": "When is the shortcut formula rho = 1 - 6 sum(d_i^2) / (n(n^2 - 1)) exact?",
      "options": [
        "Whenever y is normally distributed",
        "Only when the relationship is strictly linear",
        "Whenever n is greater than 30",
        "Only when there are no tied ranks in either variable"
      ],
      "answer": 3,
      "explain": "Ties change the variance of the ranks, breaking the shortcut formula. When ties exist, assign average ranks and compute Pearson correlation directly on those ranks."
    }
  ]
}
```
