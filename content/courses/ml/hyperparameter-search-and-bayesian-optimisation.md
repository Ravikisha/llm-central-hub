---
title: "Hyperparameter search and Bayesian optimisation"
summary: "Compare grid, random, and Gaussian-process UCB search in NumPy to pick hyperparameters when every training run is expensive."
---

Model weights are learned by gradient descent, while settings like the learning rate or regularisation penalty must be chosen outside training. Every trial trains a model and scores it on validation data, so each evaluation is expensive. **Hyperparameter search** is how you spend a tight budget of trials, comparing **grid search**, **random search**, and **Bayesian optimisation**.

Drag left and right in the sketch below to change $\kappa$, the exploration weight in Upper Confidence Bound (UCB). The three black dots are initial trials. The blue curve is the surrogate's predicted score, the vertical grey bars show its uncertainty, and the orange line adds $\kappa$ times that uncertainty. Watch the green point jump from near the best known trial (exploitation) to the wide uncertain gaps (exploration).

```p5
// @title How kappa trades exploitation for exploration
// @height 340
// @caption Drag left and right to change kappa. Watch the green next-trial marker move into uncertain gaps.
function sketch(p, size) {
  var kappa = 2.0;
  var obsX = [-3.7, -1.7, -0.3];
  var obsY = [0.633, 0.727, 0.646];
  var nG = 81;
  var gridX = [], muArr = [], sdArr = [];
  var yMean = (0.633 + 0.727 + 0.646) / 3;
  var yStd = Math.sqrt(((0.633 - yMean) * (0.633 - yMean) + (0.727 - yMean) * (0.727 - yMean) + (0.646 - yMean) * (0.646 - yMean)) / 3);
  var yS = [(obsY[0] - yMean) / yStd, (obsY[1] - yMean) / yStd, (obsY[2] - yMean) / yStd];
  function kern(a, b) { var d = (a - b) / 0.45; return Math.exp(-0.5 * d * d); }
  function solve3(A, b) {
    var M = [[A[0][0], A[0][1], A[0][2], b[0]], [A[1][0], A[1][1], A[1][2], b[1]], [A[2][0], A[2][1], A[2][2], b[2]]];
    for (var i = 0; i < 3; i++) {
      var piv = M[i][i];
      for (var c = i; c < 4; c++) M[i][c] /= piv;
      for (var r = 0; r < 3; r++) {
        if (r === i) continue;
        var f = M[r][i];
        for (c = i; c < 4; c++) M[r][c] -= f * M[i][c];
      }
    }
    return [M[0][3], M[1][3], M[2][3]];
  }
  var K = [
    [kern(obsX[0], obsX[0]) + 1e-4, kern(obsX[0], obsX[1]), kern(obsX[0], obsX[2])],
    [kern(obsX[1], obsX[0]), kern(obsX[1], obsX[1]) + 1e-4, kern(obsX[1], obsX[2])],
    [kern(obsX[2], obsX[0]), kern(obsX[2], obsX[1]), kern(obsX[2], obsX[2]) + 1e-4]
  ];
  var alpha = solve3(K, yS);
  for (var i = 0; i < nG; i++) {
    var x = -4.0 + (4.0 * i) / (nG - 1);
    var ks = [kern(obsX[0], x), kern(obsX[1], x), kern(obsX[2], x)];
    var v = solve3(K, ks);
    var mu = ks[0] * alpha[0] + ks[1] * alpha[1] + ks[2] * alpha[2];
    var va = Math.max(0, 1 - (ks[0] * v[0] + ks[1] * v[1] + ks[2] * v[2]));
    gridX.push(x); muArr.push(mu); sdArr.push(Math.sqrt(va));
  }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  function setK() { kappa = p.constrain(p.map(p.mouseX, 52, p.width - 20, 0.0, 4.0), 0.0, 4.0); }
  p.mousePressed = setK; p.mouseDragged = setK;
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 52, R = p.width - 20, T = 40, B = p.height - 46;
    function X(x) { return L + ((x + 4.0) / 4.0) * (R - L); }
    function Y(u) { return B - ((u + 1.5) / 6.5) * (B - T); }
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    for (var i = 0; i < nG; i += 2) {
      p.line(X(gridX[i]), Y(muArr[i] - sdArr[i]), X(gridX[i]), Y(muArr[i] + sdArr[i]));
    }
    p.stroke(20, 24, 31); p.line(L, B, R, B); p.line(L, T, L, B);
    p.noFill(); p.stroke(36, 70, 216); p.strokeWeight(2.5); p.beginShape();
    for (i = 0; i < nG; i++) p.vertex(X(gridX[i]), Y(muArr[i]));
    p.endShape();
    p.stroke(255, 79, 31); p.strokeWeight(2); p.beginShape();
    for (i = 0; i < nG; i++) p.vertex(X(gridX[i]), Y(muArr[i] + kappa * sdArr[i]));
    p.endShape();
    var bestI = 0, bestU = -1e9;
    for (i = 0; i < nG; i++) {
      var near = false;
      for (var k = 0; k < 3; k++) if (Math.abs(gridX[i] - obsX[k]) < 0.06) near = true;
      if (near) continue;
      var u = muArr[i] + kappa * sdArr[i];
      if (u > bestU) { bestU = u; bestI = i; }
    }
    p.noStroke();
    p.fill(20, 24, 31);
    for (k = 0; k < 3; k++) p.circle(X(obsX[k]), Y(yS[k]), 8);
    p.fill(14, 140, 122);
    p.circle(X(gridX[bestI]), Y(bestU), 11);
    p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("kappa = " + kappa.toFixed(2) + "   next x = " + gridX[bestI].toFixed(2), L, 12);
    p.fill(36, 70, 216); p.text("blue: mean", L + 250, 12);
    p.fill(255, 79, 31); p.text("orange: UCB", L + 340, 12);
    p.fill(110, 118, 129); p.textAlign(p.CENTER, p.TOP);
    for (var tx = -4; tx <= 0; tx++) p.text(tx, X(tx), B + 6);
    p.text("log10 learning rate", (L + R) / 2, B + 24);
  };
}
```

## Grid, random, and Bayesian search

**Grid search** evaluates a fixed lattice of values. It is predictable, but in several dimensions it wastes runs repeating identical values of an important hyperparameter while varying an unimportant one.

**Random search** samples each coordinate independently. As James Bergstra and Yoshua Bengio showed in 2012, when only a few hyperparameters matter, random search tests far more distinct values of the ones that count using the same budget.

Both grid and random search ignore past results. **Bayesian optimisation** reads every trial seen so far, fits a cheap **surrogate model** to approximate the validation score, and uses an **acquisition function** to choose the single next point worth training.

## Gaussian process surrogate and UCB

A common surrogate is a **Gaussian process (GP)** with a radial basis function (RBF) kernel:

$$
k(x, x') = \exp\!\left(-\frac{(x - x')^2}{2\ell^2}\right)
$$

Here $x$ and $x'$ are two candidate hyperparameter values (such as log learning rates) and $\ell$ is the length scale controlling how smoothly the score changes.

Given observed inputs $X$ and standardised scores $y$, with small observation noise $\sigma_n^2$, the GP predicts a mean $\mu(x_*)$ and variance $\sigma^2(x_*)$ at any candidate $x_*$:

$$
\mu(x_*) = k_*^{\top}(K + \sigma_n^2 I)^{-1} y, \qquad \sigma^2(x_*) = k(x_*, x_*) - k_*^{\top}(K + \sigma_n^2 I)^{-1} k_*
$$

Here $K$ is the matrix of kernel values between observed trials, $k_*$ holds the kernel values between observed trials and $x_*$, and $I$ is the identity matrix. Near an observed trial, $\sigma(x_*)$ collapses toward zero; in unexplored gaps, it grows large. The length scale $\ell$ controls how far one observation informs its neighbours: a small $\ell$ treats points only a short distance apart as nearly unrelated, while a large $\ell$ assumes a very smooth curve across the whole range. Small observation noise $\sigma_n^2$ keeps the matrix invertible and reflects minor run-to-run jitter from random seeds.

To pick the next trial, **Upper Confidence Bound (UCB)** scores every candidate as:

$$
\operatorname{UCB}(x_*) = \mu(x_*) + \kappa\,\sigma(x_*)
$$

Here $\kappa \ge 0$ sets the trade-off between **exploitation** (high predicted mean $\mu$) and **exploration** (high uncertainty $\sigma$). Standardising the observed scores first keeps $\kappa$ on a consistent scale. Other common acquisition functions, such as Expected Improvement, balance the same two forces differently.

## Worked example

Use an illustrative synthetic curve representing validation accuracy as a function of $\log_{10}(\text{learning rate})$ on $[-4, 0]$, evaluated on an 81-point candidate grid. The true optimum on the grid sits at `x = -2.55` with score `0.881`. Give every method a budget of 8 evaluations:

- **Grid search (8 evenly spaced points):** best `x = -2.286`, score `0.833`.
- **Random search (8 points, seed 3):** best `x = -2.267`, score `0.827`.
- **Bayesian optimisation (GP-UCB, $\kappa = 2.0$, $\ell = 0.45$):** starts at `x = -3.7` (`0.633`), `-1.7` (`0.727`), and `-0.3` (`0.646`), then takes 5 guided steps:

| Step | Chosen `x` | Predicted $\mu$ | Predicted $\sigma$ | Standardised UCB | Observed `y` |
| --- | --- | --- | --- | --- | --- |
| 1 | -2.15 | 0.704 | 0.033 | 2.441 | 0.789 |
| 2 | -2.6 | 0.76 | 0.047 | 2.441 | 0.877 |
| 3 | -2.9 | 0.844 | 0.043 | 2.143 | 0.782 |
| 4 | -2.5 | 0.879 | 0.004 | 1.7 | 0.88 |
| 5 | -1.05 | 0.743 | 0.077 | 1.472 | 0.779 |

Step 1 probes the gap left of `-1.7` and finds `0.789`. Step 2 leaps into the gap around `-2.6` and jumps to `0.877`. Step 3 checks the left shoulder (`-2.9`), confirming the score falls off. Step 4 exploits the narrow peak at `-2.5`, scoring `0.88` (within `0.001` of the grid optimum `0.881`). Step 5 explores the remaining wide gap at `-1.05`, where uncertainty is highest (`0.077`).

## Code

This pure-NumPy script runs all three searches in under a second and prints every number above.

```python
import numpy as np

rng = np.random.default_rng(3)

# Synthetic validation score as a function of log10(learning rate) in [-4, 0]
def objective(x):
    return (
        0.72
        + 0.17 * np.exp(-((x + 2.55) ** 2) / 0.18)
        + 0.09 * np.exp(-((x + 0.95) ** 2) / 0.22)
        - 0.03 * (x + 2.0) ** 2
    )

def rbf_kernel(a, b, length=0.45):
    d = a[:, None] - b[None, :]
    return np.exp(-0.5 * (d / length) ** 2)

def gp_predict(X_obs, y_obs, X_grid, length=0.45, noise=1e-4):
    K = rbf_kernel(X_obs, X_obs, length) + noise * np.eye(len(X_obs))
    Ks = rbf_kernel(X_obs, X_grid, length)
    alpha = np.linalg.solve(K, y_obs)
    mu = Ks.T @ alpha
    v = np.linalg.solve(K, Ks)
    var = np.maximum(1.0 - np.sum(Ks * v, axis=0), 0.0)
    return mu, np.sqrt(var)

grid = np.linspace(-4.0, 0.0, 81)
true_vals = objective(grid)
best_idx = int(np.argmax(true_vals))
print(f"true optimum on grid: x={round(float(grid[best_idx]), 2)}, y={round(float(true_vals[best_idx]), 3)}")

X_grid_s = np.linspace(-4.0, 0.0, 8)
y_grid_s = objective(X_grid_s)
print(f"grid search (8 pts) best:   x={round(float(X_grid_s[np.argmax(y_grid_s)]), 3)}, y={round(float(y_grid_s.max()), 3)}")

X_rand = rng.uniform(-4.0, 0.0, size=8)
y_rand = objective(X_rand)
print(f"random search (8 pts) best: x={round(float(X_rand[np.argmax(y_rand)]), 3)}, y={round(float(y_rand.max()), 3)}")

kappa = 2.0
X_bo = np.array([-3.7, -1.7, -0.3])
y_bo = objective(X_bo)
print("\ninitial points:")
for xi, yi in zip(X_bo, y_bo):
    print(f"  x={round(float(xi), 2)}, y={round(float(yi), 3)}")

print("\nGP-UCB steps (kappa=2.0):")
for step in range(1, 6):
    y_mean = y_bo.mean()
    y_std = y_bo.std() if y_bo.std() > 1e-8 else 1.0
    mu_s, sd_s = gp_predict(X_bo, (y_bo - y_mean) / y_std, grid)
    mu = mu_s * y_std + y_mean
    sd = sd_s * y_std
    ucb = mu_s + kappa * sd_s
    for xi in X_bo:
        ucb[np.abs(grid - xi) < 1e-6] = -np.inf
    j = int(np.argmax(ucb))
    x_next = float(grid[j])
    y_next = float(objective(x_next))
    print(f"  step {step}: x={round(x_next, 2)}, mu={round(float(mu[j]), 3)}, "
          f"sd={round(float(sd[j]), 3)}, ucb_std={round(float(ucb[j]), 3)}, y={round(y_next, 3)}")
    X_bo = np.append(X_bo, x_next)
    y_bo = np.append(y_bo, y_next)

bi = int(np.argmax(y_bo))
print(f"\nBayesian opt (8 pts) best:  x={round(float(X_bo[bi]), 2)}, y={round(float(y_bo[bi]), 3)}")
```

## Where this shows up in LLMs

Training a large language model is far too expensive for full Bayesian optimisation over the biggest run, so teams tune hyperparameters on smaller proxy runs and transfer them using scaling rules. For fine-tuning, LoRA rank, learning rate, weight decay, and retrieval settings (such as chunk size or reranker weights), Bayesian optimisation or multi-fidelity search frameworks are widely used because each evaluation still takes minutes or hours.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does random search usually outperform grid search when only a few hyperparameters matter?",
      "options": [
        "Random search fits a Gaussian process after every run",
        "Random search always finds the exact global optimum",
        "Random search covers more distinct values along the important axes with the same budget",
        "Grid search cannot evaluate learning rates on a log scale"
      ],
      "answer": 2,
      "explain": "A grid repeats the same values of an important setting for every setting of an irrelevant one. Random sampling spreads trials across unique values on every axis."
    },
    {
      "q": "In UCB, what happens as you increase kappa from 0 to 4?",
      "options": [
        "The acquisition function puts more weight on exploration in uncertain gaps",
        "The surrogate stops using past observations",
        "The RBF length scale shrinks to zero",
        "The search only repeats the best trial seen so far"
      ],
      "answer": 0,
      "explain": "UCB equals mu + kappa * sigma. Raising kappa amplifies the uncertainty term sigma, pulling the next trial away from known points toward wide unexplored regions."
    },
    {
      "q": "In the worked example, why did step 5 jump to x = -1.05 even though x = -2.5 already scored 0.88?",
      "options": [
        "Step 4 lowered the score at -2.5 below 0.70",
        "The algorithm stopped updating the Gaussian process after step 3",
        "Grid search overrode the surrogate",
        "Uncertainty around -2.5 had collapsed, while -1.05 still had high uncertainty (0.077) and a decent predicted mean"
      ],
      "answer": 3,
      "explain": "After sampling -2.15, -2.6, -2.9, and -2.5, uncertainty near the peak was tiny (0.004 at step 4). At kappa = 2.0, the wide gap at -1.05 (sd = 0.077) achieved the highest UCB score."
    },
    {
      "q": "Near an already evaluated trial, how does the GP predictive standard deviation sigma behave (with tiny noise)?",
      "options": [
        "It grows toward infinity",
        "It drops toward zero",
        "It stays fixed at 1.0",
        "It equals the observed validation score y"
      ],
      "answer": 1,
      "explain": "With small observation noise, the GP knows the function value almost exactly at observed points, so uncertainty collapses near zero there and rises in gaps between trials."
    }
  ]
}
```
