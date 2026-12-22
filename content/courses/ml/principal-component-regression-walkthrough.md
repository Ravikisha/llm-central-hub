---
title: "Principal component regression walkthrough"
summary: "Replace correlated features with their top singular directions in NumPy, stabilise least-squares weights, and see where unsupervised projection can fall short."
---

When two input features move almost identically, ordinary least squares struggles to split credit between them. One weight jumps strongly positive while the other jumps strongly negative, amplifying any small measurement noise on new data. **Principal component regression (PCR)** avoids this instability by projecting the features onto their top orthogonal directions before fitting a linear model.

Drag left and right across the sketch below to rotate the blue line through a cloud of two correlated features. Watch how the projected spread along the line peaks near 45 degrees (the first principal direction) and drops near zero perpendicular to it. That tiny perpendicular axis is where small noise explodes when least squares divides by its length.

```p5
// @title Rotating a projection axis across correlated features
// @height 340
// @caption Drag left and right to rotate the axis. Notice where variance peaks and where residual spread vanishes.
function sketch(p, size) {
  var angle = 0.25;
  var pts = [];
  for (var i = 0; i < 28; i++) {
    var t = -1.6 + (3.2 * i) / 27;
    var n = Math.sin(i * 12.7) * 0.14;
    pts.push({ x: t, y: t + n });
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateAngle() {
    angle = p.constrain(p.map(p.mouseX, 40, p.width - 40, -0.5, 2.2), -0.5, 2.2);
  }
  p.mousePressed = updateAngle;
  p.mouseDragged = updateAngle;
  p.draw = function () {
    p.background(250, 250, 251);
    var cx = p.width * 0.5;
    var cy = p.height * 0.54;
    var scale = Math.min(p.width, p.height) * 0.21;
    var ux = Math.cos(angle);
    var uy = Math.sin(angle);

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(cx - scale * 2.1, cy, cx + scale * 2.1, cy);
    p.line(cx, cy - scale * 1.9, cx, cy + scale * 1.9);

    // Direction of PC1 (45 degrees)
    var p1x = Math.cos(Math.PI / 4);
    var p1y = Math.sin(Math.PI / 4);
    p.stroke(14, 140, 122);
    p.strokeWeight(1.5);
    p.line(cx - p1x * scale * 2.0, cy + p1y * scale * 2.0, cx + p1x * scale * 2.0, cy - p1y * scale * 2.0);

    // Rotating projection axis
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.line(cx - ux * scale * 2.0, cy + uy * scale * 2.0, cx + ux * scale * 2.0, cy - uy * scale * 2.0);

    var varAlong = 0;
    var varOrth = 0;
    for (var i = 0; i < pts.length; i++) {
      var pt = pts[i];
      var proj = pt.x * ux + pt.y * uy;
      var rx = pt.x - proj * ux;
      var ry = pt.y - proj * uy;
      varAlong += proj * proj;
      varOrth += rx * rx + ry * ry;
      var px = cx + pt.x * scale;
      var py = cy - pt.y * scale;
      var qx = cx + proj * ux * scale;
      var qy = cy - proj * uy * scale;
      p.stroke(255, 79, 31);
      p.strokeWeight(1.2);
      p.line(px, py, qx, qy);
      p.noStroke();
      p.fill(20, 24, 31);
      p.circle(px, py, 5);
      p.fill(36, 70, 216);
      p.circle(qx, qy, 5);
    }
    varAlong /= pts.length;
    varOrth /= pts.length;
    var deg = (angle * 180) / Math.PI;
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Angle: " + deg.toFixed(0) + " deg   Variance along line: " + varAlong.toFixed(2), 18, 12);
    p.fill(255, 79, 31);
    p.text("Residual variance: " + varOrth.toFixed(3), 18, 30);
    p.fill(14, 140, 122);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("green line: PC1 (45 deg)", p.width - 18, 12);
  };
}
```

## How PCR works through SVD

Start by standardising each feature column with the training mean and standard deviation, and centring the target $y_c = y - \bar{y}$. Standardising matters because principal components follow variance; without scaling, a column measured in millimetres would dominate the exact same column measured in metres.

Next, factor the standardised training matrix $X_s$ (shape $n \times p$) using the **singular value decomposition (SVD)**:

$$
X_s = U \Sigma V^{\top}
$$

Here $U$ has orthonormal columns spanning the rows, $\Sigma$ is a diagonal matrix of non-negative singular values $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_p$, and the columns of $V$ are the **principal directions** in feature space. The share of feature variance captured by component $j$ is $\sigma_j^2 / \sum_{i=1}^{p} \sigma_i^2$.

To build a PCR model with $k$ components, keep only the first $k$ columns $U_k$, $V_k$, and singular values $\Sigma_k$. Form the compressed scores $Z_k = X_s V_k = U_k \Sigma_k$, and fit ordinary least squares on $Z_k$:

$$
\hat{\gamma}_k = \Sigma_k^{-1} U_k^{\top} y_c, \qquad \hat{\beta}_{\text{PCR}} = V_k \hat{\gamma}_k
$$

Here $\hat{\gamma}_k$ holds the $k$ regression weights in principal-component coordinates, and $\hat{\beta}_{\text{PCR}}$ maps those weights back to the original standardised features. Notice the division by $\sigma_j$ inside $\Sigma_k^{-1}$. Dropping a near-zero singular value removes the division that inflates variance, which is why PCR acts like a hard-cutoff cousin of ridge regression (which shrinks every direction smoothly instead of dropping the small ones outright).

## Worked example

Consider an illustrative synthetic dataset with 60 training rows, 60 test rows, and 4 features. Feature `x1` equals `x0` plus tiny Gaussian noise, giving a training correlation of 0.9977. Feature `x2` is an independent signal, and `x3` is pure noise. The target is $y = 2 x_0 + x_1 - 1.5 x_2$ plus noise of standard deviation 0.6.

After standardising with the training statistics only, SVD gives:

- Singular values: `11.108`, `7.925`, `7.325`, `0.368`.
- Variance ratios: `0.514`, `0.262`, `0.224`, `0.001`.
- Cumulative variance: `0.514`, `0.776`, `0.999`, `1.0`.

The fourth singular value is only 0.368 and explains 0.001 of the variance. It measures the tiny gap `x1 - x0`. Now compare PCR for each $k$:

| Components $k$ | Train MSE | Test MSE | Norm $\|\hat{\beta}\|_2$ | Weights (`x0`, `x1`, `x2`, `x3`) |
| --- | --- | --- | --- | --- |
| 1 | 2.25 | 2.617 | 1.93 | `[1.329, 1.328, -0.077, 0.432]` |
| 2 | 0.681 | 0.297 | 2.286 | `[1.409, 1.412, -1.087, -0.25]` |
| 3 | 0.323 | 0.328 | 2.372 | `[1.318, 1.319, -1.443, 0.256]` |
| 4 (full OLS) | 0.299 | 0.34 | 4.004 | `[-0.965, 3.599, -1.442, 0.268]` |

Look at `k = 4`, which matches direct OLS to three decimals. Dividing by `0.368` creates two opposing weights, `-0.965` and `3.599`, whose sum is near the combined signal (`2.634`), inflating the weight norm to `4.004`.

Dropping just that one tiny component (`k = 3`) snaps the weights on `x0` and `x1` into balance (`1.318` and `1.319`), shrinks the norm to `2.372`, and cuts test MSE from `0.34` to `0.328`. Dropping to `k = 2` lowers test MSE further to `0.297`, though train MSE rises to `0.681` and the weight on `x3` flips sign to `-0.25`.

## One real caveat

PCR picks directions using $X_s$ alone and never looks at $y$. In this run, `x2` (signal) and `x3` (noise) happened to have similar variance after standardisation, so the second component mixed part of the noise feature into the fit. If a target depends heavily on a low-variance direction of $X$, PCR discards the signal along with the noise. Always choose $k$ with validation data, not by explained variance alone.

## Code

This NumPy script reproduces the singular values, variance ratios, MSE values, and OLS check.

```python
import numpy as np

rng = np.random.default_rng(0)

def make_data(n, rng):
    z = rng.normal(0.0, 1.0, size=n)
    x0 = z
    x1 = z + rng.normal(0.0, 0.06, size=n)   # nearly collinear with x0
    x2 = rng.normal(0.0, 1.0, size=n)        # independent signal
    x3 = rng.normal(0.0, 0.7, size=n)        # noise feature
    X = np.column_stack([x0, x1, x2, x3])
    y = 2.0 * x0 + 1.0 * x1 - 1.5 * x2 + rng.normal(0.0, 0.6, size=n)
    return X, y

X_tr, y_tr = make_data(60, rng)
X_te, y_te = make_data(60, rng)

# Standardise using training statistics only
mu_x = X_tr.mean(axis=0)
sd_x = X_tr.std(axis=0)
X_tr_s = (X_tr - mu_x) / sd_x
X_te_s = (X_te - mu_x) / sd_x
mu_y = y_tr.mean()
y_tr_c = y_tr - mu_y

U, S, Vt = np.linalg.svd(X_tr_s, full_matrices=False)
var_ratio = (S ** 2) / (S ** 2).sum()

print("singular values:", np.round(S, 3))
print("variance ratio: ", np.round(var_ratio, 3))
print("cumulative var: ", np.round(np.cumsum(var_ratio), 3))
print("corr(x0, x1):   ", round(float(np.corrcoef(X_tr[:, 0], X_tr[:, 1])[0, 1]), 4))

for k in [1, 2, 3, 4]:
    Uk = U[:, :k]
    Sk = S[:k]
    Vk = Vt[:k].T
    gamma_k = (Uk.T @ y_tr_c) / Sk
    beta_k = Vk @ gamma_k
    pred_tr = mu_y + X_tr_s @ beta_k
    pred_te = mu_y + X_te_s @ beta_k
    tr_mse = float(np.mean((y_tr - pred_tr) ** 2))
    te_mse = float(np.mean((y_te - pred_te) ** 2))
    norm_b = float(np.linalg.norm(beta_k))
    print(f"k={k}: train_MSE={round(tr_mse, 3)}, test_MSE={round(te_mse, 3)}, "
          f"||beta||={round(norm_b, 3)}, beta={np.round(beta_k, 3)}")

beta_ols = np.linalg.lstsq(X_tr_s, y_tr_c, rcond=None)[0]
print("direct OLS beta:", np.round(beta_ols, 3))
```

## Where this shows up in LLMs

Large embedding vectors from language models often carry strong correlations across dimensions. When engineers fit lightweight linear probes or classifiers on frozen embeddings with limited labelled data, projecting onto top principal components cuts variance and reduces overfitting. The same low-rank SVD thinking also underpins parameter-efficient adaptation methods and activation analysis, though modern models learn task-aligned projections rather than relying on input variance alone.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why should you standardise features with training statistics before running SVD for PCR?",
      "options": [
        "SVD fails on uncentred integers",
        "Without scaling, a feature with larger numeric units dominates the top components",
        "Standardising forces all singular values to equal 1",
        "It prevents the target y from containing noise"
      ],
      "answer": 1,
      "explain": "Principal directions maximise variance, so changing a unit from metres to millimetres would distort the components. Using training statistics only also avoids leaking test information."
    },
    {
      "q": "In the worked example, why did full OLS (k = 4) produce weights -0.965 and 3.599 for x0 and x1?",
      "options": [
        "x0 and x1 are uncorrelated in the training set",
        "The target y depends negatively on x0",
        "The test set was used during SVD",
        "Inverting the tiny fourth singular value (0.368) amplified the noise gap between x0 and x1"
      ],
      "answer": 3,
      "explain": "Because x0 and x1 have correlation 0.9977, their difference corresponds to the tiny singular value 0.368. Dividing by it inflates opposing weights and raises the weight norm to 4.004."
    },
    {
      "q": "What is the main blind spot of choosing components solely by explained variance in X?",
      "options": [
        "A low-variance direction in X can still carry important signal for predicting y",
        "Explained variance ratios can be negative",
        "Keeping fewer components always increases test MSE",
        "PCR cannot map weights back to original features"
      ],
      "answer": 0,
      "explain": "SVD ignores the target y. If the target aligns with a direction of small variance in X, PCR drops it even though it helps predict y."
    },
    {
      "q": "When k equals the full number of linearly independent features p, what does PCR produce?",
      "options": [
        "A ridge regression model with penalty 1",
        "All weights set to zero",
        "The exact same predictions and weights as ordinary least squares",
        "A model that ignores x3"
      ],
      "answer": 2,
      "explain": "Keeping all p singular directions retains the full column space of X_s, so PCR reproduces direct OLS identically, matching beta = [-0.965, 3.599, -1.442, 0.268]."
    }
  ]
}
```
