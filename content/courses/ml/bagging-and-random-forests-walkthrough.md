---
title: "Bagging and random forests walkthrough"
summary: "Build a bagged forest in NumPy to see how averaging reduces variance, how feature subsampling decorrelates trees, and how out-of-bag error works."
---

A single decision tree fits a training table well, yet shifting a few rows can change its root split and reshape its predictions. Averaging many trees calms that noise, provided the trees do not all make the same mistakes. This walkthrough builds regression trees in pure NumPy and measures how bagging and random forests cut error step by step.

Drag left and right across the sketch below to change the average correlation $\rho$ between pairs of trees. Watch the curve for ensemble variance as the number of trees $B$ grows from 1 to 40, when each tree has variance $\sigma^2 = 1$. The orange dashed line marks the floor $\rho \sigma^2$ that adding more trees can never push past.

```p5
// @title Ensemble variance as trees and correlation change
// @height 340
// @caption Drag left and right to adjust tree correlation rho. Lower correlation lowers the variance floor.
function sketch(p, size) {
  var rho = 0.8;
  var maxB = 40;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateRho() {
    rho = p.constrain(p.map(p.mouseX, 56, p.width - 24, 0.0, 0.95), 0.0, 0.95);
  }
  p.mousePressed = updateRho;
  p.mouseDragged = updateRho;
  function ensVar(b) { return rho + (1 - rho) / b; }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 24, T = 40, B = p.height - 46;
    function X(b) { return L + ((b - 1) / (maxB - 1)) * (R - L); }
    function Y(v) { return B - v * (B - T); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 5; g++) {
      var gv = g * 0.2;
      p.line(L, Y(gv), R, Y(gv));
    }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);
    p.stroke(255, 79, 31);
    p.strokeWeight(1.5);
    for (var x = L; x < R - 4; x += 12) {
      p.line(x, Y(rho), x + 6, Y(rho));
    }
    p.noFill();
    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    p.beginShape();
    for (var b = 1; b <= maxB; b++) {
      p.vertex(X(b), Y(ensVar(b)));
    }
    p.endShape();
    p.noStroke();
    p.fill(14, 140, 122);
    p.circle(X(5), Y(ensVar(5)), 9);
    p.circle(X(40), Y(ensVar(40)), 9);
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Correlation rho = " + rho.toFixed(2) + "   floor = " + rho.toFixed(2), L, 12);
    p.fill(14, 140, 122);
    p.text("B=5: " + ensVar(5).toFixed(3) + "   B=40: " + ensVar(40).toFixed(3), L + 230, 12);
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 5; g++) {
      p.text((g * 0.2).toFixed(1), L - 8, Y(g * 0.2));
    }
    p.textAlign(p.CENTER, p.TOP);
    var ticks = [1, 10, 20, 30, 40];
    for (var i = 0; i < ticks.length; i++) {
      p.text(ticks[i], X(ticks[i]), B + 6);
    }
    p.text("number of trees B (sigma squared = 1)", (L + R) / 2, B + 24);
    p.fill(255, 79, 31);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("correlation floor", R - 4, Y(rho) - 4);
  };
}
```

## Why averaging helps, and where it stops

In bagging (bootstrap aggregating, introduced by Leo Breiman in 1996), each tree is fitted on a bootstrap sample: draw $n$ rows with replacement from the $n$ training rows. Predict by averaging the $B$ tree outputs.

Suppose every tree prediction at a given input has variance $\sigma^2$, and every pair of trees has correlation $\rho$. The variance of their average is:

$$
\operatorname{Var}\!\left(\frac{1}{B}\sum_{b=1}^{B} \hat{f}_b(x)\right) = \rho\,\sigma^2 + \frac{1 - \rho}{B}\,\sigma^2
$$

Here $B$ is the number of trees, $\hat{f}_b(x)$ is the prediction of tree $b$ at input $x$, $\sigma^2$ is the variance of a single tree, and $\rho$ is the pairwise correlation between two trees.

The second term shrinks toward zero as $B$ grows. The first term, $\rho \sigma^2$, does not depend on $B$ at all. If every tree splits on the same dominant feature first, the trees agree on the same errors, $\rho$ stays high, and more trees stop helping.

A **random forest** (Leo Breiman, 2001) targets that first term. At each split, the tree may only inspect a random subset of $m$ out of $p$ features. Forced to skip the dominant feature sometimes, trees build different branches, which lowers $\rho$. The cost is that individual trees lose a little accuracy, so $m$ is a balance between weaker single trees and lower correlation.

## Free validation with out-of-bag rows

Because each bootstrap sample draws $n$ rows with replacement, any single row avoids being picked on one draw with probability $1 - 1/n$. Across all $n$ draws, its chance of staying out is:

$$
P(\text{out of bag}) = \left(1 - \frac{1}{n}\right)^n \approx e^{-1} \approx 0.368
$$

Here $n$ is the number of training rows and $e$ is Euler's number. Roughly 36.8 percent of rows are unseen by any given tree. Averaging only the trees that never saw row $i$ produces an **out-of-bag (OOB)** prediction for row $i$, giving an error estimate without a separate validation split.

## Worked example

Consider an illustrative synthetic regression dataset with 80 training rows, 200 test rows, and 6 features. Features `x0`, `x1`, and `x2` are noisy copies of one latent signal `z0`, with `x0` carrying the least noise. Features `x3` and `x4` are noisy copies of a second signal `z1`, and `x5` is pure noise. The target is $y = 2 z_0 + 1.5 z_1$ plus Gaussian noise.

First check the formula with $\sigma^2 = 1$. At $\rho = 0.8$, moving from $B = 1$ to $B = 5$ drops variance from 1.0 to 0.84, and $B = 40$ reaches 0.805. Lowering $\rho$ to 0.5 drops $B = 5$ to 0.6 and $B = 40$ to 0.512. For $n = 80$, the exact OOB probability $(1 - 1/80)^{80}$ is 0.366, right next to $e^{-1} = 0.368$.

Now fit depth-4 regression trees in NumPy. Each split tests the column mean to keep the code fast in the browser. A single tree scores a test MSE of 1.626. Running 40 trees produces the table below:

| Model | Avg single-tree MSE | Ensemble test MSE | OOB MSE | Mean OOB share | Mean tree corr | Root split on `x0` |
| --- | --- | --- | --- | --- | --- | --- |
| Bagging (`m = 6`) | 2.315 | 1.283 | 1.183 | 0.362 | 0.804 | 0.65 |
| Random forest (`m = 3`) | 2.319 | 1.244 | 1.075 | 0.359 | 0.777 | 0.2 |
| Random forest (`m = 2`) | 2.528 | 1.341 | 1.109 | 0.367 | 0.74 | 0.5 |

Every bagged tree uses less data than the full single tree, so an average single bootstrap tree is worse (2.315 vs 1.626). Yet averaging 40 of them cuts test MSE to 1.283. Restricting each split to `m = 3` keeps single-tree quality almost flat (2.319), drops correlation from 0.804 to 0.777, and lowers root reliance on `x0` from 0.65 to 0.2, improving test MSE to 1.244 and OOB MSE to 1.075. Pushing further to `m = 2` reduces correlation to 0.74, but individual trees suffer too much (2.528) and ensemble test MSE climbs back to 1.341.

## Code

This pure-NumPy script reproduces every number above in about a second.

```python
import numpy as np

rng = np.random.default_rng(0)

# Two latent signals (z0, z1) observed through correlated copies, plus one noise feature x5.
def make_data(n, rng):
    z0 = rng.normal(0.0, 1.0, size=n)
    z1 = rng.normal(0.0, 1.0, size=n)
    X = np.column_stack([
        z0 + rng.normal(0.0, 0.15, size=n),
        z0 + rng.normal(0.0, 0.25, size=n),
        z0 + rng.normal(0.0, 0.25, size=n),
        z1 + rng.normal(0.0, 0.20, size=n),
        z1 + rng.normal(0.0, 0.25, size=n),
        rng.normal(0.0, 1.0, size=n),
    ])
    y = 2.0 * z0 + 1.5 * z1 + rng.normal(0.0, 0.7, size=n)
    return X, y

def fit_tree(X, y, max_depth=4, max_features=None, r=None, depth=0):
    n = len(y)
    if depth >= max_depth or n < 6:
        return float(y.mean())
    p = X.shape[1]
    feats = range(p) if max_features is None else r.choice(p, size=max_features, replace=False)
    total_sum = y.sum()
    best_gain, best_f, best_t = -1.0, None, None
    for f in feats:
        col = X[:, f]
        t = float(col.mean())
        m = col <= t
        nl = int(m.sum())
        nr = n - nl
        if nl < 2 or nr < 2:
            continue
        sl = y[m].sum()
        sr = total_sum - sl
        gain = (sl * sl) / nl + (sr * sr) / nr
        if gain > best_gain:
            best_gain, best_f, best_t = gain, int(f), t
    if best_f is None:
        return float(y.mean())
    m = X[:, best_f] <= best_t
    return (
        best_f,
        best_t,
        fit_tree(X[m], y[m], max_depth, max_features, r, depth + 1),
        fit_tree(X[~m], y[~m], max_depth, max_features, r, depth + 1),
    )

def predict_tree(node, X):
    if not isinstance(node, tuple):
        return np.full(len(X), node)
    f, t, left, right = node
    m = X[:, f] <= t
    out = np.empty(len(X))
    if m.any():
        out[m] = predict_tree(left, X[m])
    if (~m).any():
        out[~m] = predict_tree(right, X[~m])
    return out

def mse(a, b):
    return float(np.mean((a - b) ** 2))

X_tr, y_tr = make_data(80, rng)
X_te, y_te = make_data(200, rng)

single = fit_tree(X_tr, y_tr, max_depth=4, max_features=None, r=rng)
print("single tree test MSE:", round(mse(y_te, predict_tree(single, X_te)), 3))

n = len(y_tr)
n_trees = 40
for label, mf in [("bagging (m=6)", None), ("random forest (m=3)", 3), ("random forest (m=2)", 2)]:
    r = np.random.default_rng(7)
    te_preds = np.empty((n_trees, len(X_te)))
    oob_sum = np.zeros(n)
    oob_cnt = np.zeros(n)
    oob_fracs = []
    root_x0 = 0
    for b in range(n_trees):
        idx = r.integers(0, n, size=n)
        in_bag = np.zeros(n, dtype=bool)
        in_bag[idx] = True
        oob = ~in_bag
        oob_fracs.append(float(oob.mean()))
        tree = fit_tree(X_tr[idx], y_tr[idx], max_depth=4, max_features=mf, r=r)
        if isinstance(tree, tuple) and tree[0] == 0:
            root_x0 += 1
        te_preds[b] = predict_tree(tree, X_te)
        if oob.any():
            oob_sum[oob] += predict_tree(tree, X_tr[oob])
            oob_cnt[oob] += 1
    valid = oob_cnt > 0
    oob_mse = float(np.mean((oob_sum[valid] / oob_cnt[valid] - y_tr[valid]) ** 2))
    corr = np.corrcoef(te_preds)
    iu = np.triu_indices(n_trees, k=1)
    avg_single = float(np.mean((te_preds - y_te) ** 2))
    ens_mse = mse(y_te, te_preds.mean(axis=0))
    print(f"{label}:")
    print(f"  avg_single_MSE={round(avg_single, 3)}, ens_MSE={round(ens_mse, 3)}, "
          f"OOB_MSE={round(oob_mse, 3)}, OOB_frac={round(float(np.mean(oob_fracs)), 3)}, "
          f"corr={round(float(corr[iu].mean()), 3)}, root_x0={round(root_x0 / n_trees, 3)}")

print("\n(1 - 1/80)^80 =", round((1 - 1 / 80) ** 80, 3), "exp(-1) =", round(float(np.exp(-1)), 3))
for rho in [0.80, 0.50]:
    vals = [round(rho + (1 - rho) / B, 3) for B in [1, 5, 40]]
    print(f"sigma2=1, rho={rho}, B=[1, 5, 40] -> {vals}")
```

## Where this shows up in LLMs

Random forests are not inside transformer layers, yet the same variance-reduction logic drives **model ensembling and self-consistency decoding**. Sampling several independent reasoning chains and taking a majority vote cuts error only when the chains disagree in uncorrelated ways, just like decorrelated trees. Tree ensembles also run alongside LLMs in production pipelines to score tabular signals, rank retrieval candidates, or filter flagged prompts.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the ensemble variance formula, which term remains even if you train thousands of trees?",
      "options": [
        "sigma squared divided by B",
        "1 minus rho",
        "rho times sigma squared",
        "The out-of-bag fraction"
      ],
      "answer": 2,
      "explain": "As B grows, (1 - rho) * sigma^2 / B approaches zero, leaving rho * sigma^2. That floor is why lowering correlation between trees matters."
    },
    {
      "q": "In the worked example, why did random forest with m = 3 beat bagging (m = 6) on test MSE?",
      "options": [
        "It lowered tree correlation from 0.804 to 0.777 while keeping single-tree MSE nearly unchanged",
        "It reduced the out-of-bag fraction to zero",
        "It used deeper trees than bagging",
        "It trained on the test set features"
      ],
      "answer": 0,
      "explain": "At m = 3, single-tree MSE barely moved (2.319 vs 2.315), while correlation dropped from 0.804 to 0.777 and ensemble MSE improved from 1.283 to 1.244."
    },
    {
      "q": "Why did setting m = 2 perform worse than m = 3 in the worked example?",
      "options": [
        "It made correlation higher than bagging",
        "It prevented out-of-bag evaluation",
        "It caused division by zero in the mean split",
        "Individual trees got weaker (avg MSE rose to 2.528), outweighing the drop in correlation"
      ],
      "answer": 3,
      "explain": "Correlation fell to 0.74, but hiding four of six features at every split raised average single-tree MSE from 2.319 to 2.528, pushing ensemble MSE up to 1.341."
    },
    {
      "q": "Roughly what fraction of training rows are left out of each bootstrap sample when n is large?",
      "options": [
        "0.10",
        "0.368",
        "0.50",
        "0.632"
      ],
      "answer": 1,
      "explain": "The probability a row is never picked in n draws with replacement is (1 - 1/n)^n, which approaches 1/e, roughly 0.368. The remaining 0.632 appear at least once."
    }
  ]
}
```
