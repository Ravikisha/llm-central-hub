---
title: "Research direction: continual learning"
summary: "Updating a model on new tasks causes catastrophic forgetting of old ones, motivating regularization, replay buffers, and parameter-isolated adapters."
---

Pretrained models are expensive to rebuild from scratch whenever facts, tools, or user domains change. Yet fine-tuning directly on a stream of new examples overwrites weights needed for earlier capabilities, a failure known as **catastrophic forgetting**. **Continual learning** studies how to absorb new knowledge sequentially while keeping prior skills intact and avoiding full joint retraining.

Drag left and right across the plot below to vary the **anchor penalty** $\lambda$ (from $0.0$ to $10.0$) in a two-task quadratic problem. At $\lambda = 0$, the model matches Task 2 perfectly (orange) but forgets Task 1 (cobalt). As $\lambda$ rises, Task 1 stays protected while Task 2 stalls. The **mean loss** (teal) bottoms out between the two extremes around $\lambda = 1.0$.

```p5
// @title Stability-plasticity trade-off vs penalty lambda
// @height 340
// @caption Drag left and right to vary anchor strength lambda from 0 to 10.
function sketch(p, size) {
  var lam = 1.0;
  var H1 = [4.0, 0.5], t1 = [1.0, 0.5];
  var H2 = [1.0, 4.0], t2 = [-1.0, -1.5];
  function evalLam(l) {
    var th0 = (H2[0] * t2[0] + l * H1[0] * t1[0]) / (H2[0] + l * H1[0]);
    var th1 = (H2[1] * t2[1] + l * H1[1] * t1[1]) / (H2[1] + l * H1[1]);
    var l1 = 0.5 * (H1[0] * (th0 - t1[0]) * (th0 - t1[0]) + H1[1] * (th1 - t1[1]) * (th1 - t1[1]));
    var l2 = 0.5 * (H2[0] * (th0 - t2[0]) * (th0 - t2[0]) + H2[1] * (th1 - t2[1]) * (th1 - t2[1]));
    return { l1: l1, l2: l2, avg: 0.5 * (l1 + l2) };
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width) {
      lam = p.constrain(p.map(p.mouseX, 64, p.width - 28, 0, 10), 0, 10);
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var left = 64, right = p.width - 28, top = 54, bottom = p.height - 54;
    var yMax = 9.5;
    function xFor(l) { return left + (l / 10) * (right - left); }
    function yFor(v) { return bottom - (Math.min(v, yMax) / yMax) * (bottom - top); }
    var g, s;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (g = 0; g <= 8; g += 2) { p.line(left, yFor(g), right, yFor(g)); }
    var curves = [
      { key: "l1", col: p.color(36, 70, 216) },
      { key: "l2", col: p.color(255, 79, 31) },
      { key: "avg", col: p.color(14, 140, 122) }
    ];
    for (var ci = 0; ci < curves.length; ci++) {
      p.stroke(curves[ci].col);
      p.strokeWeight(2.5);
      p.noFill();
      p.beginShape();
      for (s = 0; s <= 10; s += 0.2) {
        p.vertex(xFor(s), yFor(evalLam(s)[curves[ci].key]));
      }
      p.endShape();
    }
    var cur = evalLam(lam);
    var bx = xFor(lam);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1.5);
    p.line(bx, top, bx, bottom);
    p.noStroke();
    p.fill(36, 70, 216); p.circle(bx, yFor(cur.l1), 9);
    p.fill(255, 79, 31); p.circle(bx, yFor(cur.l2), 9);
    p.fill(14, 140, 122); p.circle(bx, yFor(cur.avg), 9);
    p.stroke(20, 24, 31);
    p.strokeWeight(1);
    p.line(left, bottom, right, bottom);
    p.line(left, top, left, bottom);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 8; g += 2) { p.text(g, left - 8, yFor(g)); }
    p.textAlign(p.CENTER, p.TOP);
    for (var xt = 0; xt <= 10; xt += 2) { p.text(xt, xFor(xt), bottom + 6); }
    p.text("Anchor penalty lambda (0 = no protection, 10 = rigid)", (left + right) / 2, bottom + 28);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("lambda = " + lam.toFixed(2), left, 14);
    p.fill(14, 140, 122);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("T1 " + cur.l1.toFixed(2) + "   T2 " + cur.l2.toFixed(2) + "   mean " + cur.avg.toFixed(2), right, 14);
  };
}
```

## Existing work and established algorithms

This section separates **published results** from **proposed ideas** and **unverified hypotheses**.

**Published results.** Sequential gradient updates on new tasks were documented to erase earlier learned associations in neural networks decades ago (McCloskey and Cohen, "Catastrophic Interference in Connectionist Networks: The Sequential Learning Problem", 1989). Anchoring parameters with quadratic penalties weighted by their diagonal Fisher information protects high-sensitivity weights while allowing less critical coordinates to adapt (Kirkpatrick et al., "Overcoming catastrophic forgetting in neural networks", 2017).

Three established method families dominate continual learning systems:

- **Regularization**, which penalizes drift away from prior parameters or prior output logits without storing old examples.
- **Experience replay**, which mixes a small buffer of retained or synthetic prior examples into each new training batch.
- **Parameter isolation**, which freezes the base weights and attaches task-specific low-rank adapters or routed modules.

## Open problems and hypotheses

Real language models contain billions of coupled parameters where diagonal curvature ignores strong cross-layer interactions. Replay buffers face privacy, licensing, and storage limits, while growing adapter libraries introduce routing errors when the task identity is unknown at inference time.

- **Proposed idea (unverified hypothesis):** Updating only sparse subspaces selected by gradient conflict between new batches and a tiny calibration replay set could retain general instruction-following better than uniform low-rank fine-tuning.
- **Proposed idea (unverified hypothesis):** Periodically merging task-specific adapters back into the shared base model using curvature-weighted averaging could bound serving memory without discarding newly acquired facts.
- **Open problem:** Distinguishing harmless style drift from true capability loss across hundreds of sequential updates still lacks a single low-cost early warning metric.

## The formula

After learning Task 1 to optimum $\boldsymbol{\theta}_1^*$ with diagonal curvature weights $F_j$ (a Fisher-information proxy), the anchored objective on Task 2 and the forgetting metric for task $i$ after final parameters $\boldsymbol{\theta}_T$ are:

$$
\mathcal{L}(\boldsymbol{\theta}) = \mathcal{L}_2(\boldsymbol{\theta}) + \frac{\lambda}{2} \sum_j F_j (\theta_j - \theta_{1,j}^*)^2, \qquad \text{Forgetting}_i = \mathcal{L}_i(\boldsymbol{\theta}_T) - \mathcal{L}_i(\boldsymbol{\theta}_i^*)
$$

Here $\lambda \ge 0$ controls the stability-plasticity trade-off, $F_j$ weights how sensitive Task 1 loss is to coordinate $\theta_j$, and $\text{Forgetting}_i$ measures how much Task $i$ loss worsens after later training. Replacing $F_j$ with $1$ yields plain isotropic L2 anchoring.

## The worked example

The numbers below are illustrative. First, solve the 2D quadratic sketch analytically with $H_1 = (4, 0.5)$ around $\boldsymbol{\theta}_1^* = (1.0, 0.5)$ and $H_2 = (1, 4)$ around $\boldsymbol{\theta}_2^* = (-1.0, -1.5)$: at $\lambda = 0$, $L_1 = 9.0$ and $L_2 = 0.0$ (mean `4.5`); at $\lambda = 1.0$, $L_1 = 1.11$ and $L_2 = 1.379$ (mean `1.244`); at $\lambda = 10.0$, $L_1 = 0.202$ and $L_2 = 4.373$ (mean `2.288`).

Now run a 20-dimensional sequential linear regression (`n = 120` samples per task, seed `0`). Task 1 relies mainly on features `0..9` (high input variance), while Task 2 shifts weights and activates features `10..19`. Baseline Task 1 optimum test MSE is `0.051`.

| Strategy | Task 1 MSE | Task 2 MSE | Mean MSE | Task 1 forgetting |
|---|---|---|---|---|
| Naive sequential ($\lambda = 0$) | 51.813 | 0.054 | 25.933 | 51.762 |
| Isotropic L2 ($\lambda = 1$) | 2.025 | 3.214 | 2.619 | 1.973 |
| Diagonal Fisher anchor ($\lambda = 1$) | 1.833 | 1.570 | 1.702 | 1.782 |
| Diagonal Fisher anchor ($\lambda = 5$) | 1.287 | 3.068 | 2.178 | 1.236 |
| Replay buffer (10% of Task 1) | 16.617 | 0.923 | 8.770 | 16.565 |
| Replay buffer (25% of Task 1) | 5.430 | 0.966 | 3.198 | 5.379 |
| Joint oracle (all data) | 1.927 | 1.436 | 1.682 | 1.876 |

Diagonal Fisher anchoring ($\lambda = 1$) drops mean MSE from `25.933` down to `1.702`, closely matching the joint oracle (`1.682`) and beating isotropic L2 (`2.619`). It locks down the high-variance Task 1 coordinates while leaving the other half free for Task 2.

## Code

This script reproduces the 2D stability-plasticity points and the 20-dimensional continual learning table.

```python
import numpy as np

rng = np.random.default_rng(0)

# Part 1: 2D analytical curve matching the sketch
H1, t1_star = np.array([4.0, 0.5]), np.array([1.0, 0.5])
H2, t2_star = np.array([1.0, 4.0]), np.array([-1.0, -1.5])
print("=== 2D stability-plasticity curve ===")
for lam in [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]:
    t = (H2 * t2_star + lam * H1 * t1_star) / (H2 + lam * H1)
    l1 = 0.5 * float(np.sum(H1 * (t - t1_star) ** 2))
    l2 = 0.5 * float(np.sum(H2 * (t - t2_star) ** 2))
    print(f"  lam={lam:>4}: L1={round(l1, 3)}, L2={round(l2, 3)}, mean={round(0.5*(l1+l2), 3)}")

# Part 2: 20-D sequential linear regression
d, n, noise_std = 20, 120, 0.2
scales1 = np.array([2.0] * 10 + [0.4] * 10)
X1 = rng.normal(0.0, 1.0, size=(n, d)) * scales1
w1_true = rng.normal(0.0, 1.0, size=d); w1_true[10:] *= 0.2
y1 = X1 @ w1_true + rng.normal(0.0, noise_std, size=n)

scales2 = np.array([0.4] * 10 + [2.0] * 10)
X2 = rng.normal(0.0, 1.0, size=(n, d)) * scales2
w2_true = rng.normal(0.0, 1.0, size=d); w2_true[:10] *= 0.2
y2 = X2 @ w2_true + rng.normal(0.0, noise_std, size=n)

X1_te = rng.normal(0.0, 1.0, size=(n, d)) * scales1
y1_te = X1_te @ w1_true + rng.normal(0.0, noise_std, size=n)
X2_te = rng.normal(0.0, 1.0, size=(n, d)) * scales2
y2_te = X2_te @ w2_true + rng.normal(0.0, noise_std, size=n)

def mse(X, y, w): return float(np.mean((X @ w - y) ** 2))

w1_opt = np.linalg.solve(X1.T @ X1 + 1e-4 * np.eye(d), X1.T @ y1)
l1_base = mse(X1_te, y1_te, w1_opt)
F_diag = np.mean(X1 ** 2, axis=0)

def fit_anchored(X, y, anchor, diag_w, lam):
    A = (X.T @ X) / len(X) + lam * np.diag(diag_w) + 1e-6 * np.eye(d)
    b = (X.T @ y) / len(X) + lam * (diag_w * anchor)
    return np.linalg.solve(A, b)

def report(name, w):
    l1, l2 = mse(X1_te, y1_te, w), mse(X2_te, y2_te, w)
    print(f"  {name:>18}: T1={round(l1, 3):>6}, T2={round(l2, 3):>6}, mean={round(0.5*(l1+l2), 3):>6}, forget={round(l1-l1_base, 3):>6}")

print(f"\n=== 20-D sequential regression (T1 opt = {round(l1_base, 3)}) ===")
rep10 = rng.choice(n, size=12, replace=False)
rep25 = rng.choice(n, size=30, replace=False)
for name, w in [
    ("naive_sequential", fit_anchored(X2, y2, w1_opt, np.zeros(d), 0.0)),
    ("isotropic_l2_lam1", fit_anchored(X2, y2, w1_opt, np.ones(d), 1.0)),
    ("fisher_ewc_lam1", fit_anchored(X2, y2, w1_opt, F_diag, 1.0)),
    ("fisher_ewc_lam5", fit_anchored(X2, y2, w1_opt, F_diag, 5.0)),
    ("replay_10pct", fit_anchored(np.vstack([X2, X1[rep10]]), np.concatenate([y2, y1[rep10]]), w1_opt, np.zeros(d), 0.0)),
    ("replay_25pct", fit_anchored(np.vstack([X2, X1[rep25]]), np.concatenate([y2, y1[rep25]]), w1_opt, np.zeros(d), 0.0)),
    ("joint_oracle", fit_anchored(np.vstack([X1, X2]), np.concatenate([y1, y2]), w1_opt, np.zeros(d), 0.0)),
]:
    report(name, w)
```

## Implementation, benchmarks, and reproducibility

Always include both **naive sequential fine-tuning** (lower bound) and **joint retraining** (upper bound) across identical total update budgets. Report final average score, **backward transfer (forgetting)** on earlier tasks, **forward transfer** on unseen tasks, extra memory used by replay buffers or adapters, and sensitivity to task ordering. Publish data order seeds, replay sampling policies, and learning-rate schedules so results reflect genuine resistance to forgetting rather than under-training on new tasks.

## Where this shows up in LLMs

Production teams run continual pretraining to keep base models current with new documentation, legal codes, or programming libraries, and run sequential post-training to add tool-calling or safety skills without eroding general reasoning. Replay mixtures, parameter-efficient adapters, and weight averaging are combined daily to balance fresh capability against regression risk.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the 20-D worked example, why did diagonal Fisher anchoring (lambda = 1) achieve a much lower mean MSE (1.702) than isotropic L2 anchoring (2.619)?",
      "options": [
        "It trained on 100% of Task 1 data again",
        "It weighted the penalty by Task 1 feature curvature, protecting key Task 1 dimensions while freeing others for Task 2",
        "It removed all weights above 1.0",
        "It lowered the number of input features from 20 to 10"
      ],
      "answer": 1,
      "explain": "Task 1 depended strongly on features 0..9 while Task 2 used features 10..19. Isotropic L2 penalized both halves equally, slowing Task 2 adaptation."
    },
    {
      "q": "In the 2D stability-plasticity sketch, what happens when lambda is increased from 1.0 to 10.0?",
      "options": [
        "Task 1 loss falls from 1.11 to 0.202, while Task 2 loss rises from 1.379 to 4.373",
        "Both Task 1 and Task 2 losses fall to zero",
        "Task 2 loss falls to zero",
        "Mean loss improves from 1.244 to 0.500"
      ],
      "answer": 0,
      "explain": "A stronger anchor increases stability (lower Task 1 loss) at the expense of plasticity (higher Task 2 loss), pushing mean loss up from 1.244 to 2.288."
    },
    {
      "q": "Why must continual learning benchmarks include both a naive sequential baseline and a joint training oracle?",
      "options": [
        "To measure tokenizer speed",
        "To eliminate the need for held-out test sets",
        "To confirm how much forgetting occurred and avoid rewarding methods that merely stop learning new tasks",
        "To guarantee zero memory usage during training"
      ],
      "answer": 2,
      "explain": "Trivially freezing weights gives zero forgetting but terrible plasticity; comparing against naive and joint bounds exposes both halves of the trade-off."
    },
    {
      "q": "What practical risk limits relying solely on large experience-replay buffers in production LLMs?",
      "options": [
        "Replay prevents models from using attention",
        "Replay makes gradient descent mathematically impossible",
        "Replay eliminates Task 1 accuracy permanently",
        "Privacy, licensing, and storage constraints can prevent retaining raw historical training data"
      ],
      "answer": 3,
      "explain": "Organizations often cannot keep or retrain on past user or licensed data indefinitely, which motivates regularization and parameter-isolation methods."
    }
  ]
}
```
