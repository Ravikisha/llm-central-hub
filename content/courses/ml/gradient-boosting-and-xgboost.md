---
title: "Gradient boosting and XGBoost"
summary: "Fit shallow trees in sequence so each new tree corrects the previous errors, then add leaf regularisation and second-order updates for XGBoost."
---

A single shallow decision tree misses subtle patterns because it only asks one or two questions. A random forest reduces variance by averaging many independent trees built in parallel. **Gradient boosting** takes a different approach: it builds trees one after another, so each new tree focuses directly on the mistakes left behind by the ensemble so far.

## Tune the learning rate and watch residuals shrink

Drag left and right in the sketch to change the learning rate $\eta$ from 0.05 to 1.0. The four blue points are the illustrative dataset from the worked example. The stepped line shows the ensemble prediction after three depth-1 tree updates. Notice how a tiny $\eta$ creeps toward the points slowly, while a huge $\eta$ can chase noise or overshoot.

```p5
// @title Effect of learning rate on 3 boosting rounds
// @height 340
// @caption Drag left and right to change the learning rate eta and watch the MSE after 3 rounds.
function sketch(p, size) {
  var eta = 0.5;
  var xs = [1, 2, 3, 4];
  var ys = [10, 12, 20, 22];

  function updateEta() {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      eta = p.constrain(p.map(p.mouseX, 30, p.width - 30, 0.05, 1.0), 0.05, 1.0);
    }
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = updateEta;
  p.mouseDragged = updateEta;

  function bestStump(res) {
    var splits = [1.5, 2.5, 3.5];
    var best = null;
    for (var i = 0; i < splits.length; i++) {
      var s = splits[i];
      var ls = 0, lc = 0, rs = 0, rc = 0, j;
      for (j = 0; j < xs.length; j++) {
        if (xs[j] <= s) { ls += res[j]; lc++; } else { rs += res[j]; rc++; }
      }
      var lv = ls / lc, rv = rs / rc, sse = 0;
      for (j = 0; j < xs.length; j++) {
        var diff = res[j] - (xs[j] <= s ? lv : rv);
        sse += diff * diff;
      }
      if (best === null || sse < best.sse) {
        best = { s: s, lv: lv, rv: rv, sse: sse };
      }
    }
    return best;
  }

  function evalModel(xVal, stumps, base) {
    var v = base;
    for (var k = 0; k < stumps.length; k++) {
      v += eta * (xVal <= stumps[k].s ? stumps[k].lv : stumps[k].rv);
    }
    return v;
  }

  p.draw = function () {
    p.background(250, 250, 251);
    var base = 16.0;
    var pred = [base, base, base, base];
    var stumps = [];
    for (var r = 0; r < 3; r++) {
      var res = [];
      for (var i = 0; i < ys.length; i++) res.push(ys[i] - pred[i]);
      var st = bestStump(res);
      stumps.push(st);
      for (i = 0; i < ys.length; i++) {
        pred[i] += eta * (xs[i] <= st.s ? st.lv : st.rv);
      }
    }
    var mse = 0;
    for (i = 0; i < ys.length; i++) mse += (ys[i] - pred[i]) * (ys[i] - pred[i]);
    mse /= ys.length;

    var L = 56, R = p.width - 28, T = 66, B = p.height - 48;
    function X(v) { return L + ((v - 0.5) / 4.0) * (R - L); }
    function Y(v) { return B - ((v - 8) / 16) * (B - T); }

    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    for (var g = 8; g <= 24; g += 4) p.line(L, Y(g), R, Y(g));
    p.stroke(20, 24, 31); p.line(L, B, R, B); p.line(L, T, L, B);

    // Baseline F0 = 16
    p.stroke(110, 118, 129); p.strokeWeight(1.5);
    p.line(L, Y(base), R, Y(base));

    // Boosted step function after 3 rounds
    p.stroke(255, 79, 31); p.strokeWeight(3);
    p.noFill(); p.beginShape();
    for (var xv = 0.5; xv <= 4.5; xv += 0.04) {
      p.vertex(X(xv), Y(evalModel(xv, stumps, base)));
    }
    p.endShape();

    // Residuals and data points
    for (i = 0; i < xs.length; i++) {
      p.stroke(14, 140, 122); p.strokeWeight(1.5);
      p.line(X(xs[i]), Y(ys[i]), X(xs[i]), Y(pred[i]));
      p.noStroke(); p.fill(36, 70, 216);
      p.circle(X(xs[i]), Y(ys[i]), 10);
    }

    p.noStroke(); p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("Learning rate eta = " + eta.toFixed(2) + "   |   MSE after 3 rounds: " + mse.toFixed(3), 16, 14);
    p.fill(110, 118, 129);
    p.text("Grey line: F0 = 16. Orange line: F3 prediction. Teal bars: remaining residuals.", 16, 34);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 8; g <= 24; g += 4) p.text(g, L - 8, Y(g));
    p.textAlign(p.CENTER, p.TOP);
    for (i = 0; i < xs.length; i++) p.text("x=" + xs[i], X(xs[i]), B + 8);
  };
}
```

## The idea

Start with a simple constant guess $F_0$, such as the average target value. Measure how far off each prediction is: those gaps are the **residuals**. Next, train a shallow tree (often just a single split, called a **stump**) to predict the residuals rather than the original targets. Add a shrunk fraction $\eta$ of that tree's output to your running prediction, recompute the residuals, and repeat.

The name **gradient** boosting comes from what a residual represents. For squared error loss, the residual $y_i - \hat{y}_i$ is exactly the negative gradient of the loss with respect to the prediction. For other losses, such as log loss in classification, you simply fit each tree to the negative gradient of that loss.

**XGBoost** (Extreme Gradient Boosting) makes two practical upgrades to this loop. First, it uses both first derivatives (gradients $g_i$) and second derivatives (hessians $h_i$) of the loss so every tree step takes a more accurate Newton-style jump. Second, it penalises tree complexity directly inside the split score by charging a penalty $\gamma$ per extra leaf and an L2 penalty $\lambda$ on leaf weights.

## The formulas

Additive boosting updates the ensemble prediction after $t$ rounds as:

$$
F_t(x) = F_{t-1}(x) + \eta \, h_t(x)
$$

Here $F_t(x)$ is the ensemble prediction after round $t$, $\eta$ is the learning rate (typically between 0.01 and 0.3), and $h_t(x)$ is the weak tree fitted at round $t$.

For a candidate leaf containing a set of examples $I$, XGBoost computes the optimal leaf weight $w^*$ and the split gain using summed gradients $G = \sum_{i \in I} g_i$ and summed hessians $H = \sum_{i \in I} h_i$:

$$
w^* = -\frac{G}{H + \lambda}, \qquad \text{Gain} = \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma
$$

Here $L$ and $R$ are the left and right child leaves, $\lambda \ge 0$ shrinks large leaf weights toward zero, and $\gamma \ge 0$ requires a split to earn at least $\gamma$ improvement before it is kept.

## Worked example

Consider four illustrative points: $x = [1, 2, 3, 4]$ with target values $y = [10, 12, 20, 22]$. Use learning rate $\eta = 0.5$ and depth-1 stumps.

- **Round 0 (baseline).** The mean of $y$ is $F_0 = 16.0$. The residuals are $r_1 = [-6.0, -4.0, 4.0, 6.0]$, giving MSE $= 26.000$.
- **Round 1.** Test the three midpoint splits on $r_1$: $x \le 1.5$ gives SSE $56.000$, $x \le 3.5$ gives SSE $56.000$, and $x \le 2.5$ gives left leaf $-5.000$ and right leaf $+5.000$ with SSE $4.000$. Update $F_1 = F_0 + 0.5 \cdot h_1 \to [13.5, 13.5, 18.5, 18.5]$. Remaining residuals are $[-3.5, -1.5, 1.5, 3.5]$ and MSE drops to $7.250$.
- **Round 2.** Again $x \le 2.5$ wins with leaves $(-2.500, +2.500)$ and SSE $4.000$. Now $F_2 = [12.25, 12.25, 19.75, 19.75]$ and MSE drops to $2.562$.
- **Round 3.** Now $x \le 2.5$ has SSE $4.000$, while $x \le 1.5$ and $x \le 3.5$ tie with SSE $3.500$. Choosing $x \le 1.5$ gives leaves $(-2.250, +0.750)$, updating $F_3 = [11.125, 12.625, 20.125, 20.125]$ and lowering MSE to $1.297$.

Now compare the **XGBoost round 1 update** on squared error $\frac{1}{2}(\hat{y} - y)^2$, where $g_i = F_0 - y_i = [6.0, 4.0, -4.0, -6.0]$ and $h_i = 1.0$ for every point. For the split $x \le 2.5$ with $\lambda = 1.0$ and $\gamma = 0.0$:

| leaf | examples | $G$ | $H$ | unregularised mean $-G/H$ | XGBoost $w^* = -G/(H+\lambda)$ |
| --- | --- | --- | --- | --- | --- |
| left | $x \in \{1, 2\}$ | 10.0 | 2.0 | -5.000 | -3.333 |
| right | $x \in \{3, 4\}$ | -10.0 | 2.0 | +5.000 | +3.333 |

The L2 penalty shrinks each leaf weight from $\pm 5.000$ to $\pm 3.333$. The split gain is $0.5 \cdot (100/3 + 100/3 - 0/5) = 33.333$.

## Code

This script runs the three boosting rounds and verifies the XGBoost regularised leaf weights and split gain.

```python
import numpy as np

x = np.array([1.0, 2.0, 3.0, 4.0])
y = np.array([10.0, 12.0, 20.0, 22.0])
eta = 0.5

def best_stump(x, residuals):
    splits = (x[:-1] + x[1:]) / 2.0
    best = None
    for s in splits:
        left, right = residuals[x <= s], residuals[x > s]
        lv, rv = left.mean(), right.mean()
        sse = np.sum((left - lv) ** 2) + np.sum((right - rv) ** 2)
        if best is None or sse < best[0]:
            best = (sse, s, lv, rv)
    return best

pred = np.full_like(y, y.mean())
print(f"round 0: F0={pred.tolist()}, MSE={np.mean((y - pred)**2):.3f}")

for r in range(1, 4):
    sse, split, lv, rv = best_stump(x, y - pred)
    pred = pred + eta * np.where(x <= split, lv, rv)
    print(f"round {r}: split<={split}, leaves=({lv:.3f}, {rv:.3f}), SSE={sse:.3f}, F={np.round(pred, 3).tolist()}, MSE={np.mean((y - pred)**2):.3f}")

# XGBoost round 1 (squared error loss 0.5*(y_hat - y)^2, lambda=1.0)
F0 = np.full_like(y, y.mean())
g = F0 - y
h = np.ones_like(y)
lam = 1.0
G_L, H_L = g[:2].sum(), h[:2].sum()
G_R, H_R = g[2:].sum(), h[2:].sum()
G_all, H_all = g.sum(), h.sum()
print(f"left  G={G_L:.1f}, H={H_L:.1f}, w*={-G_L / (H_L + lam):.3f}")
print(f"right G={G_R:.1f}, H={H_R:.1f}, w*={-G_R / (H_R + lam):.3f}")
gain = 0.5 * (G_L**2 / (H_L + lam) + G_R**2 / (H_R + lam) - G_all**2 / (H_all + lam))
print(f"split gain at x <= 2.5: {gain:.3f}")
```

## Where this shows up in LLMs

Even in an LLM-first product, gradient-boosted trees often handle structured metadata alongside text, such as ranking search candidates by combining LLM relevance scores with click history and freshness. The core boosting formulation comes from Friedman, "Greedy function approximation: A gradient boosting machine" (2001), and the regularised second-order version comes from Chen and Guestrin, "XGBoost: A scalable tree boosting system" (2016).

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "How does boosting differ from bagging (like a random forest)?",
      "options": [
        "Boosting fits trees sequentially to fix earlier errors, while bagging fits trees independently on bootstrap samples",
        "Boosting uses only one feature per dataset",
        "Bagging requires squared error loss, while boosting only works for classification",
        "Boosting trains deeper trees without any regularisation"
      ],
      "answer": 0,
      "explain": "Boosting builds trees one after another so each tree corrects the remaining residuals; bagging trains independent trees in parallel and averages them."
    },
    {
      "q": "In the worked example, why does the XGBoost left leaf weight equal -3.333 instead of -5.000?",
      "options": [
        "The learning rate eta shrinks the gradient inside the leaf",
        "The hessian H was set to zero",
        "The L2 penalty lambda = 1.0 is added to the denominator H + lambda, shrinking the weight toward zero",
        "Half of the training examples were dropped"
      ],
      "answer": 2,
      "explain": "With G = 10 and H = 2, the unregularised mean is -10/2 = -5. Adding lambda = 1 gives -10/(2 + 1) = -3.333."
    },
    {
      "q": "What happens to the residuals and MSE across rounds 0, 1, and 2 in the worked example with eta = 0.5?",
      "options": [
        "MSE stays constant at 26.000",
        "MSE drops from 26.000 to 7.250 and then to 2.562",
        "MSE increases because each tree adds error",
        "MSE drops straight to 0.000 in round 1"
      ],
      "answer": 1,
      "explain": "Shrinking each stump update by eta = 0.5 trims part of the residual at every step, reducing MSE smoothly from 26.000 to 7.250 to 2.562."
    },
    {
      "q": "What role does the XGBoost penalty gamma play in the split gain formula?",
      "options": [
        "It increases the size of every leaf weight",
        "It replaces the learning rate eta",
        "It forces every split to sit at the median feature value",
        "It sets a minimum improvement required before a node is allowed to split"
      ],
      "answer": 3,
      "explain": "Subtracting gamma from the gain prunes splits whose improvement is smaller than gamma, preventing unnecessary tree growth."
    }
  ]
}
```
