---
title: "Calibration and uncertainty"
summary: "A model is calibrated when its stated probabilities match real hit rates, which reliability diagrams, Brier score, ECE, and temperature scaling measure and fix."
---

A classifier that predicts "90% likely" should be right about nine times out of ten across predictions with that confidence. High accuracy does not guarantee that. Modern neural networks often get the label right while outputting probabilities clustered near 0 or 1, making them badly overconfident when they are wrong. Calibration measures how trustworthy a model's probabilities are and fixes them without changing its class rankings.

Drag left and right in the sketch below to vary the temperature $T$ from 0.5 to 3.0. The blue line is a reliability diagram for the ten illustrative validation examples from the worked example, grouped into three probability bins. Watch how raising $T$ pulls the overconfident curve closer to the dashed diagonal where predicted probability equals observed hit rate.

```p5
// @title Reliability diagram under temperature scaling
// @height 340
// @caption Drag left and right to change temperature T and compare the bins to the diagonal.
function sketch(p, size) {
  var T = 1.0;
  var logits = [-3.0, -2.0, -0.5, 0.2, 0.8, 1.5, 2.2, 2.6, 3.0, 3.5];
  var labels = [0, 0, 1, 0, 1, 0, 1, 0, 1, 1];
  var edges = [0.0, 0.5, 0.8, 1.01];
  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }
  function compute(temp) {
    var probs = [], brier = 0, i, b;
    for (i = 0; i < logits.length; i++) {
      var pr = sigmoid(logits[i] / temp);
      probs.push(pr);
      brier += (pr - labels[i]) * (pr - labels[i]);
    }
    brier /= logits.length;
    var pts = [], ece = 0;
    for (b = 0; b < edges.length - 1; b++) {
      var sumP = 0, sumY = 0, cnt = 0;
      for (i = 0; i < probs.length; i++) {
        if (probs[i] >= edges[b] && probs[i] < edges[b + 1]) {
          sumP += probs[i];
          sumY += labels[i];
          cnt++;
        }
      }
      if (cnt > 0) {
        var conf = sumP / cnt;
        var acc = sumY / cnt;
        ece += (cnt / logits.length) * Math.abs(acc - conf);
        pts.push({ conf: conf, acc: acc, cnt: cnt });
      }
    }
    return { pts: pts, brier: brier, ece: ece };
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    T = p.constrain(p.map(p.mouseX, 50, p.width - 30, 0.5, 3.0), 0.5, 3.0);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 62, R = p.width - 36, Ttop = 38, B = p.height - 48;
    function X(v) { return L + v * (R - L); }
    function Y(v) { return B - v * (B - Ttop); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 1.001; g += 0.25) {
      p.line(L, Y(g), R, Y(g));
      p.line(X(g), Ttop, X(g), B);
    }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, Ttop, L, B);

    // Perfect calibration diagonal
    p.stroke(110, 118, 129);
    p.strokeWeight(1.5);
    p.drawingContext.setLineDash([6, 5]);
    p.line(X(0), Y(0), X(1), Y(1));
    p.drawingContext.setLineDash([]);

    var res = compute(T);
    var pts = res.pts;
    var i;

    // Gap bars from diagonal
    p.stroke(255, 79, 31);
    p.strokeWeight(2);
    for (i = 0; i < pts.length; i++) {
      p.line(X(pts[i].conf), Y(pts[i].conf), X(pts[i].conf), Y(pts[i].acc));
    }

    // Reliability line
    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    for (i = 0; i < pts.length - 1; i++) {
      p.line(X(pts[i].conf), Y(pts[i].acc), X(pts[i + 1].conf), Y(pts[i + 1].acc));
    }

    // Points sized by bin count
    p.noStroke();
    for (i = 0; i < pts.length; i++) {
      p.fill(36, 70, 216);
      p.circle(X(pts[i].conf), Y(pts[i].acc), 8 + pts[i].cnt * 2);
      p.fill(20, 24, 31);
      p.textSize(13);
      p.textAlign(p.CENTER, p.BOTTOM);
      p.text("n=" + pts[i].cnt, X(pts[i].conf), Y(pts[i].acc) - 10);
    }

    // Axes ticks
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 1.001; g += 0.25) { p.text(g.toFixed(2), L - 8, Y(g)); }
    p.textAlign(p.CENTER, p.TOP);
    for (g = 0; g <= 1.001; g += 0.25) { p.text(g.toFixed(2), X(g), B + 6); }
    p.text("mean predicted probability", (L + R) / 2, B + 26);

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("T = " + T.toFixed(2) + "   Brier = " + res.brier.toFixed(4) + "   ECE = " + res.ece.toFixed(4), L + 4, 12);
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("Accuracy = 0.600 (unchanged)", R, 12);
  };
}
```

## The idea

Good decision-making needs more than the top predicted label. When a medical model says 0.92 instead of 0.55, you treat the two cases differently, and you can only do that safely if those numbers mean what they say.

It helps to separate two kinds of uncertainty:

- **Aleatoric uncertainty** comes from noise inside the problem itself, like a blurry photo or a genuinely ambiguous sentence. More training data will not remove it.
- **Epistemic uncertainty** comes from ignorance, such as a rare input that looks unlike anything in the training set. Collecting more relevant data can reduce it.

To check calibration, draw a **reliability diagram**: group predictions into probability bins, plot the bin's average predicted probability on the horizontal axis, and plot its actual positive rate on the vertical axis. A perfectly calibrated model sits on the diagonal $y = x$. Points below the diagonal mean the model is overconfident; points above it mean it is underconfident.

Chuan Guo, Geoff Pleiss, Yu Sun, and Kilian Q. Weinberger (*On Calibration of Modern Neural Networks*, 2017) showed that modern deep networks are often poorly calibrated compared with older shallow models, and that a single-parameter post-processing step called **temperature scaling** fixes much of the gap on a held-out validation set. Dividing every logit by a temperature $T > 1$ softens extreme probabilities toward 0.5 (or uniform across classes), while $T < 1$ sharpens them. Because dividing by a positive constant preserves which logit is largest, accuracy does not change.

## The formulas

Three numbers summarise calibration quality. First, the **Brier score** measures mean squared error between predicted probability $p_i$ and binary outcome $y_i \in \{0, 1\}$ (lower is better):

$$
\text{BS} = \frac{1}{N} \sum_{i=1}^{N} (p_i - y_i)^2
$$

Second, **Expected Calibration Error (ECE)** takes the weighted average gap between observed accuracy and average predicted probability across bins $S_b$:

$$
\text{ECE} = \sum_{b=1}^{B} \frac{|S_b|}{N} \, \bigl|\text{acc}(S_b) - \text{conf}(S_b)\bigr|
$$

Here $N$ is the total number of examples, $B$ is the number of bins, $|S_b|$ is how many examples fall in bin $b$, $\text{acc}(S_b)$ is their fraction of positive labels, and $\text{conf}(S_b)$ is their average predicted probability.

Third, **temperature scaling** divides raw logits $z_i$ by a positive scalar $T$ before the sigmoid (or before softmax in multi-class classification):

$$
\tilde{p}_i = \sigma\!\left(\frac{z_i}{T}\right) = \frac{1}{1 + e^{-z_i / T}}
$$

In practice, $T$ is chosen by minimising negative log-likelihood (NLL) on a validation split, not by chasing ECE alone, because ECE depends on how you pick bin edges.

## The worked example

Consider ten illustrative binary validation examples with raw logits $z$ and true labels $y$:

- Logits: $[-3.0, -2.0, -0.5, 0.2, 0.8, 1.5, 2.2, 2.6, 3.0, 3.5]$
- Labels: $[0, 0, 1, 0, 1, 0, 1, 0, 1, 1]$

Thresholding at $p \ge 0.5$ gives accuracy `0.6` (6 right out of 10). Group the probabilities into three bins: $[0.0, 0.5)$, $[0.5, 0.8)$, and $[0.8, 1.0]$.

| Temperature $T$ | Bin | Count | Mean prob | Observed rate | Gap |
|---|---|---|---|---|---|
| 1.0 (raw) | `[0.0, 0.5)` | 3 | 0.181 | 0.333 | 0.152 |
| 1.0 (raw) | `[0.5, 0.8)` | 2 | 0.620 | 0.500 | 0.120 |
| 1.0 (raw) | `[0.8, 1.0]` | 5 | 0.914 | 0.600 | 0.314 |
| 2.5 (scaled) | `[0.0, 0.5)` | 3 | 0.331 | 0.333 | 0.003 |
| 2.5 (scaled) | `[0.5, 0.8)` | 6 | 0.660 | 0.500 | 0.160 |
| 2.5 (scaled) | `[0.8, 1.0]` | 1 | 0.802 | 1.000 | 0.198 |

At $T = 1.0$, half the dataset sits in `[0.8, 1.0]` with an average probability of `0.914`, yet only `0.600` of them are positive. That large gap (`0.314` on 5 of 10 points) drives ECE up to `0.2268`.

At $T = 2.5$, probabilities pull away from the edges: Brier score drops from `0.235` to `0.2041`, NLL drops from `0.6875` to `0.5923`, and ECE drops from `0.2268` to `0.1165`. Accuracy stays `0.6` across every tested temperature. At $T = 3.0$, ECE falls further to `0.0645`, yet Brier score ticks up to `0.2053` and NLL rises to `0.5972`, showing why fitting $T$ with NLL avoids over-flattening the probabilities just to please a coarse bin layout.

## Try it in Python

This script reproduces the bin table and all metrics across six values of $T$.

```python
import numpy as np

logits = np.array([-3.0, -2.0, -0.5, 0.2, 0.8, 1.5, 2.2, 2.6, 3.0, 3.5])
labels = np.array([0, 0, 1, 0, 1, 0, 1, 0, 1, 1], dtype=float)

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def evaluate(probs, y, edges=(0.0, 0.5, 0.8, 1.01)):
    brier = float(np.mean((probs - y) ** 2))
    nll = float(-np.mean(y * np.log(probs) + (1.0 - y) * np.log(1.0 - probs)))
    acc_all = float(np.mean((probs >= 0.5) == y))
    ece = 0.0
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs >= lo) & (probs < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        conf = float(probs[mask].mean())
        acc = float(y[mask].mean())
        gap = abs(acc - conf)
        ece += (cnt / len(y)) * gap
        bins.append((f"[{lo},{min(hi, 1.0)}]", cnt, round(conf, 3), round(acc, 3), round(gap, 3)))
    return brier, nll, ece, acc_all, bins

for T in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
    probs = sigmoid(logits / T)
    brier, nll, ece, acc_all, bins = evaluate(probs, labels)
    print(f"T={T}: brier={round(brier, 4)}, nll={round(nll, 4)}, ece={round(ece, 4)}, acc={round(acc_all, 3)}")
    if T in (1.0, 2.5):
        for b in bins:
            print("  bin:", b)
```

## Where this shows up in LLMs

Raw probabilities and verbalised confidence statements from instruction-tuned LLMs are frequently miscalibrated: a model can state high certainty on a hallucinated fact, especially after post-training sharpens its token distributions. Calibration matters whenever downstream software decides whether to answer or abstain, routes hard prompts to a larger model, or applies a confidence threshold to a safety classifier. Temperature scaling uses the exact same $z / T$ formula that decoding uses at inference time to flatten or sharpen sampling probabilities.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A binary classifier outputs 0.80 on 100 examples, and 55 of those examples are actually positive. What does that say?",
      "options": [
        "The model is perfectly calibrated",
        "The model is underconfident",
        "The model's accuracy is 0.80",
        "The model is overconfident"
      ],
      "answer": 3,
      "explain": "An observed hit rate of 0.55 is well below the stated probability of 0.80, so the point sits below the y = x diagonal in a reliability diagram. That is overconfidence."
    },
    {
      "q": "Why does temperature scaling leave a classifier's accuracy unchanged?",
      "options": [
        "It adds a constant to every label",
        "Dividing all logits by a positive T preserves their ordering",
        "It only modifies examples that are already right",
        "It sets every predicted probability to 0.5"
      ],
      "answer": 1,
      "explain": "Because T > 0 is a strictly increasing transformation on logits, positive logits stay positive and negative logits stay negative (and the largest multi-class logit stays largest). Accuracy stays 0.6 in the worked example."
    },
    {
      "q": "In the worked example, why is T = 2.5 preferred over T = 3.0 even though T = 3.0 has a lower ECE?",
      "options": [
        "T = 3.0 lowers classification accuracy below 0.5",
        "T = 3.0 makes all bins empty",
        "Both NLL and Brier score are better at T = 2.5, while ECE is sensitive to coarse bin edges",
        "Temperature cannot exceed 2.5 in logistic models"
      ],
      "answer": 2,
      "explain": "At T = 2.5, NLL is 0.5923 and Brier is 0.2041; at T = 3.0 they rise to 0.5972 and 0.2053. Proper scoring rules like NLL avoid over-flattening probabilities to fit arbitrary bins."
    },
    {
      "q": "Which type of uncertainty comes from inherent noise in the data that more training examples cannot eliminate?",
      "options": [
        "Aleatoric uncertainty",
        "Epistemic uncertainty",
        "Temperature uncertainty",
        "Binning error"
      ],
      "answer": 0,
      "explain": "Aleatoric uncertainty reflects irreducible ambiguity in the observations themselves. Epistemic uncertainty comes from lack of data and can shrink as more relevant examples are collected."
    }
  ]
}
```
