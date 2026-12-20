---
title: "Differential attention"
summary: "Differential attention splits queries and keys into two groups and subtracts one attention map from the other, cancelling background noise so relevant tokens stand out."
---

Standard softmax forces every attention weight to be positive and all weights in a row to sum to one. Even when a prompt is full of irrelevant text, small residual weights pile up across those distracting tokens and blur the answer. Differential attention borrows the trick behind noise-cancelling headphones: compute two attention maps and subtract one from the other so shared background noise cancels out.

Drag left and right in the sketch below to vary the subtraction coefficient $\lambda$. Notice how increasing $\lambda$ pushes the distracting noise weights down toward zero while the relevant `target` token stands out clearly.

```p5
// @title Noise cancellation with differential attention weights
// @height 340
// @caption Drag left and right to adjust lambda from 0.0 to 1.1 and watch the noise bars shrink.
function sketch(p, size) {
  var lam = 0.8;
  var tokens = ["target", "noise_1", "noise_2"];
  var A1 = [0.5017, 0.2491, 0.2491];
  var A2 = [0.1830, 0.4085, 0.4085];

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function updateLam() {
    lam = p.constrain(p.map(p.mouseX, 30, p.width - 30, 0.0, 1.1), 0.0, 1.1);
  }

  p.mousePressed = function () { updateLam(); };
  p.mouseDragged = function () { updateLam(); };

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 62, R = p.width - 28, T = 58, B = p.height - 54;
    var plotW = R - L;
    var plotH = B - T;
    var yMin = -0.3, yMax = 0.6;

    function Y(v) { return B - ((v - yMin) / (yMax - yMin)) * plotH; }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    var ticks = [-0.2, 0.0, 0.2, 0.4, 0.6];
    for (var g = 0; g < ticks.length; g++) {
      p.line(L, Y(ticks[g]), R, Y(ticks[g]));
    }

    p.stroke(20, 24, 31);
    p.line(L, Y(0), R, Y(0));
    p.line(L, T, L, B);

    p.noStroke();
    p.textSize(13);
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g < ticks.length; g++) {
      p.text(ticks[g].toFixed(1), L - 8, Y(ticks[g]));
    }

    var netSum = 0;
    var i;
    for (i = 0; i < tokens.length; i++) { netSum += A1[i] - lam * A2[i]; }

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("lambda = " + lam.toFixed(2) + "   |   weight sum = " + netSum.toFixed(2), L, 16);
    p.fill(110, 118, 129);
    p.text("Subtracting lambda * A2 cancels shared background weight", L, 34);

    var slotW = plotW / tokens.length;
    var barW = Math.min(54, slotW * 0.28);

    for (i = 0; i < tokens.length; i++) {
      var cx = L + slotW * (i + 0.5);
      var wStd = A1[i];
      var wDiff = A1[i] - lam * A2[i];

      var y0 = Y(0);
      p.fill(20, 24, 31, 30);
      p.rect(cx - barW - 4, Y(wStd), barW, y0 - Y(wStd));

      if (wDiff >= 0) {
        p.fill(i === 0 ? 255 : 36, i === 0 ? 79 : 70, i === 0 ? 31 : 216);
        p.rect(cx + 4, Y(wDiff), barW, y0 - Y(wDiff));
        p.fill(20, 24, 31);
        p.textAlign(p.CENTER, p.BOTTOM);
        p.text(wDiff.toFixed(3), cx + 4 + barW / 2, Y(wDiff) - 4);
      } else {
        p.fill(14, 140, 122);
        p.rect(cx + 4, y0, barW, Y(wDiff) - y0);
        p.fill(20, 24, 31);
        p.textAlign(p.CENTER, p.TOP);
        p.text(wDiff.toFixed(3), cx + 4 + barW / 2, Y(wDiff) + 4);
      }

      p.fill(110, 118, 129);
      p.textAlign(p.CENTER, p.TOP);
      p.text(tokens[i], cx, B + 8);
    }

    p.textAlign(p.LEFT, p.TOP);
    p.fill(110, 118, 129);
    p.text("Grey: standard A1   Orange/Blue: positive diff weight   Teal: negative", L, p.height - 22);
  };
}
```

## The idea

In standard attention, a single softmax score map carries both useful relevance and common-mode noise (for instance, boilerplate words or early tokens that catch leftover probability mass). Because every weight is forced to be non-negative, the model cannot easily subtract that noise away inside the attention layer itself.

Differential attention solves this by splitting each head's query and key vectors into two halves: $(Q_1, Q_2)$ and $(K_1, K_2)$, each of dimension $d$. The value matrix $V$ keeps the full head dimension $2d$, so total projection parameter count matches a standard attention head of query/key/value width $2d$.

Next, it runs two separate softmax attention maps over $V$ and subtracts a scaled copy of the second map from the first. Any pattern that shows up equally in both maps cancels out, leaving sharper positive weights on the true target and allowing small negative weights to suppress interference.

Because subtracting two rows that each sum to $1$ leaves a row summing to $1 - \lambda$, the output scale shrinks. In practice, differential attention normalizes each head's output separately (using RMSNorm or GroupNorm) and rescales by $(1 - \lambda_{\text{init}})$ so gradient magnitudes align with standard transformer layers.

## The formula

For input representation $X$ projected into $Q_1, Q_2, K_1, K_2$ (each width $d$) and $V$ (width $2d$):

$$
\operatorname{DiffAttn}(X) = \left( \operatorname{softmax}\!\left(\frac{Q_1 K_1^{\top}}{\sqrt{d}}\right) - \lambda \, \operatorname{softmax}\!\left(\frac{Q_2 K_2^{\top}}{\sqrt{d}}\right) \right) V
$$

Here $\lambda$ is a learnable scalar shared within each head group. To stabilize training across layers, the Differential Transformer paper reparameterizes $\lambda$ using two pairs of learned vectors:

$$
\lambda = \exp(\lambda_{q_1} \cdot \lambda_{k_1}) - \exp(\lambda_{q_2} \cdot \lambda_{k_2}) + \lambda_{\text{init}}
$$

Here $\lambda_{q_1}, \lambda_{k_1}, \lambda_{q_2}, \lambda_{k_2}$ are learned vectors, and $\lambda_{\text{init}}$ is a depth-dependent constant (smaller in early layers, larger in deeper layers) that sets the starting cancellation strength.

## The worked example

These numbers are illustrative, chosen to make the cancellation easy to trace. One query attends over three tokens: `target`, `noise_1`, and `noise_2`. The value vectors place signal in the first coordinate and noise in the second:

- `target`: `(10, 0)`
- `noise_1`: `(0, 4)`
- `noise_2`: `(0, 4)`

Suppose the first scaled score row is $s_1 = [1.5, 0.8, 0.8]$, the second scaled score row is $s_2 = [0.2, 1.0, 1.0]$, and $\lambda = 0.8$.

| Quantity | `target` | `noise_1` | `noise_2` | Sum |
|---|---|---|---|---|
| First map $A_1 = \operatorname{softmax}(s_1)$ | `0.502` | `0.249` | `0.249` | `1.000` |
| Second map $A_2 = \operatorname{softmax}(s_2)$ | `0.183` | `0.408` | `0.408` | `1.000` |
| Differential $W_{\text{diff}} = A_1 - 0.8 A_2$ | `0.355` | `-0.077` | `-0.077` | `0.200` |

Now multiply each weight row by $V$:

- **Standard attention ($A_1 V$):** `[5.017, 1.993]`. Signal-to-noise ratio is `5.017 / 1.993 = 2.517`.
- **Differential attention ($W_{\text{diff}} V$):** `[3.550, -0.620]`. Because `0.8 * 0.408` slightly exceeds `0.249`, the noise component drops below zero and shrinks sharply in magnitude. The signal-to-noise ratio climbs to `3.55 / 0.62 = 5.727` (more than double!).

Notice that the differential weights sum to `1 - 0.8 = 0.2`, which shrinks the raw output scale (`3.55` instead of `5.017`). Dividing by $1 - \lambda = 0.2$ illustrates why per-head normalization matters: rescaling restores magnitude to `[17.748, -3.099]` without changing the signal-to-noise ratio.

## Code

This script reproduces every weight, output vector, and ratio from the worked example.

```python
import numpy as np


def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


s1 = np.array([1.5, 0.8, 0.8])   # scaled Q1 K1^T
s2 = np.array([0.2, 1.0, 1.0])   # scaled Q2 K2^T
V = np.array([[10.0, 0.0], [0.0, 4.0], [0.0, 4.0]])
lam = 0.8

A1 = softmax(s1)
A2 = softmax(s2)
W_diff = A1 - lam * A2

out_std = A1 @ V
out_diff = W_diff @ V

print("A1 (softmax s1):", np.round(A1, 3).tolist())
print("A2 (softmax s2):", np.round(A2, 3).tolist())
print("W_diff (A1 - 0.8*A2):", np.round(W_diff, 3).tolist())
print("sum(W_diff):", round(float(W_diff.sum()), 3))
print("standard output (A1 @ V):", np.round(out_std, 3).tolist())
print("standard signal/noise ratio:", round(float(abs(out_std[0]) / abs(out_std[1])), 3))
print("diff output (W_diff @ V):", np.round(out_diff, 3).tolist())
print("diff signal/noise ratio:", round(float(abs(out_diff[0]) / abs(out_diff[1])), 3))

out_rescaled = out_diff / (1.0 - lam)
print("rescaled diff output (/(1-lam)):", np.round(out_rescaled, 3).tolist())
```

## Where this shows up in LLMs

This mechanism comes from *Differential Transformer* (Ye, Dong, Xia, Sun, Zhu, Huang, and Wei, 2024). By cancelling shared background attention, differential layers produce sparser weight patterns and reduce distraction in long-context retrieval, in-context learning, and grounded generation, where irrelevant passages can otherwise crowd out key facts.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the main intuition behind subtracting one softmax attention map from another?",
      "options": [
        "It forces every weight in the final row to stay strictly positive",
        "Shared background noise present in both maps cancels out, letting relevant tokens stand out",
        "It removes the need for a value matrix V",
        "It changes attention complexity from quadratic to constant"
      ],
      "answer": 1,
      "explain": "Like a differential amplifier, subtracting a second map removes common-mode noise while keeping differences sharp. Weights can become negative, V is still required, and complexity stays quadratic."
    },
    {
      "q": "In the worked example with lambda = 0.8, what is the sum of the differential attention weights W_diff?",
      "options": [
        "1.000",
        "0.800",
        "0.200",
        "0.000"
      ],
      "answer": 2,
      "explain": "Each softmax row sums to 1, so A1 - 0.8 * A2 sums to 1 - 0.8 = 0.200. That reduced mass is why differential attention normalizes each head's output afterward."
    },
    {
      "q": "How do the signal-to-noise ratios compare between standard attention (A1 V) and differential attention (W_diff V) in the worked example?",
      "options": [
        "Standard is 5.727 and differential is 2.517",
        "Both equal 2.517",
        "Standard is 2.517 and differential is 5.727",
        "Differential has zero signal"
      ],
      "answer": 2,
      "explain": "Standard output [5.017, 1.993] gives 2.517, while differential output [3.55, -0.62] shrinks noise magnitude sharply and raises the ratio to 5.727."
    },
    {
      "q": "Why does differential attention split Q and K into two halves of width d while keeping V at width 2d?",
      "options": [
        "So the total projection parameter count matches a standard attention head of width 2d",
        "Because V cannot be multiplied by negative numbers otherwise",
        "To eliminate the square root scaling factor",
        "So each head can predict two future tokens at once"
      ],
      "answer": 0,
      "explain": "Two halves of width d equal one matrix of width 2d, keeping projection size comparable to standard attention while still scaling dot products by sqrt(d)."
    }
  ]
}
```
