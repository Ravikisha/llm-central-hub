---
title: "Optimal transport and Wasserstein distance"
summary: "Wasserstein distance measures the minimum work to move probability mass from one distribution to another, staying meaningful even when their supports never overlap."
---

Imagine comparing two distributions that put all their mass on different points: one sits at position $1$ and the other sits at position $3$. KL divergence jumps to infinity because they do not overlap, and total variation distance gives the exact same score whether the second peak sits at position $3$ or position $100$. Optimal transport fixes both flaws by measuring how much mass has to move and how far it must travel.

Drag left and right in the sketch below to slide the orange target distribution $Q$ along the number line from position $2$ to position $5$. The blue bar marks the source distribution $P$, fixed at position $1$. The teal arrow shows the transport path. Notice how KL stays infinite once $Q$ leaves position $1$, while the 1-Wasserstein distance $W_1$ grows smoothly with distance.

```p5
// @title Sliding a distribution: W1 versus KL and TV
// @height 340
// @caption Drag left and right to move the orange target Q. Watch W1 grow linearly with distance while KL jumps to infinity and TV saturates at 1.
function sketch(p, size) {
  var qPos = 3.0;
  var pPos = 1.0;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { update(); };
  p.mouseDragged = function () { update(); };
  function update() {
    qPos = p.constrain(p.map(p.mouseX, 60, p.width - 60, 1.0, 5.0), 1.0, 5.0);
    if (Math.abs(qPos - pPos) < 0.08) qPos = pPos;
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 60, R = p.width - 60, base = p.height - 62, barH = p.height - 180;
    function X(pos) { return L + ((pos - 0.5) / 5.0) * (R - L); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var pos = 1; pos <= 5; pos++) {
      p.line(X(pos), base, X(pos), base - barH - 14);
    }
    p.stroke(20, 24, 31);
    p.line(L, base, R, base);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.CENTER, p.TOP);
    for (pos = 1; pos <= 5; pos++) { p.text(pos, X(pos), base + 10); }
    p.text("position on the number line", (L + R) / 2, base + 30);

    var w = 34;
    var px = X(pPos), qx = X(qPos);
    p.fill(36, 70, 216, 210);
    p.rect(px - w / 2 - (qPos === pPos ? 6 : 0), base - barH, w, barH);
    p.fill(255, 79, 31, 210);
    p.rect(qx - w / 2 + (qPos === pPos ? 6 : 0), base - barH, w, barH);

    if (qPos > pPos) {
      var ay = base - barH * 0.52;
      p.stroke(14, 140, 122);
      p.strokeWeight(3);
      p.line(px + w / 2 + 4, ay, qx - w / 2 - 4, ay);
      p.fill(14, 140, 122);
      p.noStroke();
      p.triangle(qx - w / 2 - 2, ay, qx - w / 2 - 14, ay - 7, qx - w / 2 - 14, ay + 7);
      p.textAlign(p.CENTER, p.BOTTOM);
      p.text("move mass 1.0 by " + (qPos - pPos).toFixed(2), (px + qx) / 2, ay - 10);
    }

    p.textAlign(p.CENTER, p.BOTTOM);
    p.fill(36, 70, 216);
    p.text("P", px - (qPos === pPos ? 6 : 0), base - barH - 6);
    p.fill(255, 79, 31);
    p.text("Q", qx + (qPos === pPos ? 6 : 0), base - barH - 6);

    var w1 = Math.abs(qPos - pPos);
    var overlap = qPos === pPos;
    var tv = overlap ? 0.0 : 1.0;
    var klText = overlap ? "0.000" : "infinity";
    p.textAlign(p.LEFT, p.TOP);
    p.fill(14, 140, 122);
    p.text("W1(P, Q) = " + w1.toFixed(2), L, 16);
    p.fill(20, 24, 31);
    p.text("Total variation = " + tv.toFixed(1) + "     KL(P || Q) = " + klText, L, 38);
  };
}
```

## The idea

Picture distribution $P$ as a pile of dirt distributed across positions on a map, and distribution $Q$ as a hole you want to fill with the exact same total amount of dirt. A **transport plan** $\gamma$ tells you how much dirt to shovel from each source position $i$ to each destination position $j$.

Moving a fraction $\gamma_{ij}$ of mass across a distance $|x_i - y_j|$ costs $\gamma_{ij} |x_i - y_j|$. Many different transport plans can reshape $P$ into $Q$. **Optimal transport** chooses the cheapest plan, and its minimum total cost is the **1-Wasserstein distance** (often called the earth mover's distance).

Unlike KL divergence, Wasserstein distance is symmetric, obeys the triangle inequality, and stays finite even when $P$ and $Q$ share zero overlapping points. Unlike total variation, it respects the geometry of the space: moving mass by $1$ unit costs far less than moving the same mass by $9$ units.

## The formulas

For discrete distributions $P$ on positions $x_i$ and $Q$ on positions $y_j$, the **1-Wasserstein distance** is:

$$
W_1(P, Q) = \min_{\gamma \in \Pi(P, Q)} \sum_{i, j} \gamma_{ij} \, |x_i - y_j|
$$

Here $\gamma_{ij} \ge 0$ is the amount of probability mass moved from $x_i$ to $y_j$, $|x_i - y_j|$ is the distance between those two positions, and $\Pi(P, Q)$ is the set of valid transport plans whose rows sum to $P$ ($\sum_j \gamma_{ij} = P_i$) and whose columns sum to $Q$ ($\sum_i \gamma_{ij} = Q_j$).

On a one-dimensional number line with sorted positions $x_1 < x_2 < \dots < x_m$, there is a remarkably simple closed form using cumulative distributions:

$$
W_1(P, Q) = \sum_{k=1}^{m-1} |F_P(x_k) - F_Q(x_k)| \, (x_{k+1} - x_k)
$$

Here $F_P(x_k) = \sum_{i \le k} P_i$ is the cumulative probability of $P$ up to $x_k$, $F_Q(x_k)$ is the same for $Q$, and $x_{k+1} - x_k$ is the gap between adjacent positions. Intuitively, $|F_P(x_k) - F_Q(x_k)|$ is the exact amount of mass that must cross the gap between $x_k$ and $x_{k+1}$.

## The worked example

Place mass on three positions $\{1, 2, 3\}$: let $P = (0.6, 0.4, 0.0)$ and $Q = (0.0, 0.2, 0.8)$.

First, compute the competing scores:
- **KL divergence $D_{\mathrm{KL}}(P \| Q)$.** At position $1$, $P(1) = 0.6$ while $Q(1) = 0$, so the divergence is **infinity**.
- **Total variation distance.** $\frac{1}{2}(|0.6 - 0| + |0.4 - 0.2| + |0 - 0.8|) = 0.8$.

Now build the optimal transport plan $\gamma$ (moving mass from left to right with no backtracking):

| From \ To | Pos $1$ ($Q=0.0$) | Pos $2$ ($Q=0.2$) | Pos $3$ ($Q=0.8$) | Cost contribution |
|---|---|---|---|---|
| Pos $1$ ($P=0.6$) | $0.0$ | $0.0$ | $0.6$ | $0.6 \times 2 = 1.2$ |
| Pos $2$ ($P=0.4$) | $0.0$ | $0.2$ | $0.2$ | $0.2 \times 0 + 0.2 \times 1 = 0.2$ |
| Pos $3$ ($P=0.0$) | $0.0$ | $0.0$ | $0.0$ | $0.0$ |

Total optimal cost: $W_1(P, Q) = 1.2 + 0.2 = 1.4$. Check this with the cumulative distribution formula: $F_P = (0.6, 1.0, 1.0)$ and $F_Q = (0.0, 0.2, 1.0)$. Both gaps have width $1$, so $|0.6 - 0.0| \times 1 + |1.0 - 0.2| \times 1 = 0.6 + 0.8 = 1.4$.

Now slide the right position from $3$ to $10$, leaving the probabilities unchanged on $\{1, 2, 10\}$. Total variation stays frozen at $0.8$ and KL stays infinite, but $W_1$ jumps to $|0.6 - 0.0| \times 1 + |1.0 - 0.2| \times 8 = 0.6 + 6.4 = 7.0$, faithfully reflecting the larger move.

## Code

This script verifies the transport plan constraints, compares KL, total variation, and $W_1$, and checks the shift from position $3$ to $10$.

```python
import numpy as np

positions = np.array([1.0, 2.0, 3.0])
P = np.array([0.6, 0.4, 0.0])
Q = np.array([0.0, 0.2, 0.8])

tv = 0.5 * np.sum(np.abs(P - Q))
if np.any((P > 0) & (Q == 0)):
    kl_str = "infinity"
else:
    mask = P > 0
    kl_str = str(round(float(np.sum(P[mask] * np.log(P[mask] / Q[mask]))), 3))

def wasserstein_1d(x, p, q):
    cdf_p = np.cumsum(p)
    cdf_q = np.cumsum(q)
    return float(np.sum(np.abs(cdf_p[:-1] - cdf_q[:-1]) * np.diff(x)))

gamma = np.array([
    [0.0, 0.0, 0.6],
    [0.0, 0.2, 0.2],
    [0.0, 0.0, 0.0],
])
cost_matrix = np.abs(positions[:, None] - positions[None, :])

print("Row sums match P:", np.allclose(gamma.sum(axis=1), P))
print("Col sums match Q:", np.allclose(gamma.sum(axis=0), Q))
print("KL(P || Q):", kl_str)
print("Total variation:", round(float(tv), 3))
print("W1 via CDF:", round(wasserstein_1d(positions, P, Q), 3))
print("Plan cost:", round(float(np.sum(gamma * cost_matrix)), 3))

positions_far = np.array([1.0, 2.0, 10.0])
print("After moving pos 3 -> 10:")
print("  Total variation:", round(float(0.5 * np.sum(np.abs(P - Q))), 3))
print("  W1 distance:", round(wasserstein_1d(positions_far, P, Q), 3))
```

## Where this shows up in LLMs

When comparing two embedding clouds, two token distributions, or a model's output against a reference text, words that are close in meaning should carry a smaller penalty than unrelated words. Optimal transport uses embedding distance as the ground cost, giving a geometry-aware similarity metric where KL divergence would either ignore closeness or blow up on non-overlapping vocabulary support. It also underpins Wasserstein objectives and flow matching methods across generative modeling, where smooth gradients are needed even when model and data distributions do not yet overlap.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What main weakness of KL divergence does the 1-Wasserstein distance solve?",
      "options": [
        "KL divergence cannot be evaluated on discrete distributions",
        "KL divergence is always negative",
        "KL divergence requires knowing the exact mean and variance",
        "KL divergence blows up to infinity when distributions do not overlap and ignores ground distance"
      ],
      "answer": 3,
      "explain": "Whenever P puts mass on an outcome where Q has probability zero, KL(P || Q) is infinite. Wasserstein distance stays finite and reflects how far apart the two supports sit."
    },
    {
      "q": "In the worked example with P = (0.6, 0.4, 0.0) and Q = (0.0, 0.2, 0.8) on {1, 2, 3}, what is W1(P, Q)?",
      "options": [
        "1.4",
        "0.8",
        "7.0",
        "2.0"
      ],
      "answer": 0,
      "explain": "Moving 0.6 units from 1 to 3 costs 1.2 and moving 0.2 units from 2 to 3 costs 0.2, summing to 1.4. The value 0.8 is the total variation distance, and 7.0 is W1 after moving position 3 to 10."
    },
    {
      "q": "What must hold for the rows and columns of a valid transport plan gamma between P and Q?",
      "options": [
        "Every entry must equal P_i times Q_j",
        "The diagonal entries must all be zero",
        "Rows sum to P and columns sum to Q, with all entries non-negative",
        "Each row must contain at most one non-zero entry"
      ],
      "answer": 2,
      "explain": "These marginal constraints ensure all source mass in P is moved out and all target mass in Q is received, with no dirt created or destroyed."
    },
    {
      "q": "If we move the right support point from position 3 to position 10 without changing the probabilities, how do total variation and W1 change?",
      "options": [
        "Both increase by a factor of 5",
        "Total variation stays 0.8, while W1 increases from 1.4 to 7.0",
        "Total variation increases, while W1 stays 1.4",
        "Both drop to zero"
      ],
      "answer": 1,
      "explain": "Total variation compares probabilities point by point without noticing distance, so it remains 0.8. W1 multiplies the 0.8 units of shifted mass by the wider gap, jumping to 7.0."
    }
  ]
}
```
