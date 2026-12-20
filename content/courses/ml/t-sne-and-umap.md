---
title: "t-SNE and UMAP"
summary: "Project high-dimensional embeddings into two dimensions by preserving local neighbourhoods, keeping clusters legible while avoiding distortion from distant points."
---

LLM embeddings live in hundreds or thousands of dimensions, far beyond anything you can scatter-plot directly. Linear projections like PCA preserve big global variances, which often squash distinct clusters on top of each other. **t-SNE** and **UMAP** are nonlinear layout methods designed to keep close neighbours close when flattening data to two dimensions for visual exploration.

## Compare the Gaussian and Student-t tails

Drag left and right to slide the orange test distance $d$, and click the buttons or press **1**, **2**, or **3** to change the Gaussian spread $\sigma$. t-SNE measures similarity in high dimensions with a **Gaussian** curve (cobalt) and in two dimensions with a heavier-tailed **Student-t** curve (teal). At moderate distances, the Student-t curve sits higher than the Gaussian, giving moderately distant points extra room in 2D without crushing true neighbours together.

```p5
// @title Gaussian vs Student-t similarity curves
// @height 340
// @caption Drag left and right to inspect a distance d. Press 1, 2 or 3 to set sigma (0.5, 1.0, 2.0).
function sketch(p, size) {
  var dTest = 2.0;
  var sigma = 1.0;

  function setDist() {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      dTest = p.constrain(p.map(p.mouseX, 56, p.width - 28, 0, 4.5), 0, 4.5);
    }
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = setDist;
  p.mouseDragged = setDist;
  p.keyPressed = function () {
    if (p.key === "1") sigma = 0.5;
    if (p.key === "2") sigma = 1.0;
    if (p.key === "3") sigma = 2.0;
  };

  function gVal(d) { return Math.exp(-(d * d) / (2 * sigma * sigma)); }
  function tVal(d) { return 1 / (1 + d * d); }

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 28, T = 66, B = p.height - 46;
    function X(d) { return L + (d / 4.5) * (R - L); }
    function Y(v) { return B - v * (B - T); }

    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) p.line(L, Y(g * 0.25), R, Y(g * 0.25));
    p.stroke(20, 24, 31); p.line(L, B, R, B); p.line(L, T, L, B);

    // Gaussian curve
    p.noFill(); p.stroke(36, 70, 216); p.strokeWeight(2.5);
    p.beginShape();
    for (var d = 0; d <= 4.5; d += 0.05) p.vertex(X(d), Y(gVal(d)));
    p.endShape();

    // Student-t curve
    p.stroke(14, 140, 122); p.strokeWeight(2.5);
    p.beginShape();
    for (d = 0; d <= 4.5; d += 0.05) p.vertex(X(d), Y(tVal(d)));
    p.endShape();

    // Probe line
    var gv = gVal(dTest), tv = tVal(dTest);
    p.stroke(255, 79, 31); p.strokeWeight(1.5);
    p.line(X(dTest), B, X(dTest), T);
    p.noStroke();
    p.fill(36, 70, 216); p.circle(X(dTest), Y(gv), 9);
    p.fill(14, 140, 122); p.circle(X(dTest), Y(tv), 9);

    p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("d = " + dTest.toFixed(2) + "   |   sigma = " + sigma.toFixed(1) + "   (press 1, 2 or 3)", 16, 14);
    p.fill(36, 70, 216);
    p.text("Gaussian exp(-d^2/2sigma^2): " + gv.toFixed(3), 16, 34);
    p.fill(14, 140, 122);
    p.text("Student-t 1/(1+d^2): " + tv.toFixed(3), 260, 34);

    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 4; g++) p.text((g * 0.25).toFixed(2), L - 8, Y(g * 0.25));
    p.textAlign(p.CENTER, p.TOP);
    for (var tick = 0; tick <= 4; tick++) p.text(tick, X(tick), B + 8);
    p.text("distance d", (L + R) / 2, B + 26);
  };
}
```

## The idea

In high dimensions there is a vast amount of space around every point, so a point can have many moderately distant neighbours all at roughly the same radius. In two dimensions that space shrinks dramatically. If you try to preserve high-dimensional Gaussian similarities directly, moderately distant points get pulled inward and crush the cluster centres together. That is the **crowding problem**.

**t-SNE** fixes this by changing the ruler between high and low dimensions. It converts high-dimensional distances into Gaussian probabilities $p_{ij}$, adjusting each point's spread $\sigma_i$ so the effective neighbour count matches a user knob called **perplexity**. In 2D, it uses a Student-t distribution (with one degree of freedom) to compute probabilities $q_{ij}$. Then it moves the 2D points to minimise the mismatch between $P$ and $Q$.

**UMAP** starts from a fuzzy neighbour graph rather than a globally normalised probability table. For each point it measures distances relative to the closest neighbour, connects nearby points with edge weights, and optimises a **binary cross-entropy** loss that pulls connected neighbours together and pushes unconnected pairs apart. Because it avoids normalising over every pair of points globally, UMAP usually runs faster on large embedding sets and often preserves slightly more global cluster layout, though neither method guarantees true distances between far-apart clusters.

## The formulas

In t-SNE, the conditional similarity from point $i$ to point $j$ and the symmetrised joint probability are:

$$
p_{j \mid i} = \frac{\exp\!\left(-\lVert x_i - x_j \rVert^2 / 2\sigma_i^2\right)}{\sum_{k \neq i} \exp\!\left(-\lVert x_i - x_k \rVert^2 / 2\sigma_i^2\right)}, \qquad p_{ij} = \frac{p_{j \mid i} + p_{i \mid j}}{2n}
$$

Here $x_i$ is point $i$ in the original space, $\sigma_i$ is the local Gaussian width for point $i$, and $n$ is the total number of points. In the 2D map with coordinates $y_i$, t-SNE computes $q_{ij}$ and minimises the **Kullback-Leibler (KL) divergence**:

$$
q_{ij} = \frac{\left(1 + \lVert y_i - y_j \rVert^2\right)^{-1}}{\sum_{k \neq l}\left(1 + \lVert y_k - y_l \rVert^2\right)^{-1}}, \qquad \mathrm{KL}(P \Vert Q) = \sum_{i \neq j} p_{ij} \ln \frac{p_{ij}}{q_{ij}}
$$

Because $p_{ij}$ multiplies the log ratio, putting true neighbours ($p_{ij}$ large) far apart ($q_{ij}$ small) incurs a huge penalty, whereas spreading distant points apart costs very little. That asymmetry is why t-SNE preserves local clusters so cleanly, and why cluster sizes and inter-cluster gaps in the plot should be read cautiously.

## Worked example

Place three illustrative points along a line: $A = (0, 0)$, $B = (1, 0)$, and $C = (3, 0)$. Their squared distances are $d^2(A, B) = 1$, $d^2(B, C) = 4$, and $d^2(A, C) = 9$. For transparent hand arithmetic, fix $\sigma = 1.0$ for all three points (real t-SNE tunes $\sigma_i$ per point to match a target perplexity).

1. **Conditional probabilities $p_{j \mid i}$.** From $A$, the weights are $e^{-1/2} = 0.6065$ for $B$ and $e^{-9/2} = 0.0111$ for $C$, which normalise to $p_{B \mid A} = 0.982$ and $p_{C \mid A} = 0.018$. Repeating for $B$ and $C$ gives $p_{A \mid B} = 0.818$, $p_{C \mid B} = 0.182$, $p_{A \mid C} = 0.076$, and $p_{B \mid C} = 0.924$.
2. **Symmetrised $P$.** With $n = 3$, dividing by $2n = 6$ gives $p_{AB} = (0.982 + 0.818)/6 = 0.2999$, $p_{BC} = 0.1844$, and $p_{AC} = 0.0156$ (and the symmetric entries double up to sum to 1.0).
3. **Compare three candidate layouts for $C$.** Keep $A$ at $(0, 0)$ and $B$ at $(1, 0)$, and move $C$ to compare the Student-t probabilities $Q$ and $\mathrm{KL}(P \Vert Q)$:

| candidate position of $C$ | $Q_{AB}$ | $Q_{AC}$ | $Q_{BC}$ | $\mathrm{KL}(P \Vert Q)$ |
| --- | --- | --- | --- | --- |
| crowded at (2, 0) | 0.2083 | 0.0833 | 0.2083 | 0.1213 |
| exact at (3, 0) | 0.3125 | 0.0625 | 0.1250 | 0.0755 |
| spread at (4, 0) | 0.3795 | 0.0446 | 0.0759 | 0.1536 |

The exact layout at $(3, 0)$ scores the lowest KL divergence ($0.0755$). Crowding $C$ to $(2, 0)$ pulls $Q_{AB}$ down from $0.3125$ to $0.2083$, raising the penalty to $0.1213$. Pushing $C$ too far to $(4, 0)$ makes $Q_{BC}$ too small relative to $P_{BC}$, raising the penalty to $0.1536$.

## Code

This Python block reproduces the conditional table, symmetrised matrix $P$, and all three KL divergence scores.

```python
import numpy as np

labels = ["A", "B", "C"]
X = np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
n = len(X)

def sq_dists(pts):
    diff = pts[:, None, :] - pts[None, :, :]
    return np.sum(diff ** 2, axis=-1)

d2_hi = sq_dists(X)
sigma = 1.0
P_cond = np.zeros((n, n))
for i in range(n):
    w = np.exp(-d2_hi[i] / (2 * sigma**2))
    w[i] = 0.0
    P_cond[i] = w / w.sum()

print("conditional p_{j|i}:")
for i in range(n):
    print(f"  {labels[i]}:", np.round(P_cond[i], 3).tolist())

P = (P_cond + P_cond.T) / (2 * n)
print("symmetrised P_AB, P_AC, P_BC:", round(P[0, 1], 4), round(P[0, 2], 4), round(P[1, 2], 4))

for name, cx in [("crowded (2,0)", 2.0), ("exact (3,0)", 3.0), ("spread (4,0)", 4.0)]:
    Y = np.array([[0.0, 0.0], [1.0, 0.0], [cx, 0.0]])
    raw = 1.0 / (1.0 + sq_dists(Y))
    np.fill_diagonal(raw, 0.0)
    Q = raw / raw.sum()
    mask = ~np.eye(n, dtype=bool)
    kl = float(np.sum(P[mask] * np.log(P[mask] / Q[mask])))
    print(f"{name}: Q=({Q[0,1]:.4f}, {Q[0,2]:.4f}, {Q[1,2]:.4f}), KL={kl:.4f}")
```

## Where this shows up in LLMs

Engineers use t-SNE and UMAP to inspect embedding spaces during retrieval debugging, clustering evaluation, and safety auditing: plotting thousands of prompts or document chunks quickly reveals duplicate clusters, off-topic outliers, or missing coverage. Because both methods distort global distances and cluster widths, never use a 2D plot alone to measure semantic similarity or train a downstream model; always measure in the original embedding space. Key references are van der Maaten and Hinton, "Visualizing data using t-SNE" (2008), and McInnes, Healy and Melville, "UMAP: Uniform manifold approximation and projection for dimension reduction" (2018).

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does t-SNE use a Student-t distribution instead of a Gaussian in the 2D output map?",
      "options": [
        "Its heavier tail gives moderately distant points more room so they do not crush close neighbours together",
        "It guarantees identical global distances between every pair of clusters",
        "It runs in linear time without computing distances",
        "It removes the need to pick perplexity"
      ],
      "answer": 0,
      "explain": "A Student-t curve falls off more slowly than a Gaussian at moderate distances, relieving the crowding problem when compressing high-dimensional space into two dimensions."
    },
    {
      "q": "In the worked example, why did the crowded layout C = (2, 0) raise KL(P || Q) compared with C = (3, 0)?",
      "options": [
        "P_AB increased when C moved",
        "Q_AB shrank from 0.3125 to 0.2083 while P_AB stayed large at 0.2999",
        "Student-t similarities cannot be computed at distance 1",
        "KL divergence always equals zero when points are equally spaced"
      ],
      "answer": 1,
      "explain": "Moving C closer to B steals probability mass in Q away from the close pair (A, B). Because P_AB is large, reducing Q_AB triggers a bigger KL penalty."
    },
    {
      "q": "Which statement is a safe way to read a t-SNE or UMAP scatter plot of LLM embeddings?",
      "options": [
        "The gap between two far-apart islands accurately measures cosine distance",
        "A visually wider cluster always has larger true variance in the original space",
        "Local tight neighbourhoods suggest similar items, while global gaps and cluster widths can be distorted",
        "Running the algorithm twice with different seeds always gives the exact same rotated coordinates"
      ],
      "answer": 2,
      "explain": "Both methods prioritise local neighbourhood structure and rescale regions differently, so global distances and relative cluster sizes should be checked in the original space."
    },
    {
      "q": "What loss function does UMAP optimise instead of t-SNE's globally normalised KL divergence?",
      "options": [
        "Mean squared error on raw coordinates",
        "Gini impurity over cluster labels",
        "Hinge loss between support vectors",
        "Binary cross-entropy on a fuzzy local neighbour graph"
      ],
      "answer": 3,
      "explain": "UMAP builds a fuzzy local graph and optimises binary cross-entropy to pull connected edges together and push unconnected pairs apart."
    }
  ]
}
```
