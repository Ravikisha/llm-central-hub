---
title: "K-means clustering"
summary: "Group unlabelled points by repeatedly assigning each point to its nearest centre and moving each centre to the average of its points."
---

Suppose you have ten thousand customer records and no labels. Nobody has tagged them as "bargain hunters" or "big spenders". You still suspect there are a few natural groups. **Clustering** finds those groups without being told what they are. **K-means** is the simplest clustering method, and you can understand all of it in one loop.

## Watch the groups form

The dark points are data. Click the sketch to add points. Press **s** to step the algorithm: the first press assigns each point to its nearest centre (the coloured rings), and the next press moves each centre to the middle of the points assigned to it. Keep pressing **s** and watch the colours settle. Press **r** to try different starting centres, and **1**, **2** or **3** to change $k$, the number of groups.

```p5
// @title Add points, then step k-means
// @height 360
// @caption Click to add points. Press s to step (assign, then update). Press r to re-seed the centres, and 1, 2 or 3 to change k.
function sketch(p, size) {
  var pts = [[0.2,0.2],[0.3,0.2],[0.2,0.35],[0.7,0.6],[0.8,0.7],[0.7,0.7]];
  var cents = [], labels = [], k = 2, phase = 0;
  var cols = [[36,70,216],[14,140,122],[255,79,31]];
  function seed() {
    cents = [];
    for (var i = 0; i < k; i++) cents.push([p.random(0.1, 0.9), p.random(0.1, 0.9)]);
    labels = []; phase = 0;
  }
  function px(u) { return u[0] * p.width; }
  function py(u) { return (1 - u[1]) * p.height; }
  function d2(a, b) { return (a[0]-b[0])*(a[0]-b[0]) + (a[1]-b[1])*(a[1]-b[1]); }
  function nearest(q) {
    var best = 0;
    for (var j = 1; j < cents.length; j++) if (d2(q, cents[j]) < d2(q, cents[best])) best = j;
    return best;
  }
  function objective() {
    if (labels.length !== pts.length) return null;
    var s = 0;
    for (var i = 0; i < pts.length; i++) s += d2(pts[i], cents[labels[i]]);
    return s;
  }
  function step() {
    if (phase === 0) {
      labels = pts.map(nearest);
      phase = 1;
    } else {
      for (var j = 0; j < cents.length; j++) {
        var sx = 0, sy = 0, n = 0;
        for (var i = 0; i < pts.length; i++) {
          if (labels[i] === j) { sx += pts[i][0]; sy += pts[i][1]; n++; }
        }
        if (n > 0) cents[j] = [sx / n, sy / n];
      }
      phase = 0;
    }
  }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); seed(); };
  p.mousePressed = function () {
    if (p.mouseX < 0 || p.mouseY < 0 || p.mouseX > p.width || p.mouseY > p.height) return;
    pts.push([p.mouseX / p.width, 1 - p.mouseY / p.height]);
    labels = []; phase = 0;
  };
  p.keyPressed = function () {
    if (p.key === "s" || p.key === "S") step();
    if (p.key === "r" || p.key === "R") seed();
    if (p.key === "1" || p.key === "2" || p.key === "3") { k = Number(p.key); seed(); }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var assigned = labels.length === pts.length, i, j;
    if (assigned && phase === 1) {
      p.stroke(20, 24, 31, 40); p.strokeWeight(1);
      for (i = 0; i < pts.length; i++) {
        var c = cents[labels[i]];
        p.line(px(pts[i]), py(pts[i]), px(c), py(c));
      }
    }
    p.noStroke();
    for (i = 0; i < pts.length; i++) {
      var col = assigned ? cols[labels[i]] : [20, 24, 31];
      p.fill(col[0], col[1], col[2]);
      p.circle(px(pts[i]), py(pts[i]), 10);
    }
    for (j = 0; j < cents.length; j++) {
      p.stroke(cols[j][0], cols[j][1], cols[j][2]); p.strokeWeight(3); p.noFill();
      p.circle(px(cents[j]), py(cents[j]), 24);
    }
    p.noStroke(); p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    var obj = objective();
    p.text("Objective: " + (obj === null ? "press s" : obj.toFixed(3)), 14, 12);
    p.fill(110, 118, 129);
    p.text("k = " + k + ". Next step: " + (phase === 0 ? "assign points" : "update centres"), 14, 30);
  };
}
```

## The idea

The loop has two steps, and it repeats:

1. **Assign.** Give each point the label of its nearest centre. Nearest means the smallest straight-line distance.
2. **Update.** Move each centre to the average (the mean) of the points that carry its label.

After the update the centres sit in new places, so some points may now be nearer a different centre. That is why the loop runs again. Each pass moves the centres toward the middle of their groups, and the groups tighten.

The algorithm needs you to pick $k$ in advance, the number of groups. It does not discover $k$ for you. It also needs a starting place for the centres, and it never sees the labels, because there are none. It only sees the distances between points.

## The objective

What does the loop minimise? Each point $x_i$ belongs to one cluster, and $\mu_{c_i}$ is the centre of that cluster. The **objective** (also called inertia) is the total squared distance from each point to its own centre:

$$
J = \sum_{i=1}^{n} \lVert x_i - \mu_{c_i} \rVert^2
$$

Here $n$ is the number of points, $c_i$ is the cluster that point $i$ is assigned to, and $\lVert \cdot \rVert^2$ is the squared distance. Each step can only lower $J$ or leave it unchanged. The assign step picks the nearest centre, so no point's squared distance can grow. The update step moves each centre to the mean, and the mean is the position that minimises the sum of squared distances to its points. So $J$ falls at every step, and because there are only finitely many ways to assign the points, the loop must stop.

## Worked example

Six points in two dimensions: $(1,1)$, $(2,1)$, $(1,2)$, $(6,5)$, $(7,6)$, $(6,6)$. Use $k = 2$. Start with centres at $(2,2)$ and $(5,5)$.

**Step 1, assign.** Compare each point's squared distance to the two centres.

| point | to $(2,2)$ | to $(5,5)$ | label | squared distance to its centre |
| --- | --- | --- | --- | --- |
| (1, 1) | 2 | 32 | A | 2 |
| (2, 1) | 1 | 25 | A | 1 |
| (1, 2) | 1 | 25 | A | 1 |
| (6, 5) | 25 | 1 | B | 1 |
| (7, 6) | 41 | 5 | B | 5 |
| (6, 6) | 32 | 2 | B | 2 |

The objective is $2 + 1 + 1 + 1 + 5 + 2 = 12$.

**Step 1, update.** The mean of A is $\bigl((1+2+1)/3,\ (1+1+2)/3\bigr) = (1.333, 1.333)$. The mean of B is $\bigl((6+7+6)/3,\ (5+6+6)/3\bigr) = (6.333, 5.667)$. With the points unchanged, the objective is now $1.333 + 1.333 = 2.667$. The update alone cut it from 12 to 2.67.

**Step 2, assign.** Check the points against the new centres. $(1,2)$ is at squared distance $0.556$ from A's centre and $(6,5)$ is at $21.78 + 13.44 = 35.2$ from A's centre, so no point moves. The labels match step 1.

**Step 2, update.** With the same groups, the means are unchanged, so the centres stay put and the objective stays at $2.667$. The loop has converged. Two passes were enough: one that moved the centres, and one that changed nothing.

## Try it

The same six points in numpy, starting from the worked example's centres. The second run draws its starting centres with a fixed seed, so you can see how a different start changes the path. Press **Run**.

```python
import numpy as np

X = np.array([[1, 1], [2, 1], [1, 2], [6, 5], [7, 6], [6, 6]], dtype=float)

def kmeans(X, centres, max_iter=10):
    centres = centres.copy()
    for it in range(1, max_iter + 1):
        # Assign: squared distance from every point to every centre.
        d2 = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        labels = d2.argmin(axis=1)
        J = d2[np.arange(len(X)), labels].sum()
        print(f"iteration {it}: labels {labels.tolist()}, objective before update {J:.3f}")
        # Update: move each centre to the mean of its points.
        new = np.array([X[labels == k].mean(axis=0) for k in range(len(centres))])
        J_after = ((X - new[labels]) ** 2).sum()
        print("  centres:", np.round(new, 3).tolist(), "objective after update:", round(J_after, 3))
        if np.allclose(new, centres):
            print("  converged")
            break
        centres = new
    return centres, labels

print("Worked example start:")
kmeans(X, np.array([[2, 2], [5, 5]], dtype=float))

print("\nSeeded random start:")
rng = np.random.default_rng(0)
start = X[rng.choice(len(X), size=2, replace=False)]
print("start centres:", start.tolist())
kmeans(X, start)
```

The first run prints the numbers from the worked example: an objective of `12.000` before the first update, `2.667` after it, and convergence on iteration 2. The seeded run starts from `[7.0, 6.0]` and `[6.0, 5.0]`, which both sit in the upper-right group, so the first assign step gives that group both centres. Its first update gives an objective of `28.25`, and it needs three passes to reach the same grouping and the same `2.667`. Different starts take different paths, but on this small data they end in the same place.

## Local minima, starts and choice of k

The objective only falls, so the loop always stops, but it can stop at a **local minimum**: a state where no single assign or update lowers $J$, and yet a better grouping exists elsewhere. The result depends on where the centres started. Standard practice is to run the algorithm several times from different random starts and keep the run with the lowest $J$. The popular `k-means++` method spreads the starting centres apart to make good starts more likely, and scikit-learn uses it by default.

Choosing $k$ is harder. $J$ always drops as $k$ grows (with $k = n$ every point is its own centre and $J = 0$), so the lowest $J$ is not the answer. People look for an "elbow" in a plot of $J$ against $k$, or use the silhouette score. Neither is a guarantee.

## Where this shows up in LLMs

Modern retrieval systems turn text into **embeddings**, which are lists of numbers where nearby vectors mean similar text (the word embeddings lesson in the NLP course covers how they are learned). Clustering those vectors with k-means is a quick way to group a large set of documents by topic, or to pick a small set of representative examples to review.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, what is the objective after the first update step?",
      "options": ["12", "1.333", "2.667", "0"],
      "answer": 2,
      "explain": "The objective after the first update is 2.667, which is 1.333 for each of the two groups. The 12 is the objective before the update, when the centres were still at (2,2) and (5,5)."
    },
    {
      "q": "Why can k-means stop at a poor grouping?",
      "options": ["It sets the labels at random", "Each step lowers the objective, but it can settle in a local minimum that depends on the starting centres", "It never updates the centres", "The objective increases with each step"],
      "answer": 1,
      "explain": "The objective never rises, but the loop only finds a local minimum, and where it ends up depends on the start. Running it several times from different starts is the usual fix."
    },
    {
      "q": "Which quantity does k-means use to decide which centre a point belongs to?",
      "options": ["The number of points in the cluster", "The label from a training set", "The mean of all the points", "The straight-line distance to each centre"],
      "answer": 3,
      "explain": "The assign step gives each point the label of its nearest centre, measured by straight-line distance. The mean of all points is used only in the update step, and only for the centre positions."
    },
    {
      "q": "If you increase k from 2 to 6 on the same data, what happens to the objective?",
      "options": ["It usually falls, so the lowest objective alone cannot pick k", "It always rises", "It stays the same", "It becomes negative"],
      "answer": 0,
      "explain": "More centres give each point a closer centre, so the objective usually falls as k grows. That is why people look for an elbow in the curve rather than the lowest value."
    }
  ]
}
```
