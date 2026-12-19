---
title: "Decision trees and ensembles"
summary: "A decision tree splits data with simple questions chosen to reduce impurity, and ensembles combine many trees to make them more reliable."
---

A bank wants to know whether to approve a small loan. It has records of past applicants, each with a few facts and an outcome. It would like a set of plain questions it can read aloud, such as "is income above 30,000?", that sorts applicants into groups with mostly good or mostly bad outcomes. A **decision tree** is exactly that: a flowchart learned from data.

## Grow a tree by splitting

Drag across the sketch to change the mix of one class in a group. The two curves measure how mixed the group is. Each is zero when the group is pure, meaning every item has the same outcome, and largest when the outcomes are split evenly.

```p5
// @title Drag to change the mix, watch the impurity
// @height 320
// @caption Drag left and right to change the share of one class. Both measures are zero for a pure group and largest at a 50/50 mix.
function sketch(p, size) {
  var q = 0.5;
  function X(v) { return 60 + v * (p.width - 100); }
  function Y(v) { return p.height - 50 - v * (p.height - 90); }
  function H(v) { return (v <= 0 || v >= 1) ? 0 : -(v * Math.log(v) + (1 - v) * Math.log(1 - v)) / Math.LN2; }
  function G(v) { return 2 * v * (1 - v); }
  function setQ() { q = Math.max(0, Math.min(1, (p.mouseX - 60) / (p.width - 100))); }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mousePressed = setQ;
  p.mouseDragged = setQ;
  p.draw = function () {
    p.background(250, 250, 251);
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(X(0), Y(0), X(1), Y(0));
    p.line(X(0), Y(0), X(0), Y(1));
    p.noFill();
    var v, k;
    p.stroke(36, 70, 216); p.strokeWeight(3); p.beginShape();
    for (k = 0; k <= 100; k++) { v = k / 100; p.vertex(X(v), Y(H(v))); }
    p.endShape();
    p.stroke(14, 140, 122); p.beginShape();
    for (k = 0; k <= 100; k++) { v = k / 100; p.vertex(X(v), Y(G(v))); }
    p.endShape();
    p.stroke(255, 79, 31, 160); p.strokeWeight(2);
    p.line(X(q), Y(0), X(q), Y(1));
    p.noStroke(); p.fill(36, 70, 216); p.circle(X(q), Y(H(q)), 12);
    p.fill(14, 140, 122); p.circle(X(q), Y(G(q)), 12);
    p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("Share of one class: " + q.toFixed(2), 14, 12);
    p.text("Entropy: " + H(q).toFixed(3) + "   Gini: " + G(q).toFixed(3), 14, 30);
    p.fill(110, 118, 129); p.textAlign(p.CENTER, p.TOP);
    p.text("0", X(0), Y(0) + 6); p.text("0.5", X(0.5), Y(0) + 6); p.text("1", X(1), Y(0) + 6);
    p.textAlign(p.LEFT, p.CENTER);
    p.fill(36, 70, 216); p.text("entropy (bits)", X(0.62), Y(0.95));
    p.fill(14, 140, 122); p.text("Gini", X(0.62), Y(0.84));
  };
}
```

## The idea

A tree starts with every training example in one group, the **root**. It then asks the single question that separates the examples best, and sends each answer down its own branch. Each branch is a smaller group, and the same procedure repeats inside it. A group that stops being split is a **leaf**, and it predicts the most common outcome among the examples in it.

"Best" means the question leaves the groups as pure as possible. Two standard impurity measures do this job.

The **Gini impurity** of a group is

$$
G = 1 - \sum_{k} p_k^2
$$

Here $p_k$ is the fraction of the group that belongs to class $k$, and the sum runs over the classes. For two classes with shares $p$ and $1-p$, this reduces to $G = 2p(1-p)$. It is 0 for a pure group and $0.5$ for an even split.

The **entropy** is

$$
H = -\sum_{k} p_k \log_2 p_k
$$

Here $\log_2$ is the logarithm to base 2, so entropy is measured in bits. It is 0 for a pure group and 1 bit for an even two-class split. Gini and entropy usually pick the same split. Gini is cheaper to compute, and many libraries default to it.

To score a candidate question, take the impurity of each child group, weight it by the child's share of the examples, and add the results. The question with the lowest weighted impurity wins. Equivalently, it gives the largest drop from the parent's impurity, which is called the **gain**:

$$
\text{weighted} = \sum_{s} \frac{n_s}{n}\, G_s, \qquad \text{gain} = G_{\text{parent}} - \text{weighted}
$$

Here $n$ is the number of examples in the parent, $n_s$ is the number in child $s$, and $G_s$ is that child's impurity.

## Worked example

Six students. Two features, hours studied and hours slept, and the outcome, passed (1) or failed (0).

| student | hours studied | hours slept | passed |
| --- | --- | --- | --- |
| 1 | 1 | 8 | 0 |
| 2 | 2 | 5 | 0 |
| 3 | 3 | 7 | 1 |
| 4 | 4 | 4 | 1 |
| 5 | 5 | 8 | 1 |
| 6 | 6 | 6 | 0 |

1. **Root impurity.** Three passed and three failed, so $p = 0.5$ and $G = 1 - (0.5^2 + 0.5^2) = 0.5$. Entropy is 1 bit.
2. **Candidate questions.** A threshold such as "studied at most 2.5 hours?" sends students at or below it to the left. Try each gap between neighbouring values, for each feature.
3. **Score "studied at most 2.5".** The left group is students 1 and 2, both failed, so $G = 0$. The right group is students 3, 4, 5 and 6, with three passed and one failed, so $p = 0.75$ and $G = 1 - (0.75^2 + 0.25^2) = 0.375$. The weighted impurity is $\tfrac{2}{6}\times 0 + \tfrac{4}{6}\times 0.375 = 0.25$, and the gain is $0.5 - 0.25 = 0.25$.
4. **Score the other questions.** "Studied at most 5.5" gives 0.40 and "slept at most 4.5" gives 0.40. "Studied at most 3.5" gives 0.444, and "studied at most 4.5" gives 0.50, which is no gain at all.
5. **Choose.** The best question is "studied at most 2.5 hours", with weighted impurity 0.25. The left branch is pure and becomes a leaf that predicts "failed". The right branch is not pure, so the tree would split it again.

The procedure is the one a tree library runs at every node.

## Depth and overfitting

A tree can keep splitting until every leaf is pure. On the training data it then scores perfectly, because it has memorised each example. On new data it often does worse, because some of its questions were fitted to noise. This is **overfitting**, the problem the overfitting lesson covers for any model. The usual controls are a maximum **depth** (how many questions can be asked in a row), a minimum number of examples per leaf, or pruning a tree after it is grown.

## Bagging and random forests

One tree is unstable: change a few examples and the top question can change. An **ensemble** averages many trees for a steadier answer.

**Bagging** (bootstrap aggregating) trains each tree on a **bootstrap sample**: draw as many examples as the training set has, with replacement, so some examples appear twice and others not at all. Each tree sees a slightly different dataset. The forest then predicts by majority vote.

A **random forest** adds more variety. At each split, a tree may only consider a random subset of the features, so one strong feature cannot dominate every tree.

**Boosting** takes the opposite route. Trees are built one after another, and each new tree concentrates on the examples the earlier trees got wrong. The final prediction is a weighted sum of all the trees. Gradient-boosted trees are a common choice for tabular data, the spreadsheet-like tables of numbers and categories.

## Try it

The split search from the worked example, in numpy. Press **Run**.

```python
import numpy as np

# hours studied, hours slept, passed (1) or failed (0)
rows = [(1, 8, 0), (2, 5, 0), (3, 7, 1), (4, 4, 1), (5, 8, 1), (6, 6, 0)]
y = np.array([r[2] for r in rows])

def gini(labels):
    if len(labels) == 0:
        return 0.0
    p = labels.mean()
    return 1 - (p ** 2 + (1 - p) ** 2)

def entropy(labels):
    p = labels.mean()
    if p in (0.0, 1.0):
        return 0.0
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))

print("root gini:", round(gini(y), 3))
print("root entropy:", round(entropy(y), 3))

best = None
for feature, name in [(0, "hours studied"), (1, "hours slept")]:
    values = sorted(set(r[feature] for r in rows))
    for lo, hi in zip(values, values[1:]):
        t = (lo + hi) / 2
        left = np.array([r[2] for r in rows if r[feature] <= t])
        right = np.array([r[2] for r in rows if r[feature] > t])
        w = len(left) / len(y) * gini(left) + len(right) / len(y) * gini(right)
        print(f"{name} <= {t}: weighted gini {round(w, 3)}, gain {round(gini(y) - w, 3)}")
        if best is None or w < best[0]:
            best = (w, name, t)

print("best split:", best[1], "<=", best[2], "with weighted gini", round(best[0], 3))
```

The output matches the worked example. It starts with `root gini: 0.5` and `root entropy: 1.0`. The line for `hours studied <= 2.5` shows a weighted Gini of `0.25`, and the final line reads `best split: hours studied <= 2.5 with weighted gini 0.25`. The printed `0.444` and `0.5` values are the same ones the table in the worked example gives for the other questions.

## Where this shows up in LLMs

Language models do not use trees to read text, but trees and their ensembles still sit beside them. Gradient-boosted trees are often used to score or rank tabular features in products that also call an LLM. Averaging many noisy models, the idea behind bagging, is a general way to reduce variance.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A group has four examples: two passed and two failed. What is its Gini impurity?",
      "options": ["0", "0.25", "0.5", "1.0"],
      "answer": 2,
      "explain": "The shares are 0.5 and 0.5, so Gini is 1 minus (0.25 plus 0.25), which is 0.5. The 0.25 is only the sum of squares, not the impurity, and 1.0 is never the Gini of a two-class group, whose largest value is 0.5."
    },
    {
      "q": "In the worked example, why is the split 'hours studied at most 2.5' better than 'hours studied at most 4.5'?",
      "options": ["It creates more branches", "Its weighted Gini is 0.25 instead of 0.5, so it removes more impurity", "It uses fewer features", "It puts every student in the left branch"],
      "answer": 1,
      "explain": "The 2.5 split gives a weighted impurity of 0.25, while the 4.5 split leaves 0.5, which is the same as the root and so gains nothing. The 2.5 split has the bigger gain, which is the quantity to maximise."
    },
    {
      "q": "A deep tree gets every training example right but does badly on new data. What is the best name for this?",
      "options": ["Overfitting", "Bagging", "Boosting", "Entropy"],
      "answer": 0,
      "explain": "A tree that memorises its training data has overfitted, so it fails on new examples. Bagging and boosting are ways to combine trees, and entropy is an impurity measure."
    },
    {
      "q": "What does a bootstrap sample mean in bagging?",
      "options": ["A sample with the examples sorted by outcome", "A sample that keeps only the pure leaves", "A sample of the features rather than the examples", "A sample of the same size as the training set, drawn with replacement"],
      "answer": 3,
      "explain": "A bootstrap sample has the same size as the training set but is drawn with replacement, so some examples repeat and others are left out. Random forests also sample features, but that is a separate step."
    }
  ]
}
```
