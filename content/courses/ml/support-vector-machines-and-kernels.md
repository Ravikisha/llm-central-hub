---
title: "Support vector machines and kernels"
summary: "Find the separating boundary with the widest margin between classes, and use kernel functions to separate curved data without mapping coordinates by hand."
---

Two groups of points sit on a flat page, and many straight lines can separate them. A line that grazes a training point leaves no room for measurement noise, so a new point from the same class can easily land on the wrong side. A **support vector machine** (SVM) picks the separating line that stays as far as possible from the nearest points of both classes.

## Drag to widen the margin

Drag left and right in the sketch to rotate the dashed dividing line around the centre of the data. The solid lines parallel to it mark the widest empty street that touches no points. The points highlighted with orange rings are the **support vectors**: they are the closest points to the boundary and the only ones holding the street in place. Notice the angle where the margin peaks.

```p5
// @title Rotate the boundary to maximise the margin
// @height 340
// @caption Drag left and right to tilt the boundary. Orange rings mark the support vectors touching the margin.
function sketch(p, size) {
  var angleDeg = 18;
  var pos = [[2, 1], [1, 2], [3, 3]];
  var neg = [[1, 0], [0, 1], [-1, -1]];
  var cx = 1.0, cy = 1.0;

  function toPxX(x) {
    return p.width * 0.5 + (x - cx) * Math.min(p.width, p.height) * 0.16;
  }
  function toPxY(y) {
    return p.height * 0.52 - (y - cy) * Math.min(p.width, p.height) * 0.16;
  }
  function updateAngle() {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      angleDeg = p.constrain(p.map(p.mouseX, 20, p.width - 20, -85, 85), -85, 85);
    }
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = updateAngle;
  p.mouseDragged = updateAngle;

  p.draw = function () {
    p.background(250, 250, 251);
    var th = (angleDeg * Math.PI) / 180;
    // Unit normal vector pointing toward the positive class
    var nx = Math.cos(th), ny = Math.sin(th);
    var minPos = 1e9, minNeg = 1e9, i, d;
    for (i = 0; i < pos.length; i++) {
      d = (pos[i][0] - cx) * nx + (pos[i][1] - cy) * ny;
      if (d < minPos) minPos = d;
    }
    for (i = 0; i < neg.length; i++) {
      d = -((neg[i][0] - cx) * nx + (neg[i][1] - cy) * ny);
      if (d < minNeg) minNeg = d;
    }
    var valid = minPos > 0 && minNeg > 0;
    var halfM = valid ? Math.min(minPos, minNeg) : 0;
    var tx = -ny, ty = nx;
    var span = 8;

    // Subtle coordinate grid
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = -2; g <= 4; g++) {
      p.line(toPxX(g), 0, toPxX(g), p.height);
      p.line(0, toPxY(g), p.width, toPxY(g));
    }

    // Draw margin lines if classes are separated
    if (valid) {
      p.stroke(110, 118, 129);
      p.strokeWeight(1.5);
      p.line(toPxX(cx + nx * halfM - tx * span), toPxY(cy + ny * halfM - ty * span),
             toPxX(cx + nx * halfM + tx * span), toPxY(cy + ny * halfM + ty * span));
      p.line(toPxX(cx - nx * halfM - tx * span), toPxY(cy - ny * halfM - ty * span),
             toPxX(cx - nx * halfM + tx * span), toPxY(cy - ny * halfM + ty * span));
    }

    // Separating boundary
    p.stroke(valid ? 20 : 255, valid ? 24 : 79, valid ? 31 : 31);
    p.strokeWeight(2.5);
    p.line(toPxX(cx - tx * span), toPxY(cy - ty * span),
           toPxX(cx + tx * span), toPxY(cy + ty * span));

    // Plot points and mark support vectors
    for (i = 0; i < pos.length; i++) {
      d = (pos[i][0] - cx) * nx + (pos[i][1] - cy) * ny;
      p.noStroke(); p.fill(36, 70, 216);
      p.circle(toPxX(pos[i][0]), toPxY(pos[i][1]), 11);
      if (valid && Math.abs(d - halfM) < 0.08) {
        p.noFill(); p.stroke(255, 79, 31); p.strokeWeight(2.5);
        p.circle(toPxX(pos[i][0]), toPxY(pos[i][1]), 20);
      }
    }
    for (i = 0; i < neg.length; i++) {
      d = -((neg[i][0] - cx) * nx + (neg[i][1] - cy) * ny);
      p.noStroke(); p.fill(14, 140, 122);
      p.circle(toPxX(neg[i][0]), toPxY(neg[i][1]), 11);
      if (valid && Math.abs(d - halfM) < 0.08) {
        p.noFill(); p.stroke(255, 79, 31); p.strokeWeight(2.5);
        p.circle(toPxX(neg[i][0]), toPxY(neg[i][1]), 20);
      }
    }

    p.noStroke(); p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("Normal angle: " + angleDeg.toFixed(0) + " deg", 14, 12);
    p.fill(valid ? 20 : 255, valid ? 24 : 79, valid ? 31 : 31);
    p.text(valid ? "Margin width: " + (2 * halfM).toFixed(3) : "Classes overlap on this line", 14, 30);
    p.fill(110, 118, 129);
    p.text("Widest margin sits near 45 deg (width 1.414)", 14, 48);
  };
}
```

## The idea

Logistic regression looks at every training example to tilt its boundary. An SVM thinks geometrically: picture placing the widest possible road between the two groups without any example sitting on the tarmac.

The examples that touch the edges of that road are the **support vectors**. If you move a far-away point even farther out, the road does not budge at all. Only the support vectors determine where the boundary lies.

Real datasets often overlap, so a **soft margin** lets a few points cross into the road or onto the wrong side in exchange for a penalty controlled by a hyperparameter $C$. A large $C$ punishes violations heavily and chases a narrower, cleaner split. A small $C$ accepts more violations in exchange for a wider margin that generalises better.

## The formulas

A linear boundary is defined by a weight vector $w$ and an offset $b$ where $w \cdot x + b = 0$. With class labels $y_i \in \{-1, +1\}$, the **hard-margin SVM** problem is:

$$
\min_{w,\, b} \frac{1}{2} \lVert w \rVert^2 \qquad \text{subject to} \quad y_i (w \cdot x_i + b) \ge 1 \;\; \text{for all } i
$$

Here $x_i$ is training point $i$, $y_i$ is its label, $w$ is perpendicular to the dividing hyperplane, $b$ shifts the hyperplane from the origin, and $\lVert w \rVert$ is the Euclidean length of $w$. The constraint puts the positive examples on or beyond $+1$ and the negative examples on or beyond $-1$. Because the perpendicular distance between those two parallel planes is $\frac{2}{\lVert w \rVert}$, shrinking $\lVert w \rVert^2$ makes the margin as wide as possible.

When no straight line separates the data, the **kernel trick** saves the day. Instead of manually building curved features $\phi(x)$ in a much higher dimension, you replace every dot product $\phi(u) \cdot \phi(v)$ with a **kernel function** $K(u, v)$. Two common choices are the degree-$d$ polynomial kernel and the radial basis function (RBF) kernel:

$$
K_{\text{poly}}(u, v) = (u \cdot v + c)^d, \qquad K_{\text{RBF}}(u, v) = \exp\!\left(-\gamma \lVert u - v \rVert^2\right)
$$

Here $u$ and $v$ are input vectors, $c$ shifts lower-degree terms, $d$ is the polynomial degree, and $\gamma > 0$ sets how quickly similarity drops with squared distance. Large $\gamma$ produces tight, local islands around training points; small $\gamma$ produces smoother boundaries.

## Worked example

Consider the six points from the sketch: positive points $(2, 1)$, $(1, 2)$, $(3, 3)$ and negative points $(1, 0)$, $(0, 1)$, $(-1, -1)$. Try the hyperplane $w = (1, 1)$ and $b = -2$, which is the line $x_1 + x_2 = 2$.

| point | label $y_i$ | $w \cdot x_i + b$ | $y_i(w \cdot x_i + b)$ | distance to boundary | role |
| --- | --- | --- | --- | --- | --- |
| (2, 1) | +1 | +1.000 | 1.000 | 0.707 | support vector |
| (1, 2) | +1 | +1.000 | 1.000 | 0.707 | support vector |
| (3, 3) | +1 | +4.000 | 4.000 | 2.828 | interior point |
| (1, 0) | -1 | -1.000 | 1.000 | 0.707 | support vector |
| (0, 1) | -1 | -1.000 | 1.000 | 0.707 | support vector |
| (-1, -1) | -1 | -4.000 | 4.000 | 2.828 | interior point |

The length of $w$ is $\sqrt{1^2 + 1^2} = \sqrt{2} \approx 1.414$. The total margin width is $2 / 1.414 = 1.414$, so each margin edge sits $0.707$ units from the boundary. The four support vectors satisfy $y_i(w \cdot x_i + b) = 1.000$, while $(3, 3)$ and $(-1, -1)$ sit at distance $2.828$ and do not affect the boundary.

Now test the kernel trick on $u = (1, 2)$ and $v = (2, 1)$ with $c = 1$ and $d = 2$. Computing the kernel directly gives $u \cdot v = 1 \cdot 2 + 2 \cdot 1 = 4$, so $K_{\text{poly}}(u, v) = (4 + 1)^2 = 25.0$. Writing out the six-dimensional feature map $\phi(x_1, x_2) = (1, \sqrt{2}x_1, \sqrt{2}x_2, x_1^2, \sqrt{2}x_1x_2, x_2^2)$ gives $\phi(u) \cdot \phi(v) = 1 + 4 + 4 + 4 + 8 + 4 = 25.0$. You get the exact same dot product without forming the six-dimensional vectors. For the RBF kernel with $\gamma = 0.5$, the squared distance is $(1-2)^2 + (2-1)^2 = 2.0$, giving $\exp(-0.5 \cdot 2.0) = 0.368$.

## Code

This script checks the margin, support vectors, polynomial kernel equivalence, and RBF value from the worked example.

```python
import numpy as np

X = np.array([
    [2.0, 1.0],
    [1.0, 2.0],
    [3.0, 3.0],
    [1.0, 0.0],
    [0.0, 1.0],
    [-1.0, -1.0],
])
y = np.array([1, 1, 1, -1, -1, -1])

w = np.array([1.0, 1.0])
b = -2.0

scores = X @ w + b
margins = y * scores
norm_w = np.linalg.norm(w)
geom_margin = 2.0 / norm_w
dist_to_boundary = np.abs(scores) / norm_w

print("||w||:", round(norm_w, 3))
print("total margin (2/||w||):", round(geom_margin, 3))
for xi, yi, si, mi, di in zip(X, y, scores, margins, dist_to_boundary):
    sv = " (support vector)" if np.isclose(mi, 1.0) else ""
    print(f"x={xi.tolist()}, y={yi:+d}, score={si:+.3f}, margin={mi:.3f}, dist={di:.3f}{sv}")

# Degree-2 polynomial kernel vs explicit 6D feature map
u = np.array([1.0, 2.0])
v = np.array([2.0, 1.0])

def phi(x):
    x1, x2 = x
    return np.array([1.0, np.sqrt(2) * x1, np.sqrt(2) * x2, x1**2, np.sqrt(2) * x1 * x2, x2**2])

print("poly kernel direct:", round((np.dot(u, v) + 1.0) ** 2, 3))
print("poly kernel explicit phi:", round(float(np.dot(phi(u), phi(v))), 3))

sq_dist = np.sum((u - v) ** 2)
print("sq_dist(u, v):", round(sq_dist, 3))
print("RBF kernel (gamma=0.5):", round(float(np.exp(-0.5 * sq_dist)), 3))
```

## Where this shows up in LLMs

Linear SVMs trained on frozen text embeddings remain a fast, strong baseline for small classification tasks like routing user intents or detecting policy violations when you only have a few hundred labels. The core formulation comes from Cortes and Vapnik, "Support-vector networks" (1995), and its kernel view also connects closely to how dot-product similarity works inside attention layers.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, which points are removed or moved without changing the separating hyperplane (as long as they stay far on their own side)?",
      "options": [
        "Only (2, 1) and (1, 0)",
        "The interior points (3, 3) and (-1, -1)",
        "All four support vectors",
        "No point can move without changing the hyperplane"
      ],
      "answer": 1,
      "explain": "An SVM boundary depends only on the support vectors where y(w.x + b) = 1. Moving (3, 3) or (-1, -1) farther away leaves the margin untouched."
    },
    {
      "q": "If the weight vector of an SVM boundary doubles in length to keep the same dividing line, why does the objective minimise ||w||^2?",
      "options": [
        "To push all labels to zero",
        "To reduce the number of input features",
        "Because the total margin width equals 2 / ||w||, so a smaller ||w|| gives a wider margin",
        "Because a larger ||w|| forces the kernel to be linear"
      ],
      "answer": 2,
      "explain": "Under the constraint y_i(w.x_i + b) >= 1, the distance between the two margin planes is 2 / ||w||. Minimising ||w||^2 maximises that gap."
    },
    {
      "q": "Why does the kernel trick help when training on curved class boundaries?",
      "options": [
        "It computes dot products in a higher-dimensional feature space without explicitly constructing those long vectors",
        "It removes the need for class labels",
        "It converts every classification problem into clustering",
        "It guarantees zero error on noisy test data"
      ],
      "answer": 0,
      "explain": "A kernel function like K_poly(u, v) = (u.v + 1)^2 evaluates the exact inner product of mapped features directly in the original coordinates."
    },
    {
      "q": "What happens when you lower the soft-margin penalty C in an SVM?",
      "options": [
        "The model forbids every margin violation",
        "The model switches from RBF to linear automatically",
        "The margin shrinks toward zero",
        "The model tolerates more margin violations in favour of a wider, smoother margin"
      ],
      "answer": 3,
      "explain": "Smaller C puts less cost on slack violations, trading training-set perfection for a wider margin that often generalises better on noisy data."
    }
  ]
}
```
