---
title: "Positive definite matrices and covariance"
summary: "A positive definite matrix gives every nonzero vector positive energy, making covariance matrices valid bowls with real ellipses and unique square roots."
---

A variance measures how widely a single variable spreads around its mean, and it can never be negative. When you track two or more variables together, the variance turns into a covariance matrix. That matrix has to satisfy a strict geometric rule: no matter which direction you project the data onto, the variance along that direction cannot fall below zero.

Drag left and right in the sketch below to change the off-diagonal entry $c$ of the symmetric matrix $S = \begin{bmatrix} 2 & c \\ c & 2 \end{bmatrix}$. Watch the contour curve $\mathbf{x}^\top S \mathbf{x} = 4$. When both eigenvalues are positive, it forms a closed ellipse (a bowl seen from above). Once $|c|$ exceeds $2$, one eigenvalue turns negative and the curve splits into an open hyperbola (a saddle).

```p5
// @title Ellipse to saddle as eigenvalues change sign
// @height 340
// @caption Drag left and right to change c in S = [[2, c], [c, 2]]. Past |c| = 2, the ellipse breaks into a saddle.
function sketch(p, size) {
  var c = 1.0;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      c = p.constrain(p.map(p.mouseX, 40, p.width - 40, -2.8, 2.8), -2.8, 2.8);
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var cx = p.width * 0.36;
    var cy = p.height * 0.50;
    var scale = 34;
    var l1 = 2.0 + c;
    var l2 = 2.0 - c;
    var det = 4.0 - c * c;
    var state = (l1 > 0.02 && l2 > 0.02) ? "pd" : ((l1 >= -0.02 && l2 >= -0.02) ? "psd" : "indef");

    // Axes
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(24, cy, p.width * 0.64, cy);
    p.line(cx, 28, cx, p.height - 32);

    // Draw contour x^T S x = 4 by sampling rays in polar coordinates
    var colR = state === "pd" ? 36 : (state === "psd" ? 14 : 255);
    var colG = state === "pd" ? 70 : (state === "psd" ? 140 : 79);
    var colB = state === "pd" ? 216 : (state === "psd" ? 122 : 31);
    p.stroke(colR, colG, colB);
    p.strokeWeight(2.5);
    p.noFill();
    var drawing = false;
    for (var i = 0; i <= 360; i++) {
      var t = (i / 180) * Math.PI;
      var ux = Math.cos(t), uy = Math.sin(t);
      var q = 2.0 * ux * ux + 2.0 * c * ux * uy + 2.0 * uy * uy;
      if (q > 0.25) {
        var r = Math.sqrt(4.0 / q);
        if (r < 4.2) {
          var px = cx + r * ux * scale;
          var py = cy - r * uy * scale;
          if (!drawing) { p.beginShape(); drawing = true; }
          p.vertex(px, py);
          continue;
        }
      }
      if (drawing) { p.endShape(); drawing = false; }
    }
    if (drawing) { p.endShape(); }

    // Principal axis arrows
    var a1 = Math.PI / 4;
    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    p.line(cx, cy, cx + 1.1 * Math.cos(a1) * scale, cy - 1.1 * Math.sin(a1) * scale);
    p.stroke(255, 79, 31);
    p.line(cx, cy, cx + 1.1 * Math.cos(a1 + Math.PI / 2) * scale, cy - 1.1 * Math.sin(a1 + Math.PI / 2) * scale);

    // Readout
    var rx = p.width * 0.67;
    p.noStroke();
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("c = " + c.toFixed(2), rx, 46);
    p.fill(14, 140, 122);
    p.text("lambda 1 = " + l1.toFixed(2), rx, 76);
    p.fill(255, 79, 31);
    p.text("lambda 2 = " + l2.toFixed(2), rx, 100);
    p.fill(110, 118, 129);
    p.text("det(S) = " + det.toFixed(2), rx, 130);
    p.fill(colR, colG, colB);
    var label = state === "pd" ? "Positive definite (bowl)" :
      (state === "psd" ? "Positive semi-definite" : "Indefinite (saddle)");
    p.text(label, rx, 162);
    p.fill(110, 118, 129);
    p.text("Drag horizontally to vary c", 24, p.height - 24);
  };
}
```

## The idea

For any symmetric matrix $S$ and vector $\mathbf{x}$, the single number $\mathbf{x}^\top S \mathbf{x}$ is called a quadratic form. Think of it as the height of a surface above the point $\mathbf{x}$. If the height stays strictly above zero for every nonzero vector, the surface curves upward in every direction like a bowl, and $S$ is **positive definite**.

If the height is always zero or positive, but vanishes along at least one flat valley, $S$ is **positive semi-definite**. If it rises in one direction and drops in another, it is **indefinite**, forming a saddle shape like the hyperbola in the sketch.

Every symmetric matrix has real eigenvalues and perpendicular eigenvectors. Those eigenvectors point along the principal axes of the ellipse, and the eigenvalues equal the curvature (or variance) along each axis. So checking definiteness reduces to checking the signs of the eigenvalues:

- All eigenvalues strictly greater than zero means positive definite.
- All eigenvalues greater than or equal to zero means positive semi-definite.
- At least one positive and one negative eigenvalue means indefinite.

A covariance matrix $\Sigma$ measures the joint spread of centered data points. When you project those points onto any unit vector $\mathbf{u}$, the variance of the projected numbers equals $\mathbf{u}^\top \Sigma \mathbf{u}$. Because a variance is an average of squared deviations, it can never be negative. That guarantees every covariance matrix is symmetric and positive semi-definite. It becomes strictly positive definite as long as no feature is a pure linear combination of the others.

## The formulas

For a symmetric $d \times d$ matrix $S$:

$$
S \succ 0 \iff \mathbf{x}^{\top} S \mathbf{x} > 0 \quad \text{for all } \mathbf{x} \neq \mathbf{0}
$$

Here $S \succ 0$ is shorthand for "positive definite", $\mathbf{x}$ is any $d$-dimensional column vector, and $\mathbf{x}^\top$ is its transpose. Replacing $>$ with $\ge$ defines positive semi-definite ($S \succeq 0$).

Given a centered data matrix $X$ with $n$ rows (samples) and $d$ columns (features), the sample covariance matrix is:

$$
\Sigma = \frac{1}{n - 1} X^{\top} X
$$

Here $n$ is the number of data points and $X^\top X$ collects all pairwise inner products between columns. Notice why it is automatically positive semi-definite: for any vector $\mathbf{v}$, $\mathbf{v}^\top \Sigma \mathbf{v} = \frac{1}{n-1} \|X\mathbf{v}\|^2 \ge 0$, which is a scaled sum of squares.

## The worked example

Consider five centered 2D data points stacked as rows of $X$: $(-2, -2)$, $(-2, 0)$, $(0, 0)$, $(2, 0)$ and $(2, 2)$. Each column sums to $0$, so the mean is $(0, 0)$. With $n = 5$, we divide $X^\top X$ by $n - 1 = 4$:

- Entry $(1, 1)$: $((-2)^2 + (-2)^2 + 0 + 2^2 + 2^2) / 4 = 16 / 4 = 4$.
- Entry $(1, 2)$ and $(2, 1)$: $(4 + 0 + 0 + 0 + 4) / 4 = 8 / 4 = 2$.
- Entry $(2, 2)$: $((-2)^2 + 0 + 0 + 0 + 2^2) / 4 = 8 / 4 = 2$.

So $\Sigma = \begin{bmatrix} 4 & 2 \\ 2 & 2 \end{bmatrix}$. Its determinant is $4 \cdot 2 - 2 \cdot 2 = 4$, and its eigenvalues are $0.764$ and $5.236$. Both are strictly positive, so $\Sigma$ is positive definite. Testing the quadratic form gives $\mathbf{v}^\top \Sigma \mathbf{v} = 10$ for $\mathbf{v} = (1, 1)$ and $2$ for $\mathbf{v} = (1, -1)$.

Now replace the points with a collinear set: $(-2, -1)$, $(-1, -0.5)$, $(0, 0)$, $(1, 0.5)$ and $(2, 1)$. Every point lies on the line $y = 0.5x$. The sample covariance becomes $\Sigma_{\text{col}} = \begin{bmatrix} 2.5 & 1.25 \\ 1.25 & 0.625 \end{bmatrix}$. Its determinant drops to $0$, its eigenvalues are $0$ and $3.125$, and the perpendicular vector $(1, -2)$ yields quadratic form energy $0$. It is positive semi-definite, not positive definite.

## Code

This script computes both covariance matrices, their eigenvalues, determinants and the test energies from the worked example.

```python
import numpy as np

X = np.array([[-2.0, -2.0],
              [-2.0,  0.0],
              [ 0.0,  0.0],
              [ 2.0,  0.0],
              [ 2.0,  2.0]])
cov = (X.T @ X) / (len(X) - 1)
print("cov:\n", cov.round(3))
print("eigvals:", np.linalg.eigvalsh(cov).round(3))
print("det:", round(np.linalg.det(cov), 3))

for v in ([1.0, 1.0], [1.0, -1.0]):
    v = np.array(v)
    print("energy", v.tolist(), "=", round(v @ cov @ v, 3))

# Collinear dataset (positive semi-definite only)
X_col = np.array([[-2.0, -1.0],
                  [-1.0, -0.5],
                  [ 0.0,  0.0],
                  [ 1.0,  0.5],
                  [ 2.0,  1.0]])
cov_col = (X_col.T @ X_col) / (len(X_col) - 1)
print("cov_col:\n", cov_col.round(3))
print("cov_col eigvals:", np.linalg.eigvalsh(cov_col).round(3))
print("cov_col det:", round(np.linalg.det(cov_col), 3))
null_v = np.array([1.0, -2.0])
print("null vector energy:", round(null_v @ cov_col @ null_v, 3))

# Interactive sketch matrix S = [[2, c], [c, 2]]
for c in (0.0, 1.0, 2.0, 2.5):
    Mc = np.array([[2.0, c], [c, 2.0]])
    print(f"c={c}: eigvals={np.linalg.eigvalsh(Mc).round(3)}, det={np.linalg.det(Mc):.3f}")
```

## Where this shows up in LLMs

During training, a positive definite Hessian at a stationary point means the loss sits in a true local minimum rather than a saddle point. Representation analysis measures the covariance of hidden activations and token embeddings; eigenvalues that collapse near zero warn that the model wastes dimensions. Gaussian models, Mahalanobis distance detectors and second-order curvature preconditioners also add a tiny positive diagonal ($\epsilon I$) to sample covariances so the matrix stays strictly positive definite and invertible.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why can a valid sample covariance matrix never have a negative eigenvalue?",
      "options": [
        "Its quadratic form v^T Sigma v equals a scaled sum of squares, which is never negative",
        "Sample covariance matrices only contain integers",
        "All symmetric matrices have positive eigenvalues",
        "Dividing by n - 1 shifts negative eigenvalues above zero"
      ],
      "answer": 0,
      "explain": "For any vector v, v^T (X^T X) v = ||Xv||^2 >= 0, which measures variance along v. A symmetric matrix can easily have negative eigenvalues if it is not a Gram or covariance matrix."
    },
    {
      "q": "In the collinear worked example, what is the quadratic form energy along v = (1, -2)?",
      "options": ["3.125", "2.5", "0", "1.25"],
      "answer": 2,
      "explain": "Every point satisfies y = 0.5x, so Xv is all zeros. That makes v an eigenvector with eigenvalue 0 and zero variance."
    },
    {
      "q": "For the matrix S = [[2, c], [c, 2]] from the sketch, which value of c makes S indefinite?",
      "options": ["c = 0", "c = 1", "c = 2", "c = 2.5"],
      "answer": 3,
      "explain": "The eigenvalues are 2 + c and 2 - c. At c = 2.5 they are 4.5 and -0.5, opposite signs, which gives an indefinite saddle. At c = 2 the smaller eigenvalue is 0 (semi-definite)."
    },
    {
      "q": "Why do ML practitioners often add a tiny term eps * I to an empirical covariance matrix before inverting it?",
      "options": [
        "To make its trace equal to zero",
        "To lift zero eigenvalues above zero so the matrix is strictly positive definite",
        "To erase the off-diagonal correlations",
        "To reduce the matrix size"
      ],
      "answer": 1,
      "explain": "Adding eps * I shifts every eigenvalue up by eps without changing the eigenvectors, turning a semi-definite or nearly singular matrix into a strictly positive definite one."
    }
  ]
}
```
