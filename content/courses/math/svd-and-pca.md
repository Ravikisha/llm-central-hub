---
title: "Singular value decomposition and PCA"
summary: "Every matrix stretches space along a few perpendicular axes. SVD finds them, keeps the strongest, and PCA applies the same tool to data."
---

A table of numbers often looks more complicated than it is. Some columns move together, and a few directions carry most of the variation. Singular value decomposition (SVD) finds those directions for any matrix. Principal component analysis (PCA) is the same tool applied to a cloud of data points. This lesson shows both, starting with a picture.

## Stretch a circle into an ellipse

Drag anywhere on the canvas. The grey circle holds every unit vector, which is every arrow of length 1. The matrix $A$ sends each of those arrows to a new place, and the new places form the blue ellipse. The orange and teal lines are the ellipse's two axes. Watch how their directions and lengths change as you drag.

```p5
// @title The singular values are the ellipse's axes
// @height 360
// @caption Drag anywhere. Horizontal position sets the entry b, vertical position sets d. The orange and teal lines are the ellipse's axes, and their lengths are the singular values.
function sketch(p, size) {
  var a = 1.5, b = 0.6, c = 0.4, d = 1.0;   // A = [[a, b], [c, d]]
  var S = 50;                                 // pixels per unit
  function X(x) { return p.width / 2 + x * S; }
  function Y(y) { return p.height / 2 - y * S; }
  function apply(u) { return [a * u[0] + b * u[1], c * u[0] + d * u[1]]; }
  function norm(v) { return Math.sqrt(v[0] * v[0] + v[1] * v[1]); }
  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
  function update() {
    b = clamp((p.mouseX - p.width / 2) / (S * 1.2), -2, 2);
    d = clamp((p.height / 2 - p.mouseY) / S, 0.2, 2.2);
  }
  function curve(f, col) {
    p.stroke(col[0], col[1], col[2]); p.beginShape();
    for (var i = 0; i <= 120; i++) {
      var q = f(2 * Math.PI * i / 120);
      p.vertex(X(q[0]), Y(q[1]));
    }
    p.endShape();
  }
  function axis(v, col) {
    p.stroke(col[0], col[1], col[2]); p.strokeWeight(3);
    p.line(X(0), Y(0), X(v[0]), Y(v[1]));
  }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mousePressed = function () { update(); };
  p.mouseDragged = function () { update(); };
  p.draw = function () {
    p.background(250, 250, 251);
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    for (var i = -4; i <= 4; i++) {
      p.line(X(i), 0, X(i), p.height);
      p.line(0, Y(i), p.width, Y(i));
    }
    p.noFill(); p.strokeWeight(1.5);
    curve(function (t) { return [Math.cos(t), Math.sin(t)]; }, [110, 118, 129]);
    curve(function (t) { return apply([Math.cos(t), Math.sin(t)]); }, [36, 70, 216]);
    // The longest and shortest images of unit vectors are the two axes.
    var big = null, small = null, bigN = -1, smallN = 1e9;
    for (var j = 0; j < 720; j++) {
      var w = apply([Math.cos(2 * Math.PI * j / 720), Math.sin(2 * Math.PI * j / 720)]);
      var n = norm(w);
      if (n > bigN) { bigN = n; big = w; }
      if (n < smallN) { smallN = n; small = w; }
    }
    axis(big, [255, 79, 31]);
    axis(small, [14, 140, 122]);
    p.noStroke(); p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("A = [[" + a.toFixed(2) + ", " + b.toFixed(2) + "], [" + c.toFixed(2) + ", " + d.toFixed(2) + "]]", 12, 10);
    p.text("sigma1 (orange) = " + bigN.toFixed(2), 12, 30);
    p.text("sigma2 (teal) = " + smallN.toFixed(2), 12, 48);
    p.fill(110, 118, 129);
    p.text("Grey circle: unit vectors. Blue ellipse: where A sends them.", 12, p.height - 26);
  };
}
```

## The idea

Every matrix, square or rectangular, can be written as three simpler steps applied in order:

$$
A = U \Sigma V^\top
$$

Here $V^\top$ rotates the input space, $\Sigma$ (capital sigma) stretches along the coordinate axes, and $U$ rotates the result. The columns of $V$ are the input directions $v_1, v_2, \dots$, and the columns of $U$ are the output directions $u_1, u_2, \dots$. Each column has length 1, and the columns within $U$ are perpendicular to each other, as are those within $V$. The matrix $\Sigma$ is diagonal, and its entries $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$ are the **singular values**.

The relation that matters is $A v_i = \sigma_i u_i$. The input direction $v_i$ is sent to the output direction $u_i$, stretched by $\sigma_i$. In the picture, the orange line is $\sigma_1 u_1$ and the teal line is $\sigma_2 u_2$. Singular values are always non-negative, and they are ordered largest first.

The decomposition also gives a way to compress a matrix. Keep only the first $k$ terms of the sum:

$$
A_k = \sum_{i=1}^{k} \sigma_i \, u_i v_i^\top
$$

Here $A_k$ is the approximation built from the first $k$ singular values, and each $u_i v_i^\top$ is a rank-one matrix. The Eckart-Young theorem says that, among all matrices of rank $k$ or less, $A_k$ is the closest to $A$ in the Frobenius norm. That norm is the square root of the sum of all squared entries. The error of the approximation is the square root of the sum of the squared singular values you dropped.

## The worked example

Take the 4 by 2 matrix with rows $(3, 1)$, $(1, 3)$, $(1, 1)$ and $(-1, 1)$. Its squared entries add to $9 + 1 + 1 + 9 + 1 + 1 + 1 + 1 = 24$.

1. The singular values are $\sigma_1 \approx 4.243$ (exactly $3\sqrt{2}$) and $\sigma_2 \approx 2.449$ (exactly $\sqrt{6}$). Their squares, $18$ and $6$, add to $24$. That matches the squared entries, which is no accident: the squared singular values always add to the sum of the squared entries.
2. The first rank-one piece is $\sigma_1 u_1 v_1^\top$. Here $u_1 = (-0.667, -0.667, -0.333, 0)$ and $v_1 = (-0.707, -0.707)$. The two minus signs cancel, and the piece has rows $(2, 2)$, $(2, 2)$, $(1, 1)$ and $(0, 0)$. Its first entry is $4.243 \cdot 0.667 \cdot 0.707 \approx 2.0$.
3. The rank-one approximation keeps $18 / 24 = 75\%$ of the squared size. The leftover, $A - A_1$, has rows $(1, -1)$, $(-1, 1)$, $(0, 0)$ and $(-1, 1)$. Its squared entries add to 6, so its norm is $\sqrt{6} \approx 2.449$, which is exactly $\sigma_2$.

Numpy may return the negatives of $u_i$ and $v_i$ together. Both choices are correct, because flipping the signs of a pair leaves $\sigma_i u_i v_i^\top$ unchanged.

## PCA is SVD of centred data

Put one data point per row. PCA first subtracts the mean of each column, so the cloud is centred at the origin. Then it takes the SVD of the centred matrix $X_c$. The rows of $V^\top$ are the **principal directions**. The variance of the data along direction $i$ is $\sigma_i^2 / (n - 1)$, where $n$ is the number of points. The **explained variance ratio** of direction $i$ is $\sigma_i^2$ divided by the sum of all the $\sigma_j^2$.

Take four points: $(2, 1)$, $(4, 3)$, $(6, 2)$ and $(8, 6)$. The mean is $(5, 3)$, so the centred rows are $(-3, -2)$, $(-1, 0)$, $(1, -1)$ and $(3, 3)$. Their singular values are $5.596$ and $1.638$. The squares are $31.32$ and $2.68$, which add to $34$, the sum of the squared centred entries. The first principal direction is $(0.778, 0.629)$. It explains $31.32 / 34 = 0.921$ of the variance, and the second explains $0.079$. Two numbers describe this cloud almost completely, and the first one alone keeps 92.1 percent of it.

## Try it in Python

This reproduces every number above.

```python
import numpy as np

# Worked example 1: SVD and the rank-one approximation
A = np.array([[3., 1.], [1., 3.], [1., 1.], [-1., 1.]])
U, s, Vt = np.linalg.svd(A, full_matrices=False)
print("singular values:", np.round(s, 3))
print("squared, sum:", np.round(s**2, 3), round((s**2).sum(), 3))
print("sum of squared entries:", (A**2).sum())

A1 = s[0] * np.outer(U[:, 0], Vt[0])
print("rank-1 approximation:")
print(np.round(A1, 3))
print("error (Frobenius):", round(np.linalg.norm(A - A1), 3))
print("share of squared size kept:", round(s[0]**2 / (s**2).sum(), 3))

# Worked example 2: PCA as SVD of centred data
X = np.array([[2., 1.], [4., 3.], [6., 2.], [8., 6.]])
Xc = X - X.mean(axis=0)
print("mean:", X.mean(axis=0))
U2, s2, Vt2 = np.linalg.svd(Xc, full_matrices=False)
print("singular values of centred data:", np.round(s2, 3))
print("first principal direction:", np.round(Vt2[0], 3))
var = s2**2 / (len(X) - 1)
print("variance along each direction:", np.round(var, 3))
print("explained variance ratio:", np.round(s2**2 / (s2**2).sum(), 3))
```

## Where this shows up in LLMs

Low-rank structure is central to efficient language models. LoRA fine-tuning limits the weight update to a product of two thin matrices, which is a low-rank approximation of the change. Researchers also use SVD to inspect weight matrices and to find how much of a layer's behaviour lives in a few directions. The same question drives both: how much of a large matrix does a small number of directions explain?

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the factorisation A = U Sigma V^T, which factor holds the stretch amounts?",
      "options": ["U", "Sigma", "V^T", "A transposed times A"],
      "answer": 1,
      "explain": "Sigma is the diagonal matrix of singular values, which are the stretch amounts along each axis. U and V are rotations with perpendicular unit columns, and A transposed times A is a different matrix whose eigenvalues are the squared singular values."
    },
    {
      "q": "For the 4 by 2 worked example, the singular values are 4.243 and 2.449. What is the error of the rank-one approximation, measured in the Frobenius norm?",
      "options": ["2.000", "4.243", "6.000", "2.449"],
      "answer": 3,
      "explain": "The error equals the dropped singular value, 2.449, which is the square root of 6. The number 6 is the squared error, not the error itself, and 4.243 is the kept singular value."
    },
    {
      "q": "The explained variance ratios of the centred data are 0.921 and 0.079. What does 0.921 tell you?",
      "options": ["The first principal direction keeps about 92.1 percent of the total variance", "The first singular value is 0.921", "The data are 92.1 percent noise", "The matrix has rank 0.921"],
      "answer": 0,
      "explain": "The ratio is the variance along a direction divided by the total variance, so the first direction holds 92.1 percent. It is not a singular value, which is 5.596 for this data."
    },
    {
      "q": "Why does PCA subtract the mean before taking the SVD?",
      "options": ["So all entries are positive", "So the largest singular value is 1", "So the principal directions pass through the centre of the cloud rather than the origin", "So the matrix becomes square"],
      "answer": 2,
      "explain": "Without centring, the first direction is pulled toward the mean, not the spread of the data. Centring makes the SVD measure variation around the average point, which is what PCA means."
    }
  ]
}
```
