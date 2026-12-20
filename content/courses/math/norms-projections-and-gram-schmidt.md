---
title: "Norms, projections and Gram-Schmidt"
summary: "A norm measures how big a vector is. Projection finds the closest point in a subspace, and Gram-Schmidt builds the perpendicular directions that make that projection easy."
---

Many machine learning questions ask two things: how big is a vector, and what is the nearest point to it in some set of allowed directions? Norms answer the first, and projection answers the second. Gram-Schmidt makes the second practical.

## See the shadow of a point

Drag anywhere on the canvas to move the black point $p$. The blue line passes through the origin. The orange dot is the point on that line closest to $p$, which is the shadow $p$ casts on the line when light falls straight down onto it. The orange segment joining $p$ to its shadow is perpendicular to the line. Watch how the number $t$ changes.

```p5
// @title The closest point on a line is the shadow
// @height 340
// @caption Drag the black point. The orange dot is its closest point on the blue line, and the orange segment meets the line at a right angle.
function sketch(p, size) {
  var S = 60;                       // pixels per unit
  var ux = 0.894, uy = 0.447;       // unit vector along the line
  var px = 2.0, py = 1.5;           // the point p, in units
  function X(x) { return p.width / 2 + x * S; }
  function Y(y) { return p.height / 2 - y * S; }
  function move() {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      px = (p.mouseX - p.width / 2) / S;
      py = (p.height / 2 - p.mouseY) / S;
    }
  }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mousePressed = function () { move(); };
  p.mouseDragged = function () { move(); };
  p.draw = function () {
    p.background(250, 250, 251);
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    for (var i = -6; i <= 6; i++) {
      p.line(X(i), 0, X(i), p.height);
      p.line(0, Y(i), p.width, Y(i));
    }
    // The line through the origin in direction u
    var L = 6;
    p.stroke(36, 70, 216); p.strokeWeight(2.5);
    p.line(X(-L * ux), Y(-L * uy), X(L * ux), Y(L * uy));
    // t = u . p is the signed length of the shadow along the line
    var t = px * ux + py * uy;
    var qx = t * ux, qy = t * uy;
    // The residual p minus its shadow is perpendicular to the line
    p.stroke(255, 79, 31); p.strokeWeight(2);
    p.line(X(px), Y(py), X(qx), Y(qy));
    p.noStroke();
    p.fill(20, 24, 31); p.ellipse(X(px), Y(py), 12, 12);
    p.fill(255, 79, 31); p.ellipse(X(qx), Y(qy), 12, 12);
    p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("t = u . p = " + t.toFixed(2), 12, 10);
    p.text("p = (" + px.toFixed(2) + ", " + py.toFixed(2) + ")", 12, 28);
    p.fill(110, 118, 129);
    p.text("Blue line: span of u. Orange dot: closest point to p on it.", 12, p.height - 26);
  };
}
```

## Norms measure size

A norm gives a vector a non-negative length. For a vector $x = (x_1, \dots, x_n)$, the general $p$-norm is

$$
\|x\|_p = \left( \sum_{i=1}^{n} |x_i|^p \right)^{1/p}
$$

Here $p \ge 1$ is a chosen number, and $|x_i|$ is the absolute value of the $i$-th entry. Setting $p = 1$ gives the **L1 norm**, the sum of absolute values. Setting $p = 2$ gives the **L2 norm**, the ordinary Euclidean length. Taking $p$ large pushes the answer toward the largest single entry.

For $p = (2, 0, 1)$, the L1 norm is $2 + 0 + 1 = 3$, and the L2 norm is $\sqrt{4 + 0 + 1} = \sqrt{5} \approx 2.236$.

A matrix has its own size measure. The **Frobenius norm** of a matrix $A$ treats every entry as one coordinate: it is the square root of the sum of all squared entries, $\|A\|_F = \sqrt{\sum_{i,j} A_{ij}^2}$. Here $A_{ij}$ is the entry in row $i$ and column $j$. It equals the L2 norm of the matrix flattened into one long vector.

### Why norms matter for regularisation

Training a model often means minimising a loss plus a penalty on the weights $w$. The penalty is usually a norm of $w$, and the choice of norm changes what the solution looks like. An L2 penalty, $\lambda \|w\|_2^2$, makes every weight smaller, but few become exactly zero. An L1 penalty, $\lambda \|w\|_1$, tends to set some weights to exactly zero, which gives a sparse model. The reason is geometric. The L1 ball has corners on the axes, and the best fit often touches one of those corners, where a coordinate is zero. The L2 ball is smooth, so the best fit usually lands away from the axes.

## Projection onto a line and a subspace

The shadow in the picture is an orthogonal projection. Let $u$ be a unit vector, meaning its length is 1, and let $p$ be the point. The projection of $p$ onto the line through $u$ is

$$
\operatorname{proj}_u(p) = (u^\top p)\, u
$$

Here $u^\top p$ is the dot product of $u$ and $p$, a single number that gives the signed length of the shadow along the line. Multiplying by $u$ turns that length back into a point. The residual $p - (u^\top p)u$ is perpendicular to $u$, which is what the orange segment shows.

Projection onto a larger subspace works the same way. Suppose the subspace is spanned by the columns of a matrix $A$, and those columns are independent (full column rank). Then the projection of $p$ is

$$
P p = A (A^\top A)^{-1} A^\top p
$$

Here $A^\top A$ is a small square matrix, and $(A^\top A)^{-1}$ is its inverse. The matrix $P$ is the projection matrix. It is invertible only when the columns are independent, because otherwise $A^\top A$ has no inverse. The result $Pp$ is the point in the subspace closest to $p$, and the residual $p - Pp$ is perpendicular to every column of $A$.

## Gram-Schmidt builds perpendicular directions

The formula above needs a matrix inverse. Gram-Schmidt avoids that by building an orthonormal basis, meaning vectors that are perpendicular and have length 1. Start with independent vectors $a_1, a_2, \dots$. Keep the first, scaled to length 1:

$$
q_1 = \frac{a_1}{\|a_1\|_2}
$$

For each later vector, remove the part that points along the earlier $q$'s, then scale what is left. For the second vector,

$$
v_2 = a_2 - (q_1^\top a_2)\, q_1, \qquad q_2 = \frac{v_2}{\|v_2\|_2}
$$

Here $v_2$ is the leftover after removing the shadow of $a_2$ on $q_1$, so it is perpendicular to $q_1$. Continue the same way for every vector.

When the vectors are columns of a matrix $A$, this process is the **QR decomposition**: $A = QR$. The columns of $Q$ are the orthonormal $q$'s, and $R$ is upper triangular. Its entries are the dot products and leftover lengths found along the way. Working with $Q$ is more numerically stable, so libraries prefer it.

## The worked example

Take $a = (1, 1, 0)$ and $b = (1, 0, 1)$ in $\mathbb{R}^3$. Both have length $\sqrt{2}$, and they are not parallel, so they are independent.

1. Normalise $a$. Its length is $\sqrt{2} \approx 1.414$, so $q_1 = (0.707, 0.707, 0)$.
2. Find the shadow of $b$ on $q_1$. The dot product is $q_1^\top b = 1 / \sqrt{2} \approx 0.707$. Subtract $0.707 \, q_1 = (0.5, 0.5, 0)$ from $b$ to get $v_2 = (0.5, -0.5, 1)$.
3. Normalise $v_2$. Its length is $\sqrt{0.25 + 0.25 + 1} = \sqrt{1.5} \approx 1.225$, so $q_2 = (0.408, -0.408, 0.816)$.
4. Check. The dot product $q_1^\top q_2 = 0.707 \cdot 0.408 - 0.707 \cdot 0.408 + 0 = 0$, so the two vectors are perpendicular.

The entries of $R$ are $\sqrt{2}$, $1/\sqrt{2}$ and $\sqrt{1.5}$, so $A = QR$ holds with $R = \begin{pmatrix} 1.414 & 0.707 \\ 0 & 1.225 \end{pmatrix}$.

Now project $p = (2, 0, 1)$ onto the span of $a$ and $b$. The matrix $A$ has columns $a$ and $b$. Then $A^\top A = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$, with inverse $\frac{1}{3}\begin{pmatrix} 2 & -1 \\ -1 & 2 \end{pmatrix}$. Also $A^\top p = (2, 3)$. Multiplying gives coefficients $(1/3, 4/3)$, so the projection is $\frac{1}{3} a + \frac{4}{3} b = (5/3, 1/3, 4/3)$, about $(1.667, 0.333, 1.333)$.

The residual is $p - Pp = (1/3, -1/3, -1/3)$. Its dot products with $a$ and $b$ are both $1/3 - 1/3 = 0$, so it is perpendicular to the whole subspace.

## Try it in Python

This reproduces every number above and checks the orthogonality claims.

```python
import numpy as np

a = np.array([1., 1., 0.])
b = np.array([1., 0., 1.])
p = np.array([2., 0., 1.])

print("L1 norm of p:", np.abs(p).sum())
print("L2 norm of p:", round(np.linalg.norm(p, 2), 3))
print("L3 norm of p:", round(np.linalg.norm(p, 3), 3))
A = np.column_stack([a, b])
print("Frobenius norm of A:", round(np.linalg.norm(A, "fro"), 3))

# Gram-Schmidt
q1 = a / np.linalg.norm(a)
v2 = b - (b @ q1) * q1
q2 = v2 / np.linalg.norm(v2)
print("q1:", np.round(q1, 3))
print("q2:", np.round(q2, 3))
print("q1 . q2:", round(q1 @ q2, 12) + 0.0)

Q = np.column_stack([q1, q2])
R = np.array([[a @ q1, b @ q1], [0., np.linalg.norm(v2)]])
print("R:", np.round(R, 3))
print("Q R equals A:", np.allclose(Q @ R, A))

# Projection onto span(a, b) with the formula P = A (A^T A)^-1 A^T
P = A @ np.linalg.inv(A.T @ A) @ A.T
proj = P @ p
print("projection:", np.round(proj, 3))
resid = p - proj
print("residual:", np.round(resid, 3))
print("residual . a:", round(resid @ a, 12) + 0.0, " residual . b:", round(resid @ b, 12) + 0.0)
print("same projection via Q:", np.allclose(Q @ (Q.T @ p), proj))
```

## Where this shows up in LLMs

Weight decay is an L2 penalty, and some pruning methods use L1 penalties to encourage sparse weights. Researchers also project out a direction from an embedding to test what it encodes, and QR is a standard tool behind least-squares fits.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does an L1 penalty on the weights tend to produce exact zeros, while an L2 penalty usually does not?",
      "options": ["L1 is always larger than L2 for the same vector", "L1 penalises large weights more than small ones", "The L1 ball has corners on the axes, so the best fit often sets a weight to exactly zero", "L1 makes the weight matrix orthogonal"],
      "answer": 2,
      "explain": "The L1 ball is a diamond with corners on the axes, and the best fit often touches a corner, where a coordinate is zero. The L2 ball is smooth, so the fit usually lands away from the axes. The second option is backwards, since L2 penalises large weights more heavily."
    },
    {
      "q": "Using the worked example, which vector is the orthogonal projection of (2, 0, 1) onto the span of a = (1, 1, 0) and b = (1, 0, 1)?",
      "options": ["(5/3, 1/3, 4/3)", "(2, 0, 1)", "(1, 1, 0)", "(4/3, 1/3, 5/3)"],
      "answer": 0,
      "explain": "The coefficients are 1/3 on a and 4/3 on b, giving (5/3, 1/3, 4/3), and the residual is perpendicular to both vectors. The point (2, 0, 1) is not in the span, and (1, 1, 0) is only a, so it ignores b."
    },
    {
      "q": "In a QR decomposition A = QR of a full-column-rank matrix, what is R?",
      "options": ["The identity matrix", "A diagonal matrix of singular values", "Lower triangular with ones on the diagonal", "Upper triangular with positive diagonal entries"],
      "answer": 3,
      "explain": "R is upper triangular because each column of A depends only on the orthonormal vectors up to its own position. Its diagonal entries are the leftover lengths, which are positive for independent columns. A diagonal matrix of singular values belongs to SVD, not QR."
    },
    {
      "q": "What is the Frobenius norm of the matrix A whose columns are a = (1, 1, 0) and b = (1, 0, 1)?",
      "options": ["4", "2", "the square root of 3", "3"],
      "answer": 1,
      "explain": "The squared entries add to 4, so the Frobenius norm is the square root of 4, which is 2. The value 4 is the squared norm, which is the tempting wrong answer, and the square root of 3 ignores one entry."
    }
  ]
}
```
