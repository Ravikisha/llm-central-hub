---
title: "Eigenvectors and what they keep"
summary: "Most vectors change direction under a matrix. The few that only stretch are its eigenvectors, and they reveal what the matrix does."
---

Apply a matrix to an arbitrary vector and you get a vector pointing somewhere new. A few special vectors behave differently: the matrix only makes them longer, shorter or flipped. Those are **eigenvectors**, and the matrix's whole behaviour can be read from them.

## Turn the direction

Drag around the centre of the canvas to turn the orange arrow $\mathbf{v}$. The blue arrow is $A\mathbf{v}$, where it lands after the matrix $A = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$. Watch the angle between them. The two grey lines are the special directions.

```p5
// @title Eigenvector direction under the matrix [[2, 1], [1, 2]]
// @height 360
// @caption Drag around the centre to turn the orange vector. The blue arrow lines up with it only along the two grey lines.
function sketch(p, size) {
  var t = 0.3;
  var S = 36;
  function X(x) { return p.width / 2 + x * S; }
  function Y(y) { return p.height / 2 - y * S; }
  function apply(v) { return { x: 2 * v.x + 1 * v.y, y: 1 * v.x + 2 * v.y }; }
  function arrow(v, r, g, b) {
    var x1 = X(0), y1 = Y(0), x2 = X(v.x), y2 = Y(v.y);
    p.stroke(r, g, b); p.strokeWeight(3); p.line(x1, y1, x2, y2);
    var ang = Math.atan2(y2 - y1, x2 - x1), h = 11;
    p.noStroke(); p.fill(r, g, b);
    p.triangle(x2, y2,
      x2 - h * Math.cos(ang - 0.42), y2 - h * Math.sin(ang - 0.42),
      x2 - h * Math.cos(ang + 0.42), y2 - h * Math.sin(ang + 0.42));
  }
  function pick() { t = Math.atan2(p.height / 2 - p.mouseY, p.mouseX - p.width / 2); }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mousePressed = pick;
  p.mouseDragged = pick;
  p.draw = function () {
    p.background(250, 250, 251);
    p.stroke(20, 24, 31, 40); p.strokeWeight(1);
    p.line(X(-4), Y(-4), X(4), Y(4));
    p.line(X(-4), Y(4), X(4), Y(-4));
    var v = { x: 1.5 * Math.cos(t), y: 1.5 * Math.sin(t) };
    var w = apply(v);
    arrow(w, 36, 70, 216);
    arrow(v, 255, 79, 31);
    var dot = v.x * w.x + v.y * w.y;
    var cross = v.x * w.y - v.y * w.x;
    var angle = Math.atan2(Math.abs(cross), dot) * 180 / Math.PI;
    var stretch = Math.hypot(w.x, w.y) / Math.hypot(v.x, v.y);
    p.noStroke(); p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("Angle between v and Av: " + angle.toFixed(1) + " degrees", 12, 10);
    p.text("Stretch |Av| / |v| = " + stretch.toFixed(2), 12, 30);
    p.fill(110, 118, 129);
    p.text("Grey lines: eigenvectors (1, 1) with eigenvalue 3, and (1, -1) with eigenvalue 1.", 12, p.height - 26);
  };
}
```

## The idea

An **eigenvector** of a matrix $A$ is a non-zero vector that the matrix maps onto its own line. The matrix may stretch it or flip it, but it does not turn it. The stretch factor is the **eigenvalue**.

Along an eigenvector, the matrix acts like a plain number. That is the whole point. A general matrix is hard to picture, but along its eigenvectors it is just scaling. If you can split a vector into eigenvector pieces, you can predict what the matrix does to it.

## The formula

$$
A\mathbf{v} = \lambda \mathbf{v}
$$

Here $A$ is the square matrix, $\mathbf{v}$ is the eigenvector (not the zero vector), and $\lambda$ (the Greek letter lambda) is the eigenvalue, a single number. Rewrite the equation as $(A - \lambda I)\mathbf{v} = \mathbf{0}$, where $I$ is the identity matrix with ones on the diagonal. A non-zero vector can be sent to zero only when the matrix collapses space, which means $\det(A - \lambda I) = 0$.

For our matrix, $A - \lambda I = \begin{pmatrix} 2 - \lambda & 1 \\ 1 & 2 - \lambda \end{pmatrix}$. Taking the determinant gives $(2 - \lambda)^2 - 1 = 0$, which expands to $\lambda^2 - 4\lambda + 3 = 0$, or $(\lambda - 1)(\lambda - 3) = 0$. The eigenvalues are 3 and 1. Once you have an eigenvalue, plug it back into $(A - \lambda I)\mathbf{v} = \mathbf{0}$ to find its direction. For $\lambda = 3$, the first row reads $-v_1 + v_2 = 0$, so $v_1 = v_2$ and $(1, 1)$ is an eigenvector. For $\lambda = 1$, the first row reads $v_1 + v_2 = 0$, so $v_1 = -v_2$ and $(1, -1)$ is an eigenvector. Any non-zero multiple of an eigenvector works too, so $(0.707, 0.707)$ is the unit-length version of $(1, 1)$.

## The worked example

Use $A = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$.

| Vector $\mathbf{v}$ | $A\mathbf{v}$ | Is it an eigenvector? |
|---|---|---|
| $(1, 1)$ | $(2 + 1, 1 + 2) = (3, 3)$ | Yes: $(3, 3) = 3 \cdot (1, 1)$, so $\lambda = 3$ |
| $(1, -1)$ | $(2 - 1, 1 - 2) = (1, -1)$ | Yes: $(1, -1) = 1 \cdot (1, -1)$, so $\lambda = 1$ |
| $(1, 0)$ | $(2, 1)$ | No: $(2, 1)$ is not a multiple of $(1, 0)$ |

Now the useful part. Split $(1, 0)$ into eigenvector pieces: $(1, 0) = \tfrac{1}{2}(1, 1) + \tfrac{1}{2}(1, -1)$. Check: $(0.5 + 0.5, 0.5 - 0.5) = (1, 0)$. Apply $A$ to each piece separately, since $A$ is linear:

$$
A(1,0) = \tfrac{1}{2}\cdot 3\,(1,1) + \tfrac{1}{2}\cdot 1\,(1,-1) = (1.5 + 0.5,\ 1.5 - 0.5) = (2, 1)
$$

That matches the direct product. Now apply $A$ ten times. Each eigen-piece just gets multiplied by its eigenvalue each time, so $A^{10}(1,0) = \tfrac{1}{2}\cdot 3^{10}\,(1,1) + \tfrac{1}{2}\cdot 1^{10}\,(1,-1)$. Since $3^{10} = 59049$, this is $(29524.5 + 0.5,\ 29524.5 - 0.5) = (29525, 29524)$. You did not need to multiply the matrix out ten times.

This same idea gives a simple algorithm called **power iteration** for finding the largest eigenvalue and its direction. Start with a vector that has some component along the dominant eigenvector, multiply by $A$, and divide by the vector's length so the numbers stay manageable. After twenty rounds starting from $(1, 0)$, the eigenvalue-3 piece has grown $3^{20}$ times larger while the eigenvalue-1 piece has not grown at all, so the direction settles at $(0.707, 0.707)$ and the Rayleigh quotient $\mathbf{v}^\top A \mathbf{v}$ returns $3.0$.

## Try it in Python

This checks the table, the eigenvalues, and a short loop called power iteration that finds the dominant eigenvector.

```python
import numpy as np

A = np.array([[2.0, 1.0],
              [1.0, 2.0]])

print("A @ (1, 1):", A @ np.array([1.0, 1.0]))
print("A @ (1, -1):", A @ np.array([1.0, -1.0]))
print("A @ (1, 0):", A @ np.array([1.0, 0.0]))

vals, vecs = np.linalg.eig(A)
print("eigenvalues:", np.sort(vals)[::-1].round(3))

# Power iteration: apply A, rescale, repeat
v = np.array([1.0, 0.0])
for _ in range(20):
    v = A @ v
    v = v / np.linalg.norm(v)
print("dominant direction:", v.round(3))
print("eigenvalue from the direction:", round(float(v @ A @ v), 3))

# Exact power of the matrix applied to (1, 0)
print("A^10 (1, 0):", np.linalg.matrix_power(A, 10) @ np.array([1.0, 0.0]))
```

## Where this shows up in LLMs

Principal component analysis, a standard tool for compressing high-dimensional data, takes the eigenvectors of a covariance matrix. The eigenvectors point along the directions of greatest spread, and the eigenvalues say how much spread each one carries. Eigen-analysis also explains why repeatedly multiplying by a weight matrix can make activations blow up or vanish, which is one reason deep networks need careful initialization and normalization.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What does it mean for v to be an eigenvector of A with eigenvalue 3?",
      "options": ["A times v is v with its length tripled, in the same direction", "A times v is perpendicular to v", "v has length 3", "A is the identity matrix"],
      "answer": 0,
      "explain": "The equation Av = 3v says the output is the same vector scaled by 3. Perpendicular output or a change of direction would break the equation."
    },
    {
      "q": "For A = [[2, 1], [1, 2]], which vector is an eigenvector with eigenvalue 1?",
      "options": ["(1, 0)", "(1, 1)", "(1, -1)", "(2, 1)"],
      "answer": 2,
      "explain": "A times (1, -1) is (1, -1), so the eigenvalue is 1. (1, 1) gives eigenvalue 3, and (1, 0) is not mapped to a multiple of itself."
    },
    {
      "q": "Using the eigen-pieces of (1, 0), what is A^10 applied to (1, 0) for this matrix?",
      "options": ["(29524, 29525)", "(3, 1)", "(59049, 1)", "(29525, 29524)"],
      "answer": 3,
      "explain": "The (1, 1) piece is multiplied by 3 to the power 10, giving 29524.5 in each entry, then the (1, -1) piece adds plus or minus 0.5. The order of the entries matters, so the first entry is the larger one."
    },
    {
      "q": "Why are eigenvectors useful in analysing a matrix?",
      "options": ["They always have length 1", "Along them, the matrix acts as a simple scaling", "They are the rows of the matrix", "They make the determinant zero"],
      "answer": 1,
      "explain": "A general matrix mixes directions, but along an eigenvector it only multiplies by a number. Eigenvectors are not always unit length, and they are not the rows."
    }
  ]
}
```
