---
title: "Diagonalisation and the characteristic polynomial"
summary: "The characteristic polynomial finds eigenvalues, multiplicities decide whether a matrix splits into independent directions, and diagonalisation turns matrix powers into scalar powers."
---

Raising a matrix to the tenth or hundredth power by repeated multiplication is slow and obscures what happens to a vector. Diagonalisation replaces a matrix with a change of basis into its eigenvector directions, where it only stretches each coordinate. This lesson shows how to find those directions using the characteristic polynomial, when the trick fails, and why symmetric matrices always succeed.

For the geometric picture of eigenvalues and eigenvectors, read [Eigenvectors and what they keep](/courses/math/eigenvectors) first.

## Watch roots and directions split

Drag left and right across the canvas to change the bottom-left entry $c$ of $M(c) = \begin{pmatrix} 2 & 1 \\ c & 2 \end{pmatrix}$. The left panel plots the characteristic polynomial $p(\lambda) = (\lambda - 2)^2 - c$, with real roots marked in orange. The right panel shows the corresponding eigenvector directions. Watch what happens when $c$ hits $0$, when $c$ goes negative, and when $c$ reaches $1$ (symmetric).

```p5
// @title Characteristic polynomial and eigenvectors of [[2, 1], [c, 2]]
// @height 360
// @caption Drag left or right to vary c from -1 to 1. Compare c = 1 (symmetric), c = 0 (defective) and c < 0 (complex roots).
function sketch(p, size) {
  var c = 1.0;
  function setC() {
    if (p.mouseX < 0 || p.mouseX > p.width || p.mouseY < 0 || p.mouseY > p.height) return;
    var raw = p.map(p.mouseX, 24, p.width - 24, -1, 1);
    c = Math.max(-1, Math.min(1, raw));
    if (Math.abs(c) < 0.05) c = 0;
    if (c > 0.96) c = 1;
  }
  function arrow(cx, cy, dx, dy, len, r, g, b) {
    var m = Math.hypot(dx, dy);
    if (m < 1e-6) return;
    var x2 = cx + (dx / m) * len;
    var y2 = cy - (dy / m) * len;
    p.stroke(r, g, b); p.strokeWeight(3); p.line(cx, cy, x2, y2);
    var ang = Math.atan2(y2 - cy, x2 - cx), h = 9;
    p.noStroke(); p.fill(r, g, b);
    p.triangle(x2, y2,
      x2 - h * Math.cos(ang - 0.42), y2 - h * Math.sin(ang - 0.42),
      x2 - h * Math.cos(ang + 0.42), y2 - h * Math.sin(ang + 0.42));
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { setC(); };
  p.mouseDragged = function () { setC(); };
  p.draw = function () {
    p.background(250, 250, 251);
    var mid = p.width * 0.5;
    var topY = 66, botY = p.height - 56;
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(mid, topY - 10, mid, botY + 8);
    // Left panel: characteristic polynomial p(lambda) = (lambda - 2)^2 - c
    var lL = 34, lR = mid - 22;
    function pX(lam) { return p.map(lam, 0, 4, lL, lR); }
    function pY(val) { return p.map(val, -1.5, 2.5, botY, topY); }
    p.stroke(20, 24, 31, 30);
    p.line(lL, pY(0), lR, pY(0));
    p.line(pX(2), topY, pX(2), botY);
    p.stroke(20, 24, 31); p.strokeWeight(1.2);
    p.line(lL, pY(0), lR, pY(0));
    p.noFill(); p.stroke(36, 70, 216); p.strokeWeight(2.5);
    p.beginShape();
    for (var lam = 0.3; lam <= 3.7; lam += 0.05) {
      var val = (lam - 2) * (lam - 2) - c;
      if (val <= 2.5 && val >= -1.5) p.vertex(pX(lam), pY(val));
    }
    p.endShape();
    if (c > 0) {
      var r1 = 2 - Math.sqrt(c), r2 = 2 + Math.sqrt(c);
      p.noStroke(); p.fill(255, 79, 31);
      p.circle(pX(r1), pY(0), 9);
      p.circle(pX(r2), pY(0), 9);
    } else if (c === 0) {
      p.noStroke(); p.fill(255, 79, 31);
      p.circle(pX(2), pY(0), 11);
    }
    // Right panel: real eigenvector directions
    var rcx = mid + (p.width - mid) * 0.5;
    var rcy = (topY + botY) * 0.5;
    var rad = Math.min((p.width - mid) * 0.34, (botY - topY) * 0.42);
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.noFill(); p.circle(rcx, rcy, rad * 2);
    p.line(rcx - rad * 1.15, rcy, rcx + rad * 1.15, rcy);
    p.line(rcx, rcy - rad * 1.15, rcx, rcy + rad * 1.15);
    var status = "";
    if (c > 0) {
      var s = Math.sqrt(c);
      arrow(rcx, rcy, 1, s, rad, 14, 140, 122);
      arrow(rcx, rcy, 1, -s, rad, 255, 79, 31);
      var angDeg = Math.acos((1 - c) / (1 + c)) * 180 / Math.PI;
      status = (c === 1 ? "Symmetric: orthogonal (" : "Diagonalisable (angle ") + angDeg.toFixed(0) + " deg)";
    } else if (c === 0) {
      arrow(rcx, rcy, 1, 0, rad, 14, 140, 122);
      status = "Defective: AM=2, GM=1 (fails)";
    } else {
      status = "No real roots: complex eigenvalues";
    }
    // Labels and bottom slider bar
    p.noStroke(); p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("M = [[2, 1], [" + c.toFixed(2) + ", 2]]", 16, 12);
    p.fill(c > 0 ? 14 : 255, c > 0 ? 140 : 79, c > 0 ? 122 : 31);
    p.text(status, 16, 32);
    p.fill(110, 118, 129); p.textAlign(p.LEFT, p.TOP);
    p.text("p(lambda) = (lambda - 2)^2 - c", lL, topY - 16);
    p.textAlign(p.CENTER, p.TOP);
    p.text("Eigenvector directions", rcx, topY - 16);
    var barL = 24, barR = p.width - 24, barY = p.height - 26;
    p.stroke(20, 24, 31, 30); p.strokeWeight(4); p.line(barL, barY, barR, barY);
    var knobX = p.map(c, -1, 1, barL, barR);
    p.noStroke(); p.fill(36, 70, 216); p.circle(knobX, barY, 12);
    p.fill(110, 118, 129); p.textAlign(p.LEFT, p.BOTTOM);
    p.text("c = -1", barL, barY - 8);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("c = 1", barR, barY - 8);
  };
}
```

## Characteristic polynomial

An eigenvalue $\lambda$ of a square matrix $A \in \mathbb{R}^{n \times n}$ satisfies $(A - \lambda I)\mathbf{v} = \mathbf{0}$ for some non-zero vector $\mathbf{v}$. That happens if and only if $A - \lambda I$ is singular, so its determinant is zero. The **characteristic polynomial** is

$$
p_A(\lambda) = \det(A - \lambda I)
$$

Here $I$ is the $n \times n$ identity matrix and $\lambda$ is a scalar variable. Expanding the determinant produces a polynomial of degree $n$ whose roots are the eigenvalues of $A$. For any $2 \times 2$ matrix, this always takes the form

$$
p_A(\lambda) = \lambda^2 - \operatorname{tr}(A)\,\lambda + \det(A)
$$

Here $\operatorname{tr}(A) = A_{11} + A_{22}$ is the trace (sum of diagonal entries) and $\det(A)$ is the determinant. In general, over $\mathbb{C}$ the sum of eigenvalues (counted with multiplicity) equals $\operatorname{tr}(A)$ and their product equals $\det(A)$.

## Algebraic and geometric multiplicity

A root can repeat, and the number of eigenvectors it produces may fall short of how many times it repeats. Two integers track this for each eigenvalue $\lambda$:

- **Algebraic multiplicity**, $\operatorname{AM}(\lambda)$: how many times $\lambda$ appears as a root of $p_A(t) = \det(A - tI)$, i.e. the highest power of $(t - \lambda)$ dividing $p_A(t)$.
- **Geometric multiplicity**, $\operatorname{GM}(\lambda)$: the dimension of the eigenspace $\ker(A - \lambda I)$, the number of linearly independent eigenvectors for $\lambda$ (see [Vector spaces, basis and linear independence](/courses/math/vector-spaces-basis-and-independence)).

For every eigenvalue of a square matrix,

$$
1 \le \operatorname{GM}(\lambda) \le \operatorname{AM}(\lambda)
$$

Here $\operatorname{GM}(\lambda) \ge 1$ because every eigenvalue has a non-zero eigenvector. When $\operatorname{GM}(\lambda) < \operatorname{AM}(\lambda)$, the matrix is **defective**.

## Diagonalisation

A square matrix $A \in \mathbb{R}^{n \times n}$ is **diagonalisable** over $\mathbb{R}$ if an invertible matrix $P$ and a diagonal matrix $D$ in $\mathbb{R}^{n \times n}$ satisfy

$$
A = P D P^{-1}
$$

Here the columns of $P$ are $n$ linearly independent eigenvectors of $A$, and $D$ holds their matching eigenvalues on the diagonal. Reading right to left: $P^{-1}$ moves into the eigenbasis, $D$ scales each coordinate, and $P$ moves back.

**Diagonalisability theorem.** An $n \times n$ matrix $A$ is diagonalisable over a field $F$ ($\mathbb{R}$ or $\mathbb{C}$) if and only if $p_A$ splits into linear factors over $F$ and $\operatorname{GM}(\lambda) = \operatorname{AM}(\lambda)$ for every eigenvalue $\lambda$. Equivalently, $F^n$ has a basis of $n$ eigenvectors of $A$. In particular, $n$ distinct eigenvalues in $F$ guarantee diagonalisability (since each $\operatorname{AM} = \operatorname{GM} = 1$).

## When it fails

Diagonalisation fails over $\mathbb{R}$ in two ways, both shown in the sketch:

- **Defective matrix.** The shear $S = \begin{pmatrix} 2 & 1 \\ 0 & 2 \end{pmatrix}$ ($c = 0$) has $p_S(\lambda) = (2 - \lambda)^2$, so $\operatorname{AM}(2) = 2$. Yet $S - 2I = \begin{pmatrix} 0 & 1 \\ 0 & 0 \end{pmatrix}$ has rank $1$, giving $\operatorname{GM}(2) = 2 - 1 = 1 < 2$ by rank-nullity. It fails over both $\mathbb{R}$ and $\mathbb{C}$.
- **No real eigenvalues.** The quarter-turn $R = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}$ has $p_R(\lambda) = \lambda^2 + 1$, with roots $\pm i \notin \mathbb{R}$. It fails over $\mathbb{R}$, though it diagonalises over $\mathbb{C}$ because $\pm i$ are distinct.

For defective matrices over $\mathbb{C}$, the closest analogue is the Jordan normal form, which allows $1$s on the superdiagonal inside defective blocks.

## Matrix powers

When $A = P D P^{-1}$, inner pairs $P^{-1} P = I$ cancel. For any integer $k \ge 1$,

$$
A^k = (P D P^{-1})^k = P D^k P^{-1}
$$

Here $D^k$ raises each diagonal entry to the $k$-th power (and holds for $k < 0$ if all eigenvalues are non-zero). If $|\lambda_1| > |\lambda_2| \ge \dots \ge |\lambda_n|$, then $A^k$ is dominated by the $\lambda_1^k$ mode.

## Symmetric case

General diagonalisable matrices can have non-orthogonal eigenvectors. Real symmetric matrices ($B^\top = B$) do not.

**Real spectral theorem.** Every real symmetric matrix $B \in \mathbb{R}^{n \times n}$ has only real eigenvalues, orthogonal eigenvectors for distinct eigenvalues ($\mathbf{q}_i^\top \mathbf{q}_j = 0$), and $\operatorname{GM}(\lambda) = \operatorname{AM}(\lambda)$ for every $\lambda$. Thus there exist an **orthogonal** matrix $Q$ ($Q^\top Q = I$, so $Q^{-1} = Q^\top$) and a real diagonal $\Lambda$ with

$$
B = Q \Lambda Q^\top
$$

Here the columns of $Q$ are orthonormal eigenvectors and $\Lambda$ holds the real eigenvalues. No matrix inverse is needed. At $c = 1$ in the sketch, the two eigenvectors meet at $90^\circ$.

## The worked example

Consider three illustrative $2 \times 2$ matrices.

**Diagonalisable non-symmetric:** $A = \begin{pmatrix} 4 & 1 \\ 2 & 3 \end{pmatrix}$. Since $\operatorname{tr}(A) = 7$ and $\det(A) = 10$, $p_A(\lambda) = \lambda^2 - 7\lambda + 10 = (\lambda - 5)(\lambda - 2)$. For $\lambda_1 = 5$, $(A - 5I)\mathbf{v} = \mathbf{0}$ yields $\mathbf{p}_1 = (1, 1)^\top$; for $\lambda_2 = 2$, $\mathbf{p}_2 = (1, -2)^\top$. Note $\mathbf{p}_1 \cdot \mathbf{p}_2 = -1 \neq 0$ (independent, not orthogonal). Putting $P = \begin{pmatrix} 1 & 1 \\ 1 & -2 \end{pmatrix}$ gives $\det(P) = -3$ and $P^{-1} = \frac{1}{3}\begin{pmatrix} 2 & 1 \\ 1 & -1 \end{pmatrix}$. With $5^4 = 625$ and $2^4 = 16$:

$$
A^4 = P D^4 P^{-1} = \frac{1}{3}\begin{pmatrix} 1 & 1 \\ 1 & -2 \end{pmatrix}\begin{pmatrix} 625 & 0 \\ 0 & 16 \end{pmatrix}\begin{pmatrix} 2 & 1 \\ 1 & -1 \end{pmatrix} = \begin{pmatrix} 422 & 203 \\ 406 & 219 \end{pmatrix}
$$

**Defective:** $S = \begin{pmatrix} 2 & 1 \\ 0 & 2 \end{pmatrix}$ has $\operatorname{AM}(2) = 2$ and $\operatorname{GM}(2) = 1$, so it cannot diagonalise. Direct multiplication gives $S^4 = \begin{pmatrix} 16 & 32 \\ 0 & 16 \end{pmatrix}$.

**Symmetric:** $B = \begin{pmatrix} 2 & 2 \\ 2 & -1 \end{pmatrix}$ has $p_B(\lambda) = \lambda^2 - \lambda - 6 = (\lambda - 3)(\lambda + 2)$. Unit eigenvectors $\mathbf{q}_1 = \frac{1}{\sqrt{5}}(2, 1)^\top \approx (0.894, 0.447)^\top$ and $\mathbf{q}_2 = \frac{1}{\sqrt{5}}(1, -2)^\top \approx (0.447, -0.894)^\top$ satisfy $\mathbf{q}_1 \cdot \mathbf{q}_2 = 0$, giving $B = Q \Lambda Q^\top$ (negating a unit vector keeps the same line).

## Try it in Python

This reproduces every matrix, polynomial coefficient, power and orthogonality check above.

```python
import numpy as np

A = np.array([[4.0, 1.0],
              [2.0, 3.0]])
print("A trace:", round(float(np.trace(A)), 3), "det:", round(float(np.linalg.det(A)), 3))
print("char poly coeffs (l^2, l, 1):", np.round(np.poly(A), 3))

P = np.array([[1.0, 1.0],
              [1.0, -2.0]])
P_inv = np.linalg.inv(P)
D = np.diag([5.0, 2.0])
print("P^-1:")
print(np.round(P_inv, 3))
print("P D P^-1 equals A:", np.allclose(P @ D @ P_inv, A))
print("p1 . p2:", round(float(P[:, 0] @ P[:, 1]), 3))

A4_direct = np.linalg.matrix_power(A, 4)
A4_diag = P @ np.diag([5.0 ** 4, 2.0 ** 4]) @ P_inv
print("A^4 direct:")
print(np.round(A4_direct, 3))
print("A^4 via PDP^-1 equals direct:", np.allclose(A4_diag, A4_direct))

S = np.array([[2.0, 1.0],
              [0.0, 2.0]])
s_rank = int(np.linalg.matrix_rank(S - 2.0 * np.eye(2)))
print("S char poly coeffs:", np.round(np.poly(S), 3))
print("S rank(S - 2I):", s_rank, "GM(2):", 2 - s_rank, "AM(2): 2")
print("S^4:")
print(np.round(np.linalg.matrix_power(S, 4), 3))

R = np.array([[0.0, -1.0],
              [1.0, 0.0]])
print("R char poly coeffs:", np.round(np.poly(R), 3))
print("R complex eigenvalues:", np.linalg.eigvals(R))

B = np.array([[2.0, 2.0],
              [2.0, -1.0]])
b_vals, b_vecs = np.linalg.eigh(B)
order = np.argsort(b_vals)[::-1]
b_vals = b_vals[order]
Q = b_vecs[:, order]
print("B eigenvalues:", np.round(b_vals, 3))
print("Q columns (orthonormal):")
print(np.round(Q, 3))
print("Q^T Q equals I:", np.allclose(Q.T @ Q, np.eye(2)))
print("Q Lam Q^T equals B:", np.allclose(Q @ np.diag(b_vals) @ Q.T, B))
print("q1 . q2:", round(float(Q[:, 0] @ Q[:, 1]), 6) + 0.0)
```

## Where this shows up in AI and LLMs

Covariance matrices and Hessian matrices of smooth losses are real symmetric, so the spectral theorem guarantees an orthogonal eigenbasis with real eigenvalues; that underpins principal component analysis and curvature analysis of training dynamics (see [Positive definite matrices and covariance](/courses/math/positive-definite-and-covariance)). Matrix powers explain exploding and vanishing gradients in recurrent layers and state-space models, where repeated application of a transition matrix scales each mode by $\lambda_i^k$ (or grows polynomially in defective blocks). Modern linear-time sequence models often parameterise transition matrices diagonally so powers over long contexts stay cheap and stable.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "For the 2 x 2 matrix A = [[4, 1], [2, 3]], what is its characteristic polynomial?",
      "options": [
        "lambda^2 - 7*lambda + 10",
        "lambda^2 + 7*lambda + 10",
        "lambda^2 - 10*lambda + 7",
        "lambda^2 - 7*lambda + 12"
      ],
      "answer": 0,
      "explain": "For any 2 x 2 matrix, p(lambda) = lambda^2 - tr(A)*lambda + det(A). Here tr(A) = 4 + 3 = 7 and det(A) = 12 - 2 = 10, giving (lambda - 5)(lambda - 2)."
    },
    {
      "q": "Why does the shear matrix S = [[2, 1], [0, 2]] fail to diagonalise?",
      "options": [
        "Its determinant is zero",
        "Its eigenvalues are complex",
        "Its eigenvalue 2 has algebraic multiplicity 2 but geometric multiplicity 1",
        "It is not symmetric"
      ],
      "answer": 2,
      "explain": "S - 2I has rank 1, leaving only a 1-dimensional eigenspace even though lambda = 2 is a double root. Non-symmetric matrices can still diagonalise (like A above), and det(S) = 4 is non-zero."
    },
    {
      "q": "Using the diagonalisation of A in the worked example, what is the top-left entry of A^4?",
      "options": [
        "625",
        "422",
        "256",
        "219"
      ],
      "answer": 1,
      "explain": "Computing P D^4 P^-1 gives (2 * 625 + 1 * 16) / 3 = 1266 / 3 = 422. The value 625 is 5^4 alone, ignoring the basis change and the eigenvalue 2."
    },
    {
      "q": "Which extra guarantee does the real spectral theorem give for a real symmetric matrix B = B^T?",
      "options": [
        "All eigenvalues of B are positive",
        "B is always invertible",
        "All eigenvalues of B are distinct",
        "B has real eigenvalues and an orthonormal basis of eigenvectors (Q^-1 = Q^T)"
      ],
      "answer": 3,
      "explain": "Real symmetric matrices always diagonalise orthogonally with real eigenvalues. Eigenvalues can still be zero, negative or repeated (for example, the identity matrix is symmetric with repeated eigenvalue 1)."
    }
  ]
}
```
