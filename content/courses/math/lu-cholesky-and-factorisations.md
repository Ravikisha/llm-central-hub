---
title: "LU, Cholesky and matrix factorisations"
summary: "Factoring a matrix into triangular pieces turns slow linear solves into two quick substitutions, and Cholesky halves the work for symmetric positive definite systems."
---

Solving a linear system $A\mathbf{x} = \mathbf{b}$ by forming the matrix inverse $A^{-1}$ is slow and often amplifies rounding errors. A better strategy is to split $A$ into simple triangular factors. Once a matrix is factored, solving for any new right-hand side takes only two fast passes of substitution.

Drag left and right in the sketch below to change the off-diagonal entry $a$ of the symmetric matrix $S = \begin{bmatrix} 4 & a \\ a & 4 \end{bmatrix}$. The cobalt ellipse shows how $S$ stretches the unit circle. The lower-right pivot $d_2 = 4 - a^2/4$ shrinks as $|a|$ grows, and Cholesky stops working when $d_2$ drops to zero or below.

```p5
// @title Cholesky pivot and ellipse geometry
// @height 340
// @caption Drag left and right to change the off-diagonal entry a. Watch the second pivot shrink to zero at a = 4 or -4.
function sketch(p, size) {
  var a = 2.0;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      a = p.constrain(p.map(p.mouseX, 40, p.width - 40, -4.4, 4.4), -4.4, 4.4);
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var cx = p.width * 0.34;
    var cy = p.height * 0.52;
    var scale = 18;
    var d2 = 4.0 - (a * a) / 4.0;
    var valid = d2 > 0.001;

    // Axes and faint grid
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(24, cy, p.width * 0.62, cy);
    p.line(cx, 36, cx, p.height - 28);
    p.noFill();
    p.circle(cx, cy, scale * 2);

    // Transformed unit circle: S * [cos t, sin t]
    p.stroke(valid ? 36 : 255, valid ? 70 : 79, valid ? 216 : 31);
    p.strokeWeight(2.5);
    p.beginShape();
    for (var i = 0; i <= 72; i++) {
      var t = (i / 72) * p.TWO_PI;
      var ux = Math.cos(t), uy = Math.sin(t);
      var vx = 4.0 * ux + a * uy;
      var vy = a * ux + 4.0 * uy;
      p.vertex(cx + vx * scale, cy - vy * scale);
    }
    p.endShape(p.CLOSE);

    // Readout and pivot bar on the right
    var rx = p.width * 0.66;
    p.noStroke();
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("a = " + a.toFixed(2), rx, 44);
    p.fill(110, 118, 129);
    p.text("l11 = 2.00", rx, 72);
    p.text("l21 = " + (a / 2).toFixed(2), rx, 94);
    p.fill(valid ? 14 : 255, valid ? 140 : 79, valid ? 122 : 31);
    p.text("pivot d2 = " + d2.toFixed(2), rx, 122);
    p.text(valid ? "l22 = " + Math.sqrt(d2).toFixed(2) : "Cholesky fails (d2 <= 0)", rx, 146);

    // Pivot bar
    var bx = rx, by = 190, bw = p.width - rx - 28, bh = 18;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.fill(250, 250, 251);
    p.rect(bx, by, bw, bh);
    var zeroX = bx + bw * 0.25;
    p.stroke(20, 24, 31);
    p.line(zeroX, by - 4, zeroX, by + bh + 4);
    var fillW = p.constrain(p.map(d2, -1.33, 4.0, bx, bx + bw), bx, bx + bw) - zeroX;
    p.noStroke();
    p.fill(valid ? 14 : 255, valid ? 140 : 79, valid ? 122 : 31);
    if (fillW >= 0) { p.rect(zeroX, by + 2, fillW, bh - 4); }
    else { p.rect(zeroX + fillW, by + 2, -fillW, bh - 4); }
    p.fill(110, 118, 129);
    p.text("0", zeroX - 3, by + bh + 8);
    p.text("4", bx + bw - 8, by + bh + 8);
    p.text("Drag horizontally to vary a", 24, p.height - 24);
  };
}
```

## The idea

A triangular matrix has zeros everywhere above or below its main diagonal. Solving a triangular system needs no elimination at all. For a lower triangular matrix $L$, you read the first unknown straight from row one, plug it into row two to get the second unknown, and walk downward (forward substitution). For an upper triangular matrix $U$, you walk upward from the bottom row (back substitution).

Matrix factorisation breaks a general square matrix $A$ into triangular pieces before solving. Gaussian elimination records the row multipliers inside $L$ and leaves the reduced row-echelon form in $U$, giving $A = LU$. When a pivot on the diagonal is zero or very small, rows are swapped first using a permutation matrix $P$, producing $PA = LU$. That version is called LU with partial pivoting, and it is the standard solver for general square systems.

When the matrix $S$ is symmetric ($S = S^\top$) and positive definite (every nonzero vector satisfies $\mathbf{x}^\top S \mathbf{x} > 0$), you do not need two distinct factors. Cholesky factorisation splits $S$ into a lower triangular matrix $L$ multiplied by its own transpose. It requires roughly half the floating-point work of LU and needs no row pivoting, because all pivots stay strictly positive. In fact, attempting a Cholesky factorisation is one of the fastest numerical tests for whether a matrix is positive definite.

## The formulas

For a general square matrix $A$ with row permutation $P$:

$$
P A = L U
$$

Here $P$ is a permutation matrix whose rows reorder $A$, $L$ is unit lower triangular (ones on the diagonal, zeros above), and $U$ is upper triangular (zeros below the diagonal). To solve $A\mathbf{x} = \mathbf{b}$, first solve $L\mathbf{y} = P\mathbf{b}$ by forward substitution, then solve $U\mathbf{x} = \mathbf{y}$ by back substitution.

For a symmetric positive definite matrix $S$:

$$
S = L L^{\top}
$$

Here $L$ is lower triangular with strictly positive diagonal entries. Entry by entry, the diagonal elements use $L_{ii} = \sqrt{S_{ii} - \sum_{k=1}^{i-1} L_{ik}^2}$, and entries below the diagonal use $L_{ij} = \frac{1}{L_{jj}}\left(S_{ij} - \sum_{k=1}^{j-1} L_{ik} L_{jk}\right)$ for $i > j$. The square root explains the failure in the sketch: if the quantity inside ever drops to zero or below, no real $L$ exists.

A third common factorisation, $A = QR$, splits a tall or square matrix into an orthogonal matrix $Q$ ($Q^\top Q = I$) and an upper triangular matrix $R$. It costs more arithmetic than LU, yet preserves vector lengths and handles rectangular least-squares problems directly.

## The worked example

First, factor a $3 \times 3$ matrix without row swaps:

$$
A = \begin{bmatrix} 2 & 1 & 1 \\ 4 & 3 & 3 \\ 8 & 7 & 9 \end{bmatrix}, \quad \mathbf{b} = \begin{bmatrix} 4 \\ 10 \\ 24 \end{bmatrix}
$$

Subtract $2$ times row one from row two, and $4$ times row one from row three. That stores multipliers $2$ and $4$ in column one of $L$ and turns rows two and three into $[0, 1, 1]$ and $[0, 3, 5]$. Next, subtract $3$ times the new row two from row three, storing multiplier $3$ in $L_{32}$ and leaving $[0, 0, 2]$. This gives:

$$
L = \begin{bmatrix} 1 & 0 & 0 \\ 2 & 1 & 0 \\ 4 & 3 & 1 \end{bmatrix}, \quad U = \begin{bmatrix} 2 & 1 & 1 \\ 0 & 1 & 1 \\ 0 & 0 & 2 \end{bmatrix}
$$

To solve $A\mathbf{x} = \mathbf{b}$, run forward substitution on $L\mathbf{y} = \mathbf{b}$: $y_1 = 4$, then $2(4) + y_2 = 10$ gives $y_2 = 2$, and $4(4) + 3(2) + y_3 = 24$ gives $y_3 = 2$. Next run back substitution on $U\mathbf{x} = \mathbf{y}$: $2x_3 = 2$ gives $x_3 = 1$, then $x_2 + 1 = 2$ gives $x_2 = 1$, and $2x_1 + 1 + 1 = 4$ gives $x_1 = 1$.

Now take a symmetric positive definite matrix $S$ with $\mathbf{b}_S = [4, 17, 9]^\top$:

$$
S = \begin{bmatrix} 4 & 2 & -2 \\ 2 & 10 & 5 \\ -2 & 5 & 6 \end{bmatrix}
$$

Compute $L$ column by column. First, $L_{11} = \sqrt{4} = 2$, then $L_{21} = 2/2 = 1$ and $L_{31} = -2/2 = -1$. In column two, $L_{22} = \sqrt{10 - 1^2} = 3$ and $L_{32} = (5 - (-1)(1))/3 = 2$. Finally, $L_{33} = \sqrt{6 - (-1)^2 - 2^2} = \sqrt{1} = 1$. Forward substitution on $L\mathbf{y} = \mathbf{b}_S$ yields $\mathbf{y} = [2, 5, 1]^\top$, and back substitution on $L^\top \mathbf{x} = \mathbf{y}$ yields $\mathbf{x} = [1, 1, 1]^\top$.

Notice how Cholesky also gives the determinant for free: $\det(S) = \det(L)^2 = (2 \cdot 3 \cdot 1)^2 = 36$, and its log-determinant is $2(\ln 2 + \ln 3 + \ln 1)$.

## Code

This script verifies both factorisations and solves both systems by substitution, matching every number above.

```python
import numpy as np

# 1. LU factorisation and two-step solve
A = np.array([[2.0, 1.0, 1.0],
              [4.0, 3.0, 3.0],
              [8.0, 7.0, 9.0]])
L_lu = np.array([[1.0, 0.0, 0.0],
                 [2.0, 1.0, 0.0],
                 [4.0, 3.0, 1.0]])
U_lu = np.array([[2.0, 1.0, 1.0],
                 [0.0, 1.0, 1.0],
                 [0.0, 0.0, 2.0]])
b_lu = np.array([4.0, 10.0, 24.0])

print("LU == A:", np.allclose(L_lu @ U_lu, A))
y_lu = np.linalg.solve(L_lu, b_lu)
x_lu = np.linalg.solve(U_lu, y_lu)
print("LU y:", y_lu.round(3))
print("LU x:", x_lu.round(3))

# 2. Cholesky factorisation and two-step solve
S = np.array([[4.0, 2.0, -2.0],
              [2.0, 10.0, 5.0],
              [-2.0, 5.0, 6.0]])
b_s = np.array([4.0, 17.0, 9.0])

L_chol = np.linalg.cholesky(S)
print("Cholesky L:\n", L_chol.round(3))
y_s = np.linalg.solve(L_chol, b_s)
x_s = np.linalg.solve(L_chol.T, y_s)
print("Cholesky y:", y_s.round(3))
print("Cholesky x:", x_s.round(3))
print("det(S):", round(np.prod(np.diag(L_chol)) ** 2, 3))

# 3. 2x2 sketch pivot values
for a in [0.0, 2.0, 3.5, 4.0]:
    d2 = 4.0 - a * a / 4.0
    print(f"a={a}: l21={a/2:.3f}, d2={d2:.3f}")
```

## Where this shows up in LLMs

Large language models rarely solve dense systems over millions of weights directly, yet triangular factorisations remain standard inside smaller linear solves. Second-order optimisers and natural-gradient approximations invert small covariance factors with Cholesky instead of explicit matrix inversion. Calibration layers, Gaussian process surrogates and Bayesian uncertainty probes also rely on Cholesky to sample correlated noise and evaluate log-determinants stably.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why do numerical libraries solve Ax = b with LU or Cholesky instead of forming A^-1 explicitly?",
      "options": [
        "Matrix inverses do not exist for 3x3 matrices",
        "Factoring and substituting is faster and avoids amplifying rounding errors",
        "Triangular matrices can only hold integers",
        "LU works even when b has different dimensions from A"
      ],
      "answer": 1,
      "explain": "Explicit inversion requires extra arithmetic and can lose numerical accuracy. Forward and back substitution on triangular factors is both quicker and better behaved."
    },
    {
      "q": "In the Cholesky worked example, what is the value of the entry L_32?",
      "options": ["2", "3", "5", "-1"],
      "answer": 0,
      "explain": "After finding L_21 = 1, L_31 = -1 and L_22 = 3, the formula gives (S_32 - L_31 * L_21) / L_22 = (5 - (-1)(1)) / 3 = 6 / 3 = 2."
    },
    {
      "q": "In the interactive sketch, what happens to the symmetric matrix S = [[4, a], [a, 4]] when a = 4?",
      "options": [
        "The factor L becomes the identity matrix",
        "All entries of L become negative",
        "The second pivot d2 becomes 0, so Cholesky breaks down",
        "The matrix becomes orthogonal"
      ],
      "answer": 2,
      "explain": "At a = 4, d2 = 4 - 16/4 = 0, so the matrix is only positive semi-definite and has no strictly positive diagonal Cholesky factor."
    },
    {
      "q": "Which condition lets you replace LU with Cholesky factorisation?",
      "options": [
        "A is rectangular with more rows than columns",
        "A has only non-negative entries",
        "A has determinant equal to 1",
        "A is symmetric and positive definite"
      ],
      "answer": 3,
      "explain": "Cholesky requires symmetry (S = S^T) and positive definiteness (x^T S x > 0 for nonzero x). Non-negative entries or unit determinant do not guarantee real square roots at every pivot."
    }
  ]
}
```
