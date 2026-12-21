---
title: "Kronecker products and tensor contractions"
summary: "The Kronecker product builds a large structured matrix from two small ones, turning matrix equations and second-order curvature blocks into compact, tractable computations."
---

A single linear layer maps a vector of size $d$ to a vector of size $d$ using a matrix with $d^2$ weights. If you ask how two of those weight entries co-vary, you suddenly face a $d^2 \times d^2$ matrix, which becomes impossible to store as soon as $d$ grows into the thousands. Kronecker products let you build and manipulate huge structured matrices by keeping only two tiny factors.

Click any of the four cells inside matrix $A$ in the sketch below. The corresponding $2 \times 2$ block inside the $4 \times 4$ product $A \otimes B$ lights up in cobalt, showing that every entry $a_{ij}$ stamps out a scaled copy $a_{ij} B$.

```p5
// @title Block structure of the Kronecker product A kron B
// @height 340
// @caption Click a cell in matrix A on the left to highlight its scaled copy of B inside the 4x4 result.
function sketch(p, size) {
  var A = [[1, 2], [3, 0]], B = [[2, -1], [0, 4]];
  var selR = 0, selC = 1, cellA = 54, cellB = 40, cellK = 44;
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  function layout() {
    var gapOp = 34, gapEq = 46;
    var totalW = cellA * 2 + gapOp + cellB * 2 + gapEq + cellK * 4;
    var ax = (p.width - totalW) / 2, ay = 86;
    var bx = ax + cellA * 2 + gapOp;
    return { ax: ax, ay: ay, bx: bx, by: 100, kx: bx + cellB * 2 + gapEq, ky: 68 };
  }
  p.mousePressed = function () {
    var L = layout();
    for (var r = 0; r < 2; r++) {
      for (var c = 0; c < 2; c++) {
        var x = L.ax + c * cellA, y = L.ay + r * cellA;
        if (p.mouseX >= x && p.mouseX <= x + cellA && p.mouseY >= y && p.mouseY <= y + cellA) {
          selR = r; selC = c;
        }
      }
    }
  };
  function drawCell(x, y, s, val, fR, fG, fB, tR, tG, tB, sA) {
    p.stroke(20, 24, 31, sA); p.strokeWeight(1); p.fill(fR, fG, fB);
    p.rect(x, y, s, s);
    p.noStroke(); p.fill(tR, tG, tB); p.textAlign(p.CENTER, p.CENTER);
    p.text(String(val), x + s / 2, y + s / 2);
  }
  p.draw = function () {
    p.background(250, 250, 251); p.textSize(13);
    var L = layout();
    p.fill(110, 118, 129); p.textAlign(p.CENTER, p.BOTTOM);
    p.text("Matrix A (click)", L.ax + cellA, L.ay - 12);
    p.text("Matrix B", L.bx + cellB, L.by - 12);
    p.text("A kron B (4x4)", L.kx + cellK * 2, L.ky - 12);
    for (var r = 0; r < 2; r++) {
      for (var c = 0; c < 2; c++) {
        var active = (r === selR && c === selC);
        drawCell(L.ax + c * cellA, L.ay + r * cellA, cellA, A[r][c],
          active ? 255 : 250, active ? 79 : 250, active ? 31 : 251,
          active ? 250 : 20, active ? 250 : 24, active ? 251 : 31, active ? 255 : 30);
      }
    }
    p.fill(110, 118, 129); p.textAlign(p.CENTER, p.CENTER);
    p.text("x", L.ax + cellA * 2 + 17, L.ay + cellA);
    for (r = 0; r < 2; r++) {
      for (c = 0; c < 2; c++) {
        drawCell(L.bx + c * cellB, L.by + r * cellB, cellB, B[r][c], 250, 250, 251, 20, 24, 31, 30);
      }
    }
    p.fill(110, 118, 129); p.text("=", (L.bx + cellB * 2 + L.kx) / 2, L.ky + cellK * 2);
    for (var br = 0; br < 2; br++) {
      for (var bc = 0; bc < 2; bc++) {
        var isHi = (br === selR && bc === selC), scalar = A[br][bc];
        for (r = 0; r < 2; r++) {
          for (c = 0; c < 2; c++) {
            var val = scalar * B[r][c]; if (val === 0) { val = 0; }
            drawCell(L.kx + (bc * 2 + c) * cellK, L.ky + (br * 2 + r) * cellK, cellK, val,
              isHi ? 36 : 250, isHi ? 70 : 250, isHi ? 216 : 251,
              isHi ? 250 : 20, isHi ? 250 : 24, isHi ? 251 : 31, isHi ? 200 : 30);
          }
        }
        p.noFill(); p.stroke(isHi ? 255 : 20, isHi ? 79 : 24, isHi ? 31 : 31, isHi ? 255 : 90);
        p.strokeWeight(isHi ? 2.5 : 1);
        p.rect(L.kx + bc * cellK * 2, L.ky + br * cellK * 2, cellK * 2, cellK * 2);
      }
    }
    p.noStroke(); p.fill(20, 24, 31); p.textAlign(p.LEFT, p.TOP);
    p.text("Highlighted block (" + selR + ", " + selC + ") = a[" + selR + "," + selC + "] * B = " + A[selR][selC] + " * B", 28, p.height - 54);
    p.fill(110, 118, 129);
    p.text("Total entries: 4 x 4 = 16, stored as two 2 x 2 factors (8 entries).", 28, p.height - 30);
  };
}
```

## The idea

If $A$ has shape $m \times n$ and $B$ has shape $p \times q$, their **Kronecker product** $A \otimes B$ has shape $(mp) \times (nq)$. You construct it by replacing each scalar entry $a_{ij}$ of $A$ with the entire matrix block $a_{ij} B$, exactly as the sketch highlights.

What makes $A \otimes B$ useful is not forming the giant matrix, but avoiding it. Three algebraic shortcuts let you do linear algebra on the tiny factors alone:

- **Mixed-product rule:** multiplying two Kronecker products splits into two small multiplications: $(A \otimes B)(C \otimes D) = (AC) \otimes (BD)$, whenever the shapes match.
- **Inverse, trace and determinant:** $(A \otimes B)^{-1} = A^{-1} \otimes B^{-1}$, $\operatorname{tr}(A \otimes B) = \operatorname{tr}(A)\operatorname{tr}(B)$, and for square $m \times m$ and $n \times n$ matrices, $\det(A \otimes B) = \det(A)^n \det(B)^m$.
- **The vec trick:** stacking a matrix $X$ column by column into a vector $\operatorname{vec}(X)$ turns a Kronecker matrix-vector product into a pair of ordinary matrix multiplies: $(B^\top \otimes A)\operatorname{vec}(X) = \operatorname{vec}(AXB)$.

A **tensor contraction** generalizes matrix multiplication to higher-order arrays by summing over one or more shared axes (just as in Einstein notation). A **mode-$n$ product** contracts one chosen axis of a tensor against a matrix $W$. For example, applying a linear layer of shape $(d_{\text{out}}, d_{\text{in}})$ to a batch of token sequences of shape $(B, T, d_{\text{in}})$ contracts the last axis $d_{\text{in}}$ and leaves axes $B$ and $T$ untouched.

## The formulas

For $A \in \mathbb{R}^{m \times n}$ and $B \in \mathbb{R}^{p \times q}$:

$$
A \otimes B = \begin{bmatrix} a_{11} B & \cdots & a_{1n} B \\ \vdots & \ddots & \vdots \\ a_{m1} B & \cdots & a_{mn} B \end{bmatrix}
$$

Here $a_{ij}$ is the entry in row $i$, column $j$ of $A$, and each block $a_{ij} B$ has shape $p \times q$.

The vec trick for compatible matrices $A$, $X$ and $B$ states:

$$
(B^{\top} \otimes A)\,\operatorname{vec}(X) = \operatorname{vec}(A X B)
$$

Here $\operatorname{vec}(\cdot)$ stacks the columns of a matrix vertically (column-major order), and $B^\top$ is the transpose of $B$. Notice that if $A$, $X$ and $B$ are all $d \times d$, building $B^\top \otimes A$ takes $d^4$ memory, while computing $AXB$ takes only $2d^3$ multiplications and $d^2$ memory.

## The worked example

Take the matrices from the sketch, $A = \begin{bmatrix} 1 & 2 \\ 3 & 0 \end{bmatrix}$ and $B = \begin{bmatrix} 2 & -1 \\ 0 & 4 \end{bmatrix}$. Each entry of $A$ multiplies $B$, producing the $4 \times 4$ matrix:

$$
A \otimes B = \begin{bmatrix} 2 & -1 & 4 & -2 \\ 0 & 4 & 0 & 8 \\ 6 & -3 & 0 & 0 \\ 0 & 12 & 0 & 0 \end{bmatrix}
$$

Check the trace and determinant shortcuts. Here $\operatorname{tr}(A) = 1$, $\operatorname{tr}(B) = 6$, and the diagonal of $A \otimes B$ sums to $2 + 4 + 0 + 0 = 6 = 1 \cdot 6$. Also $\det(A) = -6$ and $\det(B) = 8$, so $\det(A \otimes B) = (-6)^2 \cdot 8^2 = 36 \cdot 64 = 2304$.

For the mixed-product rule, pick $C = \begin{bmatrix} 1 & 0 \\ 2 & 1 \end{bmatrix}$ and $D = \begin{bmatrix} 0 & 1 \\ 1 & 2 \end{bmatrix}$. Multiplying the small factors gives $AC = \begin{bmatrix} 5 & 2 \\ 3 & 0 \end{bmatrix}$ and $BD = \begin{bmatrix} -1 & 0 \\ 4 & 8 \end{bmatrix}$. Their Kronecker product $(AC) \otimes (BD)$ equals $(A \otimes B)(C \otimes D)$ exactly.

For the vec trick, take $X = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$. Multiplying $AXB$ directly gives $\begin{bmatrix} 14 & 33 \\ 6 & 21 \end{bmatrix}$. Stacking its columns gives $[14, 6, 33, 21]^\top$, which matches $(B^\top \otimes A)\,\operatorname{vec}(X)$.

Finally, take an order-3 tensor $T$ of shape $(2, 2, 2)$ whose entry $T_{0,1} = [3, 0]$, and contract its last axis with $W = \begin{bmatrix} 1 & -1 \\ 2 & 0 \\ 0 & 1 \end{bmatrix}$ of shape $(3, 2)$ via `"ijk,lk->ijl"`. The output has shape $(2, 2, 3)$, and slice $(0, 1)$ is $W [3, 0]^\top = [3, 6, 0]$.

## Code

This script verifies the Kronecker product, the mixed-product rule, the vec trick, trace/determinant rules, and the mode-3 tensor contraction.

```python
import numpy as np

A = np.array([[1.0, 2.0], [3.0, 0.0]])
B = np.array([[2.0, -1.0], [0.0, 4.0]])
C = np.array([[1.0, 0.0], [2.0, 1.0]])
D = np.array([[0.0, 1.0], [1.0, 2.0]])
X = np.array([[1.0, 2.0], [3.0, 4.0]])

K_ab = np.kron(A, B)
print("A kron B:\n", K_ab)
print("trace(A kron B):", np.trace(K_ab), "==", np.trace(A) * np.trace(B))
print("det(A kron B):", round(np.linalg.det(K_ab), 1),
      "==", round(np.linalg.det(A)**2 * np.linalg.det(B)**2, 1))

print("mixed product holds:", np.allclose(K_ab @ np.kron(C, D), np.kron(A @ C, B @ D)))
print("AC:\n", A @ C)
print("BD:\n", B @ D)

# Column-major vec trick: (B^T kron A) vec(X) = vec(AXB)
lhs = np.kron(B.T, A) @ X.flatten(order="F")
axb = A @ X @ B
rhs = axb.flatten(order="F")
print("AXB:\n", axb)
print("vec(AXB):", rhs)
print("vec trick holds:", np.allclose(lhs, rhs))

# Mode-3 tensor contraction
T = np.array([[[1.0, 2.0], [3.0, 0.0]],
              [[0.0, 1.0], [2.0, 4.0]]])
W = np.array([[1.0, -1.0], [2.0, 0.0], [0.0, 1.0]])
T_out = np.einsum("ijk,lk->ijl", T, W)
print("T_out shape:", T_out.shape, "T_out[0, 1]:", T_out[0, 1])
```

## Where this shows up in LLMs

Second-order optimisers use Kronecker structure to shrink huge curvature matrices. K-FAC (Martens and Grosse, 2015, *Optimizing Neural Networks with Kronecker-factored Approximate Curvature*) approximates a linear layer's Fisher information block as a Kronecker product of its input activation covariance and its output gradient covariance, letting you invert each small factor and precondition gradients with the vec trick. Tensor contractions power every linear projection and attention block in a transformer, and structured decompositions sometimes factor oversized tables into smaller Kronecker-like cores to save memory.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "If A has shape (3, 4) and B has shape (2, 5), what is the shape of A kron B?",
      "options": ["(6, 20)", "(5, 9)", "(3, 5)", "(12, 10)"],
      "answer": 0,
      "explain": "Each entry of the 3x4 matrix A is replaced by a 2x5 copy of B, producing (3*2) by (4*5) = (6, 20)."
    },
    {
      "q": "In the worked example, what is the bottom-right 2x2 block of A kron B?",
      "options": [
        "[[2, -1], [0, 4]]",
        "[[6, -3], [0, 12]]",
        "[[0, 0], [0, 0]]",
        "[[4, -2], [0, 8]]"
      ],
      "answer": 2,
      "explain": "The bottom-right entry of A is 0, so that entire 2x2 block equals 0 * B, which is all zeros."
    },
    {
      "q": "Why does the vec trick (B^T kron A) vec(X) = vec(AXB) matter for large neural layers?",
      "options": [
        "It converts floating-point weights into integers",
        "It applies the operator using two small matrix multiplies instead of forming a giant Kronecker matrix",
        "It removes the need for a transpose on B",
        "It guarantees the output matrix is symmetric"
      ],
      "answer": 1,
      "explain": "For d x d matrices, storing B^T kron A costs d^4 memory, whereas computing AXB directly needs only d^2 memory and 2d^3 operations."
    },
    {
      "q": "For two 2x2 matrices A and B with det(A) = -6 and det(B) = 8, what is det(A kron B)?",
      "options": ["-48", "48", "288", "2304"],
      "answer": 3,
      "explain": "The rule is det(A kron B) = det(A)^n * det(B)^m. With m = n = 2, that gives (-6)^2 * 8^2 = 36 * 64 = 2304."
    }
  ]
}
```
