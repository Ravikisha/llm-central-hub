---
title: "Orthogonality, QR and matrix norms"
summary: "Orthogonal matrices preserve lengths and angles, QR turns least squares into back-substitution, and matrix norms measure size by entries, stretch or singular values."
---

Earlier, in [norms, projections and Gram-Schmidt](/courses/math/norms-projections-and-gram-schmidt), you built perpendicular unit vectors one step at a time and used them to project a point onto a subspace. Packing those vectors into a matrix produces one of the cleanest objects in linear algebra: an orthogonal matrix. This lesson explains why orthogonal matrices simplify geometry and computation, how QR factorisation solves least-squares problems, and how to measure the size of a matrix.

## Rotate without stretching

Drag around the circle to rotate the orthonormal frame $q_1$ (cobalt) and $q_2$ (teal) together with two vectors $x$ and $y$. Every entry of $Q$ changes, yet lengths and dot products stay fixed.

```p5
// @title Orthogonal matrices preserve length and angle
// @height 340
// @caption Drag anywhere around the circle to change the rotation angle theta. Lengths and dot products stay fixed.
function sketch(p, size) {
  var theta = 0.9273; // about 53.13 deg: cos=0.6, sin=0.8
  function setAngle() {
    var cx = p.width * 0.34;
    var cy = p.height * 0.50;
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      theta = Math.atan2(cy - p.mouseY, p.mouseX - cx);
    }
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { setAngle(); };
  p.mouseDragged = function () { setAngle(); };
  function arrow(cx, cy, vx, vy, col, weight) {
    p.stroke(col[0], col[1], col[2]);
    p.strokeWeight(weight);
    p.line(cx, cy, cx + vx, cy - vy);
    var ang = Math.atan2(vy, vx);
    var h = 8;
    p.noStroke();
    p.fill(col[0], col[1], col[2]);
    p.triangle(
      cx + vx, cy - vy,
      cx + vx - h * Math.cos(ang - 0.45), cy - vy + h * Math.sin(ang - 0.45),
      cx + vx - h * Math.cos(ang + 0.45), cy - vy + h * Math.sin(ang + 0.45)
    );
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var cx = p.width * 0.34;
    var cy = p.height * 0.50;
    var r = Math.min(p.width * 0.22, p.height * 0.34);
    var c = Math.cos(theta);
    var s = Math.sin(theta);

    // Axes and unit circle
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(cx - r * 1.25, cy, cx + r * 1.25, cy);
    p.line(cx, cy - r * 1.25, cx, cy + r * 1.25);
    p.noFill();
    p.ellipse(cx, cy, r * 2, r * 2);

    // Right-angle marker between q1 and q2
    var m = Math.max(8, r * 0.14);
    p.stroke(110, 118, 129);
    p.strokeWeight(1.2);
    p.beginShape();
    p.vertex(cx + c * m, cy - s * m);
    p.vertex(cx + (c - s) * m, cy - (s + c) * m);
    p.vertex(cx - s * m, cy - c * m);
    p.endShape();

    // Unit basis vectors q1 (cobalt) and q2 (teal)
    arrow(cx, cy, c * r, s * r, [36, 70, 216], 2.5);
    arrow(cx, cy, -s * r, c * r, [14, 140, 122], 2.5);

    // Vectors x = (3, 4) and y = (0, 5), scaled to circle radius
    var sc = r / 5.0;
    var qx1 = (c * 3 - s * 4) * sc, qy1 = (s * 3 + c * 4) * sc;
    var qx2 = (-s * 5) * sc, qy2 = (c * 5) * sc;
    arrow(cx, cy, qx1, qy1, [20, 24, 31], 2);
    arrow(cx, cy, qx2, qy2, [255, 79, 31], 2);

    // Labels near tips
    p.noStroke();
    p.textSize(13);
    p.textAlign(p.CENTER, p.CENTER);
    p.fill(36, 70, 216);
    p.text("q1", cx + c * (r + 16), cy - s * (r + 16));
    p.fill(14, 140, 122);
    p.text("q2", cx - s * (r + 16), cy - c * (r + 16));
    p.fill(20, 24, 31);
    p.text("Qx", cx + qx1 * 1.15, cy - qy1 * 1.15);
    p.fill(255, 79, 31);
    p.text("Qy", cx + qx2 * 1.15, cy - qy2 * 1.15);

    // Readout column on the right
    var rx = p.width * 0.61;
    var deg = (theta * 180 / Math.PI + 360) % 360;
    var normQx = Math.hypot(c * 3 - s * 4, s * 3 + c * 4);
    var dotQ = (c * 3 - s * 4) * (-s * 5) + (s * 3 + c * 4) * (c * 5);
    var q1q2 = c * (-s) + s * c;

    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("angle = " + deg.toFixed(1) + " deg", rx, p.height * 0.14);
    p.text("Q = [[" + c.toFixed(2) + ", " + (-s).toFixed(2) + "],", rx, p.height * 0.24);
    p.text("     [" + s.toFixed(2) + ", " + c.toFixed(2) + "]]", rx, p.height * 0.31);
    p.fill(36, 70, 216);
    p.text("||q1|| = 1.00,  ||q2|| = 1.00", rx, p.height * 0.45);
    p.fill(14, 140, 122);
    p.text("q1 . q2 = " + (Math.abs(q1q2) < 1e-6 ? "0.00" : q1q2.toFixed(2)), rx, p.height * 0.53);
    p.fill(20, 24, 31);
    p.text("||Qx|| = " + normQx.toFixed(2) + "  (was 5.00)", rx, p.height * 0.66);
    p.fill(255, 79, 31);
    p.text("Qx . Qy = " + dotQ.toFixed(2) + "  (was 20.00)", rx, p.height * 0.74);

    p.fill(110, 118, 129);
    p.text("Drag to rotate. Geometry stays unchanged.", 12, p.height - 22);
  };
}
```

## Orthogonal matrices

A square matrix $Q \in \mathbb{R}^{n \times n}$ is **orthogonal** when its columns are mutually perpendicular unit vectors: $Q^{\top} Q = Q Q^{\top} = I_n$, where $Q^{\top}$ is the transpose and $I_n$ is the identity matrix. Thus $Q^{-1} = Q^{\top}$: inverting $Q$ needs only transposition, with no rounding blow-up.

For any $x, y \in \mathbb{R}^n$, $(Qx)^{\top}(Qy) = x^{\top} Q^{\top} Q y = x^{\top} y$. Setting $y = x$ yields $\|Qx\|_2 = \|x\|_2$, so lengths and angles both stay fixed. Since $\det(Q)^2 = \det(Q^{\top} Q) = 1$, either $\det(Q) = +1$ (a rotation) or $\det(Q) = -1$ (a reflection, possibly combined with rotation). A tall matrix $Q_1 \in \mathbb{R}^{m \times n}$ ($m > n$) with orthonormal columns satisfies $Q_1^{\top} Q_1 = I_n$ and still preserves input lengths, though $Q_1 Q_1^{\top}$ is a rank-$n$ projection matrix rather than $I_m$.

## Orthonormal bases

Vectors $\{q_1, \dots, q_n\} \subset \mathbb{R}^n$ form an **orthonormal basis** if $q_i^{\top} q_j = 0$ for $i \ne j$ and $q_i^{\top} q_i = 1$. They are linearly independent and span $\mathbb{R}^n$. Finding coordinates of any $v \in \mathbb{R}^n$ takes only dot products instead of a linear solve:

$$
v = \sum_{i=1}^{n} (q_i^{\top} v)\, q_i, \qquad \|v\|_2^2 = \sum_{i=1}^{n} (q_i^{\top} v)^2 = \|Q^{\top} v\|_2^2
$$

Here $q_i^{\top} v$ is the scalar coordinate along $q_i$, and $Q$ holds the basis vectors as columns. The second equation is Parseval's identity: squared length equals the sum of squared coordinates.

## QR factorisation and least squares

The [norms, projections and Gram-Schmidt](/courses/math/norms-projections-and-gram-schmidt) lesson built $A = QR$ using Gram-Schmidt. Formally, for any $A \in \mathbb{R}^{m \times n}$ with $m \ge n$:

- **Full QR:** $A = QR$ with orthogonal $Q \in \mathbb{R}^{m \times m}$ and upper-triangular $R \in \mathbb{R}^{m \times n}$.
- **Reduced QR:** Writing $Q = \begin{bmatrix} Q_1 & Q_2 \end{bmatrix}$ and $R = \begin{bmatrix} R_1 \\ 0 \end{bmatrix}$ gives $A = Q_1 R_1$, with $Q_1 \in \mathbb{R}^{m \times n}$ and $R_1 \in \mathbb{R}^{n \times n}$. If $\operatorname{rank}(A) = n$, $R_1$ is invertible and choosing positive diagonal entries makes $Q_1$ and $R_1$ unique.

Classical Gram-Schmidt can lose orthogonality on nearly parallel columns in floating point, so libraries use **Householder reflections** (or Givens rotations) to apply orthogonal transformations that stay accurate near machine precision.

QR simplifies least squares, $\min_{x \in \mathbb{R}^n} \|Ax - b\|_2$, for a target $b \in \mathbb{R}^m$. Because multiplying by orthogonal $Q^{\top}$ preserves the L2 norm:

$$
\|Ax - b\|_2^2 = \|Q^{\top}(Ax - b)\|_2^2 = \|R_1 x - Q_1^{\top} b\|_2^2 + \|Q_2^{\top} b\|_2^2
$$

Here $Q_2^{\top} b$ does not depend on $x$. When $\operatorname{rank}(A) = n$, the unique minimiser solves the upper-triangular system $R_1 x = Q_1^{\top} b$ by back-substitution, avoiding the normal equations $A^{\top} A x = A^{\top} b$ (which square the condition number).

## Vector and matrix norms

A **norm** $\|\cdot\|$ assigns non-negative sizes satisfying three axioms: $\|x\| \ge 0$ (zero only for $x = 0$), $\|\alpha x\| = |\alpha|\,\|x\|$ for scalars $\alpha$, and $\|x + y\| \le \|x\| + \|y\|$. For $x \in \mathbb{R}^n$, standard vector norms are L1 ($\sum_i |x_i|$), L2 ($\sqrt{\sum_i x_i^2}$), and $L_\infty$ ($\max_i |x_i|$); see [norms, projections and Gram-Schmidt](/courses/math/norms-projections-and-gram-schmidt) for L1 vs L2 regularisation.

For a real matrix $A \in \mathbb{R}^{m \times n}$ of rank $r \le \min(m, n)$ with positive singular values $\sigma_1 \ge \dots \ge \sigma_r > 0$ (see [singular value decomposition and PCA](/courses/math/svd-and-pca)), three norms are central:

$$
\|A\|_F = \sqrt{\sum_{i,j} A_{ij}^2} = \sqrt{\sum_{i=1}^{r} \sigma_i^2}, \qquad
\|A\|_2 = \max_{\|x\|_2 = 1} \|Ax\|_2 = \sigma_1, \qquad
\|A\|_* = \sum_{i=1}^{r} \sigma_i
$$

- The **Frobenius norm** $\|A\|_F$ measures overall entry energy.
- The **spectral norm** $\|A\|_2$ is the largest stretch factor on unit vectors (not always the largest $|\lambda_i|$ for non-symmetric $A$).
- The **nuclear norm** $\|A\|_*$ sums the singular values and serves as a convex proxy encouraging low rank.

All three satisfy orthogonal invariance, $\|U A V^{\top}\| = \|A\|$ for orthogonal $U \in \mathbb{R}^{m \times m}, V \in \mathbb{R}^{n \times n}$, and obey:

$$
\|A\|_2 \le \|A\|_F \le \sqrt{r}\,\|A\|_2, \qquad \|A\|_F \le \|A\|_* \le \sqrt{r}\,\|A\|_F
$$

## The worked example

**Orthogonal maps.** Take $Q_{\text{rot}} = \begin{pmatrix} 0.6 & -0.8 \\ 0.8 & 0.6 \end{pmatrix}$ and $Q_{\text{ref}} = \begin{pmatrix} 0.6 & 0.8 \\ 0.8 & -0.6 \end{pmatrix}$. Both obey $Q^{\top} Q = I_2$, with $\det(Q_{\text{rot}}) = 1$ and $\det(Q_{\text{ref}}) = -1$. For $x = (3, 4)$ and $y = (0, 5)$, $Q_{\text{rot}}$ preserves $\|x\|_2 = 5$ and $x^{\top} y = 20$. In the basis formed by columns of $Q_{\text{rot}}$, $v = (2, 1)$ has coordinates $Q_{\text{rot}}^{\top} v = (2, -1)$.

**QR least squares.** For $A = \begin{pmatrix} 1 & 3 \\ 2 & 0 \\ 2 & 3 \end{pmatrix}$ and $b = (2, 1, 7)$, orthonormal columns $q_1 = \tfrac{1}{3}(1, 2, 2)$, $q_2 = \tfrac{1}{3}(2, -2, 1)$, and $q_3 = \tfrac{1}{3}(-2, -1, 2)$ give $R_1 = Q_1^{\top} A = \begin{pmatrix} 3 & 3 \\ 0 & 3 \end{pmatrix}$ and $Q_1^{\top} b = (6, 3)$. Back-substitution yields $\hat{x} = (1, 1)$. The residual $b - A \hat{x} = (-2, -1, 2)$ has norm $3$, matching $|q_3^{\top} b| = 3$.

**Norms.** For $u = (3, -4)$, $\|u\|_1 = 7$, $\|u\|_2 = 5$, and $\|u\|_\infty = 4$. For non-symmetric $M = \begin{pmatrix} 2 & 2 \\ -1 & 2 \end{pmatrix}$, singular values are $3$ and $2$ while both eigenvalues have magnitude $\sqrt{6} \approx 2.449$. Thus $\|M\|_2 = 3$, $\|M\|_F = \sqrt{13} \approx 3.606$, and $\|M\|_* = 5$, satisfying $3 \le 3.606 \le 5$. Multiplying by $Q_{\text{rot}}$ leaves all three unchanged.

## Try it in Python

This script reproduces every number in the worked example.

```python
import numpy as np

# 1. Orthogonal matrices preserve lengths, dot products, and basis expansions
Q_rot = np.array([[0.6, -0.8],
                  [0.8,  0.6]])
Q_ref = np.array([[0.6,  0.8],
                  [0.8, -0.6]])
print("Q_rot^T Q_rot:\n", np.round(Q_rot.T @ Q_rot, 6) + 0.0)
print("det(Q_rot):", round(float(np.linalg.det(Q_rot)), 3),
      "det(Q_ref):", round(float(np.linalg.det(Q_ref)), 3))

x = np.array([3.0, 4.0])
y = np.array([0.0, 5.0])
Qx, Qy = Q_rot @ x, Q_rot @ y
print("||x||:", round(float(np.linalg.norm(x)), 3),
      "||Qx||:", round(float(np.linalg.norm(Qx)), 3))
print("x.y:", round(float(x @ y), 3),
      "Qx.Qy:", round(float(Qx @ Qy), 3))

v = np.array([2.0, 1.0])
coeffs = Q_rot.T @ v
print("basis coeffs for (2, 1):", np.round(coeffs, 3))

# 2. QR factorisation and least squares
A = np.array([[1.0, 3.0],
              [2.0, 0.0],
              [2.0, 3.0]])
b = np.array([2.0, 1.0, 7.0])
q1 = np.array([1.0, 2.0, 2.0]) / 3.0
q2 = np.array([2.0, -2.0, 1.0]) / 3.0
q3 = np.array([-2.0, -1.0, 2.0]) / 3.0
Q_red = np.column_stack([q1, q2])
R_red = Q_red.T @ A
print("R_red:\n", np.round(R_red, 3))
rhs = Q_red.T @ b
x_hat = np.linalg.solve(R_red, rhs)
resid = b - A @ x_hat
print("Q_red^T b:", np.round(rhs, 3), "x_hat:", np.round(x_hat, 3))
print("residual:", np.round(resid, 3),
      "norm:", round(float(np.linalg.norm(resid)), 3),
      "|q3.b|:", round(float(abs(q3 @ b)), 3))
print("matches lstsq:", np.allclose(x_hat, np.linalg.lstsq(A, b, rcond=None)[0]))

# 3. Vector and matrix norms
u = np.array([3.0, -4.0])
print("u L1/L2/Linf:", round(float(np.linalg.norm(u, 1)), 3),
      round(float(np.linalg.norm(u, 2)), 3),
      round(float(np.linalg.norm(u, np.inf)), 3))

M = np.array([[2.0, 2.0],
              [-1.0, 2.0]])
s = np.linalg.svd(M, compute_uv=False)
eig_abs = np.sort(np.abs(np.linalg.eigvals(M)))[::-1]
print("M singular values:", np.round(s, 3), "|eigenvalues|:", np.round(eig_abs, 3))
print("M spectral/Frobenius/nuclear:",
      round(float(np.linalg.norm(M, 2)), 3),
      round(float(np.linalg.norm(M, "fro")), 3),
      round(float(np.linalg.norm(M, "nuc")), 3))
print("Q_rot M norms:",
      round(float(np.linalg.norm(Q_rot @ M, 2)), 3),
      round(float(np.linalg.norm(Q_rot @ M, "fro")), 3),
      round(float(np.linalg.norm(Q_rot @ M, "nuc")), 3))
```

## Where this shows up in AI and ML systems

Orthogonal matrices keep activations and gradients from exploding or vanishing across deep layers, which motivates orthogonal weight initialisation and rotary position embeddings (where pairs of query and key coordinates are rotated without changing their lengths). QR factorisation powers stable least-squares solvers for linear probes, ridge regression, and randomised SVD. Matrix norms appear across training and analysis: spectral norm bounds Lipschitz sensitivity and is used in spectral normalisation and gradient-clipping checks, Frobenius norm measures weight-matrix energy and approximation error, and nuclear norm serves as a convex proxy when encouraging low-rank structure.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which property holds for every real square orthogonal matrix Q?",
      "options": [
        "All of its entries are positive",
        "Its determinant is always +1",
        "Its transpose equals its inverse and it preserves vector lengths",
        "Its diagonal entries are its singular values"
      ],
      "answer": 2,
      "explain": "An orthogonal matrix satisfies Q^T Q = Q Q^T = I, so Q^-1 = Q^T and ||Qx||_2 = ||x||_2. Reflections are orthogonal with determinant -1, so +1 is not guaranteed."
    },
    {
      "q": "In the least-squares worked example, why does minimising ||Ax - b||_2 reduce to solving R_1 x = Q_1^T b?",
      "options": [
        "Multiplying inside the L2 norm by the orthogonal matrix Q^T preserves the norm and splits off the residual component",
        "Because Q_2^T b is always zero for overdetermined systems",
        "Because R_1 is symmetric positive definite",
        "Because Q_1 is square and invertible"
      ],
      "answer": 0,
      "explain": "Orthogonal invariance splits ||Ax - b||_2^2 into ||R_1 x - Q_1^T b||_2^2 + ||Q_2^T b||_2^2. The second term is constant in x (it equals 9 here), and Q_1 is tall (3 by 2), not square."
    },
    {
      "q": "For the worked-example matrix M = [[2, 2], [-1, 2]], what is the spectral norm ||M||_2?",
      "options": [
        "5.000",
        "3.606",
        "2.449",
        "3.000"
      ],
      "answer": 3,
      "explain": "The spectral norm equals the largest singular value, sigma_1 = 3. The value 2.449 is the eigenvalue modulus, 3.606 is the Frobenius norm, and 5.000 is the nuclear norm."
    },
    {
      "q": "Which inequality always holds for a matrix A of rank r?",
      "options": [
        "||A||_* <= ||A||_F <= ||A||_2",
        "||A||_2 <= ||A||_F <= ||A||_*",
        "||A||_F <= ||A||_2 <= ||A||_*",
        "||A||_2 == ||A||_F == ||A||_* whenever A is square"
      ],
      "answer": 1,
      "explain": "Because these equal the L_inf, L2, and L1 norms of the singular-value vector, ||A||_2 <= ||A||_F <= ||A||_* always holds. Equality holds only when rank r is 0 or 1."
    }
  ]
}
```
