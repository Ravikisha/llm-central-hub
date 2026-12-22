---
title: "Vector spaces, basis and linear independence"
summary: "Linear combinations and span describe what a set of vectors can reach. A basis gives the smallest non-redundant set, and rank-nullity balances outputs and lost directions."
---

An embedding vector lives in a high-dimensional space, and a linear layer maps one space into another. To reason about what a layer can represent, and what information it throws away, you need the grammar of vector spaces. This lesson builds that grammar from a single picture of two arrows on a flat plane.

## Try collapsing the span

Drag the orange tip of $\mathbf{v}$ across the canvas. The teal arrow $\mathbf{u}$ stays fixed at $(2, 1)$. While the two arrows point in different directions, their combinations fill a tilted grid across the entire plane. Move $\mathbf{v}$ close to the teal line and watch it snap onto it: the whole grid flattens into a single line.

```p5
// @title Span and linear independence in 2D
// @height 340
// @caption Drag the orange tip. Snap it onto the teal line to make the two vectors linearly dependent and collapse the span.
function sketch(p, size) {
  var ux = 2.0, uy = 1.0;
  var vx = -0.5, vy = 1.5;
  function geom() {
    var s = Math.min(p.width / 8.2, p.height / 5.8);
    return { s: s, cx: p.width * 0.5, cy: p.height * 0.54 };
  }
  function toX(x, g) { return g.cx + x * g.s; }
  function toY(y, g) { return g.cy - y * g.s; }
  function update() {
    if (p.mouseX < 0 || p.mouseX > p.width || p.mouseY < 0 || p.mouseY > p.height) return;
    var g = geom();
    var rx = (p.mouseX - g.cx) / g.s;
    var ry = (g.cy - p.mouseY) / g.s;
    var maxX = (p.width * 0.5 - 22) / g.s;
    var maxY = (p.height * 0.42 - 22) / g.s;
    vx = Math.max(-maxX, Math.min(maxX, rx));
    vy = Math.max(-maxY, Math.min(maxY, ry));
    var det = ux * vy - uy * vx;
    if (Math.abs(det) < 0.25) {
      var k = (ux * vx + uy * vy) / (ux * ux + uy * uy);
      vx = k * ux;
      vy = k * uy;
    }
  }
  function drawArrow(x, y, g, r, gr, b) {
    var x1 = toX(0, g), y1 = toY(0, g);
    var x2 = toX(x, g), y2 = toY(y, g);
    if (Math.hypot(x2 - x1, y2 - y1) < 2) return;
    p.stroke(r, gr, b); p.strokeWeight(3); p.line(x1, y1, x2, y2);
    var ang = Math.atan2(y2 - y1, x2 - x1), h = 10;
    p.noStroke(); p.fill(r, gr, b);
    p.triangle(x2, y2,
      x2 - h * Math.cos(ang - 0.4), y2 - h * Math.sin(ang - 0.4),
      x2 - h * Math.cos(ang + 0.4), y2 - h * Math.sin(ang + 0.4));
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { update(); };
  p.mouseDragged = function () { update(); };
  p.draw = function () {
    p.background(250, 250, 251);
    var g = geom();
    var det = ux * vy - uy * vx;
    var dep = Math.abs(det) < 0.01;
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    for (var i = -5; i <= 5; i++) {
      var gx = toX(i, g), gy = toY(i, g);
      if (gx >= 0 && gx <= p.width) p.line(gx, 0, gx, p.height);
      if (gy >= 0 && gy <= p.height) p.line(0, gy, p.width, gy);
    }
    if (!dep) {
      p.stroke(36, 70, 216, 30); p.strokeWeight(1);
      for (var m = -4; m <= 4; m++) {
        p.line(toX(m * ux - 4 * vx, g), toY(m * uy - 4 * vy, g),
               toX(m * ux + 4 * vx, g), toY(m * uy + 4 * vy, g));
        p.line(toX(m * vx - 4 * ux, g), toY(m * vy - 4 * uy, g),
               toX(m * vx + 4 * ux, g), toY(m * vy + 4 * uy, g));
      }
      p.noStroke(); p.fill(36, 70, 216, 30);
      p.beginShape();
      p.vertex(toX(0, g), toY(0, g));
      p.vertex(toX(ux, g), toY(uy, g));
      p.vertex(toX(ux + vx, g), toY(uy + vy, g));
      p.vertex(toX(vx, g), toY(vy, g));
      p.endShape(p.CLOSE);
    } else {
      p.stroke(36, 70, 216); p.strokeWeight(2);
      p.line(toX(-6 * ux, g), toY(-6 * uy, g), toX(6 * ux, g), toY(6 * uy, g));
    }
    drawArrow(ux, uy, g, 14, 140, 122);
    drawArrow(vx, vy, g, 255, 79, 31);
    p.noStroke(); p.fill(255, 79, 31);
    p.circle(toX(vx, g), toY(vy, g), 10);
    p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("u = (2.0, 1.0),  v = (" + vx.toFixed(1) + ", " + vy.toFixed(1) + ")", 14, 12);
    p.fill(dep ? 255 : 36, dep ? 79 : 70, dep ? 31 : 216);
    p.text(dep ? "Linearly dependent: span is a line (dim 1)"
               : "Linearly independent: span is the whole plane (dim 2)", 14, 32);
    p.fill(110, 118, 129); p.textAlign(p.LEFT, p.BOTTOM);
    p.text("Drag the orange tip to test dependence.", 14, p.height - 10);
  };
}
```

## Vector spaces

A **real vector space** $V$ is a set of objects (called vectors) equipped with vector addition and multiplication by real scalars, such that adding two vectors stays in $V$, scaling a vector stays in $V$, and the usual arithmetic rules hold: addition is associative and commutative, there is a zero vector $\mathbf{0}$ with $\mathbf{v} + \mathbf{0} = \mathbf{v}$, every $\mathbf{v}$ has an additive inverse $-\mathbf{v}$, scalar multiplication distributes over both vector and scalar addition, $(ab)\mathbf{v} = a(b\mathbf{v})$, and $1\mathbf{v} = \mathbf{v}$.

Our main example is $\mathbb{R}^n$, the space of $n$-entry lists of real numbers, introduced in [Vectors and the dot product](/courses/math/vectors-and-dot-products). Matrices of size $m \times n$ and polynomials of degree at most $d$ also form vector spaces under entrywise addition and scaling.

## Subspaces

A subset $W \subseteq V$ is a **subspace** if $W$ is itself a vector space under the same operations. By the subspace test, you only need three checks:

1. $\mathbf{0} \in W$ (so $W$ is non-empty).
2. If $\mathbf{u}, \mathbf{v} \in W$, then $\mathbf{u} + \mathbf{v} \in W$ (closed under addition).
3. If $\mathbf{v} \in W$ and $c \in \mathbb{R}$, then $c\mathbf{v} \in W$ (closed under scaling).

In $\mathbb{R}^3$, the subspaces are the origin $\{\mathbf{0}\}$, lines through the origin, planes through the origin, and all of $\mathbb{R}^3$. A shifted line such as $(1, 0, 0) + t(0, 1, 0)$ is not a subspace because it misses $\mathbf{0}$.

## Linear combinations

Given vectors $\mathbf{v}_1, \dots, \mathbf{v}_k$ in $V$ and real scalars $c_1, \dots, c_k$, the vector

$$
\mathbf{w} = c_1 \mathbf{v}_1 + c_2 \mathbf{v}_2 + \dots + c_k \mathbf{v}_k
$$

is a **linear combination** of $\mathbf{v}_1, \dots, \mathbf{v}_k$. Here the scalars $c_i$ are the weights multiplying each vector. In the sketch, every intersection point of the tilted grid is a linear combination of $\mathbf{u}$ and $\mathbf{v}$ with integer weights.

## Span

The **span** of a set of vectors $S = \{\mathbf{v}_1, \dots, \mathbf{v}_k\}$ is the set of all possible linear combinations of those vectors:

$$
\operatorname{span}(S) = \{ c_1 \mathbf{v}_1 + \dots + c_k \mathbf{v}_k \mid c_1, \dots, c_k \in \mathbb{R} \}
$$

Here $\operatorname{span}(S)$ is always a subspace of $V$: choosing all $c_i = 0$ gives $\mathbf{0}$, and adding or scaling two combinations yields another combination. In the sketch, when $\mathbf{u}$ and $\mathbf{v}$ point in different directions, $\operatorname{span}(\{\mathbf{u}, \mathbf{v}\}) = \mathbb{R}^2$. When they lie on the same line, the span collapses to that line.

## Linear independence

Vectors $\mathbf{v}_1, \dots, \mathbf{v}_k \in V$ are **linearly independent** if the only scalars satisfying

$$
c_1 \mathbf{v}_1 + c_2 \mathbf{v}_2 + \dots + c_k \mathbf{v}_k = \mathbf{0}
$$

are $c_1 = c_2 = \dots = c_k = 0$. Equivalently, no vector in the set can be written as a linear combination of the others. If some non-zero choice of scalars yields $\mathbf{0}$, the set is **linearly dependent**, meaning at least one vector is redundant and adds nothing to the span.

## Basis

A set $\mathcal{B} = \{\mathbf{b}_1, \dots, \mathbf{b}_k\}$ is a **basis** of a vector space $V$ if it satisfies two conditions:

- $\mathcal{B}$ spans $V$, so every vector in $V$ can be built from $\mathcal{B}$.
- $\mathcal{B}$ is linearly independent, so no vector in $\mathcal{B}$ is redundant.

When $\mathcal{B}$ is a basis, every $\mathbf{v} \in V$ has a **unique** tuple of coordinates $(c_1, \dots, c_k)$ such that $\mathbf{v} = \sum_{i=1}^k c_i \mathbf{b}_i$. In $\mathbb{R}^n$, the standard basis consists of the unit axis vectors $\mathbf{e}_1, \dots, \mathbf{e}_n$. To build an orthonormal basis from any independent set, see [Norms, projections and Gram-Schmidt](/courses/math/norms-projections-and-gram-schmidt).

## Dimension

**Basis theorem.** If a vector space $V$ has a finite basis of $k$ vectors, then every basis of $V$ has exactly $k$ vectors. That invariant integer is the **dimension** of $V$, written $\dim(V) = k$. (For the zero space $\{\mathbf{0}\}$, the empty set is the basis and $\dim(\{\mathbf{0}\}) = 0$.)

In a space with $\dim(V) = k$, any set of $k$ vectors is a basis if and only if it is linearly independent, and equivalently if and only if it spans $V$. More than $k$ vectors are always dependent; fewer than $k$ can never span $V$.

## Rank-nullity

Every matrix $A \in \mathbb{R}^{m \times n}$ defines a linear map $x \mapsto Ax$ from $\mathbb{R}^n$ to $\mathbb{R}^m$ (see [Matrices as transformations](/courses/math/matrices-as-transformations)). Two subspaces describe what $A$ keeps and what it crushes:

- The **column space** $\operatorname{col}(A) = \operatorname{span}(\mathbf{a}_1, \dots, \mathbf{a}_n) \subseteq \mathbb{R}^m$ holds all reachable outputs. Its dimension is the **rank**, written $\operatorname{rank}(A)$.
- The **null space** (or kernel) $\ker(A) = \{ \mathbf{x} \in \mathbb{R}^n \mid A\mathbf{x} = \mathbf{0} \} \subseteq \mathbb{R}^n$ holds all inputs mapped to zero. Its dimension is the **nullity**, written $\operatorname{nullity}(A)$.

**Rank-nullity theorem.** For any linear map $T: V \to W$ whose domain $V$ is finite-dimensional, $\dim(\operatorname{im}(T)) + \dim(\ker(T)) = \dim(V)$. In matrix form, for any $A \in \mathbb{R}^{m \times n}$,

$$
\operatorname{rank}(A) + \operatorname{nullity}(A) = n
$$

Here $n$ is the number of columns (the dimension of the input space), not the number of rows. Every input direction either survives in the column space or collapses into the null space.

## The worked example

Consider this illustrative $3 \times 3$ matrix in $\mathbb{R}^3$:

$$
A = \begin{pmatrix} 1 & 0 & 2 \\ 0 & 1 & -1 \\ 1 & 1 & 1 \end{pmatrix}
$$

Its columns are $\mathbf{a}_1 = (1, 0, 1)^\top$, $\mathbf{a}_2 = (0, 1, 1)^\top$ and $\mathbf{a}_3 = (2, -1, 1)^\top$.

| Question | Check | Result |
|---|---|---|
| Is $\mathbf{a}_3$ independent of $\mathbf{a}_1, \mathbf{a}_2$? | $2\mathbf{a}_1 - \mathbf{a}_2 = (2, -1, 1)^\top = \mathbf{a}_3$ | No: dependent |
| Is $\mathbf{b} = (2, 1, 3)^\top$ in $\operatorname{span}(\mathbf{a}_1, \mathbf{a}_2)$? | $2\mathbf{a}_1 + 1\mathbf{a}_2 = (2, 1, 3)^\top$ | Yes, unique coords $(2, 1)$ |
| Is $\mathbf{c} = (1, 0, 0)^\top$ in $\operatorname{span}(\mathbf{a}_1, \mathbf{a}_2)$? | Span obeys $x_1 + x_2 = x_3$; $1 + 0 \neq 0$ | No, closest residual is $0.577$ |
| What is $\ker(A)$? | $2\mathbf{a}_1 - \mathbf{a}_2 - \mathbf{a}_3 = \mathbf{0}$ | $\operatorname{span}\{(2, -1, -1)^\top\}$ |

1. **Dependence and determinant.** Because $2\mathbf{a}_1 - \mathbf{a}_2 - \mathbf{a}_3 = \mathbf{0}$, the three columns are linearly dependent, so $\det(A) = 0$.
2. **Basis and rank.** Vectors $\mathbf{a}_1$ and $\mathbf{a}_2$ are not scalar multiples of each other, so they are linearly independent. Since $\mathbf{a}_3$ is a combination of them, $\{\mathbf{a}_1, \mathbf{a}_2\}$ is a basis for $\operatorname{col}(A)$, giving $\operatorname{rank}(A) = 2$.
3. **Null space and nullity.** Any solution to $A\mathbf{x} = \mathbf{0}$ has $x_1 + 2x_3 = 0$ and $x_2 - x_3 = 0$ (the third equation is their sum). Choosing the free variable $x_3 = -1$ gives $\mathbf{n} = (2, -1, -1)^\top$. Thus $\ker(A) = \operatorname{span}\{\mathbf{n}\}$ and $\operatorname{nullity}(A) = 1$.
4. **Rank-nullity check.** $\operatorname{rank}(A) + \operatorname{nullity}(A) = 2 + 1 = 3 = n$, matching the three columns of $A$.

## Try it in Python

This script reproduces every number above and cross-checks the null space against the singular value decomposition.

```python
import numpy as np

a1 = np.array([1.0, 0.0, 1.0])
a2 = np.array([0.0, 1.0, 1.0])
a3 = np.array([2.0, -1.0, 1.0])
A = np.column_stack([a1, a2, a3])

print("a3 equals 2*a1 - a2:", np.allclose(a3, 2 * a1 - a2))

b = np.array([2.0, 1.0, 3.0])
c = np.array([1.0, 0.0, 0.0])
B = np.column_stack([a1, a2])

coef_b, _, _, _ = np.linalg.lstsq(B, b, rcond=None)
coef_c, _, _, _ = np.linalg.lstsq(B, c, rcond=None)
print("b coords in {a1, a2}:", np.round(coef_b, 3), "residual:", round(float(np.linalg.norm(B @ coef_b - b)), 6))
print("c closest residual:", round(float(np.linalg.norm(B @ coef_c - c)), 3))

print("det(A):", round(float(np.linalg.det(A)), 6) + 0.0)
rank = int(np.linalg.matrix_rank(A))
n_cols = A.shape[1]
nullity = n_cols - rank
print("rank(A):", rank, "nullity(A):", nullity, "n_cols:", n_cols)
print("rank + nullity == n_cols:", rank + nullity == n_cols)

n = np.array([2.0, -1.0, -1.0])
print("A @ n:", np.round(A @ n, 6) + 0.0)

_, s, vt = np.linalg.svd(A)
print("singular values of A:", np.round(s, 3))
v_null = vt[-1]
cos_angle = abs(float(np.dot(v_null, n / np.linalg.norm(n))))
print("SVD null vector aligned with n:", round(cos_angle, 6))
```

## Where this shows up in AI and LLMs

Low-rank adaptation (LoRA) restricts a weight update $\Delta W$ to a low-dimensional subspace by factoring it as $\Delta W = B A$ with inner rank $r \ll d$, reducing trainable parameters while keeping expressive directions. Attention projections map a token's residual stream into lower-dimensional key, query and value subspaces, so by rank-nullity each head necessarily sends a large null space of directions to zero and focuses on what remains. Linear probing and dimensionality reduction (covered in [Singular value decomposition and PCA](/courses/math/svd-and-pca)) search for bases that align with interpretable features or maximal variance.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why is the shifted line {(1, t) : t in R} not a subspace of R^2?",
      "options": [
        "It contains infinitely many points",
        "It does not contain the zero vector (0, 0)",
        "It has dimension greater than 2",
        "Real numbers cannot multiply tuples"
      ],
      "answer": 1,
      "explain": "Every subspace must contain the zero vector. Setting t = 0 gives (1, 0), not (0, 0), and scaling (1, 0) by 2 gives (2, 0), which also leaves the line."
    },
    {
      "q": "In the worked example, why is c = (1, 0, 0) outside the span of a1 = (1, 0, 1) and a2 = (0, 1, 1)?",
      "options": [
        "Its first entry is non-zero",
        "Span cannot contain unit vectors",
        "Every vector in span(a1, a2) satisfies x1 + x2 = x3, which fails for c",
        "a1 and a2 are linearly dependent"
      ],
      "answer": 2,
      "explain": "Both a1 and a2 satisfy x1 + x2 = x3, so every linear combination of them does too. For c = (1, 0, 0), 1 + 0 does not equal 0, leaving a minimum distance of 0.577."
    },
    {
      "q": "A matrix M has 4 rows, 7 columns and rank 3. What is the dimension of its null space ker(M)?",
      "options": [
        "4",
        "1",
        "3",
        "0"
      ],
      "answer": 0,
      "explain": "Rank-nullity uses the number of columns (the domain dimension): nullity(M) = n - rank(M) = 7 - 3 = 4. Using the row count 4 - 3 = 1 is the common mistake."
    },
    {
      "q": "Which statement is always true for a set of 3 vectors in a 3-dimensional vector space V?",
      "options": [
        "They always form a basis of V",
        "They can never span V",
        "They must be mutually orthogonal",
        "They form a basis if and only if they are linearly independent"
      ],
      "answer": 3,
      "explain": "By the basis theorem, in a space of dimension k = 3, linear independence and spanning are equivalent for a set of 3 vectors. Three vectors can be dependent (failing to form a basis), and basis vectors need not be orthogonal."
    }
  ]
}
```
