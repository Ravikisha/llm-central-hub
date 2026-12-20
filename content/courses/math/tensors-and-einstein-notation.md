---
title: "Tensors and Einstein notation"
summary: "Tensors store multi-way arrays of numbers, and Einstein summation names every axis so matrix multiplies, batches and attention read as one short string."
---

A single number is a scalar, a list of numbers is a vector, and a grid of numbers is a matrix. Language models quickly outgrow flat grids because they process a batch of sequences, split into attention heads, each carrying a vector of features. A tensor extends grids to any number of axes, and Einstein notation gives a compact rule for multiplying and summing along them.

Click the tabs inside the sketch below (or press left and right arrows while hovering) to switch between four Einstein operations on small shapes. Cobalt axes appear in the output; signal-orange axes appear in both inputs and vanish because they get summed over.

```p5
// @title How Einstein notation labels kept and summed axes
// @height 340
// @caption Click an operation button along the top to see which axes survive and which get summed.
function sketch(p, size) {
  var ops = [
    { name: "dot", eq: "i,i->", left: "i", right: "i", out: "scalar", sum: "i", shape: "(3) x (3) -> ()", note: "Both axes share i and vanish: one number." },
    { name: "matmul", eq: "ij,jk->ik", left: "i, j", right: "j, k", out: "i, k", sum: "j", shape: "(2,3) x (3,2) -> (2,2)", note: "Shared axis j is summed; i and k remain." },
    { name: "batched", eq: "bij,bjk->bik", left: "b, i, j", right: "b, j, k", out: "b, i, k", sum: "j", shape: "(2,2,3) x (2,3,2) -> (2,2,2)", note: "b stays in input and output; j is summed." },
    { name: "outer", eq: "i,j->ij", left: "i", right: "j", out: "i, j", sum: "none", shape: "(2) x (2) -> (2,2)", note: "No shared axis, so nothing is summed." }
  ];
  var sel = 2;
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  function tabBounds(idx) {
    var gap = 10, margin = 24;
    var tw = (p.width - margin * 2 - gap * (ops.length - 1)) / ops.length;
    return { x: margin + idx * (tw + gap), y: 20, w: tw, h: 34 };
  }
  p.mousePressed = function () {
    for (var i = 0; i < ops.length; i++) {
      var b = tabBounds(i);
      if (p.mouseX >= b.x && p.mouseX <= b.x + b.w && p.mouseY >= b.y && p.mouseY <= b.y + b.h) { sel = i; }
    }
  };
  p.keyPressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      if (p.keyCode === p.RIGHT_ARROW) { sel = (sel + 1) % ops.length; return false; }
      if (p.keyCode === p.LEFT_ARROW) { sel = (sel + ops.length - 1) % ops.length; return false; }
    }
  };
  function drawBox(x, y, w, h, title, axesText, sumChar) {
    p.stroke(20, 24, 31, 30); p.strokeWeight(1.5); p.fill(250, 250, 251);
    p.rect(x, y, w, h, 8);
    p.noStroke(); p.fill(110, 118, 129); p.textSize(13); p.textAlign(p.CENTER, p.TOP);
    p.text(title, x + w / 2, y + 12);
    var parts = axesText.split(", "), spacing = w / (parts.length + 1);
    for (var i = 0; i < parts.length; i++) {
      var ch = parts[i], isSum = (ch === sumChar);
      var px = x + spacing * (i + 1), py = y + h * 0.62;
      p.fill(isSum ? 255 : 36, isSum ? 79 : 70, isSum ? 31 : 216);
      p.circle(px, py, 30);
      p.fill(250, 250, 251); p.textAlign(p.CENTER, p.CENTER);
      p.text(ch === "scalar" ? "1" : ch, px, py);
    }
  }
  p.draw = function () {
    p.background(250, 250, 251); p.textSize(13);
    for (var i = 0; i < ops.length; i++) {
      var b = tabBounds(i), active = (i === sel);
      p.stroke(active ? 36 : 20, active ? 70 : 24, active ? 216 : 31, active ? 255 : 30);
      p.strokeWeight(active ? 2 : 1);
      p.fill(active ? 36 : 250, active ? 70 : 250, active ? 216 : 251);
      p.rect(b.x, b.y, b.w, b.h, 6);
      p.noStroke();
      p.fill(active ? 250 : 20, active ? 250 : 24, active ? 251 : 31);
      p.textAlign(p.CENTER, p.CENTER); p.text(ops[i].name, b.x + b.w / 2, b.y + b.h / 2);
    }
    var op = ops[sel], bw = Math.min(180, (p.width - 130) / 3), bh = 96, y0 = 112;
    var gap = (p.width - 48 - bw * 3) / 2, x1 = 24, x2 = x1 + bw + gap, x3 = x2 + bw + gap;
    p.fill(20, 24, 31); p.textAlign(p.CENTER, p.CENTER); p.text(op.eq, p.width / 2, 84);
    drawBox(x1, y0, bw, bh, "Input A", op.left, op.sum);
    drawBox(x2, y0, bw, bh, "Input B", op.right, op.sum);
    drawBox(x3, y0, bw, bh, "Output", op.out, "__none__");
    p.fill(110, 118, 129); p.textAlign(p.CENTER, p.CENTER);
    p.text("x", x1 + bw + gap / 2, y0 + bh / 2);
    p.text("=", x2 + bw + gap / 2, y0 + bh / 2);
    p.fill(20, 24, 31); p.textAlign(p.LEFT, p.TOP);
    p.text("Shapes: " + op.shape, 24, 238);
    p.fill(110, 118, 129); p.text(op.note, 24, 264);
    p.fill(36, 70, 216); p.circle(32, 306, 12);
    p.fill(110, 118, 129); p.textAlign(p.LEFT, p.CENTER); p.text("Kept axis (in output)", 46, 306);
    p.fill(255, 79, 31); p.circle(236, 306, 12);
    p.fill(110, 118, 129); p.text("Summed axis (contracted)", 250, 306);
  };
}
```

## The idea

A tensor's **order** (often called its rank in deep learning code, though different from linear-algebra rank) is simply its number of axes. A scalar has order 0, a vector order 1, a matrix order 2, and a batch of token sequences has order 3: `(batch, time, feature)`.

Writing nested `sum` symbols and tracking transpose orders across three or four axes gets error-prone fast. Einstein notation replaces those loops with a single rule: give every axis a letter, list the input labels before `->`, and list the output labels after `->`.

Two simple rules govern every expression:

1. Any letter that appears in the **output** is kept. Notice that reordering letters (`ij->ji`) gives a transpose, and keeping a letter present in both inputs (`b` in `bij,bjk->bik`) turns it into a batch axis.
2. Any letter that appears on the **left** of `->` but is missing on the **right** is multiplied across inputs and summed over.

That single syntax covers dot products, matrix multiplications, traces, diagonals, outer products and multi-head attention scores without memorizing special-case functions.

## The formula

For batched matrix multiplication, written with explicit summation and then in Einstein notation:

$$
C_{b,i,k} = \sum_{j} A_{b,i,j} B_{b,j,k} \quad \longleftrightarrow \quad \text{einsum}(\text{"bij,bjk->bik"}, A, B)
$$

Here $b$ indexes the batch item, $i$ indexes the output row, $k$ indexes the output column, and $j$ is the shared inner axis that gets multiplied elementwise and summed. In classical physics writing, the arrow and sum are omitted whenever an index repeats, so $A_{ij} B_{jk}$ implicitly sums over $j$. Libraries like NumPy keep the explicit `->` arrow so diagonal extraction (`ii->i`) and batch broadcasting (`b` on both sides) stay unambiguous.

## The worked example

Take two small batches of matrices: $A$ has shape $(2, 2, 3)$ and $B$ has shape $(2, 3, 2)$.

$$
A_0 = \begin{bmatrix} 1 & 0 & 2 \\ 3 & 1 & 0 \end{bmatrix}, \quad
B_0 = \begin{bmatrix} 2 & 1 \\ 0 & 3 \\ 1 & 0 \end{bmatrix}
$$

$$
A_1 = \begin{bmatrix} 0 & 2 & 1 \\ 1 & 1 & 2 \end{bmatrix}, \quad
B_1 = \begin{bmatrix} 1 & 2 \\ 3 & 0 \\ 0 & 1 \end{bmatrix}
$$

Apply `"bij,bjk->bik"`. Each output entry multiplies along $j \in \{0, 1, 2\}$ and sums. For batch $b = 0$, row $i = 1$, column $k = 0$:

$$
C_{0,1,0} = A_{0,1,0} B_{0,0,0} + A_{0,1,1} B_{0,1,0} + A_{0,1,2} B_{0,2,0} = 3(2) + 1(0) + 0(1) = 6
$$

Repeating for every $(b, i, k)$ gives $C_0 = \begin{bmatrix} 4 & 1 \\ 6 & 6 \end{bmatrix}$ and $C_1 = \begin{bmatrix} 6 & 1 \\ 4 & 4 \end{bmatrix}$, a tensor of shape $(2, 2, 2)$.

Other common strings on $M = \begin{bmatrix} 3 & 1 \\ 2 & 5 \end{bmatrix}$, $\mathbf{u} = [2, 3]$ and $\mathbf{v} = [4, -1]$:

| String | Operation | Result |
|---|---|---|
| `"ii->"` | Trace (sum of diagonal) | `8` |
| `"ii->i"` | Diagonal vector | `[3, 5]` |
| `"ij->ji"` | Transpose | `[[3, 2], [1, 5]]` |
| `"i,i->"` | Dot product | `5` |
| `"i,j->ij"` | Outer product | `[[8, -2], [12, -3]]` |

Notice how Einstein notation also catches shape bugs immediately. If you try to contract two tensors along a shared axis letter whose sizes disagree, `einsum` raises an error rather than silently reshaping or broadcasting them. For multi-head attention, passing query and key tensors of shape $(2, 3, 2, 2)$ representing `(batch, time, heads, d_head)` into `"bthd,bshd->bhts"` sums over the head dimension `d` and returns scores of shape $(2, 2, 3, 3)$, with one $3 \times 3$ score grid per batch item and per head.

## Code

This script reproduces the batched product, the five small identities, and shows the multi-head attention score shape transformation.

```python
import numpy as np

A = np.array([[[1, 0, 2],
               [3, 1, 0]],
              [[0, 2, 1],
               [1, 1, 2]]], dtype=float)
B = np.array([[[2, 1],
               [0, 3],
               [1, 0]],
              [[1, 2],
               [3, 0],
               [0, 1]]], dtype=float)

C = np.einsum("bij,bjk->bik", A, B)
print("C shape:", C.shape)
print("C:\n", C)
print("matches A @ B:", np.allclose(C, A @ B))

M = np.array([[3.0, 1.0], [2.0, 5.0]])
u = np.array([2.0, 3.0])
v = np.array([4.0, -1.0])
print("trace ii->:", np.einsum("ii->", M))
print("diag ii->i:", np.einsum("ii->i", M))
print("transpose ij->ji:\n", np.einsum("ij->ji", M))
print("dot i,i->:", np.einsum("i,i->", u, v))
print("outer i,j->ij:\n", np.einsum("i,j->ij", u, v))

# Multi-head attention score shape: (batch, time, heads, d_head)
rng = np.random.default_rng(0)
Q = rng.normal(size=(2, 3, 2, 2))
K = rng.normal(size=(2, 3, 2, 2))
scores = np.einsum("bthd,bshd->bhts", Q, K)
print("Q shape:", Q.shape, "-> scores shape:", scores.shape)
```

## Where this shows up in LLMs

Transformer blocks pass order-3 tensors `(batch, seq, d_model)` between layers and reshape them into order-4 tensors `(batch, seq, heads, d_head)` inside attention. Writing `"bthd,bshd->bhts"` computes every head's query-key dot products and puts the head axis before the sequence axes in one readable line. Libraries such as NumPy and modern deep learning frameworks also optimize the contraction order automatically, avoiding large intermediate arrays when three or more tensors meet.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the Einstein string 'bij,bjk->bik', what happens to axis b and axis j?",
      "options": [
        "b is kept as a batch axis; j is multiplied and summed out",
        "Both b and j are summed out",
        "j is kept and b is transposed",
        "Neither axis affects the output"
      ],
      "answer": 0,
      "explain": "Because b appears on both sides of the arrow, each batch index is processed separately and kept. Because j only appears on the left, it is contracted (summed over)."
    },
    {
      "q": "Using the worked example, what is the entry C[0, 1, 0] of einsum('bij,bjk->bik', A, B)?",
      "options": ["4", "1", "6", "5"],
      "answer": 2,
      "explain": "Row 1 of A_0 is [3, 1, 0] and column 0 of B_0 is [2, 0, 1]. Their dot product is 3*2 + 1*0 + 0*1 = 6."
    },
    {
      "q": "Which Einstein string computes the outer product of two vectors u and v?",
      "options": ["i,i->", "i,j->j", "ij->ji", "i,j->ij"],
      "answer": 3,
      "explain": "Distinct labels i and j on the left that both appear on the right produce every pairwise product u[i] * v[j] without summing."
    },
    {
      "q": "In 'bthd,bshd->bhts', if Q and K have shape (2, 3, 2, 2), what is the output shape?",
      "options": ["(2, 3, 2, 3)", "(2, 2, 3, 3)", "(3, 2, 2, 3)", "(2, 3, 3, 2)"],
      "answer": 1,
      "explain": "Reading the output labels in order gives b=2, h=2, t=3, s=3, so the shape is (2, 2, 3, 3). Axis d is summed out."
    }
  ]
}
```
