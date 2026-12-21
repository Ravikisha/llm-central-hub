---
title: "Rotary embeddings and long context"
summary: "Rotary embeddings turn each query and key by an angle set by its position, so attention scores depend only on how far apart two tokens are."
---

A model trained on 2,048 tokens is often asked to read 8,000. Position signals learned or built for short inputs can break at the edge of what the model has seen. Rotary position embeddings (RoPE) take a different route: they encode position by rotating the query and key vectors, so the relative distance between two tokens shows up directly in their dot product.

Drag the orange vector's position with the mouse. The orange arrow is a query at position $m$, and the blue arrow is a key at position $m$ plus an offset. Move the mouse left and right, then press the up and down arrow keys to change the offset. Watch the dot product at the bottom.

```p5
// @title Rotary positions and the dot product
// @height 340
// @caption Move the mouse to change the position. Press the up and down arrow keys (pointer over the canvas) to change the offset. The dot product changes only with the offset.
function sketch(p, size) {
  var theta = 0.5;
  var q = [1.0, 0.5], k = [0.8, -0.3];
  var m = 0, off = 1;
  function rotv(v, a) {
    return [v[0] * Math.cos(a) - v[1] * Math.sin(a), v[0] * Math.sin(a) + v[1] * Math.cos(a)];
  }
  function arrow(x0, y0, x1, y1, c) {
    p.stroke(c[0], c[1], c[2]); p.strokeWeight(2.5);
    p.line(x0, y0, x1, y1);
    p.noStroke(); p.fill(c[0], c[1], c[2]);
    p.circle(x1, y1, 8);
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseMoved = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width) {
      m = Math.max(0, Math.min(12, Math.floor(p.mouseX / p.width * 13)));
    }
  };
  p.keyPressed = function () {
    var inside = p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height;
    if (!inside) return true;
    if (p.keyCode === p.UP_ARROW) off = Math.min(6, off + 1);
    if (p.keyCode === p.DOWN_ARROW) off = Math.max(0, off - 1);
    return false;
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var cx = p.width * 0.3, cy = p.height * 0.5;
    var s = Math.min(p.width * 0.22, p.height * 0.36) / 1.2;
    p.noFill(); p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.circle(cx, cy, 2 * s * 1.2);
    p.line(cx - s * 1.3, cy, cx + s * 1.3, cy);
    p.line(cx, cy - s * 1.3, cx, cy + s * 1.3);
    var qr = rotv(q, m * theta), kr = rotv(k, (m + off) * theta);
    arrow(cx, cy, cx + qr[0] * s, cy - qr[1] * s, [255, 79, 31]);
    arrow(cx, cy, cx + kr[0] * s, cy - kr[1] * s, [36, 70, 216]);
    var d = qr[0] * kr[0] + qr[1] * kr[1];
    var tx = p.width * 0.56, ty = p.height * 0.28;
    p.noStroke(); p.fill(20, 24, 31); p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("query position m = " + m, tx, ty);
    p.text("key position m + offset = " + (m + off), tx, ty + 24);
    p.text("offset = " + off, tx, ty + 48);
    p.text("q . k = " + d.toFixed(3), tx, ty + 84);
    p.fill(110, 118, 129);
    p.text("Mouse moves m. Up and down change the offset.", tx, ty + 120, p.width - tx - 20);
  };
}
```

## Why absolute positions break

The original transformer added a position vector to each token, and learned models often keep one trainable vector per position up to a fixed maximum. A position beyond that maximum has no vector at all. Even a formula, such as the sine waves used in the earlier lesson, produces values the model never saw during training when the input runs longer. The attention patterns then drift into behaviour the model has not learned.

What the model really needs is a rule that handles any distance. Relative position is that rule. If the score between two tokens depends only on how far apart they are, the model can apply what it learned at distance 3 to any pair at distance 3, wherever they sit.

## Rotation as the position signal

RoPE works on pairs of dimensions. Take a query vector and split it into 2-dimensional pairs $(x_{2i}, x_{2i+1})$. At position $m$, rotate each pair by an angle $m\theta_i$:

$$
\begin{pmatrix} x'_{2i} \\ x'_{2i+1} \end{pmatrix} =
\begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix}
\begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}, \qquad \theta_i = 10000^{-2i/d}
$$

$m$ is the token's position, and $R(a)$ is the 2-d rotation matrix by angle $a$. $\theta_i$ is the frequency of pair $i$, and $d$ is the vector width. Each pair has its own frequency. Pair 0 turns fast, and the later pairs turn more slowly, as in the sine waves from the positional encoding lesson. The same rotation is applied to keys, using their own positions.

## The key property, in two dimensions

Let a query $\mathbf{q}$ sit at position $m$ and a key $\mathbf{k}$ at position $n$. The score is the dot product of the rotated vectors. A rotation matrix is orthogonal, so $R(a)^{\top} = R(-a)$, and $R(a)^{\top} R(b) = R(b - a)$. Then

$$
(R(m\theta)\mathbf{q})^{\top} (R(n\theta)\mathbf{k}) = \mathbf{q}^{\top} R(-m\theta) R(n\theta) \mathbf{k} = \mathbf{q}^{\top} R((n - m)\theta)\, \mathbf{k}.
$$

The result depends on $n - m$, the offset, and not on $m$ or $n$ separately. Shifting both tokens by the same amount changes nothing. For a full vector, this holds pair by pair, so the whole score depends only on relative position.

## The worked example

Take $\theta = 0.5$ radians, $\mathbf{q} = [1.0, 0.5]$ and $\mathbf{k} = [0.8, -0.3]$.

- Query at position 0: no rotation, so $[1.000, 0.500]$.
- Query at position 1: rotate by 0.5 rad. $\cos 0.5 = 0.878$, $\sin 0.5 = 0.479$, giving $[0.638, 0.918]$.
- Query at position 2: rotate by 1.0 rad, giving $[0.120, 1.112]$.

Now the scores. Pairs with offset 1, namely $(0,1)$, $(1,2)$ and $(2,3)$, all give $0.906$. Pairs with offset 2, $(0,2)$ and $(1,3)$, both give $0.940$. The offset-0 pairs $(0,0)$, $(1,1)$ and $(2,2)$ all give $0.650$, which equals the plain unrotated dot product, because a token compared with itself has no relative rotation.

So the score is fixed by the offset, and the absolute position has no effect. The two offsets differ, as the formula predicts. The code below reproduces these numbers.

```python
import numpy as np

theta = 0.5
q = np.array([1.0, 0.5])
k = np.array([0.8, -0.3])

def rot(v, m):
    a = m * theta
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return R @ v

for m in range(3):
    print("q at position", m, rot(q, m).round(3))

print("offset 0:", [round(float(rot(q, m) @ rot(k, m)), 3) for m in range(3)])
print("offset 1:", [round(float(rot(q, m) @ rot(k, m + 1)), 3) for m in range(3)])
print("offset 2:", [round(float(rot(q, m) @ rot(k, m + 2)), 3) for m in range(2)])
print("unrotated q . k:", round(float(q @ k), 3))

d, base = 4, 10000
print("pair frequencies:", [round(base ** (-2 * i / d), 3) for i in range(d // 2)])
```

## Context extension, at a concept level

Because a RoPE model learned rotation angles for the lengths it was trained on, a longer input pushes some angles into a range the model never saw. One family of ideas, often called position interpolation, rescales the positions so that a longer input maps back into the range seen in training. The model then sees angles it knows, at the cost of closer spacing between neighbouring tokens. Other approaches change the per-pair frequencies instead. The details and their trade-offs are research topics, and this lesson does not claim measured results for any of them.

## Where this shows up in LLMs

Most recent decoder-only language models use RoPE, or a close variant, on the queries and keys of each attention layer. Its relative property is one reason these models can be extended to longer inputs with modest changes, rather than retraining a fixed position table from scratch.

```quiz
{
  "questions": [
    {
      "q": "Why do learned absolute position vectors struggle with inputs longer than training?",
      "options": [
        "They are rotated by the wrong angle",
        "There is no vector for positions beyond the trained maximum",
        "They make the dot product symmetric",
        "They double the width of the model"
      ],
      "answer": 1,
      "explain": "A learned table has one vector per trained position, so positions past the maximum have nothing to look up. Rotation angles are a formula, which is why RoPE can be extended in principle."
    },
    {
      "q": "In the worked example, the score for the pair (1, 3), which has offset 2, is 0.940. What does the score for the pair (0, 2) equal?",
      "options": [
        "0.906",
        "0.650",
        "0.940",
        "0.120"
      ],
      "answer": 2,
      "explain": "Both pairs have offset 2, and the score depends only on the offset, so (0, 2) also gives 0.940. The 0.906 value belongs to offset 1, and 0.650 is the offset-0 value."
    },
    {
      "q": "Which identity makes the RoPE score depend only on n minus m?",
      "options": [
        "R(a) transpose times R(b) equals R(b minus a)",
        "R(a) plus R(b) equals R(a + b)",
        "The cosine of a equals the sine of a",
        "R(a) times its inverse equals the zero matrix"
      ],
      "answer": 0,
      "explain": "Rotation matrices satisfy R(a) transpose equal to R(minus a), so R(a) transpose times R(b) equals R(b minus a). The tempting identity R(a) times its inverse gives the identity matrix, not zero."
    },
    {
      "q": "Why does the pair with the largest frequency change fastest between neighbouring positions?",
      "options": [
        "Its values are always the largest in the vector",
        "It is applied only to keys",
        "It uses a different base than the others",
        "Its rotation angle grows fastest with position"
      ],
      "answer": 3,
      "explain": "The angle for pair i is position times theta_i, so a large theta_i produces a large angle step per position. Pairs with small theta_i turn slowly and act as long-range signals."
    }
  ]
}
```
