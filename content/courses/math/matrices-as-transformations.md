---
title: "Matrices as transformations"
summary: "A matrix is a function that moves arrows. Feed it a point and it returns a new one, bending the whole grid."
---

A neural network is mostly one operation repeated: multiply a list of numbers by a matrix. Before the numbers mean anything, you need a picture of what a matrix does to space. This lesson gives you that picture.

## Drag the grid

Drag anywhere on the canvas. Left and right slant the grid. Up and down stretch it. The blue square is the **unit square**, the square with corners at (0, 0), (1, 0), (1, 1) and (0, 1). Watch where it lands. The grid is the matrix's own list of numbers, moved as a whole.

```p5
// @title Matrix as a machine that moves the grid
// @height 360
// @caption Drag anywhere. Horizontal position sets the slant, vertical position sets the stretch. Watch the blue square and the grid bend together.
function sketch(p, size) {
  var k = 0.5;   // slant: the top-right entry of the matrix
  var sx = 1.0;  // stretch: the top-left entry of the matrix
  var S = 36;    // pixels per unit
  function X(x) { return p.width / 2 + x * S; }
  function Y(y) { return p.height / 2 - y * S; }
  function T(x, y) { return { x: sx * x + k * y, y: y }; }
  function update() {
    k = Math.max(-2, Math.min(2, (p.mouseX - p.width / 2) / (S * 2)));
    sx = Math.max(0.2, Math.min(2.5, 1 + (p.height / 2 - p.mouseY) / (S * 2)));
  }
  function seg(a, b) {
    var q = T(a[0], a[1]), r = T(b[0], b[1]);
    p.line(X(q.x), Y(q.y), X(r.x), Y(r.y));
  }
  function arrow(v, r, g, b) {
    var x1 = X(0), y1 = Y(0), x2 = X(v.x), y2 = Y(v.y);
    p.stroke(r, g, b); p.strokeWeight(3); p.line(x1, y1, x2, y2);
    var ang = Math.atan2(y2 - y1, x2 - x1), h = 10;
    p.noStroke(); p.fill(r, g, b);
    p.triangle(x2, y2,
      x2 - h * Math.cos(ang - 0.42), y2 - h * Math.sin(ang - 0.42),
      x2 - h * Math.cos(ang + 0.42), y2 - h * Math.sin(ang + 0.42));
  }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mousePressed = function () { update(); };
  p.mouseDragged = function () { update(); };
  p.draw = function () {
    p.background(250, 250, 251);
    p.stroke(20, 24, 31, 40); p.strokeWeight(1);
    for (var i = -4; i <= 4; i++) {
      seg([i, -4], [i, 4]);
      seg([-4, i], [4, i]);
    }
    var c = [T(0, 0), T(1, 0), T(1, 1), T(0, 1)];
    p.noStroke(); p.fill(36, 70, 216, 45);
    p.beginShape();
    for (var j = 0; j < 4; j++) p.vertex(X(c[j].x), Y(c[j].y));
    p.endShape(p.CLOSE);
    arrow(T(1, 0), 255, 79, 31);
    arrow(T(0, 1), 14, 140, 122);
    p.noStroke(); p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("M = [[" + sx.toFixed(2) + ", " + k.toFixed(2) + "], [0, 1]]", 12, 10);
    p.text("Area scale (det M) = " + sx.toFixed(2), 12, 30);
    p.fill(110, 118, 129);
    p.text("Orange arrow: where (1, 0) lands. Teal arrow: where (0, 1) lands.", 12, p.height - 26);
  };
}
```

## The idea

A 2 by 2 matrix has four numbers, and it is easiest to read it as two columns. The first column is where the arrow $(1, 0)$ lands. The second column is where $(0, 1)$ lands. Those two arrows are the **basis**. Any point is a mix of them, so once you know where the basis lands, you know where every point lands.

This explains why the grid stays a grid. Straight lines stay straight, parallel lines stay parallel, and the origin stays put. The matrix only bends the space; it never tears it.

The arithmetic for applying a matrix to a point is a short formula. For a matrix with entries $a, b, c, d$ and a point with coordinates $x, y$:

$$
\begin{pmatrix} a & b \\ c & d \end{pmatrix}
\begin{pmatrix} x \\ y \end{pmatrix}
=
\begin{pmatrix} ax + by \\ cx + dy \end{pmatrix}
$$

Here $a, b, c, d$ are the four entries of the matrix, and $x, y$ are the input coordinates. The output is a new point. Read it as a mix too: the input point's $x$ weights the first column and its $y$ weights the second.

## The worked example

Take $M = \begin{pmatrix} 2 & 1 \\ 0 & 1 \end{pmatrix}$. Its columns are $(2, 0)$ and $(1, 1)$.

1. Where $(1, 0)$ lands: the first column, $(2, 0)$.
2. Where $(0, 1)$ lands: the second column, $(1, 1)$.
3. Where the point $(3, 2)$ lands. Mix the columns with weights 3 and 2: $3(2, 0) + 2(1, 1) = (6, 0) + (2, 2) = (8, 2)$. The formula agrees: $2 \cdot 3 + 1 \cdot 2 = 8$ and $0 \cdot 3 + 1 \cdot 2 = 2$.
4. Where the unit square goes. Its corners map to $(0,0)$, $(2,0)$, $(3,1)$ and $(1,1)$. That shape is a parallelogram with base 2 and height 1, so its area is 2. The **determinant** predicts this: $\det M = 2 \cdot 1 - 1 \cdot 0 = 2$. The determinant is the factor by which the matrix scales area.

If the determinant were 0, the square would collapse onto a line. Two different inputs would land on the same output, and no matrix could undo that. Keep this in mind for later.

Because every grid cell is a shifted copy of the unit square, a matrix scales the area of *any* shape by the same factor $|\det M|$. If a determinant is negative, the transformation also flips the space like a mirror, turning the orientation of the basis arrows inside out. Notice in our example that the slant entry $k = 1$ slides the top edge sideways without changing the height of the parallelogram, which is why the area stays equal to the horizontal stretch $2$.

## Chaining two transformations

Applying one matrix $M$ and then a second matrix $B$ moves a point $\mathbf{x}$ to $B(M\mathbf{x}) = (BM)\mathbf{x}$. Matrix multiplication represents doing one transformation after another, reading right to left. Because order matters in geometry (slanted then stretched is usually different from stretched then slanted), $BM$ and $MB$ are rarely equal. Their determinants, however, simply multiply: if the first matrix scales area by $\det M$ and the second by $\det B$, the combined transformation scales area by $\det B \cdot \det M$.

## Try it in Python

This reproduces every number above.

```python
import numpy as np

M = np.array([[2, 1],
              [0, 1]])

print("e1 lands at", M @ np.array([1, 0]))
print("e2 lands at", M @ np.array([0, 1]))
print("point (3, 2) lands at", M @ np.array([3, 2]))

# Corners of the unit square, one per column
corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]).T
moved = M @ corners
print("moved corners:")
print(moved)

# Shoelace formula: area of the moved polygon
x, y = moved[0], moved[1]
area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))
print("area after transform:", area)
print("determinant:", round(np.linalg.det(M), 3))
```

## Where this shows up in LLMs

A linear layer in a transformer computes $y = Wx + b$, where $W$ is a matrix. Attention turns each token's embedding into query, key and value vectors with three such matrices. Each one slants, stretches and rotates the embedding space, and training chooses the entries so that useful directions get emphasized.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In a 2 by 2 matrix, what does the first column tell you?",
      "options": ["The determinant", "Where the arrow (1, 0) lands", "How long the matrix is", "Which inputs the matrix ignores"],
      "answer": 1,
      "explain": "The columns are the images of the basis arrows. The first column is where (1, 0) lands. The determinant is a different number built from all four entries."
    },
    {
      "q": "For M = [[2, 1], [0, 1]], what is M times the point (1, 1)?",
      "options": ["(1, 2)", "(2, 2)", "(3, 1)", "(2, 1)"],
      "answer": 2,
      "explain": "Row one gives 2 times 1 plus 1 times 1, which is 3. Row two gives 0 plus 1, which is 1. Picking (2, 1) would mean reading the columns wrongly."
    },
    {
      "q": "The determinant of M is 2. A shape of area 1 is transformed by M. What is its new area?",
      "options": ["2", "1/2", "1", "4"],
      "answer": 0,
      "explain": "The determinant is the area scaling factor, so area 1 becomes area 2. Doubling the determinant is wrong: area scales by the determinant itself, not its square."
    },
    {
      "q": "What is lost when a matrix has determinant 0?",
      "options": ["The origin", "The sign of the numbers", "Nothing, the map can always be undone", "Some information, since two different inputs can land on one output"],
      "answer": 3,
      "explain": "A zero determinant squashes the plane onto a line, so distinct points collide. Such a map cannot be reversed, which is why the determinant matters."
    }
  ]
}
```
