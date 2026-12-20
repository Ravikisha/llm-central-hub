---
title: "NumPy arrays"
summary: "NumPy arrays store typed numbers in contiguous blocks and run vectorised arithmetic, forming the foundation of AI libraries."
---

A Python list can hold anything, but it is slow for maths. Each item is a separate object, and a loop has to visit them one by one. A NumPy **array** stores numbers of one type in a compact block of memory, with a fixed **shape** such as 3 rows and 4 columns. Operations run on the whole block at once, which is why every AI library uses arrays under the hood.

## One list of numbers, three shapes

The same twelve numbers can be read as a 2 by 6 grid, a 3 by 4 grid or a 4 by 3 grid. The shape changes how the numbers are arranged, not the numbers themselves. Click the top strip to change the shape. Hover a cell to see its row, its column and its position in the flat list.

```p5
// @title One list of 12 numbers, three shapes
// @height 340
// @caption Click the top strip to change the shape. Hover a cell to see its row, column and position in the flat list.
function sketch(p, size) {
  var shapes = [[2, 6], [3, 4], [4, 3]];
  var s = 1;
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mousePressed = function () {
    if (p.mouseY < 50) s = (s + 1) % shapes.length;
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var R = shapes[s][0], C = shapes[s][1];
    var cs = Math.min(56, (p.width - 60) / C, (p.height - 150) / R);
    var x0 = (p.width - cs * C) / 2, y0 = 100;
    p.noStroke(); p.textAlign(p.CENTER, p.CENTER);
    p.fill(20, 24, 31); p.textSize(14);
    p.text("shape (" + R + ", " + C + "), click here to change", p.width / 2, 22);
    p.fill(110, 118, 129); p.textSize(12);
    p.text("the same 12 numbers, read in order", p.width / 2, 42);
    var hr = -1, hc = -1;
    for (var r = 0; r < R; r++) for (var c = 0; c < C; c++) {
      var x = x0 + c * cs, y = y0 + r * cs;
      if (p.mouseX > x && p.mouseX < x + cs && p.mouseY > y && p.mouseY < y + cs) { hr = r; hc = c; }
    }
    for (var a = 0; a < R; a++) for (var b = 0; b < C; b++) {
      var on = a === hr && b === hc;
      p.stroke(20, 24, 31, 30); p.strokeWeight(1);
      p.fill(on ? p.color(255, 79, 31) : p.color(255));
      p.rect(x0 + b * cs + 2, y0 + a * cs + 2, cs - 4, cs - 4, 5);
      p.noStroke();
      p.fill(on ? p.color(255) : p.color(20, 24, 31));
      p.textSize(16);
      p.text(a * C + b + 1, x0 + b * cs + cs / 2, y0 + a * cs + cs / 2);
    }
    p.fill(20, 24, 31); p.textSize(15);
    if (hr >= 0) {
      p.text("row " + hr + ", column " + hc + ", flat position " + (hr * C + hc) + ", value " + (hr * C + hc + 1), p.width / 2, p.height - 24);
    } else {
      p.fill(110, 118, 129);
      p.text("hover a cell", p.width / 2, p.height - 24);
    }
  };
}
```

Positions start at 0 in both directions. The value in the top-left cell is 1, but its row and column are both 0.

## The idea

An array has a `shape` (how many entries along each axis) and a `dtype` (the type of every number, such as float64). Because every element has the same type, NumPy can skip the per-item checks that make a Python loop slow. You write `a + b` once and it adds every matching pair.

You index an array with one number per axis, so `a[1, 2]` means row 1, column 2 in a grid. Slicing creates a **view** into the same memory rather than a copy, so modifying a slice also changes the original array unless you call `.copy()`. Two operations matter most. The `@` operator multiplies a matrix by a vector, or a matrix by a matrix. The functions `sum`, `mean` and `max` reduce an array to a single number, and you can ask for them along one axis with `axis=0` (down the columns) or `axis=1` (across the rows).

## Formula

A matrix times a vector takes each row of the matrix, multiplies it by the vector entry by entry and adds the products:

$$
(\mathbf{M}\mathbf{v})_i = \sum_{j} M_{ij}\, v_j
$$

Here $M_{ij}$ is the entry in row $i$ and column $j$ of the matrix $\mathbf{M}$, and $v_j$ is entry $j$ of the vector $\mathbf{v}$. Each output entry is one dot product of a row with the vector, which is the operation from the vectors lesson.

## Worked example

Start with `a = [1, 2, 3, 4, 5, 6]`. Reshape it to shape (2, 3). The first row is `[1, 2, 3]` and the second is `[4, 5, 6]`. Index `[1, 2]` means row 1, column 2, so the value is 6.

The sum of all six entries is 1 + 2 + 3 + 4 + 5 + 6 = 21. The mean is 21 divided by 6, which is 3.5.

Now multiply a matrix by a vector. Let $\mathbf{M} = \begin{pmatrix}1 & 2\\3 & 4\end{pmatrix}$ and $\mathbf{v} = (1, 1)$. Row one dotted with the vector is 1·1 + 2·1 = 3. Row two gives 3·1 + 4·1 = 7. The result is `[3, 7]`.

## Try it

The block builds the same array, reshapes it, indexes it and runs the matrix times vector product from the worked example.

```python
import numpy as np

a = np.array([1, 2, 3, 4, 5, 6])
print("shape of a:", a.shape)

grid = a.reshape(2, 3)
print("grid:")
print(grid)
print("value at row 1, column 2:", grid[1, 2])

print("sum:", a.sum(), "mean:", a.mean())

M = np.array([[1, 2], [3, 4]])
v = np.array([1, 1])
print("M @ v:", M @ v)
print("column sums of grid:", grid.sum(axis=0))
```

## Where this shows up in LLMs

A language model is a long chain of matrix products. The weights are stored as arrays, an input sentence becomes an array of token embeddings, and each layer multiplies that array by a weight matrix. Batches are simply extra dimensions, so a batch of 32 sentences of 128 tokens is an array of shape (32, 128, embedding size). Libraries such as PyTorch use the same shape rules that NumPy taught you here.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the shape of np.arange(6).reshape(2, 3)?",
      "options": ["(2, 3)", "(6,)", "(3, 2)", "(3, 3)"],
      "answer": 0,
      "explain": "Reshape to 2 rows and 3 columns gives shape (2, 3). The (3, 2) answer swaps the axes, which is a different array."
    },
    {
      "q": "What is the sum of all entries of the array [1, 2, 3, 4, 5, 6]?",
      "options": ["6", "3.5", "720", "21"],
      "answer": 3,
      "explain": "1 + 2 + 3 + 4 + 5 + 6 is 21. The 3.5 is the mean, not the sum, and 720 is the product of the numbers."
    },
    {
      "q": "What does np.array([[1, 2], [3, 4]]) @ np.array([1, 1]) give?",
      "options": ["[4, 6]", "[3, 7]", "[1, 2, 3, 4]", "[2, 6]"],
      "answer": 1,
      "explain": "Row one gives 1 + 2 = 3 and row two gives 3 + 4 = 7. The [4, 6] answer adds the columns instead of the rows, which is a common mix-up."
    },
    {
      "q": "A grid has 3 rows and 4 columns. What is the flat position of the cell at row 1, column 2 (counting from 0)?",
      "options": ["5", "7", "6", "12"],
      "answer": 2,
      "explain": "The flat position is row times columns plus column, so 1 times 4 plus 2 is 6. The tempting 7 comes from counting positions from 1 instead of 0."
    }
  ]
}
```
