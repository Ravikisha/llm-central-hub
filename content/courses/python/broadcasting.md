---
title: "Broadcasting"
summary: "Broadcasting lets NumPy combine arrays of different shapes by stretching size-1 dimensions, avoiding explicit loops and copies."
---

Often you want to do the same thing to every row of a table. Add a tax to every price, or subtract the average height from every person's height. You could write a loop, but NumPy has a shortcut called **broadcasting**. It stretches a smaller array across a larger one so the operation applies to every entry, without you writing the loop or copying the data by hand.

## A column meets a row

Below, the left column holds three numbers and the top row holds three numbers. Each cell of the grid is the sum of its column entry and its row entry. Hover a cell to see which two numbers it uses. The highlight shows the row and column that met.

```p5
// @title Broadcasting: a column and a row meet in a grid
// @height 340
// @caption Hover a cell. Its value is the left column entry plus the top row entry, and the blue cells show the two inputs.
function sketch(p, size) {
  var col = [1, 2, 3], row = [10, 20, 30];
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.draw = function () {
    p.background(250, 250, 251);
    var c = Math.min(64, (p.width - 140) / 3);
    var x0 = p.width / 2 - c * 1.5 + 30, y0 = 110;
    var hi = -1, hj = -1;
    for (var i = 0; i < 3; i++) for (var j = 0; j < 3; j++) {
      var x = x0 + j * c, y = y0 + i * c;
      if (p.mouseX > x && p.mouseX < x + c && p.mouseY > y && p.mouseY < y + c) { hi = i; hj = j; }
    }
    p.noStroke(); p.textAlign(p.CENTER, p.CENTER); p.textSize(15);
    for (var j2 = 0; j2 < 3; j2++) {
      p.fill(hj === j2 ? p.color(36, 70, 216) : p.color(110, 118, 129));
      p.text(row[j2], x0 + j2 * c + c / 2, y0 - 22);
    }
    for (var i2 = 0; i2 < 3; i2++) {
      p.fill(hi === i2 ? p.color(36, 70, 216) : p.color(110, 118, 129));
      p.text(col[i2], x0 - 22, y0 + i2 * c + c / 2);
    }
    for (var a = 0; a < 3; a++) for (var b = 0; b < 3; b++) {
      var on = (a === hi && b === hj);
      var inLine = (a === hi || b === hj);
      p.stroke(20, 24, 31, 30); p.strokeWeight(1);
      p.fill(on ? p.color(255, 79, 31) : (inLine ? p.color(36, 70, 216, 28) : p.color(255)));
      p.rect(x0 + b * c, y0 + a * c, c, c);
      p.noStroke();
      p.fill(on ? p.color(255) : p.color(20, 24, 31));
      p.text(col[a] + row[b], x0 + b * c + c / 2, y0 + a * c + c / 2);
    }
    p.fill(20, 24, 31); p.textSize(15);
    if (hi >= 0) {
      p.text("row " + hi + ", column " + hj + ": " + col[hi] + " + " + row[hj] + " = " + (col[hi] + row[hj]), p.width / 2, p.height - 16);
    } else {
      p.fill(110, 118, 129);
      p.text("hover a cell", p.width / 2, p.height - 16);
    }
    p.fill(110, 118, 129); p.textSize(13);
    p.text("column values on the left, row values on top", p.width / 2, 22);
  };
}
```

The 3 by 1 column was stretched across three columns, and the 1 by 3 row was stretched down three rows. Neither was copied in memory as a full grid; NumPy simply reads the same entry more than once.

## The rule

NumPy compares shapes from the right. Two dimensions are compatible if they are equal, or if one of them is 1. A dimension of size 1 is stretched to match the other. A shape of `(3,)` and a shape of `(3, 1)` are compatible, and the result has shape `(3, 3)`. If you see a shape error from a broadcast, the usual cause is a dimension that is neither equal nor 1.

When shapes fail to align, the fix is almost always to add a size-1 axis explicitly so NumPy knows which direction to stretch. For example, subtracting a row mean of shape `(3,)` from a table of shape `(3, 2)` fails because the trailing dimensions `3` and `2` do not match. Reshaping the mean to `(3, 1)` aligns it with the rows, and broadcasting then subtracts each row's mean across both columns. Keeping track of shapes before every operation prevents silent mistakes too: accidentally adding a `(3,)` vector to a `(3, 3)` table succeeds by stretching across rows instead of columns, which gives wrong numbers with no error at all.

## Worked example

Take the prices `[10.0, 20.0, 30.0]` and add 10% tax. Multiply the whole array by 1.1. NumPy stretches the single number 1.1 to match each price, giving `[11.0, 22.0, 33.0]`.

Now a table. Let $\mathbf{X}$ have two features for three people: `[[1, 2], [3, 4], [5, 6]]`. The average of each feature is found down the columns, which gives `[3, 4]`, the mean of 1, 3, 5 and the mean of 2, 4, 6. Subtracting that vector from every row is broadcasting. The first row becomes `[1 - 3, 2 - 4] = [-2, -2]`, the second becomes `[0, 0]` and the third becomes `[2, 2]`. Each column now has mean zero.

## Formula

Centring a feature column is the usual way to prepare data:

$$
x'_{ij} = x_{ij} - \bar{x}_j, \qquad \bar{x}_j = \frac{1}{n}\sum_{i=1}^{n} x_{ij}
$$

Here $x_{ij}$ is feature $j$ of example $i$, $n$ is the number of examples and $\bar{x}_j$ is the mean of feature $j$. The mean vector has one entry per feature, and broadcasting subtracts it from every row of $\mathbf{X}$.

## Try it

The block reproduces the price example, the centring example and the grid from the picture.

```python
import numpy as np

prices = np.array([10.0, 20.0, 30.0])
print("with 10% tax:", prices * 1.1)

col = np.array([[1], [2], [3]])
row = np.array([10, 20, 30])
grid = col + row
print("grid shape:", grid.shape)
print(grid)

X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
mean = X.mean(axis=0)
print("feature means:", mean)
print("centred:")
print(X - mean)
print("new column means:", (X - mean).mean(axis=0))
```

## Where this shows up in LLMs

Every layer of a neural network adds a bias vector to a batch of activations, and that addition is broadcasting. Layer normalization subtracts a mean and divides by a standard deviation for each token, again across a batch, and the same stretching happens behind the scenes. When you read model code that looks like `x * scale + shift`, the scale and shift are usually smaller arrays that broadcast across the whole batch.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the shape of a (3, 1) column array plus a (3,) row array?",
      "options": ["(3,)", "(3, 3)", "(3, 1, 3)", "It raises an error"],
      "answer": 1,
      "explain": "The column is stretched across three columns and the row down three rows, giving a 3 by 3 grid. The (3,) answer loses the column dimension, which broadcasting does not do."
    },
    {
      "q": "X - X.mean(axis=0) centres each of what?",
      "options": ["Each row", "The whole array's mean", "Each column", "Nothing changes"],
      "answer": 2,
      "explain": "axis=0 takes the mean down each column, so each column is centred to mean zero. Rows are not centred, and the overall mean is not removed, because each column has its own mean."
    },
    {
      "q": "In the grid from the picture, what is the value at row 1, column 2 (counting from 0)?",
      "options": ["32", "23", "33", "12"],
      "answer": 0,
      "explain": "Column entry 1 is 2 and row entry 2 is 30, so 2 + 30 = 32. The 23 swaps the two inputs' positions, which is a common mistake when reading a grid."
    },
    {
      "q": "Which statement about broadcasting is true?",
      "options": ["Both arrays must have identical shapes", "It works only on Python lists", "It always makes the result bigger in memory", "A dimension of size 1 is stretched to match the other"],
      "answer": 3,
      "explain": "Broadcasting stretches size-1 dimensions to match. Identical shapes are not required, and the stretch is not stored as a full copy, so the last option is false."
    }
  ]
}
```
