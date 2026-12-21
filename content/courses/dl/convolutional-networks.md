---
title: "Convolutional networks"
summary: "A convolution slides one small set of shared weights across an image, so a pattern detector runs at every position."
---

A fully connected layer treats every pixel as a separate input. A 224 by 224 colour image has about 150,000 numbers, so a dense layer would need a separate weight for every pixel and every neuron. Worse, it would have to learn the same cat-ear pattern again for every position where a cat might appear. A **convolutional network** avoids both problems by looking at small patches and reusing the same few weights everywhere.

Drag across the left grid and watch the right grid fill in. The orange box is a 3 by 3 **kernel** sitting over the input, and each output cell is the value the kernel produces at that spot.

```p5
// @title Drag a kernel over the grid
// @height 360
// @caption Drag across the left grid, or press arrow keys with the pointer over the canvas. Watch the right grid fill in, one value per kernel position.
function sketch(p, size) {
  var N = 5, CELL = 48;
  var X = [[0,0,0,0,0],[0,1,1,1,0],[0,1,1,1,0],[0,1,1,1,0],[0,0,0,0,0]];
  var K = [[-1,0,1],[-2,0,2],[-1,0,1]];
  var out = [];
  var cr = 2, cc = 2;
  var ix = 30, ox = 0, top = 80;
  function at(r, c) { return (r < 0 || c < 0 || r >= N || c >= N) ? 0 : X[r][c]; }
  function compute(r, c) {
    var s = 0;
    for (var a = 0; a < 3; a++) {
      for (var b = 0; b < 3; b++) { s += K[a][b] * at(r + a - 1, c + b - 1); }
    }
    out[r][c] = s;
  }
  function setCentre(r, c) {
    cr = Math.max(0, Math.min(N - 1, r));
    cc = Math.max(0, Math.min(N - 1, c));
    compute(cr, cc);
  }
  function pick() {
    if (p.mouseX >= ix && p.mouseY >= top && p.mouseX < ix + N * CELL && p.mouseY < top + N * CELL) {
      setCentre(Math.floor((p.mouseY - top) / CELL), Math.floor((p.mouseX - ix) / CELL));
    }
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
    for (var r = 0; r < N; r++) { out.push([]); for (var c = 0; c < N; c++) { out[r].push(null); } }
    ox = p.width - 30 - N * CELL;
    setCentre(2, 2);
  };
  p.mousePressed = pick;
  p.mouseDragged = pick;
  p.keyPressed = function () {
    var inside = p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height;
    if (!inside) return true;
    if (p.keyCode === p.LEFT_ARROW) setCentre(cr, cc - 1);
    else if (p.keyCode === p.RIGHT_ARROW) setCentre(cr, cc + 1);
    else if (p.keyCode === p.UP_ARROW) setCentre(cr - 1, cc);
    else if (p.keyCode === p.DOWN_ARROW) setCentre(cr + 1, cc);
    else return true;
    return false;
  };
  p.draw = function () {
    ox = p.width - 30 - N * CELL;
    p.background(250, 250, 251);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.noStroke();
    p.fill(20, 24, 31);
    p.text("Input", ix, 50);
    p.text("Output, one value per kernel position", ox, 50);
    for (var r = 0; r < N; r++) {
      for (var c = 0; c < N; c++) {
        var x1 = ix + c * CELL, y1 = top + r * CELL;
        var x2 = ox + c * CELL;
        p.stroke(20, 24, 31, 30);
        p.strokeWeight(1);
        if (X[r][c] === 1) p.fill(36, 70, 216); else p.fill(250, 250, 251);
        p.rect(x1, y1, CELL, CELL);
        p.noStroke();
        p.textAlign(p.CENTER, p.CENTER);
        p.fill(X[r][c] === 1 ? 250 : 110, X[r][c] === 1 ? 250 : 118, X[r][c] === 1 ? 251 : 129);
        p.text(X[r][c], x1 + CELL / 2, y1 + CELL / 2);
        p.stroke(20, 24, 31, 30);
        p.fill(out[r][c] === null ? 250 : 20, out[r][c] === null ? 250 : 24, out[r][c] === null ? 251 : 31, out[r][c] === null ? 255 : 30);
        p.rect(x2, y1, CELL, CELL);
        if (out[r][c] !== null) {
          p.noStroke();
          var v = out[r][c];
          if (v > 0) p.fill(14, 140, 122); else if (v < 0) p.fill(255, 79, 31); else p.fill(110, 118, 129);
          p.text(v, x2 + CELL / 2, y1 + CELL / 2);
        }
      }
    }
    p.noFill();
    p.stroke(255, 79, 31);
    p.strokeWeight(3);
    p.rect(ix + (cc - 1) * CELL, top + (cr - 1) * CELL, 3 * CELL, 3 * CELL);
    p.rect(ox + cc * CELL, top + cr * CELL, CELL, CELL);
    p.noStroke();
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("Kernel centre at row " + (cr + 1) + ", column " + (cc + 1) + ": output " + out[cr][cc], ix, top + N * CELL + 14);
  };
}
```

## The idea: a sliding dot product

To apply a kernel, place it over a patch of the input the same size as the kernel. Multiply each kernel weight by the pixel beneath it, then add up the nine products. That single number becomes one cell of the output, often called a feature map. Then slide the kernel one step and repeat. Mathematically this is a dot product between the kernel and each patch, which is why the operation is sometimes called a sliding dot product. (Strictly, deep learning libraries compute cross-correlation, which does not flip the kernel. Nothing in the idea changes.)

The important part is that the nine weights are the same at every position. This is **weight sharing**. A 3 by 3 convolution on a 1,000 by 1,000 image still has only nine weights and one bias. The layer asks one question, "does this patch look like a vertical edge?", and asks it everywhere.

## Output size

Three settings decide how big the output is. The **kernel size** $k$ is the width of the square kernel. The **stride** $s$ is how many pixels the kernel moves each step. The **padding** $p$ is how many rows and columns of zeros are added around the border. For an input of width $n$, the output width is

$$
n_{out} = \frac{n + 2p - k}{s} + 1
$$

The $2p$ term counts padding on both sides. If the division does not come out whole, round down. Padding of 1 with a 3 by 3 kernel keeps the size the same, which is why it is so common.

## The worked example

Take the 5 by 5 input from the picture, with a 1-pixel border of zeros added around it, a stride of 1, and the Sobel-style vertical edge kernel

$$
K = \begin{pmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{pmatrix}
$$

Number the output rows and columns from 1. The first output value is centred on input cell (1, 1). The kernel covers the border zeros above and to the left, and the input values below and to the right. Only the bottom-right part of the kernel touches a 1, so the answer is $1 \times 1 = 1$.

Row 1 of the output is the same calculation at each column. Each value is the right column of the window minus the left column, weighted by the kernel's bottom row $(-1, 0, 1)$. Input row 2 is $(0, 1, 1, 1, 0)$, so the differences are:

- column 1: $1 - 0 = 1$
- column 2: $1 - 0 = 1$
- column 3: $1 - 1 = 0$
- column 4: $0 - 1 = -1$
- column 5: $0 - 1 = -1$

Row 1 of the output is therefore $(1, 1, 0, -1, -1)$.

Row 2 is centred on input row 2. The kernel now covers input rows 1, 2 and 3. Row 1 is all zeros, so it adds nothing. Row 2 is weighted by the kernel's middle row $(-2, 0, 2)$, which doubles the difference, and row 3 is weighted by the bottom row, which matches row 2 exactly. So each value is $2 \times d + 1 \times d = 3d$, where $d$ is the difference from the list above. Row 2 of the output is $(3, 3, 0, -3, -3)$.

The Python block below computes all 25 values. Rows 3 to 5 come out as $(4, 4, 0, -4, -4)$, $(3, 3, 0, -3, -3)$ and $(1, 1, 0, -1, -1)$. The strong middle row, where the kernel sees a full band of ones, is the largest response.

Output size checks use the same formula. A 5 by 5 input with $p = 1$, $k = 3$ and $s = 1$ gives $(5 + 2 - 3) / 1 + 1 = 5$, matching the grid. A 7 by 7 input with $p = 0$, $k = 3$ and $s = 2$ gives $(7 - 3) / 2 + 1 = 3$.

## Code

```python
import numpy as np

X = np.array([[0,0,0,0,0],
              [0,1,1,1,0],
              [0,1,1,1,0],
              [0,1,1,1,0],
              [0,0,0,0,0]], dtype=float)
K = np.array([[-1,0,1],
              [-2,0,2],
              [-1,0,1]], dtype=float)

def conv2d(x, k, pad=0, stride=1):
    xp = np.pad(x, pad)                       # zero border
    m = (xp.shape[0] - k.shape[0]) // stride + 1
    out = np.zeros((m, m))
    for i in range(m):
        for j in range(m):
            patch = xp[i*stride:i*stride+3, j*stride:j*stride+3]
            out[i, j] = np.sum(patch * k)     # sliding dot product
    return out

def out_size(n, k, p, s):
    return (n + 2*p - k) // s + 1

Y = conv2d(X, K, pad=1, stride=1)
print("output:")
print(Y.astype(int))
print("row 1:", Y[0].astype(int).tolist())
print("row 2:", Y[1].astype(int).tolist())
print("size A:", out_size(5, 3, 1, 1))
print("size B:", out_size(7, 3, 0, 2))
print("weights in the layer:", K.size, "versus", 100*100, "pixels for a dense neuron")
```

## Receptive field and depth

The **receptive field** of a unit is the patch of the original input that can affect it. One 3 by 3 convolution sees a 3 by 3 patch. A second 3 by 3 layer looks at a 3 by 3 grid of first-layer units, and each of those sees 3 by 3 pixels, so the second unit sees 5 by 5 pixels. Each stride-1 layer of kernel size $k$ widens the field by $k - 1$, so $L$ layers give $1 + L(k - 1)$. Three stacked 3 by 3 layers see a 7 by 7 patch. Depth lets small kernels cover large regions without any large kernel.

## Translation equivariance and pooling

Shift the input by two pixels and the output shifts by two pixels. The values do not change, only their position. This property is **translation equivariance**, and weight sharing produces it directly, because the same detector runs everywhere. It is not invariance: the feature map still records where things are. Pooling adds a little invariance. A max pooling layer takes the largest value in each 2 by 2 block, moves the window by 2, and halves the width, so a feature that moves by one pixel usually still wins its block.

## Where this shows up in LLMs

Vision transformers, which sit inside many multimodal language models, start by cutting an image into square patches and projecting each one into a vector. That step is a convolution whose kernel size and stride both equal the patch size. Speech models often begin with 1-D convolutions over the audio waveform for the same reason: a short pattern is useful wherever it occurs.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A 32 by 32 input has kernel size 3, padding 1 and stride 2. What is the output width?",
      "options": ["15", "17", "16", "32"],
      "answer": 2,
      "explain": "The formula gives (32 + 2 - 3) / 2 + 1, which is 31 / 2 = 15.5. Round down to 15, then add 1 to get 16. The tempting 15 forgets the final plus one."
    },
    {
      "q": "Three stacked 3 by 3 convolutions with stride 1 are applied in sequence. What is the receptive field of one unit in the third layer?",
      "options": ["5 by 5", "6 by 6", "9 by 9", "7 by 7"],
      "answer": 3,
      "explain": "Each layer adds k - 1 = 2 to the field, so 1 + 3 x 2 = 7. The tempting 9 by 9 multiplies the kernel sizes, which is not how the field grows."
    },
    {
      "q": "In the worked example, output row 2 has the value 0 in the middle column. Why?",
      "options": ["The input is flat across that column, so the left and right neighbours cancel", "Padding always sets the middle column to zero", "The kernel's middle column is zero, so the centre pixel never counts", "Stride 1 skips every second column"],
      "answer": 0,
      "explain": "In column 3 the input has a 1 on both sides, so the right neighbour minus the left neighbour is 1 - 1 = 0. The tempting third option is partly true, since the centre column is zero, but the zero output comes from the neighbours cancelling."
    },
    {
      "q": "A 3 by 3 kernel is applied to a 100 by 100 greyscale image with stride 1. How many weights does the layer use for one output channel, ignoring the bias?",
      "options": ["81", "9", "10,000", "90"],
      "answer": 1,
      "explain": "Weight sharing means the same 9 weights are reused at all 10,000 positions, so the count does not depend on the image size. The tempting 10,000 counts positions, not weights."
    }
  ]
}
```
