---
title: "Image patches and the vision transformer"
summary: "An image becomes a sequence of patch tokens, each a flattened square of pixels projected to a vector, so a transformer can read it."
---

A transformer reads a sequence of tokens, but a photo is a grid of pixel values. The problem is how to turn that grid into a list of vectors that attention can compare, without losing the layout of the picture.

The vision transformer solves this by cutting the image into small squares called patches. Each patch becomes one token. Drag left and right in the picture below to change the patch size. Each orange outline is one patch, and the teal squares on the right are the tokens the transformer receives.

```p5
// @title Patch size and token count
// @height 360
// @caption Drag left and right to change the patch size. Each patch becomes one token, so smaller patches give more tokens.
function sketch(p, size) {
  var N = 8;                       // the image is 8 x 8 pixels (illustrative)
  var sizes = [1, 2, 4, 8];
  var k = 1;                       // index into sizes, starts at 2 x 2
  var img = [];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
    for (var r = 0; r < N; r++) {
      img.push([]);
      for (var c = 0; c < N; c++) {
        img[r].push(((r * 7 + c * 13) % 10) / 9);   // fixed pattern, values 0 to 1
      }
    }
  };
  p.mouseDragged = function () {
    var i = Math.floor(p.mouseX / p.width * sizes.length);
    k = Math.max(0, Math.min(sizes.length - 1, i));
    return false;
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var P = sizes[k];
    var side = Math.min(p.width * 0.45, p.height - 90);
    var g = N / P, gap = 50;
    var tc = Math.min(40, (p.height - 80) / g, (p.width - side - gap - 40) / g);
    var tokW = g * tc;
    var x0 = Math.max(20, (p.width - (side + gap + tokW)) / 2);
    var y0 = 40, cell = side / N;
    p.noStroke();
    for (var r = 0; r < N; r++) {
      for (var c = 0; c < N; c++) {
        p.fill(40 + 200 * img[r][c]);
        p.rect(x0 + c * cell, y0 + r * cell, cell, cell);
      }
    }
    p.noFill(); p.stroke(255, 79, 31); p.strokeWeight(2);
    for (var pr = 0; pr < N; pr += P) {
      for (var pc = 0; pc < N; pc += P) {
        p.rect(x0 + pc * cell, y0 + pr * cell, P * cell, P * cell);
      }
    }
    // tokens: one teal square per patch, laid out in the patch grid
    var tx0 = x0 + side + gap, ty0 = y0 + (side - tokW) / 2;
    p.noStroke(); p.fill(14, 140, 122);
    for (var a = 0; a < g; a++) {
      for (var b = 0; b < g; b++) {
        p.rect(tx0 + b * tc, ty0 + a * tc, tc - 3, tc - 3);
      }
    }
    p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("patch size " + P + " x " + P, x0, y0 + side + 14);
    p.text("tokens: " + (g * g) + ", each of length " + (P * P), x0, y0 + side + 34);
  };
}
```

## The idea

A grayscale image is a grid of height H and width W, with one number per pixel. The vision transformer, introduced by Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* (2020), divides this grid into non-overlapping squares of side P. Non-overlapping means every pixel belongs to exactly one patch. If H and W are both divisible by P, the image gives $N = (H/P)(W/P)$ patches. A 224 by 224 image cut into 16 by 16 patches gives 14 by 14, or 196, patches.

Each patch is then flattened. Reading its P by P pixels row by row gives a vector of length $P^2$. Flattening turns the square into a list, but the pixels keep a fixed order inside the vector. The position embedding, added later, keeps track of where each patch sits in the picture.

A flat patch is still raw pixel values, so the model projects it. A learned matrix $E$ maps the $P^2$ values to $d$ numbers, the model width. The result is the patch embedding, which plays the same role that a word embedding plays in a language model.

Attention cannot see where a patch sits, so the model adds a position embedding to every patch. There is also a class token, a learned vector placed in front of the patches. After the encoder, its output is used to make the final prediction. Once the sequence is built, the rest is the standard transformer encoder: attention and feed-forward layers, exactly as used for text.

## The formula

$$
z_0 = [\,x_{\text{class}};\; x_p^{1} E;\; x_p^{2} E;\; \dots;\; x_p^{N} E\,] + E_{\text{pos}}
$$

Here $x_p^{i}$ is the flattened pixel vector of patch $i$, and $E$ is the learned projection matrix with shape $P^2 \times d$. The term $x_{\text{class}}$ is the learned class token, and $E_{\text{pos}}$ holds the position embeddings, one per slot. The result $z_0$ is the sequence that enters the first encoder layer.

## The worked example

Take a 4 by 4 grayscale image, with values between 0 (black) and 1 (white):

| row | pixel 1 | pixel 2 | pixel 3 | pixel 4 |
|---|---|---|---|---|
| 1 | 0.1 | 0.2 | 0.8 | 0.9 |
| 2 | 0.0 | 0.3 | 0.7 | 1.0 |
| 3 | 0.2 | 0.1 | 0.5 | 0.6 |
| 4 | 0.1 | 0.0 | 0.4 | 0.5 |

With 2 by 2 patches there are $(4/2)(4/2) = 4$ patches. Read each one row by row:

- Top left: $[0.1, 0.2, 0.0, 0.3]$
- Top right: $[0.8, 0.9, 0.7, 1.0]$
- Bottom left: $[0.2, 0.1, 0.1, 0.0]$
- Bottom right: $[0.5, 0.6, 0.4, 0.5]$

Each vector has length $P^2 = 4$, so the image is 4 tokens of length 4. Now project each one to $d = 2$ with the illustrative matrix

$$
E = \begin{bmatrix} 0.5 & 0.0 \\ 0.0 & 0.5 \\ 0.5 & -0.5 \\ 1.0 & 0.0 \end{bmatrix}
$$

For the top left patch, the first output is $0.1(0.5) + 0.2(0) + 0.0(0.5) + 0.3(1.0) = 0.35$. The second is $0.1(0) + 0.2(0.5) + 0.0(-0.5) + 0.3(0) = 0.10$. So its embedding is $[0.35, 0.10]$. The other three embeddings are $[1.75, 0.10]$, $[0.15, 0.00]$ and $[0.95, 0.10]$.

Add a class token $[0.1, -0.1]$ at the front, and position embeddings $[0, 0.1]$, $[0.1, 0]$, $[0, -0.1]$, $[-0.1, 0]$ to the four patches. The input sequence is five vectors: $[0.10, -0.10]$, then $[0.35, 0.20]$, $[1.85, 0.10]$, $[0.15, -0.10]$ and $[0.85, 0.10]$.

The code below builds this sequence and prints the shapes at each stage.

```python
import numpy as np

# A 4x4 grayscale image, values between 0 (black) and 1 (white).
image = np.array([
    [0.1, 0.2, 0.8, 0.9],
    [0.0, 0.3, 0.7, 1.0],
    [0.2, 0.1, 0.5, 0.6],
    [0.1, 0.0, 0.4, 0.5],
])
P = 2  # patch side length in pixels

H, W = image.shape
patches = []
for r in range(0, H, P):
    for c in range(0, W, P):
        patch = image[r:r + P, c:c + P]        # non-overlapping P x P block
        patches.append(patch.reshape(-1))      # flatten row by row
patches = np.stack(patches)
print("patches shape:", patches.shape)
print("flattened patches:")
print(patches.round(2))

# Linear projection from P*P = 4 pixel values to d = 2 dimensions (illustrative weights).
E = np.array([
    [0.5, 0.0],
    [0.0, 0.5],
    [0.5, -0.5],
    [1.0, 0.0],
])
tokens = patches @ E
print("patch embeddings shape:", tokens.shape)
print("patch embeddings:")
print(tokens.round(3))

# Class token and position embeddings (illustrative values).
cls = np.array([[0.1, -0.1]])
pos = np.array([
    [0.0, 0.1],
    [0.1, 0.0],
    [0.0, -0.1],
    [-0.1, 0.0],
])
sequence = np.vstack([cls, tokens]) + np.vstack([np.zeros((1, 2)), pos])
print("input sequence shape:", sequence.shape)
print("input sequence:")
print(sequence.round(3))
```

The script prints `patches shape: (4, 4)`, then the four flattened rows, then `patch embeddings shape: (4, 2)` with rows `[0.35 0.1]`, `[1.75 0.1]`, `[0.15 0.  ]` and `[0.95 0.1]`. The last line of output is `input sequence shape: (5, 2)`, which matches the five vectors worked out by hand.

## Where this shows up in LLMs

Multimodal language models use this idea to let text and images share one sequence. A vision encoder turns the image into a list of tokens, and those tokens are placed alongside the text tokens, so the same attention layers can relate a word to a region of the picture. The patch is the image version of a word piece.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is one token in a vision transformer?",
      "options": [
        "A flattened P by P block of pixels, projected to a vector",
        "A single pixel",
        "A full row of the image",
        "A word from the caption"
      ],
      "answer": 0,
      "explain": "Each patch is a square of pixels, flattened and projected to d dimensions. A single pixel is far too small to carry useful structure, and a row loses the square shape of the patch."
    },
    {
      "q": "In the 4 by 4 example with 2 by 2 patches, how many vectors does the encoder receive?",
      "options": [
        "16",
        "4",
        "5",
        "8"
      ],
      "answer": 2,
      "explain": "There are 4 patch tokens plus one class token, giving 5. The 16 is the pixel count, which is the tempting wrong answer because it is the image size."
    },
    {
      "q": "Why does the model add position embeddings to the patch embeddings?",
      "options": [
        "To make the image brighter",
        "To shrink the patch size",
        "To replace the class token",
        "Because attention alone cannot tell where a patch sits"
      ],
      "answer": 3,
      "explain": "Attention compares vectors and ignores their order, so without position information the patches would look like an unordered set. The position embedding restores the layout."
    },
    {
      "q": "How many patches does a 224 by 224 image give with 16 by 16 patches?",
      "options": [
        "49",
        "196",
        "256",
        "14"
      ],
      "answer": 1,
      "explain": "The grid is 14 by 14, and 14 times 14 is 196. The 256 is 16 times 16, the patch size squared, which confuses patch size with patch count."
    }
  ]
}
```
