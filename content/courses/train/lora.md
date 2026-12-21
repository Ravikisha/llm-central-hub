---
title: "Fine-tuning with LoRA"
summary: "LoRA freezes a pretrained weight matrix and learns a low-rank update made of two small matrices, cutting the trainable parameters by orders of magnitude."
---

Fine-tuning a 7-billion-parameter model updates every weight, which needs gradients and optimiser state for all of them. That is the same memory problem as before, and it is often too much for a single GPU. LoRA (low-rank adaptation) takes a different route. It freezes the pretrained weights and learns a small correction that can be added to them.

## The picture

The grid below is a weight-sized matrix built from a few outer products. Drag left and right to change the rank $r$. The matrix is always a sum of $r$ simple patterns, and the number of values you need to store grows with $r$, not with the grid size.

```p5
// @title A low-rank matrix as a sum of outer products
// @height 360
// @caption Drag left and right to change the rank. Each step adds one more outer product, and the matrix can only have as many independent rows as the rank.
function sketch(p, size) {
  var n = 10, R = 4, rank = 1;
  var U = [], V = [], scale = 1;
  function val(i, j) {
    var s = 0;
    for (var r = 0; r < rank; r++) s += U[i][r] * V[r][j];
    return s;
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
    p.randomSeed(7);
    for (var i = 0; i < n; i++) {
      U.push([]);
      for (var r = 0; r < R; r++) U[i].push(p.random(-1, 1));
    }
    for (var r2 = 0; r2 < R; r2++) {
      V.push([]);
      for (var j = 0; j < n; j++) V[r2].push(p.random(-1, 1));
    }
    scale = 0;
    rank = R;
    for (var a = 0; a < n; a++) for (var b = 0; b < n; b++) scale = Math.max(scale, Math.abs(val(a, b)));
    rank = 1;
  };
  function pickRank() {
    rank = p.constrain(Math.floor(p.mouseX / (p.width / R)) + 1, 1, R);
  }
  p.mousePressed = pickRank;
  p.mouseDragged = pickRank;
  function mix(c1, c2, t) {
    return [c1[0] + (c2[0] - c1[0]) * t, c1[1] + (c2[1] - c1[1]) * t, c1[2] + (c2[2] - c1[2]) * t];
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var cell = Math.min(p.width * 0.48, p.height - 70) / n;
    var gridW = n * cell;
    var gx = Math.max(20, (p.width - (gridW + 30 + 250)) / 2);
    var gy = (p.height - gridW) / 2;
    for (var i = 0; i < n; i++) {
      for (var j = 0; j < n; j++) {
        var t = val(i, j) / scale;
        t = Math.max(-1, Math.min(1, t));
        var c = t >= 0 ? mix([250, 250, 251], [255, 79, 31], t) : mix([250, 250, 251], [36, 70, 216], -t);
        p.noStroke(); p.fill(c[0], c[1], c[2]);
        p.rect(gx + j * cell, gy + i * cell, cell - 1, cell - 1);
      }
    }
    var tx = gx + n * cell + 30;
    p.noStroke(); p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("rank r = " + rank, tx, gy);
    p.fill(110, 118, 129);
    p.text("stored values in B and A: 2 x 10 x " + rank + " = " + (20 * rank), tx, gy + 26);
    p.text("values in the full 10 x 10 matrix: 100", tx, gy + 46);
    p.text("drag to change the rank", tx, gy + 86);
  };
}
```

At rank 1, every row is a multiple of one pattern, so the grid has a single stripe of structure. Each extra rank adds another independent pattern. The full grid, which has 100 values, can be rebuilt from only 20 stored values at rank 1 and 40 at rank 2.

## The idea

Suppose a pretrained layer has weight matrix $W_0$ of size $d \times k$. Full fine-tuning learns a change $\Delta W$ of the same size. LoRA assumes that the useful change has low rank, meaning it can be written as the product of two thin matrices:

$$
W = W_0 + BA
$$

Here $W_0$ is the frozen pretrained matrix, $B$ is a $d \times r$ matrix, $A$ is an $r \times k$ matrix, and $r$ is the rank, which is chosen small, often between 4 and 64. Only $A$ and $B$ receive gradients. The product $BA$ has the full shape $d \times k$, but it is built from far fewer numbers.

Many implementations scale the update by $\alpha / r$ for a chosen constant $\alpha$, so that changing $r$ does not change the size of the update as much. The structure is the same.

## Why $B$ starts at zero

At the start of training, $B$ is set to all zeros and $A$ gets a random initial value. So $BA = 0$, and the model behaves exactly like the pretrained one. Training begins from the original model, not from a random perturbation of it.

The gradients explain why $A$ does not move first. The gradient with respect to $A$ is $B^\top$ times the upstream gradient, which is zero while $B$ is zero. The gradient with respect to $B$ is the upstream gradient times $A^\top$, which is not zero. So $B$ learns first, and $A$ starts to learn once $B$ is nonzero.

## The worked example

Take a square attention projection with $d = k = 4096$. The number of values in $W_0$ is

$$
4096 \times 4096 = 16{,}777{,}216.
$$

Now use LoRA with rank $r = 8$. The matrix $B$ is $d \times r = 4096 \times 8 = 32{,}768$ values. The matrix $A$ is $r \times k = 8 \times 4096 = 32{,}768$ values. Together they hold

$$
32{,}768 + 32{,}768 = 65{,}536
$$

trainable values.

The ratio is $65{,}536 / 16{,}777{,}216 = 1 / 256 \approx 0.0039$, which is about 0.39 percent of the full matrix. Check it: $16{,}777{,}216 / 65{,}536 = 256$, because $4096 \times 4096 / (2 \times 4096 \times 8) = 4096 / 16 = 256$.

The general formula is $2dr$ over $dk$. For a square matrix, that is $2r / d$, which explains why small ranks are so cheap.

## Measure it

```python
import numpy as np

rng = np.random.default_rng(0)
d, k, r = 6, 5, 2

W0 = rng.standard_normal((d, k))
A = rng.standard_normal((r, k))
B = np.zeros((d, r))                         # B starts at zero

delta = B @ A
print("BA is zero at the start:", bool(np.allclose(delta, 0)))
print("W0 + BA equals W0:", bool(np.allclose(W0 + delta, W0)))

B = rng.standard_normal((d, r))              # pretend training has moved B
delta = B @ A
print("rank of BA:", np.linalg.matrix_rank(delta))

outer_sum = sum(np.outer(B[:, i], A[i]) for i in range(r))
print("sum of r outer products equals BA:", bool(np.allclose(outer_sum, delta)))

print("full parameters:", W0.size)
print("LoRA parameters:", A.size + B.size)
```

## Where this shows up in LLMs

LoRA is the usual way people adapt open models on modest hardware. A single base model can serve many tasks by swapping small adapter files, each far smaller than a full copy of the model. Because the update is additive, $W = W_0 + BA$, a single-task deployment can merge the product $BA$ straight back into $W_0$ once training ends, adding zero extra latency during inference. Related methods such as QLoRA combine the same low-rank update with a compressed base model, which lowers the memory cost further.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A square layer has d = k = 4096 and LoRA rank r = 8. How many trainable values does LoRA learn, as a fraction of the full matrix?",
      "options": ["About 0.39 percent", "About 3.9 percent", "About 50 percent", "About 0.004 percent"],
      "answer": 0,
      "explain": "B and A hold 65,536 values together, and the full matrix holds about 16.8 million, so the fraction is 1 over 256, about 0.39 percent. The 3.9 percent answer shifts the decimal point by one place."
    },
    {
      "q": "Why is B initialised to zero?",
      "options": [
        "So that the gradient for A is nonzero at the start",
        "So that the rank becomes zero",
        "So that BA is zero and training starts from the exact pretrained model",
        "So that W0 is erased"
      ],
      "answer": 2,
      "explain": "With B equal to zero, the update is zero, so the model begins exactly where the pretrained weights left it. The gradient for A is B transposed times the upstream gradient, which is zero while B is zero, so that is not the reason."
    },
    {
      "q": "Using the worked example, what is the number of values stored for a rank 2 update on a 10 by 10 matrix (2 times 10 times r)?",
      "options": ["20", "40", "100", "10"],
      "answer": 1,
      "explain": "For r = 2, the stored values are 2 times 10 times 2, which is 40. The full matrix has 100 values, so the answer 100 is the full size, not the LoRA size."
    },
    {
      "q": "Which statement about the product BA is true?",
      "options": [
        "It has rank d regardless of r",
        "It is always larger than W0",
        "It has no effect on the output of the layer",
        "It has the full d by k shape but rank at most r"
      ],
      "answer": 3,
      "explain": "BA has the same shape as W0, but it is a sum of r outer products, so its rank is at most r. The update changes the output of the layer by design."
    }
  ]
}
```
