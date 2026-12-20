---
title: "Linear and kernelized attention"
summary: "Replacing softmax with a positive feature map lets you multiply keys and values first, cutting attention cost from quadratic to linear in sequence length."
---

Standard self-attention compares every query with every key before multiplying by the values, producing an $n \times n$ matrix. As sequences grow long, that quadratic table dominates both compute and memory. Linear attention replaces the softmax exponential with a decomposable feature map so you can regroup the matrix multiplications and carry a fixed-size state instead.

Drag left and right in the sketch below to change the sequence length $n$ while the head dimension stays fixed at $d = 64$. Watch the orange crossover point at $n = 64$: past that point, linear attention's $2 n d^2$ cost grows in a straight line while standard attention's $2 n^2 d$ cost shoots upward.

```p5
// @title Quadratic vs linear attention operation count (d = 64)
// @height 340
// @caption Drag left and right to move sequence length n and watch the gap past n = 64.
function sketch(p, size) {
  var nCur = 192;
  var d = 64;
  var nMax = 256;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function updateN() {
    nCur = Math.round(p.constrain(p.map(p.mouseX, 60, p.width - 28, 16, nMax), 16, nMax));
  }

  p.mousePressed = function () { updateN(); };
  p.mouseDragged = function () { updateN(); };

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 68, R = p.width - 28, T = 54, B = p.height - 54;
    var plotW = R - L;
    var plotH = B - T;
    var maxOps = 2 * nMax * nMax * d;

    function X(n) { return L + (n / nMax) * plotW; }
    function Y(ops) { return B - (ops / maxOps) * plotH; }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) {
      var gy = B - (g / 4) * plotH;
      p.line(L, gy, R, gy);
    }

    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 4; g++) {
      var mops = (g / 4) * maxOps / 1e6;
      p.text(mops.toFixed(1) + "M", L - 8, B - (g / 4) * plotH);
    }
    p.textAlign(p.CENTER, p.TOP);
    for (var tk = 0; tk <= nMax; tk += 64) {
      p.text(tk, X(tk), B + 8);
    }
    p.text("sequence length n (head dim d = 64)", (L + R) / 2, B + 26);

    p.stroke(255, 79, 31);
    p.strokeWeight(2.5);
    var px = X(0), py = Y(0);
    for (var s = 4; s <= nMax; s += 4) {
      var nx = X(s), ny = Y(2 * s * s * d);
      p.line(px, py, nx, ny);
      px = nx;
      py = ny;
    }

    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.line(X(0), Y(0), X(nMax), Y(2 * nMax * d * d));

    var stdCur = 2 * nCur * nCur * d;
    var linCur = 2 * nCur * d * d;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(X(nCur), T, X(nCur), B);

    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(X(nCur), Y(stdCur), 9);
    p.fill(36, 70, 216);
    p.circle(X(nCur), Y(linCur), 9);

    p.fill(14, 140, 122);
    p.circle(X(d), Y(2 * d * d * d), 8);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("cross n=64", X(d) + 6, Y(2 * d * d * d) - 6);

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("n = " + nCur + "  |  standard: " + (stdCur / 1e6).toFixed(2) + "M  |  linear: " + (linCur / 1e6).toFixed(2) + "M", L, 16);
    p.fill(110, 118, 129);
    p.text("Orange: 2 n^2 d (standard)   Blue: 2 n d^2 (linear)", L, 34);
  };
}
```

## The idea

In standard attention, you compute $\operatorname{softmax}(Q K^{\top}) V$. The softmax function takes an exponential of every dot product *after* forming the $n \times n$ matrix $Q K^{\top}$. Because that nonlinear step sits in the middle, you are forced to build the full $n \times n$ table before touching $V$.

Kernelized attention replaces $\exp(q_i^{\top} k_j)$ with a dot product of transformed vectors: $\phi(q_i)^{\top} \phi(k_j)$, where $\phi$ is a feature map that outputs positive numbers so the weights stay non-negative.

Once the exponential is factored apart, matrix associativity lets you move the parentheses:

$$
(\phi(Q)\phi(K)^{\top}) V = \phi(Q)(\phi(K)^{\top} V)
$$

Instead of multiplying $(n \times d)$ by $(d \times n)$ to get an $n \times n$ matrix, you multiply $(d \times n)$ by $(n \times d)$ first to get a tiny $d \times d$ matrix! In causal (left-to-right) decoding, that $d \times d$ matrix becomes a running state $S_i$ updated one token at a time, alongside a running normalizer vector $z_i$.

The catch is expressiveness. A smooth, low-rank feature map struggles to put a sharp spike on one distant token the way softmax does, so plain linear attention often trails softmax attention on exact retrieval tasks.

## The formula

For causal token position $i$:

$$
y_i = \frac{\phi(q_i)^{\top} \sum_{j=1}^{i} \phi(k_j) v_j^{\top}}{\phi(q_i)^{\top} \sum_{j=1}^{i} \phi(k_j)} = \frac{\phi(q_i)^{\top} S_i}{\phi(q_i)^{\top} z_i}
$$

Here $q_i$, $k_j$, and $v_j$ are the query, key, and value vectors (dimension $d$), $\phi(\cdot)$ is a positive feature map, $S_i$ is the $d \times d$ running state matrix, and $z_i$ is the $d$-element normalizer vector. As each new token arrives, the state updates in constant time:

$$
S_i = S_{i-1} + \phi(k_i) v_i^{\top}, \qquad z_i = z_{i-1} + \phi(k_i)
$$

A classic choice of feature map is $\phi(x) = \operatorname{elu}(x) + 1$, which outputs $x + 1$ for $x \ge 0$ and $\exp(x)$ for $x < 0$, keeping every entry strictly positive. Counting both matrix multiplications, standard attention costs roughly $2 n^2 d$ multiply-adds per head, while linear attention costs roughly $2 n d^2$.

## The worked example

These numbers are illustrative, kept small so you can verify both methods by hand. Set $n = 3$ tokens, head dimension $d = 2$, and $\phi(x) = \operatorname{elu}(x) + 1$.

- Queries: $q_1 = [1, 0]$, $q_2 = [0, 1]$, $q_3 = [1, 1]$.
- Keys: $k_1 = [1, -1]$, $k_2 = [0, 1]$, $k_3 = [-1, 1]$.
- Values: $v_1 = [2, 0]$, $v_2 = [0, 4]$, $v_3 = [1, 3]$.

Applying $\phi(x)$ element by element (note $e^{-1} \approx 0.368$):

- $\phi(Q)$ has rows `[2.0, 1.0]`, `[1.0, 2.0]`, `[2.0, 2.0]`.
- $\phi(K)$ has rows `[2.0, 0.368]`, `[1.0, 2.0]`, `[0.368, 2.0]`.

**Method 1: explicit causal score matrix.** Multiply $\phi(Q)\phi(K)^{\top}$, zero out future positions, divide each row by its sum, and multiply by $V$.

- Row 3 raw scores: `[4.736, 6.000, 4.736]` (sum `15.472`).
- Row 3 normalized weights: `[0.306, 0.388, 0.306]`.
- Row 3 output: $0.306[2, 0] + 0.388[0, 4] + 0.306[1, 3] = [0.918, 2.470]$.

**Method 2: recurrent state update.** Start from $S_0 = 0$ and $z_0 = 0$.

| Step $i$ | Normalizer $z_i$ | State matrix $S_i$ | Output $y_i = (\phi(q_i)^{\top} S_i)/(\phi(q_i)^{\top} z_i)$ |
|---|---|---|---|
| 1 | `[2.0, 0.368]` | `[[4.0, 0.0], [0.736, 0.0]]` | `[2.0, 0.0]` |
| 2 | `[3.0, 2.368]` | `[[4.0, 4.0], [0.736, 8.0]]` | `[0.707, 2.585]` |
| 3 | `[3.368, 4.368]` | `[[4.368, 5.104], [2.736, 14.0]]` | `[0.918, 2.470]` |

Every single output matches Method 1 (`[2.0, 0.0]`, `[0.707, 2.585]`, and `[0.918, 2.470]`), yet Method 2 never builds a $3 \times 3$ score table.

Compare operation counts ($2 n^2 d$ versus $2 n d^2$):

| Size $(n, d)$ | Standard $2 n^2 d$ | Linear $2 n d^2$ | Ratio |
|---|---|---|---|
| `n=3, d=2` | `36` | `24` | `1.5x` |
| `n=64, d=64` | `524,288` | `524,288` | `1.0x` |
| `n=4096, d=64` | `2,147,483,648` | `33,554,432` | `64.0x` |

The savings equal $n / d$. Once the sequence is much longer than a single head's dimension, linear attention cuts compute dramatically.

## Code

This script runs both methods, checks that they agree, and prints the operation count table.

```python
import numpy as np


def phi(x):
    # elu(x) + 1: strictly positive feature map
    return np.where(x >= 0, x + 1.0, np.exp(x))


Q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
K = np.array([[1.0, -1.0], [0.0, 1.0], [-1.0, 1.0]])
V = np.array([[2.0, 0.0], [0.0, 4.0], [1.0, 3.0]])

pQ = phi(Q)
pK = phi(K)
print("phi(Q):\n", np.round(pQ, 3))
print("phi(K):\n", np.round(pK, 3))

# Method 1: explicit causal score matrix
scores = pQ @ pK.T
mask = np.triu(np.ones((3, 3), dtype=bool), k=1)
masked = np.where(mask, 0.0, scores)
weights = masked / masked.sum(axis=1, keepdims=True)
y_explicit = weights @ V
print("explicit causal scores:\n", np.round(masked, 3))
print("explicit normalized weights:\n", np.round(weights, 3))
print("explicit outputs:\n", np.round(y_explicit, 3))

# Method 2: linear-time recurrent state update
S = np.zeros((2, 2))
z = np.zeros(2)
y_recurrent = []
for i in range(3):
    S = S + np.outer(pK[i], V[i])
    z = z + pK[i]
    yi = (pQ[i] @ S) / (pQ[i] @ z)
    y_recurrent.append(yi)
    print(f"step {i+1}: z={np.round(z, 3).tolist()}, S={np.round(S, 3).tolist()}, y={np.round(yi, 3).tolist()}")

y_recurrent = np.array(y_recurrent)
print("methods match:", bool(np.allclose(y_explicit, y_recurrent)))

# Operation counts
for n, d in [(3, 2), (64, 64), (4096, 64)]:
    std_ops = 2 * n * n * d
    lin_ops = 2 * n * d * d
    print(f"n={n}, d={d}: standard={std_ops:,}, linear={lin_ops:,}, speedup={round(std_ops / lin_ops, 2)}x")
```

## Where this shows up in LLMs

The formulation above comes from *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention* (Katharopoulos, Vyas, Pappas, and Fleuret, 2020). Plain linear attention adds every past key-value outer product with equal weight, so its matrix state eventually crowds out older facts. Modern descendants add input-dependent decay gates and delta-rule updates that overwrite stale associations, and many systems interleave those linear layers with standard softmax attention layers.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why can you not regroup (softmax(Q K^T)) V the same way as linear attention?",
      "options": [
        "The softmax function applies a nonlinear exponential element-wise after Q K^T is formed",
        "The value matrix V has too many columns for matrix multiplication",
        "Linear attention does not use query vectors",
        "Matrix multiplication is not associative for float numbers"
      ],
      "answer": 0,
      "explain": "Because softmax wraps the dot products nonlinearly, you must compute the full n by n score table first. Factoring the similarity as phi(q)^T phi(k) lets you regroup the product as phi(Q)(phi(K)^T V)."
    },
    {
      "q": "Using the worked example with phi(x) = elu(x) + 1, what is the shape of the recurrent state matrix S_i for head dimension d?",
      "options": [
        "n by n",
        "d by d",
        "n by d",
        "1 by n"
      ],
      "answer": 1,
      "explain": "Each outer product phi(k_i) v_i^T is a d by d matrix (2 by 2 in the worked example), and adding new tokens never changes its size. An n by n matrix is the standard attention score table."
    },
    {
      "q": "In the operation count formula, when does linear attention (2 n d^2) become faster than standard attention (2 n^2 d)?",
      "options": [
        "Only when sequence length n is smaller than head dimension d",
        "Only when d equals 1",
        "Whenever sequence length n is greater than head dimension d",
        "They always perform the exact same number of operations"
      ],
      "answer": 2,
      "explain": "The ratio of standard to linear operations is n / d. At n = d = 64 they tie at 524,288 ops, and at n = 4096, d = 64 linear attention cuts operations by 64x."
    },
    {
      "q": "What is the main quality limitation of plain linear attention compared with softmax attention?",
      "options": [
        "It cannot run causally from left to right",
        "It must be retrained for every new sequence length",
        "Smooth feature maps blur sharp focus and make exact recall of a single past token harder",
        "Its memory grows quadratically with sequence length"
      ],
      "answer": 2,
      "explain": "Softmax can concentrate almost all weight on one key, whereas low-rank positive feature maps spread weight more smoothly and sum into a fixed state. Linear attention does run causally with constant state memory."
    }
  ]
}
```
