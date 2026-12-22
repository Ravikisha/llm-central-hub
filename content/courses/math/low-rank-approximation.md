---
title: "Low-rank approximation and LoRA"
summary: "Rank counts independent directions in a matrix. Truncated SVD gives the closest low-rank fit by the Eckart-Young theorem, explaining matrix compression and LoRA."
---

Large neural networks store billions of weights in matrices, yet many weight matrices and weight updates concentrate most of their energy in a small number of directions. If a matrix can be written accurately using only a few directions, you can store far fewer numbers and multiply faster. That idea connects matrix rank, truncated SVD, compression, and LoRA fine-tuning.

## Watch the approximation sharpen

Drag left and right across the canvas (or click one of the rank buttons at the bottom) to change $k$ from 1 to 3. The left grid shows our $4 \times 4$ matrix $A$. The middle grid shows its best rank-$k$ approximation $A_k$, and the right grid shows the residual $A - A_k$. Watch the residual shrink and vanish completely at $k = 3$, even though $A$ has 4 rows and 4 columns.

```p5
// @title Truncated SVD builds A one rank-one layer at a time
// @height 360
// @caption Drag left and right or click k = 1, 2, 3 to compare A, its best rank-k fit A_k, and the error A - A_k.
function sketch(p, size) {
  var k = 1;
  var A = [[1, 3, 5, 7], [7, 5, 3, 1], [3, 1, 7, 5], [5, 7, 1, 3]];
  var A1 = [[4, 4, 4, 4], [4, 4, 4, 4], [4, 4, 4, 4], [4, 4, 4, 4]];
  var A2 = [[2, 2, 6, 6], [6, 6, 2, 2], [2, 2, 6, 6], [6, 6, 2, 2]];
  var stats = [
    { fro: "8.944", spec: "8.000", energy: "76.2%", params: "8 vs 16" },
    { fro: "4.000", spec: "4.000", energy: "95.2%", params: "16 vs 16" },
    { fro: "0.000", spec: "0.000", energy: "100.0%", params: "24 vs 16" }
  ];
  function pick() {
    if (p.mouseX < 0 || p.mouseX > p.width || p.mouseY < 0 || p.mouseY > p.height) return;
    var t = p.mouseX / p.width;
    k = t < 0.36 ? 1 : (t < 0.68 ? 2 : 3);
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { pick(); };
  p.mouseDragged = function () { pick(); };
  function drawGrid(mat, x0, y0, cell, col, maxVal, title) {
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.CENTER, p.BOTTOM);
    p.text(title, x0 + cell * 2, y0 - 8);
    for (var r = 0; r < 4; r++) {
      for (var c = 0; c < 4; c++) {
        var val = mat[r][c];
        var cx = x0 + c * cell;
        var cy = y0 + r * cell;
        p.stroke(20, 24, 31, 30);
        p.strokeWeight(1);
        p.fill(250, 250, 251);
        p.rect(cx, cy, cell, cell);
        var frac = Math.min(1, Math.abs(val) / maxVal);
        if (frac > 0) {
          var barH = Math.max(3, (cell - 4) * frac * 0.38);
          p.noStroke();
          p.fill(col[0], col[1], col[2]);
          p.rect(cx + 3, cy + cell - barH - 2, cell - 6, barH);
        }
        p.noStroke();
        p.fill(20, 24, 31);
        p.textAlign(p.CENTER, p.CENTER);
        p.textSize(13);
        p.text(val, cx + cell * 0.5, cy + cell * 0.42);
      }
    }
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var approx = k === 1 ? A1 : (k === 2 ? A2 : A);
    var err = [];
    for (var r = 0; r < 4; r++) {
      var row = [];
      for (var c = 0; c < 4; c++) row.push(A[r][c] - approx[r][c]);
      err.push(row);
    }
    var gap = Math.max(14, p.width * 0.04);
    var cell = Math.min((p.width - 2 * gap - 32) / 12, (p.height - 135) / 4);
    var totalW = cell * 12 + gap * 2;
    var startX = (p.width - totalW) * 0.5;
    var startY = 44;

    drawGrid(A, startX, startY, cell, [36, 70, 216], 7, "Original A");
    drawGrid(approx, startX + cell * 4 + gap, startY, cell, [14, 140, 122], 7, "Rank-" + k + " fit A" + k);
    drawGrid(err, startX + cell * 8 + gap * 2, startY, cell, [255, 79, 31], 3, "Error A - A" + k);

    // Selector pills for k = 1, 2, 3
    var btnY = startY + cell * 4 + 22;
    var btnW = Math.min(84, (p.width - 60) / 3);
    var btnGap = 12;
    var bx0 = (p.width - (btnW * 3 + btnGap * 2)) * 0.5;
    for (var i = 1; i <= 3; i++) {
      var bx = bx0 + (i - 1) * (btnW + btnGap);
      var active = i === k;
      if (active) {
        p.stroke(14, 140, 122); p.strokeWeight(2); p.fill(14, 140, 122);
      } else {
        p.stroke(20, 24, 31, 30); p.strokeWeight(1); p.fill(250, 250, 251);
      }
      p.rect(bx, btnY, btnW, 28, 6);
      p.noStroke();
      if (active) { p.fill(250, 250, 251); } else { p.fill(20, 24, 31); }
      p.textSize(13);
      p.textAlign(p.CENTER, p.CENTER);
      p.text("k = " + i, bx + btnW * 0.5, btnY + 14);
    }

    var st = stats[k - 1];
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.CENTER, p.TOP);
    p.text(
      "Frobenius err: " + st.fro + "   |   spectral err: " + st.spec +
      "   |   energy kept: " + st.energy + "   |   factors: " + st.params,
      p.width * 0.5, btnY + 38
    );
  };
}
```

## Matrix rank

The **rank** of $A \in \mathbb{R}^{m \times n}$ equals the number of linearly independent columns, the number of linearly independent rows, and the number of positive singular values $r \le \min(m, n)$. A matrix is **full rank** when $r = \min(m, n)$ and **rank-deficient** otherwise. A rank-1 matrix is an outer product $u v^{\top}$ ($u \in \mathbb{R}^m, v \in \mathbb{R}^n$ nonzero). More generally, $\operatorname{rank}(A) \le r$ if and only if $A$ is a sum of $r$ rank-one matrices, or a product $B A_{\text{in}}$ with inner dimension $r$.

## Truncated SVD

From [singular value decomposition and PCA](/courses/math/svd-and-pca), $A = U \Sigma V^{\top}$ with orthogonal $U \in \mathbb{R}^{m \times m}$, $V \in \mathbb{R}^{n \times n}$, and ordered singular values $\sigma_1 \ge \dots \ge \sigma_p \ge 0$ ($p = \min(m, n)$). For $1 \le k \le r$, **truncated SVD** keeps only the top $k$ terms:

$$
A_k = U_k \Sigma_k V_k^{\top} = \sum_{i=1}^{k} \sigma_i\, u_i v_i^{\top}, \qquad
\frac{\|A_k\|_F^2}{\|A\|_F^2} = \frac{\sum_{i=1}^{k} \sigma_i^2}{\sum_{i=1}^{r} \sigma_i^2}
$$

Here $U_k \in \mathbb{R}^{m \times k}$ and $V_k \in \mathbb{R}^{n \times k}$ hold the first $k$ columns of $U$ and $V$, $\Sigma_k = \operatorname{diag}(\sigma_1, \dots, \sigma_k)$, and $\operatorname{rank}(A_k) = k$. The ratio on the right is the fraction of squared Frobenius norm ("energy") kept.

## The Eckart-Young theorem

By the Eckart-Young theorem (Eckart and Young, "The approximation of one matrix by another of lower rank", 1936), for any $A \in \mathbb{R}^{m \times n}$ with singular values $\sigma_1 \ge \dots \ge \sigma_p \ge 0$ ($p = \min(m, n)$) and any integer $1 \le k < p$, $A_k$ minimises both Frobenius and spectral error (see [orthogonality, QR and matrix norms](/courses/math/orthogonality-qr-and-matrix-norms)) over all $B \in \mathbb{R}^{m \times n}$ with $\operatorname{rank}(B) \le k$:

$$
\min_{\operatorname{rank}(B) \le k} \|A - B\|_F = \|A - A_k\|_F = \sqrt{\sum_{i=k+1}^{p} \sigma_i^2}, \qquad
\min_{\operatorname{rank}(B) \le k} \|A - B\|_2 = \|A - A_k\|_2 = \sigma_{k+1}
$$

For $1 \le k < \operatorname{rank}(A)$, $A_k$ is the **unique** Frobenius-norm minimiser if and only if $\sigma_k > \sigma_{k+1}$. (If $k \ge \operatorname{rank}(A)$, then $A_k = A$ with zero error.) In the spectral norm, a strict gap alone does not guarantee uniqueness because smaller singular directions can change without raising $\sigma_{k+1}$.

## Compression and computational savings

Storing $A \in \mathbb{R}^{m \times n}$ costs $mn$ entries. Absorbing $\Sigma_k$ into $U_k$, the factored form $(U_k \Sigma_k) V_k^{\top}$ stores $k(m + n)$ entries (or $k(m + n + 1)$ if $\sigma_1, \dots, \sigma_k$ are separate). Factoring saves memory exactly when $k < \frac{mn}{m + n}$. Multiplying $(U_k \Sigma_k)(V_k^{\top} x)$ right to left also cuts matrix-vector work from $O(mn)$ to $O(k(m + n))$.

## Link to LoRA

Low-Rank Adaptation (Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", 2021) freezes a pretrained weight matrix $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ and learns a low-rank update:

$$
W' = W + \Delta W = W + \frac{\alpha}{r} B A
$$

Here $B \in \mathbb{R}^{d_{\text{out}} \times r}$ and $A \in \mathbb{R}^{r \times d_{\text{in}}}$ are trainable factors with $r \ll \min(d_{\text{out}}, d_{\text{in}})$, and $\alpha$ is a scaling constant. Typically $A$ is randomly initialised and $B$ starts at zero so $\Delta W = 0$ at step 0. Unlike truncated SVD, which compresses a fixed $W$, LoRA learns a low-rank *change* $\Delta W$ from data, avoiding full gradients and optimizer states. At inference, merging $W' = W + \frac{\alpha}{r} B A$ adds zero extra latency.

## The worked example

Consider the non-symmetric $4 \times 4$ matrix from the sketch:

$$
A = \begin{pmatrix} 1 & 3 & 5 & 7 \\ 7 & 5 & 3 & 1 \\ 3 & 1 & 7 & 5 \\ 5 & 7 & 1 & 3 \end{pmatrix}
$$

Notice that row 1 plus row 2 equals row 3 plus row 4, both giving $(8, 8, 8, 8)$, so the four rows are dependent and $\operatorname{rank}(A) = 3$. Its singular values are exact integers: $\sigma_1 = 16$, $\sigma_2 = 8$, $\sigma_3 = 4$, and $\sigma_4 = 0$. Their squares are $256, 64, 16, 0$, summing to $336$, which matches the sum of squared entries of $A$. Because $\sigma_1 > \sigma_2 > \sigma_3 > \sigma_4$, each truncated SVD is uniquely optimal in the Frobenius norm.

| Rank $k$ | Approximation $A_k$ | Frobenius error | Spectral error | Energy kept | Factored entries |
|---|---|---|---|---|---|
| 1 | all entries equal 4 | $\sqrt{64 + 16} = \sqrt{80} \approx 8.944$ | $\sigma_2 = 8.000$ | $256/336 \approx 76.2\%$ | $8$ (vs 16) |
| 2 | entries of 2 and 6 | $\sqrt{16} = 4.000$ | $\sigma_3 = 4.000$ | $320/336 \approx 95.2\%$ | $16$ (vs 16) |
| 3 | exact matrix $A$ | $0.000$ | $0.000$ | $336/336 = 100.0\%$ | $24$ (vs 16) |

For comparison, zeroing the last two columns of $A$ gives a rank-2 matrix with Frobenius error $12.961$, more than three times worse than $A_2$'s error of $4.000$. In the Python check below, the best of 200 random rank-1 matrices reaches Frobenius error $15.766$ and spectral error $12.179$, well above $A_1$'s $8.944$ and $8.000$.

Now look at an **illustrative** LLM linear layer of shape $4096 \times 4096$ ($16{,}777{,}216$ parameters). The break-even rank is $2048$. A LoRA adapter with $r = 8$ trains only $8 \times (4096 + 4096) = 65{,}536$ parameters, which is $0.391\%$ of the full matrix (a $256\times$ reduction). Raising $r$ to $64$ uses $524{,}288$ parameters ($3.125\%$, or $32\times$ smaller).

## Try it in Python

This reproduces every number above and verifies that split and merged LoRA forward passes agree.

```python
import numpy as np

A = np.array([
    [1.0, 3.0, 5.0, 7.0],
    [7.0, 5.0, 3.0, 1.0],
    [3.0, 1.0, 7.0, 5.0],
    [5.0, 7.0, 1.0, 3.0],
])
m, n = A.shape
U, s, Vt = np.linalg.svd(A)
print("rank:", int(np.linalg.matrix_rank(A)), "symmetric:", np.allclose(A, A.T))
print("singular values:", np.round(s, 3))
print("sum(s^2):", round(float((s**2).sum()), 3), "sum(A^2):", round(float((A**2).sum()), 3))

total_sq = float((s**2).sum())
for k in (1, 2, 3):
    Ak = (U[:, :k] * s[:k]) @ Vt[:k, :]
    err_fro = float(np.linalg.norm(A - Ak, "fro"))
    err_spec = float(np.linalg.norm(A - Ak, 2))
    energy = float((s[:k]**2).sum() / total_sq)
    print(f"k={k}: fro={err_fro:.3f}, spec={err_spec:.3f}, energy={energy:.3f}, factors={k*(m+n)}")
    if k in (1, 2):
        print(f"A_{k}:\n", np.round(Ak, 3).astype(int))

# Compare against random rank-1 matrices and dropping two columns
rng = np.random.default_rng(0)
best_rand_fro = min(
    float(np.linalg.norm(A - np.outer(rng.normal(size=4), rng.normal(size=4)), "fro"))
    for _ in range(200)
)
best_rand_spec = min(
    float(np.linalg.norm(A - np.outer(rng.normal(size=4), rng.normal(size=4)), 2))
    for _ in range(200)
)
print("best random rank-1 fro/spec:", round(best_rand_fro, 3), round(best_rand_spec, 3))

A_two_cols = A.copy()
A_two_cols[:, 2:] = 0.0
print("two-col rank:", int(np.linalg.matrix_rank(A_two_cols)),
      "fro err:", round(float(np.linalg.norm(A - A_two_cols, "fro")), 3))

# Illustrative 4096x4096 layer parameter counts
d_out, d_in = 4096, 4096
full_params = d_out * d_in
print(f"4096x4096 full: {full_params:,}, break-even r: {full_params // (d_out + d_in)}")
for r in (4, 8, 16, 64):
    lp = r * (d_out + d_in)
    print(f"  r={r}: {lp:,} ({100.0*lp/full_params:.3f}%, {full_params/lp:.1f}x smaller)")

# Split vs merged LoRA forward pass on 4x4 matrix (r=1, alpha=2)
B = np.array([[1.0], [0.0], [-1.0], [0.5]])
A_lora = np.array([[1.0, 0.0, 0.0, -1.0]])
x = np.array([1.0, 2.0, -1.0, 0.0])
scale = 2.0 / 1.0
y_split = A @ x + scale * (B @ (A_lora @ x))
y_merged = (A + scale * (B @ A_lora)) @ x
print("LoRA delta_W rank:", int(np.linalg.matrix_rank(scale * (B @ A_lora))))
print("split matches merged:", np.allclose(y_split, y_merged), "y:", np.round(y_split, 3))
```

## Where this shows up in AI and ML systems

LoRA and its variants let small teams fine-tune large language models on limited GPU memory by learning tiny low-rank adapters on selected linear layers. Beyond fine-tuning, low-rank factorisation compresses embedding tables, recommender-system user-item matrices, and attention key-value representations into smaller latent spaces. Researchers also inspect the singular-value decay of weight matrices and activation covariances to estimate effective rank and decide where compression hurts least.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, the singular values of A are 16, 8, 4, and 0. What is the smallest possible Frobenius error of any rank-2 matrix approximating A?",
      "options": [
        "16.000",
        "4.000",
        "8.944",
        "0.000"
      ],
      "answer": 1,
      "explain": "By the Eckart-Young theorem, the optimal rank-2 Frobenius error is sqrt(sigma_3^2 + sigma_4^2) = sqrt(16 + 0) = 4.000. The value 8.944 is the rank-1 error, and 0.000 requires rank 3."
    },
    {
      "q": "For a 4 by 4 matrix, why does storing the rank-3 truncated SVD factors take more numbers than storing the full matrix?",
      "options": [
        "Because singular values cannot be stored as floats",
        "Because A is non-symmetric",
        "Because Eckart-Young fails when rank is 3",
        "Because 3 * (4 + 4) = 24 exceeds 4 * 4 = 16, past the break-even rank of 2"
      ],
      "answer": 3,
      "explain": "Factored storage is k(m + n), which only beats mn when k < mn/(m + n). For m = n = 4 the break-even rank is 2, so k = 3 expands storage from 16 to 24."
    },
    {
      "q": "For 1 <= k < rank(A), when is the rank-k truncated SVD A_k the unique best rank-k approximation in the Frobenius norm?",
      "options": [
        "When the k-th singular value is strictly larger than the (k+1)-th singular value",
        "Whenever the matrix is square",
        "Whenever all entries of the matrix are positive",
        "Only when the matrix has rank exactly k"
      ],
      "answer": 0,
      "explain": "For k < rank(A), uniqueness in the Frobenius norm holds if and only if sigma_k > sigma_{k+1}. If they tie, multiple subspaces achieve the same minimum error."
    },
    {
      "q": "How does LoRA differ from replacing a pretrained weight matrix W with its truncated SVD?",
      "options": [
        "LoRA forces W to have rank 1 at inference time",
        "LoRA deletes the pretrained weights after training",
        "LoRA freezes W and learns a low-rank update B A from training data, which can be merged back into W",
        "LoRA applies only to convolutional layers"
      ],
      "answer": 2,
      "explain": "Truncated SVD approximates a fixed matrix W, whereas LoRA keeps the full-rank pretrained W frozen and trains a small low-rank delta (alpha/r) B A."
    }
  ]
}
```
