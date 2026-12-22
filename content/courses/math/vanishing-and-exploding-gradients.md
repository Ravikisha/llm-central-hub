---
title: "Vanishing and exploding gradients"
summary: "Backpropagation multiplies layer Jacobians whose singular values, spectral radius, activations and initialisation control stability across depth."
---

Training a deep network sends error signals backward through dozens of matrix multiplications. If each layer shrinks the signal slightly, early layers receive almost zero gradient and stop adapting. If each layer stretches it slightly, updates blow up into unstable numbers. The mathematics behind both failures is the growth and decay of Jacobian products. For the fixes, including residual connections, layer normalisation, and gradient clipping, continue to [Residuals, normalisation, and gradient clipping](/courses/math/residuals-normalisation-and-clipping).

Drag left and right across the sketch below to change the per-layer weight gain $g$ from $0.4$ to $1.6$ across a 20-layer stack, plotted on a base-10 log scale. Compare the cobalt plain linear stack ($g^k$), the orange saturated sigmoid stack ($(0.25 g)^k$), and the teal scaled residual stack ($(1 + g/20)^k$). Click the button to toggle a dashed clipping cap at norm $10$, noting that clipping limits large gradients without lifting small ones.

```p5
// @title Gradient norm across 20 layers (log10 scale)
// @height 340
// @caption Drag left and right to vary per-layer gain g. Click the button to toggle the clipping cap.
function sketch(p, size) {
  var gain = 1.25;
  var showCap = false;
  var depth = 20;

  function updateGain() {
    var L = p.width * 0.11, R = p.width * 0.94;
    gain = p.constrain(p.map(p.mouseX, L, R, 0.4, 1.6), 0.4, 1.6);
  }

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () {
    if (p.mouseX < 0 || p.mouseX > p.width || p.mouseY < 0 || p.mouseY > p.height) { return; }
    var bx = p.width * 0.68, bw = p.width * 0.26, by = p.height * 0.03, bh = 28;
    if (p.mouseX >= bx && p.mouseX <= bx + bw && p.mouseY >= by && p.mouseY <= by + bh) {
      showCap = !showCap;
    } else {
      updateGain();
    }
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateGain();
    }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    var L = p.width * 0.11, R = p.width * 0.94;
    var T = p.height * 0.20, B = p.height * 0.82;
    var yMin = -6, yMax = 6;
    function X(k) { return L + (k / depth) * (R - L); }
    function Y(lv) { return B - ((p.constrain(lv, yMin, yMax) - yMin) / (yMax - yMin)) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = yMin; g <= yMax; g += 2) { p.line(L, Y(g), R, Y(g)); }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);
    p.stroke(110, 118, 129);
    p.strokeWeight(1);
    p.line(L, Y(0), R, Y(0));

    if (showCap) {
      p.stroke(255, 79, 31);
      p.strokeWeight(1.5);
      for (var dx = L; dx < R - 4; dx += 12) { p.line(dx, Y(1), Math.min(dx + 6, R), Y(1)); }
    }

    function plotLogCurve(mult, r, gr, bl) {
      p.noFill();
      p.stroke(r, gr, bl);
      p.strokeWeight(2.5);
      p.beginShape();
      for (var k = 0; k <= depth; k++) {
        var lv = k * Math.log(mult) / Math.LN10;
        if (showCap && lv > 1) { lv = 1; }
        p.vertex(X(k), Y(lv));
      }
      p.endShape();
    }

    plotLogCurve(gain, 36, 70, 216);
    plotLogCurve(0.25 * gain, 255, 79, 31);
    plotLogCurve(1 + gain / depth, 14, 140, 122);

    // Button
    var bx = p.width * 0.68, bw = p.width * 0.26, by = p.height * 0.03, bh = 28;
    p.stroke(showCap ? p.color(255, 79, 31) : p.color(20, 24, 31, 30));
    p.strokeWeight(1.5);
    p.fill(showCap ? p.color(255, 79, 31) : p.color(250, 250, 251));
    p.rect(bx, by, bw, bh, 6);
    p.noStroke();
    p.fill(showCap ? p.color(250, 250, 251) : p.color(20, 24, 31));
    p.textSize(13);
    p.textAlign(p.CENTER, p.CENTER);
    p.text(showCap ? "Clipping cap on (10)" : "Show clipping cap", bx + bw / 2, by + bh / 2);

    p.textAlign(p.LEFT, p.CENTER);
    p.fill(20, 24, 31);
    p.text("per-layer gain g = " + gain.toFixed(2), L, p.height * 0.07);
    p.fill(36, 70, 216);
    p.text("plain g^k", L, p.height * 0.14);
    p.fill(14, 140, 122);
    p.text("residual (1+g/20)^k", L + (R - L) * 0.22, p.height * 0.14);
    p.fill(255, 79, 31);
    p.text("sigmoid (0.25g)^k", L + (R - L) * 0.56, p.height * 0.14);

    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = yMin; g <= yMax; g += 2) { p.text("1e" + g, L - 8, Y(g)); }
    p.textAlign(p.CENTER, p.TOP);
    for (var tick = 0; tick <= depth; tick += 5) { p.text(tick, X(tick), B + 6); }
    p.text("layers traversed k (values outside 1e-6 to 1e6 clamped to border)", (L + R) / 2, p.height * 0.91);
  };
}
```

## Products of Jacobians

Model a feedforward or recurrent network of depth $L$ as a composition of differentiable layers $h_\ell = f_\ell(h_{\ell-1}; \theta_\ell)$ for $\ell = 1, \dots, L$, with input $h_0$ and scalar loss $\mathcal{L}(h_L)$. Define the layer Jacobian $J_\ell = \frac{\partial h_\ell}{\partial h_{\ell-1}} \in \mathbb{R}^{d_\ell \times d_{\ell-1}}$ (see [matrix calculus and Jacobians](/courses/math/matrix-calculus-and-jacobians) and [backpropagation](/courses/dl/backpropagation)).

By the multivariate chain rule, the gradient with respect to hidden state $h_k$ ($0 \le k < L$) is a product of transposed Jacobians:

$$
\frac{\partial \mathcal{L}}{\partial h_k} = \left(\prod_{\ell=k+1}^{L} J_\ell^\top\right) \frac{\partial \mathcal{L}}{\partial h_L}
= J_{k+1}^\top J_{k+2}^\top \cdots J_L^\top \, \frac{\partial \mathcal{L}}{\partial h_L}
$$

Here $\frac{\partial \mathcal{L}}{\partial h_L}$ is the upstream gradient at the output layer. Writing $P = J_L J_{L-1} \cdots J_{k+1}$ gives $\frac{\partial \mathcal{L}}{\partial h_k} = P^\top \frac{\partial \mathcal{L}}{\partial h_L}$. Because matrix multiplication compounds across $L - k$ factors, even modest deviations from unit scale produce exponential growth or decay.

## Singular value and spectral radius bounds

Use the spectral norm $\|A\|_2 = \sigma_{\max}(A)$, the largest singular value of $A$ (see [orthogonality, QR and matrix norms](/courses/math/orthogonality-qr-and-matrix-norms) and [SVD and PCA](/courses/math/svd-and-pca)). Since $\|A^\top\|_2 = \|A\|_2$ and the spectral norm is submultiplicative ($\|AB\|_2 \le \|A\|_2 \|B\|_2$), any sequence of layer Jacobians obeys:

$$
\left\|\frac{\partial \mathcal{L}}{\partial h_k}\right\|_2 \le \left(\prod_{\ell=k+1}^{L} \sigma_{\max}(J_\ell)\right) \left\|\frac{\partial \mathcal{L}}{\partial h_L}\right\|_2
$$

Here $\sigma_{\max}(J_\ell)$ is the largest singular value of $J_\ell$. Whenever every $J_\ell$ is square and invertible with smallest singular value $\sigma_{\min}(J_\ell) > 0$, we also obtain a lower bound:

$$
\left\|\frac{\partial \mathcal{L}}{\partial h_k}\right\|_2 \ge \left(\prod_{\ell=k+1}^{L} \sigma_{\min}(J_\ell)\right) \left\|\frac{\partial \mathcal{L}}{\partial h_L}\right\|_2
$$

If $\sigma_{\max}(J_\ell) \le \gamma < 1$ at every layer, gradients vanish exponentially at least as fast as $\gamma^{L-k}$. If $\sigma_{\min}(J_\ell) \ge \gamma > 1$, every nonzero gradient explodes at least as fast as $\gamma^{L-k}$.

When the same square matrix $A \in \mathbb{R}^{d \times d}$ repeats at every step (as in a linear recurrent network with $J_\ell = A$), long-term behaviour is governed by the **spectral radius** $\rho(A) = \max_i |\lambda_i(A)|$, the largest eigenvalue magnitude (see [diagonalisation and the characteristic polynomial](/courses/math/diagonalisation-and-the-characteristic-polynomial) and [dynamical systems](/courses/math/dynamical-systems)). **Gelfand's formula** states that for any matrix norm $\|\cdot\|$:

$$
\lim_{k \to \infty} \|A^k\|^{1/k} = \rho(A)
$$

Thus $\rho(A) < 1$ guarantees $\|A^k\|_2 \to 0$ eventually, and $\rho(A) > 1$ guarantees divergence. **Important caveat:** when $A$ is **non-normal** ($A^\top A \neq A A^\top$), $\rho(A) < 1$ does not prevent dramatic *transient* growth at finite depth $k$, because $\rho(A) \le \|A\|_2$ can be a strict inequality. The worked example demonstrates this directly.

## Activation saturation

For an affine layer followed by an elementwise differentiable activation $\phi$, $h_\ell = \phi(z_\ell)$ with $z_\ell = W_\ell h_{\ell-1} + b_\ell$, the Jacobian is

$$
J_\ell = \operatorname{diag}\!\bigl(\phi'(z_\ell)\bigr)\, W_\ell
$$

Here $\operatorname{diag}(\phi'(z_\ell))$ is the diagonal matrix of local activation slopes, and $W_\ell$ is the layer weight matrix. Since the spectral norm of a diagonal matrix is its largest absolute entry, submultiplicativity yields

$$
\|J_\ell\|_2 \le \|\phi'\|_\infty \, \|W_\ell\|_2, \qquad \|\phi'\|_\infty = \max_i |\phi'(z_{\ell, i})|
$$

For sigmoid, $\sigma'(z) = \sigma(z)(1 - \sigma(z)) \le 1/4$ everywhere, so any network with $\|W_\ell\|_2 \le 1$ shrinks gradients to at most $4^{-L}$ of the output gradient. For $\tanh$, the slope peaks at $1$ at $z = 0$ but falls quickly once $|z|$ grows (saturation). For ReLU, $\phi'(z) \in \{0, 1\}$, avoiding shrinkage on active units, while negative pre-activations introduce zero rows in $J_\ell$ and can collapse rank (see [activations and initialisation](/courses/dl/activations-and-initialisation)).

## Initialisation variance

Even before training updates a single weight, poor scaling pushes forward activations to zero or infinity, driving activations into saturation or numerical overflow. Consider $z_{\ell, i} = \sum_{j=1}^{n_{\text{in}}} W_{\ell, ij} h_{\ell-1, j}$. Assume independent zero-mean weights with variance $\sigma_w^2$, independent zero-mean inputs with variance $q_{\ell-1}$, and zero biases. Then:

$$
\operatorname{Var}(z_{\ell, i}) = n_{\text{in}}\,\sigma_w^2\,q_{\ell-1}
$$

Here $n_{\text{in}}$ is the layer input width. Keeping variance constant ($q_\ell = q_{\ell-1}$) requires $n_{\text{in}} \sigma_w^2 = 1$ in the forward pass and, by symmetry, $n_{\text{out}} \sigma_w^2 = 1$ in the backward pass:

- **Xavier/Glorot initialisation** (Glorot and Bengio, "Understanding the difficulty of training deep feedforward neural networks", 2010) compromises at $\sigma_w^2 = \frac{2}{n_{\text{in}} + n_{\text{out}}}$, suited to linear or $\tanh$ layers near zero.
- **He initialisation** (He, Zhang, Ren, and Sun, "Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification", 2015) uses $\sigma_w^2 = \frac{2}{n_{\text{in}}}$, because for zero-mean symmetric $z$, $\mathbb{E}[\operatorname{ReLU}(z)^2] = \frac{1}{2}\operatorname{Var}(z)$.
- **Orthogonal initialisation** chooses $W^\top W = I$ (when square), setting every singular value to $1$ so linear propagation preserves norms identically.

## Worked example

**Non-normal transient growth.** Take $A = \begin{pmatrix} 0.9 & 4 \\ 0 & 0.9 \end{pmatrix}$. Both eigenvalues equal $0.9$, so $\rho(A) = 0.9 < 1$, yet the singular values are $4.193$ and $0.193$. Powers of $A$ grow sharply before decaying: $\|A^2\|_2 = 7.290$, $\|A^5\|_2 = 13.149$, peaking at $k = 9$ with $\|A^9\|_2 = 15.506$ (and $\|A^{10}\|_2 = 15.505$), before falling to $2.628$ at $k = 40$ and $0.002$ at $k = 120$. Meanwhile $\|A^k\|_2^{1/k}$ drifts from $1.3154$ ($k = 10$) down to $0.9311$ ($k = 200$), approaching $\rho(A) = 0.9$.

**Saturation and initialisation.** Over $L = 10$ layers with $\|W_\ell\|_2 = 1.0$, sigmoid bounds gradients by $0.25^{10} \approx 9.537 \times 10^{-7}$. At $z = 2$, $\tanh'(2) = 0.0707$, giving $3.099 \times 10^{-12}$. In a 10-layer width-256 ReLU network (512 random Gaussian inputs, seed 0), standard deviation under Xavier scale ($\sqrt{2/(n + n)} = 1/\sqrt{n}$) collapses from $0.585$ (layer 1) to $0.028$ (layer 10), under $1.5/\sqrt{n}$ climbs from $0.877$ to $1.599$, and under He scale ($\sqrt{2/n}$) stays steady from $0.827$ to $0.887$.

## Try it in Python

This script reproduces the non-normal growth, saturation, and initialisation checks in the worked example.

```python
import numpy as np

# 1. Non-normal matrix transient growth and Gelfand's formula
A = np.array([[0.9, 4.0],
              [0.0, 0.9]])
rho = float(np.max(np.abs(np.linalg.eigvals(A))))
svals = np.linalg.svd(A, compute_uv=False)
print("rho(A):", round(rho, 3), "singular values:", np.round(svals, 3))
for k in [1, 2, 5, 10, 40, 120]:
    nAk = float(np.linalg.norm(np.linalg.matrix_power(A, k), 2))
    print(f"  k={k:3d}: ||A^k||_2={nAk:7.3f}, rho^k={rho**k:.4f}")
all_norms = [(k, float(np.linalg.norm(np.linalg.matrix_power(A, k), 2))) for k in range(1, 151)]
peak_k, peak_val = max(all_norms, key=lambda t: t[1])
print(f"peak: k={peak_k}, ||A^k||_2={peak_val:.3f}")
for k in [10, 50, 100, 200]:
    print(f"  Gelfand k={k:3d}: {(np.linalg.norm(np.linalg.matrix_power(A, k), 2))**(1.0/k):.4f}")

# 2. Activation saturation bounds over L = 10 layers
for name, slope_max in [("sigmoid", 0.25), ("tanh(z=2)", 1.0 - np.tanh(2.0)**2)]:
    print(f"{name:10s}: max_slope={slope_max:.4f}, bound^10={slope_max**10:.3e}")

# 3. Initialisation variance propagation across 10 ReLU layers (width = 256)
for label, std_w in [("1/sqrt(n)", 1.0 / 16.0), ("He sqrt(2/n)", np.sqrt(2.0 / 256.0)), ("1.5/sqrt(n)", 1.5 / 16.0)]:
    r = np.random.default_rng(0)
    h = r.standard_normal((512, 256))
    stds = []
    for _ in range(10):
        h = np.maximum(0.0, h @ (r.standard_normal((256, 256)) * std_w))
        stds.append(round(float(h.std()), 3))
    print(f"{label:12s}: L1={stds[0]}, L5={stds[4]}, L10={stds[9]}")
```

## Where this shows up in AI and ML systems

Attention divides dot products by $\sqrt{d_k}$ specifically to prevent softmax saturation, and recurrent or linear state-space models constrain transition eigenvalues to keep multi-step products stable over long contexts. Modern architectures also combine carefully scaled initialisation with the three architectural fixes in [Residuals, normalisation, and gradient clipping](/courses/math/residuals-normalisation-and-clipping).

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A recurrent transition matrix A has spectral radius rho(A) = 0.9 < 1. What can still happen at finite sequence length?",
      "options": [
        "||A^k||_2 must decrease strictly at every single step k",
        "If A is non-normal, ||A^k||_2 can spike well above 1 before eventually decaying to 0",
        "Gelfand's formula fails because rho(A) must exceed 1",
        "All singular values of A must equal 0.9"
      ],
      "answer": 1,
      "explain": "In the worked example, A = [[0.9, 4], [0, 0.9]] has rho(A) = 0.9 yet ||A^k||_2 peaks at 15.506 at k = 9 before decaying toward 0. Spectral radius governs only the asymptotic rate."
    },
    {
      "q": "Why does a 10-layer sigmoid network with ||W_l||_2 = 1.0 shrink gradients by at least a factor of roughly 1e-6?",
      "options": [
        "Because sigmoid has maximum slope 1/4, so 0.25^10 = 9.537e-7 bounds the Jacobian product norm",
        "Because sigmoid maps all inputs to negative numbers",
        "Because matrix multiplication cannot exceed 10 layers",
        "Because ReLU zeroes out half of the gradient at every layer"
      ],
      "answer": 0,
      "explain": "The derivative sigma'(z) = sigma(z)(1 - sigma(z)) never exceeds 0.25. Multiplying 10 layer Jacobians bounded by 0.25 each cuts gradient norm to at most 0.25^10 = 9.537e-7."
    },
    {
      "q": "Why does He initialisation use variance 2 / n_in instead of 1 / n_in for ReLU layers?",
      "options": [
        "To double the output norm at every layer",
        "Because ReLU always increases activation variance by a factor of two",
        "Because for zero-mean symmetric pre-activations, ReLU zeroes half the values and halves the expected square",
        "To force every weight matrix to be orthogonal"
      ],
      "answer": 2,
      "explain": "For zero-mean symmetric z, E[ReLU(z)^2] = (1/2) Var(z). Multiplying weight variance by 2 restores constant activation variance across layers, as the width-256 simulation confirms."
    }
  ]
}
```
