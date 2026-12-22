---
title: "Residuals, normalisation, and gradient clipping"
summary: "Residual skip paths, LayerNorm Jacobians and global gradient-norm clipping keep deep-network gradients stable across dozens or hundreds of layers."
---

The previous lesson, [Vanishing and exploding gradients](/courses/math/vanishing-and-exploding-gradients), showed why multiplying dozens of layer Jacobians makes gradients shrink or blow up exponentially. Every modern deep architecture breaks that chain at a different point: residual connections add an identity path, layer normalisation cancels uniform scale growth in backpropagation, and gradient clipping caps rare runaway steps.

Drag left and right across the sketch below to vary the branch variance increment $c$ from $0.1$ to $1.5$ across a network of depth $L = 20$ (plotted on a base-10 log scale). Compare the teal scaled residual stack $(1 + c / L)^k$ with the orange unscaled stack $(1 + c)^k$. Watch the teal curve settle neatly under the dashed asymptote $e^c$ no matter how deep the stack gets, while the orange curve shoots off the top border.

```p5
// @title Scaled residual (1 + c/L)^k versus unscaled (1 + c)^k
// @height 340
// @caption Drag left and right to vary branch strength c from 0.1 to 1.5 at depth L = 20.
function sketch(p, size) {
  var c = 1.0;
  var Ldepth = 20;

  function updateC() {
    var L = Math.max(52, p.width * 0.10), R = p.width - 24;
    c = p.constrain(p.map(p.mouseX, L, R, 0.1, 1.5), 0.1, 1.5);
  }
  function inside() { return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height; }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { if (inside()) updateC(); };
  p.mouseDragged = function () { if (inside()) updateC(); };

  p.draw = function () {
    p.background(250, 250, 251);
    var L = Math.max(52, p.width * 0.10), R = p.width - 24;
    var T = 64, B = p.height - 48;
    var yMin = 0, yMax = 5;
    function X(k) { return L + (k / Ldepth) * (R - L); }
    function Y(lv) { return B - ((p.constrain(lv, yMin, yMax) - yMin) / (yMax - yMin)) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = yMin; g <= yMax; g++) { p.line(L, Y(g), R, Y(g)); }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    // e^c asymptote (cobalt dashed)
    var asymLv = c / Math.LN10;
    p.stroke(36, 70, 216);
    p.strokeWeight(1.5);
    for (var dx = L; dx < R - 4; dx += 12) {
      p.line(dx, Y(asymLv), Math.min(dx + 6, R), Y(asymLv));
    }

    // Unscaled (1 + c)^k (signal orange)
    p.noFill();
    p.stroke(255, 79, 31);
    p.strokeWeight(2.5);
    p.beginShape();
    for (var k0 = 0; k0 <= Ldepth; k0++) {
      var lvU = k0 * Math.log(1 + c) / Math.LN10;
      p.vertex(X(k0), Y(lvU));
    }
    p.endShape();

    // Scaled residual (1 + c/L)^k (teal)
    p.stroke(14, 140, 122);
    p.strokeWeight(2.8);
    p.beginShape();
    for (var k1 = 0; k1 <= Ldepth; k1++) {
      var lvS = k1 * Math.log(1 + c / Ldepth) / Math.LN10;
      p.vertex(X(k1), Y(lvS));
    }
    p.endShape();

    var endScaled = Math.pow(1 + c / Ldepth, Ldepth);
    var endUnscaled = Math.pow(1 + c, Ldepth);
    var asym = Math.exp(c);

    // Labels
    p.noStroke();
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("c = " + c.toFixed(2) + "   depth L = 20   e^c = " + asym.toFixed(2), L, 12);
    p.fill(14, 140, 122);
    p.text("scaled (1+c/L)^L = " + endScaled.toFixed(2), L, 34);
    p.fill(255, 79, 31);
    p.text("unscaled (1+c)^L = " + (endUnscaled > 9999 ? endUnscaled.toExponential(2) : endUnscaled.toFixed(1)), L + 185, 34);

    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = yMin; g <= yMax; g++) { p.text("1e" + g, L - 8, Y(g)); }
    p.textAlign(p.CENTER, p.TOP);
    for (var tk = 0; tk <= Ldepth; tk += 5) { p.text(tk, X(tk), B + 6); }
    p.text("layers traversed k (values above 1e5 clamped to border)", (L + R) * 0.5, B + 26);
  };
}
```

## Residual connections

A residual block computes $h_\ell = h_{\ell-1} + \beta F_\ell(h_{\ell-1})$, where $F_\ell$ is a subnetwork and $\beta > 0$ is a branch scale (He, Zhang, Ren, and Sun, "Deep Residual Learning for Image Recognition", 2016; see [residual networks and skip connections](/courses/dl/residual-networks-and-skip-connections)). Its Jacobian is

$$
J_\ell = I + \beta J_{F_\ell}
$$

Here $I$ is the identity matrix and $J_{F_\ell} = \frac{\partial F_\ell}{\partial h_{\ell-1}}$. Expanding the product across layers preserves an additive identity path $I$ plus sums of branch-Jacobian products, preventing gradients from collapsing just because one $J_{F_\ell}$ is small or zero. By the triangle inequality, every singular value of $J_\ell$ stays trapped inside:

$$
1 - \beta \sigma_{\max}(J_{F_\ell}) \le \sigma_{\min}(J_\ell) \le \sigma_{\max}(J_\ell) \le 1 + \beta \sigma_{\max}(J_{F_\ell})
$$

If uncorrelated residual branches add variance $c / L$ per block (for instance by scaling projection weights with $\beta \propto 1/\sqrt{L}$), then across $L$ layers total variance scales by $(1 + c/L)^L \to e^c$, staying bounded independently of depth $L$ instead of exploding exponentially.

## Normalisation

Layer normalisation centres and rescales each feature vector $z \in \mathbb{R}^d$ to mean $\mu$ and standard deviation $\sigma_z = \sqrt{\frac{1}{d}\sum_{i=1}^d (z_i - \mu)^2}$ (ignoring a tiny $\varepsilon$ for clarity; see [normalisation and regularisation](/courses/dl/normalisation-and-regularisation)):

$$
\hat{z} = \frac{z - \mu \mathbf{1}}{\sigma_z}
$$

Here $\mathbf{1}$ is the all-ones vector of length $d$. Differentiating $\hat{z}$ with respect to $z$ gives the exact symmetric Jacobian:

$$
J_{\text{LN}}(z) = \frac{1}{\sigma_z}\left(I - \frac{1}{d}\mathbf{1}\mathbf{1}^\top - \frac{1}{d}\hat{z}\hat{z}^\top\right)
$$

Because $\mathbf{1}$ and $\hat{z}$ are orthogonal ($\mathbf{1}^\top \hat{z} = 0$) and $\|\mathbf{1}\|_2^2 = \|\hat{z}\|_2^2 = d$, the parenthesised matrix is an orthogonal projection onto a $(d - 2)$-dimensional subspace. It has two eigenvalues equal to $0$ (along $\mathbf{1}$ and $\hat{z}$) and $d - 2$ eigenvalues equal to $1$. Therefore $J_{\text{LN}}(\alpha z) = \frac{1}{\alpha} J_{\text{LN}}(z)$ for any $\alpha > 0$: normalising controls forward magnitude and automatically cancels uniform scale growth $\alpha$ during backpropagation.

## Gradient clipping

When exploding gradients still occur (for example from a sharp loss cliff or rare outlier batch), **global-norm clipping** (Pascanu, Mikolov, and Bengio, "On the difficulty of training recurrent neural networks", 2013) rescales the full gradient vector $g$ whenever its Euclidean norm exceeds a threshold $\tau > 0$:

$$
g_{\text{clip}} = g \cdot \min\!\left(1,\, \frac{\tau}{\|g\|_2}\right)
$$

Geometrically, clipping leaves the gradient *direction* unchanged ($\cos(g, g_{\text{clip}}) = 1$) while capping $\|g_{\text{clip}}\|_2 \le \tau$, keeping update steps bounded. Critically, clipping cannot fix vanishing gradients: whenever $\|g\|_2 \le \tau$, the scaling factor equals $1$ and $g_{\text{clip}} = g$.

## Worked example

**Residual scaling.** With $c = 1.0$, $(1 + 1/L)^L$ is $2.594$ ($L = 10$), $2.653$ ($L = 20$), and $2.692$ ($L = 50$), approaching $e \approx 2.718$, whereas $1.5^L$ hits $6.376 \times 10^8$ at $L = 50$.

**LayerNorm Jacobian.** For $z = (1, 3, 5, 7)$, $\mu = 4.0$, $\sigma_z = \sqrt{5} \approx 2.236$, and $1/\sigma_z \approx 0.447$. The eigenvalues of $J_{\text{LN}}(z)$ are $(0, 0, 0.4472, 0.4472)$, matching finite differences to $1.77 \times 10^{-10}$, and $J_{\text{LN}}(2z) = \frac{1}{2} J_{\text{LN}}(z)$ holds to machine precision ($\|J_{\text{LN}}(2z)\|_2 = 0.224$).

**Gradient clipping.** With $\tau = 1.0$, $g = (3, 4)$ has $\|g\|_2 = 5.0$, so it scales by $0.2$ to $(0.6, 0.8)$ with norm $1.0$ and cosine similarity $1.0$. A small gradient $g = (0.3, 0.4)$ ($\|g\|_2 = 0.5$) is unchanged.

## Try it in Python

This script reproduces the residual scaling, LayerNorm Jacobian, and gradient clipping checks.

```python
import numpy as np

# 1. Residual scaling vs exponential growth
for depth in [10, 20, 50]:
    print(f"L={depth:2d}: 1.5^L={1.5**depth:13.3f}, (1+1/L)^L={(1.0 + 1.0/depth)**depth:.3f}")

# 2. LayerNorm Jacobian: analytic vs finite differences and scaling invariance
def ln(z):
    mu = z.mean()
    std = np.sqrt(np.mean((z - mu) ** 2))
    return (z - mu) / std

def ln_jac(z):
    d = len(z)
    mu = z.mean()
    std = np.sqrt(np.mean((z - mu) ** 2))
    zh = ((z - mu) / std).reshape(-1, 1)
    return (np.eye(d) - np.ones((d, d)) / d - (zh @ zh.T) / d) / std

z = np.array([1.0, 3.0, 5.0, 7.0])
J = ln_jac(z)
eps = 1e-6
J_fd = np.column_stack([(ln(z + eps * np.eye(4)[j]) - ln(z - eps * np.eye(4)[j])) / (2 * eps) for j in range(4)])
print("LN std:", round(float(np.sqrt(np.mean((z - z.mean())**2))), 3),
      "1/std:", round(float(1.0 / np.sqrt(np.mean((z - z.mean())**2))), 3))
print("LN max |J - J_fd|:", f"{float(np.max(np.abs(J - J_fd))):.2e}")
print("LN eigs:", np.round(np.sort(np.linalg.eigvalsh(J)), 4))
print("LN ||J(z)||_2:", round(float(np.linalg.norm(J, 2)), 3),
      "||J(2z)||_2:", round(float(np.linalg.norm(ln_jac(2.0 * z), 2)), 3))

# 3. Global-norm gradient clipping
tau = 1.0
for g in [np.array([3.0, 4.0]), np.array([0.3, 0.4])]:
    ng = float(np.linalg.norm(g, 2))
    sc = min(1.0, tau / ng)
    gc = g * sc
    cos = float((g @ gc) / (ng * np.linalg.norm(gc, 2)))
    print(f"g={g.tolist()}: norm={ng:.3f}, scale={sc:.3f}, clipped={np.round(gc, 3).tolist()}, cos={cos:.3f}")
```

## Where this shows up in AI and ML systems

Transformer training stacks every mechanism from this lesson together. Pre-norm blocks place LayerNorm or RMSNorm inside each residual branch so the skip path stays an uncluttered identity stream, and residual output projections are commonly scaled down by $1/\sqrt{2L}$ to keep variance bounded as depth grows. Large-scale pretraining applies global gradient-norm clipping (commonly around $\tau = 1.0$) to survive occasional loss spikes, countering the instability mechanisms from [Vanishing and exploding gradients](/courses/math/vanishing-and-exploding-gradients).

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, what are the eigenvalues of the LayerNorm Jacobian at z = (1, 3, 5, 7)?",
      "options": [
        "(1, 1, 1, 1)",
        "(2.236, 2.236, 2.236, 2.236)",
        "(0, 0, 0, 0.4472)",
        "(0, 0, 0.4472, 0.4472)"
      ],
      "answer": 3,
      "explain": "LayerNorm projects out the mean direction (1) and the radial direction (z_hat), giving two zero eigenvalues, and scales the remaining d - 2 = 2 directions by 1 / sigma_z = 1 / sqrt(5) = 0.4472."
    },
    {
      "q": "How does global-norm gradient clipping with threshold tau = 1.0 behave on g = (0.3, 0.4)?",
      "options": [
        "It leaves g unchanged because ||g||_2 = 0.5 <= 1.0",
        "It stretches g to norm 1.0 to fix vanishing gradients",
        "It clips each coordinate independently to zero",
        "It reverses the direction of g"
      ],
      "answer": 0,
      "explain": "The factor min(1, tau / ||g||_2) equals 1 whenever ||g||_2 <= tau. Clipping caps exploding gradients without boosting small or vanishing ones."
    },
    {
      "q": "Why does scaling a residual branch by 1 / sqrt(L) help keep activation variance stable in very deep networks?",
      "options": [
        "It forces every weight matrix to be symmetric",
        "It removes the identity skip connection",
        "Uncorrelated variance increments of order c / L compound as (1 + c/L)^L, approaching e^c instead of growing exponentially in L",
        "It sets the maximum slope of sigmoid to 1"
      ],
      "answer": 2,
      "explain": "In the worked example with c = 1, (1 + 1/L)^L stays near 2.692 even at L = 50, whereas an unscaled 1.5^L explodes past 600 million."
    }
  ]
}
```
