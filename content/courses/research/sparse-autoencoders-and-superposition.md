---
title: "Sparse autoencoders and superposition"
summary: "Models pack more features than neurons as overlapping directions, and sparse autoencoders unpack them with an overcomplete dictionary and sparsity penalty."
---

An individual neuron in a language model often fires for unrelated concepts, such as base64 text, legal clauses and HTML tags. This happens because the model has far more useful concepts than neurons, so it stores them as overlapping directions instead of giving each one its own axis. Sparse autoencoders try to reverse that compression and recover readable features.

Drag inside the circle below to rotate the third feature vector (teal) around the unit circle. The dashed lines connect it to the other two features (cobalt and signal). Watch the maximum squared overlap, called interference, change as the three directions spread out or crowd together.

```p5
// @title Three features competing for two dimensions
// @height 340
// @caption Drag to rotate the teal feature vector. Interference is lowest when the three vectors sit 120 degrees apart.
function sketch(p, size) {
  var angle3 = (240 * Math.PI) / 180;
  var a1 = 0;
  var a2 = (120 * Math.PI) / 180;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateAngle() {
    var cx = p.width * 0.4;
    var cy = p.height * 0.52;
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      angle3 = Math.atan2(-(p.mouseY - cy), p.mouseX - cx);
    }
  }
  p.mouseDragged = updateAngle;
  p.mousePressed = updateAngle;
  p.draw = function () {
    p.background(250, 250, 251);
    var cx = p.width * 0.4;
    var cy = p.height * 0.52;
    var r = Math.min(p.width * 0.28, p.height * 0.38);
    var w1 = [Math.cos(a1), Math.sin(a1)];
    var w2 = [Math.cos(a2), Math.sin(a2)];
    var w3 = [Math.cos(angle3), Math.sin(angle3)];
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.noFill();
    p.circle(cx, cy, r * 2);
    p.line(cx - r - 14, cy, cx + r + 14, cy);
    p.line(cx, cy - r - 14, cx, cy + r + 14);
    var d12 = w1[0] * w2[0] + w1[1] * w2[1];
    var d13 = w1[0] * w3[0] + w1[1] * w3[1];
    var d23 = w2[0] * w3[0] + w2[1] * w3[1];
    var maxInt = Math.max(d12 * d12, d13 * d13, d23 * d23);
    p.stroke(20, 24, 31, 30);
    p.line(cx + w3[0] * r, cy - w3[1] * r, cx + w1[0] * r, cy - w1[1] * r);
    p.line(cx + w3[0] * r, cy - w3[1] * r, cx + w2[0] * r, cy - w2[1] * r);
    var vecs = [
      { v: w1, c: [36, 70, 216], label: "w1" },
      { v: w2, c: [255, 79, 31], label: "w2" },
      { v: w3, c: [14, 140, 122], label: "w3 (drag)" }
    ];
    for (var i = 0; i < vecs.length; i++) {
      var ex = cx + vecs[i].v[0] * r;
      var ey = cy - vecs[i].v[1] * r;
      p.stroke(vecs[i].c[0], vecs[i].c[1], vecs[i].c[2]);
      p.strokeWeight(3);
      p.line(cx, cy, ex, ey);
      p.noStroke();
      p.fill(vecs[i].c[0], vecs[i].c[1], vecs[i].c[2]);
      p.circle(ex, ey, 11);
      p.fill(20, 24, 31);
      p.textSize(13);
      p.textAlign(p.CENTER, p.CENTER);
      p.text(vecs[i].label, cx + vecs[i].v[0] * (r + 22), cy - vecs[i].v[1] * (r + 22));
    }
    var tx = Math.max(p.width * 0.72, cx + r + 52);
    if (tx + 120 > p.width) tx = p.width - 145;
    p.textAlign(p.LEFT, p.TOP);
    p.textSize(13);
    p.fill(20, 24, 31);
    p.text("Pairwise dot^2", tx, 46);
    p.fill(110, 118, 129);
    p.text("w1 . w2: " + (d12 * d12).toFixed(2), tx, 74);
    p.text("w1 . w3: " + (d13 * d13).toFixed(2), tx, 98);
    p.text("w2 . w3: " + (d23 * d23).toFixed(2), tx, 122);
    p.fill(maxInt < 0.27 ? 14 : 255, maxInt < 0.27 ? 140 : 79, maxInt < 0.27 ? 122 : 31);
    p.text("Max: " + maxInt.toFixed(2), tx, 158);
    p.fill(110, 118, 129);
    var deg = Math.round(((angle3 * 180) / Math.PI + 360) % 360);
    p.text("Angle: " + deg + " deg", tx, 186);
    p.text("Best: 240 deg (0.25)", tx, 214);
  };
}
```

## The idea

In a $d$-dimensional space, you can fit at most $d$ orthogonal vectors. Two features fit cleanly on the horizontal and vertical axes of a plane with zero interference. Once a model wants to represent three features in two dimensions, it cannot keep them orthogonal.

**Superposition** is the strategy of packing $m > d$ features into $d$ dimensions as almost-orthogonal unit vectors. This works when features are **sparse**, meaning only one or a few of them are active on any given token. Because inactive features contribute nothing, the small overlap between directions only matters when two overlapping features fire at the same time. Elhage et al. ("Toy Models of Superposition", 2022) showed that neural networks learn this packing naturally, which explains why individual neurons appear **polysemantic** (responding to multiple unrelated ideas).

To unpack those hidden features, researchers train a **sparse autoencoder (SAE)** on a model's activation vector $\mathbf{x}$. Unlike a classic autoencoder that compresses into a smaller bottleneck, an SAE projects $\mathbf{x}$ into a *wider*, overcomplete hidden layer of size $m > d$, and adds a penalty that forces most entries of the hidden vector $\mathbf{f}$ to stay zero. The hope is that each active coordinate in $\mathbf{f}$ corresponds to one clean, monosemantic direction in the model's activation space (Bricken et al., "Towards Monosemanticity: Decomposing Language Models With Dictionary Learning", 2023; Cunningham et al., "Sparse Autoencoders Find Highly Interpretable Features in Language Models", 2023).

## The formula

A standard ReLU sparse autoencoder maps an activation vector $\mathbf{x} \in \mathbb{R}^d$ to sparse feature activations $\mathbf{f} \in \mathbb{R}^m$ and reconstructs $\hat{\mathbf{x}} \in \mathbb{R}^d$:

$$
\mathbf{f} = \operatorname{ReLU}\!\left(W_{\text{enc}}(\mathbf{x} - \mathbf{b}_{\text{dec}}) + \mathbf{b}_{\text{enc}}\right)
$$

$$
\hat{\mathbf{x}} = W_{\text{dec}} \mathbf{f} + \mathbf{b}_{\text{dec}}
$$

$$
\mathcal{L} = \|\mathbf{x} - \hat{\mathbf{x}}\|_2^2 + \lambda \|\mathbf{f}\|_1
$$

Here $W_{\text{enc}}$ is the $m \times d$ encoder matrix, $W_{\text{dec}}$ is the $d \times m$ decoder matrix whose columns are unit-norm dictionary directions, $\mathbf{b}_{\text{enc}}$ and $\mathbf{b}_{\text{dec}}$ are bias vectors, $\operatorname{ReLU}$ sets negative entries to zero, and $\lambda > 0$ balances reconstruction error against the $L_1$ sparsity penalty $\|\mathbf{f}\|_1 = \sum_i |f_i|$.

## The worked example

The numbers below are illustrative. First, place $m = 3$ unit feature vectors in $d = 2$ dimensions, spaced 120 degrees apart:

| Feature | Vector $\mathbf{w}_i$ |
|---|---|
| $\mathbf{w}_1$ (0 deg) | $(1.000, 0.000)$ |
| $\mathbf{w}_2$ (120 deg) | $(-0.500, 0.866)$ |
| $\mathbf{w}_3$ (240 deg) | $(-0.500, -0.866)$ |

Every pair has dot product $-0.5$, so the squared interference is $(-0.5)^2 = 0.25$. Look at what happens when reading features back with $W^\top \mathbf{x}$ followed by ReLU:

- **One feature fires** ($\mathbf{x} = \mathbf{w}_1$): the projections are $(1.0, -0.5, -0.5)$. ReLU removes the negative interference and recovers $(1.0, 0.0, 0.0)$ cleanly.
- **Two features fire together** ($\mathbf{x} = \mathbf{w}_1 + \mathbf{w}_2 = (0.5, 0.866)$): the projections drop to $(0.5, 0.5, -1.0)$. ReLU gives $(0.5, 0.5, 0.0)$, cutting both active features in half because the two directions partially cancel each other.

Now run one forward pass of a toy SAE on $\mathbf{x} = (1.0, 0.0)$ with $W_{\text{dec}} = [\mathbf{w}_1, \mathbf{w}_2, \mathbf{w}_3]$, tied encoder $W_{\text{enc}} = W_{\text{dec}}^\top$, $\mathbf{b}_{\text{dec}} = (0, 0)$, $\mathbf{b}_{\text{enc}} = (-0.2, -0.2, -0.2)$, and $\lambda = 0.1$:

1. Pre-activation: $W_{\text{enc}} \mathbf{x} + \mathbf{b}_{\text{enc}} = (1.0, -0.5, -0.5) + (-0.2, -0.2, -0.2) = (0.8, -0.7, -0.7)$.
2. Feature vector: $\mathbf{f} = \operatorname{ReLU}(0.8, -0.7, -0.7) = (0.8, 0.0, 0.0)$. Only one feature is active ($L_0 = 1$).
3. Reconstruction: $\hat{\mathbf{x}} = W_{\text{dec}} \mathbf{f} = 0.8 \cdot (1.0, 0.0) = (0.8, 0.0)$.
4. Loss terms: reconstruction error is $(1.0 - 0.8)^2 + 0^2 = 0.04$, sparsity penalty is $0.1 \times 0.8 = 0.08$, so total loss is $\mathcal{L} = 0.12$.

Compare that to zero encoder bias ($\mathbf{b}_{\text{enc}} = \mathbf{0}$): $\mathbf{f} = (1.0, 0.0, 0.0)$, reconstruction error is $0.0$, $L_1$ is $1.0$, and total loss is $0.10$. The negative bias lowers the $L_1$ term but shrinks the active feature from $1.0$ down to $0.8$. This **feature shrinkage** is a known side effect of the $L_1$ penalty in ReLU SAEs, and much recent interpretability research tries to separate feature detection from magnitude estimation.

## Code

This script reproduces the superposition geometry, the single- versus two-feature interference, the toy SAE forward pass, and a small random-vector check in higher dimensions.

```python
import numpy as np

angles = np.deg2rad([0.0, 120.0, 240.0])
W = np.stack([np.cos(angles), np.sin(angles)], axis=0)
print("Gram matrix W^T W:\n", np.round(W.T @ W, 3))
print("Off-diagonal squared interference:", round(float((W.T @ W)[0, 1] ** 2), 3))

# Single feature vs two features firing together
x1 = W[:, 0]
x12 = W[:, 0] + W[:, 1]
print("Single feature proj:", np.round(W.T @ x1, 3), "ReLU:", np.round(np.maximum(0.0, W.T @ x1), 3))
print("Two features proj:", np.round(W.T @ x12, 3), "ReLU:", np.round(np.maximum(0.0, W.T @ x12), 3))

# Toy SAE forward pass (d=2, m=3)
W_dec = W.copy()
W_enc = W_dec.T
b_dec = np.array([0.0, 0.0])
b_enc = np.array([-0.2, -0.2, -0.2])
lam = 0.1

x = np.array([1.0, 0.0])
pre_act = W_enc @ (x - b_dec) + b_enc
f = np.maximum(0.0, pre_act)
x_hat = W_dec @ f + b_dec
recon = float(np.sum((x - x_hat) ** 2))
sparsity = float(np.sum(np.abs(f)))
print("pre_act:", np.round(pre_act, 3), "f:", np.round(f, 3), "x_hat:", np.round(x_hat, 3))
print("recon:", round(recon, 3), "l1:", round(sparsity, 3), "loss:", round(recon + lam * sparsity, 3))

# Zero-bias comparison
f0 = np.maximum(0.0, W_enc @ (x - b_dec))
x_hat0 = W_dec @ f0 + b_dec
r0 = float(np.sum((x - x_hat0) ** 2))
s0 = float(np.sum(np.abs(f0)))
print("no-bias recon:", round(r0, 3), "l1:", round(s0, 3), "loss:", round(r0 + lam * s0, 3))

# Why higher dimensions fit more almost-orthogonal features
rng = np.random.default_rng(0)
for d, m in [(2, 3), (8, 12)]:
    vecs = rng.normal(size=(d, m))
    vecs /= np.linalg.norm(vecs, axis=0, keepdims=True)
    g = vecs.T @ vecs
    np.fill_diagonal(g, 0.0)
    print(f"random d={d}, m={m}: max |dot|={np.max(np.abs(g)):.3f}, mean dot^2={np.mean(g**2):.3f}")
```

## Where this shows up in LLMs

Large language models store thousands of concepts inside residual streams and MLP layers with only a few thousand coordinates per layer. Researchers train sparse autoencoders on those activations with dictionaries many times wider than the layer dimension to find features for topics, syntax, refusal behaviour and factual errors. Once isolated, a feature can be inspected, monitored for safety, or steered by adding its decoder vector back into the residual stream during generation.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "When can a neural network pack more features than dimensions with low error?",
      "options": [
        "Only when every feature fires on every token",
        "Only when features are stored as negative integers",
        "When features are sparse, so few of them are active at once",
        "When the decoder matrix has more rows than columns"
      ],
      "answer": 2,
      "explain": "Superposition relies on sparsity: almost-orthogonal directions barely interfere when only a small subset is active together. Dense features that always co-occur interfere heavily."
    },
    {
      "q": "Why does a sparse autoencoder use an overcomplete hidden layer (m > d)?",
      "options": [
        "To give each superposed feature its own separate coordinate",
        "To shrink the activation vector before saving it to disk",
        "To force all hidden activations to be negative",
        "To eliminate the need for a decoder matrix"
      ],
      "answer": 0,
      "explain": "Because the original layer packs more features than dimensions, unpacking them requires more hidden coordinates than input dimensions. A bottleneck (m < d) would compress them even further."
    },
    {
      "q": "In the worked example, why did the ReLU projection of w1 + w2 drop from 1.0 to 0.5 for both active features?",
      "options": [
        "Because the L1 penalty was set to 0.5",
        "Because the decoder vectors were not normalised",
        "Because the third feature fired and overwrote them",
        "Because w1 and w2 have a negative dot product (-0.5) and partially cancel each other"
      ],
      "answer": 3,
      "explain": "At 120 degrees apart, w1 dot w2 is -0.5. When both fire together, each receives 1.0 from itself and -0.5 from the other, yielding 0.5."
    },
    {
      "q": "In the toy SAE pass with b_enc = (-0.2, -0.2, -0.2) and lambda = 0.1, what is the total loss?",
      "options": [
        "0.04",
        "0.12",
        "0.80",
        "0.10"
      ],
      "answer": 1,
      "explain": "The reconstruction error is (1.0 - 0.8)^2 = 0.04 and the weighted L1 penalty is 0.1 * 0.8 = 0.08, summing to 0.12. The value 0.10 is the zero-bias loss, not the biased pass."
    }
  ]
}
```
