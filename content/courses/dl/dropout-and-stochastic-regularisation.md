---
title: "Dropout and stochastic regularisation"
summary: "Randomly dropping activations or residual blocks forces a network to share knowledge across paths, acting like an implicit ensemble during training."
---

A large neural network can memorise training patterns by relying on a handful of fragile feature combinations. If one hidden unit learns to fix the mistakes of one specific neighbour, the pair works well on training examples and fails on new data. **Stochastic regularisation** breaks that habit by adding controlled randomness to the forward pass during training, so no single unit or layer can be counted on every step.

Drag left and right in the sketch below to change the drop rate, and click anywhere on the canvas to sample a new random mask. Each square stands for one hidden unit carrying activation $1.0$. Kept units are drawn in cobalt and scaled up by $1 / (1 - p)$ so the layer average stays near $1.0$ over many draws.

```p5
// @title Inverted dropout mask and scaling
// @height 330
// @caption Drag left and right to change drop rate p. Click to draw a new mask.
function sketch(p, size) {
  var pDrop = 0.25;
  var vals = [];
  var n = 12;
  var cols = 4;
  var seed = 1;

  function sampleMask() {
    seed += 1;
    vals = [];
    for (var i = 0; i < n; i++) {
      var r = p.random();
      vals.push(r >= pDrop ? 1 : 0);
    }
  }

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
    p.randomSeed(7);
    sampleMask();
  };

  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      sampleMask();
    }
  };

  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      pDrop = p.constrain(p.map(p.mouseX, 24, p.width - 24, 0, 0.75), 0, 0.75);
      sampleMask();
    }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    var keep = 1 - pDrop;
    var scale = 1 / keep;
    var pad = 28;
    var gridW = p.min(p.width * 0.52, 300);
    var cellW = (gridW - (cols - 1) * 10) / cols;
    var cellH = 44;
    var startY = 76;

    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Drop rate p = " + pDrop.toFixed(2) + "   Keep rate q = " + keep.toFixed(2), pad, 20);
    p.fill(110, 118, 129);
    p.text("Click to resample mask, drag to adjust p", pad, 42);

    var keptCount = 0;
    for (var i = 0; i < n; i++) {
      var r = Math.floor(i / cols);
      var c = i % cols;
      var x = pad + c * (cellW + 10);
      var y = startY + r * (cellH + 10);
      if (vals[i] === 1) {
        keptCount += 1;
        p.fill(36, 70, 216);
        p.stroke(36, 70, 216);
      } else {
        p.fill(250, 250, 251);
        p.stroke(20, 24, 31, 30);
      }
      p.strokeWeight(1.5);
      p.rect(x, y, cellW, cellH, 6);
      p.noStroke();
      p.textAlign(p.CENTER, p.CENTER);
      p.fill(vals[i] === 1 ? 250 : 110, vals[i] === 1 ? 250 : 118, vals[i] === 1 ? 251 : 129);
      p.text(vals[i] === 1 ? scale.toFixed(2) : "0", x + cellW / 2, y + cellH / 2);
    }

    var rx = pad + gridW + 30;
    var barMaxW = p.max(60, p.width - rx - pad);
    var sampleMean = (keptCount * scale) / n;
    var varRatio = pDrop / keep;

    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("Scale factor (1 / q): " + scale.toFixed(2) + "x", rx, startY);
    p.fill(36, 70, 216);
    p.rect(rx, startY + 22, barMaxW * p.min(scale / 4, 1), 14, 4);

    p.fill(20, 24, 31);
    p.text("This draw mean: " + sampleMean.toFixed(2) + " (target 1.00)", rx, startY + 56);
    p.fill(14, 140, 122);
    p.rect(rx, startY + 78, barMaxW * p.min(sampleMean / 2, 1), 14, 4);

    p.fill(20, 24, 31);
    p.text("Noise variance ratio (p / q): " + varRatio.toFixed(2), rx, startY + 112);
    p.fill(255, 79, 31);
    p.rect(rx, startY + 134, barMaxW * p.min(varRatio / 3, 1), 14, 4);

    p.stroke(20, 24, 31, 30);
    p.line(pad, 260, p.width - pad, 260);
    p.noStroke();
    p.fill(110, 118, 129);
    p.text("Kept units: " + keptCount + " of " + n + "   Expected mean stays 1.00 at every p", pad, 276);
  };
}
```

## Why random dropping works

**Co-adaptation** happens when two hidden units become tightly dependent on each other during training. When dropout randomly silences a fraction $p$ of units on each batch, that dependency becomes unreliable. Every surviving unit must learn a feature that still helps even when random neighbours disappear.

Dropout also acts like training many smaller sub-networks inside one shared set of weights (Srivastava, Hinton, Krizhevsky, Sutskever, and Salakhutdinov, "Dropout: A Simple Way to Prevent Neural Networks from Overfitting", 2014). Each random mask selects a thinned network. At test time, all units stay active, which approximates averaging across those thinned networks without running separate models.

There is a trade-off. Inverted dropout keeps the expected activation unchanged, yet every random mask adds variance to the forward pass. As the orange bar in the sketch shows, higher drop rates inflate that variance quickly. Push $p$ too high and optimisation slows down because the gradient signal becomes noisy.

## The formulas

For **inverted dropout** with drop probability $p$ and keep probability $q = 1 - p$:

$$
\tilde{h}_j = \frac{m_j\, h_j}{q}, \qquad m_j \sim \operatorname{Bernoulli}(q)
$$

Here $h_j$ is the activation of unit $j$ before dropout, $m_j$ is a random binary mask equal to $1$ with probability $q$ and $0$ with probability $p$, and $\tilde{h}_j$ is the training output. At evaluation time, dropout turns off and $\tilde{h}_j = h_j$.

For a fixed input $h_j$, the mean of $\tilde{h}_j$ equals $h_j$, and its variance is

$$
\operatorname{Var}(\tilde{h}_j) = h_j^2 \cdot \frac{p}{1 - p}
$$

Here $\operatorname{Var}(\tilde{h}_j)$ measures how strongly the dropped value fluctuates around $h_j$ from batch to batch. At $p = 0.5$, the noise variance equals $h_j^2$. At $p = 0.75$, it triples to $3 h_j^2$.

**Stochastic depth** (also called **DropPath**) applies the same idea to whole residual blocks instead of individual neurons. During training, block $\ell$ keeps its branch with probability $q_\ell = 1 - p_\ell$:

$$
y_\ell = x_\ell + \frac{b_\ell}{q_\ell}\, F_\ell(x_\ell), \qquad b_\ell \sim \operatorname{Bernoulli}(q_\ell)
$$

Here $x_\ell$ is the block input, $F_\ell(x_\ell)$ is the residual branch output (such as an attention or feed-forward block), $b_\ell$ is one binary coin flip shared across the whole sample's block, and $y_\ell$ is the block output. A common schedule increases the drop probability linearly with depth:

$$
p_\ell = \frac{\ell}{L}\, p_{\max}
$$

Here $\ell$ runs from $1$ to the total number of blocks $L$, and $p_{\max}$ is the drop rate at the final block. Early blocks rarely drop because later layers depend on their basic features.

## The worked example

Consider an illustrative hidden vector $h = [1.0, 2.0, 0.5, 3.0, 1.5, 2.0]$ with mean $1.667$. Apply inverted dropout with drop rate $p = 0.25$, so $q = 0.75$ and the scale factor is $1 / 0.75 = 1.333$.

One seeded draw gives mask $m = [1, 1, 1, 1, 0, 0]$. Multiplying kept entries by $1.333$ produces $\tilde{h} = [1.333, 2.667, 0.667, 4.0, 0.0, 0.0]$. That single draw has mean $1.444$, slightly below $1.667$ because two entries dropped. Across $20{,}000$ draws, the average converges to $1.667$, and the unit means stay near the original values $[0.994, 2.012, 0.502, 2.978, 1.503, 2.013]$.

| Unit | Original $h_j$ | Theoretical variance $h_j^2 (p/q)$ | Simulated variance |
|---|---|---|---|
| 1 | 1.0 | 0.333 | 0.337 |
| 2 | 2.0 | 1.333 | 1.317 |
| 3 | 0.5 | 0.083 | 0.083 |
| 4 | 3.0 | 3.000 | 3.044 |
| 5 | 1.5 | 0.750 | 0.747 |
| 6 | 2.0 | 1.333 | 1.316 |

Notice that larger activations suffer larger absolute variance under dropout, since the variance grows with $h_j^2$.

Now test a linear stochastic depth schedule on an illustrative $10$-layer residual network ($L = 10$) with $p_{\max} = 0.20$:

- Layer 1: $p_1 = 0.02$, keep rate $q_1 = 0.98$, scale $1.02$.
- Layer 5: $p_5 = 0.10$, keep rate $q_5 = 0.90$, scale $1.111$.
- Layer 10: $p_{10} = 0.20$, keep rate $q_{10} = 0.80$, scale $1.25$.

Take layer 10 with input $x = [1.0, 2.0]$ and branch output $F(x) = [0.6, -0.3]$. At test time, $y = x + F(x) = [1.6, 1.7]$. During training, when the block is kept ($b = 1$), $y = x + 1.25\,F(x) = [1.75, 1.625]$. When dropped ($b = 0$), the block acts as a skip connection and returns $y = [1.0, 2.0]$. Weighting both outcomes by their probabilities gives $0.8 \cdot [1.75, 1.625] + 0.2 \cdot [1.0, 2.0] = [1.6, 1.7]$, matching evaluation time exactly.

## Other stochastic regularisers

Three related variants appear often in modern architectures:

- **Attention dropout** applies inverted dropout to the softmax attention weights before multiplying by the values, preventing a query from over-relying on one token position.
- **Spatial dropout** drops entire channels or embedding dimensions together when adjacent entries are strongly correlated.
- **Label smoothing** is a target regulariser rather than a mask. It moves a small slice of probability mass from the true class to the other classes, keeping output logits from growing without bound.

## Try it in Python

This script reproduces every number from the worked example, including the variance check and the residual block calculation.

```python
import numpy as np

rng = np.random.default_rng(0)

# Part A: inverted dropout on a 6-unit hidden vector
h = np.array([1.0, 2.0, 0.5, 3.0, 1.5, 2.0])
p_drop = 0.25
keep = 1.0 - p_drop
scale = 1.0 / keep

mask = rng.random(h.shape) < keep
h_drop = h * mask * scale

print("original h:", h)
print("original mean:", round(float(h.mean()), 3))
print("keep rate:", keep, "scale (1/q):", round(scale, 3))
print("single mask:", mask.astype(int))
print("dropped h:", np.round(h_drop, 3))
print("single draw mean:", round(float(h_drop.mean()), 3))

# Monte Carlo check over 20,000 draws
n_draws = 20000
masks = rng.random((n_draws, h.shape[0])) < keep
samples = h * masks * scale

print("mc unit means:", np.round(samples.mean(axis=0), 3))
print("mc total mean:", round(float(samples.mean()), 3))

theory_var = (h ** 2) * (p_drop / keep)
mc_var = samples.var(axis=0)
print("theory unit var:", np.round(theory_var, 3))
print("mc unit var:", np.round(mc_var, 3))

# Part B: stochastic depth (DropPath) linear schedule for L = 10 layers
L = 10
p_max = 0.20
for layer in [1, 5, 10]:
    p_l = (layer / L) * p_max
    q_l = 1.0 - p_l
    print(f"layer {layer:>2}: p_l={round(p_l, 3)}, q_l={round(q_l, 3)}, scale={round(1.0 / q_l, 3)}")

# Part C: DropPath on a residual block output y = x + (b / q_l) * F(x)
x = np.array([1.0, 2.0])
fx = np.array([0.6, -0.3])
q_10 = 0.80
print("eval y:", np.round(x + fx, 3))
print("kept y:", np.round(x + (1.0 / q_10) * fx, 3))
print("dropped y:", np.round(x, 3))
print("expected y:", np.round(q_10 * (x + (1.0 / q_10) * fx) + (1.0 - q_10) * x, 3))
```

## Where this shows up in LLMs

Encoder models and smaller transformers typically apply dropout to attention weights, residual projections, and embeddings. During large-scale pre-training on massive text corpora where each example is seen roughly once, teams often set dropout very low or to zero to keep training capacity and throughput high. Dropout returns quickly during fine-tuning and adapter training on smaller datasets, where overfitting becomes the main risk.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What happens to the variance of a fixed unit's inverted dropout output when the drop rate rises from 0.25 to 0.50?",
      "options": [
        "It drops by half",
        "It stays unchanged because of 1 / q scaling",
        "It triples, because p / (1 - p) jumps from 1/3 to 1",
        "It becomes zero"
      ],
      "answer": 2,
      "explain": "Scaling by 1 / q preserves the mean, not the variance. Because variance is h^2 times p / (1 - p), moving p from 0.25 to 0.50 multiplies the noise factor from 0.333 to 1.0, which is three times larger."
    },
    {
      "q": "In the worked example, why is the single draw mean 1.444 instead of 1.667?",
      "options": [
        "Randomly dropping two units in a six-unit vector gave a realised fraction below 0.75",
        "Inverted dropout intentionally lowers the mean by 13%",
        "The scale factor should have been 0.75 instead of 1.333",
        "The vector values were sorted before masking"
      ],
      "answer": 0,
      "explain": "With only six units, dropping two removes 33% of entries, which happens to remove slightly more value than expected. Over 20,000 draws the mean settles at 1.667."
    },
    {
      "q": "In a 10-layer residual network using linear stochastic depth with p_max = 0.20, which statement holds for layer 10?",
      "options": [
        "It drops only 2% of the time",
        "It uses no residual skip connection",
        "When kept, its branch output is multiplied by 0.80",
        "When dropped, the layer outputs only x, and when kept, it scales F(x) by 1.25"
      ],
      "answer": 3,
      "explain": "Layer 10 gets the full p_max = 0.20, so q_10 = 0.80 and the scaling factor is 1 / 0.80 = 1.25. Multiplying by 0.80 would shrink the expected branch output."
    },
    {
      "q": "How does DropPath differ from standard inverted dropout?",
      "options": [
        "DropPath only works during evaluation",
        "DropPath drops an entire residual branch for a sample instead of individual scalar units",
        "DropPath never rescales kept activations",
        "DropPath changes the loss targets instead of activations"
      ],
      "answer": 1,
      "explain": "Standard dropout masks individual units independently. DropPath flips one coin for the whole block branch F(x), leaving the skip connection x intact when dropped. Modifying targets describes label smoothing."
    }
  ]
}
```
