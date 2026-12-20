---
title: "Lab: attention patterns"
summary: "Sweep the softmax scaling denominator to see when an attention row focuses on one token or blends every token equally."
---

An attention head computes dot products between a query and every key, divides by a scale factor, and applies softmax. If that scale factor is too small, a single token captures nearly all the weight. If it is too large, attention blurs into a uniform average over the whole context.

## Hypothesis

With fixed raw query-key dot products, increasing the key-dimension divisor $\sqrt{d_k}$ should monotonically lower the largest attention weight, raise the weights on weaker tokens, and push the row's entropy upward toward the uniform ceiling $\ln n$.

## Interactive experiment

Drag the slider at the bottom of the sketch to change the assumed key dimension $d_k$ from 1 to 16. The top strip draws the attention weights from the final token `"it"` to each earlier token as curved lines and shaded cells. Watch the arc to `"dog"` fade and flatten as $\sqrt{d_k}$ grows.

```p5
// @title Scaling factor in self-attention
// @height 360
// @caption Drag the slider to vary d_k from 1 to 16 and watch the attention weights flatten.
function sketch(p, size) {
  var dk = 4;
  var dragging = false;
  var tokens = ["The", "dog", "chased", "it"];
  var raw = [0.0, 2.0, 1.0, 0.0];

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function softmax(arr) {
    var m = -1e9;
    var i;
    for (i = 0; i < arr.length; i++) {
      if (arr[i] > m) m = arr[i];
    }
    var exps = [];
    var sum = 0;
    for (i = 0; i < arr.length; i++) {
      var e = Math.exp(arr[i] - m);
      exps.push(e);
      sum += e;
    }
    var out = [];
    for (i = 0; i < exps.length; i++) {
      out.push(exps[i] / sum);
    }
    return out;
  }

  function updateSlider() {
    var L = 56, R = p.width - 40;
    var ratio = p.constrain((p.mouseX - L) / (R - L), 0, 1);
    dk = 1 + ratio * 15;
  }

  p.mousePressed = function () {
    if (p.mouseY > p.height - 70 && p.mouseY < p.height - 10) {
      dragging = true;
      updateSlider();
    }
  };

  p.mouseDragged = function () {
    if (dragging) updateSlider();
  };

  p.mouseReleased = function () {
    dragging = false;
  };

  p.draw = function () {
    p.background(250, 250, 251);
    var denom = Math.sqrt(dk);
    var scaled = [];
    var i;
    for (i = 0; i < raw.length; i++) scaled.push(raw[i] / denom);
    var w = softmax(scaled);

    var entropy = 0;
    for (i = 0; i < w.length; i++) {
      if (w[i] > 1e-12) entropy -= w[i] * Math.log(w[i]);
    }

    var L = 56, R = p.width - 40;
    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.textSize(13);
    p.text("d_k = " + dk.toFixed(1) + "   sqrt(d_k) = " + denom.toFixed(2) + "   Entropy = " + entropy.toFixed(3) + " nats", L, 16);

    var cellW = (R - L) / tokens.length;
    var barBase = p.height - 102;
    var maxH = p.height - 210;
    var queryX = L + cellW * 3 + cellW / 2;
    var arcY = 82;

    for (i = 0; i < tokens.length; i++) {
      var cx = L + cellW * i + cellW / 2;
      if (i < 3) {
        p.noFill();
        p.stroke(36, 70, 216, Math.round(35 + w[i] * 220));
        p.strokeWeight(1 + w[i] * 7);
        var midX = (cx + queryX) / 2;
        var arch = 24 + (3 - i) * 14;
        p.bezier(queryX, arcY, midX, arcY - arch, midX, arcY - arch, cx, arcY);
      }

      p.noStroke();
      var bh = w[i] * maxH;
      p.fill(i === 1 ? p.color(255, 79, 31) : p.color(36, 70, 216));
      p.rect(cx - cellW * 0.28, barBase - bh, cellW * 0.56, bh, 3);

      p.fill(20, 24, 31);
      p.textAlign(p.CENTER, p.BOTTOM);
      p.textSize(13);
      p.text(w[i].toFixed(3), cx, barBase - bh - 6);
      p.textAlign(p.CENTER, p.TOP);
      p.text(tokens[i], cx, barBase + 8);
    }

    p.stroke(20, 24, 31);
    p.strokeWeight(1);
    p.line(L, barBase, R, barBase);

    var sy = p.height - 42;
    var sx = L + ((dk - 1) / 15) * (R - L);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(4);
    p.line(L, sy, R, sy);
    p.stroke(14, 140, 122);
    p.line(L, sy, sx, sy);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(sx, sy, 16);
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.TOP);
    p.text("d_k = 1 (sharp)", L, sy + 14);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("d_k = 16 (flat)", R, sy + 14);
  };
}
```

## The formula

For a single query token attending to $n$ keys, the weight vector is:

$$
w_j = \frac{\exp(r_j / \sqrt{d_k})}{\sum_{m=1}^{n} \exp(r_m / \sqrt{d_k})}, \qquad r_j = \mathbf{q}^{\top}\mathbf{k}_j
$$

Here $r_j$ is the raw dot product between the query vector $\mathbf{q}$ and key vector $\mathbf{k}_j$, $d_k$ is the key dimension, and $w_j$ is the resulting attention weight placed on value vector $\mathbf{v}_j$. Dividing by $\sqrt{d_k}$ acts exactly like a temperature of $T = \sqrt{d_k}$.

Notice why Vaswani et al., "Attention Is All You Need", 2017 introduced this scale: when vector entries have variance $1$, the variance of $r_j$ grows linearly with $d_k$, so dividing by $\sqrt{d_k}$ restores unit variance. In this lab we hold $r_j$ fixed so you can isolate the effect of the divisor itself.

## Worked example

Consider the four tokens "The", "dog", "chased", and "it", and fix the illustrative raw dot products for query "it" at $r = (0, 2, 1, 0)$. The token "dog" has the strongest raw match (2), "chased" is half as strong (1), and the other two are zero.

At $d_k = 1$, the divisor is $\sqrt{1} = 1$, so the scaled scores stay $(0, 2, 1, 0)$. The exponentials are $(1.000, 7.389, 2.718, 1.000)$, summing to $12.107$. The weights are $(0.083, 0.610, 0.225, 0.083)$ and the entropy is $1.049$ nats.

At $d_k = 4$, the divisor is $\sqrt{4} = 2$, so the scaled scores halve to $(0, 1, 0.5, 0)$. The exponentials are $(1.000, 2.718, 1.649, 1.000)$, summing to $6.367$. The weights spread to $(0.157, 0.427, 0.259, 0.157)$ and the entropy climbs to $1.295$ nats.

At $d_k = 16$, the divisor is $\sqrt{16} = 4$, shrinking the scaled scores to $(0, 0.5, 0.25, 0)$. The exponentials are $(1.000, 1.649, 1.284, 1.000)$, summing to $4.933$. The weights flatten to $(0.203, 0.334, 0.260, 0.203)$ and the entropy reaches $1.364$ nats, close to the 4-token uniform ceiling of $\ln 4 \approx 1.386$ nats.

## Run the experiment in Python

This block sweeps $d_k \in \{1, 4, 16\}$ and prints the exact scaled scores, weights, and entropy.

```python
import numpy as np

tokens = ["The", "dog", "chased", "it"]
raw = np.array([0.0, 2.0, 1.0, 0.0])

def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()

def entropy(w):
    return float(-(w * np.log(w)).sum())

print("uniform entropy ln(4):", round(float(np.log(len(tokens))), 3))
for dk in [1, 4, 16]:
    scaled = raw / np.sqrt(dk)
    w = softmax(scaled)
    print(
        f"d_k={dk}: scaled={np.round(scaled, 2).tolist()} "
        f"weights={np.round(w, 3).tolist()} "
        f"H={round(entropy(w), 3)}"
    )
```

## Results table to fill in

Drag the sketch slider to $d_k = 2$ and $d_k = 9$, record the observed weights and entropy, and check the monotonic trend.

| Assumed $d_k$ | Divisor $\sqrt{d_k}$ | Weights (The, dog, chased, it) | Peak weight ("dog") | Entropy (nats) |
|---|---|---|---|---|
| 1 | 1.00 | 0.083, 0.610, 0.225, 0.083 | 0.610 | 1.049 |
| 2 | Fill from sketch | Fill from sketch | Fill from sketch | Fill from sketch |
| 4 | 2.00 | 0.157, 0.427, 0.259, 0.157 | 0.427 | 1.295 |
| 9 | Fill from sketch | Fill from sketch | Fill from sketch | Fill from sketch |
| 16 | 4.00 | 0.203, 0.334, 0.260, 0.203 | 0.334 | 1.364 |

## What to observe and common mistakes

Look closely at the curve above the tokens as you sweep the slider. Even when `"dog"` stays the highest-scoring key at every single setting, its share drops sharply from more than half the row at $d_k = 1$ to barely one-third at $d_k = 16$. Meanwhile, the two zero-scoring tokens (`"The"` and `"it"`) never disappear completely; softmax assigns strictly positive weight to every unmasked position.

A common mistake is thinking the $\sqrt{d_k}$ factor exists to make attention sharper. In fact, for fixed dot products it does the exact opposite: it softens the distribution. Scaling exists because in a growing vector space, random query-key dot products grow wider in magnitude as $d_k$ increases. Dividing by $\sqrt{d_k}$ offsets that variance growth so the effective softmax input stays in a balanced range.

Another subtle trap is interpreting high attention weight as an automatic explanation of model behavior. Attention mixes value vectors whose norms and projections differ, so a token with a moderate weight and a large value vector can move the output more than a token with the peak weight. As an extension, add a fifth token with raw score `4.0` in Python and observe how quickly entropy drops when one outlier dominates.

## Where this shows up in LLMs

Real transformers run dozens of heads in parallel, and researchers inspect attention entropy to classify what each head does. Low-entropy heads act like crisp pointers (copying a previous name or syntax link), while high-entropy heads blend information across broad spans of text. Without the $\sqrt{d_k}$ scale, large head dimensions push scores into saturated regions where gradients shrink and training slows down.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "For raw scores (0, 2, 1, 0), what is the weight on 'dog' when d_k = 4?",
      "options": ["0.610", "0.334", "0.427", "0.250"],
      "answer": 2,
      "explain": "When d_k = 4, dividing by sqrt(4) = 2 produces scaled scores (0, 1, 0.5, 0), giving 'dog' weight e^1 / 6.367 ≈ 0.427."
    },
    {
      "q": "Why does dividing by sqrt(d_k) matter in a real transformer with large head dimension?",
      "options": [
        "Dot products between unit-variance vectors grow in variance with d_k, which would saturate softmax",
        "It halves the number of parameters in the projection matrices",
        "It removes the need for a causal mask",
        "It converts attention cost from quadratic to linear"
      ],
      "answer": 0,
      "explain": "Scaling restores roughly unit variance to the pre-softmax scores so gradients keep flowing during backpropagation."
    },
    {
      "q": "If you hold raw scores fixed and increase d_k from 1 to 16, how does attention entropy change?",
      "options": [
        "It stays constant",
        "It decreases toward 0",
        "It drops by a factor of 4",
        "It rises toward ln(4)"
      ],
      "answer": 3,
      "explain": "A larger divisor shrinks the gaps between scaled scores, spreading weight more evenly across the four tokens and lifting entropy from 1.049 to 1.364 nats."
    }
  ]
}
```
