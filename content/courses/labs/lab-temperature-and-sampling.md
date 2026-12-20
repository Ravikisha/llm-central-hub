---
title: "Lab: temperature and sampling"
summary: "Measure how temperature and top-p reshaping change next-token probabilities, entropy, and sampling variety."
---

A language model does not pick its next word directly. It outputs one raw score (a logit) for every token in the vocabulary, then turns those scores into probabilities. Changing the sampling temperature alters how flat or sharp that distribution becomes.

## Hypothesis

Lowering temperature below 1 should push probability mass onto the highest-scoring token and shrink both the entropy and the number of tokens inside a fixed top-p nucleus. Raising temperature above 1 should spread mass toward lower-scoring tokens and raise entropy toward the uniform ceiling.

## Interactive experiment

Drag the horizontal slider bar at the bottom of the sketch to sweep temperature $T$ from 0.2 to 2.5. Watch the four bars reorder their heights, watch the dashed top-p cutoff line ($p = 0.85$) highlight the kept nucleus in blue, and watch the entropy readout climb as the distribution flattens.

```p5
// @title Temperature and top-p nucleus
// @height 360
// @caption Drag the slider at the bottom to change temperature T from 0.2 to 2.5.
function sketch(p, size) {
  var temp = 1.0;
  var topP = 0.85;
  var dragging = false;
  var tokens = ["river", "lake", "pond", "cloud"];
  var logits = [2.0, 1.0, 0.0, -1.0];

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function softmax(arr, t) {
    var scaled = [];
    var m = -1e9;
    var i;
    for (i = 0; i < arr.length; i++) {
      var v = arr[i] / t;
      scaled.push(v);
      if (v > m) m = v;
    }
    var exps = [];
    var sum = 0;
    for (i = 0; i < scaled.length; i++) {
      var e = Math.exp(scaled[i] - m);
      exps.push(e);
      sum += e;
    }
    var probs = [];
    for (i = 0; i < exps.length; i++) {
      probs.push(exps[i] / sum);
    }
    return probs;
  }

  function updateSlider() {
    var L = 56, R = p.width - 40;
    var ratio = p.constrain((p.mouseX - L) / (R - L), 0, 1);
    temp = 0.2 + ratio * 2.3;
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
    var probs = softmax(logits, temp);
    var entropy = 0;
    var cum = 0;
    var kept = 0;
    var i;
    for (i = 0; i < probs.length; i++) {
      if (probs[i] > 1e-12) entropy -= probs[i] * Math.log(probs[i]);
      if (cum < topP) kept++;
      cum += probs[i];
    }

    var L = 56, R = p.width - 40, T = 44, B = p.height - 96;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) {
      var gy = B - (g / 4) * (B - T);
      p.line(L, gy, R, gy);
      p.noStroke();
      p.fill(110, 118, 129);
      p.textSize(13);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text((g * 0.25).toFixed(2), L - 8, gy);
      p.stroke(20, 24, 31, 30);
    }

    p.stroke(20, 24, 31);
    p.line(L, B, R, B);

    var slot = (R - L) / tokens.length;
    var barW = slot * 0.52;
    for (i = 0; i < tokens.length; i++) {
      var cx = L + slot * i + slot / 2;
      var bh = probs[i] * (B - T);
      p.noStroke();
      p.fill(i < kept ? p.color(36, 70, 216) : p.color(110, 118, 129));
      p.rect(cx - barW / 2, B - bh, barW, bh, 3);
      p.fill(20, 24, 31);
      p.textAlign(p.CENTER, p.BOTTOM);
      p.textSize(13);
      p.text(probs[i].toFixed(3), cx, B - bh - 6);
      p.textAlign(p.CENTER, p.TOP);
      p.text(tokens[i], cx, B + 8);
    }

    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.textSize(13);
    p.text("Temperature T = " + temp.toFixed(2) + "   Entropy H = " + entropy.toFixed(3) + " nats   Top-p (0.85) keeps " + kept, L, 16);

    var sy = p.height - 42;
    var sx = L + ((temp - 0.2) / 2.3) * (R - L);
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
    p.text("0.2 (sharp)", L, sy + 14);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("2.5 (flat)", R, sy + 14);
  };
}
```

## The formula

Temperature scales every logit $z_i$ before softmax turns the vector into probabilities $p_i$:

$$
p_i = \frac{e^{z_i / T}}{\sum_{j=1}^{V} e^{z_j / T}}, \qquad H(p) = -\sum_{i=1}^{V} p_i \ln p_i
$$

Here $z_i$ is the raw logit for token $i$, $T > 0$ is the temperature, $V$ is the vocabulary size, and $H(p)$ is the Shannon entropy in nats. Entropy reaches $0$ when one token has probability $1$ and reaches $\ln V$ when all tokens tie. For $V = 4$, that ceiling is $\ln 4 \approx 1.386$ nats.

Nucleus sampling (top-$p$) sorts the tokens by probability and keeps the smallest prefix whose cumulative mass meets or exceeds a threshold such as $0.85$. All other tokens get masked out before drawing a sample.

## Worked example

Use four illustrative next tokens with logits $z = (2.0, 1.0, 0.0, -1.0)$ for "river", "lake", "pond", and "cloud", and a top-$p$ threshold of $0.85$.

At $T = 1.0$, the exponentials are $e^2 = 7.389$, $e^1 = 2.718$, $e^0 = 1.000$, and $e^{-1} = 0.368$. Their sum is $11.475$. Dividing each entry by $11.475$ yields probabilities $(0.644, 0.237, 0.087, 0.032)$. The entropy is $H = 0.948$ nats. Adding from the left, "river" gives $0.644$ and "river + lake" gives $0.881 \ge 0.85$, so top-$p$ keeps two tokens.

At $T = 0.5$, each logit doubles to $(4, 2, 0, -2)$. The exponentials become $(54.598, 7.389, 1.000, 0.135)$, summing to $63.123$. Probabilities sharpen to $(0.865, 0.117, 0.016, 0.002)$, entropy drops to $0.455$ nats, and "river" alone crosses $0.85$, leaving one token in the nucleus.

At $T = 2.0$, each logit halves to $(1.0, 0.5, 0.0, -0.5)$. The exponentials become $(2.718, 1.649, 1.000, 0.607)$, summing to $5.974$. Probabilities flatten to $(0.455, 0.276, 0.167, 0.102)$, entropy climbs to $1.245$ nats, and three tokens are needed to reach $0.898 \ge 0.85$.

## Run the experiment in Python

This script runs the same three temperatures and checks the entropy and top-$p$ nucleus size. It also draws 2,000 seeded samples at each temperature so you can compare empirical variety with theory.

```python
import numpy as np

tokens = ["river", "lake", "pond", "cloud"]
logits = np.array([2.0, 1.0, 0.0, -1.0])
top_p = 0.85
rng = np.random.default_rng(0)

def softmax(z, temp):
    s = z / temp
    s = s - s.max()
    e = np.exp(s)
    return e / e.sum()

def entropy(p):
    return float(-(p * np.log(p)).sum())

def nucleus_count(p, threshold):
    cum = 0.0
    for i, prob in enumerate(np.sort(p)[::-1], start=1):
        cum += prob
        if cum >= threshold:
            return i
    return len(p)

print("max entropy ln(4):", round(float(np.log(len(tokens))), 3))
for temp in [0.5, 1.0, 2.0]:
    p = softmax(logits, temp)
    draws = rng.choice(tokens, size=2000, p=p)
    unique_seen = len(set(draws))
    print(
        f"T={temp}: probs={np.round(p, 3).tolist()} "
        f"H={round(entropy(p), 3)} "
        f"nucleus={nucleus_count(p, top_p)} "
        f"unique_in_2000={unique_seen}"
    )
```

## Results table to fill in

Use the interactive slider to measure the extra rows, then verify them by adding $T = 0.2$ and $T = 2.5$ to the Python loop.

| Temperature $T$ | Probabilities (river, lake, pond, cloud) | Entropy $H$ (nats) | Tokens kept at top-$p = 0.85$ | Matches hypothesis? |
|---|---|---|---|---|
| 0.2 | Fill from sketch | Fill from sketch | Fill from sketch | Fill in |
| 0.5 | 0.865, 0.117, 0.016, 0.002 | 0.455 | 1 | Yes |
| 1.0 | 0.644, 0.237, 0.087, 0.032 | 0.948 | 2 | Yes |
| 2.0 | 0.455, 0.276, 0.167, 0.102 | 1.245 | 3 | Yes |
| 2.5 | Fill from sketch | Fill from sketch | Fill from sketch | Fill in |

## What to observe and common mistakes

Compare your measured rows against two limits. First, as $T$ drops toward $0.2$, watch how quickly `"lake"`, `"pond"`, and `"cloud"` vanish from the bar chart even though their raw logits did not change. When a model sounds repetitive or stiff, its decoding temperature is often pushed into this sharp regime where the top candidate crowds out every alternative.

Second, notice what temperature cannot fix. Dividing logits by any positive $T$ leaves their relative order intact, so if a model ranks an incorrect token first, lowering temperature only makes it pick that mistake more reliably. Likewise, setting a very low `top_p` threshold alongside a high temperature trims the long tail back out, meaning the two controls interact. In the Python script, observe `unique_in_2000`: even when a token keeps a small nonzero probability at low temperature, finite sample batches may skip it altogether.

As an extension, change the logits in Python to `[2.0, 1.9, 1.8, -1.0]` and rerun the sweep. You will see why a tight cluster of near-ties responds differently to `top_p` than a distribution dominated by one clear leader.

## Where this shows up in LLMs

Every autoregressive decoding API exposes temperature and top-$p$ because greedy decoding ($T \to 0$) repeats itself on open-ended prose, while high temperature invents off-topic words. Code generation and factual extraction usually pair a low temperature with a tighter nucleus, whereas brainstorming tasks benefit from values nearer 1.0. Understanding how logits convert into entropy helps you debug degenerate loops and overly random outputs without guessing.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why does top-p = 0.85 keep only one token at T = 0.5?",
      "options": [
        "Temperature drops the vocabulary size to 1",
        "The top token 'river' already has probability 0.865, which exceeds 0.85",
        "Softmax sets the other logits to zero when T < 1",
        "Entropy becomes negative below T = 1"
      ],
      "answer": 1,
      "explain": "At T = 0.5, 'river' reaches 0.865 on its own, so the smallest prefix summing to at least 0.85 has length 1. The remaining tokens still have positive probability before masking."
    },
    {
      "q": "What happens to the entropy of a 4-token distribution as temperature grows very large?",
      "options": [
        "It grows without bound",
        "It drops toward 0",
        "It approaches ln(4), about 1.386 nats",
        "It oscillates between 0 and 1"
      ],
      "answer": 2,
      "explain": "Large T shrinks all scaled logits toward zero, making every probability approach 1/4. The entropy of a uniform 4-way distribution is ln(4) ≈ 1.386 nats."
    },
    {
      "q": "If you double every temperature value from T = 1.0 to T = 2.0, what happens to the rank order of tokens?",
      "options": [
        "It reverses",
        "It depends on the vocabulary size",
        "The middle tokens swap places",
        "It stays identical because dividing by a positive T is monotonic"
      ],
      "answer": 3,
      "explain": "Dividing logits by any positive number preserves strict order, and exp is strictly increasing. Temperature changes gaps between probabilities, not who is ranked first."
    }
  ]
}
```
