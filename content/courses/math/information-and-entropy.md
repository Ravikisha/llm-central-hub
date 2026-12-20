---
title: "Information and entropy"
summary: "Surprise is the information in a message. Entropy is the average surprise, and cross-entropy is the loss a language model minimizes."
---

"The sun rose this morning" tells you almost nothing. "It snowed in July" tells you a great deal. Information theory measures that difference. The measure is the basis of the loss function used to train language models, so it is worth understanding slowly.

## How uncertain is this coin?

Drag across the canvas to set the coin's chance of heads, $p$. The curve shows **entropy**, the average surprise of one flip, in bits. Watch where it peaks and where it falls to zero.

```p5
// @title Entropy of a coin as its bias changes
// @height 340
// @caption Drag left and right to set the coin's chance of heads. The curve is the entropy in bits: highest at 0.5, zero at the ends.
function sketch(p, size) {
  var q = 0.9;
  var L = 60, R = 40;
  function plotW() { return p.width - L - R; }
  function px(v) { return L + v * plotW(); }
  function py(h) { return p.height - 60 - h * (p.height - 110); }
  function H(v) {
    if (v <= 0 || v >= 1) return 0;
    return -(v * Math.log(v) + (1 - v) * Math.log(1 - v)) / Math.LN2;
  }
  function pick() { q = Math.max(0.001, Math.min(0.999, (p.mouseX - L) / plotW())); }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mousePressed = pick;
  p.mouseDragged = pick;
  p.draw = function () {
    p.background(250, 250, 251);
    p.stroke(20, 24, 31, 60); p.strokeWeight(1);
    p.line(L, py(0), L + plotW(), py(0));
    p.line(L, py(0), L, py(1));
    p.noFill(); p.stroke(36, 70, 216); p.strokeWeight(2.5);
    p.beginShape();
    for (var i = 0; i <= 200; i++) {
      var v = i / 200;
      p.vertex(px(v), py(H(v)));
    }
    p.endShape();
    var h = H(q);
    p.stroke(255, 79, 31, 170); p.strokeWeight(1.5);
    p.line(px(q), py(0), px(q), py(h));
    p.noStroke(); p.fill(255, 79, 31); p.circle(px(q), py(h), 12);
    p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("Chance of heads p = " + q.toFixed(2), L, 12);
    p.text("Entropy H = " + h.toFixed(3) + " bits", L, 30);
    p.fill(110, 118, 129); p.textAlign(p.CENTER, p.TOP);
    p.text("0", px(0), py(0) + 8);
    p.text("0.5", px(0.5), py(0) + 8);
    p.text("1", px(1), py(0) + 8);
  };
}
```

## Surprise and entropy

Rare outcomes are more surprising than common ones. The **surprise** of an outcome $x$ that has probability $p(x)$ is

$$
s(x) = -\log_2 p(x)
$$

The logarithm is base 2, so surprise is measured in **bits**. A fair coin flip has $p = 0.5$, so its surprise is $-\log_2 0.5 = 1$ bit. An outcome with probability $1/8$ carries $3$ bits.

**Entropy** is the average surprise, weighting each outcome by how often it happens:

$$
H(p) = -\sum_{i} p_i \log_2 p_i
$$

Here $p_i$ is the probability of outcome $i$, and the sum runs over all outcomes. Entropy is highest when every outcome is equally likely and zero when one outcome is certain. A certain outcome has $\log_2 1 = 0$ surprise, and the term $0 \log 0$ is taken as 0.

## The worked example

**A fair coin.** Two outcomes, each with $p = 0.5$. $H = -(0.5 \cdot (-1) + 0.5 \cdot (-1)) = 1$ bit.

**A biased coin.** Heads with $p = 0.9$, tails with $p = 0.1$. The surprise of heads is $-\log_2 0.9 \approx 0.152$ bits, and the surprise of tails is $-\log_2 0.1 \approx 3.322$ bits. Weight each by its probability:

$$
H = 0.9 \cdot 0.152 + 0.1 \cdot 3.322 \approx 0.137 + 0.332 = 0.469 \text{ bits}
$$

The biased coin is less uncertain than the fair one, so its entropy is lower.

**A distribution over four words.** Suppose the next word is one of four, with probabilities $(0.5, 0.25, 0.125, 0.125)$.

| Word | $p$ | Surprise $-\log_2 p$ | $p \times$ surprise |
|---|---|---|---|
| A | 0.5 | 1 | 0.5 |
| B | 0.25 | 2 | 0.5 |
| C | 0.125 | 3 | 0.375 |
| D | 0.125 | 3 | 0.375 |

The entropy is $0.5 + 0.5 + 0.375 + 0.375 = 1.75$ bits. Uniform over four words would give 2 bits, so this distribution is a little more predictable.

**Cross-entropy.** Now suppose a model believes the words have probabilities $q = (0.4, 0.3, 0.2, 0.1)$, while the truth is $p = (0.5, 0.25, 0.125, 0.125)$. The **cross-entropy** scores the model's beliefs against the truth:

$$
H(p, q) = -\sum_{i} p_i \log_2 q_i
$$

Here $p_i$ is the true probability and $q_i$ is the model's probability. Under $q$, the surprises are $1.322, 1.737, 2.322$ and $3.322$ bits. Weighting by the true $p$ gives $0.661 + 0.434 + 0.290 + 0.415 \approx 1.801$ bits (the unrounded sum is 1.8007). The model is 0.051 bits worse than the truth. That gap is the **Kullback-Leibler divergence**, and it is zero only when $q = p$.

For the biased coin, the same idea: a model that says $q = 0.5$ scores $1$ bit, a model that says $q = 0.7$ scores about $0.637$ bits, and the true $q = 0.9$ scores $0.469$ bits, the lowest possible.

## Bits and nats

Information theory uses $\log_2$ so quantities are measured in **bits**. Machine learning code almost always uses the natural logarithm $\ln$ instead, because its derivative is simply $1/p$ with no extra constant factor. Those units are called **nats**. Converting between the two only multiplies by a fixed constant: $1\text{ bit} = \ln 2 \approx 0.693\text{ nats}$. For example, when a model assigns probability $0.25$ to the true next token, the surprise is $-\log_2 0.25 = 2.0$ bits, or $2.0 \times \ln 2 \approx 1.386$ nats. Because every value scales by the same positive factor, minimizing cross-entropy in nats finds the exact same model as minimizing it in bits.

## Try it in Python

This reproduces every number above.

```python
import numpy as np

def entropy(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return -np.sum(p * np.log2(p))

def cross_entropy(p, q):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    return -np.sum(p * np.log2(q))

word = [0.5, 0.25, 0.125, 0.125]
model = [0.4, 0.3, 0.2, 0.1]

print("H(fair coin):", round(entropy([0.5, 0.5]), 3))
print("H(0.9 coin):", round(entropy([0.9, 0.1]), 3))
print("H(word distribution):", round(entropy(word), 3))
print("H(uniform over 4):", round(entropy([0.25] * 4), 3))
print("cross-entropy of model:", round(cross_entropy(word, model), 3))
print("gap (KL divergence):", round(cross_entropy(word, model) - entropy(word), 3))
print("cross-entropy, q = 0.5 on the 0.9 coin:", round(cross_entropy([0.9, 0.1], [0.5, 0.5]), 3))
print("cross-entropy, q = 0.7 on the 0.9 coin:", round(cross_entropy([0.9, 0.1], [0.7, 0.3]), 3))

# Loss for one next token the model gave probability 0.25, in nats (natural log)
print("loss in nats for p = 0.25:", round(-np.log(0.25), 3))
```

## Where this shows up in LLMs

A language model outputs a probability for every token in its vocabulary. When the true next token is known, the training loss is the cross-entropy between the one-hot truth and the model's distribution, which reduces to $-\log p(\text{correct token})$. If the model gives the correct token probability 0.25, the loss is $-\ln 0.25 \approx 1.386$ nats. Training pushes this number down, and so it teaches the model to predict the next token well.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Compared with a fair coin, a coin that lands heads 90% of the time has:",
      "options": ["Higher entropy", "The same entropy", "Lower entropy", "An entropy of exactly 0.9 bits"],
      "answer": 2,
      "explain": "The biased coin is more predictable, so its average surprise is lower: 0.469 bits against 1 bit. The value 0.9 is the probability of heads, not the entropy."
    },
    {
      "q": "What is the entropy, in bits, of the distribution (0.5, 0.25, 0.125, 0.125)?",
      "options": ["1.75", "2.00", "1.50", "1.25"],
      "answer": 0,
      "explain": "The weighted surprises are 0.5, 0.5, 0.375 and 0.375, which sum to 1.75. The value 2.00 is the entropy of a uniform distribution over four outcomes, not this one."
    },
    {
      "q": "The true distribution is (0.5, 0.25, 0.125, 0.125). A model predicts (0.25, 0.25, 0.25, 0.25). What is the cross-entropy in bits?",
      "options": ["1.75", "0.25", "2.00", "1.00"],
      "answer": 2,
      "explain": "Each model probability is 0.25, so each surprise is 2 bits. The weights sum to 1, so the cross-entropy is exactly 2.00. The true entropy of 1.75 is the lower bound, and this model does not reach it."
    },
    {
      "q": "A model gives the correct next token probability 0.25. What is that token's loss in nats?",
      "options": ["2.0", "0.75", "0.25", "1.386"],
      "answer": 3,
      "explain": "Loss is minus the natural log of the correct probability, which is about 1.386. The value 2.0 is the same loss measured in bits, and bits and nats differ by a constant factor."
    }
  ]
}
```
