---
title: "Probability and likelihood"
summary: "Probability fixes the model and asks about data. Likelihood fixes the data and asks which model fits best. Language model training uses it."
---

You flip a coin ten times and it lands heads seven times. Is the coin probably fair, or biased toward heads? Probability and likelihood both answer questions about this, but they ask opposite things. Mixing them up is one of the most common mistakes in statistics, and training a model is built on the second one.

## Which value of p explains the data best?

Here the data is fixed: 7 heads in 10 flips. The variable is $p$, the coin's chance of landing heads. Drag across the canvas to try different values of $p$. The curve shows how well each value explains the data, scaled so the best value is 1. The teal line marks the best value.

```p5
// @title Likelihood of a coin's chance of heads
// @height 340
// @caption Data fixed at 7 heads in 10 flips. Drag to try a value of p. The curve peaks at p = 0.7, the value that best explains the data.
function sketch(p, size) {
  var q = 0.5;
  var L = 50, R = 30;
  var best = Math.pow(0.7, 7) * Math.pow(0.3, 3);
  function plotW() { return p.width - L - R; }
  function px(v) { return L + v * plotW(); }
  function py(v) { return p.height - 50 - v * (p.height - 100); }
  function rel(v) { return Math.pow(v, 7) * Math.pow(1 - v, 3) / best; }
  function pick() { q = Math.max(0.01, Math.min(0.99, (p.mouseX - L) / plotW())); }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mousePressed = pick;
  p.mouseDragged = pick;
  p.draw = function () {
    p.background(250, 250, 251);
    p.stroke(20, 24, 31, 60); p.strokeWeight(1);
    p.line(L, py(0), L + plotW(), py(0));
    p.noFill(); p.stroke(36, 70, 216); p.strokeWeight(2.5);
    p.beginShape();
    for (var i = 0; i <= 200; i++) {
      var v = i / 200;
      p.vertex(px(v), py(rel(v)));
    }
    p.endShape();
    p.stroke(14, 140, 122, 150); p.strokeWeight(1.5);
    p.line(px(0.7), py(0), px(0.7), py(1));
    var r = rel(q);
    p.stroke(255, 79, 31, 170); p.strokeWeight(1.5);
    p.line(px(q), py(0), px(q), py(r));
    p.noStroke(); p.fill(255, 79, 31); p.circle(px(q), py(r), 12);
    p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("p = " + q.toFixed(2) + ", likelihood relative to best = " + r.toFixed(2), L, 12);
    p.fill(110, 118, 129);
    p.text("Data fixed: 7 heads in 10 flips. Teal line: p = 0.7.", L, 32);
    p.textAlign(p.CENTER, p.TOP);
    p.text("0", px(0), py(0) + 8);
    p.text("0.5", px(0.5), py(0) + 8);
    p.text("1", px(1), py(0) + 8);
  };
}
```

## Probability: fix the model, count the data

Probability starts from a model and asks what data it produces. Take two fair dice. There are 36 equally likely pairs. Six of them sum to 7: (1,6), (2,5), (3,4), (4,3), (5,2), (6,1). So the probability is the favourable count divided by the total count.

You can also picture probability as area. Draw a square of area 1 for the whole sample space, and shade the part that matches your event. The shaded area is the probability.

## Likelihood: fix the data, vary the model

Likelihood reverses the question. The data is in hand, and you ask how well each parameter value explains it. For a coin with unknown $p$ and data of $h$ heads in $n$ flips, the likelihood is

$$
L(p) = p^{h}\,(1-p)^{\,n-h}
$$

Here $p$ is the parameter, $h$ is the number of heads (7), $n$ is the number of flips (10), and $n - h$ is the number of tails (3). The formula is a product: each head contributes a factor $p$ and each tail a factor $1-p$. A full binomial formula would also multiply by a count of orderings, but that count does not depend on $p$, so it never changes where the peak sits.

Likelihood is not a probability over $p$. Its values across all possible $p$ need not add up to 1. It only ranks the parameter values against each other.

## The worked example

Compute $L(p) = p^7 (1-p)^3$ for three values of $p$:

- $p = 0.5$: $L = 0.5^{7} \cdot 0.5^{3} = 0.5^{10} = 1/1024 \approx 0.000977$
- $p = 0.7$: $L = 0.7^{7} \cdot 0.3^{3} = 0.0823543 \cdot 0.027 \approx 0.002224$
- $p = 0.3$: $L = 0.3^{7} \cdot 0.7^{3} = 0.0002187 \cdot 0.343 \approx 0.000075$

So $p = 0.7$ explains the data about $0.002224 / 0.000977 \approx 2.28$ times better than a fair coin does.

Where is the peak exactly? Take the logarithm, which turns the product into a sum and keeps the peak in the same place: $\log L = 7\log p + 3\log(1-p)$. Set its derivative to zero:

$$
\frac{7}{p} - \frac{3}{1-p} = 0 \quad\Rightarrow\quad 7(1-p) = 3p \quad\Rightarrow\quad p = 0.7
$$

The best value is $7/10$, the fraction of heads observed. This is the **maximum likelihood estimate**. For a coin, the maximum likelihood estimate is always the observed fraction of heads.

To connect back to ordinary probability, multiply $L(p)$ by the number of ways 7 heads can appear in 10 flips, which is $\binom{10}{7} = 120$. At $p = 0.7$, that gives $120 \times 0.002224 \approx 0.267$, meaning a coin with $p = 0.7$ produces 7 heads in 10 flips about 26.7 percent of the time. Notice that multiplying by 120 rescales every value on the curve equally, so it never moves the peak away from $p = 0.7$.

## Try it in Python

This reproduces the three values, the ratio, and the peak found by search.

```python
import numpy as np
from math import comb

heads, flips = 7, 10

def likelihood(p):
    return p**heads * (1 - p)**(flips - heads)

print("L(0.5) =", f"{likelihood(0.5):.6f}")
print("L(0.7) =", f"{likelihood(0.7):.6f}")
print("L(0.3) =", f"{likelihood(0.3):.6f}")
print("ratio L(0.7) / L(0.5):", round(likelihood(0.7) / likelihood(0.5), 2))

# Search a fine grid for the peak
ps = np.linspace(0, 1, 1001)
best_p = ps[np.argmax(likelihood(ps))]
print("best p on the grid:", round(best_p, 3))

# Full binomial probability of 7 heads in 10 flips when p = 0.7
print("P(7 heads | p = 0.7):", round(comb(10, 7) * likelihood(0.7), 3))
```

## Where this shows up in LLMs

Training a language model means choosing its parameters so the training text becomes as likely as possible. The model assigns a probability to each next token, and the likelihood of the whole text is the product of those probabilities. Maximizing likelihood is the same as minimizing cross-entropy, the loss that the next lesson explains. Every time a model is trained, this coin-flip reasoning runs on a vastly larger scale.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which question is a likelihood question?",
      "options": ["If the coin is fair, how likely are 7 heads in 10 flips?", "What is the chance that a coin lands heads, if we know p is 0.7?", "How well does p = 0.7 explain 7 heads in 10 flips, compared with p = 0.5?", "What is the probability of rain tomorrow?"],
      "answer": 2,
      "explain": "Likelihood fixes the data and compares parameter values. The first and second options fix a parameter and ask about data, which is probability. The last option is a probability about a future event."
    },
    {
      "q": "For L(p) = p^7 (1 - p)^3, which value of p has the largest likelihood?",
      "options": ["0.3", "0.5", "0.9", "0.7"],
      "answer": 3,
      "explain": "Setting the derivative of the log likelihood to zero gives 7(1 - p) = 3p, so p = 0.7. The value 0.9 gives a much smaller likelihood, because it makes the three tails very unlikely."
    },
    {
      "q": "Two fair dice are rolled. What is the probability that the sum is 7?",
      "options": ["1/6", "1/36", "1/12", "7/12"],
      "answer": 0,
      "explain": "Six of the 36 equally likely pairs sum to 7, and 6/36 simplifies to 1/6. The value 1/36 counts only one pair, which is wrong."
    },
    {
      "q": "Why is likelihood not a probability over the values of p?",
      "options": ["It is always negative", "Its values over all possible p need not add up to 1", "It only applies to dice", "It is measured in bits"],
      "answer": 1,
      "explain": "A likelihood ranks parameter values against each other. Its values across all p are not a distribution, so they do not have to sum or integrate to 1."
    }
  ]
}
```
