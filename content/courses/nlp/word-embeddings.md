---
title: "Word embeddings"
summary: "A word becomes a short list of numbers chosen so that words used in similar contexts get similar lists. Cosine similarity measures how close two lists point."
---

A model cannot do arithmetic on the word "cat". It needs numbers, and the numbers need to carry meaning, so that "cat" and "dog" are treated as related and "cat" and "car" are not. An **embedding** is a vector, a list of numbers, assigned to each word so that the geometry of the vectors reflects the meaning of the words.

Drag the words below. Each word is an arrow from the origin. The readout tells you how closely each word points in the same direction as "cat".

```p5
// @title Drag words, read the cosine
// @height 360
// @caption Drag any word. The readout compares each arrow with the amber arrow for "cat". Pointing the same way gives values near 1.
function sketch(p, size) {
  var words = [
    { w: "cat", x: 0.9, y: 0.6 },
    { w: "dog", x: 0.7, y: 0.9 },
    { w: "car", x: -0.2, y: 0.9 },
    { w: "fuel", x: -0.8, y: -0.4 }
  ];
  var dragIdx = -1;
  function sc() { return Math.min(p.width, p.height) * 0.38; }
  function sx(v) { return p.width / 2 + v * sc(); }
  function sy(v) { return p.height / 2 - v * sc(); }
  function cos(a, b) {
    var d = a.x * b.x + a.y * b.y;
    var na = Math.hypot(a.x, a.y), nb = Math.hypot(b.x, b.y);
    if (na === 0 || nb === 0) return 0;
    return d / (na * nb);
  }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mousePressed = function () {
    dragIdx = -1;
    var best = 26;
    for (var i = 0; i < words.length; i++) {
      var d = Math.hypot(p.mouseX - sx(words[i].x), p.mouseY - sy(words[i].y));
      if (d < best) { best = d; dragIdx = i; }
    }
  };
  p.mouseDragged = function () {
    if (dragIdx >= 0) {
      words[dragIdx].x = (p.mouseX - p.width / 2) / sc();
      words[dragIdx].y = (p.height / 2 - p.mouseY) / sc();
    }
  };
  p.mouseReleased = function () { dragIdx = -1; };
  p.draw = function () {
    p.background(250, 250, 251);
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(0, p.height / 2, p.width, p.height / 2);
    p.line(p.width / 2, 0, p.width / 2, p.height);
    var ref = words[0];
    for (var i = 0; i < words.length; i++) {
      var w = words[i], isRef = i === 0;
      var r = isRef ? 255 : 36, g = isRef ? 79 : 70, b = isRef ? 31 : 216;
      p.stroke(r, g, b); p.strokeWeight(isRef ? 3 : 2);
      p.line(p.width / 2, p.height / 2, sx(w.x), sy(w.y));
      p.noStroke(); p.fill(r, g, b);
      p.circle(sx(w.x), sy(w.y), 12);
      p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.CENTER);
      p.text(w.w, sx(w.x) + 10, sy(w.y));
    }
    p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("Cosine with cat", 14, 12);
    var y = 32;
    for (var j = 1; j < words.length; j++) {
      p.text(words[j].w + ": " + cos(ref, words[j]).toFixed(3), 14, y);
      y += 18;
    }
  };
}
```

## Why one-hot vectors fail

The simplest encoding gives each word its own slot. With a vocabulary of three words, "cat" becomes `[1, 0, 0]`, "dog" becomes `[0, 1, 0]` and "car" becomes `[0, 0, 1]`. These are called **one-hot** vectors: one entry is 1 and the rest are 0.

One-hot vectors are easy to build and impossible to use for meaning. Every pair of different words is exactly as far apart as every other pair. "Cat" is no closer to "dog" than to "car". A vocabulary of 50,000 words needs 50,000 slots per word, and almost all of them are zero.

A **dense** embedding fixes both problems. Each word gets a short list of real numbers, often a few hundred long in modern models, and the numbers are learned rather than typed in. Similar words end up with similar lists.

## The idea behind learning embeddings

The key observation is from linguistics: words used in similar contexts tend to have similar meanings. "The cat sleeps" and "the dog sleeps" share a context, so their meanings probably overlap.

One way to capture this is a **co-occurrence table**. Count how often each word appears near each other word. Take three sentences: "cat eats fish", "dog eats fish", "car needs fuel". If the context is the whole sentence, "cat" co-occurs with "eats" and "fish", "dog" co-occurs with "eats" and "fish", and "car" co-occurs with "needs" and "fuel". The rows for "cat" and "dog" are identical, so their vectors are identical, and their cosine similarity is 1. The row for "car" shares nothing with them, so its cosine is 0.

Real corpora are far larger, and raw counts are noisy, so modern methods learn the vectors directly. **Word2vec**, in its skip-gram form, does this in plain terms. For each word in the text, it tries to predict the words nearby. It starts with random vectors. Each time it guesses a neighbour wrongly, it nudges the vectors so the guess improves. After many passes, words that appear in similar places have been pushed toward similar vectors. Nobody labels the meanings. The text supplies the signal.

## The worked example

Give three words 3-number vectors:

- cat = (0.9, 0.8, 0.1)
- dog = (0.8, 0.9, 0.2)
- car = (0.1, 0.2, 0.9)

The **cosine similarity** between two vectors compares their directions, ignoring their lengths:

$$
\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert}
$$

The numerator $\mathbf{a}\cdot\mathbf{b}$ is the dot product, which multiplies matching entries and adds them up. The denominator is the product of the two lengths, where the length $\lVert\mathbf{a}\rVert$ is the square root of the sum of the squared entries of $\mathbf{a}$.

For cat and dog:

- Dot product: 0.9 × 0.8 + 0.8 × 0.9 + 0.1 × 0.2 = 0.72 + 0.72 + 0.02 = 1.46.
- Length of cat: √(0.81 + 0.64 + 0.01) = √1.46 ≈ 1.2083.
- Length of dog: √(0.64 + 0.81 + 0.04) = √1.49 ≈ 1.2207.
- Cosine: 1.46 ÷ (1.2083 × 1.2207) ≈ 1.46 ÷ 1.4749 ≈ 0.990.

For cat and car:

- Dot product: 0.9 × 0.1 + 0.8 × 0.2 + 0.1 × 0.9 = 0.09 + 0.16 + 0.09 = 0.34.
- Length of car: √(0.01 + 0.04 + 0.81) = √0.86 ≈ 0.9274.
- Cosine: 0.34 ÷ (1.2083 × 0.9274) ≈ 0.34 ÷ 1.1205 ≈ 0.303.

So cat is close to dog (0.99) and far from car (0.30). The one-hot encoding gives 0 for every pair, so the dense vectors carry information that the one-hot ones cannot.

## Try it

The calculation in Python, plus the co-occurrence table from the three sentences above.

```python
import numpy as np

vec = {
    "cat": np.array([0.9, 0.8, 0.1]),
    "dog": np.array([0.8, 0.9, 0.2]),
    "car": np.array([0.1, 0.2, 0.9]),
}

def cosine(a, b):
    return (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))

print("cat . dog =", round(vec["cat"] @ vec["dog"], 3))
print("cos(cat, dog) =", round(cosine(vec["cat"], vec["dog"]), 3))
print("cos(cat, car) =", round(cosine(vec["cat"], vec["car"]), 3))

# One-hot vectors: every pair of different words has cosine 0.
onehot = {"cat": np.array([1, 0, 0]), "dog": np.array([0, 1, 0])}
print("one-hot cos(cat, dog) =", round(cosine(onehot["cat"], onehot["dog"]), 3))

# Co-occurrence counts from: "cat eats fish", "dog eats fish", "car needs fuel"
columns = ["eats", "fish", "needs", "fuel"]
counts = {
    "cat": [1, 1, 0, 0],
    "dog": [1, 1, 0, 0],
    "car": [0, 0, 1, 1],
}
print("cos(cat, dog) from counts =", round(cosine(np.array(counts["cat"]), np.array(counts["dog"])), 3))
print("cos(cat, car) from counts =", round(cosine(np.array(counts["cat"]), np.array(counts["car"])), 3))
```

## Where this shows up in LLMs

A transformer's first layer looks up an embedding vector for every token ID, so every later calculation starts from these vectors. The embedding table is one of the largest parts of a model, and the vectors it learns are reused as the starting point for the model's understanding of text.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why is a one-hot vector a poor representation of word meaning?",
      "options": [
        "It uses too few numbers to be stored",
        "Every pair of different words is equally far apart, so it encodes no similarity",
        "It cannot be multiplied by a matrix",
        "It only works for nouns"
      ],
      "answer": 1,
      "explain": "Two different one-hot vectors always have a dot product of zero, so cat is no closer to dog than to car. Dense embeddings can place related words close together."
    },
    {
      "q": "Using the vectors cat = (0.9, 0.8, 0.1) and dog = (0.8, 0.9, 0.2), what is the dot product?",
      "options": ["1.46", "0.34", "1.00", "2.17"],
      "answer": 0,
      "explain": "0.9 × 0.8 = 0.72, 0.8 × 0.9 = 0.72 and 0.1 × 0.2 = 0.02. The sum is 1.46. The cosine is then 1.46 divided by the two lengths, which is about 0.99."
    },
    {
      "q": "Two words always appear in identical contexts. What does the skip-gram idea predict about their embeddings?",
      "options": [
        "They end up with cosine similarity near -1",
        "They are pushed toward similar vectors, so their cosine similarity is high",
        "They must be identical strings",
        "Their vectors stay random forever"
      ],
      "answer": 1,
      "explain": "Skip-gram adjusts vectors so that a word predicts its neighbours. Words with the same neighbours receive similar updates, so their vectors converge in direction."
    },
    {
      "q": "Cosine similarity between two vectors is 0. What does that mean?",
      "options": [
        "The vectors are identical",
        "The vectors point in opposite directions",
        "The vectors are perpendicular, so they share no direction",
        "One vector is empty"
      ],
      "answer": 2,
      "explain": "A cosine of 0 means an angle of 90 degrees. Opposite directions give -1 and identical directions give 1."
    }
  ]
}
```
