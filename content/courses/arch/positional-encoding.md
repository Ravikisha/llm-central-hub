---
title: "Positional encoding"
summary: "Attention ignores where a token sits, so each token vector gets a position signal built from waves of different speeds before the first layer."
---

Attention scores depend on which vectors are compared, not on where they sit in the sequence. Shuffle the tokens and the same vectors produce the same scores, only in a different order. "The dog bit the man" and "the man bit the dog" would look identical to bare attention, even though they mean different things. The fix is to add information about position to each token vector before attention sees it.

Hover over the grid to pick a position, and drag across the top to pick a dimension. Each column is one wave, and each row is one position. The fast waves on the left change from row to row, while the slow waves on the right barely move. The curve at the bottom shows the chosen column.

```p5
// @title Sinusoidal encoding grid
// @height 380
// @caption Hover to pick a position and drag across the grid to pick a dimension. Fast waves on the left change row by row; slow ones on the right barely move.
function sketch(p, size) {
  var N = 48, D = 16;
  var pos = 0, dim = 0;
  var top = 24;
  function val(t, i) {
    var f = 1 / Math.pow(10000, (2 * Math.floor(i / 2)) / D);
    return i % 2 === 0 ? Math.sin(t * f) : Math.cos(t * f);
  }
  function mix(a, b, k) { return a + (b - a) * k; }
  function colour(v) {
    var c0 = [36, 70, 216], c1 = [250, 250, 251], c2 = [255, 79, 31];
    var a = v < 0 ? c0 : c1, b = v < 0 ? c1 : c2;
    var k = v < 0 ? v + 1 : v;
    return [mix(a[0], b[0], k), mix(a[1], b[1], k), mix(a[2], b[2], k)];
  }
  function heatH() { return p.height * 0.58; }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseMoved = function () {
    var cellH = (heatH() - top) / N;
    pos = Math.max(0, Math.min(N - 1, Math.floor((p.mouseY - top) / cellH)));
  };
  p.mouseDragged = function () {
    var cellW = (p.width - 60) / D;
    dim = Math.max(0, Math.min(D - 1, Math.floor((p.mouseX - 50) / cellW)));
    return false;
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var cellW = (p.width - 60) / D, cellH = (heatH() - top) / N;
    p.noStroke();
    for (var t = 0; t < N; t++) {
      for (var i = 0; i < D; i++) {
        var c = colour(val(t, i));
        p.fill(c[0], c[1], c[2]);
        p.rect(50 + i * cellW, top + t * cellH, cellW, cellH);
      }
    }
    p.noFill();
    p.stroke(255, 79, 31); p.strokeWeight(2);
    p.rect(50 + dim * cellW, top, cellW, N * cellH);
    p.stroke(20, 24, 31); p.strokeWeight(1.5);
    p.rect(50, top + pos * cellH, D * cellW, cellH);
    p.noStroke(); p.fill(110, 118, 129); p.textSize(13);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("pos " + pos, 4, top + pos * cellH + cellH / 2);
    p.textAlign(p.LEFT, p.TOP);
    p.text("dimension " + dim, 50, heatH() + 2);
    var y0 = heatH() + 30, y1 = p.height - 20, x0 = 50, x1 = p.width - 20;
    var mid = (y0 + y1) / 2, amp = (y1 - y0) / 2.4;
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(x0, mid, x1, mid);
    p.noFill(); p.stroke(36, 70, 216); p.strokeWeight(2);
    p.beginShape();
    for (var k = 0; k < N; k++) {
      p.vertex(x0 + k * (x1 - x0) / (N - 1), mid - val(k, dim) * amp);
    }
    p.endShape();
    var v = val(pos, dim);
    p.noStroke(); p.fill(255, 79, 31);
    p.circle(x0 + pos * (x1 - x0) / (N - 1), mid - v * amp, 9);
    p.fill(20, 24, 31); p.textSize(13);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("PE(" + pos + ", " + dim + ") = " + v.toFixed(2), x1, y0 - 22);
  };
}
```

## Why order disappears

Self-attention is a set operation. Each token's output is a weighted sum of value vectors, where the weights come from comparing its query with every key. If you permute the inputs, the outputs are permuted in the same way, and nothing in the computation says which token came first. A bag of word vectors makes this concrete: adding the vectors for "dog", "bit" and "man" gives the same total in any order.

The model needs a second signal that differs from one position to the next. The standard choice is to add a position vector to each token embedding. The sum is the input to the first layer.

## Sinusoidal encodings

The original transformer built the position vector from sine and cosine waves. The formula is

$$
PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right), \qquad
PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)
$$

$pos$ is the position index, starting at 0. $d$ is the model width. The index $i$ runs over pairs of dimensions, so each pair $(2i, 2i+1)$ is one wave. The divisor grows with $i$, so the first pair changes quickly with position and the last pairs change slowly. That is the pattern in the picture above.

One property of this design is that for any fixed offset $k$, the encoding of $pos + k$ is a linear function of the encoding of $pos$. That makes relative distances easy to read from the values, though the model still has to learn to use them.

## The worked example

Take $d = 4$, so there are two waves. Pair $i = 0$ has divisor $10000^0 = 1$. Pair $i = 1$ has divisor $10000^{2/4} = 100$.

- Position 0: sine and cosine of 0 for the first pair give $0, 1$. For the second pair, $0, 1$. Vector: $[0, 1, 0, 1]$.
- Position 1: $\sin 1 = 0.841$, $\cos 1 = 0.540$, $\sin 0.01 = 0.010$, $\cos 0.01 = 1.000$. Vector: $[0.841, 0.540, 0.010, 1.000]$.
- Position 2: $\sin 2 = 0.909$, $\cos 2 = -0.416$, $\sin 0.02 = 0.020$, $\cos 0.02 = 1.000$. Vector: $[0.909, -0.416, 0.020, 1.000]$.

Now take a token embedding $[0.5, -0.2, 0.3, 0.1]$ at position 1. Add the position vector element by element:

$[0.5 + 0.841, \; -0.2 + 0.540, \; 0.3 + 0.010, \; 0.1 + 1.000] = [1.341, 0.340, 0.310, 1.100]$

That sum, not the raw embedding, is what enters the first attention layer. The first pair (the fast wave) swings from 0 to 0.909 between positions 0 and 2, while the second pair (the slow wave) barely changes: its sine rises only from 0 to 0.020 and its cosine stays at 1.000.

The code below reproduces the table and the sum, and it prints the order-blindness example.

```python
import numpy as np

def sinusoidal_encoding(n_positions, d):
    pos = np.arange(n_positions)[:, None]
    i = np.arange(0, d, 2)[None, :]
    angle = pos / (10000 ** (i / d))
    pe = np.zeros((n_positions, d))
    pe[:, 0::2] = np.sin(angle)
    pe[:, 1::2] = np.cos(angle)
    return pe

pe = sinusoidal_encoding(4, 4)
print(pe.round(3))

embedding = np.array([0.5, -0.2, 0.3, 0.1])     # one token's vector
print("token at position 1:", (embedding + pe[1]).round(3))

# Order blindness: a sum of word vectors ignores their order.
dog, bit, man = np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0])
print("dog bit man:", (dog + bit + man).round(3))
print("man bit dog:", (man + bit + dog).round(3))
```

## Learned and rotary alternatives

Learned positional embeddings treat position like a vocabulary. The model keeps one trainable vector per position, up to a maximum length, and learns the values during training. This is flexible, but it has no vectors for positions beyond the longest length seen in training.

Rotary position embeddings (RoPE) do not add a vector at all. They rotate each query and key by an angle that depends on its position. The dot product of a rotated query and a rotated key then depends on how far apart the two tokens are, so relative position enters the attention scores directly.

## Where this shows up in LLMs

Modern language models use several of these schemes. Rotary embeddings are common in recent decoder-only models, because they handle relative distances without a fixed table. The core idea is the same in every case: attention needs a signal that tells it where each token is.

```quiz
{
  "questions": [
    {
      "q": "Why does self-attention need a position signal?",
      "options": [
        "Because attention cannot process more than two tokens",
        "Because attention scores depend on the token vectors, not on where they sit",
        "Because the softmax stores the order of the tokens",
        "Because position makes training faster"
      ],
      "answer": 1,
      "explain": "Scores come from comparing vectors, so permuting the tokens permutes the outputs and order is invisible. Position has to be added to the vectors."
    },
    {
      "q": "A token at position 1 has embedding [0.5, -0.2, 0.3, 0.1]. What is its first value after the sinusoidal encoding is added?",
      "options": [
        "1.341",
        "0.341",
        "0.841",
        "0.500"
      ],
      "answer": 0,
      "explain": "Add the first encoding value, sin(1) = 0.841, to the first embedding value, 0.5, to get 1.341. The tempting 0.841 forgets the embedding, and 0.341 is not produced by any single step."
    },
    {
      "q": "Which statement describes learned positional embeddings?",
      "options": [
        "They have no trainable parameters",
        "They rotate queries and keys by a position-dependent angle",
        "They cannot be added to token vectors",
        "They need one trained vector per position, up to a maximum length"
      ],
      "answer": 3,
      "explain": "A learned table holds one trained vector per position, so it cannot cover positions beyond the length seen in training. Rotating queries and keys describes rotary embeddings instead."
    },
    {
      "q": "Why does the first wave (dimension pair 0) change the most between neighbouring positions?",
      "options": [
        "Its values are always larger than the others",
        "It uses cosine instead of sine",
        "Its frequency is the largest, so its angle grows fastest with position",
        "It is divided by the model width"
      ],
      "answer": 2,
      "explain": "For pair 0 the divisor is 10000 to the power 0, which is 1, so the angle equals the position itself. The later pairs have much larger divisors and change slowly."
    }
  ]
}
```
