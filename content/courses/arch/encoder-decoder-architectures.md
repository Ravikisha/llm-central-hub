---
title: "Encoder-decoder architectures"
summary: "An encoder reads the whole source text, and a decoder writes the target one token at a time, looking back at the encoder through cross-attention."
---

Some tasks turn one text into a different text. A translation has a source sentence in one language and a target sentence in another, and a summary is shorter than the document it describes. The output is not a continuation of the input, so the model needs a way to read the source fully and then write something new. An encoder-decoder architecture splits those two jobs into two stacks.

## The picture

Drag the orange point in the left panel and watch the three encoder states change their share of the weight in the bars on the right. Each bar is one encoder state, and the bars always add up to one.

```p5
// @title Cross-attention over three encoder states
// @height 340
// @caption Drag the orange point to move the decoder query. The bars show how the three encoder states share the weight.
function sketch(p, size) {
  var keys = [[1, 0], [0, 1], [1, 1]];
  var names = ["k1", "k2", "k3"];
  var qx = 1, qy = 1;
  var cx = 0, cy = 0, s = 80;
  function layout() {
    cx = p.width * 0.25;
    cy = p.height * 0.5;
    s = Math.min(p.width * 0.14, p.height * 0.3);
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
    layout();
  };
  p.mouseDragged = function () {
    layout();
    if (p.mouseX < p.width * 0.5) {
      qx = Math.max(-1.5, Math.min(1.5, (p.mouseX - cx) / s));
      qy = Math.max(-1.5, Math.min(1.5, -(p.mouseY - cy) / s));
    }
  };
  p.draw = function () {
    layout();
    p.background(250, 250, 251);
    // axes
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(cx - 1.6 * s, cy, cx + 1.6 * s, cy);
    p.line(cx, cy - 1.6 * s, cx, cy + 1.6 * s);
    // encoder keys
    p.noStroke();
    p.textSize(13);
    for (var i = 0; i < keys.length; i++) {
      var kx = cx + keys[i][0] * s, ky = cy - keys[i][1] * s;
      p.fill(36, 70, 216);
      p.ellipse(kx, ky, 10, 10);
      p.fill(20, 24, 31);
      p.text(names[i], kx + 8, ky - 8);
    }
    // decoder query
    p.stroke(255, 79, 31);
    p.strokeWeight(2);
    p.line(cx, cy, cx + qx * s, cy - qy * s);
    p.noStroke();
    p.fill(255, 79, 31);
    p.ellipse(cx + qx * s, cy - qy * s, 14, 14);
    p.fill(20, 24, 31);
    p.text("query q", cx + qx * s + 9, cy - qy * s + 16);
    // scores, scaled by sqrt(2), then softmax
    var raw = keys.map(function (k) { return (qx * k[0] + qy * k[1]) / Math.sqrt(2); });
    var m = Math.max.apply(null, raw);
    var e = raw.map(function (v) { return Math.exp(v - m); });
    var tot = e.reduce(function (a, b) { return a + b; }, 0);
    var w = e.map(function (v) { return v / tot; });
    // weight bars
    var bx = p.width * 0.55, maxW = p.width * 0.35;
    for (var j = 0; j < w.length; j++) {
      var by = p.height * 0.25 + j * p.height * 0.2;
      p.fill(20, 24, 31);
      p.text(names[j] + " weight " + w[j].toFixed(3), bx, by - 10);
      p.fill(20, 24, 31, 30);
      p.rect(bx, by, maxW, 14);
      p.fill(14, 140, 122);
      p.rect(bx, by, maxW * w[j], 14);
    }
    p.fill(110, 118, 129);
    p.text("Dot products q . k, divided by sqrt(2), then softmax", bx, p.height * 0.9);
  };
}
```

## The idea

The task is split into two stacks. The encoder reads the source text. It uses full attention, so every source token can look at every other source token in both directions. Its output is a set of vectors, one per source token, that already carry the context of the whole source.

The decoder writes the target text one token at a time. It has two attention steps. The first is causal self-attention over the target tokens written so far, which is the same masked attention used by a language model. The second is cross-attention. Here the decoder's query asks the encoder's outputs what they know. The queries come from the decoder, and the keys and values come from the encoder.

Each new target token is therefore produced by two questions: what has already been written, and what in the source is relevant now.

## The formula

Cross-attention uses the same formula as self-attention, with the queries and keys coming from different sides:

$$
\operatorname{CrossAttention}(Q_{\text{dec}}, K_{\text{enc}}, V_{\text{enc}}) = \operatorname{softmax}\!\left(\frac{Q_{\text{dec}} K_{\text{enc}}^{\top}}{\sqrt{d_k}}\right) V_{\text{enc}}
$$

Here $Q_{\text{dec}}$ holds one query row per decoder position. $K_{\text{enc}}$ and $V_{\text{enc}}$ hold one key row and one value row per encoder position. $d_k$ is the length of a key vector, and $K_{\text{enc}}^{\top}$ is its transpose.

## The worked example

Take one decoder query $\mathbf{q} = (1, 1)$ and three encoder states, each with a key and a value of length two:

| Encoder state | Key $\mathbf{k}$ | Value $\mathbf{v}$ |
|---|---|---|
| source 1 | (1, 0) | (1, 2) |
| source 2 | (0, 1) | (3, 0) |
| source 3 | (1, 1) | (0, 4) |

Work through the four steps:

1. **Raw scores.** Dot each key with the query. Source 1 gives $1 \cdot 1 + 1 \cdot 0 = 1$, source 2 gives $0 \cdot 1 + 1 \cdot 1 = 1$, and source 3 gives $1 + 1 = 2$.
2. **Scale.** Divide by $\sqrt{2} \approx 1.414$. The scores become $(0.707, 0.707, 1.414)$.
3. **Softmax.** The exponentials are $2.028$, $2.028$ and $4.113$, with sum $8.169$. The weights are $0.248$, $0.248$ and $0.503$, which add to one.
4. **Context vector.** Multiply each value by its weight and add. The context is $0.248 \cdot (1, 2) + 0.248 \cdot (3, 0) + 0.503 \cdot (0, 4) = (0.993, 2.510)$.

The context vector is a blend of the three values, pulled most strongly toward source 3 because it matches the query best. The decoder then uses this vector, together with its own state, to choose the next target token.

## The code

The script computes the same steps and prints each one.

```python
import numpy as np

def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()

q = np.array([1.0, 1.0])                             # one decoder query
K = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])   # three encoder keys
V = np.array([[1.0, 2.0], [3.0, 0.0], [0.0, 4.0]])   # three encoder values

raw = K @ q
print("raw scores:", raw)
scaled = raw / np.sqrt(2)
print("scaled:", scaled.round(3))
w = softmax(scaled)
print("weights:", w.round(3))
print("sum:", w.sum().round(3))
context = w @ V
print("context:", [f"{c:.3f}" for c in context])
```

It prints `raw scores: [1. 1. 2.]`, `scaled: [0.707 0.707 1.414]`, `weights: [0.248 0.248 0.503]`, `sum: 1.0` and `context: ['0.993', '2.510']`.

## When to use which

The encoder-decoder shape fits tasks where the input and output are different texts, and where the whole input should be read before any output is written. Translation and summarisation are the classic cases. The 2020 paper "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer" framed many tasks as text in, text out, using this design.

A decoder-only model is simpler, with one stack and one training objective, and it covers the same tasks by putting the source text in its prompt. Many current systems take that route. An encoder-decoder can still be the better fit when the source and target are clearly separate and the input can be encoded once and reused.

## Where this shows up in LLMs

Translation systems and many text-to-text models use the encoder-decoder shape. Cross-attention is the step where the output looks back at the input, and it is the same operation that a decoder-only model performs against its own earlier tokens. The difference lies in what the query can see: a cross-attention query sees a separate, fully encoded source.

```quiz
{
  "questions": [
    {
      "q": "Why does the decoder use a causal mask over the target tokens it has written so far?",
      "options": [
        "To shorten the source sentence",
        "So it cannot see target tokens it has not yet generated",
        "To let the encoder read the source backwards",
        "To remove the need for cross-attention"
      ],
      "answer": 1,
      "explain": "The decoder writes one token at a time, so later target tokens do not exist yet. The mask hides them during training and matches generation. Cross-attention is a separate step and is still needed."
    },
    {
      "q": "In the worked example, which encoder state gets the largest attention weight for the query (1, 1)?",
      "options": [
        "Source 1, with key (1, 0)",
        "Source 2, with key (0, 1)",
        "Source 3, with key (1, 1)",
        "All three are equal"
      ],
      "answer": 2,
      "explain": "Source 3 has the highest raw score, 2, against 1 for the other two, so it gets weight 0.503. Claiming all three are equal ignores the dot products, which differ."
    },
    {
      "q": "What is the context vector for this query, rounded to three decimals?",
      "options": [
        "(0.993, 2.510)",
        "(1.000, 2.000)",
        "(0.248, 0.248)",
        "(2.000, 2.000)"
      ],
      "answer": 0,
      "explain": "The context is the weighted sum of the values, 0.248 times (1, 2), plus 0.248 times (3, 0), plus 0.503 times (0, 4), which gives (0.993, 2.510). Averaging the values with equal weights would give a different answer."
    },
    {
      "q": "When is an encoder-decoder design a better fit than a decoder-only model?",
      "options": [
        "Always, because it has more parameters",
        "Only for classification tasks",
        "When there is no input at all",
        "When the input and output are different texts and the whole source should be read first"
      ],
      "answer": 3,
      "explain": "The encoder reads the full source before the decoder writes, which suits translation and summarisation. Decoder-only models can handle these tasks too, so the choice is a trade-off, not a rule that one is always better."
    }
  ]
}
```
