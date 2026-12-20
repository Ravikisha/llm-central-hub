---
title: "Efficient Estimation of Word Representations (Word2Vec)"
summary: "Mikolov et al. (2013) introduced CBOW and Skip-gram to learn dense word vectors fast by predicting words from local context windows."
---

Mikolov, Chen, Corrado and Dean, "Efficient Estimation of Word Representations in Vector Space" (2013). Earlier neural language models learned useful word vectors, yet training them on large text corpora was slow because of hidden layers and wide vocabulary projections. This paper stripped the model down to a single linear projection so word vectors could be trained cheaply on huge amounts of text.

## The problem

Representing each word as a one-hot vector treats every pair of words as equally unrelated. The dot product between "cat" and "dog" is zero, just like the dot product between "cat" and "table". Dense vectors fix this by placing words in a shared continuous space where nearby words have similar contexts.

Before this paper, neural models such as feedforward and recurrent language models learned dense embeddings as a side effect of predicting the next word. Most of the training compute went into nonlinear hidden layers. That bottleneck limited how much text a team could train on.

## The contribution

The authors proposed two shallow log-linear architectures, commonly grouped under the name Word2Vec:

- **Continuous Bag-of-Words (CBOW)** predicts a target word from the average of its surrounding context words.
- **Skip-gram** does the reverse: it takes one center word and predicts each surrounding context word within a window.

Removing the hidden nonlinearity cut the training cost dramatically. The paper also evaluated the learned vectors directly on syntactic and semantic analogy tasks, testing whether vector offsets captured consistent relationships such as gender or verb tense.

## The method

Slide a small window across a sentence. Pick a center word and treat the neighbours on either side as context. Drag left and right in the sketch below to move the center word across the sentence and watch which words become inputs and which become targets. Click the canvas or press the space bar to switch between Skip-gram and CBOW.

```p5
// @title Sliding context window for Word2Vec
// @height 300
// @caption Drag left and right to move the center word. Click or press space to toggle Skip-gram and CBOW.
function sketch(p, size) {
  var words = ["the", "quick", "cat", "sat", "on", "a", "warm", "mat"];
  var center = 3;
  var mode = 0; // 0 = Skip-gram, 1 = CBOW
  var radius = 2;
  function inside() { return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height; }
  function updateCenter(mx) {
    var pad = 28;
    var step = (p.width - 2 * pad) / words.length;
    var idx = Math.floor((mx - pad) / step);
    center = Math.max(0, Math.min(words.length - 1, idx));
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () {
    if (!inside()) return;
    if (p.mouseY < 58) {
      mode = 1 - mode;
    } else {
      updateCenter(p.mouseX);
    }
  };
  p.mouseDragged = function () {
    if (inside()) updateCenter(p.mouseX);
  };
  p.keyPressed = function () {
    if (!inside()) return;
    if (p.key === " ") { mode = 1 - mode; return false; }
    if (p.keyCode === p.LEFT_ARROW) { center = Math.max(0, center - 1); return false; }
    if (p.keyCode === p.RIGHT_ARROW) { center = Math.min(words.length - 1, center + 1); return false; }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var pad = 28;
    var boxW = (p.width - 2 * pad) / words.length;
    var cy = 152;
    var boxH = 44;

    p.textSize(13);
    p.noStroke();
    p.fill(36, 70, 216);
    p.textAlign(p.LEFT, p.TOP);
    var label = mode === 0
      ? "Mode: Skip-gram (center predicts context)"
      : "Mode: CBOW (context predicts center)";
    p.text(label, pad, 18);
    p.fill(110, 118, 129);
    p.text("Click this header or press space to switch", pad, 38);

    // Draw prediction arrows
    p.strokeWeight(2);
    for (var i = 0; i < words.length; i++) {
      var dist = Math.abs(i - center);
      if (dist >= 1 && dist <= radius) {
        var x1 = pad + (center + 0.5) * boxW;
        var x2 = pad + (i + 0.5) * boxW;
        p.stroke(mode === 0 ? 255 : 14, mode === 0 ? 79 : 140, mode === 0 ? 31 : 122);
        var arcY = cy - 28 - dist * 16;
        p.noFill();
        p.bezier(x1, cy - boxH / 2, x1, arcY, x2, arcY, x2, cy - boxH / 2);
      }
    }

    // Draw word boxes
    for (var j = 0; j < words.length; j++) {
      var bx = pad + j * boxW + 4;
      var bw = boxW - 8;
      var d = Math.abs(j - center);
      var isCenter = j === center;
      var isCtx = d >= 1 && d <= radius;

      p.strokeWeight(isCenter || isCtx ? 2 : 1);
      if (isCenter) {
        p.fill(36, 70, 216);
        p.stroke(36, 70, 216);
      } else if (isCtx) {
        p.fill(250, 250, 251);
        p.stroke(14, 140, 122);
      } else {
        p.fill(250, 250, 251);
        p.stroke(20, 24, 31, 30);
      }
      p.rect(bx, cy - boxH / 2, bw, boxH, 6);

      p.noStroke();
      p.textAlign(p.CENTER, p.CENTER);
      if (isCenter) p.fill(250, 250, 251);
      else if (isCtx) p.fill(20, 24, 31);
      else p.fill(110, 118, 129);
      p.text(words[j], bx + bw / 2, cy);
    }

    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    var inText = mode === 0
      ? "Input: '" + words[center] + "'"
      : "Inputs: surrounding context words (window radius 2)";
    var outText = mode === 0
      ? "Targets: each neighbour inside the teal border"
      : "Target: '" + words[center] + "'";
    p.text(inText, pad, 218);
    p.text(outText, pad, 240);
    p.fill(110, 118, 129);
    p.text("Pairs in this window: " + (Math.min(words.length - 1, center + radius) - Math.max(0, center - radius)), pad, 266);
  };
}
```

In Skip-gram, each word $w$ has two learned vectors: a center vector $\mathbf{u}_w$ and a context vector $\mathbf{v}_w$. Given center word $c$, the probability of observing context word $o$ is the softmax over dot products across the vocabulary $W$:

$$
P(o \mid c) = \frac{\exp(\mathbf{v}_o^\top \mathbf{u}_c)}{\sum_{w=1}^{W} \exp(\mathbf{v}_w^\top \mathbf{u}_c)}
$$

Here $\mathbf{u}_c$ is the embedding of the center word, $\mathbf{v}_w$ is the context vector of candidate word $w$, and $W$ is the vocabulary size. Training minimizes the negative log-likelihood $-\log P(o \mid c)$ over all center-context pairs in the corpus.

Because the denominator sums over every word in the vocabulary, plain softmax becomes expensive when $W$ is large. In this 2013 paper, the authors used hierarchical softmax over a binary tree to make each step logarithmic in $W$. (A follow-up paper by the same authors later that year introduced negative sampling and subsampling of frequent words.)

## The worked example

Use an illustrative four-word vocabulary `["the", "cat", "sat", "mat"]` with two-dimensional embeddings. Set center matrix $U$ and context matrix $V$ by hand:

| Word | Center $\mathbf{u}_w$ | Context $\mathbf{v}_w$ |
|---|---|---|
| the | (0.2, 0.1) | (0.1, 0.3) |
| cat | (1.0, 0.5) | (0.2, 0.4) |
| sat | (0.4, 0.9) | (0.8, 0.6) |
| mat | (0.3, 0.2) | (0.5, 0.1) |

Take the training pair center = `"cat"` and target context = `"sat"`.

1. **Dot-product scores.** Multiply each context vector by $\mathbf{u}_{\text{cat}} = (1.0, 0.5)$. The scores are `0.25` for `"the"`, `0.4` for `"cat"`, `1.1` for `"sat"`, and `0.55` for `"mat"`.
2. **Softmax probabilities.** Exponentiate and divide by the sum. The probabilities are `0.171`, `0.199`, `0.4`, and `0.231` (summing to 1.0 before rounding). So $P(\text{sat} \mid \text{cat}) = 0.4$.
3. **Cross-entropy loss.** $-\ln(0.4) \approx 0.917$.
4. **Gradient for $\mathbf{u}_{\text{cat}}$.** Subtract the one-hot target vector $y = (0, 0, 1, 0)$ from the probabilities, then take the weighted sum of context vectors: $\nabla_{\mathbf{u}_{\text{cat}}} L = \sum_w (p_w - y_w) \mathbf{v}_w = (-0.308, -0.206)$.
5. **One gradient step.** With learning rate `0.5`, $\mathbf{u}_{\text{cat}}$ moves to $(1.154, 0.603)$. The new probability $P(\text{sat} \mid \text{cat})$ rises from `0.4` to `0.428`, and the loss drops from `0.917` to `0.85`.

The Python block also checks a hand-crafted analogy offset. With illustrative vectors `man = (1, 0)`, `woman = (1, 1)`, `king = (3, 0.2)`, `queen = (3, 1.2)`, and `apple = (0.2, 2.5)`, the offset query `king - man + woman` equals `(3.0, 1.2)`. Its cosine similarity with `queen` is `1.0`, while its cosine similarity with `apple` is `0.444`.

## Try it in Python

This reproduces every score, probability, gradient update and analogy check above.

```python
import numpy as np

vocab = ["the", "cat", "sat", "mat"]
idx = {w: i for i, w in enumerate(vocab)}

U = np.array([
    [0.2, 0.1],
    [1.0, 0.5],
    [0.4, 0.9],
    [0.3, 0.2],
], dtype=float)

V = np.array([
    [0.1, 0.3],
    [0.2, 0.4],
    [0.8, 0.6],
    [0.5, 0.1],
], dtype=float)

def softmax(z):
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)

c_i, t_i = idx["cat"], idx["sat"]
scores = V @ U[c_i]
probs = softmax(scores)
loss = -np.log(probs[t_i])

print("vocab:", vocab)
print("scores (V @ u_cat):", np.round(scores, 3))
print("probs:", np.round(probs, 3))
print("sum probs:", round(float(probs.sum()), 3))
print("P(sat | cat):", round(float(probs[t_i]), 3))
print("initial loss:", round(float(loss), 3))

y = np.zeros(len(vocab))
y[t_i] = 1.0
grad_u = (probs - y) @ V
print("grad_u:", np.round(grad_u, 3))

lr = 0.5
u_new = U[c_i] - lr * grad_u
probs_new = softmax(V @ u_new)
loss_new = -np.log(probs_new[t_i])
print("u_cat updated:", np.round(u_new, 3))
print("new P(sat | cat):", round(float(probs_new[t_i]), 3))
print("new loss:", round(float(loss_new), 3))

vecs = {
    "man": np.array([1.0, 0.0]),
    "woman": np.array([1.0, 1.0]),
    "king": np.array([3.0, 0.2]),
    "queen": np.array([3.0, 1.2]),
    "apple": np.array([0.2, 2.5]),
}
query = vecs["king"] - vecs["man"] + vecs["woman"]
print("analogy query (king - man + woman):", np.round(query, 3))
for w in ["queen", "apple"]:
    cos = float(np.dot(query, vecs[w]) / (np.linalg.norm(query) * np.linalg.norm(vecs[w])))
    print(f"cos(query, {w}):", round(cos, 3))
```

## What to reproduce

You can train a faithful small Word2Vec model on a single CPU in minutes:

1. **Prepare a small corpus.** Take a clean collection of plain-text sentences, lowercase them, and keep words above a minimum frequency threshold.
2. **Generate pairs.** Slide a window of radius 2 across each sentence and emit `(center, context)` pairs for Skip-gram.
3. **Train with SGD.** Update both $U$ and $V$ for several epochs, starting with plain softmax if your vocabulary stays under a few thousand words.
4. **Inspect nearest neighbours.** Print top cosine-similar words for a handful of nouns and verbs, and test simple offset analogies after excluding the three input words from the search.

## Where the paper stops

Word2Vec assigns exactly one static vector to each word type. The word "bank" gets the same vector in "river bank" and "savings bank", because context is discarded after training finishes. It also relies on a fixed word vocabulary, so unseen words or rare spellings get no embedding unless replaced by an unknown token.

Finally, this paper uses local word windows only and ignores word order inside CBOW. Even Skip-gram only measures pairwise co-occurrence within a short radius, without modelling long-range grammar or document-level meaning.

### Where this shows up in LLMs

Static embeddings gave way to contextual embeddings from transformers, where every token vector changes based on the entire prompt. Still, modern LLMs begin with an embedding lookup matrix $E$ that maps token IDs into vectors, and the output unembedding layer computes dot products and softmax over the vocabulary in the exact same way as Skip-gram.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "How do CBOW and Skip-gram differ in what they predict?",
      "options": [
        "CBOW predicts the center word from surrounding words; Skip-gram predicts surrounding words from the center word",
        "CBOW uses a deep RNN; Skip-gram uses a convolutional layer",
        "CBOW predicts only punctuation; Skip-gram predicts only nouns",
        "Both take two full sentences and classify whether they match"
      ],
      "answer": 0,
      "explain": "CBOW aggregates context vectors to predict the middle word, while Skip-gram uses one center vector to predict each context word inside the window."
    },
    {
      "q": "In the worked example, why did the updated center vector u_cat increase P(sat | cat) from 0.4 to 0.428?",
      "options": [
        "The softmax denominator was set to 1",
        "The context word 'mat' was removed from the vocabulary",
        "One gradient step moved u_cat in the direction that increased its dot product with v_sat relative to the average context vector",
        "The learning rate doubled the norm of V"
      ],
      "answer": 2,
      "explain": "The gradient is the probability-weighted average of context vectors minus v_sat. Subtracting it pulls u_cat closer to v_sat and pushes it away from the competing context vectors."
    },
    {
      "q": "What is the main limitation of static Word2Vec embeddings compared with transformer representations?",
      "options": [
        "They cannot be compared with cosine similarity",
        "Each word receives one fixed vector regardless of the sentence it appears in",
        "They require a GPU cluster to train on small corpora",
        "They only support binary vocabularies"
      ],
      "answer": 1,
      "explain": "A word with multiple meanings, such as 'bank', has only one entry in the learned matrix, so context at inference time cannot shift its representation."
    }
  ]
}
```
