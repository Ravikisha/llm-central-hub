---
title: "Word2Vec and skip-gram"
summary: "Word2Vec learns word vectors by predicting the words near each word in raw text. Skip-gram does this from a centre word, and negative sampling makes training affordable."
---

The previous lesson said that embeddings should place similar words close together, but it did not say where the numbers come from. Nobody can type out a meaning for each of 50,000 words. Word2Vec solves this by learning the vectors from plain text, using only the question "which words appear near this one?"

Drag the orange point, the centre word "cat". The blue points are candidate context words. The two closest to the centre are marked as nearest, and the readout updates as you move.

```p5
// @title Drag the centre word, watch its neighbours change
// @height 360
// @caption Drag the orange "cat" point. The two candidates with the highest cosine are marked nearest. The vectors are illustrative, not learned.
function sketch(p, size) {
  var centre = { w: "cat", x: 0.8, y: 0.4 };
  var cands = [
    { w: "chased", x: 0.6, y: 0.7 },
    { w: "mouse", x: 0.1, y: 0.9 },
    { w: "fish", x: -0.7, y: 0.4 },
    { w: "car", x: -0.8, y: -0.6 },
    { w: "fuel", x: -0.2, y: -0.9 }
  ];
  var dragging = false;
  function sc() { return Math.min(p.width, p.height) * 0.38; }
  function sx(v) { return p.width / 2 + v * sc(); }
  function sy(v) { return p.height / 2 - v * sc(); }
  function cos(a, b) {
    var na = Math.hypot(a.x, a.y), nb = Math.hypot(b.x, b.y);
    if (na === 0 || nb === 0) return 0;
    return (a.x * b.x + a.y * b.y) / (na * nb);
  }
  function ranked() {
    return cands.map(function (c) { return { w: c.w, c: cos(centre, c) }; })
      .sort(function (a, b) { return b.c - a.c; });
  }
  function clamp(v) { return Math.max(-1, Math.min(1, v)); }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mousePressed = function () {
    dragging = Math.hypot(p.mouseX - sx(centre.x), p.mouseY - sy(centre.y)) < 26;
  };
  p.mouseDragged = function () {
    if (dragging) {
      centre.x = clamp((p.mouseX - p.width / 2) / sc());
      centre.y = clamp((p.height / 2 - p.mouseY) / sc());
    }
  };
  p.mouseReleased = function () { dragging = false; };
  p.draw = function () {
    p.background(250, 250, 251);
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(0, p.height / 2, p.width, p.height / 2);
    p.line(p.width / 2, 0, p.width / 2, p.height);
    var order = ranked();
    var near = {};
    near[order[0].w] = true; near[order[1].w] = true;
    for (var i = 0; i < cands.length; i++) {
      var c = cands[i], isNear = near[c.w];
      var r = isNear ? 36 : 110, g = isNear ? 70 : 118, b = isNear ? 216 : 129;
      p.stroke(r, g, b); p.strokeWeight(isNear ? 3 : 1.5);
      p.line(p.width / 2, p.height / 2, sx(c.x), sy(c.y));
      p.noStroke(); p.fill(r, g, b);
      p.circle(sx(c.x), sy(c.y), isNear ? 14 : 10);
      p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.CENTER);
      p.text(c.w, sx(c.x) + 10, sy(c.y));
    }
    p.stroke(255, 79, 31); p.strokeWeight(3);
    p.line(p.width / 2, p.height / 2, sx(centre.x), sy(centre.y));
    p.noStroke(); p.fill(255, 79, 31);
    p.circle(sx(centre.x), sy(centre.y), 16);
    p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.CENTER);
    p.text(centre.w, sx(centre.x) + 10, sy(centre.y));
    p.textAlign(p.LEFT, p.TOP);
    p.text("Nearest to " + centre.w + " (illustrative)", 14, 12);
    for (var j = 0; j < 3; j++) {
      p.text(order[j].w + "  cosine " + order[j].c.toFixed(2), 14, 32 + j * 18);
    }
  };
}
```

## Words in similar places

The idea comes from linguistics: a word's meaning is tied to the company it keeps. "The cat sleeps" and "the dog sleeps" share their surroundings, so the two words probably mean similar things. This is the **distributional idea**. Its promise is that you can learn about meaning from text alone, with no dictionary.

Word2Vec turns that idea into a training task. It does not ask what a word means. It asks what words appear near it. If two words are good at predicting the same neighbours, their vectors should end up pointing in similar directions.

## Skip-gram: predict the context from the centre

Skip-gram is one of the two Word2Vec variants, introduced in the 2013 paper "Efficient Estimation of Word Representations in Vector Space". Take a sentence and slide a window across it. The word in the middle of the window is the **centre word**. The other words inside the window are its **context words**. Skip-gram asks the model to predict each context word from the centre word.

The **window size** sets how far to look. A window of 1 uses only the immediate left and right neighbours. A larger window, often around 5, captures broader topics but mixes in looser relationships. Every pair of centre and context word becomes one training example.

Each word has two vectors. The **centre vector** $v_c$ is used when the word is the centre. The **output vector** $u_o$ is used when the word is a context word being predicted. Keeping them separate makes the training maths simpler.

## The softmax, and why it is expensive

The natural way to score a prediction is the **softmax**. It turns the score of every word in the vocabulary into a probability:

$$
P(o \mid c) = \frac{\exp(u_o^\top v_c)}{\sum_{w \in V} \exp(u_w^\top v_c)}
$$

Here $P(o \mid c)$ is the probability that word $o$ appears near centre word $c$. The numerator scores the true context word $o$. The sum in the denominator runs over every word $w$ in the vocabulary $V$. A vocabulary of 100,000 words means computing 100,000 dot products for every single training pair, and then updating many of them. This is far too slow for large corpora.

## Negative sampling

**Negative sampling** avoids the full sum. It turns the problem into a yes or no question. Given a centre word and a candidate, is this pair a real neighbour? For each real pair, draw $k$ random words that are not neighbours. These are the **negatives**. The model learns to score real pairs high and sampled pairs low.

The loss for one real pair and its $k$ negatives is:

$$
L = -\log \sigma(v_c \cdot u_o) - \sum_{i=1}^{k} \log \sigma(-v_c \cdot u_{n_i})
$$

Here $\sigma(x) = 1 / (1 + e^{-x})$ is the sigmoid, which squashes any number into a value between 0 and 1. $u_o$ is the true context word's output vector, and $u_{n_i}$ is the output vector of the $i$-th sampled negative. The first term is small when the true pair scores high. Each negative term is small when its score is low. Only $k + 1$ dot products are needed per pair, which is why the method is practical.

## The worked example

Take a six-word corpus: "the cat chased the small mouse". With window size 1, each token pairs with its immediate neighbours, which gives ten pairs:

| Centre word | Context words |
|---|---|
| the (position 1) | cat |
| cat | the, chased |
| chased | cat, the |
| the (position 4) | chased, small |
| small | the, mouse |
| mouse | small |

Now one update, with hand-set 2-dimensional vectors. The centre word is "cat" with $v_c = (0.2, 0.4)$. The true context word is "chased" with $u_o = (0.3, 0.1)$. One sampled negative is "mouse", which is not a neighbour of "cat" within window 1, with $u_n = (-0.3, 0.5)$. The learning rate is 0.5.

The scores are the dot products. For the true pair, $0.2 \times 0.3 + 0.4 \times 0.1 = 0.10$. For the negative, $0.2 \times (-0.3) + 0.4 \times 0.5 = 0.14$.

The loss is $-\log \sigma(0.10) - \log \sigma(-0.14) = 0.644 + 0.766 = 1.41$.

The gradient with respect to $v_c$ is $(\sigma(0.10) - 1) \, u_o + \sigma(0.14) \, u_n$. The sigmoid values are 0.525 and 0.535, so the gradient is $(-0.475)(0.3, 0.1) + (0.535)(-0.3, 0.5) = (-0.303, 0.220)$.

One step moves the vector against the gradient: $v_c \leftarrow v_c - 0.5 \times (-0.303, 0.220) = (0.3515, 0.290)$.

Check the effect. The score for the true pair rises from 0.10 to 0.134, and the score for the negative falls from 0.14 to 0.04. The loss drops from 1.41 to 1.341. The script below does the same calculation. For clarity it updates only the centre vector. Real training updates the output vectors too.

## Try it

```python
import numpy as np

corpus = "the cat chased the small mouse".split()
window = 1

# Build (centre, context) training pairs with window size 1.
pairs = []
for i, centre in enumerate(corpus):
    for j in range(max(0, i - window), min(len(corpus), i + window + 1)):
        if j != i:
            pairs.append((centre, corpus[j]))
print("number of pairs:", len(pairs))
print("pairs:", pairs)

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

# Illustrative 2-d vectors, set by hand rather than learned.
v_cat = np.array([0.2, 0.4])      # centre vector for "cat"
u_chased = np.array([0.3, 0.1])   # output vector for the true context "chased"
u_mouse = np.array([-0.3, 0.5])   # output vector for the sampled negative "mouse"
lr = 0.5

s_pos = v_cat @ u_chased
s_neg = v_cat @ u_mouse
loss = -np.log(sigmoid(s_pos)) - np.log(sigmoid(-s_neg))
print("score positive =", round(s_pos, 3), " score negative =", round(s_neg, 3))
print("loss =", round(loss, 3))

# Gradient of the loss with respect to the centre vector.
grad_v = (sigmoid(s_pos) - 1) * u_chased + sigmoid(s_neg) * u_mouse
print("gradient =", np.round(grad_v, 3))

# One gradient-descent step on the centre vector.
v_new = v_cat - lr * grad_v
print("new v_cat =", np.round(v_new, 4))

s_pos_new = v_new @ u_chased
s_neg_new = v_new @ u_mouse
loss_new = -np.log(sigmoid(s_pos_new)) - np.log(sigmoid(-s_neg_new))
print("after step: score positive =", round(s_pos_new, 3), " score negative =", round(s_neg_new, 3))
print("loss after step =", round(loss_new, 3))
```

## Where this shows up in LLMs

Modern language models are trained on the same signal: predict the words around a position from the text. A GPT-style model predicts the next token rather than a neighbour, but the training objective is still prediction from context. Word2Vec's embeddings were static, one vector per word, whereas transformer embeddings are recomputed in context.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In skip-gram with window size 1, which pair is a training example for the centre word \"chased\" in \"the cat chased the small mouse\"?",
      "options": [
        "chased and mouse",
        "chased and small",
        "chased and cat",
        "chased and the (position 1)"
      ],
      "answer": 2,
      "explain": "With window size 1, the context words are only the immediate neighbours of chased, which are cat and the. Mouse and small are outside the window, so pairing chased with them is wrong."
    },
    {
      "q": "Why does negative sampling replace the full softmax?",
      "options": [
        "It makes every word the same distance from every other word",
        "It avoids summing over the whole vocabulary, so each pair needs only k + 1 dot products",
        "It removes the need for a centre vector",
        "It stops the model from learning any output vectors"
      ],
      "answer": 1,
      "explain": "The softmax denominator sums over every word in the vocabulary. Negative sampling only scores the true pair and k sampled negatives, which is far cheaper. The other options describe things that do not happen."
    },
    {
      "q": "In the worked example, the score for the true pair rises from 0.10 to 0.134 after one step. What caused this?",
      "options": [
        "The learning rate was set to zero",
        "The sampled negative was removed from the loss",
        "The window size was increased to 2",
        "The centre vector moved in the direction of the true context's output vector"
      ],
      "answer": 3,
      "explain": "The update subtracts the learning rate times the gradient. The gradient contains a term along the true context's output vector, so the centre vector moves toward it and the dot product increases. The score for the negative fell at the same time."
    },
    {
      "q": "Two words always appear in exactly the same neighbourhoods in a corpus. What should skip-gram tend to produce for them?",
      "options": [
        "Vectors that point in similar directions, because the same contexts push them the same way",
        "Vectors with cosine similarity near -1",
        "Vectors that are identical in every dimension, always, with no training at all",
        "Vectors that are one-hot"
      ],
      "answer": 0,
      "explain": "Words in the same contexts receive similar training signals, so their vectors move toward similar directions. They need not be exactly identical, and training is still needed to get there. One-hot vectors are never produced by skip-gram."
    }
  ]
}
```
