---
title: "Decoding: greedy, beam and sampling"
summary: "A language model gives a probability for every next word. Decoding is the rule that picks the words, and it changes the text as much as the model does."
---

A language model does not output a word. It outputs a probability for every word in its vocabulary, and something has to turn those probabilities into text. That something is the **decoding** rule. The same model, with two different decoding rules, can write a precise answer or a rambling one. This lesson covers the main rules and the knobs that control them.

## Drag the temperature

Drag left and right. Dragging left sharpens the distribution over five next words, and dragging right flattens it. The orange bars are the words that **top-p** sampling would keep at a threshold of 0.9. Watch how the set of orange bars changes as the distribution moves.

```p5
// @title Temperature reshapes the next-word distribution
// @height 360
// @caption Drag left for a low temperature and right for a high one. Orange bars are the words kept by top-p 0.9. Their number changes as the shape changes.
function sketch(p, size) {
  var words = ["the", "a", "cat", "dog", "zebra"];
  var base = [0.40, 0.25, 0.15, 0.12, 0.08];
  var T = 1.0;
  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
  function temper() {
    var q = [], s = 0;
    for (var i = 0; i < 5; i++) { q[i] = Math.pow(base[i], 1 / T); s += q[i]; }
    for (var j = 0; j < 5; j++) q[j] = q[j] / s;
    return q;
  }
  function keptByTopP(q) {
    var idx = [0, 1, 2, 3, 4].sort(function (a, b) { return q[b] - q[a]; });
    var c = 0, kept = {};
    for (var k = 0; k < 5; k++) {
      kept[idx[k]] = true;
      c += q[idx[k]];
      if (c >= 0.9) break;
    }
    return kept;
  }
  function update() { T = clamp(0.2 + 1.8 * p.mouseX / p.width, 0.2, 2.0); }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mousePressed = function () { update(); };
  p.mouseDragged = function () { update(); };
  p.draw = function () {
    p.background(250, 250, 251);
    var q = temper();
    var kept = keptByTopP(q);
    var base_y = p.height - 60, sc = p.height - 150;
    var margin = 50;
    var slot = (p.width - 2 * margin) / 5;
    p.stroke(20, 24, 31, 60); p.strokeWeight(1);
    p.line(margin, base_y, p.width - margin, base_y);
    p.noStroke();
    var mass = 0, entropy = 0;
    for (var i = 0; i < 5; i++) {
      var x = margin + i * slot + 14, h = q[i] * sc;
      if (kept[i]) p.fill(255, 79, 31, 230); else p.fill(110, 118, 129, 180);
      p.rect(x, base_y - h, slot - 28, h);
      if (kept[i]) mass += q[i];
      entropy -= q[i] * Math.log(q[i]) / Math.LN2;
      p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.CENTER, p.TOP);
      p.text(words[i], x + (slot - 28) / 2, base_y + 8);
      p.text(q[i].toFixed(3), x + (slot - 28) / 2, base_y - h - 18);
    }
    p.fill(20, 24, 31); p.textAlign(p.LEFT, p.TOP); p.textSize(13);
    p.text("Temperature T = " + T.toFixed(2), 12, 10);
    p.text("Entropy = " + entropy.toFixed(3) + " bits", 12, 28);
    p.text("Top-p 0.9 keeps " + Object.keys(kept).length + " words, mass " + mass.toFixed(3), 12, 46);
    p.fill(110, 118, 129);
    p.text("Left = low temperature (sharp). Right = high temperature (flat).", 12, p.height - 24);
  };
}
```

## Greedy and beam search

The simplest rule is **greedy decoding**: at each step, pick the single most probable next word and append it. It is fast and repeatable, but it looks only one step ahead. A locally good choice can lead to a poor sequence.

**Beam search** keeps several candidate sequences, called beams, at once. At each step it extends every beam, scores the results by their total probability, and keeps only the best few. The number of beams is the beam width. Consider a tiny tree. The first word is $A$ with probability 0.6 or $B$ with probability 0.4. After $A$, the words $C$ and $D$ each have probability 0.5. After $B$, the word $E$ has probability 0.9 and $F$ has 0.1.

Greedy picks $A$ (0.6), then $C$ (0.5), for a sequence probability of $0.6 \times 0.5 = 0.3$. Beam search with width 2 also considers $BE$, which is $0.4 \times 0.9 = 0.36$. That is the best complete sequence in the tree, and greedy never sees it, because $B$ looked like the weaker first word. For open-ended chat, beam search often produces safe, repetitive text, so chat systems usually sample instead.

## Sampling with temperature

**Sampling** draws the next word at random, weighted by the probabilities. Before drawing, a **temperature** $T$ reshapes the distribution. Each probability $p_i$ becomes

$$
q_i = \frac{p_i^{1/T}}{\sum_j p_j^{1/T}}
$$

Here $p_i$ is the model's original probability for word $i$, $T$ is the temperature, and the sum in the denominator runs over all words so that the new $q_i$ add to 1. At $T = 1$ nothing changes. Below 1 the distribution sharpens toward the most likely word, and above 1 it flattens toward uniform.

## The worked example

Take the five-word distribution $p = (0.40, 0.25, 0.15, 0.12, 0.08)$ for "the", "a", "cat", "dog" and "zebra".

1. **Temperature 0.5.** Each exponent becomes $1/0.5 = 2$, so each probability is squared before renormalising. The result is $(0.602, 0.235, 0.085, 0.054, 0.024)$. The word "the" now has 0.602 of the mass, up from 0.40.
2. **Temperature 1.5.** The exponent is $1/1.5 \approx 0.667$, which flattens the distribution. The result is $(0.329, 0.240, 0.171, 0.147, 0.112)$.
3. **Entropy.** At $T = 1$ the distribution has 2.098 bits of entropy. At $T = 0.5$ it has 1.591 bits, and at $T = 1.5$ it has 2.219 bits.
4. **Top-k.** Keeping the two most likely words, "the" and "a", leaves 0.40 and 0.25. Renormalised, these are $0.40 / 0.65 \approx 0.615$ and $0.25 / 0.65 \approx 0.385$.
5. **Top-p (nucleus) sampling with $p = 0.9$.** Sort the words by probability and add them up until the total reaches 0.9. At $T = 1$, the running totals are 0.40, 0.65, 0.80 and 0.92, so the kept set is "the", "a", "cat" and "dog". At $T = 0.5$ the totals are 0.602, 0.837 and 0.922, so the kept set shrinks to three words. At $T = 1.5$ the totals are 0.329, 0.569, 0.740 and 0.888. That is still below 0.9, so "zebra" is also kept.

Top-k fixes the number of words, while top-p fixes their total probability. The same threshold keeps a different number of words depending on the shape of the distribution, which is the point of top-p.

## Try it in Python

This reproduces every number above.

```python
import numpy as np

words = ["the", "a", "cat", "dog", "zebra"]
p = np.array([0.40, 0.25, 0.15, 0.12, 0.08])

def temper(p, T):
    q = p ** (1.0 / T)
    return q / q.sum()

def entropy_bits(q):
    return -np.sum(q * np.log2(q))

def top_p_set(q, threshold=0.9):
    order = np.argsort(-q)
    running = np.cumsum(q[order])
    k = int(np.searchsorted(running, threshold)) + 1
    return [words[i] for i in order[:k]], round(float(running[k - 1]), 3)

for T in [1.0, 0.5, 1.5]:
    q = temper(p, T)
    print("T =", T, "probs:", np.round(q, 3), "entropy:", round(entropy_bits(q), 3))

print("top-p 0.9 at T=1.0:", top_p_set(temper(p, 1.0)))
print("top-p 0.9 at T=0.5:", top_p_set(temper(p, 0.5)))
print("top-p 0.9 at T=1.5:", top_p_set(temper(p, 1.5)))

top2 = np.argsort(-p)[:2]
print("top-k 2 renormalised:", np.round(p[top2] / p[top2].sum(), 3))

# Greedy versus beam search on the tree from the text
paths = {"AC": 0.6 * 0.5, "AD": 0.6 * 0.5, "BE": 0.4 * 0.9, "BF": 0.4 * 0.1}
print("greedy path AC probability:", round(paths["AC"], 3))
best = max(paths, key=paths.get)
print("best complete path:", best, round(paths[best], 3))
```

## Where this shows up in LLMs

Most LLM APIs expose temperature and top-p as request parameters, and the same model can produce very different text under different settings. Low temperature favours predictable answers, which suits code and factual questions. Higher temperature gives more variety, at the cost of more errors. Beam search has a long history in machine translation, and modern systems mix these rules, for example by sampling from the top-p set after temperature scaling.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the tree example, what do greedy decoding and beam search with width 2 return?",
      "options": ["Both return BE with probability 0.36", "Greedy returns BE and beam search returns AC", "Greedy returns AC with probability 0.3, and beam search finds BE with 0.36", "Both return AC with probability 0.3"],
      "answer": 2,
      "explain": "Greedy takes the more probable first word A and then C, reaching 0.3. The beam keeps BE, which reaches 0.36, the best complete sequence. Greedy never considers BE because B looked weaker at the first step."
    },
    {
      "q": "What is the probability of the word 'the' after temperature 0.5 is applied to the distribution (0.40, 0.25, 0.15, 0.12, 0.08)?",
      "options": ["0.602, because a temperature below 1 sharpens the distribution", "0.329, because a low temperature flattens the distribution", "0.400, because temperature does not change probabilities", "0.500, because the distribution becomes uniform"],
      "answer": 0,
      "explain": "Dividing the exponent by a temperature under 1 makes large probabilities larger relative to small ones, so 'the' rises to 0.602. The value 0.329 is the result at temperature 1.5, where the distribution is flatter."
    },
    {
      "q": "Using top-p 0.9 at temperature 1.5, which words are kept?",
      "options": ["'the' and 'a' only", "'the', 'a' and 'cat'", "'the', 'a', 'cat' and 'dog'", "All five words"],
      "answer": 3,
      "explain": "The running totals at temperature 1.5 are 0.329, 0.569, 0.740 and 0.888. The total is still below 0.9 after four words, so the fifth word, 'zebra', must be kept too. Stopping at four would be the tempting mistake."
    },
    {
      "q": "Which statement about top-p sampling is correct?",
      "options": ["It keeps a fixed number of words no matter the distribution", "It keeps the smallest set of most likely words whose probabilities sum to at least p", "It always keeps exactly p words", "It keeps every word whose probability is at least p"],
      "answer": 1,
      "explain": "Top-p keeps the smallest prefix of the sorted list whose total probability reaches p, so the count changes with the shape of the distribution. Fixing a count is top-k, which is a different rule."
    }
  ]
}
```
