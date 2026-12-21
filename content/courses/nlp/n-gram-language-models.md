---
title: "N-gram language models"
summary: "Count how often each word follows another in a corpus, divide by the totals, and you have a language model. It works until it meets a pair it has never seen."
---

A language model answers one question: given the words so far, what comes next? Before neural networks, the standard answer was to count. Read a large amount of text, record which words follow which, and turn the counts into probabilities. That is an **n-gram language model**, where an n-gram is a run of n consecutive tokens.

The simplest version uses pairs of words, called **bigrams**. Click a row in the table below. The row is the word before, and the bars show how likely each next word is, estimated from the counts.

```p5
// @title Bigram count table
// @height 400
// @caption Click a row (the word before). The bars give the probability of each next word: the count divided by the row total.
function sketch(p, size) {
  var rows = ["<s>", "the", "cat", "dog", "sat", "ran"];
  var cols = ["the", "cat", "dog", "sat", "ran", "</s>"];
  var counts = [
    [3, 0, 0, 0, 0, 0],
    [0, 2, 1, 0, 0, 0],
    [0, 0, 0, 1, 1, 0],
    [0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0, 2],
    [0, 0, 0, 0, 0, 1]
  ];
  var sel = 1, ch = 26, y0 = 50;
  var barMax = 0;
  function cellW() { return Math.min(44, (p.width - 130) / 6); }
  function getX0() { return (p.width - (cellW() * cols.length + 50)) / 2 + 50; }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mousePressed = function () {
    var x0 = getX0();
    var r = Math.floor((p.mouseY - y0) / ch);
    if (r >= 0 && r < rows.length && p.mouseX > x0 - 54 && p.mouseX < x0 + cellW() * cols.length) sel = r;
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var cw = cellW(), x0 = getX0();
    barMax = Math.min(p.width * 0.45, p.width - x0 - 64);
    p.noStroke(); p.textSize(13);
    p.fill(110, 118, 129); p.textAlign(p.CENTER, p.CENTER);
    for (var c = 0; c < cols.length; c++) {
      p.text(cols[c], x0 + cw * c + cw / 2, y0 - 14);
    }
    var total = 0;
    for (var j = 0; j < cols.length; j++) total += counts[sel][j];
    for (var r = 0; r < rows.length; r++) {
      p.noStroke();
      p.fill(255, 79, 31, r === sel ? 40 : 0);
      p.rect(x0 - 54, y0 + ch * r, cw * cols.length + 54, ch);
      p.fill(20, 24, 31); p.textAlign(p.RIGHT, p.CENTER);
      p.text(rows[r], x0 - 10, y0 + ch * r + ch / 2);
      for (var c2 = 0; c2 < cols.length; c2++) {
        p.stroke(20, 24, 31, 30); p.strokeWeight(1);
        p.fill(250, 250, 251);
        p.rect(x0 + cw * c2, y0 + ch * r, cw, ch);
        p.noStroke(); p.fill(20, 24, 31); p.textAlign(p.CENTER, p.CENTER);
        p.text(counts[r][c2], x0 + cw * c2 + cw / 2, y0 + ch * r + ch / 2);
      }
    }
    var yb = y0 + ch * rows.length + 40;
    p.noStroke(); p.fill(20, 24, 31); p.textAlign(p.LEFT, p.TOP);
    p.text("Probability of the next word after \"" + rows[sel] + "\"", x0 - 54, yb - 26);
    for (var k = 0; k < cols.length; k++) {
      var prob = total > 0 ? counts[sel][k] / total : 0;
      var yy = yb + 22 * k;
      p.fill(20, 24, 31); p.textAlign(p.RIGHT, p.CENTER);
      p.text(cols[k], x0 - 10, yy + 7);
      p.fill(36, 70, 216);
      p.rect(x0, yy, prob * barMax, 14);
      p.fill(20, 24, 31); p.textAlign(p.LEFT, p.CENTER);
      p.text(prob.toFixed(3), x0 + prob * barMax + 8, yy + 7);
    }
  };
}
```

## The idea

A bigram model uses only the previous word. It estimates the probability of the next word $w$ given the previous word $h$ by counting:

$$
P(w \mid h) = \frac{\text{count}(h, w)}{\text{count}(h)}
$$

The numerator, $\text{count}(h, w)$, is how many times the pair "h then w" appears in the corpus. The denominator, $\text{count}(h)$, is how many times $h$ appears followed by anything. Dividing gives the share of times $w$ followed $h$. This estimate is called the **maximum likelihood estimate**, because it is the probability that makes the training text most likely.

To score a whole sentence, multiply the probabilities of its consecutive pairs. Two boundary markers help. The start marker `<s>` gives the first word a context, and the end marker `</s>` lets the model say when a sentence stops.

## The worked example

The corpus has three sentences, each wrapped in boundary markers:

- `<s> the cat sat </s>`
- `<s> the cat ran </s>`
- `<s> the dog sat </s>`

Counting the pairs gives these values:

- count(the) as a previous word is 3 (the pair "the cat" twice, "the dog" once).
- count(cat) as a previous word is 2 ("cat sat" once, "cat ran" once).
- count(dog) as a previous word is 1 ("dog sat").

So the estimates are:

- P(cat | the) = 2 ÷ 3 ≈ 0.667
- P(dog | the) = 1 ÷ 3 ≈ 0.333
- P(sat | cat) = 1 ÷ 2 = 0.5
- P(ran | dog) = 0 ÷ 1 = 0, because "dog ran" never occurs

Now score the sentence "the cat ran":

- P(the | `<s>`) = 1
- P(cat | the) = 0.667
- P(ran | cat) = 0.5
- P(`</s>` | ran) = 1

Multiply: 1 × 0.667 × 0.5 × 1 = 1/3 ≈ 0.333.

Score "the dog ran" and the answer is 0, because one pair has a count of zero. This is the **sparsity** problem. A corpus of millions of words still leaves most possible pairs unseen. With a vocabulary of 50,000 words there are 2.5 billion possible pairs, and a corpus rarely contains more than a small fraction of them. Longer n-grams make it worse, because the number of possible trigrams grows much faster still.

The usual fix is **smoothing**. Add-one smoothing adds 1 to every count and adds the vocabulary size to the denominator. With six words in the vocabulary, P(ran | dog) becomes (0 + 1) ÷ (1 + 6) = 1/7 ≈ 0.143. The unseen pair now has a small, non-zero probability.

This points to the fundamental trade-off behind the **Markov assumption**: conditioning on only the last $n - 1$ words makes the table manageable, but throws away longer context. Raising $n$ from 2 (bigrams) to 3 (trigrams) or 4 lets the model capture multi-word phrases, yet counts thin out rapidly and storage explodes. Backoff and interpolation schemes help by blending longer n-gram estimates with shorter ones whenever a longer history is rare or missing.

## Try it

The counting, the probabilities, the sentence score and a few sampled sentences, all in one block. Sampling uses a fixed seed, so every run prints the same output.

```python
import numpy as np
from collections import Counter

corpus = ["the cat sat", "the cat ran", "the dog sat"]
bigrams, history = Counter(), Counter()
for line in corpus:
    words = ["<s>"] + line.split() + ["</s>"]
    for a, b in zip(words, words[1:]):
        bigrams[(a, b)] += 1
        history[a] += 1

vocab = ["the", "cat", "dog", "sat", "ran", "</s>"]

def prob(a, b):
    return bigrams[(a, b)] / history[a] if history[a] else 0.0

print("P(cat | the) =", round(prob("the", "cat"), 3))
print("P(ran | dog) =", round(prob("dog", "ran"), 3))

sentence = ["<s>", "the", "cat", "ran", "</s>"]
p_sentence = 1.0
for a, b in zip(sentence, sentence[1:]):
    p_sentence *= prob(a, b)
print("P(the cat ran) =", round(p_sentence, 3))

smoothed = (bigrams[("dog", "ran")] + 1) / (history["dog"] + len(vocab))
print("smoothed P(ran | dog) =", round(smoothed, 3))

def generate(rng, max_len=10):
    word, out = "<s>", []
    for _ in range(max_len):
        probs = np.array([prob(word, w) for w in vocab])
        word = vocab[rng.choice(len(vocab), p=probs)]
        if word == "</s>":
            break
        out.append(word)
    return " ".join(out)

rng = np.random.default_rng(0)
for i in range(3):
    print(f"sample {i + 1}:", generate(rng))
```

## Where this shows up in LLMs

A large language model does the same job, predicting the next token from what came before, but it learns the probabilities with a neural network instead of a table. The network can give useful probabilities to pairs it never saw, because it shares knowledge between similar words. That single change removes most of the sparsity problem and explains why n-gram models were replaced.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Using the three-sentence corpus above, what is P(sat | cat)?",
      "options": ["1", "0.5", "0.667", "0"],
      "answer": 1,
      "explain": "The word cat is followed by sat once and by ran once, so its row total is 2. Sat gets 1 ÷ 2 = 0.5. The value 0.667 is P(cat | the), a different pair."
    },
    {
      "q": "A bigram model gives 0 probability to a sentence. What is the most likely cause?",
      "options": [
        "The boundary markers were added",
        "The sentence is too long for the model",
        "The probabilities were rounded to three places",
        "One of its word pairs never appeared in the corpus, so its count is zero"
      ],
      "answer": 3,
      "explain": "The sentence probability is a product, so a single zero pair makes the whole product zero. This is sparsity, and smoothing is the usual fix."
    },
    {
      "q": "Add-one smoothing is applied with a vocabulary of 6 words. The word dog was seen once in total. What is smoothed P(ran | dog)?",
      "options": ["0", "1/6", "1/7", "1/2"],
      "answer": 2,
      "explain": "The numerator is 0 + 1 and the denominator is 1 + 6, so the value is 1/7. The answer 1/6 forgets to add 1 to the count of dog."
    },
    {
      "q": "What does the row total in a count table represent?",
      "options": [
        "How many times the previous word appears, followed by anything",
        "The number of distinct words in the corpus",
        "The length of the longest sentence",
        "The number of smoothing steps"
      ],
      "answer": 0,
      "explain": "The row total is the denominator of the estimate. Dividing each count by it turns the row into probabilities that sum to 1."
    }
  ]
}
```
