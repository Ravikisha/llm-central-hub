---
title: "Perplexity: how surprised is a model?"
summary: "Perplexity turns a model's probabilities for a text into one number. Lower means the model was less surprised by the words that actually came next."
---

You have two language models and want to know which one is better. Each assigns probabilities to the same held-out text. One way to compare them is to ask how surprised each model was by the words that actually appeared. A model that expected the real words gave them high probability and felt little surprise. A model that kept being caught out gave them low probability and felt a lot.

Drag the slider below. It sets how many options the model considers at each step. Watch how the score moves as the choices narrow or widen.

```p5
// @title Choices per step and perplexity
// @height 320
// @caption Drag left and right to change how many equally likely options the model has at each step. The bars show perplexity, the effective number of choices.
function sketch(p, size) {
  var k = 4;
  var steps = 4;
  function setK() {
    k = Math.max(1, Math.round(1 + 15 * p.mouseX / p.width));
  }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mouseDragged = setK;
  p.mousePressed = setK;
  p.draw = function () {
    p.background(250, 250, 251);
    var base = p.height - 60, top = 80, barW = (p.width - 80) / steps;
    var prob = 1 / k;
    var nll = -Math.log(prob);
    var perplexity = Math.exp(nll);
    p.noStroke();
    for (var t = 0; t < steps; t++) {
      var bh = (base - top) * (perplexity / 16);
      p.fill(36, 70, 216);
      p.rect(40 + t * barW + 10, base - bh, barW - 20, bh);
      p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.CENTER, p.TOP);
      p.text("token " + (t + 1), 40 + t * barW + barW / 2, base + 6);
    }
    p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("Equally likely choices per step: " + k, 14, 12);
    p.text("Probability given to each true token: " + prob.toFixed(3), 14, 32);
    p.text("Perplexity: " + perplexity.toFixed(2), 14, 52);
    p.fill(110, 118, 129);
    p.text("Perplexity is the number of choices the model is effectively weighing.", 14, 74);
  };
}
```

## The idea

Perplexity is the model's average surprise, converted back into a count of choices. Here is how to build it.

First, take each token's probability and turn it into surprise. Use the **negative log probability**: $-\ln P$. A probability of 1 gives surprise 0. A probability near 0 gives a large surprise, because the logarithm of a tiny number is very negative.

Second, average the surprise over all the tokens, which gives the **cross-entropy** of the model on this text. Cross-entropy is the loss used to train next-token models, covered in the next-token prediction lesson of the training course. Training pushes it down, and evaluation reports the same quantity.

Third, undo the logarithm with an exponential. The result is perplexity:

$$
\text{PPL} = \exp\left(-\frac{1}{N}\sum_{i=1}^{N} \ln P(w_i \mid w_{<i})\right)
$$

Here $N$ is the number of tokens, $w_i$ is the token at position $i$, $w_{<i}$ is every token before it, and $\ln$ is the natural logarithm. The sum adds up the surprise at each position, and the leading $\frac{1}{N}$ averages it.

A useful reading: a model that gives every token probability $1/4$ has perplexity $\exp(\ln 4) = 4$. It is as uncertain as a choice among four equally likely options. Lower perplexity means the model narrowed the field more often, and the true word landed inside the narrowed set.

## The worked example

Take the four tokens of "the cat sat" followed by the end marker: `the`, `cat`, `sat`, `</s>`. Use the bigram model from the n-gram lesson, with these probabilities for each true token given the one before it:

| Token | Given | Probability | Negative log |
|---|---|---|---|
| the | `<s>` | 1 | −ln 1 = 0 |
| cat | the | 2/3 ≈ 0.667 | −ln(0.667) ≈ 0.405 |
| sat | cat | 1/2 = 0.5 | −ln(0.5) ≈ 0.693 |
| `</s>` | sat | 1 | −ln 1 = 0 |

Add the negative logs: 0 + 0.405 + 0.693 + 0 = 1.099. This is exactly ln 3, because the product of the probabilities is 2/3 × 1/2 = 1/3.

Average over the N = 4 tokens: 1.099 ÷ 4 ≈ 0.275. This average is the cross-entropy.

Exponentiate: e^0.275 ≈ 1.316. Perplexity is 1.316, which is the fourth root of 3.

Read it as: on this text, the model behaved as if it were choosing among about 1.3 options at each step. A perfect model would score 1, since every token would have probability 1.

Now the sharp edge. If any true token had probability 0, its negative log would be infinite, and the perplexity would be infinite. A bigram model that never saw "dog ran" is infinitely surprised by it. Smoothing, which gives unseen pairs a small probability, keeps the score finite.

Perplexity depends on the text. A model scored on news and on code will give different numbers, so compare models only on the same held-out text, with the same tokenizer. Perplexities from different tokenizers are not comparable, because a token means something different in each.

## Try it

The calculation in Python, computed both in natural logs and in bits. Using base 2 for the logs gives the cross-entropy in bits, and 2 raised to that value gives the same perplexity.

```python
import math

# P(the | <s>), P(cat | the), P(sat | cat), P(</s> | sat) from the bigram model
probs = [1.0, 2 / 3, 0.5, 1.0]
N = len(probs)

avg_nll = -sum(math.log(p) for p in probs) / N
print("cross-entropy (nats):", round(avg_nll, 4))
print("perplexity:", round(math.exp(avg_nll), 3))

bits = -sum(math.log2(p) for p in probs) / N
print("cross-entropy (bits):", round(bits, 3))
print("2 to the cross-entropy:", round(2 ** bits, 3))

uniform = [0.25] * 4
print("uniform over 4 options:", round(math.exp(-sum(math.log(p) for p in uniform) / 4), 3))
```

## Where this shows up in LLMs

Language model papers report perplexity on held-out text, and it is the training loss in disguise. A drop in cross-entropy during training is the same as a drop in perplexity. Perplexity is useful for comparing models on the same data, but it does not measure whether the model follows instructions, reasons well or writes useful answers, so it is one signal among several.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A model gives every one of 4 tokens probability 1/4. What is its perplexity?",
      "options": ["1/4", "2", "4", "0.25 divided by 4"],
      "answer": 2,
      "explain": "The negative log of 1/4 is ln 4. Averaging gives ln 4, and exp(ln 4) = 4. It is as uncertain as a uniform choice among four options."
    },
    {
      "q": "The true next token has probability 0 under a model. What happens to perplexity?",
      "options": [
        "It becomes 0",
        "It becomes 1",
        "It is unchanged, since the other tokens are fine",
        "It becomes infinite, because the negative log is infinite"
      ],
      "answer": 3,
      "explain": "The logarithm of 0 is negative infinity, so the average surprise is infinite and so is its exponential. Smoothing avoids this."
    },
    {
      "q": "Using the worked example, the four token probabilities are 1, 2/3, 1/2 and 1. What is the perplexity to three decimal places?",
      "options": ["1.316", "1.099", "0.275", "3.000"],
      "answer": 0,
      "explain": "The answer is 1.316, because the product of probabilities is 1/3 and perplexity is the fourth root of 3. The value 1.099 is the total surprise in nats, before averaging and exponentiating."
    },
    {
      "q": "Why can you not compare perplexities computed with two different tokenizers?",
      "options": [
        "Perplexity only works on English",
        "A token means something different in each tokenizer, so the N in the formula counts different things",
        "Perplexity is always the same for any tokenizer",
        "Tokenizers never change the number of tokens"
      ],
      "answer": 1,
      "explain": "The average is over N tokens. Two tokenizers split the same text into different numbers of pieces, so their per-token scores are on different scales."
    }
  ]
}
```
