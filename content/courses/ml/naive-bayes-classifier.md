---
title: "Naive Bayes classifier"
summary: "Classify text or features by multiplying prior probabilities with independent word likelihoods, using log probabilities and Laplace smoothing to stay stable."
---

Suppose you want to filter spam messages using word counts alone. Checking the joint probability of every possible combination of words in a sentence is hopeless because you will never see most combinations during training. **Naive Bayes** solves this by treating each word as if it appeared independently given the class label, which turns a giant counting problem into simple multiplication.

## Watch Laplace smoothing rescue zero counts

Drag left and right in the sketch to adjust the smoothing strength $\alpha$ for the test message `"free meet now"` from our worked example. At $\alpha = 0$, `"meet"` never appeared in spam and `"free"` never appeared in ham, so both raw class probabilities collapse to zero. Raise $\alpha$ slightly and watch both classes receive a small non-zero floor, separating spam from ham cleanly.

```p5
// @title How smoothing changes Naive Bayes posteriors
// @height 340
// @caption Drag left and right to change Laplace smoothing alpha for the message "free meet now".
function sketch(p, size) {
  var alpha = 1.0;
  var spamCounts = { free: 2, meet: 0, now: 1 };
  var hamCounts = { free: 0, meet: 1, now: 1 };
  var msg = ["free", "meet", "now"];
  var totalSpam = 6, totalHam = 6, vocab = 10;

  function setAlpha() {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      alpha = p.constrain(p.map(p.mouseX, 40, p.width - 40, 0, 3), 0, 3);
    }
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = setAlpha;
  p.mouseDragged = setAlpha;

  function score(counts, total) {
    var s = 0.5;
    var denom = total + alpha * vocab;
    for (var i = 0; i < msg.length; i++) {
      var w = msg[i];
      s *= (counts[w] + alpha) / denom;
    }
    return s;
  }

  p.draw = function () {
    p.background(250, 250, 251);
    var sSpam = score(spamCounts, totalSpam);
    var sHam = score(hamCounts, totalHam);
    var sum = sSpam + sHam;
    var collapsed = sum === 0;
    var pSpam = collapsed ? 0 : sSpam / sum;
    var pHam = collapsed ? 0 : sHam / sum;

    var L = 90, R = p.width - 50, barMax = R - L;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) {
      var gx = L + (g / 4) * barMax;
      p.line(gx, 95, gx, 235);
    }

    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Message: \"free meet now\"   |   Smoothing alpha = " + alpha.toFixed(2), 16, 16);

    if (collapsed) {
      p.fill(255, 79, 31);
      p.text("Zero probability collapse: both classes score 0.000", 16, 38);
    } else {
      p.fill(110, 118, 129);
      p.text("Posterior: P(spam) = " + pSpam.toFixed(3) + ", P(ham) = " + pHam.toFixed(3), 16, 38);
    }

    // Bars
    p.fill(255, 79, 31);
    p.rect(L, 120, Math.max(2, pSpam * barMax), 36, 4);
    p.fill(14, 140, 122);
    p.rect(L, 178, Math.max(2, pHam * barMax), 36, 4);

    p.fill(20, 24, 31);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text("spam", L - 14, 138);
    p.text("ham", L - 14, 196);

    p.textAlign(p.LEFT, p.CENTER);
    p.text(collapsed ? "0 (undefined)" : pSpam.toFixed(3), L + pSpam * barMax + 10, 138);
    p.text(collapsed ? "0 (undefined)" : pHam.toFixed(3), L + pHam * barMax + 10, 196);

    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (g = 0; g <= 4; g++) {
      p.text((g * 0.25).toFixed(2), L + (g / 4) * barMax, 242);
    }

    // Slider track at bottom
    var sx = p.map(alpha, 0, 3, 40, p.width - 40);
    p.stroke(110, 118, 129);
    p.strokeWeight(2);
    p.line(40, 290, p.width - 40, 290);
    p.noStroke();
    p.fill(36, 70, 216);
    p.circle(sx, 290, 14);
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.TOP);
    p.text("alpha = 0", 40, 304);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("alpha = 3", p.width - 40, 304);
  };
}
```

## The idea

Bayes' rule flips a question around. Instead of asking directly "how likely is this message to be spam?", it asks "if a message is spam, how likely is it to contain these words?" and weights that answer by how common spam is overall.

The **naive** assumption says each word appears independently of every other word once you know the class. In real English that is false: `"credit"` and `"card"` travel together far more often than independent coin flips would suggest. Even so, the classifier often ranks the right class first, because it only needs the relative score to point to the winner rather than exact calibrated probabilities.

Two practical fixes make Naive Bayes reliable in code:

- **Laplace smoothing** adds a small pseudocount $\alpha$ (often $\alpha = 1$) to every word count so a single word missing from one class does not wipe out the entire product.
- **Log probabilities** turn products of tiny numbers into sums, preventing floating-point underflow on long documents.

## The formulas

For a class $c$ and a document containing words $w_1, w_2, \dots, w_m$, multinomial Naive Bayes picks the class that maximises:

$$
\hat{c} = \arg\max_{c} \left[ \ln P(c) + \sum_{i=1}^{m} \ln P(w_i \mid c) \right]
$$

Here $P(c)$ is the **prior** probability of class $c$ (its share of training documents), $w_i$ is the $i$-th word token in the message, and $P(w_i \mid c)$ is the **likelihood** of seeing that word in a document of class $c$. With Laplace smoothing:

$$
P(w \mid c) = \frac{\text{count}(w, c) + \alpha}{N_c + \alpha \lvert V \rvert}
$$

Here $\text{count}(w, c)$ is how many times word $w$ appeared in class $c$, $N_c$ is the total number of word tokens in class $c$, $\lvert V \rvert$ is the number of unique words in the training vocabulary, and $\alpha \ge 0$ is the smoothing constant. Adding $\alpha \lvert V \rvert$ to the denominator keeps the probabilities across the vocabulary summing to 1.

## Worked example

Train a tiny filter on four three-word messages (two spam, two ham):

| class | message |
| --- | --- |
| spam | win free prize |
| spam | free cash now |
| ham | meet me now |
| ham | project update soon |

There are $N_{\text{spam}} = 6$ total spam word tokens, $N_{\text{ham}} = 6$ total ham word tokens, and $\lvert V \rvert = 10$ unique words across the corpus. The priors are $P(\text{spam}) = 2/4 = 0.5$ and $P(\text{ham}) = 2/4 = 0.5$.

Now classify the message **"free meet now"**.

**Without smoothing ($\alpha = 0$).** The denominator is $6$ for each class. Spam has never seen `"meet"`, so $P(\text{meet} \mid \text{spam}) = 0/6 = 0$, making the whole spam score $0$ (log score $-\infty$). Ham has never seen `"free"`, so its score is also $0$. The posterior is undefined.

**With Laplace smoothing ($\alpha = 1$).** The denominator becomes $6 + 1 \cdot 10 = 16$ for both classes:

- **Spam:** $P(\text{free}) = 3/16 = 0.1875$, $P(\text{meet}) = 1/16 = 0.0625$, $P(\text{now}) = 2/16 = 0.1250$. Multiplying by the prior $0.5$ gives $0.000732$, or log score $-7.219$.
- **Ham:** $P(\text{free}) = 1/16 = 0.0625$, $P(\text{meet}) = 2/16 = 0.1250$, $P(\text{now}) = 2/16 = 0.1250$. Multiplying by the prior $0.5$ gives $0.000488$, or log score $-7.625$.

Normalising the two unnormalised products ($0.000732 / (0.000732 + 0.000488)$) yields $P(\text{spam} \mid \text{msg}) = 0.600$ and $P(\text{ham} \mid \text{msg}) = 0.400$. Spam wins because `"free"` appeared twice in spam while `"meet"` appeared only once in ham.

## Code

This Python block reproduces both the zero-count collapse and the smoothed posteriors from the worked example.

```python
import math
from collections import Counter

docs = [
    ("spam", "win free prize"),
    ("spam", "free cash now"),
    ("ham", "meet me now"),
    ("ham", "project update soon"),
]
message = ["free", "meet", "now"]

class_docs = {"spam": 0, "ham": 0}
word_counts = {"spam": Counter(), "ham": Counter()}
total_words = {"spam": 0, "ham": 0}
vocab = set()

for label, text in docs:
    class_docs[label] += 1
    words = text.split()
    word_counts[label].update(words)
    total_words[label] += len(words)
    vocab.update(words)

V = len(vocab)
N = len(docs)
print("vocab size |V|:", V, "total words:", total_words)

for alpha in (0.0, 1.0):
    print(f"\nalpha = {alpha}")
    raw_scores = {}
    for c in ("spam", "ham"):
        prior = class_docs[c] / N
        prob = prior
        log_p = math.log(prior)
        denom = total_words[c] + alpha * V
        for w in message:
            pw = (word_counts[c][w] + alpha) / denom
            prob *= pw
            log_p = log_p + math.log(pw) if pw > 0 else float("-inf")
        raw_scores[c] = prob
        print(f"  {c}: prod={prob:.6f}, log={log_p:.3f}")
    total_p = sum(raw_scores.values())
    if total_p > 0:
        for c in ("spam", "ham"):
            print(f"  P({c}|msg) = {raw_scores[c] / total_p:.3f}")
    else:
        print("  posterior undefined")
```

## Where this shows up in LLMs

Large language models learn rich token dependencies that Naive Bayes throws away, yet the exact same count-and-smooth logic still powers fast spam filters, language detectors, and safety pre-filters that run in microseconds before calling an LLM. Comparing a neural model against a Naive Bayes baseline also confirms whether contextual understanding is truly helping on your text task.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why is the classifier called 'naive'?",
      "options": [
        "It cannot handle more than two classes",
        "It ignores the class prior probabilities",
        "It assumes each word appears independently given the class",
        "It deletes rare words from the vocabulary"
      ],
      "answer": 2,
      "explain": "The naive assumption treats words as conditionally independent given the class label, letting the model multiply individual word probabilities instead of estimating joint combinations."
    },
    {
      "q": "In the worked example, why did both spam and ham collapse to score 0 when alpha = 0?",
      "options": [
        "'meet' never occurred in spam and 'free' never occurred in ham, so each product multiplied by zero",
        "The training set had too few unique words",
        "Log probabilities cannot be negative",
        "The priors were equal at 0.5"
      ],
      "answer": 0,
      "explain": "Without smoothing, any missing word contributes 0/6 = 0 and wipes out the entire class product regardless of the other words."
    },
    {
      "q": "With alpha = 1 in the worked example, why is the denominator 16 for each class?",
      "options": [
        "There are 16 messages in the training set",
        "The model adds a fixed constant of 10 to every word probability",
        "Each class has 6 word tokens plus alpha (1) times the vocabulary size (10)",
        "It multiplies 2 classes by 8 features"
      ],
      "answer": 2,
      "explain": "Laplace smoothing adds alpha to each of the |V| = 10 vocabulary words, so N_c + alpha * |V| = 6 + 10 = 16 keeps probabilities summing to 1."
    },
    {
      "q": "Why do real Naive Bayes implementations sum log probabilities instead of multiplying raw probabilities?",
      "options": [
        "Log probabilities make the naive assumption exact",
        "Multiplying many small probabilities causes floating-point underflow toward zero",
        "Sums automatically replace Laplace smoothing",
        "Log probabilities always stay between 0 and 1"
      ],
      "answer": 1,
      "explain": "On long documents, multiplying hundreds of probabilities below 1 underflows standard floating-point numbers to 0, whereas adding their logs stays numerically stable."
    }
  ]
}
```
