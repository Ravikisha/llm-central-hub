---
title: "Sentiment and text classification"
summary: "Text classification maps variable-length text to fixed labels, using features and a linear model such as naive Bayes or logistic regression."
---

Many real NLP tasks ask for a single label per document: is a review positive or negative, is an email spam, or which queue should receive a support ticket? Unlike entity tagging, which labels every token, **text classification** turns a variable-length string into one choice from a fixed set of classes.

Drag left and right in the sketch below to move the decision threshold $\tau$ on eight illustrative movie reviews scored by a classifier. Reviews scoring at or above $\tau$ are predicted positive. Watch how moving the threshold trades precision against recall and shifts the counts of TP, FP, FN and TN.

```p5
// @title Moving the classification threshold
// @height 340
// @caption Drag left and right to change the threshold tau and watch precision, recall and F1 update.
function sketch(p, size) {
  var tau = 0.5;
  var items = [
    { y: 1, s: 0.91 }, { y: 1, s: 0.78 }, { y: 1, s: 0.64 }, { y: 1, s: 0.42 },
    { y: 0, s: 0.58 }, { y: 0, s: 0.37 }, { y: 0, s: 0.23 }, { y: 0, s: 0.12 }
  ];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    var v = p.map(p.mouseX, 50, p.width - 50, 0.1, 0.9);
    tau = p.constrain(v, 0.1, 0.9);
  };
  p.mousePressed = function () {
    var v = p.map(p.mouseX, 50, p.width - 50, 0.1, 0.9);
    tau = p.constrain(v, 0.1, 0.9);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 50, R = p.width - 50;
    var axisY = 175;
    function X(s) { return L + s * (R - L); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(L, 95, R, 95);
    p.line(L, 145, R, 145);

    p.stroke(20, 24, 31);
    p.strokeWeight(1.5);
    p.line(L, axisY, R, axisY);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.CENTER, p.TOP);
    for (var t = 0; t <= 10; t += 2) {
      var val = t / 10;
      p.text(val.toFixed(1), X(val), axisY + 8);
    }
    p.text("predicted probability of positive sentiment", (L + R) / 2, axisY + 28);

    p.textAlign(p.LEFT, p.CENTER);
    p.fill(36, 70, 216);
    p.text("Actual pos", L, 72);
    p.fill(255, 79, 31);
    p.text("Actual neg", L, 122);

    var tx = X(tau);
    p.stroke(14, 140, 122);
    p.strokeWeight(3);
    p.line(tx, 52, tx, axisY + 4);
    p.noStroke();
    p.fill(14, 140, 122);
    p.textAlign(p.CENTER, p.BOTTOM);
    p.text("tau = " + tau.toFixed(2), tx, 48);

    var tp = 0, fp = 0, fn = 0, tn = 0;
    for (var i = 0; i < items.length; i++) {
      var it = items[i];
      var predPos = it.s >= tau;
      if (it.y === 1 && predPos) tp++;
      if (it.y === 0 && predPos) fp++;
      if (it.y === 1 && !predPos) fn++;
      if (it.y === 0 && !predPos) tn++;
      var cx = X(it.s);
      var cy = it.y === 1 ? 95 : 145;
      var correct = (it.y === 1 && predPos) || (it.y === 0 && !predPos);
      if (it.y === 1) { p.fill(36, 70, 216); } else { p.fill(255, 79, 31); }
      if (correct) { p.stroke(250, 250, 251); p.strokeWeight(1); }
      else { p.stroke(20, 24, 31); p.strokeWeight(2.5); }
      p.circle(cx, cy, 16);
    }

    var prec = (tp + fp) ? tp / (tp + fp) : 0;
    var rec = (tp + fn) ? tp / (tp + fn) : 0;
    var f1 = (prec + rec) ? 2 * prec * rec / (prec + rec) : 0;

    var boxY = 238;
    p.noStroke();
    p.fill(20, 24, 31, 30);
    p.rect(L, boxY, R - L, 76, 8);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("TP " + tp + "   FP " + fp + "   FN " + fn + "   TN " + tn, L + 20, boxY + 24);
    p.fill(110, 118, 129);
    p.text("Dark ring = misclassified at current tau", L + 20, boxY + 52);
    p.fill(20, 24, 31);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text("P = " + prec.toFixed(3) + "   R = " + rec.toFixed(3) + "   F1 = " + f1.toFixed(3), R - 20, boxY + 24);
    p.fill(14, 140, 122);
    p.text("Predict pos when score >= tau", R - 20, boxY + 52);
  };
}
```

## The idea

A classic text classifier turns each document into a bag of word counts, then assigns a score to each class. **Multinomial naive Bayes** computes that score using Bayes' rule under one deliberate simplification: given the class label, every word occurs independently of the others. That assumption is literally false in English, yet it works well as a fast baseline because word frequencies across classes still point strongly toward the right label.

Multiplying many small word probabilities together quickly underflows floating-point numbers, so we add their **logarithms** instead. Notice one more trap: if a word never appeared in positive training reviews, its raw probability is 0, and $\ln(0)$ blows up to $-\infty$. **Laplace (add-one) smoothing** adds 1 to every word count so no word ever zeroes out a whole class score.

Other linear classifiers, such as logistic regression trained on TF-IDF features, skip the independence assumption and learn a direct weight for each word to separate the classes. Both families output class scores you can turn into probabilities and pass through a decision threshold $\tau$.

## The formula

For a document with tokens $w_1, \dots, w_n$ and classes $c \in \mathcal{C}$, multinomial naive Bayes picks:

$$
\hat{c} = \arg\max_{c \in \mathcal{C}} \left[ \ln P(c) + \sum_{i=1}^{n} \ln P(w_i \mid c) \right]
$$

with add-one (Laplace) smoothing:

$$
P(w \mid c) = \frac{\text{count}(w, c) + 1}{N_c + |V|}
$$

Here $P(c)$ is the prior probability of class $c$ (its share of training documents), $\text{count}(w, c)$ is how many times word $w$ appears in class $c$, $N_c$ is the total number of token occurrences in class $c$, and $|V|$ is the size of the training vocabulary. Adding $|V|$ to the denominator keeps the smoothed probabilities summing to 1 over the vocabulary.

## The worked example

Train on four balanced movie reviews (two positive, two negative):

| Label | Text |
|---|---|
| `pos` | `great film warm acting` |
| `pos` | `good pacing great ending` |
| `neg` | `boring film flat acting` |
| `neg` | `bad pacing boring ending` |

Each class has prior $P(c) = 2/4 = 0.5$ ($\ln 0.5 \approx -0.693$) and $N_c = 8$ tokens. The vocabulary has $|V| = 10$ unique words: `acting`, `bad`, `boring`, `ending`, `film`, `flat`, `good`, `great`, `pacing`, `warm`. So every smoothed denominator is $N_c + |V| = 8 + 10 = 18$.

Score three test phrases (treating any unseen word like `"not"` with count 0 in both classes):

1. **`"good ending"`**
   - `pos`: $\ln(0.5) + \ln(2/18) + \ln(2/18) = -0.693 - 2.197 - 2.197 = -5.088$.
   - `neg`: $\ln(0.5) + \ln(1/18) + \ln(2/18) = -0.693 - 2.890 - 2.197 = -5.781$.
   - Normalized posterior (softmax of the two log scores): **`pos = 0.667`, `neg = 0.333`**. Notice how add-one smoothing saved `"good"` from giving $-\infty$ under `neg`.

2. **`"not good"`**
   - `"not"` is unseen (count 0 in both classes), so it adds $\ln(1/18) = -2.890$ equally to both scores.
   - `pos` totals `-5.781`, `neg` totals `-6.474`.
   - Normalized posterior: **`pos = 0.667`, `neg = 0.333`**. A bag-of-words classifier fails to flip `"good"` when `"not"` precedes it.

3. **`"great film not boring"`**
   - `great` appears twice in `pos` and zero times in `neg`, while `boring` appears twice in `neg` and zero times in `pos`. `film` appears once in each, and `not` is unseen in both.
   - Both classes score `-10.463`, giving a dead tie: **`pos = 0.500`, `neg = 0.500`**.

To handle negation in a linear model, you need extra features such as bigrams (`"not_good"`), or you move to a sequence model that reads words in context.

## Code

This Python block reproduces the counts, smoothed probabilities, log scores and normalized posteriors for all three test phrases, plus the threshold check from the sketch (`tau = 0.3`, `0.5` and `0.7`).

```python
import math
from collections import Counter

train = [
    ("pos", "great film warm acting"),
    ("pos", "good pacing great ending"),
    ("neg", "boring film flat acting"),
    ("neg", "bad pacing boring ending"),
]

class_docs = Counter()
class_words = {}
vocab = set()
for label, text in train:
    toks = text.split()
    class_docs[label] += 1
    class_words.setdefault(label, Counter()).update(toks)
    vocab.update(toks)

V = len(vocab)
total_docs = sum(class_docs.values())
print(f"|V| = {V}")

def predict(text):
    toks = text.split()
    scores = {}
    for c in ("pos", "neg"):
        N_c = sum(class_words[c].values())
        s = math.log(class_docs[c] / total_docs)
        for w in toks:
            s += math.log((class_words[c][w] + 1) / (N_c + V))
        scores[c] = s
    m = max(scores.values())
    exps = {c: math.exp(s - m) for c, s in scores.items()}
    z = sum(exps.values())
    probs = {c: exps[c] / z for c in ("pos", "neg")}
    print(f"{text!r:24s} | log_pos={round(scores['pos'], 3):7} log_neg={round(scores['neg'], 3):7} | P(pos)={round(probs['pos'], 3)}")

for phrase in ("good ending", "not good", "great film not boring"):
    predict(phrase)

# Sketch threshold check on 8 illustrative review scores
reviews = [
    (1, 0.91), (1, 0.78), (1, 0.64), (1, 0.42),
    (0, 0.58), (0, 0.37), (0, 0.23), (0, 0.12),
]
for tau in (0.3, 0.5, 0.7):
    tp = sum(1 for y, s in reviews if y == 1 and s >= tau)
    fp = sum(1 for y, s in reviews if y == 0 and s >= tau)
    fn = sum(1 for y, s in reviews if y == 1 and s < tau)
    tn = sum(1 for y, s in reviews if y == 0 and s < tau)
    p = tp / (tp + fp)
    r = tp / (tp + fn)
    f1 = 2 * p * r / (p + r)
    print(f"tau={tau}: TP={tp} FP={fp} FN={fn} TN={tn} | P={round(p, 3)} R={round(r, 3)} F1={round(f1, 3)}")
```

## Where this shows up in LLMs

Large language models classify text in two ways: either via a small classification head fine-tuned on top of contextual representations, or by prompting the model and reading the next-token probabilities of label words like `"positive"` and `"negative"`. Even with a much stronger backbone, the core decisions stay the same: scoring in log space, balancing class priors, calibrating probabilities and tuning the decision threshold $\tau$ for the cost of false positives versus false negatives.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does multinomial naive Bayes use Laplace (add-one) smoothing?",
      "options": [
        "To prevent a word with zero training count in a class from driving that class score to negative infinity",
        "To remove stopwords automatically",
        "To preserve exact word order between adjacent tokens",
        "To double the prior probability of rare classes"
      ],
      "answer": 0,
      "explain": "Without smoothing, a single word with count 0 in a class yields P(w|c) = 0 and ln(0), wiping out all evidence from the other words in the document."
    },
    {
      "q": "In the worked example, why does 'not good' still receive P(pos) = 0.667?",
      "options": [
        "The model assigns higher prior weight to positive reviews",
        "The word 'good' appears only in positive reviews, and 'not' is treated independently with equal unseen count in both classes",
        "Log probabilities invert the sign of negative reviews",
        "Add-one smoothing deletes 'not' from the test phrase"
      ],
      "answer": 1,
      "explain": "Because naive Bayes treats words independently and 'not' never appeared in training, 'not' shifts both log scores by the same constant. Only 'good' decides the prediction."
    },
    {
      "q": "In the sketch of eight illustrative reviews, what happens when you raise the threshold tau from 0.3 to 0.7?",
      "options": [
        "Recall rises from 0.500 to 1.000",
        "False positives rise from 0 to 2",
        "Precision rises from 0.667 to 1.000 while recall drops from 1.000 to 0.500",
        "Both precision and recall stay unchanged"
      ],
      "answer": 2,
      "explain": "A stricter threshold only labels the top-scoring reviews positive, eliminating false positives (P hits 1.000) while missing two true positives (R drops to 0.500)."
    },
    {
      "q": "Why are naive Bayes scores computed in log space instead of multiplying raw probabilities?",
      "options": [
        "Logarithms remove the need for a vocabulary",
        "Products of raw probabilities are always negative",
        "Log space enforces equal class priors",
        "Multiplying many small probabilities underflows floating-point precision, whereas summing logs stays numerically stable"
      ],
      "answer": 3,
      "explain": "Long documents multiply hundreds of tiny probabilities and quickly round to 0.0 in floating point. Adding logarithms preserves the ranking without underflow."
    }
  ]
}
```
