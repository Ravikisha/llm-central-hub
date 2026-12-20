---
title: "Benchmark contamination and calibration"
summary: "Contaminated test items inflate scores through memorisation, while miscalibration makes predicted probabilities overconfident. N-gram checks, ECE and temperature scaling measure and fix each."
---

A high benchmark score tells you less than it looks like if two things go wrong. First, **benchmark contamination** happens when test questions leak into training data, so the model recalls answers instead of reasoning. Second, **poor calibration** happens when a model's stated confidence does not match how often it is actually right, often making a memorising or over-optimised model look far more certain than it deserves.

Drag left and right in the sketch below to adjust the **temperature** $T$ from 0.5 to 3.0. Each cobalt bar shows the average accuracy of predictions falling in that confidence bin, and the dashed diagonal shows perfect calibration where confidence equals accuracy. Watch the Expected Calibration Error (ECE) drop sharply around $T = 2.0$ while accuracy stays locked at 75.0%.

```p5
// @title Reliability diagram under temperature scaling
// @height 340
// @caption Drag left and right to change temperature T. Notice accuracy stays 75.0%.
function sketch(p, size) {
  var logits = [3.2, 2.8, 2.5, 2.1, -2.4, -2.0, -1.8, -0.6];
  var labels = [1, 1, 0, 1, 0, 1, 0, 0];
  var temp = 1.0;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateT() {
    temp = p.constrain(p.map(p.mouseX, 60, p.width - 24, 0.5, 3.0), 0.5, 3.0);
  }
  p.mouseDragged = updateT;
  p.mousePressed = updateT;
  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 60, R = p.width - 24, T = 36, B = p.height - 48;
    var xMin = 0.5, xMax = 1.0;
    function X(v) { return L + ((v - xMin) / (xMax - xMin)) * (R - L); }
    function Y(v) { return B - v * (B - T); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) { p.line(L, Y(g * 0.25), R, Y(g * 0.25)); }
    // Bin edges: [0.5, 0.7), [0.7, 0.9), [0.9, 1.0]
    var edges = [[0.5, 0.7], [0.7, 0.9], [0.9, 1.0]];
    var ece = 0;
    var correctCount = 0;
    var binStats = [];
    for (var b = 0; b < edges.length; b++) {
      var lo = edges[b][0], hi = edges[b][1];
      var cnt = 0, sumConf = 0, sumAcc = 0;
      for (var i = 0; i < logits.length; i++) {
        var p1 = sigmoid(logits[i] / temp);
        var pred = p1 >= 0.5 ? 1 : 0;
        var conf = pred === 1 ? p1 : 1 - p1;
        var ok = pred === labels[i] ? 1 : 0;
        if (b === 0) correctCount += ok;
        var inBin = (b === edges.length - 1) ? (conf >= lo && conf <= hi) : (conf >= lo && conf < hi);
        if (inBin) { cnt++; sumConf += conf; sumAcc += ok; }
      }
      if (cnt > 0) {
        var ac = sumConf / cnt, aa = sumAcc / cnt;
        ece += (cnt / logits.length) * Math.abs(aa - ac);
        binStats.push({ lo: lo, hi: hi, cnt: cnt, conf: ac, acc: aa });
      }
    }
    for (b = 0; b < binStats.length; b++) {
      var st = binStats[b];
      var bx = X(st.lo) + 4, bw = X(st.hi) - X(st.lo) - 8;
      p.noStroke();
      p.fill(36, 70, 216);
      p.rect(bx, Y(st.acc), bw, B - Y(st.acc));
      p.stroke(255, 79, 31);
      p.strokeWeight(3);
      p.line(bx, Y(st.conf), bx + bw, Y(st.conf));
      p.noStroke();
      p.fill(20, 24, 31);
      p.textSize(13);
      p.textAlign(p.CENTER, p.BOTTOM);
      p.text("n=" + st.cnt, bx + bw / 2, Y(st.acc) - 4);
    }
    // Diagonal perfect calibration line
    p.stroke(110, 118, 129);
    p.strokeWeight(1.5);
    for (var d = 0; d < 10; d++) {
      var t0 = 0.5 + d * 0.05, t1 = Math.min(t0 + 0.025, 1.0);
      p.line(X(t0), Y(t0), X(t1), Y(t1));
    }
    p.stroke(20, 24, 31);
    p.strokeWeight(1);
    p.line(L, B, R, B);
    p.line(L, T, L, B);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 4; g++) { p.text((g * 25) + "%", L - 8, Y(g * 0.25)); }
    p.textAlign(p.CENTER, p.TOP);
    var ticks = [0.5, 0.7, 0.9, 1.0];
    for (i = 0; i < ticks.length; i++) { p.text(ticks[i].toFixed(1), X(ticks[i]), B + 6); }
    p.text("predicted confidence (orange bar = bin average)", (L + R) / 2, B + 26);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("T = " + temp.toFixed(2) + "   ECE = " + ece.toFixed(3) + "   acc = " + (100 * correctCount / logits.length).toFixed(1) + "%", L, 16);
  };
}
```

## The idea

**Contamination detection** checks whether a benchmark item appeared in training. The simplest check is **$n$-gram overlap**: break both the test prompt and training documents into contiguous sequences of $n$ words and measure the share of test $n$-grams found in the training corpus. Exact overlap catches copied passages, though paraphrasing slips past it. Teams pair $n$-gram checks with canary strings (unique marker tokens seeded inside benchmarks), loss-gap comparisons against fresh holdout items, and paraphrased test rewrites.

**Calibration** asks whether a model's predicted probabilities match reality. If a model answers 100 questions at 80% confidence, it should get about 80 right. Modern neural networks are routinely **overconfident** — they output 95% probabilities on answers that succeed only 75% of the time.

**Temperature scaling**, studied by Guo et al. (2017) in *On Calibration of Modern Neural Networks*, fixes overconfidence after training with a single scalar $T > 0$. Dividing every logit by $T > 1$ softens extreme probabilities without reordering them, so top-1 accuracy stays completely unchanged.

## The formulas

Partition $n$ predictions into $M$ confidence bins $B_1, \dots, B_M$. Let $\operatorname{acc}(B_m)$ be the fraction correct in bin $m$ and $\operatorname{conf}(B_m)$ be the mean predicted confidence in bin $m$. Expected Calibration Error is:

$$
\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} \left|\operatorname{acc}(B_m) - \operatorname{conf}(B_m)\right|
$$

Here $|B_m|$ is the number of examples in bin $m$. Smaller ECE means closer alignment between confidence and accuracy.

Temperature scaling rescales each logit vector $z$ before the softmax (or sigmoid for binary decisions):

$$
p_i(T) = \operatorname{softmax}(z / T)_i, \qquad \text{Brier} = \frac{1}{n}\sum_{i=1}^{n}(p_i - y_i)^2
$$

Here $T$ is chosen on a clean validation set to minimise negative log-likelihood (NLL), and the **Brier score** measures the mean squared error between probability $p_i$ and true outcome $y_i \in \{0, 1\}$.

## The worked example

The examples below are illustrative, made up to show the arithmetic.

First, check **3-gram overlap** on a test question: *"what is the capital city of france in western europe"*. It contains 8 distinct 3-grams.
- Training snippet A (*"paris is the capital city of france and draws many visitors"*) shares 4 of those 8 3-grams (`is the capital`, `the capital city`, `capital city of`, `city of france`), giving an overlap of $4/8 = 0.500$. That flags snippet A for manual review.
- Training snippet B (*"rome is an ancient city located in central italy"*) shares $0/8 = 0.000$.

Next, measure **ECE**, **Brier score** and **NLL** on 8 binary validation logits with bins $[0.5, 0.7)$, $[0.7, 0.9)$ and $[0.9, 1.0]$:

| Item | Logit $z$ | Label $y$ | $p_1$ ($T=1$) | Conf ($T=1$) | $p_1$ ($T=2$) | Conf ($T=2$) |
|---|---|---|---|---|---|---|
| 1 | $+3.2$ | 1 | 0.961 | 0.961 | 0.832 | 0.832 |
| 2 | $+2.8$ | 1 | 0.943 | 0.943 | 0.802 | 0.802 |
| 3 | $+2.5$ | 0 | 0.924 | 0.924 | 0.777 | 0.777 |
| 4 | $+2.1$ | 1 | 0.891 | 0.891 | 0.741 | 0.741 |
| 5 | $-2.4$ | 0 | 0.083 | 0.917 | 0.231 | 0.769 |
| 6 | $-2.0$ | 1 | 0.119 | 0.881 | 0.269 | 0.731 |
| 7 | $-1.8$ | 0 | 0.142 | 0.858 | 0.289 | 0.711 |
| 8 | $-0.6$ | 0 | 0.354 | 0.646 | 0.426 | 0.574 |

Six of the eight predictions match the label (items 1, 2, 4, 5, 7, 8), so accuracy is $6/8 = 0.750$ at both temperatures.

- **At $T = 1.0$:** bin $[0.5, 0.7)$ has 1 item (conf 0.646, acc 1.000, gap 0.354); bin $[0.7, 0.9)$ has 3 items (conf 0.877, acc 0.667, gap 0.210); bin $[0.9, 1.0]$ has 4 items (conf 0.936, acc 0.750, gap 0.186). Weighting by $1/8, 3/8, 4/8$ gives $\text{ECE} = 0.216$, Brier $0.225$, NLL $0.700$.
- **At $T = 2.0$:** bin $[0.5, 0.7)$ has 1 item (conf 0.574, acc 1.000, gap 0.426); bin $[0.7, 0.9)$ has 7 items (conf 0.766, acc 0.714, gap 0.052). Weighting gives $\text{ECE} = 0.099$, Brier $0.199$, NLL $0.585$.

## Code

This script reproduces the 3-gram overlap check and every metric for $T = 1.0$ and $T = 2.0$.

```python
import numpy as np

def ngrams(text, n=3):
    words = text.lower().split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}

test_q = "what is the capital city of france in western europe"
train_a = "paris is the capital city of france and draws many visitors"
train_b = "rome is an ancient city located in central italy"

t_set = ngrams(test_q, 3)
print("overlap A:", len(t_set & ngrams(train_a, 3)), "/", len(t_set), round(len(t_set & ngrams(train_a, 3)) / len(t_set), 3))
print("overlap B:", len(t_set & ngrams(train_b, 3)), "/", len(t_set), round(len(t_set & ngrams(train_b, 3)) / len(t_set), 3))

logits = np.array([3.2, 2.8, 2.5, 2.1, -2.4, -2.0, -1.8, -0.6])
labels = np.array([1, 1, 0, 1, 0, 1, 0, 0])
bins = [(0.5, 0.7), (0.7, 0.9), (0.9, 1.0)]

for T in (1.0, 2.0):
    p1 = 1.0 / (1.0 + np.exp(-logits / T))
    pred = (p1 >= 0.5).astype(int)
    conf = np.where(pred == 1, p1, 1.0 - p1)
    correct = (pred == labels).astype(float)
    ece = 0.0
    for lo, hi in bins:
        mask = (conf >= lo) & (conf <= hi if hi == 1.0 else conf < hi)
        if mask.any():
            ece += (mask.sum() / len(labels)) * abs(correct[mask].mean() - conf[mask].mean())
            print(f"T={T:.1f} bin [{lo:.1f},{hi:.1f}]: n={mask.sum()} conf={conf[mask].mean():.3f} acc={correct[mask].mean():.3f} gap={abs(correct[mask].mean() - conf[mask].mean()):.3f}")
    brier = np.mean((p1 - labels) ** 2)
    nll = -np.mean(labels * np.log(p1) + (1 - labels) * np.log(1 - p1))
    print(f"T={T:.1f} summary: acc={correct.mean():.3f} ECE={ece:.3f} Brier={brier:.3f} NLL={nll:.3f}")
```

## Where this shows up in LLMs

Evaluation harnesses routinely run $n$-gram decontamination before reporting scores and keep private, regularly refreshed holdout sets to catch leakage that wording changes hide. Calibration matters whenever downstream code acts on model probabilities, such as routing uncertain queries to a larger model, abstaining on low-confidence answers, or interpreting reward-model win probabilities.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What does temperature scaling with T > 1 do to top-1 classification accuracy?",
      "options": [
        "It leaves accuracy unchanged while softening predicted probabilities",
        "It always increases top-1 accuracy by 10%",
        "It lowers accuracy by flipping the highest logit",
        "It turns all probabilities equal to zero"
      ],
      "answer": 0,
      "explain": "Dividing every logit by the same positive scalar T preserves their relative order, so the argmax prediction and accuracy never change. Only the sharpness of the probabilities changes."
    },
    {
      "q": "In the worked calibration example, what happens to ECE when temperature increases from T = 1.0 to T = 2.0?",
      "options": [
        "It increases from 0.099 to 0.216",
        "It stays fixed at 0.750",
        "It drops from 0.216 to 0.099",
        "It drops to 0.000"
      ],
      "answer": 2,
      "explain": "Softening the overconfident logits moves most items into bin [0.7, 0.9), where mean confidence (0.766) closely matches accuracy (0.714), lowering ECE from 0.216 to 0.099."
    },
    {
      "q": "Why is exact n-gram overlap alone not enough to rule out benchmark contamination?",
      "options": [
        "Because n-grams cannot be computed on text",
        "Because paraphrased or lightly edited leaked questions can evade exact string matches",
        "Because n-gram overlap only works on images",
        "Because canary strings replace all test questions"
      ],
      "answer": 1,
      "explain": "Exact n-gram matching catches verbatim copies, as shown with snippet A, yet reworded or translated leakage produces low overlap even when the model has seen the underlying item."
    },
    {
      "q": "A model reports 90% confidence on a batch of 100 items and answers 70 correctly. What is the calibration gap for that single bin?",
      "options": ["0.02", "0.70", "0.90", "0.20"],
      "answer": 3,
      "explain": "The gap is |acc - conf| = |0.70 - 0.90| = 0.20, indicating the model is overconfident by 20 percentage points on that bin."
    }
  ]
}
```
