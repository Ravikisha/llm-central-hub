---
title: "KL divergence and maximum likelihood"
summary: "KL divergence measures the extra surprise from using the wrong distribution. Minimising cross-entropy is the same as fitting a model by maximum likelihood."
---

A language model gives a probability to every token in its vocabulary, and the true next token is one of them. How do we score how wrong the model is? The answer is one quantity, and it is the same quantity that appears when statisticians fit a model to data by maximum likelihood. This lesson connects the two.

## Move the model until it matches the truth

Drag anywhere on the canvas. The blue bars are the true distribution $P$ over three outcomes. The orange bars are a model $Q$ that you control. Horizontal position sets the first probability of $Q$, and vertical position sets the second, with the third taking the rest. Watch both divergence numbers. They reach zero only when the orange bars match the blue ones.

```p5
// @title Divergence between a true distribution and a model
// @height 360
// @caption Drag anywhere to reshape the model Q (orange). The blue bars are the true distribution P. Both KL values fall to zero only when Q matches P.
function sketch(p, size) {
  var P = [0.5, 0.3, 0.2];
  var Q = [0.25, 0.25, 0.5];
  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
  function KL(a, b) {
    var s = 0;
    for (var i = 0; i < 3; i++) s += a[i] * Math.log(a[i] / b[i]);
    return s;
  }
  function update() {
    var x = clamp(p.mouseX / p.width, 0.02, 0.96);
    var y = clamp(1 - p.mouseY / p.height, 0.02, 0.96);
    if (x + y > 0.98) y = 0.98 - x;
    Q = [x, y, 1 - x - y];
  }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mousePressed = function () { update(); };
  p.mouseDragged = function () { update(); };
  p.draw = function () {
    p.background(250, 250, 251);
    var base = p.height - 60;
    var sc = p.height - 170;
    var gw = (p.width - 120) / 3;
    p.stroke(20, 24, 31, 60); p.strokeWeight(1);
    p.line(50, base, p.width - 50, base);
    p.noStroke();
    for (var i = 0; i < 3; i++) {
      var gx = 60 + i * gw;
      p.fill(36, 70, 216, 220);
      p.rect(gx + 20, base - P[i] * sc, gw / 2 - 24, P[i] * sc);
      p.fill(255, 79, 31, 220);
      p.rect(gx + gw / 2 + 4, base - Q[i] * sc, gw / 2 - 24, Q[i] * sc);
      p.fill(110, 118, 129); p.textSize(13); p.textAlign(p.CENTER, p.TOP);
      p.text("outcome " + (i + 1), gx + gw / 2, base + 8);
    }
    p.fill(20, 24, 31); p.textAlign(p.LEFT, p.TOP); p.textSize(13);
    p.text("P (blue) = " + P.map(function (v) { return v.toFixed(2); }).join(", "), 12, 10);
    p.text("Q (orange) = " + Q.map(function (v) { return v.toFixed(2); }).join(", "), 12, 28);
    p.text("KL(P||Q) = " + KL(P, Q).toFixed(3) + " nats", 12, 50);
    p.text("KL(Q||P) = " + KL(Q, P).toFixed(3) + " nats", 12, 68);
    p.fill(110, 118, 129);
    p.text("Drag to move the orange model. Horizontal sets q1, vertical sets q2.", 12, p.height - 24);
  };
}
```

## The idea

Let $P$ be the true distribution and $Q$ the model. The **Kullback-Leibler divergence** from $P$ to $Q$ is

$$
D_{\mathrm{KL}}(P \,\|\, Q) = \sum_{i} p_i \log \frac{p_i}{q_i}
$$

Here $p_i$ and $q_i$ are the probabilities of outcome $i$ under $P$ and $Q$. The log is natural, so the result is in **nats**. Divide by $\ln 2$ to get bits. Each term weighs the log-ratio by the true probability $p_i$. A term is positive when the model gives outcome $i$ less probability than the truth, and negative when it gives more.

Two facts matter. First, the divergence is never negative, and it is zero only when $Q = P$. Second, it is **not symmetric**. $D_{\mathrm{KL}}(P \| Q)$ and $D_{\mathrm{KL}}(Q \| P)$ are different numbers in general, because the weights come from the first argument. So KL is not a distance in the usual sense.

KL also splits into two familiar pieces. Write $H(P)$ for the entropy of $P$ and $H(P, Q)$ for the cross-entropy, which is $-\sum_i p_i \log q_i$. Then

$$
H(P, Q) = H(P) + D_{\mathrm{KL}}(P \| Q)
$$

The cross-entropy is the cost of coding outcomes from $P$ using $Q$. The entropy is the unavoidable part of that cost, and the KL divergence is the extra cost caused by the mismatch.

## The worked example

Take $P = (0.5, 0.3, 0.2)$ and $Q = (0.25, 0.25, 0.5)$.

1. The terms of $D_{\mathrm{KL}}(P \| Q)$ are $0.5 \ln 2 = 0.347$, $0.3 \ln 1.2 = 0.055$ and $0.2 \ln 0.4 = -0.183$. They sum to $0.218$ nats, which is $0.315$ bits.
2. Reverse the roles. The terms of $D_{\mathrm{KL}}(Q \| P)$ are $-0.173$, $-0.046$ and $0.458$. They sum to $0.239$ nats. The two directions give $0.218$ and $0.239$, so the asymmetry is real, though small here.
3. The entropy of $P$ is $H(P) = 1.030$ nats, and the cross-entropy is $H(P, Q) = 1.248$ nats. Check the identity: $1.030 + 0.218 = 1.248$.

## Why minimising cross-entropy is maximum likelihood

Now suppose the data are 10 observed outcomes with counts $(5, 3, 2)$. The **likelihood** of a model $Q$ is the probability it assigns to the data, which is $\prod_i q_i^{n_i}$, where $n_i$ is the count of outcome $i$. Maximum likelihood chooses the $Q$ that makes this largest. Taking the logarithm changes nothing about the best choice, so we can instead minimise the negative log-likelihood divided by the number of samples $n$:

$$
-\frac{1}{n} \sum_i n_i \ln q_i = -\sum_i \hat{p}_i \ln q_i
$$

Here $\hat{p}_i = n_i / n$ is the empirical distribution, the fraction of samples that were outcome $i$. The right-hand side is the cross-entropy between $\hat{p}$ and $Q$. Since $H(\hat{p})$ does not depend on $Q$, minimising the cross-entropy over $Q$ is the same as minimising $D_{\mathrm{KL}}(\hat{p} \| Q)$. Both reach their best value at $Q = \hat{p}$.

For the counts $(5, 3, 2)$, $\hat{p} = (0.5, 0.3, 0.2)$, and the average negative log-likelihood is $1.030$ nats. A uniform model gives $1.099$, and the model $Q = (0.25, 0.25, 0.5)$ gives $1.248$. The lowest value is the one that matches the data.

## Where this shows up in LLMs

A language model is trained on text, and each position gives a true next token. The empirical distribution at that position is a one-hot vector, with probability 1 on the observed token. Its entropy is zero, so the cross-entropy loss equals the KL divergence from the data distribution to the model. Training on the next-token loss is therefore maximum likelihood, written in the language of information theory. KL terms also appear when a fine-tuned model is kept close to a reference model.

## Try it in Python

This reproduces every number above.

```python
import numpy as np

P = np.array([0.5, 0.3, 0.2])
Q = np.array([0.25, 0.25, 0.5])

def entropy(p):
    return -np.sum(p * np.log(p))

def cross_entropy(p, q):
    return -np.sum(p * np.log(q))

def kl(p, q):
    return np.sum(p * np.log(p / q))

print("KL(P||Q) nats:", round(kl(P, Q), 3))
print("KL(P||Q) bits:", round(kl(P, Q) / np.log(2), 3))
print("KL(Q||P) nats:", round(kl(Q, P), 3))
print("terms of KL(P||Q):", np.round(P * np.log(P / Q), 3))
print("H(P):", round(entropy(P), 3))
print("H(P,Q):", round(cross_entropy(P, Q), 3))
print("H(P) + KL(P||Q):", round(entropy(P) + kl(P, Q), 3))

# Maximum likelihood: counts from 10 samples
counts = np.array([5, 3, 2])
p_hat = counts / counts.sum()
print("empirical distribution:", p_hat)
for name, q in [("Q", Q), ("uniform", np.ones(3) / 3), ("P", P)]:
    avg_nll = -np.sum(counts * np.log(q)) / counts.sum()
    print("average NLL under", name, ":", round(avg_nll, 3))

# Loss for one token the model gave probability 0.25
print("loss in nats for p = 0.25:", round(-np.log(0.25), 3))
```

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Is KL(P||Q) always equal to KL(Q||P)?",
      "options": ["Yes, KL is symmetric, so it is a true distance", "No. In the worked example the two values are 0.218 and 0.239 nats", "Yes, but only when both distributions are uniform", "No, because one of them is always negative"],
      "answer": 1,
      "explain": "The two directions weight the log-ratios by different distributions, so they differ, here 0.218 and 0.239. KL is never negative, and it equals zero only when the two distributions match."
    },
    {
      "q": "With counts (5, 3, 2), which model has the lowest average negative log-likelihood?",
      "options": ["(0.25, 0.25, 0.5)", "(1/3, 1/3, 1/3)", "(0.5, 0.3, 0.2)", "(0.4, 0.4, 0.2)"],
      "answer": 2,
      "explain": "The empirical distribution (0.5, 0.3, 0.2) gives 1.030 nats, lower than the uniform 1.099 and the model 1.248. The uniform distribution is the tempting wrong answer, because it treats all outcomes as equally likely despite the data."
    },
    {
      "q": "A model gives the correct next token probability 0.25. What is the loss for that token in nats?",
      "options": ["0.25 nats", "0.75 nats", "4.000 nats", "1.386 nats"],
      "answer": 3,
      "explain": "The loss is minus the natural log of the correct probability, which is about 1.386 nats. The value 4.000 is the reciprocal of 0.25, not its logarithm, so it is the wrong formula."
    },
    {
      "q": "For the worked example, H(P) = 1.030 nats and H(P, Q) = 1.248 nats. What is KL(P||Q)?",
      "options": ["0.218 nats", "2.278 nats", "1.030 nats", "0.000 nats"],
      "answer": 0,
      "explain": "KL is the cross-entropy minus the entropy, 1.248 minus 1.030, which is 0.218. Adding the two numbers gives 2.278, which is not a quantity the identity uses."
    }
  ]
}
```
