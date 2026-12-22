---
title: "Jensen-Shannon divergence and perplexity"
summary: "Jensen-Shannon divergence gives a bounded symmetric distance, connects to GAN training, and perplexity expresses cross-entropy as an effective vocabulary size."
---

In [KL divergence and maximum likelihood](/courses/math/kl-divergence-and-mle), you saw that $D_{\mathrm{KL}}(P \| Q)$ is asymmetric and can blow up to infinity when $Q$ assigns zero probability where $P$ does not. Many tasks need a comparison that is symmetric and always finite. Jensen-Shannon divergence fixes both issues, connects straight to generative adversarial networks, and sits beside **perplexity**, the standard way to report language model cross-entropy.

## Compare KL and JSD interactively

Fix the true binary distribution at $P = (0.8, 0.2)$ and drag left or right to move the first probability $q$ of $Q = (q, 1 - q)$. Notice how $D_{\mathrm{KL}}(P \| Q)$ (cobalt) and $D_{\mathrm{KL}}(Q \| P)$ (teal) are asymmetric and climb steeply near the edges, while the Jensen-Shannon divergence $D_{\mathrm{JS}}(P \| Q)$ (orange, in bits) stays smooth and strictly below 1.

```p5
// @title KL divergence vs bounded Jensen-Shannon divergence
// @height 340
// @caption Drag left and right to move q in Q = (q, 1 - q) against P = (0.8, 0.2).
function sketch(p, size) {
  var q = 0.25;
  var p0 = 0.8;
  var yMax = 2.0;
  function klNats(a, b) {
    var s = 0;
    if (a > 0) s += a * Math.log(a / b);
    if (a < 1) s += (1 - a) * Math.log((1 - a) / (1 - b));
    return s;
  }
  function jsdBits(a, b) {
    var m = 0.5 * (a + b);
    return 0.5 * (klNats(a, m) + klNats(b, m)) / Math.LN2;
  }
  function update() {
    var L = Math.max(48, p.width * 0.1);
    var R = p.width - Math.max(24, p.width * 0.05);
    var t = (p.mouseX - L) / (R - L);
    q = Math.max(0.01, Math.min(0.99, t));
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { update(); };
  p.mouseDragged = function () { update(); };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = Math.max(48, p.width * 0.1);
    var R = p.width - Math.max(24, p.width * 0.05);
    var T = 66, B = p.height - 46;
    function X(v) { return L + v * (R - L); }
    function Y(y) { return B - (Math.min(y, yMax) / yMax) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) {
      var gy = g * 0.5;
      p.line(L, Y(gy), R, Y(gy));
    }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    // Upper bound 1 bit for JSD
    p.stroke(255, 79, 31, 100);
    p.line(L, Y(1.0), R, Y(1.0));

    function plot(fn, r, gg, b) {
      p.noFill();
      p.stroke(r, gg, b);
      p.strokeWeight(2.5);
      p.beginShape();
      for (var i = 1; i < 100; i++) {
        var v = i / 100;
        var val = fn(v);
        if (val <= yMax) p.vertex(X(v), Y(val));
      }
      p.endShape();
    }
    plot(function (v) { return klNats(p0, v) / Math.LN2; }, 36, 70, 216);
    plot(function (v) { return klNats(v, p0) / Math.LN2; }, 14, 140, 122);
    plot(function (v) { return jsdBits(p0, v); }, 255, 79, 31);

    var jv = jsdBits(p0, q);
    var kp = klNats(p0, q) / Math.LN2;
    var kq = klNats(q, p0) / Math.LN2;
    p.noStroke();
    p.fill(36, 70, 216);
    p.circle(X(q), Y(kp), 9);
    p.fill(14, 140, 122);
    p.circle(X(q), Y(kq), 9);
    p.fill(255, 79, 31);
    p.circle(X(q), Y(jv), 11);

    p.textSize(13);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Q = (" + q.toFixed(2) + ", " + (1 - q).toFixed(2) + ")", L, 12);
    p.fill(255, 79, 31);
    p.text("JSD = " + jv.toFixed(3) + " bits, root = " + Math.sqrt(jv).toFixed(3), L, 32);
    p.textAlign(p.RIGHT, p.TOP);
    p.fill(36, 70, 216);
    p.text("KL(P||Q) = " + kp.toFixed(3) + " bits", R, 12);
    p.fill(14, 140, 122);
    p.text("KL(Q||P) = " + kq.toFixed(3) + " bits", R, 32);

    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 4; g++) p.text((g * 0.5).toFixed(1), L - 8, Y(g * 0.5));
    p.textAlign(p.CENTER, p.TOP);
    p.text("0.0", X(0), B + 6);
    p.text("0.5", X(0.5), B + 6);
    p.text("0.8 (P)", X(0.8), B + 6);
    p.text("1.0", X(1), B + 6);
    p.text("q (first entry of Q)", (L + R) / 2, p.height - 20);
  };
}
```

## Jensen-Shannon divergence

Given two distributions $P$ and $Q$ over the same domain, form their equal midpoint mixture $M = \frac{1}{2}(P + Q)$. The **Jensen-Shannon divergence** averages the KL divergence of each distribution to that mixture:

$$
D_{\mathrm{JS}}(P \,\|\, Q) = \frac{1}{2} D_{\mathrm{KL}}(P \,\|\, M) + \frac{1}{2} D_{\mathrm{KL}}(Q \,\|\, M)
$$

Here $M(x) = \frac{1}{2}(P(x) + Q(x))$. Whenever $P(x) > 0$, $M(x) \ge \frac{1}{2} P(x) > 0$, so the ratio $P(x)/M(x)$ is at most 2. The same holds for $Q(x)/M(x)$, which guarantees every term stays finite even if $P$ and $Q$ never overlap. Swapping $P$ and $Q$ leaves $M$ unchanged, so $D_{\mathrm{JS}}(P \| Q) = D_{\mathrm{JS}}(Q \| P)$.

## Bounds and the metric square root

Because $P(x)/M(x) \le 2$ and $Q(x)/M(x) \le 2$ everywhere they are positive, JSD is tightly bounded:

$$
0 \le D_{\mathrm{JS}}(P \,\|\, Q) \le \ln 2 \quad (\text{nats}), \qquad 0 \le D_{\mathrm{JS}}(P \,\|\, Q) \le 1 \quad (\text{bits})
$$

The lower bound 0 holds if and only if $P = Q$. The upper bound holds if and only if $P$ and $Q$ have disjoint supports (never assign positive probability to the same outcome).

Plain JSD is **not** a metric because it can violate the triangle inequality. Taking the square root fixes that: the **Jensen-Shannon distance**

$$
d_{\mathrm{JS}}(P, Q) = \sqrt{D_{\mathrm{JS}}(P \,\|\, Q)}
$$

is a true metric on discrete probability distributions (Endres and Schindelin, "A new metric for probability distributions", 2003). It satisfies non-negativity, identity of indiscernibles ($d_{\mathrm{JS}}(P, Q) = 0 \iff P = Q$), symmetry, and the triangle inequality $d_{\mathrm{JS}}(P, Q) \le d_{\mathrm{JS}}(P, R) + d_{\mathrm{JS}}(R, Q)$ for all distributions $P, Q, R$.

## The GAN link

In Goodfellow et al., "Generative Adversarial Nets" (2014), a generator distribution $p_g$ tries to fool a discriminator $D(x) \in (0, 1)$ distinguishing real samples from $p_{\text{data}}$. The minimax objective is:

$$
V(D, G) = \mathbb{E}_{x \sim p_{\text{data}}}[\ln D(x)] + \mathbb{E}_{x \sim p_g}[\ln(1 - D(x))]
$$

For fixed $G$, assume $D$ has unconstrained capacity and consider any point $x$ where $p_{\text{data}}(x) + p_g(x) > 0$. Maximizing $a \ln d + b \ln(1 - d)$ over $d \in (0, 1)$ by setting the derivative $a/d - b/(1 - d) = 0$ yields $d^* = a/(a + b)$, so the optimal discriminator is:

$$
D_G^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)}
$$

Plug $D_G^*$ back into $V(D, G)$, write $m(x) = \frac{1}{2}(p_{\text{data}}(x) + p_g(x))$, and pull out $\ln(1/2)$ from both terms:

$$
V(D_G^*, G) = 2 D_{\mathrm{JS}}(p_{\text{data}} \,\|\, p_g) - \ln 4
$$

Here $D_{\mathrm{JS}}$ is measured in nats. The global minimum is $-\ln 4 \approx -1.386$ nats, achieved if and only if $p_g = p_{\text{data}}$. When supports are disjoint, $D_{\mathrm{JS}} = \ln 2$ and $V(D_G^*, G) = 0$ flatly, giving weak gradients near the optimal discriminator. That motivates alternatives such as [optimal transport and Wasserstein distance](/courses/math/optimal-transport-and-wasserstein).

## Perplexity as exponentiated cross-entropy

Language models report **perplexity** ($\mathrm{PPL}$) instead of raw cross-entropy because it reads like a number of choices. Given a token sequence $w_1, \dots, w_T$ and model probabilities $q$, perplexity is the exponentiated average cross-entropy:

$$
\mathrm{PPL} = \exp\!\left(-\frac{1}{T} \sum_{t=1}^{T} \ln q(w_t \mid w_{<t})\right) = \exp(\bar{\ell}) = 2^{\bar{\ell}_{\text{bits}}}
$$

Here $\bar{\ell}$ is the average negative log-likelihood in nats, and $\bar{\ell}_{\text{bits}} = \bar{\ell} / \ln 2$ is the same average in bits. Because $\exp(\bar{\ell}) = 2^{\bar{\ell}/\ln 2}$, perplexity is **independent of the log base**. Rewriting the sum as a product shows perplexity also equals the inverse geometric mean of the assigned token probabilities: $\left(\prod_t q(w_t \mid w_{<t})\right)^{-1/T}$.

Think of it as an effective branching factor. A uniform model over $V$ words assigns $q = 1/V$ everywhere and has $\mathrm{PPL} = V$. A certain prediction $q = 1$ gives $\mathrm{PPL} = 1$. Lower is better, but perplexity depends on tokenization, so only compare scores computed with the same tokenizer and test set.

## Worked example

Reuse $P = (0.5, 0.3, 0.2)$ and $Q = (0.25, 0.25, 0.5)$ from [KL divergence and maximum likelihood](/courses/math/kl-divergence-and-mle), where $D_{\mathrm{KL}}(P \| Q) = 0.218$ nats and $D_{\mathrm{KL}}(Q \| P) = 0.239$ nats.

1. **Midpoint and JSD.** $M = (0.375, 0.275, 0.35)$. Then $D_{\mathrm{KL}}(P \| M) = 0.058$ nats and $D_{\mathrm{KL}}(Q \| M) = 0.053$ nats. Their average (from unrounded values) is $D_{\mathrm{JS}}(P \| Q) = D_{\mathrm{JS}}(Q \| P) = 0.056$ nats, or $0.080$ bits. The square root is $d_{\mathrm{JS}} = 0.236$ ($\text{nats}^{1/2}$) or $0.283$ ($\text{bits}^{1/2}$).
2. **Disjoint bound and triangle check.** For $A = (1, 0)$, $C = (0.5, 0.5)$, and $B = (0, 1)$, in bits $D_{\mathrm{JS}}(A \| B) = 1.0$, while $D_{\mathrm{JS}}(A \| C) + D_{\mathrm{JS}}(C \| B) = 0.311 + 0.311 = 0.623 < 1.0$, so plain JSD fails the triangle inequality. Taking roots gives $0.558 + 0.558 = 1.116 \ge 1.0$, so $d_{\mathrm{JS}}$ passes.
3. **GAN optimal value.** For $P$ vs $Q$, $D^*(x) = P / (P + Q) = (0.667, 0.545, 0.286)$ and $V(D^*, G) = -1.275 = 2 D_{\mathrm{JS}}(P \| Q) - \ln 4$. When $P = Q$, $V = -1.386$; for disjoint $A$ and $B$, $V = 0.0$.
4. **Perplexity.** Suppose a model assigns probabilities $(0.5, 0.25, 0.5, 0.1)$ to four tokens. The average cross-entropy is $1.269$ nats ($1.830$ bits), so $\mathrm{PPL} = e^{1.269} = 2^{1.830} = 3.557$. In the four-word example from [Information and entropy](/courses/math/information-and-entropy), the model cross-entropy of $1.801$ bits yields $\mathrm{PPL} = 3.484$, slightly above the ideal entropy floor $2^{1.75} = 3.364$.

## Try it in Python

This reproduces every number above.

```python
import numpy as np

def kl_nats(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    return float(np.sum(p[m] * np.log(p[m] / q[m])))

def jsd_nats(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    mid = 0.5 * (p + q)
    return 0.5 * (kl_nats(p, mid) + kl_nats(q, mid))

P = np.array([0.5, 0.3, 0.2])
Q = np.array([0.25, 0.25, 0.5])
M = 0.5 * (P + Q)
j_nats = jsd_nats(P, Q)
print("M:", np.round(M, 3))
print("KL(P||M), KL(Q||M):", round(kl_nats(P, M), 3), round(kl_nats(Q, M), 3))
print("JSD nats, bits:", round(j_nats, 3), round(j_nats / np.log(2), 3))
print("sqrt(JSD) nats, bits:", round(np.sqrt(j_nats), 3), round(np.sqrt(j_nats / np.log(2)), 3))

# Disjoint bound and triangle inequality test in bits
A, C, B = np.array([1.0, 0.0]), np.array([0.5, 0.5]), np.array([0.0, 1.0])
j_ac, j_cb, j_ab = [jsd_nats(u, v) / np.log(2) for u, v in [(A, C), (C, B), (A, B)]]
print("JSD(A,C)+JSD(C,B) vs JSD(A,B):", round(j_ac + j_cb, 3), "vs", round(j_ab, 3))
print("sqrt sum vs sqrt(A,B):", round(np.sqrt(j_ac) + np.sqrt(j_cb), 3), "vs", round(np.sqrt(j_ab), 3))

# GAN optimal value check
d_star = P / (P + Q)
v_direct = np.sum(P * np.log(d_star) + Q * np.log(1 - d_star))
print("D*(x):", np.round(d_star, 3))
print("GAN V direct vs formula:", round(v_direct, 3), "vs", round(2 * j_nats - np.log(4), 3))

# Perplexity check
probs = np.array([0.5, 0.25, 0.5, 0.1])
ce_nats = -np.mean(np.log(probs))
ce_bits = -np.mean(np.log2(probs))
print("avg CE nats, bits:", round(ce_nats, 3), round(ce_bits, 3))
print("PPL exp(nats), 2^bits:", round(np.exp(ce_nats), 3), round(2 ** ce_bits, 3))

# Four-word example from information-and-entropy
wp = np.array([0.5, 0.25, 0.125, 0.125])
wq = np.array([0.4, 0.3, 0.2, 0.1])
print("ideal PPL, model PPL:", round(2 ** (-np.sum(wp * np.log2(wp))), 3), round(2 ** (-np.sum(wp * np.log2(wq))), 3))
```

## Where this shows up in AI and LLMs

Perplexity is the most common intrinsic evaluation metric for pretrained language models, since a small change in nats translates into a visible change in effective choices per token. Jensen-Shannon divergence appears when comparing output distributions symmetrically (such as evaluating calibration shifts or model drift without picking a single reference direction), and its metric square root is safe to use inside clustering or nearest-neighbor search over probability histograms. In generative modeling, understanding why optimal discriminators recover JSD explains why original GANs struggled to train when model and data supports did not overlap.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the upper bound of Jensen-Shannon divergence for two discrete distributions?",
      "options": ["Infinity", "ln(2) nats, or 1 bit", "ln(4) nats, or 2 bits", "0.5 nats"],
      "answer": 1,
      "explain": "Because each distribution is compared to the midpoint M = (P + Q)/2, ratios never exceed 2. That caps JSD at ln(2) nats (1 bit), reached when P and Q have disjoint supports."
    },
    {
      "q": "Which function of Jensen-Shannon divergence satisfies the triangle inequality?",
      "options": ["D_JS(P || Q) itself", "2 * D_JS(P || Q)", "D_JS(P || Q) squared", "sqrt(D_JS(P || Q))"],
      "answer": 3,
      "explain": "Plain JSD can fail the triangle inequality, as shown with (1, 0), (0.5, 0.5), and (0, 1) where 0.311 + 0.311 < 1.0. Taking the square root gives a true metric, and 0.558 + 0.558 >= 1.0."
    },
    {
      "q": "In the GAN minimax game, what is V(D*, G) when p_g matches p_data exactly?",
      "options": ["-ln(4) (about -1.386 nats)", "0", "ln(2) (about 0.693 nats)", "1 bit"],
      "answer": 0,
      "explain": "V(D*, G) = 2 * JSD(p_data || p_g) - ln(4). When p_g = p_data, JSD is 0, so the value equals -ln(4). Zero is the upper bound for disjoint distributions."
    },
    {
      "q": "In the worked example, a 4-token sequence has average cross-entropy 1.830 bits (1.269 nats). What is its perplexity?",
      "options": ["1.830", "1.269", "3.557", "4.000"],
      "answer": 2,
      "explain": "Perplexity is 2^(1.830) = exp(1.269) = 3.557, regardless of which log base you used for cross-entropy. The value 4.000 would correspond to a uniform guess over 4 tokens."
    }
  ]
}
```
