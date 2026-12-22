---
title: "Probability axioms and joint distributions"
summary: "Probability builds from sample spaces and three axioms to PMFs, PDFs, CDFs, joint tables, conditionals, and independence."
---

An LLM serving system handles prompts of different lengths and responds at different speeds. Saying "a long prompt is usually slower" is vague until you write down the outcomes, assign probabilities that follow consistent rules, and separate overall rates from conditional ones. This lesson sets up that foundation, building from sample spaces to joint distributions and independence.

Drag left and right in the sketch below to blend the table between independent ($0$) and dependent ($1$). Click either row to compare that row's conditional distribution $P(Y \mid X = x)$ in orange with the overall marginal $P(Y)$ in grey. Watch the row and column marginals stay fixed even as dependence changes.

```p5
// @title Joint, marginal and conditional table
// @height 360
// @caption Drag left and right to adjust dependence alpha. Click row X = 0 or X = 1 to inspect its conditional distribution.
function sketch(p, size) {
  var alpha = 1.0;
  var selRow = 0;
  var indep = [[0.20, 0.20, 0.10], [0.20, 0.20, 0.10]];
  var diff = [[0.10, -0.04, -0.06], [-0.10, 0.04, 0.06]];
  var rowLabels = ["X=0 (short)", "X=1 (long)"];
  var colLabels = ["Y=0 (fast)", "Y=1 (med)", "Y=2 (slow)"];
  function layout() {
    var tx = Math.max(92, p.width * 0.16);
    var ty = 78;
    var tw = Math.min(p.width * 0.54, p.width - tx - 120);
    var th = 104;
    return { tx: tx, ty: ty, tw: tw, th: th, cw: tw / 3, ch: th / 2 };
  }
  function cellProb(r, c) { return indep[r][c] + alpha * diff[r][c]; }
  function updateAlpha() {
    var sx = 40, sw = p.width - 80;
    alpha = p.constrain((p.mouseX - sx) / sw, 0.0, 1.0);
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () {
    var g = layout();
    if (p.mouseX >= g.tx && p.mouseX <= g.tx + g.tw &&
        p.mouseY >= g.ty && p.mouseY <= g.ty + g.th) {
      selRow = p.mouseY < g.ty + g.ch ? 0 : 1;
    } else if (p.mouseY >= 0 && p.mouseY <= g.ty - 10) {
      updateAlpha();
    }
  };
  p.mouseDragged = function () { updateAlpha(); };
  p.draw = function () {
    p.background(250, 250, 251);
    var g = layout();
    var sx = 40, sw = p.width - 80, sy = 38;
    p.stroke(20, 24, 31, 30); p.strokeWeight(4);
    p.line(sx, sy, sx + sw, sy);
    p.stroke(36, 70, 216); p.strokeWeight(4);
    p.line(sx, sy, sx + alpha * sw, sy);
    p.noStroke(); p.fill(255, 79, 31);
    p.circle(sx + alpha * sw, sy, 12);
    p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("Dependence alpha = " + alpha.toFixed(2) + (alpha < 0.02 ? " (independent)" : ""), sx, 12);

    var r, c, px, py, val;
    p.textAlign(p.CENTER, p.BOTTOM);
    p.fill(110, 118, 129);
    for (c = 0; c < 3; c++) { p.text(colLabels[c], g.tx + c * g.cw + g.cw / 2, g.ty - 6); }
    p.textAlign(p.RIGHT, p.CENTER);
    for (r = 0; r < 2; r++) {
      if (r === selRow) p.fill(255, 79, 31); else p.fill(110, 118, 129);
      p.text(rowLabels[r], g.tx - 8, g.ty + r * g.ch + g.ch / 2);
    }
    for (r = 0; r < 2; r++) {
      for (c = 0; c < 3; c++) {
        val = cellProb(r, c);
        px = g.tx + c * g.cw; py = g.ty + r * g.ch;
        p.fill(36, 70, 216, Math.round(25 + val * 360));
        p.stroke(20, 24, 31, 30); p.strokeWeight(1);
        p.rect(px, py, g.cw, g.ch);
        p.noStroke();
        if (val > 0.24) p.fill(250, 250, 251); else p.fill(20, 24, 31);
        p.textAlign(p.CENTER, p.CENTER);
        p.text(val.toFixed(2), px + g.cw / 2, py + g.ch / 2);
      }
    }
    p.noFill(); p.stroke(255, 79, 31); p.strokeWeight(2.5);
    p.rect(g.tx, g.ty + selRow * g.ch, g.tw, g.ch);

    // Fixed row marginals P(X)
    var mx = g.tx + g.tw + 14;
    var maxBar = Math.max(40, p.width - mx - 20);
    p.noStroke(); p.textAlign(p.LEFT, p.BOTTOM); p.fill(14, 140, 122);
    p.text("P(X)", mx, g.ty - 6);
    for (r = 0; r < 2; r++) {
      var rp = cellProb(r, 0) + cellProb(r, 1) + cellProb(r, 2);
      p.fill(14, 140, 122);
      p.rect(mx, g.ty + r * g.ch + 16, rp * maxBar, 20);
      p.fill(20, 24, 31); p.textAlign(p.LEFT, p.CENTER);
      p.text(rp.toFixed(2), mx + rp * maxBar + 4, g.ty + r * g.ch + 26);
    }

    // Marginal P(Y) vs conditional P(Y | X = selRow)
    var bTop = g.ty + g.th + 38, bBot = p.height - 34, bH = bBot - bTop;
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(g.tx, bBot, g.tx + g.tw, bBot);
    p.noStroke(); p.textAlign(p.LEFT, p.TOP);
    p.fill(110, 118, 129); p.text("Grey: marginal P(Y)", g.tx, bTop - 22);
    p.fill(255, 79, 31); p.text("Orange: P(Y | X=" + selRow + ")", g.tx + Math.min(160, g.tw * 0.48), bTop - 22);
    var rowSum = cellProb(selRow, 0) + cellProb(selRow, 1) + cellProb(selRow, 2);
    for (c = 0; c < 3; c++) {
      var mp = cellProb(0, c) + cellProb(1, c);
      var cp = cellProb(selRow, c) / rowSum;
      var bx = g.tx + c * g.cw + g.cw * 0.18;
      var bw = g.cw * 0.28;
      p.fill(110, 118, 129, 180);
      p.rect(bx, bBot - (mp / 0.7) * bH, bw, (mp / 0.7) * bH);
      p.fill(255, 79, 31);
      p.rect(bx + bw + 4, bBot - (cp / 0.7) * bH, bw, (cp / 0.7) * bH);
      p.fill(20, 24, 31); p.textAlign(p.CENTER, p.TOP);
      p.text(mp.toFixed(2) + " / " + cp.toFixed(2), g.tx + c * g.cw + g.cw / 2, bBot + 6);
    }
  };
}
```

## Sample spaces

A **sample space** $\Omega$ is the set of all mutually exclusive outcomes of an experiment. For a coin flip, $\Omega = \{\text{H}, \text{T}\}$. For next-token prediction over $V$ tokens, $\Omega$ has size $V$. For latency in seconds, $\Omega = [0, \infty)$.

## Events

An **event** is a subset $A \subseteq \Omega$. In the sketch, "fast response" is $\{(0, 0), (1, 0)\}$. On continuous spaces, not every subset is measurable, so we restrict to a **$\sigma$-algebra** $\mathcal{F}$ containing $\Omega$ and closed under complements ($A^c = \Omega \setminus A$) and countable unions. The triple $(\Omega, \mathcal{F}, P)$ is a **probability space**.

## Kolmogorov's axioms

A function $P:\mathcal{F}\to\mathbb{R}$ is a probability measure if and only if:

1. **Non-negativity:** $P(A)\ge 0$ for all $A\in\mathcal{F}$.
2. **Normalization:** $P(\Omega)=1$.
3. **Countable additivity:** for pairwise disjoint $A_1,A_2,\dots\in\mathcal{F}$, $P(\bigcup_{i=1}^{\infty} A_i)=\sum_{i=1}^{\infty} P(A_i)$.

Here $A_i \cap A_j = \emptyset$ for $i \ne j$. Three rules follow directly: $P(\emptyset)=0$ and $0\le P(A)\le 1$; the complement rule $P(A^c)=1-P(A)$; and inclusion-exclusion $P(A\cup B)=P(A)+P(B)-P(A\cap B)$. Softmax outputs satisfy the finite version of these axioms.

## Random variables

A **random variable** $X:\Omega\to\mathbb{R}$ is a measurable function assigning a real number to each outcome (for example, short prompt to $0$, long prompt to $1$). We write $P(X=x)$ for $P(\{\omega\in\Omega: X(\omega)=x\})$. **Discrete** variables take finite or countable values; **continuous** variables take values on intervals.

## Probability mass and density functions

### Probability mass function (PMF)

For a discrete variable $X$ on $\mathcal{X}$, the **PMF** gives the exact probability of each value:

$$p_X(x)=P(X=x),\qquad p_X(x)\ge 0,\qquad \sum_{x\in\mathcal{X}}p_X(x)=1$$

Here $p_X(x)$ is the probability mass at $x$. An LLM's next-token output is a PMF over its vocabulary.

### Probability density function (PDF)

For a continuous variable $X$, any single point has probability $0$. Its **PDF** $f_X:\mathbb{R}\to[0,\infty)$ integrates over intervals to give probabilities:

$$P(a\le X\le b)=\int_a^b f_X(x)\,dx,\qquad \int_{-\infty}^{\infty}f_X(x)\,dx=1$$

Here $f_X(x)$ is density per unit length, so it may exceed $1$ if total area stays $1$. See [Gaussian distributions](/courses/math/gaussian-distributions) for the normal PDF.

## Cumulative distribution function

The **CDF** is defined for both discrete and continuous variables as:

$$F_X(x)=P(X\le x)$$

Here $x\in\mathbb{R}$ is a threshold. Every CDF is non-decreasing, right-continuous, tends to $0$ as $x\to -\infty$ and $1$ as $x\to\infty$, and gives $P(a<X\le b)=F_X(b)-F_X(a)$. Discrete CDFs jump by $p_X(x)$; continuous CDFs satisfy $f_X(x)=F_X'(x)$ where $f_X$ is continuous. Latency percentiles (like p95) read directly off the CDF.

## Joint, marginal and conditional distributions

### Joint distribution

For two variables $X$ and $Y$ on one probability space, the **joint PMF** is $p_{X,Y}(x,y)=P(X=x,Y=y)$, summing to $1$. In the continuous case, a **joint PDF** $f_{X,Y}(x,y)\ge 0$ integrates over a region $R\subseteq\mathbb{R}^2$ to give $P((X,Y)\in R)$.

### Marginal distribution

Summing or integrating out one variable yields the **marginal distribution** of the other:

$$p_X(x)=\sum_y p_{X,Y}(x,y),\qquad f_X(x)=\int_{-\infty}^{\infty}f_{X,Y}(x,y)\,dy$$

In the sketch, the teal and grey bars show $P(X)$ and $P(Y)$. Latent-variable models sum out hidden states the same way.

### Conditional distribution

When $P(B)>0$, $P(A\mid B)=P(A\cap B)/P(B)$. For variables, provided $p_X(x)>0$ (or $f_X(x)>0$):

$$p_{Y\mid X}(y\mid x)=\frac{p_{X,Y}(x,y)}{p_X(x)},\qquad f_{Y\mid X}(y\mid x)=\frac{f_{X,Y}(x,y)}{f_X(x)}$$

Rearranging gives the **chain rule**: $p_{X,Y}(x,y)=p_{Y\mid X}(y\mid x)\,p_X(x)$. See [Bayes' theorem](/courses/math/bayes-theorem) to reverse a conditional, and [probability and likelihood](/courses/math/probability-and-likelihood) to compare models on fixed data.

## Independence

Events $A,B$ are **independent** ($A\perp B$) iff $P(A\cap B)=P(A)P(B)$. Variables $X,Y$ are independent iff their joint distribution factors (almost everywhere for PDFs):

$$p_{X,Y}(x,y)=p_X(x)\,p_Y(y),\qquad f_{X,Y}(x,y)=f_X(x)\,f_Y(y)$$

When $p_X(x)>0$, this means $p_{Y\mid X}(y\mid x)=p_Y(y)$. Variables are **conditionally independent** given $Z$ ($X\perp Y\mid Z$) if $p_{X,Y\mid Z}(x,y\mid z)=p_{X\mid Z}(x\mid z)\,p_{Y\mid Z}(y\mid z)$ whenever $p_Z(z)>0$. Naive Bayes and Markov chains rely on this structure.

## The worked example

Take illustrative request-log probabilities for prompt length $X\in\{0,1\}$ and latency tier $Y\in\{0,1,2\}$ (the sketch at $\alpha=1$):

| Prompt $X$ | $Y=0$ (fast) | $Y=1$ (medium) | $Y=2$ (slow) | $P(X)$ |
|---|---|---|---|---|
| $X=0$ (short) | $0.30$ | $0.16$ | $0.04$ | $0.50$ |
| $X=1$ (long) | $0.10$ | $0.24$ | $0.16$ | $0.50$ |
| $P(Y)$ | $0.40$ | $0.40$ | $0.20$ | $1.00$ |

- **Event rules:** $P(Y=0\cup Y=2)=0.40+0.20=0.60$ (disjoint); $P(Y\ne 2)=1-0.20=0.80$; $P(X=0\cup Y=0)=0.50+0.40-0.30=0.60$.
- **CDF:** $F_Y(0)=0.40$, $F_Y(1)=0.80$, $F_Y(2)=1.00$.
- **Conditionals:** $P(Y\mid X=0)=(0.60,0.32,0.08)$, $P(Y\mid X=1)=(0.20,0.48,0.32)$, and $P(X=1\mid Y=2)=0.16/0.20=0.80$. Chain rule: $0.32\times 0.50=0.16$.
- **Independence:** $P(X=0)P(Y=0)=0.20\ne 0.30$, so $X$ and $Y$ are dependent.

Continuous PDF: $f_T(t)=2t$ on $[0,1]$ ($0$ elsewhere). Total area is $\int_0^1 2t\,dt=1$, though $f_T(1)=2$. Its CDF is $F_T(t)=t^2$, so $P(0.2\le T\le 0.7)=0.49-0.04=0.45$.

Continuous joint PDF: $f_{U,V}(u,v)=4uv$ on $[0,1]^2$ factors as $(2u)(2v)$, so $U\perp V$ with $P(U\le 0.5, V\ge 0.5)=0.25\times 0.75=0.1875$.

## Try it in Python

This script reproduces every discrete and continuous calculation above.

```python
import numpy as np

joint = np.array([
    [0.30, 0.16, 0.04],
    [0.10, 0.24, 0.16],
])

px = joint.sum(axis=1)
py = joint.sum(axis=0)
print("total sum:", round(float(joint.sum()), 3))
print("P(X):", np.round(px, 3).tolist())
print("P(Y):", np.round(py, 3).tolist())

# Event rules
print("P(Y=0 or Y=2):", round(float(py[0] + py[2]), 3))
print("P(Y != 2):", round(float(1.0 - py[2]), 3))
print("P(X=0 or Y=0):", round(float(px[0] + py[0] - joint[0, 0]), 3))
print("CDF F_Y([0, 1, 2]):", np.round(np.cumsum(py), 3).tolist())

# Conditionals, chain rule, independence
p_y_x0 = joint[0] / px[0]
p_y_x1 = joint[1] / px[1]
print("P(Y | X=0):", np.round(p_y_x0, 3).tolist())
print("P(Y | X=1):", np.round(p_y_x1, 3).tolist())
print("P(X=1 | Y=2):", round(float(joint[1, 2] / py[2]), 3))
print("chain P(X=1, Y=2):", round(float(p_y_x1[2] * px[1]), 3))
indep = np.outer(px, py)
print("indep P(X=0)P(Y=0):", round(float(indep[0, 0]), 3))

# Continuous PDF f(t) = 2t on [0, 1]
t = np.linspace(0.0, 1.0, 10001)
ft = 2.0 * t
trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
mask = (t >= 0.2 - 1e-12) & (t <= 0.7 + 1e-12)
print("cont PDF integral:", round(float(trapz(ft, t)), 4))
print("f(1.0):", round(float(2.0 * 1.0), 3))
print("P(0.2 <= T <= 0.7):", round(float(trapz(ft[mask], t[mask])), 4))

# Continuous joint PDF f(u, v) = 4uv on [0, 1]^2
g = np.linspace(0.0, 1.0, 401)
U, V = np.meshgrid(g, g, indexing="ij")
F_uv = 4.0 * U * V
sub_u = g <= 0.5 + 1e-12
sub_v = g >= 0.5 - 1e-12
p_rect = trapz(trapz(F_uv[np.ix_(sub_u, sub_v)], g[sub_v], axis=1), g[sub_u])
print("joint 2D integral:", round(float(trapz(trapz(F_uv, g, axis=1), g)), 4))
print("P(U<=0.5, V>=0.5):", round(float(p_rect), 4))
```

## Where this shows up in LLMs

Autoregressive language models factor a sequence's joint probability using the chain rule: $P(w_1, \dots, w_n) = \prod_{t=1}^{n} P(w_t \mid w_1, \dots, w_{t-1})$. Each step outputs a discrete PMF over the vocabulary, normalized to satisfy Kolmogorov's axioms. Meanwhile, training assumes mini-batch examples are drawn independently so that batch log-likelihood splits into a simple sum, and evaluation pipelines use CDFs to read tail latency percentiles and top-$p$ (nucleus) sampling thresholds.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why can a continuous PDF f(t) take a value like f(1) = 2.0 without breaking Kolmogorov's axioms?",
      "options": [
        "Continuous variables ignore the normalization axiom",
        "The axioms only apply to Gaussian curves",
        "A PDF is density per unit length, so only its integral over an interval must stay in [0, 1]",
        "The maximum allowed value of any PDF is 2.0"
      ],
      "answer": 2,
      "explain": "For a continuous variable, probabilities are areas under the curve, not heights. A narrow distribution can exceed height 1 as long as it is non-negative and its total integral equals 1."
    },
    {
      "q": "In the worked example table, what is P(X = 1 | Y = 2)?",
      "options": [
        "0.80",
        "0.16",
        "0.32",
        "0.50"
      ],
      "answer": 0,
      "explain": "Divide the joint entry P(X=1, Y=2) = 0.16 by the column marginal P(Y=2) = 0.20 to get 0.80. The value 0.16 is the joint probability, and 0.32 is P(Y=2 | X=1), conditioning in the opposite direction."
    },
    {
      "q": "In the worked example, why are X and Y not independent?",
      "options": [
        "Because the table has two rows and three columns",
        "Because P(X=0) and P(X=1) are equal",
        "Because the total sum is 1.00",
        "Because P(X=0, Y=0) = 0.30 differs from P(X=0)P(Y=0) = 0.20"
      ],
      "answer": 3,
      "explain": "Independence requires P(X=x, Y=y) = P(X=x)P(Y=y) for every pair. Here the joint entry 0.30 is larger than the product 0.50 * 0.40 = 0.20, so prompt length carries information about latency."
    },
    {
      "q": "Which condition is required to define the conditional probability P(A | B) = P(A and B) / P(B)?",
      "options": [
        "A and B must be disjoint",
        "P(B) must be strictly greater than 0",
        "A must be a subset of B",
        "P(A) must equal P(B)"
      ],
      "answer": 1,
      "explain": "The definition divides by P(B), so P(B) > 0 is required. If A and B were disjoint, P(A | B) would simply be 0 whenever P(B) > 0."
    }
  ]
}
```
