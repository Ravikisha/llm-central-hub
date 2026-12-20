---
title: "Scaling Laws for Neural Language Models"
summary: "Kaplan et al. (2020) showed that language model loss falls smoothly as a power law with parameters, data and compute."
---

Kaplan, McCandlish, Henighan, Brown, Chess, Child, Gray, Radford, Wu and Amodei, "Scaling Laws for Neural Language Models" (2020). Earlier work treated the choice of model depth, width and training recipe as separate tuning puzzles. This paper steps back and measures how cross-entropy loss behaves when you scale a transformer up by orders of magnitude.

## The problem

Building a large language model is expensive, and guessing the right architecture and training size by trial and error stops working at scale. Before this study, teams did not know whether shrinking a loss required clever architectural changes, more data, more parameters, or a delicate balance of depth and width. Without a predictable curve, planning a large training run meant spending compute without knowing what loss to expect at the end.

## The contribution

The paper observes that the test cross-entropy loss of autoregressive transformer language models follows smooth power laws across many orders of magnitude. When a run is not limited by the other two resources, loss drops predictably as a power law in non-embedding parameter count $N$, dataset size $D$, or training compute $C$.

Three practical claims stand out from those fits. First, within wide ranges, architectural details such as depth versus width or the number of attention heads change loss very little compared with overall scale. Second, larger models are more sample-efficient: they reach the same loss after seeing fewer tokens and fewer gradient steps than smaller models. Third, under a fixed compute budget, Kaplan et al. concluded that most of the extra compute should go into making models larger while stopping training well short of convergence. Later work (Chinchilla, Hoffmann et al., 2022) revisited that third claim and found parameters and tokens should grow roughly together.

## The method

Before looking at the formula, drag left and right across the sketch below to change the exponent of an illustrative power law. Notice how steeply the curve drops near the left edge, and how flat it gets as model size $N$ grows. The orange dots mark $N = 16$ and $N = 256$.

```p5
// @title Power-law loss with diminishing returns
// @height 340
// @caption Drag left and right to change the scaling exponent alpha. Larger alpha drops the loss faster.
function sketch(p, size) {
  var alpha = 0.25;
  var nMax = 256;
  var yMax = 4.2;
  var PL = 56, PR = 24, PT = 24, PB = 46;
  function inside() { return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height; }
  function loss(n) { return 4.0 * Math.pow(1.0 / n, alpha); }
  function xOf(n) { return PL + (n / nMax) * (p.width - PL - PR); }
  function yOf(l) { return p.height - PB - (l / yMax) * (p.height - PT - PB); }
  function setAlpha(mx) {
    alpha = p.constrain(p.map(mx, PL, p.width - PR, 0.05, 0.5), 0.05, 0.5);
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { if (inside()) setAlpha(p.mouseX); };
  p.mouseDragged = function () { if (inside()) setAlpha(p.mouseX); };
  p.keyPressed = function () {
    if (!inside()) return;
    if (p.keyCode === p.LEFT_ARROW) { alpha = Math.max(0.05, alpha - 0.01); return false; }
    if (p.keyCode === p.RIGHT_ARROW) { alpha = Math.min(0.5, alpha + 0.01); return false; }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) p.line(PL, yOf(g), p.width - PR, yOf(g));
    p.stroke(20, 24, 31);
    p.line(PL, yOf(0), p.width - PR, yOf(0));
    p.line(PL, PT, PL, yOf(0));
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (var gy = 0; gy <= 4; gy++) p.text(gy.toFixed(0), PL - 8, yOf(gy));
    p.textAlign(p.CENTER, p.TOP);
    var ticks = [1, 64, 128, 192, 256];
    for (var i = 0; i < ticks.length; i++) p.text(ticks[i], xOf(ticks[i]), yOf(0) + 6);
    p.text("relative model size N", (PL + p.width - PR) / 2, yOf(0) + 26);
    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    var px = xOf(1), py = yOf(loss(1));
    for (var n = 2; n <= nMax; n += 2) {
      var nx = xOf(n), ny = yOf(loss(n));
      p.line(px, py, nx, ny);
      px = nx;
      py = ny;
    }
    var l16 = loss(16), l256 = loss(256);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(xOf(16), yOf(l16), 10);
    p.circle(xOf(256), yOf(l256), 10);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("N=16: " + l16.toFixed(2), xOf(16) + 8, yOf(l16) - 4);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("N=256: " + l256.toFixed(2), xOf(256) - 6, yOf(l256) - 10);
    p.fill(36, 70, 216);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("alpha = " + alpha.toFixed(2), p.width - PR, PT + 2);
    p.fill(110, 118, 129);
    p.text("L(N) = 4.0 * (1 / N)^alpha", p.width - PR, PT + 22);
  };
}
```

A power law in one variable has the form

$$
L(N) = \left(\frac{N_c}{N}\right)^{\alpha_N}
$$

Here $L$ is the cross-entropy loss in nats per token, $N$ is the count of non-embedding parameters, $N_c$ is a scale constant with the same units as $N$, and $\alpha_N$ is a positive exponent that controls how fast loss falls. Taking logarithms turns this curve into a straight line:

$$
\log L(N) = -\alpha_N \log N + \alpha_N \log N_c
$$

Because the relationship is linear on log-log axes, each fixed multiplicative jump in $N$ multiplies the loss by a fixed factor. The paper writes matching single-variable power laws for dataset size $D$ and compute $C$, as well as a joint form combining $N$ and $D$ so you can see when either parameters or data becomes the bottleneck.

Training compute for a dense transformer is approximated by $C \approx 6 N D$, where $N$ counts non-embedding parameters and $D$ counts training tokens. Notice the difference in parameter counting compared with some later papers, which include embeddings.

## The worked example

To keep every step exact by hand, use an illustrative toy power law with $L(N) = 4.0 \cdot (1 / N)^{0.25}$, where $N$ is measured relative to a tiny baseline model. Real language-model exponents are much smaller than $0.25$, so real losses fall more slowly than in this toy curve, but the multiplicative logic is identical.

| Relative size $N$ | Calculation | Loss $L(N)$ | Ratio to previous row |
|---|---|---|---|
| 1 | $4.0 \cdot 1^{-0.25}$ | 4.0 | - |
| 16 | $4.0 \cdot 16^{-0.25} = 4.0 / 2$ | 2.0 | 0.5 |
| 256 | $4.0 \cdot 256^{-0.25} = 4.0 / 4$ | 1.0 | 0.5 |
| 4096 | $4.0 \cdot 4096^{-0.25} = 4.0 / 8$ | 0.5 | 0.5 |

Every time you multiply $N$ by 16, the loss is cut in half. Check the log-log slope between $N = 1$ and $N = 16$: $\log_2(16) - \log_2(1) = 4$, while $\log_2(2.0) - \log_2(4.0) = -1$. The slope is $-1 / 4 = -0.25$, which equals $-\alpha$.

Notice the diminishing returns in absolute terms. Jumping from $N = 1$ to $N = 16$ saves $2.0$ points of loss for only $15$ extra units of size. Jumping from $N = 256$ to $N = 4096$ saves just $0.5$ points of loss while adding $3{,}840$ units of size.

For the compute identity, take an illustrative budget of $C = 6 \times 10^{12}$ FLOPs, so $N D = 10^{12}$. A balanced split of $N = 10^{6}$ and $D = 10^{6}$ costs the same compute as a model-heavy split of $N = 10^{7}$ and $D = 10^{5}$.

## Try it in Python

This script reproduces the table, verifies the log-log slope and checks the equal-compute splits.

```python
import numpy as np

alpha = 0.25
L0 = 4.0
sizes = [1, 16, 256, 4096]

losses = [L0 * (1.0 / n) ** alpha for n in sizes]
for i, (n, loss) in enumerate(zip(sizes, losses)):
    ratio = "-" if i == 0 else round(loss / losses[i - 1], 3)
    print("N:", n, "loss:", round(loss, 3), "ratio:", ratio)

# Log-log slope matches -alpha
slope = (np.log2(losses[-1]) - np.log2(losses[0])) / (np.log2(sizes[-1]) - np.log2(sizes[0]))
print("log-log slope:", round(float(slope), 3))

# Equal-compute check: C = 6 * N * D
C = 6e12
for N, D in [(1e6, 1e6), (1e7, 1e5)]:
    print("N:", int(N), "D:", int(D), "6ND == C:", 6 * N * D == C)
```

Running this prints losses `4.0`, `2.0`, `1.0`, `0.5`, each ratio `0.5`, slope `-0.25`, and `True` for both compute splits.

## What to reproduce

Reproducing the full curves requires massive clusters, so run a miniature sweep to see the same linear trend on log-log axes.

1. **Pick a small dataset and tokenizer.** Use a character-level or small subword corpus held fixed across every run.
2. **Train a ladder of sizes.** Train four or five tiny decoder-only transformers where width doubles each step while depth stays fixed, using the same optimizer and enough data that data is not the bottleneck.
3. **Hold out a clean validation set.** Record the lowest validation cross-entropy loss for each model size, plotting $\log L$ against $\log N$.
4. **Fit a line.** Use linear regression on the log-log points to estimate the slope $-\alpha_N$ and test whether a held-out larger size lands near the line.

## Where the paper stops

Empirical power laws describe the scales that were actually measured; extrapolating far past them is a hypothesis, not a proof. The paper also treats data as interchangeable tokens, saying little about data quality, repetition, or downstream reasoning abilities that may jump sharply on specific tasks even when cross-entropy drops smoothly.

Most importantly, the paper's compute-optimal split leaned strongly toward larger models trained on fewer tokens. Later work showed that adjusting the learning-rate schedule length to match the compute budget shifts the optimum significantly toward more training tokens per parameter.

### Where this shows up in LLMs

Before launching a major pretraining run, teams run small scaling sweeps to predict final validation loss and sanity-check architectural tweaks. Power-law thinking also explains why small improvements in data quality or training efficiency often beat ad-hoc architecture changes.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In Kaplan et al. (2020), how does test loss relate to parameters, data and compute when the other factors do not bottleneck training?",
      "options": [
        "It drops as a smooth power law across orders of magnitude",
        "It drops linearly with the number of parameters",
        "It stays flat until a single critical depth is reached",
        "It falls exponentially with dataset size"
      ],
      "answer": 0,
      "explain": "On log-log axes, loss tracks a straight line against parameters, data or compute. Linear or exponential drops do not match the observed diminishing returns."
    },
    {
      "q": "Using the illustrative power law L(N) = 4.0 * (1 / N)^0.25 from the worked example, what is the loss when N increases from 16 to 256?",
      "options": [
        "It stays at 2.0",
        "It drops from 2.0 to 1.0",
        "It drops from 2.0 to 0.5",
        "It drops from 4.0 to 2.0"
      ],
      "answer": 1,
      "explain": "Multiplying N by 16 divides loss by 16^0.25 = 2. Since L(16) = 2.0, L(256) = 1.0. Dropping to 0.5 requires another 16x jump to N = 4096."
    },
    {
      "q": "Why does a power law look like a straight line on log-log axes?",
      "options": [
        "Because cross-entropy loss is always negative",
        "Because the dataset size is capped",
        "Because every model has the same learning rate",
        "Because taking logarithms removes the exponent and turns multiplication into addition"
      ],
      "answer": 3,
      "explain": "Taking logs gives log L = -alpha log N + constant, which is a linear equation with slope -alpha."
    },
    {
      "q": "Which conclusion from Kaplan et al. (2020) was later revised by Chinchilla (2022)?",
      "options": [
        "Whether transformers can model text",
        "Whether larger models are harder to fit in memory",
        "Whether compute should go mainly into larger models rather than growing parameters and tokens together",
        "Whether cross-entropy loss is used to train language models"
      ],
      "answer": 2,
      "explain": "Kaplan et al. favoured much larger models trained on fewer tokens; Chinchilla revisited the compute-optimal trade-off and found parameters and tokens should scale in step."
    }
  ]
}
```
