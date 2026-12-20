---
title: "Lab: MoE routing"
summary: "Measure how router skew drives expert load imbalance, auxiliary load-balancing loss, and dropped tokens under a fixed capacity limit."
---

A Mixture-of-Experts (MoE) layer replaces a single large feed-forward network with several smaller expert networks and a learned router. For each token, the router picks only the top-$k$ experts, so the layer stores many parameters while running only a fraction of them per token. When one expert receives slightly higher scores than the rest, it can capture most tokens, starve the other experts, and overflow fixed hardware buffers.

## Hypothesis

Adding a positive bias to one expert's router logit should pull more tokens onto that expert, raise the auxiliary load-balancing loss from $1.0$ toward the number of experts $N$, and cause dropped tokens once that expert exceeds its per-expert capacity limit.

## Interactive experiment

Drag the horizontal slider at the bottom of the sketch to sweep a routing bias $b$ added to Expert 0 from $0.0$ to $2.5$. Watch the four expert bars change height for an illustrative batch of $T = 8$ tokens using top-1 routing and a capacity limit of $C = 3$ tokens per expert (the dashed teal line). Kept tokens appear in blue; tokens above the capacity line appear in orange as dropped.

```p5
// @title MoE expert load and token drops
// @height 360
// @caption Drag the slider to add bias b to Expert 0 and watch load imbalance grow.
function sketch(p, size) {
  var bias = 0.0, dragging = false, N = 4, T = 8, cap = 3, yMax = 8;
  var logits = [
    [1.4, 0.4, 0.2, 0.0], [1.2, 0.5, 0.1, 0.0],
    [0.6, 1.3, 0.2, 0.0], [0.1, 1.5, 0.4, 0.0],
    [0.5, 0.1, 1.4, 0.2], [0.0, 0.2, 1.6, 0.3],
    [0.4, 0.0, 0.2, 1.5], [0.0, 0.3, 0.1, 1.7]
  ];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function evaluate(b) {
    var counts = [0, 0, 0, 0], P = [0, 0, 0, 0];
    var t, i, m, sum, best, exps;
    for (t = 0; t < T; t++) {
      m = -1e9; best = 0;
      for (i = 0; i < N; i++) {
        var z = logits[t][i] + (i === 0 ? b : 0);
        if (z > m) { m = z; best = i; }
      }
      counts[best]++;
      exps = []; sum = 0;
      for (i = 0; i < N; i++) {
        var e = Math.exp(logits[t][i] + (i === 0 ? b : 0) - m);
        exps.push(e); sum += e;
      }
      for (i = 0; i < N; i++) P[i] += (exps[i] / sum) / T;
    }
    var aux = 0, dropped = 0;
    for (i = 0; i < N; i++) {
      aux += (counts[i] / T) * P[i];
      if (counts[i] > cap) dropped += counts[i] - cap;
    }
    return { counts: counts, aux: N * aux, dropped: dropped };
  }
  function updateSlider() {
    var L = 56, R = p.width - 36;
    bias = Math.round(p.constrain((p.mouseX - L) / (R - L), 0, 1) * 25) / 10;
  }
  p.mousePressed = function () {
    if (p.mouseY > p.height - 70 && p.mouseY < p.height - 10) { dragging = true; updateSlider(); }
  };
  p.mouseDragged = function () { if (dragging) updateSlider(); };
  p.mouseReleased = function () { dragging = false; };
  p.draw = function () {
    p.background(250, 250, 251);
    var res = evaluate(bias);
    var L = 56, R = p.width - 36, Ttop = 48, B = p.height - 96;
    function Y(v) { return B - (v / yMax) * (B - Ttop); }
    var g, i, x;
    p.strokeWeight(1);
    for (g = 0; g <= yMax; g += 2) {
      p.stroke(20, 24, 31, 30); p.line(L, Y(g), R, Y(g));
      p.noStroke(); p.fill(110, 118, 129); p.textSize(13);
      p.textAlign(p.RIGHT, p.CENTER); p.text(g, L - 8, Y(g));
    }
    p.stroke(20, 24, 31); p.line(L, B, R, B);
    var slot = (R - L) / N, barW = slot * 0.5;
    for (i = 0; i < N; i++) {
      var cx = L + slot * i + slot / 2;
      var total = res.counts[i], kept = Math.min(total, cap), drop = total - kept;
      p.noStroke();
      if (kept > 0) { p.fill(36, 70, 216); p.rect(cx - barW / 2, Y(kept), barW, B - Y(kept), 3); }
      if (drop > 0) { p.fill(255, 79, 31); p.rect(cx - barW / 2, Y(total), barW, Y(kept) - Y(total), 3); }
      p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.CENTER, p.BOTTOM);
      p.text(total + (drop > 0 ? " (" + drop + " drop)" : ""), cx, Y(total) - 6);
      p.textAlign(p.CENTER, p.TOP); p.text("Expert " + i, cx, B + 8);
    }
    p.stroke(14, 140, 122); p.strokeWeight(2);
    for (x = L; x < R - 6; x += 14) p.line(x, Y(cap), Math.min(x + 8, R), Y(cap));
    p.noStroke(); p.fill(14, 140, 122); p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("Capacity = 3", R, Y(cap) - 4);
    p.fill(20, 24, 31); p.textAlign(p.LEFT, p.TOP);
    p.text("Bias b = " + bias.toFixed(1) + "   Aux loss = " + res.aux.toFixed(3) + "   Dropped = " + res.dropped + " of " + T, L, 16);
    var sy = p.height - 42, sx = L + (bias / 2.5) * (R - L);
    p.stroke(20, 24, 31, 30); p.strokeWeight(4); p.line(L, sy, R, sy);
    p.stroke(14, 140, 122); p.line(L, sy, sx, sy);
    p.noStroke(); p.fill(255, 79, 31); p.circle(sx, sy, 16);
    p.fill(110, 118, 129); p.textAlign(p.LEFT, p.TOP); p.text("0.0 (balanced)", L, sy + 14);
    p.textAlign(p.RIGHT, p.TOP); p.text("2.5 (skewed)", R, sy + 14);
  };
}
```

## The formula

For a batch of $T$ tokens routed across $N$ experts with softmax probabilities $p_{t,i}$ and top-1 routing, define the load fraction $f_i$, the mean probability $P_i$, the auxiliary load-balancing loss $\mathcal{L}_{\text{aux}}$, and the per-expert capacity $C$:

$$
f_i = \frac{1}{T}\sum_{t=1}^{T} \mathbb{1}\{\text{token } t \text{ picks expert } i\}, \qquad P_i = \frac{1}{T}\sum_{t=1}^{T} p_{t,i}
$$

$$
\mathcal{L}_{\text{aux}} = N \sum_{i=1}^{N} f_i P_i, \qquad C = \left\lceil c \cdot \frac{T \cdot k}{N} \right\rceil
$$

Here $\mathbb{1}\{\cdot\}$ equals $1$ when the condition holds and $0$ otherwise, $p_{t,i}$ is the router probability that token $t$ assigns to expert $i$, $k$ is the number of experts selected per token ($k = 1$ here), and $c$ is the capacity factor. When routing is perfectly uniform, every $f_i$ and $P_i$ equals $1/N$, so $\mathcal{L}_{\text{aux}} = 1.0$. As all tokens collapse onto one expert with probability near $1$, $\mathcal{L}_{\text{aux}}$ approaches $N$.

## Worked example

Use the illustrative batch of $T = 8$ tokens and $N = 4$ experts from the sketch, with top-1 routing ($k = 1$) and capacity factor $c = 1.50$. The capacity per expert is $C = \lceil 1.50 \times 8 / 4 \rceil = 3$ tokens.

At $b = 0.0$, each expert wins exactly two tokens, giving counts `[2, 2, 2, 2]` and fractions $f = [0.25, 0.25, 0.25, 0.25]$. The mean probabilities are $P = [0.248, 0.251, 0.252, 0.249]$. Because every $f_i$ is $0.25$ and the probabilities sum to $1$, $\mathcal{L}_{\text{aux}} = 4 \times 0.25 \times 1.0 = 1.000$. No tokens are dropped.

At $b = 0.5$, Expert 0's mean probability rises to $0.338$, while the others fall to $0.219$, $0.222$, and $0.222$. Yet no token crosses a decision boundary, so counts remain `[2, 2, 2, 2]`, $f$ stays uniform, and $\mathcal{L}_{\text{aux}}$ stays exactly $1.000$.

At $b = 1.5$, Expert 0 captures six tokens, leaving counts `[6, 0, 1, 1]` and $f = [0.75, 0.0, 0.125, 0.125]$. Mean probabilities shift to $P = [0.549, 0.145, 0.152, 0.154]$. The auxiliary loss climbs to $4 \times (0.75 \times 0.549 + 0.125 \times 0.152 + 0.125 \times 0.154) \approx 1.801$ (computed with unrounded probabilities). Expert 0 exceeds capacity $3$, so $3$ tokens are dropped.

At $b = 2.5$, Expert 0 takes all eight tokens (`[8, 0, 0, 0]`, $P_0 = 0.751$). The auxiliary loss reaches $3.004$, and $5$ of $8$ tokens are dropped.

## Run the experiment in Python

This script reproduces the 8-token sweep and also checks a seeded 1,000-token batch with capacity factor $c = 1.25$ ($C = 313$).

```python
import numpy as np

logits = np.array([
    [1.4, 0.4, 0.2, 0.0],
    [1.2, 0.5, 0.1, 0.0],
    [0.6, 1.3, 0.2, 0.0],
    [0.1, 1.5, 0.4, 0.0],
    [0.5, 0.1, 1.4, 0.2],
    [0.0, 0.2, 1.6, 0.3],
    [0.4, 0.0, 0.2, 1.5],
    [0.0, 0.3, 0.1, 1.7],
])

N, T, capacity = 4, len(logits), 3

def softmax(z):
    s = z - z.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=1, keepdims=True)

def evaluate(mat, bias, cap):
    shifted = mat.copy()
    shifted[:, 0] += bias
    probs = softmax(shifted)
    counts = np.bincount(probs.argmax(axis=1), minlength=N)
    f = counts / len(mat)
    P = probs.mean(axis=0)
    aux_loss = float(N * np.sum(f * P))
    dropped = int(np.maximum(0, counts - cap).sum())
    return counts, P, aux_loss, dropped

print("Small 8-token batch (capacity = 3):")
for b in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
    counts, P, aux, drop = evaluate(logits, b, capacity)
    print(f"b={b:.1f}: counts={counts.tolist()} P={np.round(P, 3).tolist()} aux={aux:.3f} dropped={drop}")

rng = np.random.default_rng(0)
big_logits = rng.normal(0.0, 1.0, size=(1000, N))
print("\nLarge 1000-token batch (c = 1.25, capacity = 313):")
for b in [0.0, 1.0, 2.0, 3.0]:
    counts, _, aux, drop = evaluate(big_logits, b, 313)
    print(f"b={b:.1f}: counts={counts.tolist()} aux={aux:.3f} dropped={drop} ({100 * drop / 1000:.1f}%)")
```

## Results table to fill in

Drag the slider to $b = 1.0$ and $b = 2.0$ to fill the missing rows, then confirm them against the Python output.

| Bias $b$ | Expert counts `[E0, E1, E2, E3]` | Mean $P_0$ | Aux loss | Dropped tokens | Matches hypothesis? |
|---|---|---|---|---|---|
| 0.0 | `[2, 2, 2, 2]` | 0.248 | 1.000 | 0 | Yes |
| 0.5 | `[2, 2, 2, 2]` | 0.338 | 1.000 | 0 | Partial (no assignment flip) |
| 1.0 | Fill from sketch | Fill from sketch | Fill from sketch | Fill from sketch | Fill in |
| 1.5 | `[6, 0, 1, 1]` | 0.549 | 1.801 | 3 | Yes |
| 2.0 | Fill from sketch | Fill from sketch | Fill from sketch | Fill from sketch | Fill in |
| 2.5 | `[8, 0, 0, 0]` | 0.751 | 3.004 | 5 | Yes |

## What to observe and common mistakes

First, look at $b = 0.5$: the probabilities already skew toward Expert 0, yet the auxiliary loss stays at $1.000$ because the hard token counts $f$ have not moved. Whenever $f_i = 1/N$ for every expert, the sum $\sum_i f_i P_i$ collapses to $1/N$ regardless of how uneven $P$ becomes. Only when tokens actually flip experts does $\mathcal{L}_{\text{aux}}$ notice the imbalance.

Second, notice what happens to dropped tokens. In capacity-limited MoE layers, an overflow token is not deleted from the sentence; it skips the expert feed-forward block and passes through the residual connection unchanged. Still, dropping large fractions of tokens degrades quality, as seen in the 1,000-token run where $b = 2.0$ drops 510 tokens (51.0%). Raising the capacity factor lowers drops, but it also allocates larger padded buffers and slows down execution.

## Where this shows up in LLMs

Large sparse MoE language models rely on routers across dozens of layers and multiple experts per token. Training runs pair the router with either an auxiliary load-balancing loss or dynamic per-expert routing biases so every expert sees steady gradient updates instead of collapsing onto one favorite.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the 8-token worked example, why is the auxiliary loss still 1.000 at b = 0.5 even though P_0 increased to 0.338?",
      "options": [
        "Softmax ignores biases smaller than 1.0",
        "The capacity limit clamps the loss at 1.0",
        "Every expert still receives exactly two tokens, so f_i = 1/4 for all i",
        "Expert 0 dropped its extra tokens before the loss was computed"
      ],
      "answer": 2,
      "explain": "When every hard load fraction f_i equals 1/N, the auxiliary loss equals N * (1/N) * sum(P_i) = 1.0 regardless of P. The loss only rises once token assignments change."
    },
    {
      "q": "With N = 4 experts, what value does the auxiliary load-balancing loss approach if all tokens collapse onto one expert with probability near 1?",
      "options": [
        "4.0",
        "1.0",
        "0.25",
        "0.0"
      ],
      "answer": 0,
      "explain": "If f_0 = 1 and P_0 approaches 1 (with all other entries near 0), then N * sum(f_i * P_i) approaches N = 4.0."
    },
    {
      "q": "In the worked example at b = 1.5 with counts [6, 0, 1, 1] and capacity 3, how many tokens are dropped?",
      "options": [
        "1",
        "3",
        "5",
        "6"
      ],
      "answer": 1,
      "explain": "Only Expert 0 exceeds the capacity of 3, sending 6 - 3 = 3 excess tokens over the limit. Experts 2 and 3 are below capacity."
    },
    {
      "q": "What is the main trade-off of choosing a larger capacity factor c during MoE training?",
      "options": [
        "It reduces the number of experts in the layer",
        "It guarantees the auxiliary loss equals 1.0",
        "It disables residual connections for overflow tokens",
        "It drops fewer tokens but uses more memory and padded compute"
      ],
      "answer": 3,
      "explain": "A higher capacity factor gives each expert a bigger token buffer, reducing drops at the cost of extra memory and wasted computation when experts are underfilled."
    }
  ]
}
```
