---
title: "Small language models"
summary: "Small language models trade parameter count for extra training tokens, curated data, and distillation, hitting strong quality inside tight memory and latency budgets."
---

Huge language models hold broad knowledge, yet every generated token has to read billions of weights from memory. That makes them slow and expensive on laptops, phones, or high-volume routing services. Small language models stay in the few-billion-parameter range and recover much of the lost quality through more training tokens, cleaner data, and knowledge distillation.

Drag left and right in the sketch below to raise the distillation temperature $T$. Watch how the teacher's probabilities over the four tokens flatten, exposing the relative ranking among the wrong answers (`Lyon`, `Berlin`, and `Table`).

```p5
// @title How temperature softens teacher probabilities
// @height 340
// @caption Drag left and right to change temperature T from 1.0 to 5.0.
function sketch(p, size) {
  var T = 1.0;
  var tokens = ["Paris", "Lyon", "Berlin", "Table"];
  var logitsT = [4.0, 2.5, 1.5, -1.0];
  var logitsS = [2.5, 1.8, 2.0, -0.5];

  function softmax(xs, temp) {
    var mx = -1e9;
    var i;
    for (i = 0; i < xs.length; i++) {
      var v = xs[i] / temp;
      if (v > mx) { mx = v; }
    }
    var exps = [];
    var s = 0;
    for (i = 0; i < xs.length; i++) {
      var e = Math.exp(xs[i] / temp - mx);
      exps.push(e);
      s += e;
    }
    var out = [];
    for (i = 0; i < exps.length; i++) { out.push(exps[i] / s); }
    return out;
  }

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function updateT() {
    T = p.constrain(p.map(p.mouseX, 30, p.width - 30, 1.0, 5.0), 1.0, 5.0);
  }

  p.mousePressed = function () { updateT(); };
  p.mouseDragged = function () { updateT(); };

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 58, R = p.width - 24, T_top = 56, B = p.height - 56;
    var plotW = R - L;
    var plotH = B - T_top;

    var pT = softmax(logitsT, T);
    var pS = softmax(logitsS, T);

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) {
      var gy = B - (g / 4) * plotH;
      p.line(L, gy, R, gy);
    }

    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T_top, L, B);

    p.noStroke();
    p.textSize(13);
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 4; g++) {
      p.text((g * 0.25).toFixed(2), L - 8, B - (g / 4) * plotH);
    }

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Temperature T = " + T.toFixed(2), L, 16);
    p.fill(110, 118, 129);
    p.text("Higher T exposes how the teacher ranks wrong tokens", L, 34);

    var slotW = plotW / tokens.length;
    var barW = Math.min(44, slotW * 0.30);

    for (var i = 0; i < tokens.length; i++) {
      var cx = L + slotW * (i + 0.5);
      var hT = pT[i] * plotH;
      var hS = pS[i] * plotH;

      p.fill(36, 70, 216);
      p.rect(cx - barW - 3, B - hT, barW, hT);

      p.fill(255, 79, 31);
      p.rect(cx + 3, B - hS, barW, hS);

      p.fill(20, 24, 31);
      p.textAlign(p.CENTER, p.BOTTOM);
      p.text(pT[i].toFixed(2), cx - barW / 2 - 3, B - hT - 4);
      p.text(pS[i].toFixed(2), cx + barW / 2 + 3, B - hS - 4);

      p.fill(110, 118, 129);
      p.textAlign(p.CENTER, p.TOP);
      p.text(tokens[i], cx, B + 8);
    }

    p.textAlign(p.LEFT, p.TOP);
    p.fill(110, 118, 129);
    p.text("Blue: teacher probability   Orange: student probability", L, p.height - 22);
  };
}
```

## The idea

Inference for a decoder model is usually limited by memory bandwidth. Generating one token requires loading every parameter once from memory, so a model with seven times fewer parameters reads seven times fewer bytes per step.

Three main levers let a small model compete far above its parameter count:

- **Overtraining on more tokens.** A compute-optimal training rule balances model size and dataset size for a one-time training budget. When you expect millions of inference calls, it pays to train a *smaller* model on far more tokens than the compute-optimal rule suggests. You spend extra compute once during training and enjoy lower latency and memory forever.
- **Curated data.** Large models can memorize noisy web text and still generalize. Small models run out of capacity fast, so aggressive filtering, deduplication, and clean textbook-style or synthetic examples give a big quality lift per parameter.
- **Knowledge distillation.** A one-hot training label says `Paris` is right and treats `Lyon`, `Berlin`, and `Table` as equally wrong. A larger teacher model knows that `Lyon` is much closer to `Paris` than `Table` is. Training the small student to match the teacher's softened probabilities transfers that hidden structure.

Quantization (storing weights in 8-bit or 4-bit integers instead of 16-bit floats) often follows training to cut memory further.

## The formula

For a single token position with target $y$, teacher logits $z^{\text{teacher}}$, student logits $z^{\text{student}}$, and temperature $T \ge 1$, the knowledge distillation loss is:

$$
\mathcal{L}_{\text{KD}} = \alpha \, T^2 \, D_{\text{KL}}\!\left( p_T^{\text{teacher}} \,\|\, p_T^{\text{student}} \right) + (1 - \alpha) \, \mathcal{L}_{\text{CE}}\!\left( y, p_1^{\text{student}} \right)
$$

where the temperature-scaled softmax probability for token $i$ is $p_T(i) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$.

Here $D_{\text{KL}}(p \| q) = \sum_i p_i \log(p_i / q_i)$ is the Kullback-Leibler divergence measuring how far the student distribution sits from the teacher distribution, $\mathcal{L}_{\text{CE}}$ is the standard cross-entropy loss against the true label at $T = 1$, and $\alpha$ (between 0 and 1) balances soft teacher targets against hard labels. Dividing logits by $T$ shrinks gradients with respect to the logits by $1 / T^2$, so multiplying the KL term by $T^2$ restores the gradient scale.

## The worked example

These numbers are illustrative, chosen to make both trade-offs easy to verify.

### Training budget vs inference memory

Use the standard pretraining compute estimate $C \approx 6 N D$, where $N$ is the parameter count and $D$ is the number of training tokens. Compare two models:

| Model | Parameters $N$ | Tokens $D$ | Approx FLOPs $6ND$ | 16-bit weights (decimal GB) |
|---|---|---|---|---|
| Small | `2B` | `2.0T` | `2.400e+22` | `4.0 GB` |
| Large | `14B` | `0.28T` (`280B`) | `2.352e+22` | `28.0 GB` |

The small model spends nearly the same training compute (`1.02` times as many FLOPs), yet reads `4.0 GB` instead of `28.0 GB` per decoded token in 16-bit precision. That is a 7x reduction in weight memory and memory traffic.

### Temperature-scaled distillation

Take four candidate tokens, `{Paris, Lyon, Berlin, Table}`, with true token `Paris`. The teacher outputs logits `[4.0, 2.5, 1.5, -1.0]`. The student outputs `[2.5, 1.8, 2.0, -0.5]`, so the student currently ranks `Berlin` slightly above `Lyon`. Set $\alpha = 0.7$.

At $T = 1$, the student's probability on `Paris` is `0.464`, giving hard cross-entropy loss $\mathcal{L}_{\text{CE}} = -\ln(0.464) = 0.767$.

| Setting | Teacher probs `(Paris, Lyon, Berlin, Table)` | Student probs `(Paris, Lyon, Berlin, Table)` | $D_{\text{KL}}$ | $T^2 D_{\text{KL}}$ | Total $\mathcal{L}_{\text{KD}}$ |
|---|---|---|---|---|---|
| $T = 1.0$ | `(0.762, 0.170, 0.063, 0.005)` | `(0.464, 0.231, 0.282, 0.023)` | `0.2238` | `0.224` | `0.387` |
| $T = 3.0$ | `(0.448, 0.272, 0.195, 0.085)` | `(0.333, 0.263, 0.282, 0.122)` | `0.0398` | `0.358` | `0.481` |

At $T = 1.0$, `Table` virtually disappears (`0.005`) and `Berlin` gets only `0.063`. At $T = 3.0$, the teacher distribution spreads out so `Lyon` (`0.272`) and `Berlin` (`0.195`) carry meaningful mass, making the student's wrong ordering (`Berlin` above `Lyon`) show up more strongly in the scaled distillation term (`0.358` versus `0.224`).

## Code

This script reproduces the FLOPs comparison, weight memory, and both distillation rows.

```python
import numpy as np


def softmax(x, T=1.0):
    z = x / T
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


# Part A: Pretraining compute C ~ 6 * N * D and 16-bit weight memory
N_small, D_small = 2e9, 2.0e12
N_large, D_large = 14e9, 2.8e11
C_small = 6 * N_small * D_small
C_large = 6 * N_large * D_large
print("C_small (FLOPs):", f"{C_small:.3e}")
print("C_large (FLOPs):", f"{C_large:.3e}")
print("FLOPs ratio small/large:", round(C_small / C_large, 3))
print("fp16 weights small (GB decimal):", round(N_small * 2 / 1e9, 1))
print("fp16 weights large (GB decimal):", round(N_large * 2 / 1e9, 1))

# Part B: Knowledge distillation with temperature T
z_t = np.array([4.0, 2.5, 1.5, -1.0])   # teacher logits
z_s = np.array([2.5, 1.8, 2.0, -0.5])   # student logits
target = 0                              # Paris
alpha = 0.7

p_s1 = softmax(z_s, T=1.0)
ce_loss = float(-np.log(p_s1[target]))
print("hard CE loss (T=1):", round(ce_loss, 3))

for T in [1.0, 3.0]:
    p_t = softmax(z_t, T=T)
    p_s = softmax(z_s, T=T)
    kl = float(np.sum(p_t * np.log(p_t / p_s)))
    kd_term = (T ** 2) * kl
    total = alpha * kd_term + (1 - alpha) * ce_loss
    print(f"T={T}:")
    print("  teacher probs:", np.round(p_t, 3).tolist())
    print("  student probs:", np.round(p_s, 3).tolist())
    print("  KL:", round(kl, 4), "T^2*KL:", round(kd_term, 3), "total KD loss:", round(total, 3))
```

## Where this shows up in LLMs

The distillation rule above comes from *Distilling the Knowledge in a Neural Network* (Hinton, Vinyals, and Dean, 2015). Modern compact language models rely on all three levers together: training well past compute-optimal token counts, filtering and synthesizing focused datasets, and distilling probabilities or reasoning traces from larger teacher models. They power on-device assistants, low-latency classifiers, and fast draft models for speculative decoding.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why do teams often train a small language model on far more tokens than a one-time compute-optimal rule suggests?",
      "options": [
        "Small models cannot use temperature scaling otherwise",
        "Extra training is paid once, while a smaller parameter count lowers inference memory and latency on every request",
        "Small models require larger KV caches than large models",
        "Training FLOPs do not depend on the number of tokens D"
      ],
      "answer": 1,
      "explain": "At serving time, memory bandwidth for loading weights dominates per-token cost. Overtraining invests compute up front so deployment stays cheap. Training FLOPs scale directly with both N and D."
    },
    {
      "q": "In the worked example, why is the KL term multiplied by T squared in the distillation loss?",
      "options": [
        "To prevent the student probabilities from summing to 1",
        "To make the teacher logits match the vocabulary size",
        "To compensate for gradient shrinking caused by dividing logits by T",
        "To cancel out the hard cross-entropy loss when alpha is 0.7"
      ],
      "answer": 2,
      "explain": "Dividing logits by T shrinks the softmax gradient scale by roughly 1 / T^2. Multiplying by T^2 keeps the soft-target gradients balanced against the hard-label loss."
    },
    {
      "q": "Comparing the T = 1.0 and T = 3.0 rows in the worked example, what happened to the teacher's probabilities for the wrong answers?",
      "options": [
        "They rose from tiny fractions to larger values, revealing the order Lyon > Berlin > Table more clearly",
        "They all became exactly equal to 0.25",
        "They dropped to zero",
        "They reversed order so Table became the top token"
      ],
      "answer": 0,
      "explain": "Raising T from 1.0 to 3.0 lifted Lyon from 0.170 to 0.272, Berlin from 0.063 to 0.195, and Table from 0.005 to 0.085, while preserving the teacher's ranking."
    },
    {
      "q": "Using the 6ND estimate in the worked example, how does a 2B model on 2.0T tokens compare with a 14B model on 280B tokens?",
      "options": [
        "The 2B model takes 7x more training FLOPs and 7x more memory",
        "The 2B model uses roughly the same training FLOPs (1.02x) and 7x less 16-bit weight memory",
        "The 14B model uses less weight memory because it trains on fewer tokens",
        "Both models need 28.0 GB of 16-bit weight memory"
      ],
      "answer": 1,
      "explain": "6 * 2B * 2.0T = 2.400e22 FLOPs versus 6 * 14B * 280B = 2.352e22 FLOPs, a ratio of 1.02. Weight memory depends only on parameter count N, so 2B needs 4.0 GB while 14B needs 28.0 GB."
    }
  ]
}
```
