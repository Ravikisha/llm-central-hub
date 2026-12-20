---
title: "Learning rate schedules"
summary: "A learning rate schedule warms up gently to avoid early instability, then decays toward zero so training settles neatly into a minimum."
---

A single fixed learning rate forces a compromise. If it is large, the model makes fast progress early but keeps bouncing around the minimum when gradients get noisy. If it is small, training crawls for thousands of steps. A **learning rate schedule** replaces the constant $\eta$ with a function $\eta_t$ that changes over the training step $t$: ramp up slowly at the start, then taper down at the end.

Drag left and right in the sketch below to change the **warmup** length $T_w$ from $0$ to $30$ steps out of $100$. Compare three common decay shapes that start at peak rate $0.001$ and finish near $0.0001$: cosine decay (cobalt), linear decay (muted), and step decay (teal). The orange dot marks the cosine rate at step $55$.

```p5
// @title Warmup and decay schedules over 100 steps
// @height 340
// @caption Drag left and right to change the warmup duration Tw.
function sketch(p, size) {
  var Tw = 10;
  var T = 100;
  var lrMax = 0.001;
  var lrMin = 0.0001;
  function inside() {
    return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height;
  }
  function cosine(t) {
    if (Tw > 0 && t < Tw) return lrMax * (t / Tw);
    var prog = (t - Tw) / Math.max(1, T - Tw);
    return lrMin + 0.5 * (lrMax - lrMin) * (1 + Math.cos(Math.PI * prog));
  }
  function linear(t) {
    if (Tw > 0 && t < Tw) return lrMax * (t / Tw);
    var prog = (t - Tw) / Math.max(1, T - Tw);
    return lrMax - (lrMax - lrMin) * prog;
  }
  function stepDecay(t) {
    if (Tw > 0 && t < Tw) return lrMax * (t / Tw);
    if (t < 50) return lrMax;
    if (t < 75) return lrMax * 0.5;
    return lrMax * 0.25;
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (!inside()) return;
    Tw = Math.round(p.constrain(p.map(p.mouseX, 56, p.width - 24, 0, 30), 0, 30));
  };
  p.mousePressed = function () {
    if (!inside()) return;
    Tw = Math.round(p.constrain(p.map(p.mouseX, 56, p.width - 24, 0, 30), 0, 30));
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 62, R = p.width - 24, Top = 42, B = p.height - 46;
    function X(t) { return L + (t / T) * (R - L); }
    function Y(v) { return B - (v / (lrMax * 1.1)) * (B - Top); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var gy = 0; gy <= 4; gy++) {
      var val = gy * 0.00025;
      p.line(L, Y(val), R, Y(val));
    }
    p.line(X(Tw), Top, X(Tw), B);
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, Top, L, B);
    function drawCurve(fn, col, sw) {
      p.stroke(col[0], col[1], col[2]);
      p.strokeWeight(sw);
      p.noFill();
      p.beginShape();
      for (var t = 0; t <= T; t++) p.vertex(X(t), Y(fn(t)));
      p.endShape();
    }
    drawCurve(stepDecay, [14, 140, 122], 2);
    drawCurve(linear, [110, 118, 129], 2);
    drawCurve(cosine, [36, 70, 216], 2.8);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(X(55), Y(cosine(55)), 11);
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("warmup Tw = " + Tw + " steps   cosine at step 55 = " + cosine(55).toFixed(6), L, 12);
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text("1e-3", L - 8, Y(0.001));
    p.text("5e-4", L - 8, Y(0.0005));
    p.text("0", L - 8, Y(0));
    p.textAlign(p.CENTER, p.TOP);
    for (var tx = 0; tx <= T; tx += 25) p.text(tx, X(tx), B + 6);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("cobalt: cosine   grey: linear   teal: step   orange: step 55", L, p.height - 6);
  };
}
```

## Two phases of a schedule

**Linear warmup.** At the very start of training, model weights are random and adaptive optimizers like Adam have only seen a handful of noisy gradients. Jumping immediately to the peak learning rate can cause large unstable updates before the second moment settles. Warmup starts at $0$ and climbs linearly to the peak rate $\eta_{\max}$ over the first $T_w$ steps.

**Decay.** After warmup, you gradually lower the learning rate toward a small floor $\eta_{\min}$. Early in decay, large steps let the optimizer explore broadly and move quickly across high-loss regions. Late in decay, small steps damp out mini-batch gradient noise so the parameters settle close to the bottom of a valley.

Two smooth shapes are widely used:
- **Linear decay** drops at a constant slope from $\eta_{\max}$ to $\eta_{\min}$.
- **Cosine decay** (introduced in the cosine annealing schedule of Loshchilov and Hutter, "SGDR: Stochastic Gradient Descent with Warm Restarts", 2017) stays near the peak slightly longer, drops fastest in the middle, and levels off gently near the end.
- **Step decay** holds the rate flat, then cuts it abruptly at fixed milestones.

## The formulas

Let $t$ be the current step, $T$ the total number of steps, $T_w$ the warmup length, $\eta_{\max}$ the peak rate, and $\eta_{\min}$ the final floor.

During warmup ($t < T_w$):

$$
\eta_t = \eta_{\max} \cdot \frac{t}{T_w}
$$

After warmup ($t \ge T_w$), define progress $p = (t - T_w) / (T - T_w) \in [0, 1]$. For **linear decay**:

$$
\eta_t = \eta_{\max} - (\eta_{\max} - \eta_{\min})\, p
$$

For **cosine decay**:

$$
\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\,\bigl(1 + \cos(\pi p)\bigr)
$$

Here $p$ runs from $0$ right after warmup to $1$ at the final step. Since $\cos(0) = 1$ and $\cos(\pi) = -1$, the factor $\frac{1}{2}(1 + \cos(\pi p))$ moves smoothly from $1$ down to $0$.

## The worked example

Use $T = 100$ steps, warmup $T_w = 10$, peak $\eta_{\max} = 0.001$, and floor $\eta_{\min} = 0.0001$. For step decay, halve at $t = 50$ and halve again at $t = 75$.

Check step $t = 25$: progress is $p = (25 - 10) / 90 = 1/6$.
- Linear: $0.001 - 0.0009 \times (1/6) = 0.000850$.
- Cosine: $0.0001 + 0.00045 \times (1 + \cos(\pi / 6)) = 0.0001 + 0.00045 \times 1.8660 = 0.000940$.
- Step: still before milestone $50$, so $0.001000$.

Check the midpoint $t = 55$, where $p = 45 / 90 = 0.5$:
- Both linear and cosine hit the exact midpoint $\frac{1}{2}(0.001 + 0.0001) = 0.000550$, because $\cos(\pi/2) = 0$.

| Step $t$ | Cosine | Linear | Step |
|---|---|---|---|
| 0 | 0.000000 | 0.000000 | 0.000000 |
| 5 | 0.000500 | 0.000500 | 0.000500 |
| 10 | 0.001000 | 0.001000 | 0.001000 |
| 25 | 0.000940 | 0.000850 | 0.001000 |
| 55 | 0.000550 | 0.000550 | 0.000500 |
| 85 | 0.000160 | 0.000250 | 0.000250 |
| 100 | 0.000100 | 0.000100 | 0.000250 |

Now test those schedules on a toy noisy quadratic, $L(w) = 0.5 (w - 1)^2$, starting at $w_0 = 5.0$ with Gaussian gradient noise of standard deviation $0.3$ (illustrative values, scaled by $200$ so the peak learning rate is $0.2$). Averaging over $20$ seeded trials of $100$ steps:

- Constant peak ($0.2$): mean final true loss $0.00536$. It drops fast at first, then keeps bouncing because of the gradient noise.
- Constant low ($0.02$): mean final true loss $0.14761$. It never gets close to $w = 1$ in $100$ steps.
- Warmup + cosine: mean final true loss $0.00110$.
- Warmup + linear: mean final true loss $0.00143$.
- Warmup + step: mean final true loss $0.00168$.

Every schedule with warmup and decay beats both constant choices by a clear margin.

## Try it in Python

This reproduces the schedule table and the 20-trial noisy quadratic comparison.

```python
import numpy as np

T, Tw, lr_max, lr_min = 100, 10, 1e-3, 1e-4

def cosine_lr(t):
    if t < Tw:
        return lr_max * (t / Tw)
    p = (t - Tw) / (T - Tw)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + np.cos(np.pi * p))

def linear_lr(t):
    if t < Tw:
        return lr_max * (t / Tw)
    p = (t - Tw) / (T - Tw)
    return lr_max - (lr_max - lr_min) * p

def step_lr(t):
    if t < Tw:
        return lr_max * (t / Tw)
    if t < 50:
        return lr_max
    if t < 75:
        return lr_max * 0.5
    return lr_max * 0.25

print("Schedule table:")
for t in [0, 5, 10, 25, 55, 85, 100]:
    print(f"  t={t:3d}: cosine={cosine_lr(t):.6f}, linear={linear_lr(t):.6f}, step={step_lr(t):.6f}")

def mean_final_loss(fn, trials=20):
    rng = np.random.default_rng(0)
    losses = []
    for _ in range(trials):
        w = 5.0
        for t in range(1, T + 1):
            eta = fn(t) * 200.0
            noise = rng.normal(0.0, 0.3)
            w = w - eta * ((w - 1.0) + noise)
        losses.append(0.5 * (w - 1.0) ** 2)
    return float(np.mean(losses))

print("\nMean final true loss (20 trials, 100 steps):")
for name, fn in [
    ("constant peak (0.2)", lambda t: lr_max),
    ("constant low (0.02)", lambda t: lr_min),
    ("warmup + cosine", cosine_lr),
    ("warmup + linear", linear_lr),
    ("warmup + step", step_lr),
]:
    print(f"  {name:20s}: {mean_final_loss(fn):.5f}")
```

## Where this shows up in LLMs

Large-scale language model pretraining almost always opens with linear warmup (often hundreds to thousands of steps) and follows it with cosine decay down to roughly $10\%$ of the peak learning rate. The main drawback of cosine decay is that you must choose the total step budget $T$ in advance. Teams that want to keep training longer or branch checkpoints often use a warmup-stable-decay (WSD) schedule instead: warm up, hold at the peak rate indefinitely, and run a short decay cooldown before saving a final model.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why do transformer pretraining runs usually begin with a linear warmup instead of starting at the peak learning rate?",
      "options": [
        "To make the loss intentionally increase",
        "To prevent large unstable updates while weights are random and optimizer moment estimates are still warming up",
        "Because cosine cannot be evaluated at t = 0",
        "To save GPU memory during the first epoch"
      ],
      "answer": 1,
      "explain": "At the beginning of training, gradients can spike sharply and Adam's moving averages have seen very little data. Ramping up the step size gradually keeps early updates from destabilizing the network."
    },
    {
      "q": "In the worked example (T = 100, Tw = 10, peak 0.001, floor 0.0001), how do cosine and linear decay compare at t = 25 and t = 55?",
      "options": [
        "Cosine is lower at t = 25 and higher at t = 55",
        "They are equal at both steps",
        "Cosine is higher at t = 25 (0.000940 vs 0.000850), and both equal 0.000550 at t = 55",
        "Step decay is lowest at both steps"
      ],
      "answer": 2,
      "explain": "Cosine stays flatter near the start of decay (0.000940 versus 0.000850 at step 25), crosses linear at the exact midpoint p = 0.5 (step 55, value 0.000550), and then sits lower near the end."
    },
    {
      "q": "In the 20-trial noisy quadratic experiment, why did the constant peak rate (0.2) finish with a higher mean loss than warmup + cosine?",
      "options": [
        "It took too few steps to approach w = 1",
        "Large steps late in training amplified gradient noise and kept w bouncing around the minimum",
        "The peak rate was smaller than 0.02",
        "It diverged to infinity"
      ],
      "answer": 1,
      "explain": "The constant low rate (0.02) suffered from moving too slowly (0.14761). The constant peak rate reached the valley fast, but without decaying down it kept jittering around the bottom (0.00536 versus 0.00110)."
    },
    {
      "q": "What is the main practical limitation of cosine decay when pretraining a language model?",
      "options": [
        "It cannot be used with AdamW",
        "You must pick the total number of training steps T ahead of time",
        "It only works on 1D problems",
        "It requires a non-zero gradient at every step"
      ],
      "answer": 1,
      "explain": "The decay curve depends on the progress fraction p = (t - Tw) / (T - Tw). That makes extending a finished run awkward, which is why warmup-stable-decay schedules are sometimes preferred."
    }
  ]
}
```
