---
title: "Learning rate schedules and warmup"
summary: "A learning rate schedule warms up gently to protect early steps, then decays smoothly so gradient updates settle into a good minimum."
---

Picking a single learning rate for an entire training run forces an awkward compromise. A rate large enough to move quickly across flat regions can overshoot and blow up early in training, or bounce around a narrow minimum at the end. A rate small enough to stay stable everywhere crawls and wastes compute. A **learning rate schedule** solves this by varying the step size as training progresses.

Drag left and right in the sketch below to change the warmup length, and drag up and down to change the minimum learning rate floor. The cobalt curve shows cosine decay, the teal curve shows linear decay, and the orange dot marks the peak learning rate at the end of warmup.

```p5
// @title Linear warmup with cosine and linear decay
// @height 340
// @caption Drag horizontally for warmup length, vertically for minimum rate floor.
function sketch(p, size) {
  var warmupFrac = 0.15;
  var minFrac = 0.10;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      warmupFrac = p.constrain(p.map(p.mouseX, 56, p.width - 28, 0.02, 0.45), 0.02, 0.45);
      minFrac = p.constrain(p.map(p.mouseY, p.height - 54, 42, 0.0, 0.50), 0.0, 0.50);
    }
  };

  function cosRate(u) {
    if (u <= warmupFrac) { return u / warmupFrac; }
    var prog = (u - warmupFrac) / (1 - warmupFrac);
    return minFrac + 0.5 * (1 - minFrac) * (1 + p.cos(p.PI * prog));
  }

  function linRate(u) {
    if (u <= warmupFrac) { return u / warmupFrac; }
    var prog = (u - warmupFrac) / (1 - warmupFrac);
    return 1 - (1 - minFrac) * prog;
  }

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 58, R = p.width - 26, T = 42, B = p.height - 50;
    function X(u) { return L + u * (R - L); }
    function Y(r) { return B - r * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) {
      var gy = Y(g * 0.25);
      p.line(L, gy, R, gy);
    }
    var wx = X(warmupFrac);
    p.line(wx, T, wx, B);

    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text("1.0", L - 8, Y(1));
    p.text("0.5", L - 8, Y(0.5));
    p.text("0.0", L - 8, Y(0));
    p.textAlign(p.CENTER, p.TOP);
    p.text("0%", X(0), B + 8);
    p.text("50%", X(0.5), B + 8);
    p.text("100%", X(1), B + 8);
    p.text("training progress", (L + R) / 2, B + 26);

    p.noFill();
    p.stroke(14, 140, 122);
    p.strokeWeight(2.5);
    p.beginShape();
    for (var i = 0; i <= 120; i++) {
      var u = i / 120;
      p.vertex(X(u), Y(linRate(u)));
    }
    p.endShape();

    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    p.beginShape();
    for (var j = 0; j <= 120; j++) {
      var v = j / 120;
      p.vertex(X(v), Y(cosRate(v)));
    }
    p.endShape();

    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(wx, Y(1), 10);

    p.textAlign(p.LEFT, p.TOP);
    p.fill(36, 70, 216);
    p.text("Cosine decay", R - 135, T + 8);
    p.fill(14, 140, 122);
    p.text("Linear decay", R - 135, T + 28);

    p.fill(20, 24, 31);
    p.text("Warmup: " + Math.round(warmupFrac * 100) + "%   Floor: " + Math.round(minFrac * 100) + "% of peak", L + 10, 16);
  };
}
```

## Why warmup comes first

At step 1, the network weights are random and the loss surface is often steep in unexpected directions. Taking a full-size step immediately can throw the weights into a saturated region where gradients vanish or explode.

Adaptive optimisers such as Adam add a second reason. They divide each update by a running estimate of gradient magnitude. In the very first steps, that estimate comes from only a few noisy batches, so a single small gradient can make the effective step dangerously large. Starting with a small rate and ramping up linearly over $T_w$ warmup steps gives those running statistics time to settle before the optimiser hits peak speed.

## Common decay shapes

After warmup, training enters a decay phase that reduces the rate from $\eta_{\max}$ down to a floor $\eta_{\min}$ (often zero or $10\%$ of the peak).

- **Cosine decay** drops slowly right after warmup, falls steeply through the middle, and levels off gently near the end. That long, high plateau lets the model explore early while the gentle tail lets weights settle cleanly.
- **Linear decay** lowers the rate by the same amount on every step. It is simple, predictable, and often performs close to cosine decay when the total step budget $T$ is known.
- **Warmup-stable-decay (WSD)** keeps the rate flat after warmup for most of training, then cools down quickly over a short final window. Because the flat phase does not depend on a fixed end step $T$, teams can fork checkpoints to try different cooldown lengths without retraining from scratch.

## The formulas

For total steps $T$, warmup length $T_w$, peak learning rate $\eta_{\max}$, and minimum rate $\eta_{\min}$, **linear warmup** runs for $1 \le t \le T_w$:

$$
\eta_t = \eta_{\max}\,\frac{t}{T_w}
$$

Here $t$ is the current step number and $\eta_t$ is the learning rate applied on step $t$. After warmup ($T_w < t \le T$), **cosine decay** follows:

$$
\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\!\left(\pi\,\frac{t - T_w}{T - T_w}\right)\right)
$$

Here $(t - T_w) / (T - T_w)$ is the decay progress from $0$ to $1$. As progress moves from $0$ to $1$, the cosine term moves smoothly from $+1$ down to $-1$, shifting $\eta_t$ from $\eta_{\max}$ down to $\eta_{\min}$.

For comparison, **linear decay** uses the same progress fraction:

$$
\eta_t = \eta_{\max} - (\eta_{\max} - \eta_{\min})\,\frac{t - T_w}{T - T_w}
$$

Notice that both curves start at $\eta_{\max}$, end at $\eta_{\min}$, and meet at the exact midpoint $(\eta_{\max} + \eta_{\min}) / 2$ halfway through decay.

## The worked example

Consider an illustrative $100$-step schedule ($T = 100$) with $T_w = 10$ warmup steps, peak rate $\eta_{\max} = 0.001$, and floor $\eta_{\min} = 0.0001$. Decay runs across $T - T_w = 90$ steps, so the midpoint is step $t = 55$.

| Step $t$ | Phase | Cosine $\eta_t$ | Linear $\eta_t$ |
|---|---|---|---|
| 1 | Warmup | 0.000100 | 0.000100 |
| 5 | Warmup | 0.000500 | 0.000500 |
| 10 | Peak | 0.001000 | 0.001000 |
| 30 | Early decay | 0.000895 | 0.000800 |
| 55 | Midpoint | 0.000550 | 0.000550 |
| 80 | Late decay | 0.000205 | 0.000300 |
| 100 | End | 0.000100 | 0.000100 |

At step 30, cosine decay still stays higher than linear decay ($0.000895$ versus $0.000800$). At step 80, the positions flip: cosine has already slowed to $0.000205$ while linear is still at $0.000300$.

Now compare schedules on an illustrative 2D bowl $L(x, y) = \frac{1}{2}(x^2 + 25 y^2)$ starting at $(2.0, 2.0)$, where the initial loss is $52.00$. Because the steepest curvature is $25$, a fixed learning rate above $2 / 25 = 0.08$ diverges. Run $100$ gradient descent steps with three settings (using peak $0.085$ and floor $0.0085$ for the schedule):

- Fixed rate $0.085$: final loss explodes to $850{,}108{,}764{,}691.0634$.
- Fixed small rate $0.010$: stays safe (max loss $52.00$), yet ends at loss $0.2680$ because it moves too slowly along $x$.
- Warmup plus cosine decay (peak $0.085$, floor $0.0085$): stays safe (max loss $52.00$) and finishes at loss $0.0001$.

The gentle ramp damps the steep direction early, the high middle rate makes rapid progress along the flat direction, and the low tail settles near zero.

## Try it in Python

This script prints both the schedule table and the 2D bowl comparison.

```python
import numpy as np

T = 100
T_w = 10
eta_max = 0.001
eta_min = 0.0001

def cosine_lr(t):
    if t <= T_w:
        return eta_max * (t / T_w)
    progress = (t - T_w) / (T - T_w)
    return eta_min + 0.5 * (eta_max - eta_min) * (1.0 + np.cos(np.pi * progress))

def linear_lr(t):
    if t <= T_w:
        return eta_max * (t / T_w)
    progress = (t - T_w) / (T - T_w)
    return eta_max - (eta_max - eta_min) * progress

print("step | cosine   | linear")
for t in [1, 5, 10, 30, 55, 80, 100]:
    print(f"{t:>4} | {cosine_lr(t):.6f} | {linear_lr(t):.6f}")

# Illustrative 2D bowl: L(x, y) = 0.5 * (x^2 + 25 * y^2)
# Stability limit for fixed step along y is eta < 2 / 25 = 0.08
def loss_fn(w):
    return 0.5 * (w[0] ** 2 + 25.0 * w[1] ** 2)

def grad_fn(w):
    return np.array([w[0], 25.0 * w[1]])

def run_opt(lr_fn, steps=100, start=(2.0, 2.0)):
    w = np.array(start, dtype=float)
    peak = loss_fn(w)
    for t in range(1, steps + 1):
        w = w - lr_fn(t) * grad_fn(w)
        peak = max(peak, loss_fn(w))
    return loss_fn(w), peak

bowl_max, bowl_min = 0.085, 0.0085
def bowl_cos(t):
    if t <= T_w:
        return bowl_max * (t / T_w)
    progress = (t - T_w) / (T - T_w)
    return bowl_min + 0.5 * (bowl_max - bowl_min) * (1.0 + np.cos(np.pi * progress))

for name, fn in [
    ("fixed 0.085", lambda t: 0.085),
    ("fixed 0.010", lambda t: 0.010),
    ("warmup+cosine", bowl_cos),
]:
    final_l, max_l = run_opt(fn)
    print(f"{name:>14}: final={final_l:.4f}, max={max_l:.2f}")
```

## Where this shows up in LLMs

Large language model pre-training runs almost always combine a short linear warmup with cosine decay down to roughly $10\%$ of the peak learning rate, though warmup-stable-decay has grown popular when teams plan staged training or continual pre-training. Stopping a cosine run early leaves the rate too high, so the decay length must match the token budget. Fine-tuning uses the same warmup pattern with a much smaller peak rate to avoid erasing pre-trained knowledge.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why do training runs with Adam usually start with linear warmup?",
      "options": [
        "To lower memory use on the first batch",
        "To let early noisy gradients and Adam's running moment estimates stabilise before full-size steps",
        "Because gradients are exactly zero at step 1",
        "To disable weight decay permanently"
      ],
      "answer": 1,
      "explain": "Random initial weights and noisy initial moment estimates can make early adaptive updates huge. Warmup keeps initial steps small until those estimates settle."
    },
    {
      "q": "In the worked example (T = 100, T_w = 10, peak 0.001, floor 0.0001), how does cosine decay compare to linear decay at step 30?",
      "options": [
        "Both equal 0.000550",
        "Cosine is lower because it drops faster at the start",
        "Cosine is at the floor 0.000100",
        "Cosine is higher (0.000895 vs 0.000800) because its slope starts flat"
      ],
      "answer": 3,
      "explain": "The curves meet at 0.000550 only at the midpoint (step 55). Earlier, at step 30, cosine decay stays higher than linear decay; after step 55, cosine drops below linear."
    },
    {
      "q": "What is the main operational advantage of warmup-stable-decay (WSD) over cosine decay?",
      "options": [
        "You can branch checkpoints into short cooldowns without choosing the final step budget in advance",
        "It uses no warmup phase at all",
        "It removes the need for a validation set",
        "It doubles the maximum safe learning rate"
      ],
      "answer": 0,
      "explain": "Because cosine decay depends on the total step count T, stopping early leaves the model at a high rate. WSD stays flat so any checkpoint can enter a short cooldown phase later."
    },
    {
      "q": "On the illustrative 2D bowl, why did the fixed rate 0.010 end with much higher loss than warmup plus cosine decay?",
      "options": [
        "It diverged past the stability limit of 0.08",
        "It stayed at loss 52.00 for the whole run",
        "It moved too slowly along the flatter x direction within 100 steps",
        "Its final step added the gradient instead of subtracting it"
      ],
      "answer": 2,
      "explain": "A rate of 0.010 is safe for the steep y axis, but it makes slow progress along the shallow x axis, finishing at 0.2680 instead of 0.0001."
    }
  ]
}
```
