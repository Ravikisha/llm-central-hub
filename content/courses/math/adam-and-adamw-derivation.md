---
title: "Adam and AdamW from first principles"
summary: "Adam adapts each parameter's step size with bias-corrected gradient moments, and AdamW decouples weight decay from that scaling."
---

Plain gradient descent uses one learning rate for every weight, even when some weights receive gradients a thousand times larger than others. Momentum helps smooth directions, but it does not adjust scale. **Adam** solves both problems by tracking a running mean and a running squared size for every parameter, then dividing one by the square root of the other. **AdamW** fixes a subtle bug in how weight decay interacts with that division.

Drag left and right in the sketch below to change the decay factor $\beta$ from $0.50$ to $0.98$. Suppose every step sees the exact same gradient $g = 1$ (so the true squared gradient is $1$), starting from $v_0 = 0$. The grey curve shows the raw moving average $v_t$, which starts far too small. The teal line shows the bias-corrected estimate $\hat{v}_t$, which sits at $1$ from step one.

```p5
// @title Why Adam needs bias correction
// @height 340
// @caption Drag left and right to change beta. Larger beta slows down the raw moving average.
function sketch(p, size) {
  var beta = 0.9;
  var maxT = 25;
  function inside() {
    return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height;
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (!inside()) return;
    beta = p.constrain(p.map(p.mouseX, 48, p.width - 24, 0.5, 0.98), 0.5, 0.98);
  };
  p.mousePressed = function () {
    if (!inside()) return;
    beta = p.constrain(p.map(p.mouseX, 48, p.width - 24, 0.5, 0.98), 0.5, 0.98);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 54, R = p.width - 24, T = 44, B = p.height - 46;
    function X(t) { return L + (t / maxT) * (R - L); }
    function Y(val) { return B - (val / 1.15) * (B - T); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var gy = 0; gy <= 5; gy++) {
      var yv = gy * 0.2;
      p.line(L, Y(yv), R, Y(yv));
    }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);
    // True level = 1.0 (teal)
    p.stroke(14, 140, 122);
    p.strokeWeight(2.5);
    p.line(X(1), Y(1.0), X(maxT), Y(1.0));
    // Raw biased moving average v_t = 1 - beta^t
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.noFill();
    p.beginShape();
    for (var t = 0; t <= maxT; t++) {
      p.vertex(X(t), Y(1.0 - Math.pow(beta, t)));
    }
    p.endShape();
    var v5 = 1.0 - Math.pow(beta, 5);
    var corr5 = 1.0 / v5;
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(X(5), Y(v5), 11);
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("beta = " + beta.toFixed(2) + "   at step 5: raw v = " + v5.toFixed(3) + "   correction factor = " + corr5.toFixed(2) + "x", L, 12);
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text("1.0", L - 8, Y(1.0));
    p.text("0.5", L - 8, Y(0.5));
    p.text("0.0", L - 8, Y(0.0));
    p.textAlign(p.CENTER, p.TOP);
    for (var tx = 0; tx <= maxT; tx += 5) p.text(tx, X(tx), B + 6);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("cobalt: raw v_t (biased toward 0)   teal: bias-corrected v_hat   orange: step 5", L, p.height - 6);
  };
}
```

## Deriving Adam

Adam (Kingma and Ba, "Adam: A Method for Stochastic Optimization", 2015) keeps two exponential moving averages for every parameter, both initialized at zero ($m_0 = 0$, $v_0 = 0$):

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1)\, g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2)\, g_t^2
$$

Here $g_t$ is the gradient at step $t$, $m_t$ is the **first moment** (running mean, similar to momentum), and $v_t$ is the **second moment** (running uncentered variance). The decay rates $\beta_1$ and $\beta_2$ control how long the memory lasts. Standard defaults are $\beta_1 = 0.9$ and $\beta_2 = 0.999$.

Because both averages start at $0$, early estimates are pulled toward zero. Unrolling the recurrence for a constant gradient $g$ gives $m_t = g (1 - \beta_1^t)$ and $v_t = g^2 (1 - \beta_2^t)$. Dividing out those factors removes the startup bias:

$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}
$$

Here $\hat{m}_t$ and $\hat{v}_t$ are the bias-corrected moments. With $\beta_2 = 0.999$, the factor $1 / (1 - \beta_2^t)$ is $1000.0$ at $t = 1$, $200.4$ at $t = 5$, and still $10.503$ at $t = 100$.

The parameter update then divides the smoothed direction by the smoothed magnitude:

$$
w_t = w_{t-1} - \eta\, \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

Here $\eta$ is the learning rate and $\epsilon$ (often $10^{-8}$) prevents division by zero. Because $\hat{m}_t$ and $\sqrt{\hat{v}_t}$ carry the same units as $g_t$, multiplying every gradient by a constant leaves the step size almost unchanged.

## Decoupling weight decay in AdamW

**Weight decay** shrinks weights toward zero to prevent them from growing too large. In plain gradient descent, adding an L2 penalty $\frac{\lambda}{2} w^2$ to the loss adds $\lambda w$ to the gradient, which is identical to multiplying the weight by $(1 - \eta \lambda)$ before stepping.

In Adam, that equivalence breaks. When you add $\lambda w$ to $g_t$, it enters $m_t$ and $v_t$ and gets divided by $\sqrt{\hat{v}_t}$. Parameters with large task gradients receive weak decay, while parameters with tiny gradients receive strong decay.

**AdamW** (Loshchilov and Hutter, "Decoupled Weight Decay Regularization", 2019) computes $m_t$ and $v_t$ using only the task gradient $g_t$, then applies weight decay directly to the parameter:

$$
w_t = (1 - \eta \lambda)\, w_{t-1} - \eta\, \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

Here $\lambda$ is the weight decay coefficient. Every parameter now shrinks by the exact same fraction $\eta \lambda$ per step, regardless of how big its gradient happens to be.

## The worked example

Track a single weight starting at $w_0 = 1.0$, $m_0 = 0$, $v_0 = 0$, with $\eta = 0.1$, $\lambda = 0.1$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, and $\epsilon = 10^{-8}$. Suppose the first two task gradients are $g_1 = 0.5$ and $g_2 = 0.2$.

**Step 1 (AdamW).** The raw moments are $m_1 = 0.1 \times 0.5 = 0.05000$ and $v_1 = 0.001 \times 0.25 = 0.000250$. Dividing by $1 - 0.9 = 0.1$ and $1 - 0.999 = 0.001$ restores $\hat{m}_1 = 0.50000$ and $\hat{v}_1 = 0.25000$. The adaptive step is $0.1 \times 0.5 / 0.5 = 0.10000$. Shrinking $w_0$ by $1 - 0.1 \times 0.1 = 0.99$ and subtracting the step gives $w_1 = 0.99 - 0.10000 = 0.89000$.

**Step 2 (AdamW).** With $g_2 = 0.2$:
- $m_2 = 0.9(0.05) + 0.1(0.2) = 0.06500$, and $\hat{m}_2 = 0.06500 / (1 - 0.81) = 0.34211$.
- $v_2 = 0.999(0.00025) + 0.001(0.04) = 0.000290$, and $\hat{v}_2 = 0.000290 / (1 - 0.998001) = 0.14495$.
- The adaptive step is $0.08986$. With decay, $w_2 = 0.99(0.89) - 0.08986 = 0.79124$.

Compare with **Adam + L2**, which folds $\lambda w_{t-1}$ into the gradient first:

| Method | Step | Effective $g$ | $\hat{m}_t$ | $\hat{v}_t$ | Adaptive step | $w_t$ |
|---|---|---|---|---|---|---|
| AdamW | 1 | 0.500 | 0.50000 | 0.25000 | 0.10000 | 0.89000 |
| AdamW | 2 | 0.200 | 0.34211 | 0.14495 | 0.08986 | 0.79124 |
| Adam + L2 | 1 | 0.600 | 0.60000 | 0.36000 | 0.10000 | 0.90000 |
| Adam + L2 | 2 | 0.290 | 0.43684 | 0.22198 | 0.09272 | 0.80728 |

Notice step 1 of Adam + L2: the weight decay completely vanished because $\hat{m}_1 / \sqrt{\hat{v}_1} = 0.6 / 0.6 = 1$, leaving $w_1 = 0.90000$ instead of $0.89000$.

The gap becomes stark when comparing two coordinates with the same $w_0 = 1.0$:
- At $g = 5.0$, the L2 decay contribution $\eta \lambda w_0 / |g|$ is only $0.0020$, whereas AdamW applies $0.0100$.
- At $g = 0.05$, the L2 decay contribution jumps a hundredfold to $0.2000$, whereas AdamW still applies $0.0100$.
- After five steps with constant gradient, AdamW lands at $w = 0.46089$ for both coordinates, while Adam + L2 lands at $0.50009$ and $0.50436$.

## Try it in Python

This reproduces the two-step table, the bias-correction factors, and the coordinate comparison.

```python
import numpy as np

lr, b1, b2, eps, wd = 0.1, 0.9, 0.999, 1e-8, 0.1
grads = [0.5, 0.2]

def run(coupled_l2=False):
    w, m, v = 1.0, 0.0, 0.0
    label = "Adam + L2" if coupled_l2 else "AdamW"
    print(f"=== {label} ===")
    for t, g_raw in enumerate(grads, start=1):
        g = g_raw + wd * w if coupled_l2 else g_raw
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * g**2
        m_hat = m / (1.0 - b1**t)
        v_hat = v / (1.0 - b2**t)
        step = lr * m_hat / (np.sqrt(v_hat) + eps)
        w = w - step if coupled_l2 else w * (1.0 - lr * wd) - step
        print(f"  t={t}: g={g:.3f}, m_hat={m_hat:.5f}, v_hat={v_hat:.5f}, step={step:.5f}, w={w:.5f}")

run(coupled_l2=False)
run(coupled_l2=True)

print("\nBias correction factors:")
for t in [1, 5, 100]:
    print(f"  t={t:3d}: 1/(1-b1^t)={1/(1-b1**t):.3f}, 1/(1-b2^t)={1/(1-b2**t):.3f}")

print("\nDecay shift at t=1 (w0 = 1.0):")
for g_raw in [5.0, 0.05]:
    l2_shift = lr * wd * 1.0 / (abs(g_raw) + eps)
    aw_shift = lr * wd * 1.0
    print(f"  g={g_raw:.2f}: L2={l2_shift:.4f}, AdamW={aw_shift:.4f}")

print("\nAfter 5 steps with constant gradient (w0 = 1.0):")
for g_raw in [5.0, 0.05]:
    for coupled_l2 in [False, True]:
        w, m, v = 1.0, 0.0, 0.0
        for t in range(1, 6):
            g = g_raw + wd * w if coupled_l2 else g_raw
            m = b1 * m + (1.0 - b1) * g
            v = b2 * v + (1.0 - b2) * g**2
            mh, vh = m / (1.0 - b1**t), v / (1.0 - b2**t)
            step = lr * mh / (np.sqrt(vh) + eps)
            w = w - step if coupled_l2 else w * (1.0 - lr * wd) - step
        tag = "Adam + L2" if coupled_l2 else "AdamW"
        print(f"  g={g_raw:.2f}, {tag}: w5={w:.5f}")
```

## Where this shows up in LLMs

AdamW is the default optimizer for pretraining and fine-tuning modern transformers, typically with $\beta_1 = 0.9$ and $\beta_2$ set to $0.95$ (for shorter memory in large-batch pretraining) or $0.999$. Its biggest cost is memory: storing both $m_t$ and $v_t$ in 32-bit floating point alongside master weights takes far more GPU memory than the model weights themselves, which motivates memory-efficient training setups and sharded optimizer states.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does Adam divide m_t by (1 - beta_1^t) and v_t by (1 - beta_2^t)?",
      "options": [
        "To keep the weights positive",
        "To undo the bias toward zero caused by initializing m_0 and v_0 at 0",
        "To turn the learning rate into a cosine curve",
        "To replace the need for weight decay"
      ],
      "answer": 1,
      "explain": "At early steps, the zero initialization drags both exponential moving averages toward zero. With beta_2 = 0.999, step 1 needs a 1000x factor to recover an unbiased estimate."
    },
    {
      "q": "In the worked example, why did Adam + L2 produce w_1 = 0.90000 at step 1 instead of 0.89000 like AdamW?",
      "options": [
        "Adam + L2 uses a smaller learning rate",
        "AdamW does not subtract the adaptive step at step 1",
        "Adding lambda * w_0 into the gradient made both m_hat and sqrt(v_hat) equal 0.6, cancelling the decay term",
        "Adam + L2 skipped bias correction"
      ],
      "answer": 2,
      "explain": "When coupled into the gradient, lambda * w_0 changes the numerator and denominator identically at step 1, so the step stays exactly lr = 0.1. AdamW applies the 0.99 shrinkage outside the division."
    },
    {
      "q": "How does Adam's coupled L2 penalty treat a parameter with gradient g = 0.05 compared to one with g = 5.0?",
      "options": [
        "It applies the exact same decay shift to both",
        "It applies zero decay to both",
        "It scales the decay shift down on the small-gradient parameter",
        "It scales the decay shift 100 times larger on the small-gradient parameter"
      ],
      "answer": 3,
      "explain": "Dividing lambda * w by the gradient scale gives 0.2000 for g = 0.05 versus 0.0020 for g = 5.0. AdamW applies 0.0100 uniformly to both."
    },
    {
      "q": "Which optimizer memory cost dominates when training a large language model with standard AdamW?",
      "options": [
        "Storing the first and second moment states m and v for every parameter",
        "Storing the token vocabulary list",
        "Storing the scalar learning rate schedule",
        "Storing the previous sentence text"
      ],
      "answer": 0,
      "explain": "AdamW maintains two extra vectors the same size as the entire parameter count, often in 32-bit precision, multiplying memory demand compared to plain SGD."
    }
  ]
}
```
