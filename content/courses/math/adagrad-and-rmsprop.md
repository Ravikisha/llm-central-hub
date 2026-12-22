---
title: "AdaGrad and RMSProp"
summary: "AdaGrad and RMSProp scale each parameter's step size using its history of squared gradients, bridging mini-batch SGD and Adam."
---

The previous lesson, [Adaptive optimisers and stochastic gradients](/courses/math/adaptive-optimisers-and-stochastic-gradients), showed how mini-batch sampling trades exactness for speed and introduces noise. Even with clean gradients, different parameters see vastly different magnitudes, so a single global learning rate rarely fits every coordinate. **AdaGrad** and **RMSProp** fix that by rescaling each parameter using its own history of squared gradients, leading directly to [Adam and AdamW](/courses/math/adam-and-adamw-derivation).

Drag left and right in the sketch below to change RMSProp's decay factor $\beta$ from $0.50$ to $0.98$. A single parameter sees a steady gradient of $g = 1$ for 30 steps, except for a short burst of $g = 4$ at steps $10$ through $12$, with learning rate $\eta = 0.1$. Watch the effective step multiplier $\eta / (\sqrt{\text{accum}_t} + \epsilon)$: AdaGrad's cobalt curve drops after the burst and never recovers, while RMSProp's orange curve damps the burst and climbs back toward its steady level at a speed controlled by $\beta$.

```p5
// @title AdaGrad vs RMSProp effective step size
// @height 340
// @caption Drag left and right to change RMSProp decay beta. A burst of g = 4 hits steps 10 to 12.
function sketch(p, size) {
  var beta = 0.9;
  var eta = 0.1;
  var eps = 1e-8;
  var T = 30;
  function inside() {
    return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height;
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (!inside()) return;
    beta = p.constrain(p.map(p.mouseX, 52, p.width - 24, 0.5, 0.98), 0.5, 0.98);
  };
  p.mousePressed = function () {
    if (!inside()) return;
    beta = p.constrain(p.map(p.mouseX, 52, p.width - 24, 0.5, 0.98), 0.5, 0.98);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 52, R = p.width - 24, Top = 46, B = p.height - 44;
    var yMax = 0.35;
    function X(t) { return L + ((t - 1) / (T - 1)) * (R - L); }
    function Y(val) { return B - (Math.min(val, yMax) / yMax) * (B - Top); }

    // Highlight burst steps 10..12
    p.noStroke();
    p.fill(20, 24, 31, 30);
    p.rect(X(10) - 4, Top, X(12) - X(10) + 8, B - Top);

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var gy = 0; gy <= 3; gy++) {
      var yv = gy * 0.1;
      p.line(L, Y(yv), R, Y(yv));
    }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, Top, L, B);

    // Fixed SGD rate reference
    p.stroke(110, 118, 129);
    p.strokeWeight(1.5);
    p.line(X(1), Y(eta), X(T), Y(eta));

    var G = 0, v = 0;
    var ada = [], rms = [];
    for (var t = 1; t <= T; t++) {
      var g = (t >= 10 && t <= 12) ? 4.0 : 1.0;
      G += g * g;
      v = beta * v + (1.0 - beta) * g * g;
      ada.push(eta / (Math.sqrt(G) + eps));
      rms.push(eta / (Math.sqrt(v) + eps));
    }

    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.noFill();
    p.beginShape();
    for (var i = 0; i < T; i++) p.vertex(X(i + 1), Y(ada[i]));
    p.endShape();

    p.stroke(255, 79, 31);
    p.strokeWeight(2.5);
    p.beginShape();
    for (var j = 0; j < T; j++) p.vertex(X(j + 1), Y(rms[j]));
    p.endShape();

    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text(
      "beta = " + beta.toFixed(2) +
      "   step 30 eff. lr: AdaGrad " + ada[T - 1].toFixed(4) +
      ", RMSProp " + rms[T - 1].toFixed(4),
      L, 14
    );
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (var yl = 0; yl <= 3; yl++) {
      p.text((yl * 0.1).toFixed(1), L - 8, Y(yl * 0.1));
    }
    p.textAlign(p.CENTER, p.TOP);
    for (var tx = 1; tx <= T; tx += 5) p.text(tx, X(tx), B + 6);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("cobalt: AdaGrad   orange: RMSProp   grey: SGD eta = 0.10   shaded: burst g = 4", L, p.height - 8);
  };
}
```

## AdaGrad

Sparse features, such as rare tokens versus common words, send large gradients to frequent coordinates and tiny gradients to rare ones. **AdaGrad** (Duchi, Hazan and Singer, "Adaptive Subgradient Methods for Online Learning and Stochastic Optimization", 2011) scales each coordinate separately by accumulating all of its past squared gradients from $G_0 = 0$:

$$
G_t = G_{t-1} + g_t^2, \qquad w_t = w_{t-1} - \frac{\eta}{\sqrt{G_t} + \epsilon}\, g_t.
$$

Here every operation applies elementwise, $g_t$ is the gradient at step $t$, $\eta > 0$ is the base learning rate and $\epsilon > 0$ (commonly $10^{-8}$) prevents division by zero. (Some implementations place $\epsilon$ inside the square root, $\sqrt{G_t + \epsilon}$; both conventions behave almost identically once $G_t \gg \epsilon$.)

Rare coordinates keep small $G_t$, so they retain larger effective learning rates $\eta / (\sqrt{G_t} + \epsilon)$. Frequent coordinates build up large $G_t$, so their steps shrink automatically. The weakness is that $G_t$ can only grow: in long non-convex training runs, the effective learning rate drifts toward zero and progress stalls.

## RMSProp

**RMSProp** replaces AdaGrad's unbounded sum with an exponential moving average (EMA) of squared gradients, so old bursts fade away instead of shrinking the step size forever. Starting from $v_0 = 0$ with decay factor $\beta \in [0, 1)$ (commonly $0.9$ or $0.99$):

$$
v_t = \beta v_{t-1} + (1 - \beta)\, g_t^2, \qquad w_t = w_{t-1} - \frac{\eta}{\sqrt{v_t} + \epsilon}\, g_t.
$$

Here $v_t$ tracks the recent typical size of $g_t^2$ over an effective window of roughly $1 / (1 - \beta)$ steps (about $10$ steps for $\beta = 0.9$, or $100$ steps for $\beta = 0.99$).

Compare the two methods on a constant gradient $g \neq 0$:

- In AdaGrad, $G_t = t g^2$, so the effective step size $\eta / (|g|\sqrt{t})$ decays toward zero like $1 / \sqrt{t}$.
- In RMSProp, $v_t = (1 - \beta^t) g^2 \to g^2$, so the effective step size approaches $\eta / |g|$ and stays steady.

Notice one side effect of starting at $v_0 = 0$: at early steps, $v_t$ is much smaller than $g^2$ (for $\beta = 0.9$, step 1 gives $v_1 = 0.1 g^2$), which makes early steps artificially large. That startup bias is visible in the spike at step 1 in the sketch above.

## Relation to Adam

Adaptive optimisers stack two independent ideas on top of mini-batch SGD: smoothing the *direction* (first moment, covered in [Momentum and Nesterov acceleration](/courses/math/momentum-and-nesterov)) and normalising the *scale* (second moment).

| Optimiser | Direction estimate | Second moment | Bias correction | Weight decay |
|---|---|---|---|---|
| Mini-batch SGD | $g_t$ | none | none | coupled L2 |
| AdaGrad | $g_t$ | sum $G_t$ | none | coupled L2 |
| RMSProp | $g_t$ | EMA $v_t$ | none | coupled L2 |
| Adam | EMA $m_t$ | EMA $v_t$ | $\hat{m}_t, \hat{v}_t$ | coupled L2 |
| AdamW | EMA $m_t$ | EMA $v_t$ | $\hat{m}_t, \hat{v}_t$ | decoupled |

Adding an EMA first moment $m_t$ to RMSProp and correcting the zero-initialisation bias of both $m_t$ and $v_t$ produces Adam. Decoupling weight decay from the gradient scaling yields AdamW. See [Adam and AdamW from first principles](/courses/math/adam-and-adamw-derivation) for the full derivation and bias-correction math.

## The worked example

Run the 30-step burst sequence from the sketch ($\eta = 0.1$, $\beta = 0.9$, $\epsilon = 10^{-8}$, $g = 4.0$ at steps $10$–$12$ and $g = 1.0$ elsewhere):

| Step $t$ | $g_t$ | AdaGrad $G_t$ | AdaGrad eff. lr | RMSProp $v_t$ | RMSProp eff. lr |
|---|---|---|---|---|---|
| 1 | 1.0 | 1.00 | 0.1000 | 0.100 | 0.3162 |
| 9 | 1.0 | 9.00 | 0.0333 | 0.613 | 0.1278 |
| 10 | 4.0 | 25.00 | 0.0200 | 2.151 | 0.0682 |
| 12 | 4.0 | 57.00 | 0.0132 | 4.783 | 0.0457 |
| 15 | 1.0 | 60.00 | 0.0129 | 3.757 | 0.0516 |
| 30 | 1.0 | 75.00 | 0.0115 | 1.568 | 0.0799 |

By step 30, AdaGrad is still stuck at $0.0115$ (just over a third of its step-9 value), whereas RMSProp has bounced back to $0.0799$.

Finally, compare a rare coordinate ($g = 0.1$) and a frequent coordinate ($g = 10.0$) over $10$ constant steps with $\eta = 0.1$. Plain SGD moves $0.1000$ on the rare coordinate versus $10.0000$ on the frequent one (a 100-fold gap). Both AdaGrad ($0.5021$) and RMSProp ($1.7332$) move both coordinates by the exact same distance because dividing by $\sqrt{G_t}$ or $\sqrt{v_t}$ cancels the factor of $100$ in gradient scale.

## Try it in Python

This reproduces the 30-step burst comparison and the rare-versus-frequent coordinate test.

```python
import numpy as np

eta, eps, beta = 0.1, 1e-8, 0.9
grads = [4.0 if 10 <= t <= 12 else 1.0 for t in range(1, 31)]
G, v = 0.0, 0.0
print("=== Effective step size on gradient burst (eta=0.1, beta=0.9) ===")
for t, g in enumerate(grads, start=1):
    G += g * g
    v = beta * v + (1.0 - beta) * g * g
    eff_ada = eta / (np.sqrt(G) + eps)
    eff_rms = eta / (np.sqrt(v) + eps)
    if t in (1, 9, 10, 12, 15, 30):
        print(
            f"  t={t:2d}, g={g:.1f}: AdaGrad G={G:6.2f}, eff_lr={eff_ada:.4f} | "
            f"RMSProp v={v:5.3f}, eff_lr={eff_rms:.4f}"
        )

print("\n=== Rare vs frequent coordinate (10 constant steps, eta=0.1) ===")
for g_val in [0.1, 10.0]:
    G, v, ada_move, rms_move = 0.0, 0.0, 0.0, 0.0
    for _ in range(10):
        G += g_val * g_val
        v = beta * v + (1.0 - beta) * g_val * g_val
        ada_move += (eta / (np.sqrt(G) + eps)) * g_val
        rms_move += (eta / (np.sqrt(v) + eps)) * g_val
    print(
        f"  g={g_val:4.1f}: SGD_move={10*eta*g_val:.4f}, "
        f"AdaGrad_move={ada_move:.4f}, RMSProp_move={rms_move:.4f}"
    )
```

## Where this shows up in LLMs

Inside the transformer, embedding rows for rare tokens, normalisation gains and projection matrices receive very different gradient scales, which is why adaptive second-moment scaling from RMSProp and [AdamW](/courses/math/adam-and-adamw-derivation) dominates modern LLM training.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does AdaGrad's effective learning rate stall during long training runs?",
      "options": [
        "Its accumulator G_t only adds non-negative squared gradients and never decays",
        "Its learning rate is multiplied by 0 after 10 steps",
        "It discards all gradients larger than 1",
        "It divides by the batch size at every step"
      ],
      "answer": 0,
      "explain": "Because G_t = G_{t-1} + g_t^2 is monotonically non-decreasing, eta / (sqrt(G_t) + eps) keeps shrinking. RMSProp fixes this by replacing the sum with an exponential moving average."
    },
    {
      "q": "In the 30-step burst example (eta = 0.1, beta = 0.9), why is RMSProp's effective learning rate 0.3162 at step 1, larger than eta = 0.1?",
      "options": [
        "Because g_1 was 4.0",
        "Because RMSProp doubles eta on odd steps",
        "Because epsilon was set to 0.3",
        "Because v_0 starts at 0, giving v_1 = 0.1 and sqrt(0.1) = 0.3162 in the denominator"
      ],
      "answer": 3,
      "explain": "With v_0 = 0 and beta = 0.9, step 1 only weights g_1^2 = 1 by (1 - 0.9) = 0.1, so 0.1 / sqrt(0.1) = 0.3162. Adam corrects this startup underestimate with bias correction."
    },
    {
      "q": "Which two additions turn RMSProp into Adam (before AdamW's decoupled weight decay)?",
      "options": [
        "Replacing the EMA with a cumulative sum and dropping epsilon",
        "Adding an exponential moving average of gradients (first moment) and bias correction for both moments",
        "Removing the square root and fixing the learning rate to 1",
        "Sampling only one example per epoch"
      ],
      "answer": 1,
      "explain": "Adam combines RMSProp's second moment v_t with a momentum-like first moment m_t and divides both by (1 - beta^t) to remove zero-initialisation bias."
    }
  ]
}
```
