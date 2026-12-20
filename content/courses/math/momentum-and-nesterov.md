---
title: "Momentum and Nesterov acceleration"
summary: "Momentum smooths noisy gradients by carrying velocity across steps, and Nesterov acceleration looks ahead before computing the slope to brake earlier."
---

In a narrow valley, plain gradient descent wastes energy. The steep walls push it back and forth across the trench while progress along the flat bottom barely moves. **Momentum** fixes this by keeping a running velocity that cancels opposing zig-zags and adds up consistent slopes. **Nesterov acceleration** takes one step further by checking the slope at where that velocity is about to go.

Drag left and right in the sketch below to change the momentum factor $\beta$ from $0$ to $0.92$. The contour lines show the elongated bowl $L(x, y) = x^2 + 10y^2$ starting at $(2, 1)$ with learning rate $\eta = 0.04$. Watch the three paths over 15 steps: grey is plain gradient descent, cobalt is momentum, and orange is Nesterov.

```p5
// @title GD, momentum and Nesterov on a narrow bowl
// @height 340
// @caption Drag left and right to adjust beta. Notice how Nesterov damps overshoot at high beta.
function sketch(p, size) {
  var beta = 0.7;
  var lr = 0.04;
  var steps = 15;
  var X0 = -0.8, X1 = 2.2, Y0 = -1.1, Y1 = 1.2;
  function inside() {
    return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height;
  }
  function grad(x, y) { return [2 * x, 20 * y]; }
  function sx(x) { return 24 + (x - X0) / (X1 - X0) * (p.width - 48); }
  function sy(y) { return (p.height - 36) - (y - Y0) / (Y1 - Y0) * (p.height - 64); }
  function trace(mode) {
    var x = 2.0, y = 1.0, vx = 0, vy = 0;
    var pts = [[x, y]];
    for (var i = 0; i < steps; i++) {
      var lx = mode === "nes" ? x - lr * beta * vx : x;
      var ly = mode === "nes" ? y - lr * beta * vy : y;
      var b = mode === "gd" ? 0 : beta;
      var g = grad(lx, ly);
      vx = b * vx + g[0];
      vy = b * vy + g[1];
      x = x - lr * vx;
      y = y - lr * vy;
      pts.push([x, y]);
    }
    return pts;
  }
  function drawPath(pts, col, w) {
    p.stroke(col[0], col[1], col[2]);
    p.strokeWeight(w);
    p.noFill();
    p.beginShape();
    for (var i = 0; i < pts.length; i++) p.vertex(sx(pts[i][0]), sy(pts[i][1]));
    p.endShape();
    p.noStroke();
    p.fill(col[0], col[1], col[2]);
    var last = pts[pts.length - 1];
    p.circle(sx(last[0]), sy(last[1]), 8);
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (!inside()) return;
    beta = p.constrain(p.map(p.mouseX, 24, p.width - 24, 0.0, 0.92), 0.0, 0.92);
  };
  p.mousePressed = function () {
    if (!inside()) return;
    beta = p.constrain(p.map(p.mouseX, 24, p.width - 24, 0.0, 0.92), 0.0, 0.92);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    // Contour ellipses x^2 + 10 y^2 = c
    p.noFill();
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    var levels = [0.25, 1, 2.5, 5, 9, 14];
    for (var k = 0; k < levels.length; k++) {
      var rx = Math.sqrt(levels[k]);
      var ry = Math.sqrt(levels[k] / 10);
      var w = (rx * 2) / (X1 - X0) * (p.width - 48);
      var h = (ry * 2) / (Y1 - Y0) * (p.height - 64);
      p.ellipse(sx(0), sy(0), w, h);
    }
    var pGD = trace("gd");
    var pMom = trace("mom");
    var pNes = trace("nes");
    drawPath(pGD, [110, 118, 129], 2);
    drawPath(pMom, [36, 70, 216], 2.5);
    drawPath(pNes, [255, 79, 31], 2.5);
    p.noStroke();
    p.fill(14, 140, 122);
    p.circle(sx(0), sy(0), 9);
    var lm = pMom[steps][0] * pMom[steps][0] + 10 * pMom[steps][1] * pMom[steps][1];
    var ln = pNes[steps][0] * pNes[steps][0] + 10 * pNes[steps][1] * pNes[steps][1];
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("beta = " + beta.toFixed(2) + "   loss at step 15: momentum " + lm.toFixed(3) + ", Nesterov " + ln.toFixed(3), 18, 12);
    p.fill(110, 118, 129);
    p.text("grey: GD   cobalt: momentum   orange: Nesterov   teal: minimum (0, 0)", 18, p.height - 26);
  };
}
```

## The idea

Imagine rolling a heavy ball down the valley. Along the flat $x$ direction, every gradient points left, so successive gradients reinforce each other and the ball speeds up. Along the steep $y$ direction, gradients flip between positive and negative, so successive terms largely cancel.

Plain momentum (often called Polyak's heavy-ball method) has one weakness: when the ball nears the bottom at high speed, it keeps rolling past the valley floor before the flipped slope slows it down.

**Nesterov acceleration** solves this with a simple tweak. Before computing the gradient, it takes a trial hop along the current velocity. If that hop carries the ball past the bottom and up the far wall, the gradient at the lookahead point already pushes backward, acting like a brake.

## The formulas

Using the standard deep-learning convention, **momentum** maintains a velocity vector $\mathbf{v}_t$ starting from $\mathbf{v}_0 = \mathbf{0}$:

$$
\mathbf{v}_t = \beta\, \mathbf{v}_{t-1} + \nabla L(\mathbf{w}_{t-1})
$$

$$
\mathbf{w}_t = \mathbf{w}_{t-1} - \eta\, \mathbf{v}_t
$$

Here $\mathbf{w}_t$ is the parameter vector at step $t$, $\eta$ is the learning rate, $\beta \in [0, 1)$ is the momentum coefficient, and $\nabla L$ is the gradient. When $\beta = 0$, this reduces to plain gradient descent. (Some textbooks write $\mathbf{v}_t = \beta \mathbf{v}_{t-1} + \eta \nabla L$, which folds $\eta$ into $\mathbf{v}_t$ and produces the same sequence of positions when $\eta$ is constant.)

**Nesterov acceleration** evaluates the gradient at a lookahead point $\tilde{\mathbf{w}}_{t-1}$ instead:

$$
\tilde{\mathbf{w}}_{t-1} = \mathbf{w}_{t-1} - \eta \beta\, \mathbf{v}_{t-1}
$$

$$
\mathbf{v}_t = \beta\, \mathbf{v}_{t-1} + \nabla L(\tilde{\mathbf{w}}_{t-1}), \qquad \mathbf{w}_t = \mathbf{w}_{t-1} - \eta\, \mathbf{v}_t
$$

Here $\tilde{\mathbf{w}}_{t-1}$ is where the carried-over velocity would take the parameters on its own. Evaluating the slope there gives early warning whenever momentum is about to overshoot.

## The worked example

Take the bowl $L(x, y) = x^2 + 10y^2$, with gradient $(2x, 20y)$, starting at $\mathbf{w}_0 = (2, 1)$ (loss $14.0$) and $\mathbf{v}_0 = (0, 0)$. Set $\eta = 0.04$ (below the steep curvature limit $1/20 = 0.05$) and $\beta = 0.5$.

**Step 1.** Since $\mathbf{v}_0 = \mathbf{0}$, all three methods compute $\nabla L(2, 1) = (4, 20)$ and step to $\mathbf{w}_1 = (2, 1) - 0.04 \cdot (4, 20) = (1.84, 0.2)$, with loss $3.7856$. Both momentum methods now hold velocity $\mathbf{v}_1 = (4, 20)$.

**Step 2 (Momentum).** At $(1.84, 0.2)$, the gradient is $(3.68, 4.0)$. The velocity becomes $0.5 \cdot (4, 20) + (3.68, 4.0) = (5.68, 14.0)$. Stepping gives $\mathbf{w}_2 = (1.84, 0.2) - 0.04 \cdot (5.68, 14.0) = (1.6128, -0.3600)$. The leftover $y$ velocity drove it past zero to $-0.36$, and loss actually rose briefly to $3.8971$.

**Step 2 (Nesterov).** First look ahead: $\tilde{\mathbf{w}}_1 = (1.84, 0.2) - 0.04 \cdot 0.5 \cdot (4, 20) = (1.76, -0.2)$. Because this point has already crossed $y = 0$, the lookahead gradient is $(3.52, -4.0)$, which already points back up toward zero. Now $\mathbf{v}_2 = 0.5 \cdot (4, 20) + (3.52, -4.0) = (5.52, 6.0)$, landing at $\mathbf{w}_2 = (1.6192, -0.0400)$. Loss drops cleanly to $2.6378$.

| Method | Step 1 loss | Step 2 loss | Step 3 loss | Step 15 loss |
|---|---|---|---|---|
| GD ($\beta = 0$) | 3.7856 | 2.8816 | 2.4261 | 0.3279 |
| Momentum ($\beta = 0.5$) | 3.7856 | 3.8971 | 3.1164 | 0.0081 |
| Nesterov ($\beta = 0.5$) | 3.7856 | 2.6378 | 1.9371 | 0.0183 |

Push $\beta$ higher and Nesterov's advantage stands out clearly. After 15 steps at $\eta = 0.04$:

- With $\beta = 0.7$, momentum finishes at loss $0.0715$, while Nesterov hits $0.0073$, nearly ten times lower.
- With $\beta = 0.9$, momentum finishes at $0.8876$, while Nesterov stays at $0.0920$.

At $\beta = 0.6$, gradient descent needs $36$ steps to fall below loss $0.01$, while momentum needs $13$ and Nesterov needs $12$.

## Try it in Python

This reproduces the step-by-step table, the $\beta$ sweep, and the step count to reach loss below $0.01$.

```python
import numpy as np

def L(w): return float(w[0]**2 + 10.0 * w[1]**2)
def grad(w): return np.array([2.0 * w[0], 20.0 * w[1]])

w0 = np.array([2.0, 1.0])
lr = 0.04

def run(mode, steps, beta=0.5):
    w = w0.copy()
    v = np.zeros(2)
    hist = [L(w)]
    for _ in range(steps):
        look = w - lr * beta * v if mode == "nesterov" else w
        b = 0.0 if mode == "gd" else beta
        v = b * v + grad(look)
        w = w - lr * v
        hist.append(L(w))
    return hist

for mode in ["gd", "momentum", "nesterov"]:
    h = run(mode, 15, beta=0.5)
    print(f"{mode:10s}: s1={h[1]:.4f}, s2={h[2]:.4f}, s3={h[3]:.4f}, s15={h[15]:.4f}")

print("\nLoss at step 15 across beta:")
for b in [0.0, 0.3, 0.5, 0.7, 0.9]:
    print(f"  beta={b:.1f}: momentum={run('momentum', 15, b)[-1]:.4f}, "
          f"nesterov={run('nesterov', 15, b)[-1]:.4f}")

print("\nSteps to reach loss < 0.01 (beta = 0.6):")
for mode in ["gd", "momentum", "nesterov"]:
    h = run(mode, 100, beta=0.6)
    hit = next(i for i, val in enumerate(h) if val < 0.01)
    print(f"  {mode:10s}: step {hit}, loss={h[hit]:.5f}")
```

## Where this shows up in LLMs

Large language models do not compute exact gradients over the full dataset; they compute noisy gradients on mini-batches. An exponential moving average of past gradients, the direct descendant of momentum, acts as the first-moment estimate inside Adam and AdamW (typically with $\beta_1 = 0.9$), smoothing out mini-batch noise while accelerating progress along consistent directions.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example with beta = 0.5, why did momentum's loss briefly rise from 3.7856 to 3.8971 at step 2?",
      "options": [
        "The learning rate increased automatically",
        "The gradient at step 1 was zero",
        "Carried-over velocity pushed y past the valley floor to -0.36",
        "Momentum ignores the x coordinate"
      ],
      "answer": 2,
      "explain": "Because step 1 left a large positive y velocity (20.0), adding half of it to the step 2 gradient carried y well past 0 to -0.36, increasing 10y^2 enough to raise the total loss."
    },
    {
      "q": "Where does Nesterov acceleration evaluate the gradient during step 2?",
      "options": [
        "At the lookahead point w1 - eta * beta * v1",
        "At the starting point w0",
        "At the minimum (0, 0)",
        "Halfway between w0 and w1"
      ],
      "answer": 0,
      "explain": "Evaluating the gradient after applying the momentum hop lets Nesterov detect when it has already crossed the valley floor, so the gradient pushes back before the full step completes."
    },
    {
      "q": "When beta = 0.7 and learning rate is 0.04 in the worked example, how do momentum and Nesterov compare at step 15?",
      "options": [
        "Both give the exact same loss",
        "Momentum reaches a lower loss than Nesterov",
        "Both diverge above loss 100",
        "Nesterov reaches loss 0.0073 versus 0.0715 for momentum"
      ],
      "answer": 3,
      "explain": "At high beta, plain momentum overshoots more heavily (loss 0.0715), while Nesterov's lookahead braking keeps the trajectory tighter and reaches loss 0.0073."
    },
    {
      "q": "What does momentum reduce to when beta = 0?",
      "options": [
        "Newton's method",
        "Plain gradient descent",
        "Stochastic sampling with no updates",
        "AdamW"
      ],
      "answer": 1,
      "explain": "Setting beta = 0 clears the previous velocity term completely, leaving v_t = grad L(w_{t-1}) and the plain gradient descent step."
    }
  ]
}
```
