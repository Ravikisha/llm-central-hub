---
title: "Lab: learning-rate sweep"
summary: "Sweep gradient descent step sizes on a quadratic loss to see slow progress, instant convergence, oscillation, and divergence."
---

Every gradient descent update moves the model weights opposite the slope of the loss. The learning rate controls how far you step each time. Pick it too small and training crawls; pick it too large and the loss explodes.

## Hypothesis

On a simple quadratic bowl, increasing the learning rate from a tiny value should speed up convergence until it hits an exact sweet spot determined by the curvature. Pushing past that optimum should cause the weight to overshoot the bottom and oscillate, and crossing twice the optimum should make both the weight and the loss diverge.

## Interactive experiment

Drag the horizontal slider at the bottom of the sketch to sweep the learning rate $\eta$ from 0.05 to 0.60. The blue curve shows $L(w) = 2w^2$, and the orange dots trace the first four positions starting from $w_0 = 2.0$. Watch the path switch from smooth descent, to a one-step drop, to zig-zag oscillation, to outward explosion.

```p5
// @title Gradient descent step-size sweep
// @height 360
// @caption Drag the slider to change the learning rate eta from 0.05 to 0.60.
function sketch(p, size) {
  var eta = 0.05;
  var dragging = false;
  var w0 = 2.0;
  var steps = 3;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function loss(w) { return 2 * w * w; }
  function grad(w) { return 4 * w; }

  function updateSlider() {
    var L = 56, R = p.width - 40;
    var ratio = p.constrain((p.mouseX - L) / (R - L), 0, 1);
    eta = 0.05 + ratio * 0.55;
  }

  p.mousePressed = function () {
    if (p.mouseY > p.height - 70 && p.mouseY < p.height - 10) {
      dragging = true;
      updateSlider();
    }
  };

  p.mouseDragged = function () {
    if (dragging) updateSlider();
  };

  p.mouseReleased = function () {
    dragging = false;
  };

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 40, T = 46, B = p.height - 92;
    var wMin = -4.2, wMax = 4.2, yMax = 24;
    function X(w) { return L + ((w - wMin) / (wMax - wMin)) * (R - L); }
    function Y(y) { return B - (y / yMax) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 24; g += 6) {
      p.line(L, Y(g), R, Y(g));
      p.noStroke();
      p.fill(110, 118, 129);
      p.textSize(13);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(g, L - 8, Y(g));
      p.stroke(20, 24, 31, 30);
    }
    p.line(X(0), T, X(0), B);
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);

    p.noFill();
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.beginShape();
    for (var w = -3.45; w <= 3.45; w += 0.08) {
      p.vertex(X(w), Y(loss(w)));
    }
    p.endShape();

    var path = [w0];
    var cur = w0;
    var i;
    for (i = 0; i < steps; i++) {
      cur = cur - eta * grad(cur);
      path.push(cur);
    }

    p.stroke(255, 79, 31);
    p.strokeWeight(2);
    for (i = 0; i < path.length - 1; i++) {
      var y1 = p.constrain(loss(path[i]), 0, yMax);
      var y2 = p.constrain(loss(path[i + 1]), 0, yMax);
      p.line(X(p.constrain(path[i], wMin, wMax)), Y(y1), X(p.constrain(path[i + 1], wMin, wMax)), Y(y2));
    }

    p.noStroke();
    for (i = 0; i < path.length; i++) {
      var pw = p.constrain(path[i], wMin, wMax);
      var py = p.constrain(loss(path[i]), 0, yMax);
      p.fill(i === 0 ? p.color(14, 140, 122) : p.color(255, 79, 31));
      p.circle(X(pw), Y(py), i === 0 ? 11 : 9);
    }

    var finalW = path[path.length - 1];
    var finalL = loss(finalW);
    var regime = eta < 0.24 ? "slow descent" : (eta <= 0.26 ? "one-step optimum" : (eta < 0.5 ? "damped oscillation" : "diverging"));
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.textSize(13);
    p.text("eta = " + eta.toFixed(2) + "   w_3 = " + finalW.toFixed(3) + "   L(w_3) = " + finalL.toFixed(3) + "   (" + regime + ")", L, 16);

    var sy = p.height - 42;
    var sx = L + ((eta - 0.05) / 0.55) * (R - L);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(4);
    p.line(L, sy, R, sy);
    p.stroke(14, 140, 122);
    p.line(L, sy, sx, sy);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(sx, sy, 16);
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.TOP);
    p.text("0.05 (crawl)", L, sy + 14);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("0.60 (explode)", R, sy + 14);
  };
}
```

## The formula

We minimise the illustrative quadratic loss $L(w) = 2w^2$, whose derivative is $g(w) = 4w$. Gradient descent updates the weight with:

$$
w_{t+1} = w_t - \eta \, g(w_t) = (1 - 4\eta)\, w_t
$$

Here $w_t$ is the parameter at step $t$, $\eta > 0$ is the learning rate, and $g(w_t)$ is the gradient at $w_t$. The factor $(1 - 4\eta)$ tells you the entire story:

- When $\eta = 0.25$, the factor is $0$, so the algorithm lands on the minimum $w = 0$ in one step.
- When $0 < \eta < 0.25$, the factor is positive and under $1$, producing smooth monotone descent.
- When $0.25 < \eta < 0.50$, the factor is negative with magnitude under $1$, causing sign-flipping oscillation that still converges.
- When $\eta > 0.50$, $|1 - 4\eta| > 1$, so every step moves further away from zero and the loss diverges.

## Worked example

Start at $w_0 = 2.0$, where the initial loss is $L(2.0) = 2 \times 2^2 = 8.000$, and run three gradient steps.

At $\eta = 0.05$, the multiplier is $1 - 4(0.05) = 0.8$. The weights step from $2.000$ to $1.600$, $1.280$, and $1.024$. The losses fall from $8.000$ to $5.120$, $3.277$, and $2.097$.

At $\eta = 0.25$, the multiplier is $1 - 4(0.25) = 0$. Step 1 jumps straight to $w_1 = 0.000$ with loss $0.000$, and stays there on steps 2 and 3.

At $\eta = 0.45$, the multiplier is $1 - 4(0.45) = -0.8$. The weights flip sign each step: $2.000, -1.600, 1.280, -1.024$. Because the loss squares $w$, the loss values match $\eta = 0.05$ exactly ($5.120, 3.277, 2.097$), even though the trajectory bounces across the valley floor.

At $\eta = 0.60$, the multiplier is $1 - 4(0.60) = -1.4$. The weights explode in alternating signs: $2.000, -2.800, 3.920, -5.488$. The losses climb from $8.000$ to $15.680$, $30.733$, and $60.236$.

## Run the experiment in Python

This script runs the four learning rates from the worked example and prints each trajectory.

```python
w0 = 2.0
steps = 3

def loss(w):
    return 2.0 * w * w

def grad(w):
    return 4.0 * w

for eta in [0.05, 0.25, 0.45, 0.60]:
    w = w0
    ws = [round(w, 3)]
    ls = [round(loss(w), 3)]
    for _ in range(steps):
        w = w - eta * grad(w)
        ws.append(round(w, 3))
        ls.append(round(loss(w), 3))
    print(f"eta={eta:.2f}: w={ws} loss={ls}")
```

## Results table to fill in

Drag the slider to $\eta = 0.15$ and $\eta = 0.50$, record the values, and confirm the boundary between convergence and divergence.

| Learning rate $\eta$ | Multiplier $1 - 4\eta$ | $w_3$ | Loss $L(w_3)$ | Behavior |
|---|---|---|---|---|
| 0.05 | 0.80 | 1.024 | 2.097 | Slow descent |
| 0.15 | Fill from sketch | Fill from sketch | Fill from sketch | Fill in |
| 0.25 | 0.00 | 0.000 | 0.000 | One-step optimum |
| 0.45 | -0.80 | -1.024 | 2.097 | Damped oscillation |
| 0.50 | Fill from sketch | Fill from sketch | Fill from sketch | Fill in |
| 0.60 | -1.40 | -5.488 | 60.236 | Diverging |

## What to observe and common mistakes

Look closely at the two transitions in the sketch. Below $\eta = 0.25$, every point stays on the right half of the curve and creeps steadily toward zero. The moment you drag past $0.25$, the trajectory leaps across the valley floor to negative values on the very first step, bouncing back and forth like a ball in a steep bowl.

Notice why debugging solely from a loss curve can mislead you. In this lab, $\eta = 0.05$ and $\eta = 0.45$ print the exact same loss history after every update, yet one approaches smoothly from a single side while the other whipsaws across the minimum. In higher-dimensional training, oscillating along one steep direction often wastes compute and triggers numerical instability once gradients grow noisy.

A common habit is assuming a single learning rate works everywhere. Double the curvature of the loss in Python (for example, change $L(w) = 2w^2$ to $L(w) = 4w^2$ and $g(w) = 8w$) and rerun the same four rates. You will watch the previously safe setting $\eta = 0.45$ suddenly cross the stability limit and diverge. Curvature sets the ceiling for safe step sizes, not habit or guesswork.

## Where this shows up in LLMs

A real neural network is not a single-variable parabola, and its curvature varies wildly across layers and directions. That is why LLM training runs use adaptive optimisers (such as AdamW) alongside a learning-rate schedule: warmup keeps early steps stable when gradients are noisy, and cosine decay shrinks the step size later so weights settle near a flat minimum instead of bouncing across the valley.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "For L(w) = 2w^2 starting at w_0 = 2.0, which learning rate produces a zig-zagging path that still converges?",
      "options": ["0.05", "0.25", "0.45", "0.60"],
      "answer": 2,
      "explain": "At eta = 0.45, the multiplier (1 - 4*eta) is -0.8. The negative sign flips w across zero each step, while magnitude 0.8 shrinks the distance to zero."
    },
    {
      "q": "What is the exact loss after 3 steps with eta = 0.60 in the worked example?",
      "options": ["60.236", "2.097", "15.680", "0.000"],
      "answer": 0,
      "explain": "The multiplier is -1.4, so w_3 = 2.0 * (-1.4)^3 = -5.488 and L(w_3) = 2 * (-5.488)^2 ≈ 60.236."
    },
    {
      "q": "On a 1D quadratic with curvature a (so L'(w) = a*w), what happens at eta = 2/a?",
      "options": [
        "It converges in one step",
        "It oscillates forever between w_0 and -w_0 without shrinking the loss",
        "The gradient becomes zero",
        "It diverges immediately to infinity"
      ],
      "answer": 1,
      "explain": "When eta = 2/a, the multiplier 1 - a*eta equals -1. Each step reflects the weight across the minimum with unchanged magnitude."
    },
    {
      "q": "Why do eta = 0.05 and eta = 0.45 have identical loss values at every step in this lab?",
      "options": [
        "Because they have the same gradient",
        "Because the quadratic minimum is at w = 2",
        "Because floating-point rounding hides the difference",
        "Because their multipliers +0.8 and -0.8 have the same square"
      ],
      "answer": 3,
      "explain": "L(w) = 2w^2 depends only on w^2, so (0.8)^2 = (-0.8)^2 = 0.64 shrinks the loss identically each step."
    }
  ]
}
```
