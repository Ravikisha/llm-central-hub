---
title: "Optimisers and AdamW"
summary: "Plain gradient descent zigzags on uneven loss surfaces. Momentum, Adam and AdamW each change the update to move more sensibly, and AdamW separates weight decay from the gradient."
---

Gradient descent takes a step downhill, and the step size is set by one learning rate. That works on a smooth bowl. A language model's loss surface is not a smooth bowl. It is steep in some directions and nearly flat in others, so one learning rate either zigzags across the steep direction or crawls along the flat one. Optimisers change the update rule to handle this.

## The picture

Click anywhere in the canvas to start both optimisers from that point. The blue path uses SGD with momentum. The orange path uses Adam. The valley is steep in the vertical direction and gentle in the horizontal one.

```p5
// @title Two optimisers on a narrow valley
// @height 360
// @caption Click to start both optimisers from that point. Watch the blue path zigzag across the valley while the orange path heads down it.
function sketch(p, size) {
  var A = [], B = [];           // paths in model coordinates
  var N = 120;
  var S = 1, cx = 0, cy = 0;
  function run(x0, y0) {
    A = [{ x: x0, y: y0 }]; B = [{ x: x0, y: y0 }];
    // SGD with momentum on f(x, y) = 0.5 * (x*x + 20*y*y)
    var x = x0, y = y0, vx = 0, vy = 0, lr = 0.09, beta = 0.9;
    for (var i = 0; i < N; i++) {
      vx = beta * vx + x;
      vy = beta * vy + 20 * y;
      x -= lr * vx; y -= lr * vy;
      A.push({ x: x, y: y });
    }
    // Adam on the same function
    x = x0; y = y0;
    var m = [0, 0], v = [0, 0], alpha = 0.05, b1 = 0.9, b2 = 0.999, eps = 1e-8;
    for (var t = 1; t <= N; t++) {
      var g = [x, 20 * y];
      for (var j = 0; j < 2; j++) {
        m[j] = b1 * m[j] + (1 - b1) * g[j];
        v[j] = b2 * v[j] + (1 - b2) * g[j] * g[j];
        var mh = m[j] / (1 - Math.pow(b1, t));
        var vh = v[j] / (1 - Math.pow(b2, t));
        if (j === 0) x -= alpha * mh / (Math.sqrt(vh) + eps);
        else y -= alpha * mh / (Math.sqrt(vh) + eps);
      }
      B.push({ x: x, y: y });
    }
  }
  function toPx(q) { return { x: cx + q.x * S, y: cy - q.y * S }; }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
    run(5, 1.2);
  };
  p.mousePressed = function () {
    run((p.mouseX - cx) / S, -(p.mouseY - cy) / S);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    cx = p.width / 2; cy = p.height / 2;
    S = Math.min(p.width, p.height) / 16;
    // contour ellipses of f = c
    p.noFill(); p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    for (var k = 1; k <= 8; k++) {
      var c = k * 1.5;
      p.ellipse(cx, cy, 2 * Math.sqrt(2 * c) * S, 2 * Math.sqrt(2 * c / 20) * S);
    }
    // minimum
    p.noStroke(); p.fill(20, 24, 31); p.circle(cx, cy, 6);
    // paths
    p.noFill(); p.strokeWeight(2);
    p.stroke(36, 70, 216);
    p.beginShape();
    for (var i = 0; i < A.length; i++) { var a = toPx(A[i]); p.vertex(a.x, a.y); }
    p.endShape();
    p.stroke(255, 79, 31);
    p.beginShape();
    for (var j = 0; j < B.length; j++) { var b = toPx(B[j]); p.vertex(b.x, b.y); }
    p.endShape();
    // legend
    p.noStroke(); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.fill(36, 70, 216); p.text("SGD with momentum", 14, 12);
    p.fill(255, 79, 31); p.text("Adam", 14, 32);
    p.fill(110, 118, 129); p.text("Click to restart both from the new point.", 14, p.height - 26);
  };
}
```

The blue path overshoots the valley floor, turns, and overshoots again, because the step that helps in the steep direction is far too big for the gentle one. The orange path does not care how steep the surface is in each direction. It scales each direction by its own recent gradient size, so it reaches the floor and runs along it.

## Momentum: keep moving

Plain SGD uses the current gradient only. Momentum keeps a running velocity $v$ that remembers past gradients. If two steps in a row point the same way, the velocity grows. If they alternate, the velocity cancels out.

$$
v_t = \beta\, v_{t-1} + g_t, \qquad \theta_t = \theta_{t-1} - \eta\, v_t
$$

Here $g_t$ is the gradient at step $t$, $v_t$ is the velocity, $\theta_t$ is the parameter, $\eta$ is the learning rate, and $\beta$ (often 0.9) is how much of the old velocity survives each step.

## Adam: a step size per parameter

Adam keeps two running averages for each parameter. The first, $m$, averages the gradient, like momentum. The second, $v$, averages the squared gradient, which measures how large the gradient usually is for that parameter.

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2
$$

Both averages start at zero, so early on they are biased towards zero. Adam corrects for that:

$$
\hat m_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat v_t = \frac{v_t}{1-\beta_2^t}, \qquad \theta_t = \theta_{t-1} - \eta\, \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}
$$

Here $\hat m_t$ and $\hat v_t$ are the corrected averages, $\beta_1$ and $\beta_2$ are the decay rates (commonly 0.9 and 0.999), and $\epsilon$ is a tiny number, around $10^{-8}$, that prevents division by zero. A parameter with large gradients gets a smaller effective step, and one with small gradients gets a larger one.

## AdamW: decay the weights directly

Weight decay shrinks each weight a little on every step. It is a form of regularisation. In plain Adam, people often add weight decay as an $L_2$ penalty inside the gradient. Adam then rescales that penalty along with the loss gradient, so the shrinkage is no longer uniform. AdamW removes the penalty from the gradient and subtracts the decay straight from the weight:

$$
\theta_t = \theta_{t-1} - \eta \left( \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\, \theta_{t-1} \right)
$$

Here $\lambda$ is the weight decay coefficient. The decay term $\lambda\theta$ is not divided by $\sqrt{\hat v_t}$, so it keeps its intended strength.

## The worked example

Take one scalar parameter with $\theta_0 = 1.0$ and gradient $g_1 = 0.5$ at step $t = 1$. Use $\eta = 0.1$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$ and $\lambda = 0.01$. Start with $m_0 = v_0 = 0$.

Adam's moments:

- $m_1 = 0.9 \times 0 + 0.1 \times 0.5 = 0.05$
- $v_1 = 0.999 \times 0 + 0.001 \times 0.5^2 = 0.00025$
- $\hat m_1 = 0.05 / (1 - 0.9) = 0.5$
- $\hat v_1 = 0.00025 / (1 - 0.999) = 0.25$
- $\hat m_1 / (\sqrt{\hat v_1} + \epsilon) = 0.5 / 0.5 = 1.0$ (the $\epsilon$ changes only the ninth decimal)

Now compare three updates from $\theta_0 = 1.0$:

| Optimiser | Update inside the bracket | New $\theta_1$ |
|---|---|---|
| SGD with momentum ($v_0 = 0$) | $v_1 = 0.5$, so step is $0.5$ | $1.0 - 0.1 \times 0.5 = 0.95$ |
| Adam, no weight decay | $1.0$ | $1.0 - 0.1 \times 1.0 = 0.90$ |
| AdamW | $1.0 + 0.01 \times 1.0 = 1.01$ | $1.0 - 0.1 \times 1.01 = 0.899$ |

Now the surprising case. Suppose you put the decay into the gradient instead, as an $L_2$ penalty. The gradient becomes $g' = 0.5 + 0.01 \times 1.0 = 0.51$. Then $m_1 = 0.051$, $v_1 = 0.001 \times 0.51^2 = 0.0002601$, $\hat m_1 = 0.51$, $\hat v_1 = 0.2601$, and $\sqrt{\hat v_1} = 0.51$. The ratio is exactly 1.0, the step is $0.1$, and $\theta_1 = 0.9$. The decay has vanished from the update, because Adam divided it by its own size. AdamW's $0.899$ is the weight decay that was actually intended.

## Measure it

```python
import math

theta, g = 1.0, 0.5
lr, b1, b2, eps, wd = 0.1, 0.9, 0.999, 1e-8, 0.01
t = 1

# SGD with momentum, first step (velocity starts at 0)
v = 0.9 * 0.0 + g
print(f"SGD momentum: theta = {theta - lr * v:.3f}")

# Adam moments and bias correction
m = (1 - b1) * g
v2 = (1 - b2) * g * g
m_hat = m / (1 - b1 ** t)
v_hat = v2 / (1 - b2 ** t)
ratio = m_hat / (math.sqrt(v_hat) + eps)
print(f"Adam ratio: {ratio:.3f}")
print(f"Adam theta: {theta - lr * ratio:.3f}")

# AdamW: decay applied directly to the weight
print(f"AdamW theta: {theta - lr * (ratio + wd * theta):.3f}")

# Adam with the decay folded into the gradient
g2 = g + wd * theta
m2_hat = ((1 - b1) * g2) / (1 - b1 ** t)
v2_hat = ((1 - b2) * g2 * g2) / (1 - b2 ** t)
print(f"Adam with L2 decay theta: {theta - lr * m2_hat / (math.sqrt(v2_hat) + eps):.3f}")
```

## Where this shows up in LLMs

Almost every large language model is trained with AdamW or a close variant, and the usual weight decay is applied to the weight matrices but not to biases or normalisation scales. The learning rate is usually warmed up over the first few thousand steps and then decayed, because Adam's averages are unreliable before they have seen enough gradients.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, what is the AdamW update for theta when lr is 0.1, the Adam ratio is 1.0, lambda is 0.01 and theta is 1.0?",
      "options": ["0.90", "0.899", "0.95", "1.01"],
      "answer": 1,
      "explain": "The update is lr times (ratio plus lambda times theta), which is 0.1 times 1.01, giving 0.101. Subtracting that from 1.0 gives 0.899. The answer 0.90 is plain Adam with no decay term."
    },
    {
      "q": "Why does AdamW keep weight decay out of the gradient?",
      "options": [
        "Because the decay is always zero",
        "Because Adam would divide the decay by the gradient size, weakening it",
        "Because the learning rate must be zero for decay to work",
        "Because momentum cannot store past gradients"
      ],
      "answer": 1,
      "explain": "Inside the gradient, the decay is rescaled by Adam's per-parameter normaliser, so the shrinkage is no longer the intended size. Applying it directly to the weight keeps it uniform."
    },
    {
      "q": "A parameter's gradients are consistently large. What does Adam do with its step size?",
      "options": [
        "It makes the step larger",
        "It makes the step smaller, because the average squared gradient is large",
        "It ignores the gradient",
        "It sets the step to the learning rate exactly"
      ],
      "answer": 1,
      "explain": "The second moment v grows with large gradients, and the update divides by its square root. The step therefore shrinks. Plain SGD would take a large step instead."
    },
    {
      "q": "In the worked example, why is the bias correction dividing m by 0.1 at step 1?",
      "options": [
        "Because the learning rate is 0.1",
        "Because m starts at zero, so the first average is only 10 percent of the gradient, and 1 minus beta1 is 0.1",
        "Because epsilon is 0.1",
        "Because the gradient is 0.1"
      ],
      "answer": 1,
      "explain": "After one step, m equals (1 minus beta1) times the gradient, so dividing by 1 minus beta1 recovers the gradient. The learning rate and gradient have no part in this correction."
    }
  ]
}
```
