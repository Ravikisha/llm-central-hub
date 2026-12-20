---
title: "Scaling laws"
summary: "Loss often falls as a power law with parameters, data or compute, so two runs let you estimate the slope."
---

Training a large model costs a lot of money, so teams want to know in advance how much better a bigger model will be. Scaling laws answer that question. They fit a simple curve to many small training runs, then extend the curve to a model that nobody has trained yet.

## The picture

Drag any point up or down and watch the fitted line change. Each point is one training run, plotted with model size on the horizontal axis and loss on the vertical axis. Both axes are logarithmic, so a power law becomes a straight line.

```p5
// @title Loss against parameters on log-log axes
// @height 360
// @caption Drag a point up or down. The slope of the fitted line tells you how much each 10x in parameters multiplies the loss.
function sketch(p, size) {
  var xs = [7, 8, 9, 10];            // log10 of parameter count
  var ys = [5.0, 4.0, 3.2, 2.56];    // loss values
  var drag = -1;
  var lo = 1, hi = 10;               // loss axis range
  var padL = 70, padR = 30, padT = 30, padB = 50;
  function px(x) { return padL + (x - 7) / 3 * (p.width - padL - padR); }
  function py(l) {
    var t = (Math.log10(l) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo));
    return p.height - padB - t * (p.height - padT - padB);
  }
  function lossAt(y) {
    var t = (p.height - padB - y) / (p.height - padT - padB);
    t = Math.min(1, Math.max(0, t));
    return Math.pow(10, Math.log10(lo) + t * (Math.log10(hi) - Math.log10(lo)));
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () {
    var best = -1, bd = 1e9;
    for (var i = 0; i < xs.length; i++) {
      var d = p.dist(p.mouseX, p.mouseY, px(xs[i]), py(ys[i]));
      if (d < bd) { bd = d; best = i; }
    }
    drag = bd < 18 ? best : -1;
  };
  p.mouseReleased = function () { drag = -1; };
  p.mouseDragged = function () {
    if (drag >= 0) ys[drag] = lossAt(p.mouseY);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    // axes
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    for (var g = 1; g <= 10; g++) {
      var gy = py(g);
      if (gy < padT || gy > p.height - padB) continue;
      p.line(padL, gy, p.width - padR, gy);
    }
    p.stroke(20, 24, 31); p.strokeWeight(1.5);
    p.line(padL, padT, padL, p.height - padB);
    p.line(padL, p.height - padB, p.width - padR, p.height - padB);
    p.noStroke(); p.fill(110, 118, 129); p.textSize(13);
    var labels = ["10M", "100M", "1B", "10B"];
    for (var k = 0; k < 4; k++) {
      p.textAlign(p.CENTER, p.TOP);
      p.text(labels[k], px(xs[k]), p.height - padB + 8);
    }
    p.textAlign(p.RIGHT, p.CENTER);
    p.text("10", padL - 8, py(10)); p.text("1", padL - 8, py(1));
    p.textAlign(p.LEFT, p.TOP);
    p.text("parameters (log scale)", padL, 6);
    // least-squares fit of log10(loss) against log10(params)
    var n = xs.length, mx = 0, my = 0, i2;
    var lys = ys.map(function (v) { return Math.log10(v); });
    for (i2 = 0; i2 < n; i2++) { mx += xs[i2]; my += lys[i2]; }
    mx /= n; my /= n;
    var num = 0, den = 0;
    for (i2 = 0; i2 < n; i2++) { num += (xs[i2] - mx) * (lys[i2] - my); den += (xs[i2] - mx) * (xs[i2] - mx); }
    var slope = num / den, b = my - slope * mx;
    // fitted line
    p.stroke(20, 24, 31, 160); p.strokeWeight(1.5);
    p.line(px(7), py(Math.pow(10, b + slope * 7)), px(10), py(Math.pow(10, b + slope * 10)));
    // points
    for (i2 = 0; i2 < n; i2++) {
      p.noStroke();
      if (i2 === drag) p.fill(255, 79, 31);
      else p.fill(36, 70, 216);
      p.circle(px(xs[i2]), py(ys[i2]), 14);
    }
    // readout
    p.noStroke(); p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("fitted slope: " + slope.toFixed(3), padL + 10, padT + 10);
    p.text("each 10x in parameters multiplies loss by " + Math.pow(10, slope).toFixed(2), padL + 10, padT + 30);
  };
}
```

Each point starts at a loss that is 0.8 times the loss one size below it. Move one point and the slope moves with it. Try to make the points sit exactly on a line, then move one far away to see how much a single noisy run can distort the fit.

## The idea

A scaling law says that the loss $L$ depends on a size quantity, such as the number of parameters $N$, in a power-law way. When the points fall on a straight line in log-log space, the law holds over that range. The line's slope tells you the exponent, and the exponent tells you how fast returns diminish.

A power law has a useful property. Every time you multiply the size by the same factor, the loss is multiplied by the same factor. Losses do not drop by a fixed amount each time. They drop by a fixed fraction.

## The formula

$$
L(N) = \left(\frac{N_c}{N}\right)^{\alpha_N}
$$

Here $L$ is the loss on held-out text, $N$ is the number of non-embedding parameters, $N_c$ is a constant that sets the scale, and $\alpha_N$ is the exponent that sets the slope. Taking logarithms gives $\log L = \alpha_N \log N_c - \alpha_N \log N$, which is a straight line in log-log space with slope $-\alpha_N$.

Published fits give different values for $N_c$ and $\alpha_N$, because they depend on the data mix, the architecture and the training schedule. Treat any constant you see as a property of one study, not a law of nature.

## The worked example

Suppose two training runs, with everything else held fixed, give these losses.

| Parameters $N$ | Loss $L$ |
|---|---|
| $10^8$ (100M) | 3.0 |
| $10^9$ (1B) | 2.4 |

These numbers are invented to make the arithmetic clean. They are not from any paper.

Step 1. The size ratio is $N_2 / N_1 = 10^9 / 10^8 = 10$.

Step 2. The loss ratio is $L_2 / L_1 = 2.4 / 3.0 = 0.8$.

Step 3. Use $L_2 / L_1 = (N_2 / N_1)^{-\alpha}$. Take natural logarithms: $\ln 0.8 = -\alpha \ln 10$, so $\alpha = -\ln 0.8 / \ln 10 = 0.22314 / 2.30259 \approx 0.097$.

Step 4. Predict a 10B run. The loss ratio per 10x is $10^{-0.097} \approx 0.80$, so $L = 2.4 \times 0.8 = 1.92$.

Notice what did not happen. A naive straight-line guess in log-size space that subtracts 0.6 at each 10x step would predict 1.80 instead of 1.92, and that is the wrong answer for a power law. Multiply, do not subtract.

## Measure it

```python
import math

N1, L1 = 1e8, 3.0      # first run: 100M parameters, loss 3.0
N2, L2 = 1e9, 2.4      # second run: 1B parameters, loss 2.4

alpha = -math.log(L2 / L1) / math.log(N2 / N1)
print(f"alpha = {alpha:.3f}")

N3 = 1e10              # predict a 10B run
L3 = L2 * (N3 / N2) ** (-alpha)
print(f"predicted loss at 10B: {L3:.3f}")
print(f"factor per 10x parameters: {10 ** (-alpha):.3f}")
```

## Where this shows up in LLMs

Scaling laws let labs choose model sizes and token budgets before committing to a large run. Training a huge model on too little data wastes parameters, and training a tiny model on too much data eventually hits a floor. The same power-law fit showed that data and parameters should grow together for a given compute budget, which is why teams run cheap experiments across several sizes and token counts before buying compute for the big one. The curve only predicts the range it was fitted on, so extrapolating far beyond the data is a guess.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Two runs give losses 3.0 at 100M parameters and 2.4 at 1B parameters. Using the worked example, what is the exponent alpha to two decimal places?",
      "options": ["0.22", "0.10", "2.40", "0.80"],
      "answer": 1,
      "explain": "alpha equals minus ln(0.8) divided by ln(10), which is about 0.097. The value 0.22 is the numerator before dividing by ln(10), so it forgets the step that turns a log ratio into an exponent."
    },
    {
      "q": "A power law says loss is multiplied by a fixed factor each time parameters grow by 10x. Which description matches that?",
      "options": [
        "Loss falls by a fixed amount per parameter added",
        "Loss rises slowly and then levels off",
        "Loss stays flat once the model passes 1B parameters",
        "Loss falls by a fixed fraction for each 10x increase"
      ],
      "answer": 3,
      "explain": "A constant multiplicative factor is the defining property of a power law. A fixed subtraction would be a straight line in linear space, which is not what the log-log picture shows."
    },
    {
      "q": "Why do labs fit scaling laws on small runs?",
      "options": [
        "To remove the need for a validation set",
        "To replace the transformer with a recurrent network",
        "To predict the loss of a large run before paying for it",
        "To make the loss value negative"
      ],
      "answer": 2,
      "explain": "The fitted curve lets a team estimate what a large model will achieve before spending the compute. It does not remove validation or change the architecture."
    },
    {
      "q": "Two scaling-law papers report different constants. What should you conclude?",
      "options": [
        "The constants depend on data, architecture and schedule, so each fit holds for its own setup",
        "One of them is wrong",
        "Loss does not follow a power law at all",
        "The exponent must be exactly 1 in every study"
      ],
      "answer": 0,
      "explain": "Constants are fitted to a specific setup, so different setups give different values. Both fits can be correct for their own conditions, and neither proves that power laws fail."
    }
  ]
}
```
