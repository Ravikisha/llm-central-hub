---
title: "AI systems research lab: measuring attention scaling"
summary: "Form a hypothesis about attention cost, time a toy implementation at three sequence lengths, and fit the scaling exponent on a log-log plot."
---

Reading that self-attention has quadratic cost is one thing. Measuring that curve yourself, fitting the scaling exponent, and understanding why small-scale timings rarely hit exactly 2.0 is another. This lab walks through a complete mini-experiment: state a hypothesis, collect timings at three sequence lengths, fit a power law in log-log space, and interpret what the slope actually tells you.

Drag any of the three orange points vertically in the plot below to change the illustrative measured runtimes at sequence lengths $128$, $256$, and $512$. Watch the solid blue fitted line, the scaling exponent $p$, and the grey predicted point at $n = 1024$ update immediately. The teal dashed line shows pure quadratic scaling ($p = 2.0$) anchored at the middle point for reference.

```p5
// @title Log-log scaling plot for attention runtime
// @height 360
// @caption Drag any orange point up or down to change measured time and watch the fitted exponent p update. Double-click to reset.
function sketch(p, size) {
  var lengths = [128, 256, 512];
  var times = [1.0, 3.0, 12.0];
  var defaults = [1.0, 3.0, 12.0];
  var dragging = -1;
  var lNMin = Math.log(100), lNMax = Math.log(1200);
  var lTMin = Math.log(0.4), lTMax = Math.log(80);
  var padL = 62, padR = 24, padT = 28, padB = 52;

  function mx(n) { return padL + ((Math.log(n) - lNMin) / (lNMax - lNMin)) * (p.width - padL - padR); }
  function my(t) { return (p.height - padB) - ((Math.log(t) - lTMin) / (lTMax - lTMin)) * (p.height - padT - padB); }
  function unmapT(py) {
    var frac = p.constrain((p.height - padB - py) / (p.height - padT - padB), 0, 1);
    return Math.exp(lTMin + frac * (lTMax - lTMin));
  }
  function fitLine() {
    var xs = [Math.log(128), Math.log(256), Math.log(512)];
    var ys = [Math.log(times[0]), Math.log(times[1]), Math.log(times[2])];
    var avX = (xs[0] + xs[1] + xs[2]) / 3, avY = (ys[0] + ys[1] + ys[2]) / 3;
    var num = 0, den = 0, ssRes = 0, ssTot = 0, i;
    for (i = 0; i < 3; i++) {
      num += (xs[i] - avX) * (ys[i] - avY);
      den += (xs[i] - avX) * (xs[i] - avX);
    }
    var slope = num / den, intercept = avY - slope * avX;
    for (i = 0; i < 3; i++) {
      var pr = slope * xs[i] + intercept;
      ssRes += (ys[i] - pr) * (ys[i] - pr);
      ssTot += (ys[i] - avY) * (ys[i] - avY);
    }
    return { slope: slope, intercept: intercept, r2: ssTot > 0 ? 1 - ssRes / ssTot : 1 };
  }

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () {
    dragging = -1;
    for (var i = 0; i < 3; i++) {
      if (p.dist(p.mouseX, p.mouseY, mx(lengths[i]), my(times[i])) < 18) { dragging = i; break; }
    }
  };
  p.mouseDragged = function () {
    if (dragging >= 0) { times[dragging] = p.constrain(unmapT(p.mouseY), 0.5, 40.0); }
  };
  p.mouseReleased = function () { dragging = -1; };
  p.doubleClicked = function () {
    for (var i = 0; i < 3; i++) { times[i] = defaults[i]; }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    var r = p.width - padR, bot = p.height - padB, fit = fitLine(), i;
    var yTicks = [0.5, 1, 2, 5, 10, 20, 50], xTicks = [128, 256, 512, 1024];

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (i = 0; i < yTicks.length; i++) { p.line(padL, my(yTicks[i]), r, my(yTicks[i])); }
    for (i = 0; i < xTicks.length; i++) { p.line(mx(xTicks[i]), padT, mx(xTicks[i]), bot); }
    p.stroke(20, 24, 31);
    p.line(padL, bot, r, bot);
    p.line(padL, padT, padL, bot);

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (i = 0; i < yTicks.length; i++) { p.text(yTicks[i], padL - 8, my(yTicks[i])); }
    p.textAlign(p.CENTER, p.TOP);
    for (i = 0; i < xTicks.length; i++) { p.text(xTicks[i], mx(xTicks[i]), bot + 6); }
    p.text("sequence length n (log scale)", (padL + r) / 2, bot + 28);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("time (ms, log scale)", padL, padT - 14);

    // Dashed teal reference line (slope 2.0 anchored at n = 256)
    var refC = Math.log(times[1]) - 2.0 * Math.log(256);
    var rx1 = mx(128), ry1 = my(Math.exp(2.0 * Math.log(128) + refC));
    var rx2 = mx(1024), ry2 = my(Math.exp(2.0 * Math.log(1024) + refC));
    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    for (var s = 0; s < 18; s++) {
      var t0 = s / 18, t1 = (s + 0.55) / 18;
      p.line(p.lerp(rx1, rx2, t0), p.lerp(ry1, ry2, t0), p.lerp(rx1, rx2, t1), p.lerp(ry1, ry2, t1));
    }

    // Solid cobalt OLS fit and grey extrapolated point at n = 1024
    var p128 = Math.exp(fit.slope * Math.log(128) + fit.intercept);
    var p1024 = Math.exp(fit.slope * Math.log(1024) + fit.intercept);
    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    p.line(mx(128), my(p128), mx(1024), my(p1024));
    p.noStroke();
    p.fill(110, 118, 129);
    p.circle(mx(1024), my(p1024), 9);
    p.fill(20, 24, 31);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("pred " + p1024.toFixed(1) + " ms", mx(1024) - 8, my(p1024) - 6);

    for (i = 0; i < 3; i++) {
      var px = mx(lengths[i]), py = my(times[i]);
      p.stroke(250, 250, 251);
      p.strokeWeight(2);
      p.fill(255, 79, 31);
      p.circle(px, py, 13);
      p.noStroke();
      p.fill(20, 24, 31);
      p.textAlign(p.CENTER, p.BOTTOM);
      p.text(times[i].toFixed(1) + " ms", px, py - 10);
    }
    p.textAlign(p.LEFT, p.TOP);
    p.fill(36, 70, 216);
    p.text("Fitted slope p = " + fit.slope.toFixed(3) + " (R^2 = " + fit.r2.toFixed(3) + ")", padL + 10, padT + 6);
    p.fill(14, 140, 122);
    p.text("Reference slope p = 2.000", padL + 10, padT + 24);
  };
}
```

## Step 1: state a hypothesis

Every systems lab starts with a prediction that could be wrong. In single-head self-attention with sequence length $n$ and fixed head dimension $d$, forming the score matrix $Q K^{\top}$ multiplies an $(n \times d)$ matrix by a $(d \times n)$ matrix, and multiplying the attention weights by $V$ multiplies an $(n \times n)$ matrix by an $(n \times d)$ matrix. Both steps cost arithmetic proportional to $n^2 d$. The row-wise softmax visits every entry of the $(n \times n)$ matrix, adding $O(n^2)$ work.

With $d$ held constant, the **hypothesis** is straightforward: as $n$ grows large, runtime should follow a power law with scaling exponent close to $2$. That means doubling $n$ should roughly quadruple runtime.

## Step 2: turn a power law into a straight line

Curves are awkward to read by eye, so systems researchers take logarithms of both sides:

$$
t(n) = c \, n^{p} \quad \Longrightarrow \quad \ln t(n) = p \ln n + \ln c
$$

Here $t(n)$ is measured runtime at sequence length $n$, $c$ is a positive constant factor reflecting hardware speed and hidden dimension, and $p$ is the **scaling exponent**. On a log-log plot, the exponent $p$ becomes the slope of a straight line, and $\ln c$ becomes the intercept. Fitting a line in log-log space gives an immediate quantitative check on the hypothesis.

## Step 3: design the measurement

Wall-clock timing is notoriously noisy, so keep the protocol tight:

- Fix the head dimension ($d = 32$) and dtype, and seed the random inputs so matrix values stay reproducible.
- Run one **warmup call** before timing so first-call allocation or library startup does not skew the shortest length.
- Average several repeated runs at each of the three sequence lengths ($n = 128, 256, 512$) using a monotonic timer.
- Check both the slope $p$ and the goodness-of-fit $R^2$ in log space before trusting an extrapolation to $n = 1024$.

## The worked example (illustrative timings)

Because wall-clock time depends on the machine running the code, let us first trace the math on a concrete, illustrative set of measurements: $1.0\text{ ms}$ at $n = 128$, $3.0\text{ ms}$ at $n = 256$, and $12.0\text{ ms}$ at $n = 512$.

| Sequence length $n$ | $\ln n$ | Illustrative time $t$ (ms) | $\ln t$ | Fitted $\hat{t}$ (ms) |
|---|---|---|---|---|
| 128 | 4.852 | 1.0 | 0.000 | 0.953 |
| 256 | 5.545 | 3.0 | 1.099 | 3.302 |
| 512 | 6.238 | 12.0 | 2.485 | 11.438 |

Follow the ordinary least-squares fit:

1. Because $\ln n$ is evenly spaced around its mean $5.5452$ (with offsets $-0.6931, 0, +0.6931$), the slope depends cleanly on the two endpoints:
   $p = (2.4849 - 0.0000) / (6.2383 - 4.8520) = 2.4849 / 1.3863 \approx 1.7925$, which rounds to $1.792$ in full precision.
2. The mean of $\ln t$ is $(0.0000 + 1.0986 + 2.4849) / 3 = 1.1945$. Using full precision, the intercept is $\ln c = -8.745$.
3. Checking the line back at the three points gives fitted times of $0.953$, $3.302$, and $11.438\text{ ms}$, with log-space $R^2 = 0.996$.
4. Extrapolating one doubling further to $n = 1024$ predicts $39.623\text{ ms}$.

## Step 4: interpret the exponent

Notice why $p = 1.792$ sits below the theoretical $2.0$. From $n = 128$ to $n = 256$, runtime tripled ($1.0 \to 3.0\text{ ms}$). From $n = 256$ to $n = 512$, it quadrupled ($3.0 \to 12.0\text{ ms}$). That bend happens whenever runtime has a constant term plus a quadratic term: $t(n) \approx a + b n^2$. At short lengths, the fixed overhead $a$ (Python call overhead, allocation, softmax setup) masks part of the quadratic growth. As $n$ doubles again, the $b n^2$ term dominates and the local slope climbs toward $2.0$.

This is a key research lesson: a measured slope below $2.0$ across three short lengths does not refute quadratic attention. It flags a regime dominated by fixed overhead. Always check the **residuals** (the gap between each measured point and the fitted line) before extrapolating. Here the middle point sits slightly below the line while the outer points sit above it, forming the classic upward bend of overhead giving way to $n^2$ work. To test the asymptotic claim properly, extend the sweep to larger $n$ and inspect the local slope between consecutive doublings.

## Code: fit the example and time toy attention

The first part verifies every number from the worked example with `np.polyfit`. The second part times a small pure-NumPy attention implementation on your own machine at the same three sequence lengths and prints the live fitted exponent.

```python
import time
import numpy as np

lengths = np.array([128, 256, 512], dtype=float)
example_ms = np.array([1.0, 3.0, 12.0])

def fit_log_log(ns, ts):
    x = np.log(ns)
    y = np.log(ts)
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return slope, intercept, r2, np.exp(y_hat)

slope, intercept, r2, preds = fit_log_log(lengths, example_ms)
pred_1024 = np.exp(slope * np.log(1024.0) + intercept)
print("Worked example (illustrative):")
print("  slope p:", round(float(slope), 3), "intercept:", round(float(intercept), 3), "R^2:", round(float(r2), 3))
print("  fitted ms:", [round(float(v), 3) for v in preds])
print("  extrapolated n=1024 ms:", round(float(pred_1024), 3))

# Part 2: measure a toy NumPy self-attention implementation on this machine
def toy_attention(Q, K, V):
    scores = (Q @ K.T) / np.sqrt(K.shape[-1])
    scores = scores - scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights = weights / weights.sum(axis=-1, keepdims=True)
    return weights @ V

rng = np.random.default_rng(0)
d = 32
repeats = 5
measured_ms = []

for n in lengths.astype(int):
    Q = rng.standard_normal((n, d))
    K = rng.standard_normal((n, d))
    V = rng.standard_normal((n, d))
    _ = toy_attention(Q, K, V)  # warmup call
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = toy_attention(Q, K, V)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / repeats
    measured_ms.append(max(dt_ms, 1e-6))

measured_ms = np.array(measured_ms)
m_slope, m_intercept, m_r2, _ = fit_log_log(lengths, measured_ms)
print("\nLive toy attention timing:")
for n, t in zip(lengths.astype(int), measured_ms):
    print(f"  n={n}: {round(float(t), 3)} ms")
print("  measured slope p:", round(float(m_slope), 3), "R^2:", round(float(m_r2), 3))
```

Compare the slope printed on your machine against the theoretical $2.0$. On a fast CPU, small lengths like $128$ can show a slope well below $2.0$ because loop and memory overhead loom large. Try doubling the upper range in your head (or cautiously in code) to see the slope climb as $n^2$ work takes over.

## Where this shows up in LLMs

Systems engineers run this exact log-log experiment when profiling attention kernels, KV-cache growth, speculative decoding overhead, and long-context serving latency. Real accelerators add extra effects such as memory bandwidth limits and kernel fusion, so measuring the exponent across sequence lengths reveals where software overhead ends and true asymptotic cost begins.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "If runtime follows t(n) = c * n^p, what does the slope of a line fitted to ln(t) against ln(n) represent?",
      "options": [
        "The constant factor c",
        "The scaling exponent p",
        "The fixed startup overhead",
        "The head dimension d"
      ],
      "answer": 1,
      "explain": "Taking logs yields ln(t) = p * ln(n) + ln(c). In that linear equation, the slope is p and the intercept is ln(c)."
    },
    {
      "q": "In the worked example, why is the fitted exponent 1.792 below the theoretical value of 2.0?",
      "options": [
        "Fixed overhead contributes noticeably at short sequence lengths, flattening the slope",
        "Self-attention is linear rather than quadratic",
        "Taking logarithms always subtracts about 0.2 from the slope",
        "Warmup runs remove quadratic work"
      ],
      "answer": 0,
      "explain": "When t(n) behaves like a + b*n^2, the constant term a makes the first doubling grow slower than 4x (here 1.0 to 3.0 ms), pulling the overall slope below 2.0 even though the second doubling is 4x."
    },
    {
      "q": "Why run one warmup call of toy_attention before starting the timer?",
      "options": [
        "To train the attention weights",
        "To double the sequence length automatically",
        "To keep one-time allocation and setup overhead out of the measured timing",
        "To force the slope to equal exactly 2.0"
      ],
      "answer": 2,
      "explain": "The very first call often triggers buffer allocation or library initialization, which would inflate the timing for the first sequence length and distort the fitted slope."
    },
    {
      "q": "In the illustrative worked example, doubling n from 256 to 512 multiplied runtime by 4, and the fitted line predicts what time at n = 1024?",
      "options": [
        "12.0 ms",
        "24.0 ms",
        "48.0 ms",
        "About 39.6 ms"
      ],
      "answer": 3,
      "explain": "The OLS log-log fit has slope 1.792, which predicts 11.438 ms at n = 512 and 39.623 ms at n = 1024. The value 48.0 ms assumes a pure 4x jump from the raw 12.0 ms point rather than using the fitted line."
    }
  ]
}
```
