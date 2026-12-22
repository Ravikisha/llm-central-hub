---
title: "Martingales and Brownian motion"
summary: "Martingales capture fair expectations and stopping rules, while Brownian motion is the continuous-time limit of a rescaled random walk."
---

The previous lesson, [Stochastic processes](/courses/math/stochastic-processes), introduced random walks, the Markov property and Poisson arrivals. This lesson studies two central processes built from those ideas: **martingales**, which model fair games whose expected next value equals the present value, and **Brownian motion**, the continuous-time path obtained by rescaling a symmetric random walk.

Drag left and right in the sketch below to refine the partition size $m$ from $10$ to $400$ on the same Brownian sample path over $[0, 1]$. The cobalt curve connects the sampled points inside the teal dashed $\pm 2\sqrt{t}$ envelope. Watch the two readouts at the top: **total variation** $\sum |\Delta B_i|$ climbs steadily as the mesh gets finer, whereas **quadratic variation** $\sum (\Delta B_i)^2$ hovers near $1.0$. Click "New path" at top right to sample another trajectory.

```p5
// @title Brownian path and quadratic variation
// @height 340
// @caption Drag left and right to refine subintervals m on the same path. Click "New path" for a fresh sample.
function sketch(p, size) {
  var divs = [10, 20, 40, 50, 80, 100, 200, 400];
  var divIdx = 2;
  var maxM = 400;
  var path = [];
  var seed = 42;
  function nextRand() {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  }
  function makePath(s) {
    seed = s;
    path = [0];
    var dt = 1 / maxM;
    var sd = Math.sqrt(dt);
    var cur = 0;
    for (var i = 0; i < maxM; i += 2) {
      var u1 = Math.max(nextRand(), 1e-9);
      var u2 = nextRand();
      var mag = Math.sqrt(-2 * Math.log(u1));
      cur += sd * mag * Math.cos(2 * Math.PI * u2);
      path.push(cur);
      cur += sd * mag * Math.sin(2 * Math.PI * u2);
      path.push(cur);
    }
  }
  makePath(42);
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateIdx() {
    var L = 54, R = p.width - 24;
    var f = p.constrain(p.map(p.mouseX, L, R, 0, divs.length - 1), 0, divs.length - 1);
    divIdx = Math.round(f);
  }
  p.mousePressed = function () {
    if (p.mouseX < 0 || p.mouseX > p.width || p.mouseY < 0 || p.mouseY > p.height) return;
    if (p.mouseX >= p.width - 110 && p.mouseY <= 38) { makePath(Math.floor(Math.random() * 100000) + 1); return; }
    updateIdx();
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) updateIdx();
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 54, R = p.width - 24, T = 48, B = p.height - 44, yLim = 2.6;
    function X(t) { return L + t * (R - L); }
    function Y(v) { return B - ((v + yLim) / (2 * yLim)) * (B - T); }

    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    for (var g = -2; g <= 2; g++) p.line(L, Y(g), R, Y(g));
    p.stroke(20, 24, 31); p.line(L, Y(0), R, Y(0)); p.line(L, T, L, B);

    // Teal dashed envelope: +- 2 sqrt(t)
    p.stroke(14, 140, 122); p.strokeWeight(1.5);
    for (var s = 0; s < 50; s += 2) {
      var t0 = s / 50, t1 = (s + 1) / 50;
      p.line(X(t0), Y(2 * Math.sqrt(t0)), X(t1), Y(2 * Math.sqrt(t1)));
      p.line(X(t0), Y(-2 * Math.sqrt(t0)), X(t1), Y(-2 * Math.sqrt(t1)));
    }

    var m = divs[divIdx], step = maxM / m, tv = 0, qv = 0;
    p.stroke(36, 70, 216); p.strokeWeight(2);
    var px = X(0), py = Y(p.constrain(path[0], -yLim, yLim));
    for (var i = 1; i <= m; i++) {
      var d = path[i * step] - path[(i - 1) * step];
      tv += Math.abs(d); qv += d * d;
      var nx = X(i / m), ny = Y(p.constrain(path[i * step], -yLim, yLim));
      p.line(px, py, nx, ny); px = nx; py = ny;
    }

    p.noStroke(); p.fill(255, 79, 31);
    p.circle(X(0), Y(0), 7); p.circle(px, py, 9);
    p.stroke(20, 24, 31, 30); p.fill(250, 250, 251);
    p.rect(p.width - 106, 8, 86, 24, 4);
    p.noStroke(); p.fill(20, 24, 31); p.textSize(13);
    p.textAlign(p.CENTER, p.CENTER); p.text("New path", p.width - 63, 20);
    p.textAlign(p.LEFT, p.TOP);
    p.text("m = " + m, L, 12);
    p.fill(14, 140, 122); p.text("QV = " + qv.toFixed(2), L + 74, 12);
    p.fill(255, 79, 31); p.text("TV = " + tv.toFixed(2), L + 166, 12);
    p.fill(110, 118, 129); p.textAlign(p.RIGHT, p.CENTER);
    for (g = -2; g <= 2; g++) p.text(g, L - 8, Y(g));
    p.textAlign(p.CENTER, p.TOP);
    p.text("0", X(0), B + 6); p.text("0.5", X(0.5), B + 6); p.text("1.0", X(1), B + 6);
    p.text("time t", (L + R) / 2, B + 24);
  };
}
```

## Martingales

A **martingale** models a fair game: given everything known so far, the expected future value equals the present value. Formally, a discrete-time process $\{M_n\}$ is a martingale with respect to a filtration $\{\mathcal{F}_n\}$ if it satisfies three conditions:

1. **Adapted:** $M_n$ is determined by the information in $\mathcal{F}_n$.
2. **Integrable:** $\mathbb{E}[|M_n|] < \infty$ for every $n$.
3. **Fair expectation:** $\mathbb{E}[M_{n+1} \mid \mathcal{F}_n] = M_n$ almost surely.

Three standard examples connect directly to the processes from [Stochastic processes](/courses/math/stochastic-processes):

- The symmetric random walk $S_n$ is a martingale because $\mathbb{E}[S_{n+1} \mid \mathcal{F}_n] = S_n + \mathbb{E}[X_{n+1}] = S_n$.
- The quadratic process $M_n = S_n^2 - n$ is a martingale because $\mathbb{E}[(S_n + X_{n+1})^2 - (n+1) \mid \mathcal{F}_n] = S_n^2 + 2S_n\cdot 0 + 1 - n - 1 = S_n^2 - n$.
- The compensated Poisson process $N(t) - \lambda t$ is a continuous-time martingale because subtracting the expected drift $\lambda t$ makes future increments mean-zero.

A **stopping time** $\tau$ is a random time whose occurrence depends only on information up to that step (the event $\{\tau \le n\}$ belongs to $\mathcal{F}_n$). Stopping when you hit a profit target is a stopping time; stopping one step before the peak is not.

> **Optional stopping theorem.** Let $(M_n)$ be a martingale with respect to $(\mathcal{F}_n)$ and let $\tau$ be a stopping time. Then $\mathbb{E}[M_\tau] = \mathbb{E}[M_0]$ if **any** of these sufficient conditions holds:
> 1. $\tau$ is bounded almost surely ($\tau \le K$ for some constant $K$).
> 2. $\tau < \infty$ almost surely and the stopped process is uniformly bounded ($|M_{\min(n,\tau)}| \le C$ for some constant $C$).
> 3. $\mathbb{E}[\tau] < \infty$ and $\mathbb{E}[|M_{n+1} - M_n| \mid \mathcal{F}_n] \le C$ for all $n$ and some constant $C$.

Those conditions matter. For a symmetric random walk starting at $0$, the first time $\tau$ it hits $+1$ is finite almost surely, yet $\mathbb{E}[S_\tau] = 1 \neq 0 = \mathbb{E}[S_0]$. No contradiction occurs because the walk can drift arbitrarily far below $0$ first, and $\mathbb{E}[\tau] = \infty$, so none of the three conditions holds.

## Brownian motion

**Standard Brownian motion** (also called the Wiener process) $\{B_t : t \ge 0\}$ is the continuous-time limit of a rescaled symmetric random walk. By the Central Limit Theorem (see [Gaussian distributions](/courses/math/gaussian-distributions)), the finite-dimensional distributions of $S_{\lfloor nt \rfloor}/\sqrt{n}$ converge to Gaussian distributions as $n \to \infty$, and Donsker's invariance principle strengthens that to convergence of entire sample paths. Formally, $\{B_t : t \ge 0\}$ satisfies:

1. $B_0 = 0$.
2. **Independent increments:** for $0 \le t_0 < t_1 < \dots < t_m$, the increments $B_{t_k} - B_{t_{k-1}}$ are independent.
3. **Gaussian increments:** for $0 \le s < t$, $B_t - B_s \sim \mathcal{N}(0, t - s)$.
4. **Continuous paths:** $t \mapsto B_t$ is continuous almost surely.

Because $B_t - B_s$ is independent of $B_s$ and has mean $0$, the mean, variance, and covariance follow immediately:

$$
\mathbb{E}[B_t] = 0, \qquad \operatorname{Var}(B_t) = t, \qquad \operatorname{Cov}(B_s, B_t) = \min(s, t)
$$

Here $s, t \ge 0$. Brownian paths are continuous everywhere almost surely, yet nowhere differentiable almost surely: zooming into a time interval of width $\Delta t$ shrinks the vertical moves only like $\sqrt{\Delta t}$, so the ratio $\Delta B / \Delta t$ blows up like $1/\sqrt{\Delta t}$. For the same reason, the **quadratic variation** over a partition $0 = t_0 < t_1 < \dots < t_m = t$ converges in probability to $t$ rather than $0$:

$$
\sum_{i=1}^{m} (B_{t_i} - B_{t_{i-1}})^2 \xrightarrow{\,P\,} t \quad \text{as the mesh size} \to 0
$$

Here $m$ is the number of subintervals, and the limit is the exact reason stochastic calculus writes $(dB_t)^2 = dt$ heuristically.

## The worked example

The numbers below check both processes against exact formulas (all values are illustrative parameters verified in Python):

1. **Martingale and optional stopping (barriers $-2$ and $+3$ from $S_0 = 0$).** Here $\tau < \infty$ almost surely and $|S_{\min(n,\tau)}| \le 3$ is uniformly bounded, so condition 2 of optional stopping applies. Writing $p$ for the probability of hitting $+3$ first: $3p + (-2)(1 - p) = 0$, so $p = 2/5 = 0.4$. Applying condition 1 to $S_n^2 - n$ at $\min(n, \tau)$ gives $\mathbb{E}[S_{\min(n,\tau)}^2] = \mathbb{E}[\min(n,\tau)]$; letting $n \to \infty$ (by bounded and monotone convergence, since $S_{\min(n,\tau)}^2 \le 9$) yields $\mathbb{E}[\tau] = \mathbb{E}[S_\tau^2] = 0.4(9) + 0.6(4) = 6$. Over 5,000 simulated trials, the hit rate is $0.4$ and the average stopping time is $6.052$.
2. **Brownian motion ($s = 1.0, t = 4.0$).** $\operatorname{Var}(B_4) = 4.0$, $\operatorname{SD}(B_4) = 2.0$, $\operatorname{Cov}(B_1, B_4) = \min(1, 4) = 1.0$, and the correlation is $1/(1 \cdot 2) = 0.5$. For a single simulated path on $[0, 1]$ with $m = 1000$ increments, the quadratic variation $\sum (\Delta B_i)^2$ is $1.0142$, close to the theoretical limit $1.0$.

## Try it in Python

This script reproduces every number quoted in the worked example.

```python
import math
import numpy as np

rng = np.random.default_rng(0)

# 1. Martingale and optional stopping: barriers at -2 and +3 from 0
a, b = -2, 3
print("OST exact P(hit +3):", round(abs(a) / (b - a), 3), "E[tau]:", abs(a) * b)
trials = 5000
hit_b, tau_sum = 0, 0
for _ in range(trials):
    pos, k = 0, 0
    while a < pos < b:
        pos += 1 if rng.random() < 0.5 else -1
        k += 1
    if pos == b:
        hit_b += 1
    tau_sum += k
print("OST sim P(hit +3):", round(hit_b / trials, 3), "mean tau:", round(tau_sum / trials, 3))

# 2. Brownian motion covariance and quadratic variation
s_t, t_b = 1.0, 4.0
cov_st = min(s_t, t_b)
corr_st = cov_st / math.sqrt(s_t * t_b)
print("BM Var(B_4):", round(t_b, 3), "SD(B_4):", round(math.sqrt(t_b), 3))
print("BM Cov(B_1, B_4):", round(cov_st, 3), "Corr(B_1, B_4):", round(corr_st, 3))

m = 1000
increments = rng.normal(0.0, math.sqrt(1.0 / m), size=m)
print("BM quadratic variation on [0,1] (m=1000):", round(float(np.sum(increments ** 2)), 4))
```

## Where this shows up in AI and LLMs

Diffusion models corrupt data via Brownian-driven stochastic differential equations and learn a score network to reverse the path. In reinforcement learning, calibrated temporal-difference errors act like martingale differences because expected future value shifts stay unpredictable given the current state.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "For a symmetric random walk starting at 0 with absorbing barriers at -2 and +3, why can we apply optional stopping to get P(hit +3) = 0.4?",
      "options": [
        "The stopping time is almost surely finite and the stopped walk is bounded between -2 and +3",
        "Optional stopping holds for every martingale and every stopping time with no conditions",
        "The barriers change the walk into a biased random walk",
        "The expected stopping time is infinite"
      ],
      "answer": 0,
      "explain": "Condition 2 of optional stopping requires that tau < infinity almost surely and |M_{min(n, tau)}| <= C. Here |S| never exceeds 3, unlike the single-barrier problem where the walk is unbounded."
    },
    {
      "q": "For standard Brownian motion B_t, what is the correlation between B_1 and B_4?",
      "options": [
        "0.25",
        "1.0",
        "0.5",
        "0.0"
      ],
      "answer": 2,
      "explain": "Cov(B_1, B_4) = min(1, 4) = 1, SD(B_1) = 1, and SD(B_4) = 2. Dividing gives 1 / (1 * 2) = 0.5, not 0.25."
    },
    {
      "q": "What happens to the quadratic variation sum (B_{t_i} - B_{t_{i-1}})^2 on [0, 1] as the mesh size approaches zero?",
      "options": [
        "It shrinks to 0, just like for a smooth differentiable curve",
        "It converges in probability to 1, the length of the interval",
        "It diverges to infinity like sqrt(m)",
        "It equals the endpoint value B_1^2 exactly for every path"
      ],
      "answer": 1,
      "explain": "Each increment has variance dt, so the sum of squared increments over [0, t] converges in probability to t (here 1). Smooth curves have quadratic variation 0, while Brownian total variation diverges like sqrt(m)."
    }
  ]
}
```
