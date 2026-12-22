---
title: "Stochastic processes"
summary: "Random variables indexed by time model sequential uncertainty, from random walks and the Markov property to Poisson arrivals."
---

A single random variable describes one uncertain outcome, such as a sampled token. Real systems unfold over time: errors drift across training steps, requests arrive at random intervals, and noise corrupts data in diffusion models. A stochastic process indexes those outcomes by time, building on [Markov chains and MCMC](/courses/math/markov-chains-and-mcmc). This lesson covers random walks, the Markov property and Poisson processes; [Martingales and Brownian motion](/courses/math/martingales-and-brownian-motion) continues with fair-game processes and continuous-time paths.

Drag left and right in the sketch below to increase the step count $N$ from 10 to 200. The cobalt path shows a symmetric random walk rescaled vertically by $1/\sqrt{N}$ on the time interval $[0, 1]$. The teal dashed curves mark $\pm 2\sqrt{t}$, the two-standard-deviation envelope. Click "New path" at top right to sample another sequence of coin flips.

```p5
// @title Scaling a random walk into Brownian motion
// @height 340
// @caption Drag left and right to vary step count N from 10 to 200. Click "New path" for a fresh sample.
function sketch(p, size) {
  var N = 40;
  var maxN = 200;
  var signs = [];
  var seed = 17;
  function nextRand() {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  }
  function makeSigns(s) {
    seed = s;
    signs = [];
    for (var i = 0; i < maxN; i++) {
      signs.push(nextRand() < 0.5 ? -1 : 1);
    }
  }
  makeSigns(17);
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateN() {
    var L = 54, R = p.width - 24;
    N = Math.round(p.constrain(p.map(p.mouseX, L, R, 10, maxN), 10, maxN));
  }
  p.mousePressed = function () {
    if (p.mouseX < 0 || p.mouseX > p.width || p.mouseY < 0 || p.mouseY > p.height) {
      return;
    }
    if (p.mouseX >= p.width - 110 && p.mouseY <= 38) {
      makeSigns(Math.floor(Math.random() * 100000) + 1);
      return;
    }
    updateN();
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateN();
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 54, R = p.width - 24, T = 44, B = p.height - 44;
    var yLim = 2.8;
    function X(t) { return L + t * (R - L); }
    function Y(v) { return B - ((v + yLim) / (2 * yLim)) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = -2; g <= 2; g++) {
      p.line(L, Y(g), R, Y(g));
    }
    p.stroke(20, 24, 31);
    p.line(L, Y(0), R, Y(0));
    p.line(L, T, L, B);

    // Teal dashed envelope: +- 2 sqrt(t)
    p.stroke(14, 140, 122);
    p.strokeWeight(1.5);
    for (var s = 0; s < 50; s += 2) {
      var t0 = s / 50, t1 = (s + 1) / 50;
      p.line(X(t0), Y(2 * Math.sqrt(t0)), X(t1), Y(2 * Math.sqrt(t1)));
      p.line(X(t0), Y(-2 * Math.sqrt(t0)), X(t1), Y(-2 * Math.sqrt(t1)));
    }

    // Rescaled walk path
    var scale = Math.sqrt(N);
    var sum = 0;
    p.stroke(36, 70, 216);
    p.strokeWeight(2);
    var px = X(0), py = Y(0);
    for (var i = 1; i <= N; i++) {
      sum += signs[i - 1];
      var nx = X(i / N);
      var ny = Y(p.constrain(sum / scale, -yLim, yLim));
      p.line(px, py, nx, ny);
      px = nx;
      py = ny;
    }

    // Start and end points
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(X(0), Y(0), 7);
    p.circle(px, py, 9);

    // Button
    p.stroke(20, 24, 31, 30);
    p.fill(250, 250, 251);
    p.rect(p.width - 106, 8, 86, 24, 4);
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.CENTER, p.CENTER);
    p.text("New path", p.width - 63, 20);

    // Labels
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("N = " + N + "   end value = " + (sum / scale).toFixed(2), L, 12);
    p.fill(14, 140, 122);
    p.text("dashed teal: +-2 sqrt(t)", L, T + 4);
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = -2; g <= 2; g++) {
      p.text(g, L - 8, Y(g));
    }
    p.textAlign(p.CENTER, p.TOP);
    p.text("0", X(0), B + 6);
    p.text("0.5", X(0.5), B + 6);
    p.text("1.0", X(1), B + 6);
    p.text("rescaled time t", (L + R) / 2, B + 24);
  };
}
```

## What a stochastic process is

A stochastic process is a collection of random variables $\{X_t : t \in T\}$ taking values in a state space $S$ and indexed by a set $T$, usually representing time. When $T = \{0, 1, 2, \dots\}$, the process runs in discrete time (like steps of an optimizer). When $T = [0, \infty)$, it runs in continuous time (like the arrival clock of a web server).

Fixing one random outcome produces a single trajectory $t \mapsto X_t(\omega)$ called a **sample path**. Each step in the sketch above changes one sample path by revealing more increments inside the same unit interval.

## Random walks

The simplest discrete-time process adds independent jumps. Let $X_1, X_2, \dots$ be independent and identically distributed (i.i.d.) steps with $P(X_i = +1) = p$ and $P(X_i = -1) = 1 - p$. Setting $S_0 = 0$, the **simple random walk** is:

$$
S_n = \sum_{i=1}^{n} X_i
$$

Here $S_n$ is the position after $n$ steps, and $p$ is the probability of stepping upward. Because the steps are independent, means and variances add directly:

$$
\mathbb{E}[S_n] = (2p - 1)n, \qquad \operatorname{Var}(S_n) = 4p(1 - p)n
$$

When $p = 1/2$, the walk is **symmetric**: its mean is $0$, its variance is $n$, and its standard deviation grows like $\sqrt{n}$. That is why dividing $S_{\lfloor Nt \rfloor}$ by $\sqrt{N}$ in the sketch keeps the path inside a fixed vertical band as $N$ increases. When $p \neq 1/2$, the walk has a non-zero drift $(2p - 1)$ per step, so the mean moves linearly in $n$ while random fluctuations still spread like $\sqrt{n}$.

## The Markov property

A process has the **Markov property** if the future depends on the past only through the present. Let $\mathcal{F}_t$ be the **filtration** (all information up to time $t$). For any $s \ge 0$ and measurable set $A \subseteq S$:

$$
P(X_{t+s} \in A \mid \mathcal{F}_t) = P(X_{t+s} \in A \mid X_t)
$$

Here $X_t$ is the present state and $X_{t+s}$ is the state $s$ units later, with equality almost surely. Transition matrices and MCMC were covered in [Markov chains and MCMC](/courses/math/markov-chains-and-mcmc). Any process starting at a known value with **independent increments** is Markov, because $X_{t+s} = X_t + (X_{t+s} - X_t)$ adds a fresh shock independent of $\mathcal{F}_t$. Random walks, Poisson processes, and Brownian motion (covered in the next lesson) are all Markov processes.

## The Poisson process

Whereas a random walk steps at fixed clock ticks, a **homogeneous Poisson process** $\{N(t) : t \ge 0\}$ counts events arriving at random times with a constant average rate $\lambda > 0$. It satisfies three defining rules:

1. $N(0) = 0$.
2. **Independent increments:** counts in disjoint time intervals are independent.
3. **Stationary Poisson increments:** for any $s, t \ge 0$, the increment $N(t + s) - N(t)$ follows a Poisson distribution with mean $\lambda s$.

For any integer $k \ge 0$, the probability of observing exactly $k$ events by time $t$ is:

$$
P(N(t) = k) = e^{-\lambda t}\,\frac{(\lambda t)^k}{k!}
$$

Here $N(t)$ is the count of arrivals in $[0, t]$, $\lambda$ is the expected number of arrivals per unit time, and both $\mathbb{E}[N(t)]$ and $\operatorname{Var}(N(t))$ equal $\lambda t$.

The waiting times $T_1, T_2, \dots$ between consecutive arrivals are i.i.d. exponential random variables with rate $\lambda$: density $f(u) = \lambda e^{-\lambda u}$ for $u \ge 0$, mean $1/\lambda$, and the **memoryless property**:

$$
P(T_i > s + t \mid T_i > s) = P(T_i > t) = e^{-\lambda t}
$$

Here $s, t \ge 0$. Having waited $s$ minutes without an arrival gives no clue that an arrival is "due" soon.

## The worked example

The numbers below check both processes against exact formulas (all values are illustrative parameters verified in Python):

1. **Symmetric random walk ($n = 400$ steps).** Exact $\mathbb{E}[S_{400}] = 0$ and $\operatorname{SD}(S_{400}) = \sqrt{400} = 20.0$. Across 2,000 simulated paths, the empirical mean is $0.129$, the standard deviation is $19.973$, and the rescaled variance $\operatorname{Var}(S_{400}/\sqrt{400})$ is $0.997$. For a biased walk with $p = 0.6$ and $n = 100$, the exact mean is $(1.2 - 1)\cdot 100 = 20.0$ and the variance is $4(0.6)(0.4)(100) = 96.0$.
2. **Poisson process ($\lambda = 3.0$ events/min, $t = 2.0$ min).** The expected count is $\lambda t = 6.0$. The exact probability of five events is $e^{-6} 6^5 / 5! = 0.1606$, and the probability of at most four events is $0.2851$. The mean interarrival time is $1/3 = 0.333$ min. For memorylessness, $P(T > 1.0 \mid T > 0.5) = e^{-3(1.0)} / e^{-3(0.5)} = 0.2231$, matching $P(T > 0.5) = 0.2231$.

## Try it in Python

This script reproduces every number quoted in the worked example.

```python
import math
import numpy as np

rng = np.random.default_rng(0)

# 1. Symmetric simple random walk: n = 400 steps
n = 400
n_paths = 2000
steps = rng.choice([-1, 1], size=(n_paths, n))
endpoints = steps.sum(axis=1)
print("RW n=400 theoretical mean:", 0.0, "sd:", round(math.sqrt(n), 3))
print("RW n=400 empirical mean:", round(float(endpoints.mean()), 3),
      "sd:", round(float(endpoints.std(ddof=0)), 3))
rescaled = endpoints / math.sqrt(n)
print("RW rescaled var:", round(float(rescaled.var(ddof=0)), 3))
p_bias, n_bias = 0.6, 100
print("Biased RW (p=0.6, n=100) exact mean:", round((2 * p_bias - 1) * n_bias, 3),
      "var:", round(4 * p_bias * (1 - p_bias) * n_bias, 3))

# 2. Poisson process: rate lam = 3.0 per min, t = 2.0 min
lam, t = 3.0, 2.0
mu = lam * t
p_eq_5 = math.exp(-mu) * (mu ** 5) / math.factorial(5)
p_le_4 = sum(math.exp(-mu) * (mu ** k) / math.factorial(k) for k in range(5))
print("Poisson lam*t:", round(mu, 3))
print("Poisson P(N(2)=5):", round(p_eq_5, 4))
print("Poisson P(N(2)<=4):", round(p_le_4, 4))
print("Exp interarrival mean:", round(1.0 / lam, 3))
p_mem = math.exp(-lam * 1.0) / math.exp(-lam * 0.5)
p_half = math.exp(-lam * 0.5)
print("Memoryless P(T>1.0|T>0.5):", round(p_mem, 4), "P(T>0.5):", round(p_half, 4))
```

## Where this shows up in AI and LLMs

LLM serving systems model user requests as Poisson arrivals to size batching windows and latency budgets. Mini-batch SGD adds mean-zero noise at each step, creating random-walk fluctuations around flat minima. Next, [Martingales and Brownian motion](/courses/math/martingales-and-brownian-motion) builds on these independent increments to explain fair-game stopping rules and the continuous noise behind diffusion models.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In a symmetric simple random walk with n = 400 steps, why do we divide S_n by 20 rather than 400 to keep the variance constant?",
      "options": [
        "Because the mean grows linearly with n",
        "Because the standard deviation grows like sqrt(n), which is 20",
        "Because the increments alternate deterministically",
        "Because dividing by n always forces the variance to 1"
      ],
      "answer": 1,
      "explain": "For independent steps in {-1, +1}, Var(S_n) = n, so the standard deviation is sqrt(n) = 20. Dividing by sqrt(n) gives variance 1, whereas dividing by n shrinks the variance to 1/n."
    },
    {
      "q": "If a server receives requests as a Poisson process with rate 3 per minute and no request arrived in the last 30 seconds, what is the probability of waiting another 30 seconds?",
      "options": [
        "0, because a request is overdue",
        "0.5, because 30 seconds is half a minute",
        "0.7769, because arrivals speed up after a gap",
        "0.2231, the same as waiting 30 seconds from time zero"
      ],
      "answer": 3,
      "explain": "Exponential interarrival times are memoryless: P(T > 1.0 | T > 0.5) = P(T > 0.5) = exp(-3 * 0.5) = 0.2231. Elapsed quiet time does not change the remaining wait."
    },
    {
      "q": "For a biased simple random walk with p = 0.6 and n = 100 steps, how do the mean and variance grow with n?",
      "options": [
        "Both grow linearly with n, giving mean 20.0 and variance 96.0",
        "Mean is 0 and variance is 100.0",
        "Mean grows like sqrt(n) while variance grows linearly",
        "Both grow like sqrt(n), keeping the drift constant"
      ],
      "answer": 0,
      "explain": "E[S_n] = (2p - 1)n = 0.2 * 100 = 20.0 and Var(S_n) = 4p(1 - p)n = 0.96 * 100 = 96.0. Both scale linearly with n, so the standard deviation still scales like sqrt(n)."
    }
  ]
}
```
