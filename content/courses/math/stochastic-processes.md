---
title: "Stochastic processes"
summary: "Random variables indexed by time model sequential uncertainty, from random walks and Poisson arrivals to martingales and Brownian motion."
---

A single random variable describes one uncertain outcome, such as a sampled token. Real systems unfold over time: errors drift across training steps, requests arrive at random intervals, and noise corrupts data in diffusion models. A stochastic process indexes those outcomes by time, building on [Markov chains and MCMC](/courses/math/markov-chains-and-mcmc).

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

Here $X_t$ is the present state and $X_{t+s}$ is the state $s$ units later, with equality almost surely. Transition matrices and MCMC were covered in [Markov chains and MCMC](/courses/math/markov-chains-and-mcmc). Any process starting at a known value with **independent increments** is Markov, because $X_{t+s} = X_t + (X_{t+s} - X_t)$ adds a fresh shock independent of $\mathcal{F}_t$. Random walks, Poisson processes, and Brownian motion are all Markov processes.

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

## Martingales

A **martingale** models a fair game: given everything known so far, the expected future value equals the present value. Formally, a discrete-time process $\{M_n\}$ is a martingale with respect to a filtration $\{\mathcal{F}_n\}$ if it satisfies three conditions:

1. **Adapted:** $M_n$ is determined by the information in $\mathcal{F}_n$.
2. **Integrable:** $\mathbb{E}[|M_n|] < \infty$ for every $n$.
3. **Fair expectation:** $\mathbb{E}[M_{n+1} \mid \mathcal{F}_n] = M_n$ almost surely.

Three standard examples connect directly to the processes above:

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

The numbers below check every process against exact formulas (all values are illustrative parameters verified in Python):

1. **Symmetric random walk ($n = 400$ steps).** Exact $\mathbb{E}[S_{400}] = 0$ and $\operatorname{SD}(S_{400}) = \sqrt{400} = 20.0$. Across 2,000 simulated paths, the empirical mean is $0.129$, the standard deviation is $19.973$, and the rescaled variance $\operatorname{Var}(S_{400}/\sqrt{400})$ is $0.997$. For a biased walk with $p = 0.6$ and $n = 100$, the exact mean is $(1.2 - 1)\cdot 100 = 20.0$ and the variance is $4(0.6)(0.4)(100) = 96.0$.
2. **Poisson process ($\lambda = 3.0$ events/min, $t = 2.0$ min).** The expected count is $\lambda t = 6.0$. The exact probability of five events is $e^{-6} 6^5 / 5! = 0.1606$, and the probability of at most four events is $0.2851$. The mean interarrival time is $1/3 = 0.333$ min. For memorylessness, $P(T > 1.0 \mid T > 0.5) = e^{-3(1.0)} / e^{-3(0.5)} = 0.2231$, matching $P(T > 0.5) = 0.2231$.
3. **Martingale and optional stopping (barriers $-2$ and $+3$ from $S_0 = 0$).** Here $\tau < \infty$ almost surely and $|S_{\min(n,\tau)}| \le 3$ is uniformly bounded, so condition 2 of optional stopping applies. Writing $p$ for the probability of hitting $+3$ first: $3p + (-2)(1 - p) = 0$, so $p = 2/5 = 0.4$. Applying condition 1 to $S_n^2 - n$ at $\min(n, \tau)$ gives $\mathbb{E}[S_{\min(n,\tau)}^2] = \mathbb{E}[\min(n,\tau)]$; letting $n \to \infty$ (by bounded and monotone convergence, since $S_{\min(n,\tau)}^2 \le 9$) yields $\mathbb{E}[\tau] = \mathbb{E}[S_\tau^2] = 0.4(9) + 0.6(4) = 6$. Over 5,000 simulated trials, the hit rate is $0.398$ and the average stopping time is $5.962$.
4. **Brownian motion ($s = 1.0, t = 4.0$).** $\operatorname{Var}(B_4) = 4.0$, $\operatorname{SD}(B_4) = 2.0$, $\operatorname{Cov}(B_1, B_4) = \min(1, 4) = 1.0$, and the correlation is $1/(1 \cdot 2) = 0.5$. For a single simulated path on $[0, 1]$ with $m = 1000$ increments, the quadratic variation $\sum (\Delta B_i)^2$ is $1.0891$, close to the theoretical limit $1.0$.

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

# 3. Martingale and optional stopping: barriers at -2 and +3 from 0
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

# 4. Brownian motion covariance and quadratic variation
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

Diffusion models corrupt data via Brownian-driven stochastic differential equations and learn a score network to reverse the path. LLM serving systems model user requests as Poisson arrivals to size batching windows and latency budgets. Mini-batch SGD adds mean-zero noise at each step, creating random-walk fluctuations around flat minima. In reinforcement learning, calibrated temporal-difference errors act like martingale differences because expected future value shifts stay unpredictable given the current state.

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
    }
  ]
}
```
