---
title: "Markov chains and MCMC"
summary: "Markov chains step between states using only the current state, and MCMC builds a chain that converges to any target distribution without its normalizing constant."
---

Suppose you can evaluate a score proportional to a probability distribution, such as an unnormalized energy function, but summing that score over all possible states is intractable. A Markov chain gives you a clever way around that sum. You design simple random transitions so that, if you wander long enough, the fraction of time spent in each state matches the target distribution automatically.

Drag left and right in the sketch below to advance the step count $k$ for a two-state Markov chain that starts fully in state "Focused". The blue bars show the probability of each state after $k$ steps. The teal dashed lines mark the stationary distribution $(0.714, 0.286)$. Watch how quickly the bars settle onto the target lines and then stop moving.

```p5
// @title Convergence of a two-state Markov chain
// @height 340
// @caption Drag left and right to change the step k from 0 to 15. Watch the blue probabilities settle onto the teal stationary lines.
function sketch(p, size) {
  var k = 0;
  var pAA = 0.8, pAB = 0.2, pBA = 0.5, pBB = 0.5;
  var piA = 5 / 7, piB = 2 / 7;
  function distAt(step) {
    var a = 1.0, b = 0.0;
    for (var i = 0; i < step; i++) {
      var na = a * pAA + b * pBA;
      var nb = a * pAB + b * pBB;
      a = na;
      b = nb;
    }
    return [a, b];
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { update(); };
  p.mouseDragged = function () { update(); };
  function update() {
    k = Math.round(p.constrain(p.map(p.mouseX, 40, p.width - 40, 0, 15), 0, 15));
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var base = p.height - 56;
    var topY = 76;
    var chartH = base - topY;
    var dist = distAt(k);
    var tv = 0.5 * (Math.abs(dist[0] - piA) + Math.abs(dist[1] - piB));

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) {
      var gy = base - (g * 0.25) * chartH;
      p.line(60, gy, p.width - 40, gy);
    }
    p.stroke(20, 24, 31);
    p.line(60, base, p.width - 40, base);

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 4; g++) {
      p.text((g * 0.25).toFixed(2), 52, base - (g * 0.25) * chartH);
    }

    var labels = ["Focused (A)", "Distracted (B)"];
    var targets = [piA, piB];
    var span = p.width - 140;
    var barW = Math.min(110, span * 0.28);
    for (var i = 0; i < 2; i++) {
      var cx = 80 + span * (i === 0 ? 0.28 : 0.72);
      var bh = dist[i] * chartH;
      p.noStroke();
      p.fill(36, 70, 216, 220);
      p.rect(cx - barW / 2, base - bh, barW, bh);

      var ty = base - targets[i] * chartH;
      p.stroke(14, 140, 122);
      p.strokeWeight(2.5);
      for (var dx = -barW * 0.65; dx < barW * 0.65; dx += 12) {
        p.line(cx + dx, ty, cx + Math.min(dx + 7, barW * 0.65), ty);
      }

      p.noStroke();
      p.fill(20, 24, 31);
      p.textAlign(p.CENTER, p.BOTTOM);
      p.text(dist[i].toFixed(3), cx, base - bh - 6);
      p.fill(110, 118, 129);
      p.textAlign(p.CENTER, p.TOP);
      p.text(labels[i], cx, base + 10);
    }

    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("step k = " + k + "   distance from stationary = " + tv.toFixed(4), 60, 16);
    p.fill(14, 140, 122);
    p.text("dashed teal: stationary pi = (0.714, 0.286)", 60, 38);
  };
}
```

## The idea

A **Markov chain** moves between states according to a simple memoryless rule: the probability of the next state depends only on the current state, not on the full history that got you there. Those transition probabilities sit in a **transition matrix** $P$, where row $i$ lists where state $i$ can jump next and every row sums to $1$.

If a chain can eventually reach every state from every other state (irreducible) and does not get trapped in a strict repeating cycle (aperiodic), it has a unique **stationary distribution** $\pi$. Once the chain reaches $\pi$, taking another step leaves $\pi$ unchanged. Even better, starting from any distribution $\mu_0$ and multiplying by $P$ repeatedly drives the chain toward $\pi$.

**Markov chain Monte Carlo (MCMC)** flips this idea around. Instead of starting with $P$ and asking what $\pi$ it converges to, you start with an unnormalized target $\tilde{\pi}(x)$ and design a transition rule whose stationary distribution is $\pi(x) = \tilde{\pi}(x) / Z$. The **Metropolis-Hastings** algorithm does this with two steps: propose a candidate state $x'$ from the current state $x$, then accept it with a probability that depends only on the ratio $\tilde{\pi}(x') / \tilde{\pi}(x)$. Because $Z$ appears in both numerator and denominator, it cancels completely.

## The formulas

For a row vector distribution $\mu_k$ at step $k$ and transition matrix $P$ with entries $P_{ij} = P(X_{k+1} = j \mid X_k = i)$:

$$
\mu_{k+1} = \mu_k P, \qquad \pi = \pi P
$$

Here $\mu_k$ holds the probability of being in each state at step $k$, and $\pi$ is the stationary distribution that stays fixed under one more step.

A sufficient condition for $\pi$ to be stationary is **detailed balance**:

$$
\pi(x)\, T(x' \mid x) = \pi(x')\, T(x \mid x')
$$

Here $T(x' \mid x)$ is the probability of moving from $x$ to $x'$. In plain words, the probability flow from $x$ to $x'$ equals the reverse flow from $x'$ to $x$.

For a symmetric proposal $q(x' \mid x) = q(x \mid x')$, **Metropolis-Hastings** enforces detailed balance by accepting a proposed move from $x$ to $x'$ with probability:

$$
\alpha(x \to x') = \min\!\left(1,\, \frac{\tilde{\pi}(x')}{\tilde{\pi}(x)}\right)
$$

Here $\tilde{\pi}$ is the unnormalized target score, and $\alpha$ is the acceptance probability. If a move is rejected, the chain stays at $x$ and counts $x$ again.

## The worked example

First, watch the two-state chain converge. Suppose state A is "Focused" and state B is "Distracted", with:

$$
P = \begin{pmatrix} 0.8 & 0.2 \\ 0.5 & 0.5 \end{pmatrix}
$$

Starting at $\mu_0 = (1, 0)$:
- Step 1: $(1, 0) P = (0.8, 0.2)$.
- Step 2: $(0.8, 0.2) P = (0.74, 0.26)$.
- Step 3: $(0.722, 0.278)$.
- Step 5: $(0.715, 0.285)$.

Solving detailed balance $0.2 \pi_A = 0.5 \pi_B$ with $\pi_A + \pi_B = 1$ gives $\pi = (5/7, 2/7) = (0.7143, 0.2857)$. By step 20, the chain matches $\pi$ to six decimal places.

Second, sample from a three-state target with unnormalized weights $\tilde{\pi} = (1, 3, 2)$. The true normalized distribution is $\pi = (1/6, 3/6, 2/6) = (0.167, 0.500, 0.333)$. Use a uniform proposal that picks state $0$, $1$, or $2$ with equal chance $1/3$.

| Current $x$ | Proposal $x'$ | Ratio $\tilde{\pi}(x') / \tilde{\pi}(x)$ | Acceptance $\alpha$ |
|---|---|---|---|
| $0$ | $1$ | $3 / 1 = 3.0$ | $1.0$ |
| $1$ | $0$ | $1 / 3 = 0.333$ | $0.333$ |
| $1$ | $2$ | $2 / 3 = 0.667$ | $0.667$ |
| $2$ | $0$ | $1 / 2 = 0.5$ | $0.5$ |

Moves uphill (to higher weight) are always accepted. Moves downhill are accepted with probability equal to the weight ratio. After running 10,000 steps in Python, the empirical frequencies land at $(0.164, 0.502, 0.333)$, with an overall acceptance rate of $0.78$ and a maximum absolute error of just $0.002$.

## Code

This script tracks the two-state chain to equilibrium and runs 10,000 steps of Metropolis-Hastings on the three-state target.

```python
import numpy as np

P = np.array([[0.8, 0.2], [0.5, 0.5]])
mu = np.array([1.0, 0.0])
for step in range(1, 6):
    mu = mu @ P
    print(f"step {step}:", np.round(mu, 4))

pi_exact = np.array([5 / 7, 2 / 7])
print("Exact stationary pi:", np.round(pi_exact, 4))
print("Check pi @ P:", np.round(pi_exact @ P, 4))
mu_20 = np.array([1.0, 0.0]) @ np.linalg.matrix_power(P, 20)
print("step 20:", np.round(mu_20, 6))

unnorm = np.array([1.0, 3.0, 2.0])
target = unnorm / unnorm.sum()
print("Target pi:", np.round(target, 3))

rng = np.random.default_rng(0)
steps = 10000
state = 0
counts = np.zeros(3, dtype=int)
accepted = 0
for _ in range(steps):
    proposal = int(rng.integers(0, 3))
    alpha = min(1.0, unnorm[proposal] / unnorm[state])
    if rng.random() < alpha:
        state = proposal
        accepted += 1
    counts[state] += 1

empirical = counts / steps
print("MH empirical:", np.round(empirical, 3))
print("Acceptance rate:", round(accepted / steps, 3))
print("Max abs error:", round(float(np.max(np.abs(empirical - target))), 3))
```

## Where this shows up in LLMs

During autoregressive generation, choosing the next token given a fixed-length context window forms a Markov process over token sequences, where the transition probabilities come from the transformer's softmax output. MCMC methods appear when researchers sample from unnormalized sequence distributions, such as energy-based language models or reward-tilted decoding targets where computing the partition function over all possible strings is impossible. Even in standard decoding, understanding mixing and correlated samples helps explain why multiple consecutive steps from a single chain behave differently from independent draws.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What defines a stationary distribution pi of a Markov chain with transition matrix P?",
      "options": [
        "All entries of pi must be equal",
        "Every entry of P must be zero on the diagonal",
        "pi P equals pi, so taking another step leaves the distribution unchanged",
        "The chain always returns to the starting state in two steps"
      ],
      "answer": 2,
      "explain": "Stationarity means the distribution is invariant under the transition operator: pi P = pi. It does not need to be uniform or avoid self-loops."
    },
    {
      "q": "Why does Metropolis-Hastings not need the normalizing constant Z of the target distribution?",
      "options": [
        "It uses only the ratio pi_tilde(x') / pi_tilde(x), so Z cancels out",
        "It assumes Z always equals 1",
        "It computes Z using a separate neural network",
        "Z only matters when the proposal is uniform"
      ],
      "answer": 0,
      "explain": "Because pi(x) = pi_tilde(x) / Z, dividing pi(x') by pi(x) cancels Z completely. That is what makes MCMC practical for complex unnormalized models."
    },
    {
      "q": "In the worked example with unnormalized target weights (1, 3, 2) and a uniform proposal, what is the acceptance probability of moving from state 1 to state 2?",
      "options": [
        "0.333",
        "0.667",
        "1.0",
        "0.5"
      ],
      "answer": 1,
      "explain": "State 1 has weight 3 and state 2 has weight 2, so the ratio is 2/3, or 0.667. Since that is less than 1, the move is accepted with probability 0.667."
    },
    {
      "q": "When a proposed move in Metropolis-Hastings is rejected, what must the chain do?",
      "options": [
        "Stop the simulation immediately",
        "Jump to a uniformly random state",
        "Delete the previous sample from the log",
        "Stay at the current state and record it again"
      ],
      "answer": 3,
      "explain": "Recording the current state again on rejection is essential to preserve detailed balance. Dropping rejected steps biases the empirical distribution away from high-weight states."
    }
  ]
}
```
