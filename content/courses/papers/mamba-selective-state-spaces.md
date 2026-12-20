---
title: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"
summary: "Gu and Dao (2023) made state-space parameters depend on each input token, giving linear-time sequence modeling with content-aware memory and fast parallel scans."
---

Albert Gu and Tri Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces" (2023). Attention compares any two tokens directly, but its cost grows quadratically with sequence length and inference stores a growing key-value cache. Classical state space models scale linearly, yet they cannot pick which tokens to keep based on content. This lesson covers the bottleneck, the selective scan, a worked example, and the paper's limits.

## The problem

A continuous-time state space model (SSM) maps a sequence $x(t)$ through a latent hidden state $h(t)$ to an output $y(t)$ using fixed matrices $A$, $B$, and $C$. When discretized with a step size $\Delta$, it turns into a recurrence that processes one token at a time with constant memory per step.

Earlier structured SSMs are **linear time-invariant (LTI)**: $A$, $B$, $C$, and $\Delta$ stay fixed at every step. That lets training run as a fast global convolution, but creates a blind spot. Without looking at the token, an LTI model cannot lock onto an important symbol and ignore later filler. It struggles on tasks like selective copying with variable gaps.

## The contribution

Mamba introduces a **selection mechanism** by making $\Delta$, $B$, and $C$ functions of the current input token $x_t$ via small learned projections, while keeping $A$ input-independent and negative so memory decays rather than explodes. The model can now open its gate on informative tokens and close it on noise.

Once parameters depend on the input, the global convolution trick breaks. To keep training fast on GPUs, the authors design a **hardware-aware parallel scan**. A fused kernel runs an associative prefix scan inside fast on-chip SRAM instead of writing expanded states to slow high-bandwidth memory (HBM), and recomputes intermediate states during backpropagation.

## The method

Drag left and right to vary the step size $\Delta$ on filler tokens (positions 2 to 4) for the illustrative sequence $x = [2.0, -1.0, 0.5, 0.0]$ with $a = -1.0$ and $b = c = 1.0$. Token 1 keeps $\Delta_1 = 1.0$. Watch the cobalt state stay high when $\Delta$ is tiny and collapse when $\Delta$ grows.

```p5
// @title How step size controls selective memory
// @height 330
// @caption Drag left and right to change delta on filler tokens 2, 3 and 4.
function sketch(p, size) {
  var dtFill = 0.05;
  var xs = [2.0, -1.0, 0.5, 0.0];
  var a = -1.0, b = 1.0;

  function traceStates(deltas) {
    var h = 0.0;
    var out = [];
    for (var i = 0; i < xs.length; i++) {
      var ab = Math.exp(deltas[i] * a);
      var bb = ((ab - 1.0) / a) * b;
      h = ab * h + bb * xs[i];
      out.push(h);
    }
    return out;
  }

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    dtFill = p.constrain(p.map(p.mouseX, 40, p.width - 40, 0.02, 1.5), 0.02, 1.5);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 64, R = p.width - 28, T = 52, B = p.height - 54;
    var yMin = -0.3, yMax = 1.6;
    function X(idx) { return L + ((idx + 0.5) / xs.length) * (R - L); }
    function Y(v) { return B - ((v - yMin) / (yMax - yMin)) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    var ticks = [0.0, 0.5, 1.0, 1.5];
    for (var k = 0; k < ticks.length; k++) {
      p.line(L, Y(ticks[k]), R, Y(ticks[k]));
    }
    p.stroke(20, 24, 31);
    p.line(L, Y(0), R, Y(0));
    p.line(L, T, L, B);

    var fixedH = traceStates([0.7, 0.7, 0.7, 0.7]);
    var selH = traceStates([1.0, dtFill, dtFill, dtFill]);

    p.stroke(110, 118, 129);
    p.strokeWeight(2);
    for (var i = 0; i < xs.length - 1; i++) {
      p.line(X(i), Y(fixedH[i]), X(i + 1), Y(fixedH[i + 1]));
    }
    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    for (i = 0; i < xs.length - 1; i++) {
      p.line(X(i), Y(selH[i]), X(i + 1), Y(selH[i + 1]));
    }

    p.noStroke();
    for (i = 0; i < xs.length; i++) {
      p.fill(110, 118, 129);
      p.circle(X(i), Y(fixedH[i]), 8);
      p.fill(i === 3 ? 255 : 36, i === 3 ? 79 : 70, i === 3 ? 31 : 216);
      p.circle(X(i), Y(selH[i]), i === 3 ? 12 : 9);
    }

    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (k = 0; k < ticks.length; k++) {
      p.text(ticks[k].toFixed(1), L - 8, Y(ticks[k]));
    }
    p.textAlign(p.CENTER, p.TOP);
    for (i = 0; i < xs.length; i++) {
      p.text("t=" + (i + 1) + " (x=" + xs[i].toFixed(1) + ")", X(i), B + 8);
    }
    p.text("hidden state h across sequence", (L + R) / 2, B + 28);

    var aKeep = Math.exp(dtFill * a);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Filler delta = " + dtFill.toFixed(2) + " | retention exp(delta*a) = " + aKeep.toFixed(3) + " | final h4 = " + selH[3].toFixed(3), L + 4, 14);
    p.fill(36, 70, 216);
    p.text("Selective state", L + 4, 32);
    p.fill(110, 118, 129);
    p.text("Fixed LTI (delta = 0.70)", L + 124, 32);
  };
}
```

In continuous time, a single channel obeys $h'(t) = a h(t) + b x(t)$ and $y(t) = c h(t)$. Zero-order hold (ZOH) discretization converts those parameters into step-by-step updates using the input-dependent step size $\Delta_t > 0$ (produced through a softplus activation):

$$
\bar{a}_t = \exp(\Delta_t a), \qquad \bar{b}_t = \frac{\exp(\Delta_t a) - 1}{a}\, b_t
$$

$$
h_t = \bar{a}_t h_{t-1} + \bar{b}_t x_t, \qquad y_t = c_t h_t
$$

Here $h_t$ is the hidden state at token $t$, $x_t$ is the input value, $a < 0$ is the fixed decay rate, $b_t$ and $c_t$ are the input-dependent write and read weights, and $\Delta_t$ controls the effective step length. When $\Delta_t$ is large, $\bar{a}_t$ shrinks toward zero and $\bar{b}_t$ grows, so the model resets old memory and writes the new token. When $\Delta_t$ is close to zero, $\bar{a}_t \approx 1$ and $\bar{b}_t \approx 0$, so the model ignores the token and preserves its state. (For small $|\Delta_t a|$, $\bar{b}_t$ is well approximated by the first-order term $\Delta_t b_t$.)

Each Mamba block wraps this selective SSM (S6) in one gated layer: a linear projection splits into two paths, one goes through a short depthwise convolution, SiLU, and the selective SSM, then multiplies the SiLU gate before an output projection. There are no separate attention and feed-forward blocks.

Although $\bar{a}_t$ and $\bar{b}_t$ vary by step, the recurrence $h_t = \bar{a}_t h_{t-1} + u_t$ ($u_t = \bar{b}_t x_t$) stays associative. Composing $(a_2, u_2) \circ (a_1, u_1) = (a_2 a_1,\, a_2 u_1 + u_2)$ lets a parallel prefix scan compute all states in logarithmic depth with linear work.

## The worked example

Use illustrative scalar values $a = -1.0$, $b = 1.0$, $c = 1.0$, initial state $h_0 = 0$, and the 4-token sequence $x = [2.0, -1.0, 0.5, 0.0]$. Token 1 is a signal to remember; tokens 2 and 3 are filler to ignore; token 4 is a readout.

First, run a **fixed LTI schedule** with $\Delta_t = 0.70$ at every step. That gives $\bar{a}_t = e^{-0.7} = 0.497$ and $\bar{b}_t = (0.497 - 1)/(-1) = 0.503$:

| Step | $x_t$ | $\Delta_t$ | $\bar{a}_t$ | $\bar{b}_t$ | Fixed $h_t$ |
|---|---|---|---|---|---|
| 1 | 2.0 | 0.70 | 0.497 | 0.503 | 1.007 |
| 2 | -1.0 | 0.70 | 0.497 | 0.503 | -0.003 |
| 3 | 0.5 | 0.70 | 0.497 | 0.503 | 0.250 |
| 4 | 0.0 | 0.70 | 0.497 | 0.503 | 0.124 |

Now run a **selective schedule** with $\Delta = [1.00, 0.05, 0.05, 0.05]$. Token 1 writes strongly ($\bar{a}_1 = 0.368$, $\bar{b}_1 = 0.632$), while tokens 2 to 4 hold the state ($\bar{a}_t = 0.951$, $\bar{b}_t = 0.049$):

| Step | $x_t$ | $\Delta_t$ | $\bar{a}_t$ | $\bar{b}_t$ | Selective $h_t$ |
|---|---|---|---|---|---|
| 1 | 2.0 | 1.00 | 0.368 | 0.632 | 1.264 |
| 2 | -1.0 | 0.05 | 0.951 | 0.049 | 1.154 |
| 3 | 0.5 | 0.05 | 0.951 | 0.049 | 1.122 |
| 4 | 0.0 | 0.05 | 0.951 | 0.049 | 1.067 |

With fixed parameters, filler token $-1.0$ erases the signal and leaves $h_4 = 0.124$. With selective step sizes, the signal survives all three later steps and leaves $h_4 = 1.067$, more than eight times stronger. Notice also that for $\Delta = 0.05$, the exact ZOH coefficient $\bar{b} = 0.049$ nearly matches the Euler approximation $\Delta b = 0.050$, whereas at $\Delta = 1.00$ they diverge ($0.632$ vs $1.000$).

## Try it in Python

This script reproduces both tables, compares ZOH with Euler discretization, and verifies that a parallel associative prefix scan matches the sequential recurrence to floating-point precision.

```python
import math
import numpy as np

a, b, c = -1.0, 1.0, 1.0
x = np.array([2.0, -1.0, 0.5, 0.0])

def run_ssm(deltas):
    h = 0.0
    rows = []
    for t, (dt, xt) in enumerate(zip(deltas, x), start=1):
        a_bar = math.exp(dt * a)
        b_bar = ((a_bar - 1.0) / a) * b
        h = a_bar * h + b_bar * xt
        rows.append((t, dt, xt, a_bar, b_bar, h, c * h))
    return rows

def parallel_scan(deltas):
    # Associative operator: (a2, u2) o (a1, u1) = (a2 * a1, a2 * u1 + u2)
    pairs = []
    for dt, xt in zip(deltas, x):
        a_bar = math.exp(dt * a)
        u_t = ((a_bar - 1.0) / a) * b * xt
        pairs.append((a_bar, u_t))
    step = 1
    while step < len(pairs):
        updated = pairs.copy()
        for i in range(step, len(pairs)):
            a2, u2 = pairs[i]
            a1, u1 = pairs[i - step]
            updated[i] = (a2 * a1, a2 * u1 + u2)
        pairs = updated
        step *= 2
    return [u for _, u in pairs]

for label, ds in [("Fixed LTI", [0.7, 0.7, 0.7, 0.7]), ("Selective", [1.0, 0.05, 0.05, 0.05])]:
    print(f"=== {label} ===")
    for t, dt, xt, ab, bb, h, y in run_ssm(ds):
        print(f"t={t} dt={dt:.2f} x={xt:4.1f} a_bar={ab:.3f} b_bar={bb:.3f} h={h:.3f} y={y:.3f}")

sel_deltas = [1.0, 0.05, 0.05, 0.05]
seq_h = [r[5] for r in run_ssm(sel_deltas)]
scan_h = parallel_scan(sel_deltas)
print("parallel scan h:", [round(float(v), 3) for v in scan_h])
print("max abs diff:", max(abs(s - q) for s, q in zip(scan_h, seq_h)))
for dt in [0.05, 0.7, 1.0]:
    print(f"dt={dt:.2f}: ZOH={((math.exp(dt * a) - 1.0) / a) * b:.3f}, Euler={dt * b:.3f}")
```

## What to reproduce

To verify the selection mechanism without GPU kernels:

1. **Build a selective copy task.** Generate random sequences where a handful of marked tokens sit among many blank filler tokens, followed by a readout prompt after a variable gap.
2. **Compare fixed vs input-dependent gates.** Train a tiny model with constant $\Delta, B, C$ against one where $\Delta_t, B_t, C_t$ come from linear projections of $x_t$.
3. **Check the scan.** Assert that your parallel prefix scan matches a simple sequential loop across random sequence lengths and step sizes.

## Where the paper stops

A selective SSM compresses the entire prefix into a fixed-size hidden state $h_t$. That makes inference fast and keeps memory constant, yet it also bounds how much verbatim detail the model can store. Exact lookup of arbitrary strings or copying very long random sequences remains harder than for attention, which keeps every previous key and value explicitly in memory.

### Where this shows up in LLMs

Pure state-space language models and hybrid architectures build directly on Mamba's selective scan. In practice, many recent long-context designs interleave selective SSM layers with a smaller number of standard self-attention layers, keeping most layers linear-time while retaining attention's exact recall where it matters most.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why can classical linear time-invariant SSMs not solve content-aware tasks like selective copying easily?",
      "options": [
        "They cannot run on sequences longer than 16 tokens",
        "They require a causal mask during inference",
        "Their transition parameters stay fixed regardless of the input token, so they cannot choose what to keep or ignore",
        "They store a quadratic key-value cache"
      ],
      "answer": 2,
      "explain": "Because A, B, C, and delta do not depend on x_t in an LTI model, filler tokens and important tokens are weighted by the same schedule. Selective SSMs make delta, B, and C functions of the input."
    },
    {
      "q": "In the worked example, what happens to the hidden state h4 when filler tokens use delta = 0.05 instead of delta = 0.70?",
      "options": [
        "It stays much larger (1.067 instead of 0.124) because exp(delta * a) stays close to 1",
        "It drops to 0.000 immediately",
        "It doubles to 2.528",
        "It matches the fixed LTI value exactly"
      ],
      "answer": 0,
      "explain": "With a = -1.0 and delta = 0.05, retention is 0.951 and the write weight is only 0.049, so filler barely perturbs the stored signal. With delta = 0.70, retention drops to 0.497 per step and filler wipes the state down to 0.124."
    },
    {
      "q": "Why does Mamba need a hardware-aware parallel scan instead of the global convolution used in earlier SSMs?",
      "options": [
        "Convolutions cannot run on GPUs",
        "Global convolutions require floating-point 64 arithmetic",
        "The paper removes the hidden state entirely",
        "Input-dependent parameters break time-invariance, so a single convolution kernel no longer applies"
      ],
      "answer": 3,
      "explain": "A convolution assumes the same filter applies at every step. Because a_bar_t, b_bar_t, and c_t vary with t, Mamba uses an associative parallel prefix scan inside fast SRAM to stay parallel and avoid HBM bottlenecks."
    },
    {
      "q": "What is the main trade-off of Mamba's fixed-size hidden state compared with self-attention during inference?",
      "options": [
        "Memory grows quadratically with context length",
        "Inference uses constant state memory, but exact recall of arbitrary past detail is bounded by the finite state size",
        "It requires recomputing all past tokens at every generated step",
        "It cannot process causal text"
      ],
      "answer": 1,
      "explain": "Mamba avoids the growing KV cache by keeping a fixed-size state per layer, which is great for long sequences. The cost is that compression into a finite vector limits exact retrieval compared with attention's explicit history."
    }
  ]
}
```
