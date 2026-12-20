---
title: "LSTM and GRU"
summary: "Gates in LSTM and GRU cells regulate what is remembered, overwritten, and exposed, giving gradients an additive path across long sequences."
---

A plain recurrent neural network (RNN) updates its hidden state by multiplying by a weight matrix and passing through a squashing function like $\tanh$ at every step. Across ten or fifty tokens, multiplying by the same small factor over and over shrinks gradients toward zero, so the model forgets early context. Long Short-Term Memory (LSTM) and Gated Recurrent Unit (GRU) cells fix this with learned gates that let information flow forward almost unchanged.

Drag left and right in the sketch below to change the forget gate value $f$. Compare the blue curve ($f^t$, the fraction of memory kept after $t$ steps) with the orange reference curve ($0.5^t$, showing rapid decay). Notice how raising $f$ from 0.50 to 0.90 transforms ten-step retention from nearly zero to more than a third of the original signal.

```p5
// @title Memory retention across time steps
// @height 330
// @caption Drag left and right to adjust the forget gate f from 0.10 to 0.98.
function sketch(p, size) {
  var f = 0.90;
  var Tmax = 12;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    f = p.constrain(p.map(p.mouseX, 52, p.width - 24, 0.10, 0.98), 0.10, 0.98);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 52, R = p.width - 24, T = 44, B = p.height - 46;
    function X(t) { return L + (t / Tmax) * (R - L); }
    function Y(v) { return B - v * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0.25; g <= 1.0; g += 0.25) { p.line(L, Y(g), R, Y(g)); }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    // Reference decay at 0.5^t
    p.stroke(255, 79, 31);
    p.strokeWeight(2);
    p.noFill();
    p.beginShape();
    for (var t = 0; t <= Tmax; t++) { p.vertex(X(t), Y(Math.pow(0.5, t))); }
    p.endShape();

    // Active forget gate curve f^t
    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    p.beginShape();
    for (t = 0; t <= Tmax; t++) { p.vertex(X(t), Y(Math.pow(f, t))); }
    p.endShape();

    var y10 = Math.pow(f, 10);
    p.noStroke();
    p.fill(14, 140, 122);
    p.circle(X(10), Y(y10), 10);
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("t = 10: " + y10.toFixed(3), X(10) - 6, Y(y10) - 8);

    p.fill(36, 70, 216);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Forget gate f = " + f.toFixed(2) + " (f^t)", L + 8, 12);
    p.fill(255, 79, 31);
    p.text("Rapid decay reference (0.5^t)", L + 220, 12);

    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text("1.0", L - 8, Y(1.0));
    p.text("0.5", L - 8, Y(0.5));
    p.text("0.0", L - 8, Y(0.0));
    p.textAlign(p.CENTER, p.TOP);
    for (t = 0; t <= Tmax; t += 2) { p.text(t, X(t), B + 6); }
    p.text("Time step t", (L + R) / 2, B + 24);
  };
}
```

## The idea

An **LSTM** cell, introduced by Hochreiter and Schmidhuber in "Long Short-Term Memory" (1997), splits its memory into two vectors: a hidden state $h_t$ (what it outputs now) and a cell state $c_t$ (a long-term conveyor belt). Three sigmoid gates, each outputting numbers between 0 and 1, control traffic on that belt:

- The **forget gate** $f_t$ decides how much of the previous cell state $c_{t-1}$ to keep.
- The **input gate** $i_t$ decides how much of a new candidate vector $\tilde{c}_t$ to write in.
- The **output gate** $o_t$ decides how much of the updated cell state to expose as $h_t$.

Because $c_t$ updates by **adding** the new content to $f_t \odot c_{t-1}$ rather than overwriting everything through a matrix multiply and $\tanh$, gradients can flow backwards across many steps whenever $f_t$ stays close to 1.

A **GRU** cell, introduced by Cho, van Merriënboer, Gulcehre, Bahdanau, Bougares, Schwenk, and Bengio in "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation" (2014), simplifies this design. It merges the cell and hidden state into one vector $h_t$ and uses two gates: an **update gate** $z_t$ that blends old and new state directly, and a **reset gate** $r_t$ that filters how much past state informs the new candidate. Fewer gates mean 25 percent fewer parameters than an LSTM of the same hidden size.

## The formulas

For an input $x_t$ and previous hidden state $h_{t-1}$ concatenated as $[h_{t-1}, x_t]$, with elementwise multiplication $\odot$ and sigmoid $\sigma$:

$$
f_t = \sigma(W_f [h_{t-1}, x_t] + b_f), \qquad i_t = \sigma(W_i [h_{t-1}, x_t] + b_i)
$$
$$
\tilde{c}_t = \tanh(W_c [h_{t-1}, x_t] + b_c), \qquad c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t
$$
$$
o_t = \sigma(W_o [h_{t-1}, x_t] + b_o), \qquad h_t = o_t \odot \tanh(c_t)
$$

Here $W_f, W_i, W_c, W_o$ are learned weight matrices and $b_f, b_i, b_c, b_o$ are learned bias vectors.

In a GRU cell:

$$
z_t = \sigma(W_z [h_{t-1}, x_t] + b_z), \qquad r_t = \sigma(W_r [h_{t-1}, x_t] + b_r)
$$
$$
\tilde{h}_t = \tanh(W_h [r_t \odot h_{t-1}, x_t] + b_h), \qquad h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t
$$

Here $z_t$ and $r_t$ are the update and reset gates, and $\tilde{h}_t$ is the candidate hidden state.

## The worked example

Use illustrative scalar values ($d = 1, m = 1$) with $x_t = 1.0$, $h_{t-1} = 0.0$, and $c_{t-1} = 0.5$. Let each gate take weights $[w_h, w_x]$ applied to $[h_{t-1}, x_t]$:

| Gate or state | Weights $[w_h, w_x]$, bias $b$ | Pre-activation | Output |
|---|---|---|---|
| Forget $f_t$ | $[0.5, 1.0],\; 0.5$ | $1.500$ | $\sigma(1.5) = 0.818$ |
| Input $i_t$ | $[0.5, 1.0],\; -0.5$ | $0.500$ | $\sigma(0.5) = 0.622$ |
| Candidate $\tilde{c}_t$ | $[0.5, 1.0],\; 0.0$ | $1.000$ | $\tanh(1.0) = 0.762$ |
| Output $o_t$ | $[0.5, 0.5],\; 0.0$ | $0.500$ | $\sigma(0.5) = 0.622$ |

The new cell state is $c_t = 0.818 \times 0.5 + 0.622 \times 0.762 = 0.883$. The hidden state is $h_t = 0.622 \times \tanh(0.883) = 0.441$. Notice that the cell keeps most of $c_{t-1}$ and adds the scaled new candidate cleanly.

For a scalar GRU with $h_{t-1} = 0.5$ and $x_t = 1.0$ (zero biases, $w_z = [0.5, 1.0]$, $w_r = [0.5, 0.5]$, $w_h = [0.5, 1.0]$): $z_t = 0.777$, $r_t = 0.679$, $\tilde{h}_t = 0.824$, and $h_t = (1 - 0.777) \times 0.5 + 0.777 \times 0.824 = 0.752$.

Compare parameter counts for hidden size $d = 128$ and input size $m = 64$, using one bias vector per gate:

- Vanilla RNN: $d(d + m + 1) = 24{,}704$
- GRU: $3d(d + m + 1) = 74{,}112$
- LSTM: $4d(d + m + 1) = 98{,}816$

Across 10 steps with a constant forget factor, retention is $0.90^{10} = 0.3487$, $0.70^{10} = 0.0282$, and $0.50^{10} = 0.0010$. Keeping $f$ close to 1 is what lets the memory survive long distances.

## Code

This script reproduces the LSTM step, GRU step, retention numbers, and parameter counts.

```python
import numpy as np

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

u = np.array([0.0, 1.0])  # [h_prev, x_t]
c_prev = 0.5
f_t = sigmoid(np.array([0.5, 1.0]) @ u + 0.5)
i_t = sigmoid(np.array([0.5, 1.0]) @ u - 0.5)
c_tilde = np.tanh(np.array([0.5, 1.0]) @ u)
c_t = f_t * c_prev + i_t * c_tilde
o_t = sigmoid(np.array([0.5, 0.5]) @ u)
h_t = o_t * np.tanh(c_t)
print("LSTM:", "f", round(float(f_t), 3), "i", round(float(i_t), 3),
      "c_tilde", round(float(c_tilde), 3), "c_t", round(float(c_t), 3),
      "o", round(float(o_t), 3), "h_t", round(float(h_t), 3))

h_gp, x_t = 0.5, 1.0
ug = np.array([h_gp, x_t])
z_t = sigmoid(np.array([0.5, 1.0]) @ ug)
r_t = sigmoid(np.array([0.5, 0.5]) @ ug)
h_tilde = np.tanh(np.array([0.5, 1.0]) @ np.array([r_t * h_gp, x_t]))
h_gru = (1.0 - z_t) * h_gp + z_t * h_tilde
print("GRU:", "z", round(float(z_t), 3), "r", round(float(r_t), 3),
      "h_tilde", round(float(h_tilde), 3), "h_t", round(float(h_gru), 3))

for factor in (0.90, 0.70, 0.50):
    print(f"retention {factor:.2f}^10 =", round(factor ** 10, 4))

d, m = 128, 64
print("params RNN/GRU/LSTM:", d * (d + m + 1), 3 * d * (d + m + 1), 4 * d * (d + m + 1))
```

## Where this shows up in LLMs

Decoder-only LLMs replaced recurrent cells with parallel self-attention so training scales across large GPU clusters. Yet the gating ideas from LSTMs and GRUs live on: residual connections mirror the additive cell-state highway, SwiGLU and GeGLU feed-forward layers use learned elementwise gates, and modern linear-time sequence architectures (such as gated linear RNNs and selective state-space models) rely on input-dependent decay gates that directly generalise the LSTM forget gate.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which structural feature of an LSTM cell helps preserve gradients across many time steps?",
      "options": [
        "Replacing all biases with zeros",
        "An additive update path along the cell state controlled by the forget gate",
        "Using ReLU instead of sigmoid on every gate",
        "Computing attention across all previous hidden states"
      ],
      "answer": 1,
      "explain": "Adding the gated new candidate to f_t * c_{t-1} creates a near-identity path when f_t is close to 1, preventing repeated shrinkage from matrix multiplies and tanh derivatives."
    },
    {
      "q": "In the worked example, why is the retention factor at f = 0.90 after 10 steps so much larger than at f = 0.50?",
      "options": [
        "Because 0.90^10 = 0.3487 while 0.50^10 = 0.0010",
        "Because 0.90 is multiplied by 10 instead of raised to a power",
        "Because the output gate doubles the forget gate every step",
        "Because GRU cells clamp decay at 0.30"
      ],
      "answer": 0,
      "explain": "Decay compounds multiplicatively over time steps. Even a modest gap between 0.90 and 0.50 grows into more than a 300x difference after 10 steps."
    },
    {
      "q": "How many parameters does a GRU have compared with an LSTM of the same hidden size d and input size m (with one bias per gate)?",
      "options": [
        "Twice as many",
        "The exact same number",
        "One quarter as many",
        "Three quarters as many"
      ],
      "answer": 3,
      "explain": "A GRU uses three gate-sized blocks (3d(d + m + 1)) while an LSTM uses four (4d(d + m + 1)), giving a 3 to 4 ratio."
    },
    {
      "q": "How does a GRU avoid keeping a separate cell state vector c_t?",
      "options": [
        "It drops memory completely and only reads the current token",
        "It stores past states in an external hash table",
        "It merges the cell and hidden state and blends old and new with an update gate z_t",
        "It runs two independent vanilla RNNs in parallel"
      ],
      "answer": 2,
      "explain": "The GRU equation h_t = (1 - z_t) * h_{t-1} + z_t * h_tilde uses a single state vector with coupled forgetting and writing."
    }
  ]
}
```
