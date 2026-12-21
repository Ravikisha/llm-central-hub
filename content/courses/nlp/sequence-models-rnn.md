---
title: "Sequence models and recurrence"
summary: "A recurrent network reads one token at a time and carries a hidden state forward as its memory. That memory is shaped by every step, and early information fades along the way."
---

Language arrives one token after another, and the meaning of a word often depends on words far back in the sentence. "The keys that were on the table by the door are missing" needs "keys" to agree with "are", even though four words sit between them. A model that reads a sequence needs a way to carry information forward.

The **recurrent neural network (RNN)** does this with a loop. It reads one token, updates a small vector that summarises what it has seen, and passes that vector to the next step. The vector is the **hidden state**, and it is the network's memory.

Below is the same network unrolled in time. Each box is the same set of weights applied at one step. The arrows along the top carry the hidden state from left to right.

```mermaid
flowchart LR
    h0["h0: zeros"] --> c1["RNN cell"]
    x1["x1: the"] --> c1
    c1 -->|"h1"| c2["RNN cell"]
    x2["x2: cat"] --> c2
    c2 -->|"h2"| c3["RNN cell"]
    x3["x3: sat"] --> c3
    c3 -->|"h3"| c4["RNN cell"]
    x4["x4: down"] --> c4
    c4 -->|"h4"| out["output for the next word"]
```

## The idea

At each step the cell combines two things: the new token and the memory so far. It mixes them, squashes the result into a fixed range, and stores it as the new memory. The same mixing rule runs at every step, so the network can read sequences of any length with a fixed number of weights.

Because the memory is updated at every step, the state at step $t$ depends on the whole history up to $t$. Information from the first token has to survive every update to influence the last one. The hidden state is a bottleneck: all of the past must fit into a vector of fixed size.

## The formula

For a simple RNN with a hidden state of size $d$, the update is:

$$
h_t = \tanh\left(W_h\, h_{t-1} + W_x\, x_t + b\right)
$$

Each symbol in words: $h_t$ is the hidden state after reading token $t$, and $h_{t-1}$ is the state before it. $x_t$ is the embedding of the current token, $W_h$ and $W_x$ are weight matrices that the network learns, and $b$ is a bias vector. The function $\tanh$ squashes each entry into the range from $-1$ to $1$.

## The worked example

Make everything a single number, so each step is one line of arithmetic. Set $h_0 = 0$, the recurrent weight $w = 0.5$, and the input weight $u = 1$. The input is a spike: $x_1 = 1$, and $x_2 = x_3 = x_4 = 0$. The rule becomes $h_t = \tanh(w\, h_{t-1} + u\, x_t)$.

- Step 1: $h_1 = \tanh(0.5 \times 0 + 1 \times 1) = \tanh(1) \approx 0.762$.
- Step 2: $h_2 = \tanh(0.5 \times 0.762 + 0) = \tanh(0.381) \approx 0.363$.
- Step 3: $h_3 = \tanh(0.5 \times 0.363) = \tanh(0.182) \approx 0.180$.
- Step 4: $h_4 = \tanh(0.5 \times 0.180) = \tanh(0.090) \approx 0.090$.

The input arrived once, at step 1, and its trace is 0.762, then 0.363, then 0.180, then 0.090. Each step roughly halves it, because the recurrent weight is 0.5 and tanh is close to a straight line for small values. Four steps later the input still registers, but only just. With 100 steps and a weight of 0.5, the trace would be too small to matter in practice.

Now change the recurrent weight to $w = 1$. Each step keeps the trace nearly intact, so the memory lasts. The network can hold onto information longer. But a weight above 1 makes the trace grow, and training then becomes unstable. This tug between forgetting and exploding is the core difficulty of recurrent models.

## Why long-range dependencies are hard

Training an RNN means adjusting the weights so that the output matches the data. The learning signal from an error at step 100 must travel back through all 100 steps to reach the weights that handled step 1. At each step that signal is multiplied by a factor similar to the recurrent weight.

If the factor is below 1, the signal shrinks exponentially as it travels back. The weights for early tokens barely change, so the network cannot learn that "keys" must agree with "are". This is the **vanishing gradient** problem. If the factor is above 1, the signal grows, which is the **exploding gradient** problem. Gradient clipping handles explosions in practice. Vanishing is harder, and it is the reason architectures with gated memory were designed.

The p5 sketch below shows the fading directly. Drag left and right to change the recurrent weight. The bars are the hidden state after one input spike.

```p5
// @title Information fading through time
// @height 340
// @caption Drag left and right to change the recurrent weight w. Each bar is the hidden state at one step after a single input spike.
function sketch(p, size) {
  var w = 0.5, steps = 10;
  function setW() {
    w = Math.max(0, Math.min(1.2, 1.2 * p.mouseX / p.width));
  }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mousePressed = setW;
  p.mouseDragged = setW;
  p.draw = function () {
    p.background(250, 250, 251);
    var h = 0, left = 40, base = p.height - 60, top = 90;
    var cellW = (p.width - 2 * left) / steps, barMax = base - top;
    p.noStroke();
    for (var t = 0; t < steps; t++) {
      var x = t === 0 ? 1 : 0;
      h = Math.tanh(w * h + x);
      var bh = h * barMax;
      var isInput = t === 0;
      p.fill(isInput ? 255 : 36, isInput ? 79 : 70, isInput ? 31 : 216);
      p.rect(left + t * cellW + 6, base - bh, cellW - 12, bh);
      p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.CENTER, p.TOP);
      p.text("t" + (t + 1), left + t * cellW + cellW / 2, base + 6);
      p.textAlign(p.CENTER, p.BOTTOM);
      p.text(h.toFixed(2), left + t * cellW + cellW / 2, base - bh - 4);
    }
    p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("Recurrent weight w = " + w.toFixed(2) + " (drag left or right)", 14, 12);
    p.fill(110, 118, 129);
    p.text("Orange: the input arrives at t1. Blue: the state carried forward.", 14, 32);
  };
}
```

## Try it

The trace from the worked example, plus the same calculation for a weight of 1, so you can see the memory persist.

```python
import math

def trace(w, steps=4):
    h = 0.0
    values = []
    for t in range(steps):
        x = 1.0 if t == 0 else 0.0
        h = math.tanh(w * h + x)
        values.append(round(h, 3))
    return values

print("w = 0.5:", trace(0.5))
print("w = 1.0:", trace(1.0))

# A longer run with the weight 0.5 shows the trace almost disappearing.
long_run = trace(0.5, steps=20)
print("step 20 with w = 0.5:", long_run[-1])
```

## Where this shows up in LLMs

Recurrent networks were the standard for language before transformers. Transformers replaced the single hidden state with attention, which lets each token look directly at any earlier token instead of relying on a memory that fades. The problem the RNN exposed, that information must survive a long chain of steps to be used, is the reason attention was such a large change.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In an RNN, what is the hidden state?",
      "options": [
        "The list of all past tokens, stored in full",
        "A fixed-size vector that summarises the sequence so far and is updated at each step",
        "The output vocabulary",
        "The learning rate of the network"
      ],
      "answer": 1,
      "explain": "The hidden state is a fixed-size memory. Everything the network remembers must fit into it, which is the source of the bottleneck."
    },
    {
      "q": "Using the worked example with w = 0.5 and one input spike, the trace after step 2 is about 0.363. What is the trace after step 3?",
      "options": ["0.500", "0.363", "0.762", "0.180"],
      "answer": 3,
      "explain": "Step 3 computes tanh(0.5 × 0.363) = tanh(0.182) ≈ 0.180. The value 0.363 is the state after step 2, not step 3."
    },
    {
      "q": "Why do gradients vanish over long sequences in a simple RNN?",
      "options": [
        "The tokens are too short to carry signal",
        "The learning signal is multiplied by a factor below 1 at each step as it travels back, so it shrinks",
        "The vocabulary is too large",
        "Each step uses a different set of weights"
      ],
      "answer": 1,
      "explain": "Each backward step scales the signal by a factor similar to the recurrent weight. Repeated over many steps, a factor below 1 drives the signal toward zero."
    },
    {
      "q": "What does a recurrent weight above 1 cause over many steps?",
      "options": [
        "The memory vanishes faster",
        "The memory is erased at every step",
        "The state can grow without bound, and gradients can explode",
        "Nothing changes, because tanh caps the values"
      ],
      "answer": 2,
      "explain": "A weight above 1 amplifies the state and the learning signal at each step. Tanh bounds the state itself, but the gradient can still explode, which is why clipping is used."
    }
  ]
}
```
