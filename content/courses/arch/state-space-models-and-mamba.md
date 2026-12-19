---
title: "State space models and Mamba"
summary: "A state space model squeezes the past into one fixed-size vector, updated once per token. Mamba lets that update depend on the input, so the model chooses what to keep."
---

Attention keeps every past token and looks back at all of them, so its memory grows with the context. A recurrent network does the opposite. It compresses the past into one state vector and updates that vector as each token arrives. State space models (SSMs) are a clean, linear form of that idea. Mamba is a design that makes the update depend on the input, which lets it decide what to keep.

## The picture

Follow one step of the diagram from left to right. The new input is scaled by $B$, the old state is scaled by $A$, and the two are added to form the new state. The new state then produces the output. The dotted arrow shows that this state becomes the "old state" for the next token.

```mermaid
flowchart LR
    X["input x_t"] --> MB["multiply by B"]
    HP["previous state h_(t-1)"] --> MA["multiply by A"]
    MB --> ADD["add"]
    MA --> ADD
    ADD --> H["new state h_t"]
    H --> MC["multiply by C"]
    MC --> Y["output y_t"]
    H -. "is the old state at step t+1" .-> HP
```

## The idea

The model has two equations. For each step $t$:

$$
h_t = A\, h_{t-1} + B\, x_t, \qquad y_t = C\, h_t
$$

Here $x_t$ is the input at step $t$, $h_t$ is the hidden state (a vector, carried from step to step), and $A$, $B$ and $C$ are learned matrices. $A$ says how much of the old state survives, $B$ says how the input enters the state, and $C$ says how the state becomes the output $y_t$. When the state is a single number, all of these are plain numbers too.

Two properties follow directly from these equations.

**Constant memory per step.** To compute $h_t$ you need only $h_{t-1}$ and $x_t$. The state has the same size whether the sequence is ten tokens or a million, so generation needs no growing cache.

**Parallel training.** Unroll the recurrence and each output is a weighted sum of all earlier inputs. The weights depend only on the position gap, not on the content, so they form a fixed kernel $K_k = C A^{k} B$. Training can then compute every output at once as a convolution of the input with $K$. Here $k$ is how many steps back an input is, and $A^{k}$ shrinks as $k$ grows when $A$ is below one, so older inputs count for less.

The catch is that in a plain SSM, $A$, $B$ and $C$ are the same for every token. The 2023 paper "Mamba: Linear-Time Sequence Modeling with Selective State Spaces" lets $B$, $C$ and the step size depend on the current input. This is the selective part. The model can now write a token into its state, or let it pass, depending on what the token is. The price is that the kernel is no longer fixed, so the convolution shortcut does not apply, and Mamba uses a parallel scan instead.

## The worked example

Take the scalar case with $A = 0.5$, $B = 1$, $C = 1$, a starting state $h_0 = 0$, and four inputs $x = (1, 2, 3, 4)$. Run the recurrence step by step:

| Step $t$ | Input $x_t$ | New state $h_t = 0.5\, h_{t-1} + x_t$ | Output $y_t = h_t$ |
|---|---|---|---|
| 1 | 1 | $0.5 \cdot 0 + 1 = 1.0$ | 1.0 |
| 2 | 2 | $0.5 \cdot 1.0 + 2 = 2.5$ | 2.5 |
| 3 | 3 | $0.5 \cdot 2.5 + 3 = 4.25$ | 4.25 |
| 4 | 4 | $0.5 \cdot 4.25 + 4 = 6.125$ | 6.125 |

Now compute the same outputs with the kernel. Since $C = 1$ and $B = 1$, the kernel is $K_k = 0.5^{k}$, giving $(1, 0.5, 0.25, 0.125)$. The output at step 4 is the sum of each input times its kernel weight, with the newest input weighted most:

$$
y_4 = 1 \cdot x_4 + 0.5 \cdot x_3 + 0.25 \cdot x_2 + 0.125 \cdot x_1 = 4 + 1.5 + 0.5 + 0.125 = 6.125
$$

This matches the recurrence. The kernel also shows the memory of the model: the input from three steps back still counts, but only one eighth as much as the newest input.

## The code

The script runs both routes and checks that they agree.

```python
import numpy as np

A, B, C = 0.5, 1.0, 1.0
x = np.array([1.0, 2.0, 3.0, 4.0])

# Recurrence: h_t = A h_{t-1} + B x_t, y_t = C h_t, with h_0 = 0
h = 0.0
rec = []
for t, xt in enumerate(x, start=1):
    h = A * h + B * xt
    rec.append(C * h)
    print(f"t={t} x={xt} h={h} y={C*h}")
print("recurrent outputs:", np.round(rec, 3))

# Convolution kernel K_k = C A^k B
K = np.array([C * A**k * B for k in range(len(x))])
print("kernel:", K)
conv = np.array([sum(K[k] * x[t - k] for k in range(t + 1)) for t in range(len(x))])
print("convolution outputs:", np.round(conv, 3))
print("same output:", np.allclose(rec, conv))
```

The printed lines are `t=1 x=1.0 h=1.0 y=1.0`, `t=2 x=2.0 h=2.5 y=2.5`, `t=3 x=3.0 h=4.25 y=4.25` and `t=4 x=4.0 h=6.125 y=6.125`. Then `kernel: [1.    0.5   0.25  0.125]`, `convolution outputs: [1.    2.5   4.25  6.125]` and `same output: True`.

## Where this shows up in LLMs

Mamba showed that a model with a fixed-size state can be competitive on language tasks while keeping per-token cost flat. Since then, some recent language models mix SSM layers with attention layers, so that most of the stack is cheap to run and a few attention layers can still look back exactly. Attention remembers any token precisely, and an SSM can only keep what its state holds. That trade-off, exact recall against constant memory, is the central design question.

```quiz
{
  "questions": [
    {
      "q": "Why can a state space model generate one token at a time with constant memory?",
      "options": [
        "It stores every past input in a cache",
        "It carries one fixed-size state vector forward from step to step",
        "It recomputes attention over the whole input at each step",
        "It removes the output matrix C"
      ],
      "answer": 1,
      "explain": "Only the previous state and the new input are needed to compute the next state, so the memory does not grow. Storing every input would be the attention approach, which is the tempting wrong answer."
    },
    {
      "q": "In the worked example with A = 0.5, B = 1 and C = 1, what is the output at step 3?",
      "options": [
        "2.5",
        "6.125",
        "3.0",
        "4.25"
      ],
      "answer": 3,
      "explain": "The state at step 3 is 0.5 times 2.5 plus 3, which is 4.25. The output 2.5 is the step 2 value, a tempting slip from counting one step behind."
    },
    {
      "q": "What does the selective, input-dependent part of Mamba mean?",
      "options": [
        "The matrices B, C and the step size are computed from the current input",
        "The state is reset to zero at every token",
        "The output layer is removed",
        "The kernel is fixed when training starts"
      ],
      "answer": 0,
      "explain": "Making B, C and the step size depend on the input lets the model decide whether each token enters the state. A fixed kernel is the plain SSM, which is the opposite of selective."
    },
    {
      "q": "What is the main trade-off of a fixed-size state compared with attention?",
      "options": [
        "It cannot be trained in parallel",
        "It needs a KV cache that grows with length",
        "Memory is constant, but the state may not keep every detail from the past",
        "Memory grows with every token, which makes it slow"
      ],
      "answer": 2,
      "explain": "A fixed state is cheap, but it must compress the past, so exact recall of an old token is not guaranteed. The growing KV cache belongs to attention, which is why the other options describe the wrong model."
    }
  ]
}
```
