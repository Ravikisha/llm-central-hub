---
title: "The transformer block"
summary: "Attention mixes information between tokens, a feedforward layer processes each token alone, and residual connections with layer norm keep the stack trainable."
---

Attention on its own is a weighted average. It moves information between tokens, but it does no extra computation on each token, and stacking attention layers with nothing in between is hard to train. A transformer solves both problems by repeating one block. Each block has four parts: a normalisation step, an attention step, a feedforward step, and a residual connection around each of the two main steps.

Follow the arrows from the input $x$ at the top to the output $y$ at the bottom. The arrows that skip straight across to the "Add" nodes are the residual connections.

```mermaid
flowchart TB
    X["Input x (n x d)"] --> LN1["Layer norm"]
    LN1 --> ATT["Multi-head attention"]
    ATT --> ADD1["Add"]
    X --> ADD1
    ADD1 --> LN2["Layer norm"]
    LN2 --> FF["Feedforward: d to d_ff to d"]
    FF --> ADD2["Add"]
    ADD1 --> ADD2
    ADD2 --> Y["Output y (n x d)"]
```

## The four parts

**Layer norm** rescales each token vector so that its features have mean 0 and variance 1. This keeps the numbers in a range where the next layer behaves well. Real models also learn a scale and an offset for each feature, which this lesson leaves out.

**Attention** lets tokens exchange information, as in the previous lessons.

**Feedforward network** is a small two-layer network applied to each token separately. It widens the vector from $d$ to a larger $d_{\text{ff}}$, applies a nonlinearity, and projects back to $d$. Attention decides what each token gathers, and the feedforward layer decides what to do with it. It never looks at other tokens.

**Residual connection** adds a sublayer's output to its input. The block then only has to learn a change to the vector, and the gradient has a direct path through the addition, which helps very deep stacks train.

The formula, in the arrangement most modern models use (layer norm before each sublayer):

$$
h = x + \operatorname{Attn}(\operatorname{LN}(x)), \qquad y = h + \operatorname{FFN}(\operatorname{LN}(h))
$$

$x$ is the block input and $h$ is the intermediate result after attention. $\operatorname{LN}$ is layer norm, and $\operatorname{FFN}(z) = \max(0, zW_1)\,W_2$ is the feedforward network, with $W_1$ and $W_2$ its weight matrices and $\max(0, \cdot)$ the ReLU nonlinearity. For a vector $z$ with $d$ features, layer norm computes

$$
\operatorname{LN}(z) = \frac{z - \mu}{\sqrt{\sigma^2 + \epsilon}}
$$

where $\mu$ is the mean of the features, $\sigma^2$ is their variance, and $\epsilon$ is a tiny constant that prevents division by zero. The original 2017 design placed the norm after each addition instead. Both arrangements appear in the literature.

## The worked example

Take $n = 3$ tokens, $d = 4$ and $d_{\text{ff}} = 8$. The shapes flow like this:

| step | shape |
| --- | --- |
| input $x$ | $3 \times 4$ |
| layer norm of $x$ | $3 \times 4$ |
| attention output | $3 \times 4$ |
| after the first residual, $h$ | $3 \times 4$ |
| feedforward hidden layer | $3 \times 8$ |
| feedforward output | $3 \times 4$ |
| block output $y$ | $3 \times 4$ |

The shape stays $3 \times 4$ across the whole block, which is what lets blocks be stacked. Only the feedforward hidden layer is wider.

Now the numbers for the first token, whose input row is $x = [1, 0, 2, 0]$.

1. **Mean and variance.** The mean is $(1 + 0 + 2 + 0) / 4 = 0.75$. The deviations are $0.25, -0.75, 1.25, -0.75$, with squares summing to $2.75$, so the variance is $0.6875$ and the standard deviation is $0.829$.
2. **Layer norm.** Dividing each deviation by $0.829$ gives $[0.302, -0.905, 1.508, -0.905]$.
3. **Attention.** For this example attention uses identity projections, so queries, keys and values are all the normalised matrix. The output for the first token is $[0.317, -0.752, 1.275, -0.840]$.
4. **First residual.** Add the input back: $h = [1 + 0.317, \; 0 - 0.752, \; 2 + 1.275, \; 0 - 0.840] = [1.317, -0.752, 3.275, -0.840]$.
5. **Second layer norm and feedforward.** Normalising $h$ gives $[0.335, -0.886, 1.490, -0.939]$. The feedforward network turns that into $[0.028, 0.071, -0.052, -0.175]$.
6. **Second residual.** Add it to $h$: $y = [1.345, -0.680, 3.223, -1.015]$ after rounding.

Step 6 has a rounding detail. Each number above is rounded to three decimals, so adding the rounded values by hand can differ from the rounded result by one in the last digit.

The code below runs the whole block on three tokens and prints the intermediate values, so you can check each step. The feedforward weights are fixed patterns instead of random numbers, so the output is the same every time.

```python
import numpy as np

def layer_norm(x, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)

def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)

def attention(x):
    # one head with identity projections, so Q = K = V = x
    d_k = x.shape[-1]
    return softmax(x @ x.T / np.sqrt(d_k)) @ x

W1 = ((np.arange(32).reshape(4, 8) * 7) % 5 - 2) / 4     # d = 4 to d_ff = 8
W2 = ((np.arange(32).reshape(8, 4) * 3) % 7 - 3) / 10    # d_ff = 8 back to d = 4

def feed_forward(x):
    return np.maximum(0, x @ W1) @ W2

def block(x):
    h = x + attention(layer_norm(x))
    return h + feed_forward(layer_norm(h))

X = np.array([[1.0, 0.0, 2.0, 0.0],
              [0.0, 1.0, 0.0, 3.0],
              [1.0, 1.0, 0.0, 0.0]])
print("input shape:", X.shape)
print("LN row 0:", layer_norm(X)[0].round(3))
print("attention row 0:", attention(layer_norm(X))[0].round(3))
H = X + attention(layer_norm(X))
print("after residual, row 0:", H[0].round(3))
print("LN(h) row 0:", layer_norm(H)[0].round(3))
print("feed-forward row 0:", feed_forward(layer_norm(H))[0].round(3))
Y = block(X)
print("output shape:", Y.shape)
print(Y.round(3))
```

## Where this shows up in LLMs

Decoder-only language models are a stack of identical blocks like this one, with a different set of weights in each block. The residual path is what allows very deep stacks to train, and the feedforward layers hold a large share of a model's parameters. Some recent designs replace the feedforward layer with a mixture of experts, which the last lesson covers.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the main purpose of the residual connection in a block?",
      "options": [
        "The block learns a change to its input, and gradients pass straight through the addition",
        "It makes the output shorter than the input",
        "It replaces the attention step",
        "It normalises the vocabulary"
      ],
      "answer": 0,
      "explain": "Adding the sublayer output to its input lets the block learn a correction and gives gradients a direct path. The residual does not replace attention, and it does not touch the vocabulary."
    },
    {
      "q": "Which part of the block processes each token on its own, without looking at other tokens?",
      "options": [
        "The attention step",
        "The feedforward network",
        "The residual connection",
        "The positional encoding"
      ],
      "answer": 1,
      "explain": "Only attention moves information between tokens. The feedforward network applies the same small network to each token independently."
    },
    {
      "q": "In the worked example, the input row for the first token is [1, 0, 2, 0]. What is the first value after layer norm?",
      "options": [
        "-0.905",
        "1.000",
        "0.302",
        "0.250"
      ],
      "answer": 2,
      "explain": "The mean is 0.75 and the standard deviation is about 0.829, so (1 - 0.75) / 0.829 = 0.302. The value -0.905 is the second entry after normalising, not the first."
    },
    {
      "q": "With n = 3 tokens, d = 4 and d_ff = 8, what is the shape of the feedforward hidden layer?",
      "options": [
        "8 x 3",
        "3 x 4",
        "4 x 8",
        "3 x 8"
      ],
      "answer": 3,
      "explain": "Each of the 3 tokens is widened from 4 features to 8, so the hidden layer is 3 x 8. The output of the feedforward layer returns to 3 x 4."
    }
  ]
}
```
