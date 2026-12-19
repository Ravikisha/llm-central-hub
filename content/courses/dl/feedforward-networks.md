---
title: "Feedforward networks"
summary: "A feedforward network stacks layers of neurons. Each layer is one matrix multiply plus a bias and an activation, and data flows one way, from input to output."
---

One neuron can only draw a single straight boundary between two groups of points. Real problems need many boundaries that bend and combine. A **feedforward network** solves this by stacking neurons into **layers**, feeding each layer's outputs into the next, and never sending anything backwards. The data moves in one direction, which is where the name comes from.

The picture below shows the smallest useful network: two inputs, two hidden neurons, and one output. Follow an arrow from left to right to see how a number travels.

```mermaid
flowchart LR
  x1["Input x1"] -->|"0.1"| h1["Hidden h1"]
  x1 -->|"-0.2"| h2["Hidden h2"]
  x2["Input x2"] -->|"0.4"| h1
  x2 -->|"0.3"| h2
  h1 -->|"0.5"| y["Output"]
  h2 -->|"-0.6"| y
```

Every arrow carries a weight. Each hidden neuron adds up its incoming arrows, adds a bias, and applies an activation. The output neuron does the same to the two hidden values. The middle layer is called "hidden" because you never observe its values directly, only the input and the output.

## Layers are matrix multiplies

Writing one neuron at a time gets tedious. A layer with 512 neurons and 512 inputs has 262,144 weights. Instead, collect the weights into a matrix $\mathbf{W}$, where each row holds the weights of one neuron. One matrix multiply then computes every weighted sum in the layer at once:

$$
\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}, \qquad \mathbf{h} = \sigma(\mathbf{z})
$$

Here $\mathbf{x}$ is the input vector, $\mathbf{W}$ is the weight matrix, $\mathbf{b}$ is the bias vector, $\mathbf{z}$ is the vector of weighted sums, and $\sigma$ is applied to each entry separately to give the activations $\mathbf{h}$. The shape of $\mathbf{W}$ tells you the layer: a matrix with 2 rows and 3 columns maps a 3-number input to a 2-number output. Checking shapes is the fastest way to catch a wiring mistake.

A full network is this step repeated. The output of layer one becomes the input of layer two, and so on until the last layer produces the answer. Depth means the number of such steps.

## The worked example

Take the input $\mathbf{x} = (1.0,\ 0.5)$. The hidden layer has weights and biases

$$
\mathbf{W}_1 = \begin{pmatrix} 0.1 & 0.4 \\ -0.2 & 0.3 \end{pmatrix}, \qquad \mathbf{b}_1 = (0.0,\ 0.1)
$$

The first row of $\mathbf{W}_1$ belongs to hidden neuron $h_1$, and the second row to $h_2$. Compute the hidden weighted sums:

- $z_{1} = 0.1 \times 1.0 + 0.4 \times 0.5 + 0.0 = 0.1 + 0.2 = 0.3$
- $z_{2} = -0.2 \times 1.0 + 0.3 \times 0.5 + 0.1 = -0.2 + 0.15 + 0.1 = 0.05$

Apply the sigmoid, $\sigma(z) = 1 / (1 + e^{-z})$, to each:

- $h_1 = \sigma(0.3) \approx 0.5744$
- $h_2 = \sigma(0.05) \approx 0.5125$

The output layer has weights $\mathbf{W}_2 = (0.5,\ -0.6)$ and bias $b_2 = 0.2$. Its weighted sum is

$$
z_{out} = 0.5 \times 0.5744 + (-0.6) \times 0.5125 + 0.2 = 0.2872 - 0.3075 + 0.2 = 0.1797
$$

and the output is $\hat{y} = \sigma(0.1797) \approx 0.5448$. The network's prediction for this input is about 0.545.

Two things to notice. The hidden layer turned two numbers into two different numbers, so the network now has two features where it had only the raw inputs. And the output depends on both hidden neurons, so each hidden neuron contributes to the answer through its own weight.

## Try it

The same forward pass in numpy. Press **Run**. The last part shows a batch of three inputs at once, which is how training code actually runs.

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

X = np.array([1.0, 0.5])            # one input, shape (2,)
W1 = np.array([[0.1, 0.4],          # hidden neuron 1 weights
               [-0.2, 0.3]])        # hidden neuron 2 weights, shape (2, 2)
b1 = np.array([0.0, 0.1])
W2 = np.array([[0.5, -0.6]])        # output weights, shape (1, 2)
b2 = np.array([0.2])

z1 = W1 @ X + b1                    # hidden weighted sums
h = sigmoid(z1)                     # hidden activations
z2 = W2 @ h + b2                    # output weighted sum
y_hat = sigmoid(z2)                 # network output

print("hidden z:", np.round(z1, 4))
print("hidden h:", np.round(h, 4))
print("output z:", np.round(z2, 4))
print("output y:", np.round(y_hat, 4))

# A batch of three inputs, one per row. Shapes flow through unchanged.
X_batch = np.array([[1.0, 0.5], [0.0, 0.0], [-1.0, 2.0]])
H = sigmoid(X_batch @ W1.T + b1)    # shape (3, 2)
Y = sigmoid(H @ W2.T + b2)          # shape (3, 1)
print("batch hidden shape:", H.shape)
print("batch output shape:", Y.shape)
```

## Why the activation is not optional

Suppose you removed the sigmoid. Then $\mathbf{h} = \mathbf{W}_1\mathbf{x} + \mathbf{b}_1$, and the output becomes $\mathbf{W}_2(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$. Multiply the two matrices together and you get one matrix and one bias. A stack of linear layers is just one linear layer. The non-linear activation between the layers is what lets depth create shapes that a single layer cannot.

## Where this shows up in LLMs

The feed-forward block inside every transformer layer is exactly this structure: two matrix multiplies with a non-linearity between them, applied to each token separately. Attention mixes information across tokens, and the feed-forward block then transforms each token's vector. Most of a large model's parameters sit in these blocks.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A weight matrix W has 4 rows and 3 columns. What size of input vector does it accept, and what size of output does it produce?",
      "options": ["Input 4, output 3", "Input 3, output 4", "Input 3, output 3", "Input 4, output 4"],
      "answer": 1,
      "explain": "Each column multiplies one input, so 3 columns take a 3-number input. Each row produces one weighted sum, so 4 rows give a 4-number output. Reversing the two is the common shape mistake."
    },
    {
      "q": "In the worked example, why is the hidden value h1 about 0.5744 and not 0.3?",
      "options": ["Because the bias was added twice", "Because the sigmoid was applied to the weighted sum 0.3", "Because the weights were normalised", "Because the input was rounded"],
      "answer": 1,
      "explain": "The weighted sum is 0.3, and the activation squashes it through the sigmoid to get about 0.5744. The tempting answer 0.3 is the pre-activation, which is not what the next layer receives."
    },
    {
      "q": "Why does removing the activation function between layers hurt the network?",
      "options": ["It makes training slower", "The layers collapse into one linear map, so depth adds nothing", "It increases the number of weights", "It breaks the bias"],
      "answer": 1,
      "explain": "A product of matrices is one matrix, so stacked linear layers can only represent a linear function. The non-linearity is what gives depth its extra power."
    },
    {
      "q": "A batch has 3 inputs with 2 features each, and the first layer has 2 hidden neurons. What is the shape of the hidden activations for the whole batch?",
      "options": ["(2, 3)", "(3, 2)", "(3, 3)", "(2, 2)"],
      "answer": 1,
      "explain": "Each of the 3 inputs becomes a row with 2 hidden values, so the shape is (3, 2). The batch dimension stays first, which is why the code multiplies by the transposed weights."
    }
  ]
}
```
