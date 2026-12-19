---
title: "Next-token prediction and the loss"
summary: "Almost every LLM is trained on one task: given the text so far, predict the next token. The loss is how surprised the model was by the answer."
---

Pretraining reduces to a simple game. Take a sequence of tokens, hide the last one, and ask the model to predict it. Repeat this over huge amounts of text from the web, books and code. To keep predicting well, the model has to pick up grammar, facts and patterns of reasoning along the way.

## One step of training

Follow the arrows in the diagram. The same loop runs again for every batch of text.

```mermaid
flowchart LR
    T["tokens so far: The cat sat on"] --> M["model (transformer)"]
    M --> L["logits: one score per vocabulary entry"]
    L --> P["softmax: probabilities"]
    P --> LOSS["loss = -log p(correct next token)"]
    LOSS --> G["gradients by backpropagation"]
    G --> U["optimiser updates the weights"]
    U -. next batch .-> M
```

The model outputs a score, called a **logit**, for every token in its vocabulary. A softmax turns those scores into probabilities that add up to 1. The **cross-entropy loss** is the negative log of the probability the model gave to the true next token.

$$
\mathcal{L} = -\log p_\theta(x_{t} \mid x_{<t})
$$

Here $x_t$ is the true token at position $t$, $x_{<t}$ is everything before it, $\theta$ stands for all the model's weights, and $p_\theta$ is the probability the model assigns. Averaged over every position in a batch, this is the number the optimiser pushes down.

## Softmax and loss by hand

Take a four-word vocabulary: cat, dog, mat, moon. The model has produced these logits for the next token: cat 2.1, dog 0.3, mat 1.4, moon -0.5. The true next word is "mat".

The softmax exponentiates each logit and divides by the total:

$$
p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

Here $z_i$ is the logit for word $i$, and the sum runs over all four words.

1. **Exponentiate.** $e^{2.1} = 8.166$, $e^{0.3} = 1.350$, $e^{1.4} = 4.055$, $e^{-0.5} = 0.607$. The total is $14.178$.
2. **Divide.** cat gets $8.166 / 14.178 = 0.576$. dog gets $0.095$. mat gets $4.055 / 14.178 = 0.286$. moon gets $0.043$. The four numbers sum to 1.
3. **Read the loss.** The true word is "mat", with probability $0.286$. The loss is $-\ln 0.286 \approx 1.252$. A uniform guess over four words would give $\ln 4 \approx 1.386$, so this model is already a little better than chance.

Now the gradient. For cross-entropy on a softmax, the derivative of the loss with respect to each logit has a short form: the predicted probability minus the one-hot vector of the true word. A one-hot vector is 1 at the true word and 0 everywhere else. Here the one-hot vector is $(0, 0, 1, 0)$:

$$
\frac{\partial \mathcal{L}}{\partial z} = p - \text{one-hot}(y)
$$

Each entry is one logit's share of the blame. The gradient is $(0.576,\ 0.095,\ -0.714,\ 0.043)$. The "mat" entry is negative, so gradient descent raises that logit. The other entries are positive, so their logits fall. The entries sum to zero, which is what you should expect, because the probabilities always sum to 1.

Take one gradient step with learning rate $0.5$. Subtract $0.5$ times the gradient from each logit: cat goes from 2.1 to $1.812$, dog to $0.252$, mat rises to $1.757$, and moon to $-0.521$. Softmax again gives mat a probability of $0.420$, up from $0.286$. The loss falls to $0.868$, a drop of $0.384$. Cat's probability falls from $0.576$ to $0.444$ because its gradient was positive.

This step moves the logits directly, which is a simplification. In a real model, the gradient flows back through the transformer and changes its weights, and the logits move as a consequence. The formula for the gradient at the output stays the same.

## Why the logarithm

If the model gives the correct token probability 0.5, the loss is $-\ln 0.5 \approx 0.69$. Give it 0.01 and the loss is $4.6$. The penalty grows without bound as the probability of the true token shrinks, which makes confident mistakes expensive. The log also turns products of probabilities into sums, so the likelihood of a whole sequence becomes a sum of per-token losses.

> **A useful number.** A model that guesses uniformly over a vocabulary of size $V$ has loss $\ln V$. For $V = 50{,}000$ that is about $10.8$ nats. Beating that baseline is where learning starts.

## Measure it

The block below reproduces the worked example and checks the gradient numerically. Change the logits and watch the loss respond.

```python
import numpy as np

vocab = ["cat", "dog", "mat", "moon"]
logits = np.array([2.1, 0.3, 1.4, -0.5])
true_next = "mat"
lr = 0.5
target = vocab.index(true_next)

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def cross_entropy(z, t):
    return -np.log(softmax(z)[t])

p = softmax(logits)
print("exp(logits):", np.round(np.exp(logits), 3))
print("sum of exp:", round(np.exp(logits).sum(), 3))
for w, pi in zip(vocab, p):
    print(f"{w:>5}: p = {pi:.4f}")

loss_before = cross_entropy(logits, target)
print(f"true next token: {true_next!r}")
print(f"loss before: {loss_before:.4f}")
print(f"uniform baseline: {np.log(len(vocab)):.4f}")

# Gradient: predicted probabilities minus the one-hot target
onehot = np.eye(len(vocab))[target]
grad = p - onehot
print("gradient (p - onehot):", np.round(grad, 4))

# Check the analytic gradient against finite differences
eps = 1e-6
numeric = np.array([
    (cross_entropy(logits + eps * np.eye(4)[i], target)
     - cross_entropy(logits - eps * np.eye(4)[i], target)) / (2 * eps)
    for i in range(len(vocab))
])
print("gradient matches finite differences:", bool(np.max(np.abs(numeric - grad)) < 1e-6))

# One gradient step on the logits
new_logits = logits - lr * grad
print("logits after step:", np.round(new_logits, 3))
print("mat probability after:", round(softmax(new_logits)[target], 4))
loss_after = cross_entropy(new_logits, target)
print(f"loss after: {loss_after:.4f}")
print(f"change in loss: {loss_after - loss_before:.4f}")
```

## What the loss does not tell you

A falling loss means the model assigns more probability to the text it was trained on. It does not directly measure whether the model is helpful, honest or correct on a task it was not shown. Those need separate evaluation. Later training stages, such as instruction tuning and preference learning, exist because next-token prediction alone produces a model that continues text, not one that answers questions.

## Where this shows up in LLMs

Pretraining a GPT-style model is this loss, averaged over very large batches. A transformer produces one logit per vocabulary entry at every position, so each position runs its own softmax over tens of thousands of entries. The gradient from the loss flows back through every layer, and the optimiser adjusts all of the weights from it.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "The model gives the true next token probability 0.25. What is the cross-entropy loss for that position (natural log)?",
      "options": ["0.25", "0.75", "4.0", "1.39"],
      "answer": 3,
      "explain": "The loss is minus the natural log of 0.25, which is about 1.386. The value 0.75 is one minus the probability, which is not the loss."
    },
    {
      "q": "For one position, what is the gradient of the cross-entropy loss with respect to the logits?",
      "options": [
        "The probabilities times the one-hot vector",
        "The one-hot vector minus the probabilities",
        "Always zero, because the loss is a log",
        "The probabilities minus the one-hot vector"
      ],
      "answer": 1,
      "explain": "The gradient is p minus the one-hot vector. The option with the reversed subtraction is the negative of that, which points the wrong way for gradient descent."
    },
    {
      "q": "A model guesses uniformly over 1,000 tokens. Its loss is close to:",
      "options": ["6.91, which is ln 1000", "1000", "1", "0.001"],
      "answer": 0,
      "explain": "Uniform guessing gives probability one over V to the true token, so the loss is ln V, about 6.91 for V = 1000."
    },
    {
      "q": "In the worked example, one step with learning rate 0.5 moves cat from 0.576 to 0.444. Why does cat's probability fall?",
      "options": [
        "All probabilities rise together",
        "Moon has the largest gradient",
        "Its gradient is positive, so the step lowers its logit",
        "Dog stays exactly fixed, so the mass must come from cat"
      ],
      "answer": 2,
      "explain": "Cat is not the true token, so its gradient entry is positive (0.576). The step subtracts a positive amount from its logit. Dog's probability changes slightly, from 0.095 to 0.093, so it is not exactly fixed."
    }
  ]
}
```
