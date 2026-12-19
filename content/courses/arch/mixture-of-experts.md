---
title: "Mixture of experts"
summary: "A router sends each token to a few expert networks, so a model can hold many parameters while spending compute on only a fraction of them for each token."
---

A dense feedforward layer uses every one of its weights for every token. To make the model more capable you can widen that layer, but then every token pays the extra cost. A mixture of experts (MoE) layer takes a different route. It holds several separate feedforward networks, called experts, and a small router that picks a few of them for each token. The model can store many more weights than it uses on any single token.

Move the pointer over the canvas. The pointer position stands in for a token's vector, and the router scores the four experts from it. The thickness of each line is that expert's weight. The two orange routes are the top-2 experts, and only those two would run for this token.

```p5
// @title Routing one token to top-2 experts
// @height 340
// @caption Move the pointer to change the token. The two orange routes are the top-2 experts. Only those two would run for this token.
function sketch(p, size) {
  var W = [[2, -0.5, 0.2], [-1, 2, 0], [0.5, -1, 0.1], [1, 0.5, -0.3]];
  var names = ["Expert 1", "Expert 2", "Expert 3", "Expert 4"];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var fx = Math.max(-1, Math.min(1, (p.mouseX / p.width) * 2 - 1));
    var fy = Math.max(-1, Math.min(1, (p.mouseY / p.height) * 2 - 1));
    var logits = [], probs = [], sum = 0, i;
    for (i = 0; i < 4; i++) {
      logits.push(W[i][0] * fx + W[i][1] * fy + W[i][2]);
    }
    var mx = Math.max.apply(null, logits);
    for (i = 0; i < 4; i++) {
      probs.push(Math.exp(logits[i] - mx));
      sum += probs[i];
    }
    for (i = 0; i < 4; i++) probs[i] /= sum;
    var order = [0, 1, 2, 3].sort(function (a, b) { return logits[b] - logits[a]; });
    var top = [order[0], order[1]];
    var tx = 90, ty = p.height / 2;
    var ex = p.width - 190;
    var rowH = (p.height - 80) / 3;
    p.noFill();
    for (i = 0; i < 4; i++) {
      var ly = 40 + i * rowH;
      p.strokeWeight(1 + 14 * probs[i]);
      if (top.indexOf(i) >= 0) p.stroke(255, 79, 31);
      else p.stroke(20, 24, 31, 40);
      p.line(tx, ty, ex, ly);
    }
    p.noStroke(); p.fill(20, 24, 31);
    p.circle(tx, ty, 18);
    p.fill(110, 118, 129); p.textSize(13);
    p.textAlign(p.CENTER, p.BOTTOM);
    p.text("token", tx, ty - 14);
    for (i = 0; i < 4; i++) {
      var by = 40 + i * rowH;
      var on = top.indexOf(i) >= 0;
      p.strokeWeight(1);
      if (on) { p.fill(255, 79, 31); p.stroke(255, 79, 31); }
      else { p.fill(255, 255, 255); p.stroke(20, 24, 31, 60); }
      p.rect(ex, by - 20, 170, 40, 6);
      p.noStroke();
      p.fill(on ? 250 : 20, on ? 250 : 24, on ? 251 : 31);
      p.textAlign(p.LEFT, p.CENTER);
      p.text(names[i] + "   p = " + probs[i].toFixed(2), ex + 12, by);
    }
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("kept: " + names[top[0]] + " and " + names[top[1]] + ". The other two do not run.", 20, p.height - 14);
  };
}
```

## The router and the top-k choice

The router is a small linear layer. For each token it computes one score per expert, turns the scores into probabilities with a softmax, and keeps the $k$ highest. Common choices are $k = 1$ or $k = 2$. The kept weights are renormalised so they sum to one, and the layer output is the weighted sum of the kept experts' outputs.

$$
g(x) = \operatorname{softmax}(x W_r)
$$

$$
y = \sum_{i \in \text{top-}k} \frac{g_i(x)}{\sum_{j \in \text{top-}k} g_j(x)} \, E_i(x)
$$

$x$ is the token vector and $W_r$ is the router's weight matrix. $g_i(x)$ is the probability the router gives expert $i$. $E_i$ is expert $i$, which is an ordinary feedforward network. The set "top-$k$" holds the indices of the $k$ largest probabilities. Dividing by the sum over those indices is one common choice for the renormalisation.

## Why the compute is sparse

With $N$ experts and top-$k$ routing, each token uses $k$ experts, so roughly $k / N$ of the expert weights do work for that token. The total number of parameters grows with $N$, but the work per token grows only with $k$. This is why some large language models use the design: they can hold far more weights than a dense model of the same per-token cost.

Two costs remain. Every expert must be stored in memory even though few run at once. And the router can become lopsided, sending most tokens to one or two experts while the rest sit idle. Training usually adds a balancing term to the loss to spread the load.

## The worked example

Four experts, $k = 2$, and one token $x = [1.0, 2.0]$. The router matrix is

$$
W_r = \begin{bmatrix} 1 & 0 & 0.25 & 0.5 \\ 0 & 1 & 0.125 & 0.5 \end{bmatrix}
$$

**Step 1, logits.** $x W_r = [1.0 \cdot 1 + 2.0 \cdot 0, \; 1.0 \cdot 0 + 2.0 \cdot 1, \; 0.25 + 0.25, \; 0.5 + 1.0] = [1.0, 2.0, 0.5, 1.5]$.

**Step 2, probabilities.** The exponentials are $2.718$, $7.389$, $1.649$ and $4.482$, with sum $16.238$. The softmax gives $[0.167, 0.455, 0.102, 0.276]$, which sums to one.

**Step 3, top-2.** The two largest logits are $2.0$ and $1.5$, so experts 2 and 4 are kept. Experts 1 and 3 do not run for this token.

**Step 4, renormalise.** The kept probabilities are $0.455$ and $0.276$, with sum $0.731$. The weights are $0.455 / 0.731 = 0.622$ for expert 2 and $0.276 / 0.731 = 0.378$ for expert 4.

**Step 5, run the experts.** The four experts in this example are: expert 1, the identity; expert 2, swap the two values; expert 3, negate; expert 4, double. For $x = [1, 2]$, expert 2 outputs $[2, 1]$ and expert 4 outputs $[2, 4]$. Experts 1 and 3 are never computed.

**Step 6, combine.** $y = 0.622 \cdot [2, 1] + 0.378 \cdot [2, 4] = [2.000, 2.133]$.

The code below runs the same steps and prints the same numbers.

```python
import numpy as np

def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()

x = np.array([1.0, 2.0])                         # one token, width 2
W_r = np.array([[1.0, 0.0, 0.25, 0.5],           # router: 2 inputs to 4 experts
                [0.0, 1.0, 0.125, 0.5]])

logits = x @ W_r
print("router logits:", logits)
probs = softmax(logits)
print("probabilities:", probs.round(3))

k = 2
top = np.argsort(-logits)[:k]
print("top-2 experts (1-based):", top + 1)
w = probs[top] / probs[top].sum()
print("renormalised weights:", w.round(3))

experts = [np.eye(2),                            # expert 1: identity
           np.array([[0.0, 1.0], [1.0, 0.0]]),  # expert 2: swap the two values
           -np.eye(2),                           # expert 3: negate
           2 * np.eye(2)]                        # expert 4: double
for i, E in enumerate(experts):
    print(f"expert {i + 1} output:", E @ x)

y = sum(w[j] * (experts[top[j]] @ x) for j in range(k))
print("mixed output:", y.round(3))
```

The example uses 2x2 matrices so the arithmetic fits on a page. A real expert is a full feedforward network with much wider layers, but the routing logic is the same.

## Where this shows up in LLMs

Mixture-of-experts layers are used in some large language models as a replacement for the feedforward layer inside each block. The attention layers stay as they are. The benefit is capacity without proportional per-token compute, and the cost is memory and load balancing.

```quiz
{
  "questions": [
    {
      "q": "What does the router produce for each token?",
      "options": [
        "A new token vector",
        "The final answer directly",
        "A score per expert, turned into weights",
        "A position encoding"
      ],
      "answer": 2,
      "explain": "The router computes one score per expert, and the softmax turns those scores into probabilities. The experts, not the router, produce the vectors that are combined."
    },
    {
      "q": "In the worked example, which two experts run for the token?",
      "options": [
        "Experts 1 and 2",
        "Experts 2 and 4",
        "Experts 1 and 3",
        "Experts 3 and 4"
      ],
      "answer": 1,
      "explain": "The router logits are 1.0, 2.0, 0.5 and 1.5, so the two largest are for experts 2 and 4. Experts 1 and 3 have the two smallest scores among the four, and only the top two run."
    },
    {
      "q": "Why does a mixture-of-experts layer use less compute per token than a dense layer with the same total number of weights?",
      "options": [
        "Each token uses only k experts, so the work per token depends on k, not on the total number of experts",
        "It removes the attention step",
        "All experts share a single weight matrix",
        "It skips the softmax in the router"
      ],
      "answer": 0,
      "explain": "Only the top-k experts run for each token, so the per-token work scales with k. The other options describe changes the design does not make."
    },
    {
      "q": "Which is a real drawback of mixture-of-experts layers?",
      "options": [
        "It cannot handle more than two tokens",
        "It needs no router",
        "Experts cannot be trained",
        "All experts must be stored in memory, even though few run for each token"
      ],
      "answer": 3,
      "explain": "Storage grows with the number of experts even though only k run at once. The router also needs balancing, so that a few experts do not receive most of the tokens."
    }
  ]
}
```
