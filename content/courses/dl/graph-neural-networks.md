---
title: "Graph neural networks"
summary: "Graph neural networks update each node by aggregating messages from its neighbours, letting both node features and graph structure shape predictions."
---

Standard neural networks expect inputs on a neat grid, such as pixels in an image or tokens in a line. Many real objects do not fit a grid: molecules, citation webs, social networks, and code syntax trees all have arbitrary numbers of connections per item. Graph neural networks (GNNs) handle this structure by passing messages along the edges of the graph.

Click the canvas below to run one message-passing step on a four-node graph that starts with signal 1.0 at node 0 and 0.0 elsewhere. Click near the Reset label in the corner to go back. Watch how the values spread from node 0 to its neighbours and flatten toward a narrow band after a few steps.

```p5
// @title Message passing on a four-node graph
// @height 330
// @caption Click anywhere on the graph to apply one smoothing step. Click Reset to restart.
function sketch(p, size) {
  var vals = [1.0, 0.0, 0.0, 0.0];
  var step = 0;
  var Ahat = [
    [1 / 3, 1 / 3, 1 / Math.sqrt(12), 0],
    [1 / 3, 1 / 3, 1 / Math.sqrt(12), 0],
    [1 / Math.sqrt(12), 1 / Math.sqrt(12), 0.25, 1 / Math.sqrt(8)],
    [0, 0, 1 / Math.sqrt(8), 0.5]
  ];
  var edges = [[0, 1], [1, 2], [0, 2], [2, 3]];

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function coords() {
    var cx = p.width * 0.45;
    var cy = p.height * 0.54;
    var s = Math.min(p.width, p.height) * 0.24;
    return [
      [cx - s * 1.1, cy - s * 0.72],
      [cx - s * 1.1, cy + s * 0.72],
      [cx + s * 0.25, cy],
      [cx + s * 1.55, cy]
    ];
  }

  function advance() {
    if (step >= 5) { return; }
    var next = [0, 0, 0, 0];
    for (var i = 0; i < 4; i++) {
      for (var j = 0; j < 4; j++) { next[i] += Ahat[i][j] * vals[j]; }
    }
    vals = next;
    step += 1;
  }

  p.mousePressed = function () {
    if (p.mouseX < 0 || p.mouseX > p.width || p.mouseY < 0 || p.mouseY > p.height) { return; }
    if (p.mouseX > p.width - 96 && p.mouseY < 48) {
      vals = [1.0, 0.0, 0.0, 0.0];
      step = 0;
    } else {
      advance();
    }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    var pos = coords();
    p.textSize(13);

    p.stroke(20, 24, 31);
    p.strokeWeight(2);
    for (var e = 0; e < edges.length; e++) {
      var u = edges[e][0], v = edges[e][1];
      p.line(pos[u][0], pos[u][1], pos[v][0], pos[v][1]);
    }

    var mn = Math.min.apply(null, vals);
    var mx = Math.max.apply(null, vals);
    for (var i = 0; i < 4; i++) {
      var v = vals[i];
      p.stroke(20, 24, 31);
      p.strokeWeight(2);
      p.fill(v > 0.30 ? p.color(255, 79, 31) : (v > 0.10 ? p.color(14, 140, 122) : p.color(36, 70, 216)));
      p.circle(pos[i][0], pos[i][1], 56);
      p.noStroke();
      p.fill(250, 250, 251);
      p.textAlign(p.CENTER, p.CENTER);
      p.text(v.toFixed(3), pos[i][0], pos[i][1]);
      p.fill(110, 118, 129);
      p.text("Node " + i, pos[i][0], pos[i][1] + 42);
    }

    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Step " + step + " of 5  |  spread = " + (mx - mn).toFixed(3), 18, 14);
    p.fill(110, 118, 129);
    p.text("Orange > 0.30, teal > 0.10, blue <= 0.10", 18, p.height - 26);

    p.stroke(20, 24, 31, 30);
    p.fill(250, 250, 251);
    p.rect(p.width - 88, 10, 72, 28, 6);
    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.CENTER, p.CENTER);
    p.text("Reset", p.width - 52, 24);
  };
}
```

## The idea

A graph $G = (V, E)$ stores nodes $V$ and edges $E$. Each node $i$ starts with a feature vector $h_i^{(0)}$. In one message-passing layer, every node performs two operations:

1. **Aggregate.** Gather the feature vectors of its neighbours (and usually itself) and combine them into one summary vector. Because the order of neighbours should not change the answer, the combination is symmetric, such as a sum or weighted average.
2. **Update.** Multiply the aggregated vector by a learned weight matrix and apply a pointwise nonlinearity such as ReLU.

Stacking $L$ layers lets each node see information from up to $L$ hops away. However, stacking too many layers causes **oversmoothing**: every node averages over almost the whole graph, so distinct nodes end up with nearly identical vectors. The sketch shows the first five steps of that smoothing, where the gap between the highest and lowest node drops from 1.000 down to 0.100.

## The formula

A graph convolutional network (GCN) layer applies a symmetrically normalised average over each node and its neighbours:

$$
H^{(l+1)} = \sigma\!\left(\hat{A} H^{(l)} W^{(l)}\right), \qquad \hat{A} = \tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2}
$$

Here $A$ is the adjacency matrix ($A_{ij} = 1$ if nodes $i$ and $j$ share an edge, else $0$), $\tilde{A} = A + I$ adds self-loops so each node keeps its own features, and $\tilde{D}$ is the diagonal degree matrix with $\tilde{D}_{ii} = \sum_j \tilde{A}_{ij}$. $H^{(l)}$ stacks every node's feature vector as rows at layer $l$, $W^{(l)}$ is a shared learned weight matrix, and $\sigma$ is a nonlinearity such as ReLU.

Each nonzero entry of $\hat{A}$ equals $1 / \sqrt{\tilde{d}_i \tilde{d}_j}$, which prevents high-degree hub nodes from drowning out low-degree nodes.

## The worked example

Use the four-node graph from the sketch: a triangle connecting nodes 0, 1, and 2, plus node 3 attached to node 2. Adding self-loops gives degrees $\tilde{d} = [3, 3, 4, 2]$.

The normalised adjacency matrix $\hat{A}$ is:

| Node | Node 0 | Node 1 | Node 2 | Node 3 |
|---|---|---|---|---|
| 0 ($\tilde{d}=3$) | $0.333$ | $0.333$ | $0.289$ | $0.000$ |
| 1 ($\tilde{d}=3$) | $0.333$ | $0.333$ | $0.289$ | $0.000$ |
| 2 ($\tilde{d}=4$) | $0.289$ | $0.289$ | $0.250$ | $0.354$ |
| 3 ($\tilde{d}=2$) | $0.000$ | $0.000$ | $0.354$ | $0.500$ |

Notice entry $(2, 3)$: $1 / \sqrt{4 \times 2} = 1 / \sqrt{8} = 0.354$. Entry $(0, 2)$ is $1 / \sqrt{3 \times 4} = 0.289$.

Set illustrative initial features $H^{(0)}$ and a $2 \times 2$ weight matrix $W^{(0)}$:

- $H^{(0)} = [[1, 0], [0, 2], [1, 1], [0, -1]]$
- $W^{(0)} = [[1.0, -0.5], [0.5, 1.0]]$

For node 2, the aggregated vector is $0.289(1, 0) + 0.289(0, 2) + 0.250(1, 1) + 0.354(0, -1) = (0.539, 0.474)$. Multiplying by $W^{(0)}$ gives $(0.776, 0.204)$, and ReLU leaves both entries unchanged. For node 3, the second entry after $W^{(0)}$ is $-0.323$, which ReLU clips to $0.000$. Across all four nodes, $H^{(1)}$ becomes:

- Node 0: $[1.100, 0.644]$
- Node 1: $[1.100, 0.644]$
- Node 2: $[0.776, 0.204]$
- Node 3: $[0.280, 0.000]$

Nodes 0 and 1 receive the exact same output even though their own starting vectors differed. That happens because they have identical neighbourhoods (including self-loops) and symmetric weights, showing how message passing ties nodes with matching local structure together.

## Code

This script builds $\hat{A}$, runs one GCN layer, and traces five smoothing steps on $[1, 0, 0, 0]$.

```python
import numpy as np

A = np.array([
    [0, 1, 1, 0],
    [1, 0, 1, 0],
    [1, 1, 0, 1],
    [0, 0, 1, 0],
], dtype=float)
A_tilde = A + np.eye(4)
deg = A_tilde.sum(axis=1)
D_inv_sqrt = np.diag(1.0 / np.sqrt(deg))
A_hat = D_inv_sqrt @ A_tilde @ D_inv_sqrt

print("degrees:", deg.astype(int))
print("A_hat:\n", np.round(A_hat, 3))

H0 = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0], [0.0, -1.0]])
W0 = np.array([[1.0, -0.5], [0.5, 1.0]])
agg = A_hat @ H0
pre = agg @ W0
H1 = np.maximum(0.0, pre)
print("aggregated:\n", np.round(agg, 3))
print("pre-ReLU:\n", np.round(pre, 3))
print("H1:\n", np.round(H1, 3))

s = np.array([1.0, 0.0, 0.0, 0.0])
for step in range(1, 6):
    s = A_hat @ s
    print(f"step {step}:", np.round(s, 3), "spread:", round(float(s.max() - s.min()), 3))
```

## Where this shows up in LLMs

Self-attention in a transformer is mathematically a message-passing layer on a complete graph where every token connects to every other token and attention scores serve as learned edge weights. Outside the transformer core, GNNs work alongside LLMs in graph-based retrieval-augmented generation, where knowledge graphs supply structured neighbourhoods, and as encoders for molecules, databases, or code graphs before projecting into a language model's embedding space.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does a GCN add the identity matrix I to the adjacency matrix A before normalising?",
      "options": [
        "So each node includes its own previous features when aggregating",
        "To remove cycles from the graph",
        "To double the number of learned parameters in W",
        "So the matrix becomes strictly triangular"
      ],
      "answer": 0,
      "explain": "Without self-loops, a node would only aggregate its neighbours and ignore its own state. Adding I ensures every node sends a message to itself."
    },
    {
      "q": "In the worked example, why do nodes 0 and 1 end up with identical vectors after one GCN layer?",
      "options": [
        "They started with identical input features",
        "ReLU zeroes out both of their outputs",
        "Both nodes share the exact same closed neighbourhood and degree, so their normalised sums match",
        "Node 3 overwrites both of them directly"
      ],
      "answer": 2,
      "explain": "Nodes 0 and 1 each connect to {0, 1, 2} with degree 3 and equal weights, so the average mixes (1, 0), (0, 2), and (1, 1) identically. Their raw features were different."
    },
    {
      "q": "What is the main risk of stacking very many standard GCN layers without skip connections?",
      "options": [
        "Each node loses access to its immediate neighbours",
        "Oversmoothing, where node representations converge toward similar values",
        "The graph turns into a directed tree",
        "Parameters grow quadratically with the number of nodes"
      ],
      "answer": 1,
      "explain": "Repeated averaging mixes information across the whole graph until distinct nodes become hard to tell apart. Parameter matrices W are shared across nodes and do not depend on node count."
    },
    {
      "q": "What is the value of the normalised edge weight between node 2 (degree 4 with self-loop) and node 3 (degree 2 with self-loop)?",
      "options": [
        "0.125",
        "0.500",
        "0.250",
        "0.354"
      ],
      "answer": 3,
      "explain": "The symmetric normalisation uses 1 / sqrt(4 * 2) = 1 / sqrt(8), which rounds to 0.354."
    }
  ]
}
```
