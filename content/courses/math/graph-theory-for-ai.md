---
title: "Graph theory for AI"
summary: "Graphs model tokens, computation and dependencies using DAGs, topological sort, BFS, DFS, shortest paths, adjacency matrices and the graph Laplacian."
---

Many AI problems are really questions about connections: which operations feed into which tensor, which documents link to each other, or how far apart two states lie in a network. Graph theory gives one compact language for those relationships, along with exact algorithms and matrix representations that plug straight into linear algebra.

Drag left and right across the graph below to step through Dijkstra's shortest-path algorithm starting from node `A`. Settled nodes turn teal, the active node being expanded turns orange, and the blue edges trace the current shortest-path tree. Watch node `C` drop from cost 4 (direct edge `A-C`) to cost 3 (via `A-B-C`).

```p5
// @title Dijkstra shortest-path steps from A
// @height 350
// @caption Drag left and right to step through Dijkstra's algorithm on the weighted graph.
function sketch(p, size) {
  var step = 3;
  var pos = {
    A: [0.14, 0.50],
    B: [0.38, 0.26],
    C: [0.50, 0.72],
    D: [0.70, 0.28],
    E: [0.86, 0.54]
  };
  var names = ["A", "B", "C", "D", "E"];
  var edges = [
    ["A", "B", 1], ["A", "C", 4], ["B", "C", 2],
    ["B", "D", 5], ["C", "D", 1], ["D", "E", 1], ["C", "E", 4]
  ];
  var states = [
    { settled: [], active: "", tree: [], d: { A: "0", B: "inf", C: "inf", D: "inf", E: "inf" }, msg: "Step 0: start with dist(A) = 0, others inf." },
    { settled: ["A"], active: "A", tree: [], d: { A: "0", B: "1", C: "4", D: "inf", E: "inf" }, msg: "Step 1: settle A (0), update B = 1, C = 4." },
    { settled: ["A", "B"], active: "B", tree: ["A-B"], d: { A: "0", B: "1", C: "3", D: "6", E: "inf" }, msg: "Step 2: settle B (1), update C = 3, D = 6." },
    { settled: ["A", "B", "C"], active: "C", tree: ["A-B", "B-C"], d: { A: "0", B: "1", C: "3", D: "4", E: "7" }, msg: "Step 3: settle C (3), update D = 4, E = 7." },
    { settled: ["A", "B", "C", "D"], active: "D", tree: ["A-B", "B-C", "C-D"], d: { A: "0", B: "1", C: "3", D: "4", E: "5" }, msg: "Step 4: settle D (4), update E = 5." },
    { settled: ["A", "B", "C", "D", "E"], active: "E", tree: ["A-B", "B-C", "C-D", "D-E"], d: { A: "0", B: "1", C: "3", D: "4", E: "5" }, msg: "Step 5: settle E (5). Shortest path A-B-C-D-E costs 5." }
  ];
  function setStep() {
    var f = p.constrain((p.mouseX - 24) / Math.max(1, p.width - 48), 0, 0.999);
    step = Math.floor(f * states.length);
  }
  function xy(name) {
    var T = 52, B = p.height - 46;
    return { x: pos[name][0] * p.width, y: T + pos[name][1] * (B - T) };
  }
  function inTree(u, v, tree) {
    return tree.indexOf(u + "-" + v) >= 0 || tree.indexOf(v + "-" + u) >= 0;
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = setStep;
  p.mouseDragged = setStep;
  p.draw = function () {
    p.background(250, 250, 251);
    var st = states[step];
    for (var i = 0; i < edges.length; i++) {
      var u = edges[i][0], v = edges[i][1], w = edges[i][2];
      var a = xy(u), b = xy(v);
      var on = inTree(u, v, st.tree);
      p.stroke(on ? 36 : 110, on ? 70 : 118, on ? 216 : 129);
      p.strokeWeight(on ? 3.5 : 1.5);
      p.line(a.x, a.y, b.x, b.y);
      var mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
      p.noStroke();
      p.fill(250, 250, 251);
      p.circle(mx, my, 20);
      p.fill(on ? 36 : 110, on ? 70 : 118, on ? 216 : 129);
      p.textSize(13);
      p.textAlign(p.CENTER, p.CENTER);
      p.text(w, mx, my);
    }
    for (var j = 0; j < names.length; j++) {
      var nm = names[j], pt = xy(nm);
      var isAct = nm === st.active;
      var isSet = st.settled.indexOf(nm) >= 0;
      if (isAct) { p.fill(255, 79, 31); p.stroke(255, 79, 31); }
      else if (isSet) { p.fill(14, 140, 122); p.stroke(14, 140, 122); }
      else { p.fill(250, 250, 251); p.stroke(20, 24, 31); }
      p.strokeWeight(2);
      p.circle(pt.x, pt.y, 40);
      p.noStroke();
      p.fill(isAct || isSet ? 250 : 20, isAct || isSet ? 250 : 24, isAct || isSet ? 251 : 31);
      p.textSize(13);
      p.textAlign(p.CENTER, p.CENTER);
      p.text(nm, pt.x, pt.y);
      p.fill(20, 24, 31);
      p.text("d=" + st.d[nm], pt.x, pt.y + 30);
    }
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text(st.msg, 18, 16);
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("Teal: settled   Orange: active   Blue: shortest-path tree", 18, p.height - 12);
  };
}
```

## Graphs and directed graphs

A **graph** $G = (V, E)$ consists of a finite set of vertices (nodes) $V$ and a set of edges $E$ connecting pairs of vertices. In an **undirected graph**, an edge $\{u, v\}$ works both ways. In a **directed graph** (digraph), an edge $(u, v)$ points from $u$ to $v$. Edges may also carry numeric weights $w(u, v)$.

The **degree** $\deg(v)$ of a vertex in a simple undirected graph counts how many edges touch it. **Handshaking lemma:** for any finite undirected graph without self-loops, $\sum_{v \in V} \deg(v) = 2|E|$, because each edge contributes 1 to both of its endpoints.

In our 5-node weighted graph with 7 edges: `A-B (1)`, `A-C (4)`, `B-C (2)`, `B-D (5)`, `C-D (1)`, `C-E (4)` and `D-E (1)`, the degrees are `(2, 3, 4, 3, 2)`. They sum to $14 = 2 \times 7$.

## Trees

A **tree** is a connected, undirected graph with no cycles. Every tree satisfies three equivalent facts for $|V| \ge 1$: it has exactly $|V| - 1$ edges, there is a unique simple path between any pair of vertices, and removing any edge disconnects it.

Adding a designated **root** turns a tree into a hierarchy of parents and children. Decision trees, parse trees of code or sentences, and hierarchical search indexes all rely on this acyclic structure.

## DAGs and topological sort

A **directed acyclic graph (DAG)** is a directed graph with no directed cycles. **Theorem:** a finite directed graph admits a **topological ordering** (a list of vertices such that every edge $(u, v)$ places $u$ before $v$) if and only if it is a DAG.

**Kahn's algorithm** (Arthur B. Kahn, "Topological sorting of large networks", 1962) computes that ordering in $O(|V| + |E|)$ time. Repeatedly pop a vertex with in-degree 0, append it to the output, and decrement the in-degrees of its outgoing neighbours. If fewer than $|V|$ vertices are emitted, the graph contains a cycle.

Consider a 5-task pipeline DAG:

```mermaid
flowchart LR
    T1["T1: tokenise"] --> T2["T2: embed"]
    T1 --> T3["T3: mask"]
    T2 --> T4["T4: attend"]
    T3 --> T4
    T4 --> T5["T5: decode"]
```

Starting with `T1` (in-degree 0), Kahn's algorithm pops `T1`, unlocks `T2` and `T3`, then unlocks `T4` once both predecessors finish, and finally emits `T5`: `['T1', 'T2', 'T3', 'T4', 'T5']`. Notice `['T1', 'T3', 'T2', 'T4', 'T5']` is also valid, so topological orderings need not be unique. For causal DAGs see [Causal inference and do-calculus](/courses/math/causal-inference-intro), and for reverse-mode passes over computation DAGs see [Automatic differentiation](/courses/math/automatic-differentiation).

## Breadth-first and depth-first search

Graph traversal visits reachable vertices from a source $s$ in $O(|V| + |E|)$ time using adjacency lists.

- **Breadth-first search (BFS)** uses a first-in, first-out queue. It visits vertices in increasing order of hop count, so the first time it reaches $v$ gives the shortest unweighted distance from $s$.
- **Depth-first search (DFS)** uses a stack (explicit or recursive). It plunges down one branch before backtracking, which suits cycle detection and topological sorting.

On our 5-node graph (with sorted adjacency lists), starting at `A`:

- **BFS** visits `['A', 'B', 'C', 'D', 'E']`, finding hop distances `A: 0, B: 1, C: 1, D: 2, E: 2`.
- **Iterative DFS** (pushing sorted neighbours onto a stack and popping the top) visits `['A', 'C', 'E', 'D', 'B']`.

## Shortest paths

When edges carry **non-negative** weights ($w(u, v) \ge 0$), BFS hop count no longer minimizes total cost. **Dijkstra's algorithm** (Edsger W. Dijkstra, "A note on two problems in connexion with graphs", 1959) keeps tentative distances $d[v]$ and uses a min-priority queue to repeatedly settle the closest unsettled vertex $u$, relaxing each outgoing edge $(u, v)$ via $d[v] = \min(d[v],\, d[u] + w(u, v))$.

**Condition:** Dijkstra's algorithm is guaranteed to be exact only when all edge weights are non-negative. A negative edge can reduce the cost of an already settled vertex. With a binary heap, it runs in $O((|V| + |E|) \log |V|)$ time.

On our graph starting from `A`, it settles `('A', 0), ('B', 1), ('C', 3), ('D', 4), ('E', 5)`. The shortest weighted path to `E` is `A -> B -> C -> D -> E` with cost `5`. That takes 4 hops, yet beats the 2-hop path `A -> C -> E` (cost `8`).

## Adjacency matrix and graph Laplacian

Label the vertices $1, \dots, n$ (here $n = |V|$). For a simple unweighted undirected graph, the **adjacency matrix** $A \in \{0, 1\}^{n \times n}$ sets $A_{ij} = 1$ if $\{i, j\} \in E$ and $0$ otherwise. Raising $A$ to power $k$ counts walks: entry $(A^k)_{ij}$ equals the number of length-$k$ walks from $i$ to $j$.

The **degree matrix** $D$ is diagonal with $D_{ii} = \deg(i)$. The (unnormalized) **graph Laplacian** is:

$$
L = D - A
$$

Here $L$ is real and symmetric ($L^\top = L$). For any vertex vector $\mathbf{x} \in \mathbb{R}^n$:

$$
\mathbf{x}^{\top} L \mathbf{x} = \sum_{\{i, j\} \in E} (x_i - x_j)^2 \ge 0
$$

Because this sum of squares is never negative, $L$ is **positive semidefinite** (see [Positive definite matrices and covariance](/courses/math/positive-definite-and-covariance)), so all its eigenvalues are real and non-negative (see [Eigenvectors and what they keep](/courses/math/eigenvectors)). Moreover, $L \mathbf{1} = \mathbf{0}$, so $\lambda_1 = 0$ is always an eigenvalue. **Theorem:** the multiplicity of eigenvalue $0$ in $L$ equals the number of connected components of $G$, and for a connected graph the second smallest eigenvalue $\lambda_2$ (the **Fiedler value**) measures how tightly connected it is.

For our 5-node graph (`A, B, C, D, E`):

$$
A = \begin{pmatrix}
0 & 1 & 1 & 0 & 0 \\
1 & 0 & 1 & 1 & 0 \\
1 & 1 & 0 & 1 & 1 \\
0 & 1 & 1 & 0 & 1 \\
0 & 0 & 1 & 1 & 0
\end{pmatrix}, \quad
L = \begin{pmatrix}
2 & -1 & -1 & 0 & 0 \\
-1 & 3 & -1 & -1 & 0 \\
-1 & -1 & 4 & -1 & -1 \\
0 & -1 & -1 & 3 & -1 \\
0 & 0 & -1 & -1 & 2
\end{pmatrix}
$$

Checks on our graph:

- Length-2 walks: $(A^2)_{A, D} = 2$ (`A-B-D`, `A-C-D`), $(A^2)_{A, E} = 1$ (`A-C-E`), and $(A^2)_{A, A} = 2 = \deg(A)$.
- Quadratic form at $\mathbf{x} = (0, 1, 2, 3, 5)$: $\mathbf{x}^\top L \mathbf{x} = 24.0$, matching $\sum (x_i - x_j)^2 = 1+4+1+4+1+4+9 = 24$.
- Eigenvalues of $L$: `[0.0, 1.586, 3.0, 4.414, 5.0]`. Exactly one eigenvalue is $0$ (one connected component), and $\lambda_2 = 1.586$.

## Try it in Python

This reproduces every number, traversal order, matrix and eigenvalue check above.

```python
from collections import deque
import heapq
import numpy as np

nodes = ["A", "B", "C", "D", "E"]
edges_w = [
    ("A", "B", 1), ("A", "C", 4), ("B", "C", 2),
    ("B", "D", 5), ("C", "D", 1), ("D", "E", 1), ("C", "E", 4),
]
adj = {u: [] for u in nodes}
for u, v, w in edges_w:
    adj[u].append((v, w))
    adj[v].append((u, w))
for u in nodes:
    adj[u].sort()

degrees = {u: len(adj[u]) for u in nodes}
print("degrees:", degrees, "sum:", sum(degrees.values()), "2|E|:", 2 * len(edges_w))

# BFS
dist_hop = {"A": 0}
bfs_order, q = [], deque(["A"])
while q:
    u = q.popleft()
    bfs_order.append(u)
    for v, _ in adj[u]:
        if v not in dist_hop:
            dist_hop[v] = dist_hop[u] + 1
            q.append(v)
print("BFS order:", bfs_order, "hops:", dist_hop)

# Iterative DFS (pushes sorted neighbours, pops last first)
seen, dfs_order, stack = set(), [], ["A"]
while stack:
    u = stack.pop()
    if u in seen:
        continue
    seen.add(u)
    dfs_order.append(u)
    for v, _ in adj[u]:
        if v not in seen:
            stack.append(v)
print("DFS order:", dfs_order)

# Dijkstra from A
dist = {u: float("inf") for u in nodes}
prev = {u: None for u in nodes}
dist["A"] = 0
pq, settled = [(0, "A")], []
while pq:
    d, u = heapq.heappop(pq)
    if d > dist[u]:
        continue
    settled.append((u, d))
    for v, w in adj[u]:
        if d + w < dist[v]:
            dist[v] = d + w
            prev[v] = u
            heapq.heappush(pq, (dist[v], v))
path, cur = [], "E"
while cur is not None:
    path.append(cur)
    cur = prev[cur]
path.reverse()
print("Dijkstra settled:", settled)
print("shortest path A->E:", " -> ".join(path), "cost:", dist["E"])

# Kahn's topological sort on the 5-task DAG
dag_nodes = ["T1", "T2", "T3", "T4", "T5"]
dag_edges = [("T1", "T2"), ("T1", "T3"), ("T2", "T4"), ("T3", "T4"), ("T4", "T5")]
dag_adj = {u: [] for u in dag_nodes}
indeg = {u: 0 for u in dag_nodes}
for u, v in dag_edges:
    dag_adj[u].append(v)
    indeg[v] += 1
q = deque(sorted(u for u in dag_nodes if indeg[u] == 0))
topo = []
while q:
    u = q.popleft()
    topo.append(u)
    for v in sorted(dag_adj[u]):
        indeg[v] -= 1
        if indeg[v] == 0:
            q.append(v)
print("topological sort:", topo)

# Adjacency matrix, degree matrix, Laplacian
idx = {u: i for i, u in enumerate(nodes)}
A = np.zeros((5, 5))
for u, v, _ in edges_w:
    A[idx[u], idx[v]] = A[idx[v], idx[u]] = 1.0
D = np.diag(A.sum(axis=1))
L = D - A
A2 = A @ A
print("A^2[A,D]:", int(A2[0, 3]), "A^2[A,E]:", int(A2[0, 4]), "A^2[A,A]:", int(A2[0, 0]))
x = np.array([0.0, 1.0, 2.0, 3.0, 5.0])
edge_sum = sum((x[idx[u]] - x[idx[v]]) ** 2 for u, v, _ in edges_w)
print("x^T L x:", round(float(x @ L @ x), 3), "edge sum:", round(edge_sum, 3))
vals = np.linalg.eigvalsh(L)
print("Laplacian eigenvalues:", np.round(vals, 3).tolist())
print("zero eigenvalues:", int(np.sum(np.abs(vals) < 1e-9)), "Fiedler:", round(float(vals[1]), 3))
```

## Where this shows up in LLMs

Every neural network forward pass executes over a computation DAG ordered by topological sort, and backpropagation walks the reverse order. Attention itself acts like a weighted directed graph over tokens (a causal mask restricts edges to past tokens). Outside the transformer, agent workflows schedule tool calls as DAGs, retrieval-augmented systems query knowledge graphs and citation networks, and graph neural networks smooth node embeddings across edges using normalized versions of $A$ and $L$.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked weighted graph, why does Dijkstra's algorithm pick A -> B -> C -> D -> E instead of A -> C -> E?",
      "options": [
        "A -> C -> E has total cost 8, while A -> B -> C -> D -> E has total cost 5",
        "A -> C -> E is disconnected from E",
        "Dijkstra always maximizes the number of hops",
        "Edge A-C is directed from C to A"
      ],
      "answer": 0,
      "explain": "Dijkstra minimizes total edge weight, not hop count. Although A -> C -> E uses only two hops, its weights 4 + 4 = 8 exceed 1 + 2 + 1 + 1 = 5."
    },
    {
      "q": "When is Dijkstra's algorithm guaranteed to compute exact shortest-path distances?",
      "options": [
        "Whenever the graph has fewer than 1,000 nodes",
        "Whenever the graph contains at least one cycle",
        "Whenever all edge weights are non-negative",
        "Whenever the adjacency matrix is upper triangular"
      ],
      "answer": 2,
      "explain": "Non-negative weights ensure that settling the minimum-distance vertex in the queue can never be undercut later by a shorter path through an unsettled vertex."
    },
    {
      "q": "What does the multiplicity of eigenvalue 0 in the graph Laplacian L = D - A count?",
      "options": [
        "The number of cycles in the graph",
        "The number of connected components in the graph",
        "The maximum vertex degree",
        "The total number of edges"
      ],
      "answer": 1,
      "explain": "Every connected component yields an independent constant eigenvector with eigenvalue 0. In our connected 5-node example, exactly one eigenvalue equals 0."
    },
    {
      "q": "Which property holds for every finite directed graph that admits a topological ordering?",
      "options": [
        "It must be a tree",
        "Every vertex must have in-degree 1",
        "It must have a unique ordering",
        "It must be acyclic (a DAG)"
      ],
      "answer": 3,
      "explain": "A cycle makes it impossible to place every source vertex before its target. A DAG need not be a tree, and as our pipeline shows, multiple valid orderings can exist."
    }
  ]
}
```
