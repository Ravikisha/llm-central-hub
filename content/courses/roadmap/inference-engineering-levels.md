---
title: "Inference engineering levels"
summary: "A ten-level roadmap from Python and linear algebra foundations to inference research, with explicit prerequisites and study-time math."
---

Modern language model serving combines linear algebra, neural architectures, GPU memory hierarchies, compilers and distributed systems. Reading those topics in a flat list wastes time because later lessons assume habits from earlier ones. This roadmap arranges ten levels as a prerequisite graph so you can pick a target role, skip branches you do not yet need, and schedule what remains.

Click or drag across the levels in the sketch below. The selected level turns orange, every direct and indirect prerequisite turns cobalt, and its direct next steps turn teal. Watch how the bottom readout updates the required prerequisite minutes and the shortest parallel path to reach that level.

```p5
// @title Ten-level inference engineering prerequisite graph
// @height 340
// @caption Click a level node or press left/right arrows over the canvas to inspect its prerequisite chain.
function sketch(p, size) {
  var selected = 7;
  var nodes = [
    { id: 1, col: 0, row: 0.5, name: "Foundations", min: 50, pre: [] },
    { id: 2, col: 1, row: 0.2, name: "Core deep learning", min: 58, pre: [1] },
    { id: 3, col: 2, row: 0.2, name: "Transformer internals", min: 56, pre: [2] },
    { id: 4, col: 1, row: 0.8, name: "Systems and memory", min: 48, pre: [1] },
    { id: 5, col: 2, row: 0.8, name: "GPU kernels", min: 54, pre: [4] },
    { id: 6, col: 3, row: 0.8, name: "Compilers and fusion", min: 52, pre: [3, 5] },
    { id: 7, col: 3, row: 0.2, name: "Serving and KV memory", min: 52, pre: [3, 4] },
    { id: 8, col: 4, row: 0.35, name: "Speed and parallelism", min: 54, pre: [5, 7] },
    { id: 9, col: 5, row: 0.5, name: "Builds and production", min: 78, pre: [6, 8] },
    { id: 10, col: 6, row: 0.5, name: "Research practice", min: 60, pre: [9] }
  ];
  function byId(id) { return nodes[id - 1]; }
  function getAncestors(target) {
    var seen = {}, stack = byId(target).pre.slice();
    while (stack.length) {
      var u = stack.pop();
      if (!seen[u]) {
        seen[u] = true;
        var ps = byId(u).pre;
        for (var i = 0; i < ps.length; i++) stack.push(ps[i]);
      }
    }
    return seen;
  }
  function criticalPath(id) {
    var n = byId(id), best = 0;
    for (var i = 0; i < n.pre.length; i++) {
      var v = criticalPath(n.pre[i]);
      if (v > best) best = v;
    }
    return n.min + best;
  }
  function pos(n) {
    var padX = 46, topY = 48, botY = p.height - 96;
    var x = padX + (n.col / 6) * (p.width - padX * 2);
    var y = topY + n.row * (botY - topY);
    return { x: x, y: y };
  }
  function pickAt(mx, my) {
    var bestId = selected, bestD = 34;
    for (var i = 0; i < nodes.length; i++) {
      var pt = pos(nodes[i]);
      var d = p.dist(mx, my, pt.x, pt.y);
      if (d < bestD) { bestD = d; bestId = nodes[i].id; }
    }
    selected = bestId;
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) pickAt(p.mouseX, p.mouseY);
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) pickAt(p.mouseX, p.mouseY);
  };
  p.keyPressed = function () {
    if (p.mouseX < 0 || p.mouseX > p.width || p.mouseY < 0 || p.mouseY > p.height) return;
    if (p.keyCode === p.RIGHT_ARROW) { selected = Math.min(10, selected + 1); return false; }
    if (p.keyCode === p.LEFT_ARROW) { selected = Math.max(1, selected - 1); return false; }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var anc = getAncestors(selected);
    var nextSet = {};
    for (var i = 0; i < nodes.length; i++) {
      if (nodes[i].pre.indexOf(selected) !== -1) nextSet[nodes[i].id] = true;
    }
    for (i = 0; i < nodes.length; i++) {
      var to = nodes[i], tp = pos(to);
      for (var j = 0; j < to.pre.length; j++) {
        var from = byId(to.pre[j]), fp = pos(from);
        if ((to.id === selected || anc[to.id]) && anc[from.id]) {
          p.stroke(36, 70, 216); p.strokeWeight(2.5);
        } else if (from.id === selected && nextSet[to.id]) {
          p.stroke(14, 140, 122); p.strokeWeight(2.5);
        } else {
          p.stroke(20, 24, 31, 30); p.strokeWeight(1.5);
        }
        p.line(fp.x, fp.y, tp.x, tp.y);
      }
    }
    for (i = 0; i < nodes.length; i++) {
      var n = nodes[i], np = pos(n);
      var fillCol = [250, 250, 251], strokeCol = [110, 118, 129], txtCol = [20, 24, 31];
      if (n.id === selected) { fillCol = [255, 79, 31]; strokeCol = [255, 79, 31]; txtCol = [250, 250, 251]; }
      else if (anc[n.id]) { fillCol = [36, 70, 216]; strokeCol = [36, 70, 216]; txtCol = [250, 250, 251]; }
      else if (nextSet[n.id]) { fillCol = [14, 140, 122]; strokeCol = [14, 140, 122]; txtCol = [250, 250, 251]; }
      p.fill(fillCol[0], fillCol[1], fillCol[2]);
      p.stroke(strokeCol[0], strokeCol[1], strokeCol[2]);
      p.strokeWeight(2);
      p.circle(np.x, np.y, 40);
      p.noStroke();
      p.fill(txtCol[0], txtCol[1], txtCol[2]);
      p.textSize(13);
      p.textAlign(p.CENTER, p.CENTER);
      p.text("L" + n.id, np.x, np.y);
    }
    var sel = byId(selected), cum = sel.min;
    for (i = 0; i < nodes.length; i++) { if (anc[nodes[i].id]) cum += nodes[i].min; }
    var cp = criticalPath(selected);
    var preTxt = sel.pre.length ? sel.pre.map(function (id) { return "L" + id; }).join(", ") : "none";
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(20, p.height - 62, p.width - 20, p.height - 62);
    p.noStroke(); p.textAlign(p.LEFT, p.TOP); p.textSize(13);
    p.fill(20, 24, 31);
    p.text("L" + sel.id + " " + sel.name + " (" + sel.min + " min)  |  direct prerequisites: " + preTxt, 24, p.height - 50);
    p.fill(110, 118, 129);
    p.text("Closure: " + cum + " min (" + (cum / 60).toFixed(2) + " h)  |  critical path: " + cp + " min (" + (cp / 60).toFixed(2) + " h)", 24, p.height - 28);
  };
}
```

## The idea

An inference roadmap works best as a **directed acyclic graph (DAG)** rather than a numbered checklist. After Level 1, the curriculum splits into two parallel tracks: a model track (Levels 2 and 3) and a systems track (Levels 4 and 5). Separating them reflects how serving bottlenecks actually divide. You need transformer mechanics to understand the KV cache, and you need CPU and GPU memory hierarchies to understand why memory bandwidth stalls generation.

Midway through, the tracks reconnect along two distinct paths. Level 7 (serving and KV memory) needs only Levels 3 and 4, so an application engineer can learn prefill, decode, paged attention and continuous batching without writing custom GPU kernels first. Level 6 (compilers and graph fusion) waits for both transformer structure and GPU tiling. Level 8 merges GPU kernels with serving mechanics for attention optimisation, quantization and multi-GPU execution. Levels 9 and 10 turn those ideas into working builds, capacity plans and reproducible experiments.

The table lists an illustrative three-lesson spine per level. Every link points to a lesson that exists in the catalogue, and minutes come from each course's index.

| Level | Focus | Prereqs | Representative lessons (min) | Min |
|---|---|---|---|---|
| 1 | Foundations | none | [NumPy arrays](/courses/python/numpy-arrays) (16), [Vectors](/courses/math/vectors-and-dot-products) (14), [Matrices](/courses/math/matrices-as-transformations) (20) | 50 |
| 2 | Core deep learning | L1 | [Feedforward](/courses/dl/feedforward-networks) (18), [Backprop](/courses/dl/backpropagation) (22), [Gradient descent](/courses/math/gradient-descent) (18) | 58 |
| 3 | Transformer internals | L2 | [Self-attention](/courses/arch/self-attention) (22), [Transformer block](/courses/arch/transformer-block) (18), [GQA](/courses/arch/grouped-query-attention) (16) | 56 |
| 4 | Systems and memory | L1 | [OS processes](/courses/computer-science/operating-systems-and-processes) (16), [Cache lines](/courses/cpp/memory-layout-and-cache-lines) (16), [CPU/NUMA](/courses/hardware/cpu-cache-hierarchy-and-numa) (16) | 48 |
| 5 | GPU kernels | L4 | [GPU SIMT](/courses/gpu/gpu-architecture-and-simt) (18), [Tiled matmul](/courses/gpu/tiled-matrix-multiplication) (18), [Triton](/courses/gpu/triton-kernels) (18) | 54 |
| 6 | Compilers and fusion | L3, L5 | [IRs](/courses/compilers/compiler-architecture-and-ir) (16), [Fusion](/courses/compilers/operator-fusion-and-graph-optimisation) (18), [TorchInductor](/courses/compilers/torch-compile-and-inductor) (18) | 52 |
| 7 | Serving and KV memory | L3, L4 | [Prefill/decode](/courses/inference/prefill-and-decode) (16), [Paged KV](/courses/inference/paged-attention-and-kv-memory) (18), [Continuous batching](/courses/inference/continuous-batching-internals) (18) | 52 |
| 8 | Speed and parallelism | L5, L7 | [FlashAttention](/courses/inference/flash-attention) (18), [Quantization](/courses/inference/quantization-formats) (18), [TP/PP serving](/courses/inference/tensor-and-pipeline-parallel-inference) (18) | 54 |
| 9 | Builds and production | L6, L8 | [KV loop](/courses/projects/kv-cache-inference-loop) (30), [Speculative sim](/courses/projects/build-a-speculative-decoder-simulator) (30), [Capacity](/courses/ops/cost-and-capacity-planning) (18) | 78 |
| 10 | Research practice | L9 | [Systems lab](/courses/research/ai-systems-research-lab) (22), [Reproducing](/courses/research/reproducing-results) (20), [Attention scaling](/courses/papers/reproduce-attention-scaling) (18) | 60 |

## The formulas

Two graph quantities tell you how long a target level $k$ takes to reach. Let $P(k)$ be the set of direct prerequisites of level $k$, let $A(k)$ be its full ancestor set (all direct and indirect prerequisites), and let $t(u)$ be the estimated reading time of level $u$ in minutes.

$$
T_{\text{cum}}(k) = t(k) + \sum_{u \in A(k)} t(u)
$$

Here $T_{\text{cum}}(k)$ is the total sequential study time required for level $k$ and everything it depends on. For parallel study (two learners or alternating tracks), the critical-path time $C(k)$ is the longest chain of dependencies ending at $k$:

$$
C(k) = t(k) + \max_{u \in P(k)} C(u)
$$

When $P(k)$ is empty, $C(k) = t(k)$. The **earliest wave** $d(k)$ uses the same recurrence with every node weighted 1, giving the minimum number of sequential stages.

## The worked example

Start with the illustrative 30-lesson spine above (reading estimates from the course index files; deeper practice adds more time).

1. **Full sequential total.** Summing all ten levels gives $50 + 58 + 56 + 48 + 54 + 52 + 52 + 54 + 78 + 60 = 562$ minutes, or $9.37$ hours. At 3 hours (180 minutes) per week, that takes $3.12$ weeks.
2. **Parallel waves.** Grouping levels by earliest wave yields 7 stages: Wave 1 (`L1`), Wave 2 (`L2, L4`), Wave 3 (`L3, L5`), Wave 4 (`L6, L7`), Wave 5 (`L8`), Wave 6 (`L9`), and Wave 7 (`L10`).
3. **Critical path to Level 10.** Compare the two branches entering Level 6: `L1 -> L2 -> L3 -> L6` totals $50 + 58 + 56 + 52 = 216$ minutes, while `L1 -> L4 -> L5 -> L6` totals $204$ minutes. The longer path through `L3 -> L7` also hits $216$ minutes. Continuing through `L8` (270), `L9` (348) and `L10` gives $C(10) = 408$ minutes ($6.8$ hours, or $2.27$ weeks at 3 hours per week). The sequential-to-critical ratio is $562 / 408 = 1.38$.
4. **Scoped goal: reaching Level 7.** Its ancestor set is `{1, 2, 3, 4}`. Its closure time is $50 + 58 + 56 + 48 + 52 = 264$ minutes ($4.4$ hours, or $1.47$ weeks at 3 hours per week). You skip Levels 5, 6, 8, 9 and 10 completely and still understand KV-cache memory management and continuous batching.

## Code

This Python block verifies acyclicity with Kahn's algorithm, prints every level's minute total and study wave, reconstructs the critical path, and checks the Level 7 and Level 10 budgets.

```python
from collections import deque

levels = {
    1: ("Foundations", [], [16, 14, 20]),
    2: ("Core deep learning", [1], [18, 22, 18]),
    3: ("Transformer internals", [2], [22, 18, 16]),
    4: ("Systems and memory", [1], [16, 16, 16]),
    5: ("GPU kernels", [4], [18, 18, 18]),
    6: ("Compilers and fusion", [3, 5], [16, 18, 18]),
    7: ("Serving and KV memory", [3, 4], [16, 18, 18]),
    8: ("Speed and parallelism", [5, 7], [18, 18, 18]),
    9: ("Builds and production", [6, 8], [30, 30, 18]),
    10: ("Research practice", [9], [22, 20, 18]),
}

mins = {k: sum(v[2]) for k, v in levels.items()}
total_min = sum(mins.values())
print("minutes per level:", mins)
print("total sequential:", total_min, "min =", round(total_min / 60, 2), "h")

depth, cp = {}, {}
for k in sorted(levels):
    pre = levels[k][1]
    depth[k] = 1 if not pre else 1 + max(depth[u] for u in pre)
    cp[k] = mins[k] if not pre else mins[k] + max(cp[u] for u in pre)

waves = {}
for k, d in depth.items():
    waves.setdefault(d, []).append(k)
for d in sorted(waves):
    print(f"wave {d}:", waves[d])

path, cur = [], 10
while True:
    path.append(cur)
    pre = levels[cur][1]
    if not pre:
        break
    cur = max(pre, key=lambda u: cp[u])
path.reverse()
print("critical path L10:", path, cp[10], "min =", round(cp[10] / 60, 2), "h")
print("speedup ratio:", round(total_min / cp[10], 2))

def ancestors(target):
    seen, stack = set(), list(levels[target][1])
    while stack:
        u = stack.pop()
        if u not in seen:
            seen.add(u)
            stack.extend(levels[u][1])
    return sorted(seen)

for target in (7, 10):
    anc = ancestors(target)
    cum = sum(mins[u] for u in anc) + mins[target]
    print(f"L{target} ancestors={anc} closure={cum} min ({round(cum / 60, 2)} h), "
          f"weeks@3h={round(cum / 180, 2)}")
print("L10 critical path weeks@3h:", round(cp[10] / 180, 2))

# Kahn's topological sort check
in_deg = {k: len(levels[k][1]) for k in levels}
adj = {k: [] for k in levels}
for k, (_, pre, _) in levels.items():
    for u in pre:
        adj[u].append(k)
q = deque(sorted(k for k, d in in_deg.items() if d == 0))
order = []
while q:
    u = q.popleft()
    order.append(u)
    for v in sorted(adj[u]):
        in_deg[v] -= 1
        if in_deg[v] == 0:
            q.append(v)
print("topological order:", order, "count:", len(order))
```

## Where this shows up in LLMs

Inference teams split across the same branches drawn above. Serving-platform engineers spend most of their time in Levels 3, 4, 7 and 9 (KV memory, batching and capacity planning), while kernel engineers focus on Levels 4, 5, 6 and 8 (memory bandwidth, fusion and low-precision math). Researchers studying new attention mechanisms or distributed caching sit at Level 10, reusing benchmarks and ablations built on top of both tracks.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which quantity measures the total study time of a target level plus every direct and indirect prerequisite?",
      "options": [
        "The earliest wave d(k)",
        "The critical-path time C(k)",
        "The prerequisite closure time T_cum(k)",
        "The in-degree of level k"
      ],
      "answer": 2,
      "explain": "Closure sums the target level and its full ancestor set A(k). Critical-path time C(k) tracks only the longest single chain, and d(k) counts stages rather than minutes."
    },
    {
      "q": "In the worked example, what is the critical-path time to reach Level 10?",
      "options": [
        "408 minutes (6.8 hours)",
        "562 minutes (9.37 hours)",
        "264 minutes (4.4 hours)",
        "216 minutes (3.6 hours)"
      ],
      "answer": 0,
      "explain": "The longest chain is L1 -> L2 -> L3 -> L7 -> L8 -> L9 -> L10, which sums to 408 minutes. 562 is the sequential total of all ten levels, 264 is the Level 7 closure, and 216 is the path to Level 6 or Level 7."
    },
    {
      "q": "Why can a learner study Level 7 (serving and KV memory) without completing Level 5 (GPU kernels) first?",
      "options": [
        "Level 7 has no prerequisites at all",
        "GPU kernels are unrelated to LLM serving speed",
        "Level 5 depends on Level 7 instead",
        "Level 7 depends only on Levels 3 and 4, skipping the kernel track"
      ],
      "answer": 3,
      "explain": "Understanding prefill, decode, paged attention and continuous batching requires transformer structure (L3) and memory concepts (L4). Custom GPU kernels enter later at Level 8."
    },
    {
      "q": "How many parallel study waves does the ten-level DAG require when independent branches run together?",
      "options": [
        "10 waves",
        "7 waves",
        "5 waves",
        "3 waves"
      ],
      "answer": 1,
      "explain": "Three pairs run in parallel (L2 with L4, L3 with L5, and L6 with L7), collapsing ten levels into seven sequential waves. Ten ignores parallelism, and five or three would violate prerequisite edges."
    }
  ]
}
```
