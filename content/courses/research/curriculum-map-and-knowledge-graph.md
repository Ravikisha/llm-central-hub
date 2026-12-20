---
title: "Curriculum map and knowledge graph"
summary: "Map how the 19 course folders depend on each other and compute a valid study order with topological sort."
---

A long curriculum is hard to navigate as a flat list. Some courses assume you already know matrix calculus or backpropagation, while others can be studied in parallel. Modeling those dependencies as a graph turns a confusing catalog into a clear study plan with verifiable orderings.

Read the diagram from left to right. Because Mermaid diagrams stay clearest with 12 nodes or fewer, closely related course folders share a single grouped node here. All 19 folders appear inside the boxes, and the individual prerequisites live in the table and code below.

```mermaid
flowchart LR
    found["python, math"] --> ml["ml, labs"]
    found --> sys["cpp, gpu, inference"]
    ml --> dl["dl"]
    dl --> nlp["nlp"]
    dl --> sys
    dl --> res["research, papers"]
    nlp --> arch["arch"]
    nlp --> eng["eng, ops"]
    nlp --> res
    arch --> train["train"]
    arch --> sys
    arch --> res
    arch --> app["agents, multimodal"]
    eng --> app
    eng --> cap["projects, capstones"]
    train --> cap
    res --> cap
    app --> cap
```

## The idea

A curriculum map is a **directed acyclic graph (DAG)**. Each course folder is a **node** (vertex), and each prerequisite relationship is a **directed edge** pointing from the course you take first to the course that depends on it.

- **In-degree** counts how many prerequisites a node still needs before you can start it.
- **Acyclic** means the graph contains no loops. If `nlp` required `arch` and `arch` required `nlp`, no valid starting order would exist.
- **Topological order** is a linear sequence of all nodes such that for every directed edge $(u, v)$, course $u$ appears before course $v$.

**Kahn's algorithm** finds a topological order cleanly. Start with every node whose in-degree is 0 (no unfinished prerequisites). Pop one node, append it to the output list, and subtract 1 from the in-degree of every dependent node. Whenever a dependent's in-degree drops to 0, add it to the ready queue. Repeat until the ready queue is empty.

Because several courses often share in-degree 0 at the same time, a DAG usually admits many valid topological orders. You can break ties alphabetically for a deterministic list, or group ready courses into **study waves** that can be taken in parallel.

## The formula

For a directed graph $G = (V, E)$, the in-degree of node $v$ is the count of incoming edges:

$$
d^-(v) = |\{u \in V : (u, v) \in E\}|
$$

Here $V$ is the set of all course nodes, $E$ is the set of directed prerequisite edges $(u, v)$ meaning "$u$ before $v$", and $d^-(v)$ is the number of prerequisites that still block $v$. If Kahn's algorithm finishes with an output list $S$ such that $|S| < |V|$, the graph contains at least one cycle and no valid study order exists.

## The worked example

The table lists all 19 existing course folders in this repository and the direct prerequisites used in the graph below. That yields 19 nodes and 29 directed edges.

| Course folder | Direct prerequisites | In-degree |
|---|---|---|
| `python` | none | 0 |
| `math` | none | 0 |
| `cpp` | `python` | 1 |
| `ml` | `python`, `math` | 2 |
| `dl` | `ml` | 1 |
| `labs` | `math`, `ml` | 2 |
| `gpu` | `python`, `math`, `dl` | 3 |
| `nlp` | `dl` | 1 |
| `arch` | `nlp` | 1 |
| `eng` | `nlp` | 1 |
| `research` | `dl`, `nlp` | 2 |
| `agents` | `eng`, `arch` | 2 |
| `inference` | `arch` | 1 |
| `multimodal` | `dl`, `arch` | 2 |
| `ops` | `eng` | 1 |
| `papers` | `arch`, `research` | 2 |
| `train` | `arch` | 1 |
| `projects` | `eng`, `train` | 2 |
| `capstones` | `eng`, `research`, `agents`, `multimodal` | 4 |

Trace the wave-by-wave execution by hand:

1. **Wave 1** starts with the two in-degree-0 nodes: `math` and `python`. Finishing them unlocks `cpp` and `ml` (reducing `gpu` and `labs` too, though both still wait for later courses).
2. **Wave 2** finishes `cpp` and `ml`, which unlocks `dl` and `labs`.
3. **Wave 3** finishes `dl` and `labs`, which drops `gpu` and `nlp` to in-degree 0 (`research` still waits for `nlp`).
4. **Wave 4** finishes `gpu` and `nlp`, unlocking `arch`, `eng`, and `research`.
5. **Wave 5** finishes `arch`, `eng`, and `research`, unlocking six specialist courses together: `agents`, `inference`, `multimodal`, `ops`, `papers`, and `train`.
6. **Wave 6** finishes those six courses, leaving `capstones` and `projects` ready.
7. **Wave 7** finishes `capstones` and `projects`, completing all 19 courses.

When Kahn's algorithm breaks ties alphabetically instead of by waves, it prints one valid flat order: `math, python, cpp, ml, dl, gpu, labs, nlp, arch, eng, agents, inference, multimodal, ops, research, capstones, papers, train, projects`. Notice that `capstones` appears before `papers`, `train`, and `projects` in that flat list because none of those three is listed as a direct prerequisite of `capstones`.

If you accidentally create a cycle, such as setting `nlp` to require `arch` while `arch` requires `nlp`, the nodes `arch`, `eng`, and `nlp` never reach in-degree 0. Kahn's algorithm stops early and reports the cycle involving `['arch', 'eng', 'nlp']`.

## Code

This standard-library Python script reads the 19-course prerequisite dictionary, checks for cycles, computes both the deterministic topological order and parallel study waves, and verifies every edge direction.

```python
import heapq

prereqs = {
    "python": [],
    "math": [],
    "ml": ["python", "math"],
    "dl": ["ml"],
    "nlp": ["dl"],
    "arch": ["nlp"],
    "train": ["arch"],
    "eng": ["nlp"],
    "research": ["dl", "nlp"],
    "inference": ["arch"],
    "agents": ["eng", "arch"],
    "gpu": ["python", "math", "dl"],
    "multimodal": ["dl", "arch"],
    "ops": ["eng"],
    "papers": ["arch", "research"],
    "projects": ["eng", "train"],
    "cpp": ["python"],
    "labs": ["math", "ml"],
    "capstones": ["eng", "research", "agents", "multimodal"],
}

def topo_sort(graph):
    indeg = {node: len(deps) for node, deps in graph.items()}
    children = {node: [] for node in graph}
    for node, deps in graph.items():
        for dep in deps:
            if dep not in graph:
                raise ValueError(f"Unknown prerequisite: {dep}")
            children[dep].append(node)

    # Lexicographical Kahn's algorithm for a deterministic valid order
    ready = sorted(node for node, d in indeg.items() if d == 0)
    heapq.heapify(ready)
    order = []
    while ready:
        cur = heapq.heappop(ready)
        order.append(cur)
        for nxt in children[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(ready, nxt)

    if len(order) != len(graph):
        remaining = sorted(set(graph) - set(order))
        raise ValueError(f"Cycle detected involving: {remaining}")
    return order

def study_waves(graph):
    indeg = {node: len(deps) for node, deps in graph.items()}
    children = {node: [] for node in graph}
    for node, deps in graph.items():
        for dep in deps:
            children[dep].append(node)

    current = sorted(node for node, d in indeg.items() if d == 0)
    waves = []
    seen = 0
    while current:
        waves.append(current)
        seen += len(current)
        nxt_wave = []
        for cur in current:
            for nxt in children[cur]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    nxt_wave.append(nxt)
        current = sorted(nxt_wave)
    if seen != len(graph):
        raise ValueError("Cycle detected while building waves")
    return waves

order = topo_sort(prereqs)
waves = study_waves(prereqs)
edge_count = sum(len(deps) for deps in prereqs.values())

print("courses:", len(prereqs))
print("edges:", edge_count)
print("order:", ", ".join(order))
print("waves:")
for i, wave in enumerate(waves, start=1):
    print(f"  wave {i}:", ", ".join(wave))

# Verify every prerequisite comes earlier than its dependent
pos = {course: i for i, course in enumerate(order)}
for course, deps in prereqs.items():
    for dep in deps:
        assert pos[dep] < pos[course], f"{dep} must precede {course}"
print("order verified: True")

# Cycle check on a broken mini-graph
cyclic = {"nlp": ["arch"], "arch": ["nlp"], "eng": ["nlp"]}
try:
    topo_sort(cyclic)
except ValueError as exc:
    print("cycle test:", exc)
```

## Where this shows up in LLMs

Dependency graphs and topological sorting sit underneath deep learning frameworks and agent workflows alike. Autograd engines walk computation graphs in topological order during the forward pass and in reverse order during backpropagation. Data pipelines, distributed training schedules, and multi-step tool-using agents rely on the same DAG check to run independent steps in parallel while preventing circular dependencies.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In Kahn's algorithm, which nodes enter the ready queue before the first pop?",
      "options": [
        "The nodes with the most outgoing edges",
        "The nodes listed last in the dictionary",
        "The nodes whose in-degree is 0",
        "Every node with at least one prerequisite"
      ],
      "answer": 2,
      "explain": "Only nodes with zero unfinished prerequisites can be taken first. In the curriculum map, those are math and python."
    },
    {
      "q": "In the worked example, why can 'capstones' appear before 'papers' and 'train' in the alphabetical topological order?",
      "options": [
        "Neither 'papers' nor 'train' is listed as a prerequisite of 'capstones', and 'capstones' sorts earlier alphabetically",
        "Topological sort ignores prerequisites for advanced courses",
        "Kahn's algorithm always places the largest course first",
        "The graph contains a cycle involving 'papers' and 'train'"
      ],
      "answer": 0,
      "explain": "A valid topological order only requires each node's listed prerequisites to come earlier. Once eng, research, agents, and multimodal finish, capstones is ready and beats papers alphabetically."
    },
    {
      "q": "What does it mean when Kahn's algorithm stops with fewer output nodes than total nodes in the graph?",
      "options": [
        "Two nodes have the same alphabetical name",
        "The graph has two starting courses",
        "Every node was visited twice",
        "The graph contains at least one directed cycle"
      ],
      "answer": 3,
      "explain": "Every node in a cycle (and anything downstream of it) keeps a positive in-degree forever, so the queue empties before all nodes are emitted."
    },
    {
      "q": "According to the worked example table, which courses become ready in wave 4 right after 'dl' and 'labs' finish?",
      "options": [
        "arch, eng, and research",
        "gpu and nlp",
        "cpp and ml",
        "capstones and projects"
      ],
      "answer": 1,
      "explain": "Finishing dl satisfies the last remaining prerequisite for both gpu (which already had python and math) and nlp. research still waits for nlp, so it arrives in wave 5."
    }
  ]
}
```
