---
title: "Graph RAG and knowledge graphs"
summary: "A knowledge graph stores facts as subject, relation, object triples. Graph RAG walks those links to gather evidence that plain chunk search misses."
---

Ask a document store, "Which company did Mira's company acquire?" The answer may be spread over two passages. One says Mira founded Lumen Labs. Another says Lumen Labs acquired Parsec. Neither passage names both Mira and Parsec, so a search on the question's words can return one passage and miss the other. A graph of facts lets a system follow the chain from one fact to the next.

The diagram below holds the six facts used in this lesson. Follow the arrows out of Mira and count how many steps each name is away.

```mermaid
flowchart LR
  Mira -->|founded| LL["Lumen Labs"]
  LL -->|acquired| Parsec
  Parsec -->|makes| VE["Vector Engine"]
  Mira -->|lives in| Porto
  Porto -->|located in| Portugal
  VE -->|written in| Rust
```

## Facts as triples

A knowledge graph stores each fact as a triple: (subject, relation, object). "Mira founded Lumen Labs" becomes $(\text{Mira}, \text{founded}, \text{Lumen Labs})$. The subject and object are nodes, and the relation is a labelled arrow between them. A set of triples is a graph, and a graph can be walked one edge at a time.

Triples are useful because they are explicit. A question about "the company Mira founded" has a clear route: find the node Mira, then follow the edges labelled "founded".

## Why multi-hop questions defeat chunks

Chunk retrieval splits documents into passages, embeds each one, and returns the passages closest to the question. This works when the answer sits in one passage whose words overlap the question.

A multi-hop question hides a bridge. The question names Mira, but the bridge is Lumen Labs, and the question never mentions it. The passage about the acquisition names Lumen Labs and Parsec but not Mira, so it scores low against the question. Each hop adds a name the question did not contain, and similarity search has no step that makes the jump.

## Graph retrieval by walking edges

Graph retrieval starts by finding the entities in the query. Here that is Mira, found by matching the name against the nodes. Then the system walks outward. From each node it follows the outgoing edges to the neighbours and records how far each node is from the start.

Breadth-first search does this level by level. Nodes one edge away are at depth 1, and nodes two edges away are at depth 2. Stopping at a fixed depth keeps the walk bounded, even when the graph is large.

## The worked example

The question is "Which company did Mira's company acquire?" The start node is Mira, and the search runs for two hops.

- Start at Mira, depth 0. Its outgoing edges lead to Lumen Labs and Porto. Both are depth 1.
- Expand Lumen Labs. Its edge "acquired" leads to Parsec, which is depth 2.
- Expand Porto. Its edge "located in" leads to Portugal, which is depth 2.
- Parsec and Portugal are at the limit, so the walk does not expand them further.

The reached set is Mira, Lumen Labs, Porto, Parsec and Portugal. Vector Engine is not reached. It is three edges from Mira (Mira, Lumen Labs, Parsec, Vector Engine), so it lies beyond the two-hop limit.

The evidence set is the path to the answer, not every edge the walk touched. It has two triples: (Mira, founded, Lumen Labs) and (Lumen Labs, acquired, Parsec). The Porto and Portugal triples were reached but do not support the answer, so they are left out. The answer is Parsec.

The code below builds the graph as a dictionary and runs the same search.

```python
from collections import deque

triples = [
    ("Mira", "founded", "Lumen Labs"),
    ("Lumen Labs", "acquired", "Parsec"),
    ("Parsec", "makes", "Vector Engine"),
    ("Mira", "lives_in", "Porto"),
    ("Porto", "located_in", "Portugal"),
    ("Vector Engine", "written_in", "Rust"),
]

graph = {}
for subj, rel, obj in triples:
    graph.setdefault(subj, []).append((rel, obj))

def bfs(start, max_hops):
    depth = {start: 0}
    parent = {}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if depth[node] == max_hops:
            continue
        for rel, nxt in graph.get(node, []):
            if nxt not in depth:
                depth[nxt] = depth[node] + 1
                parent[nxt] = (node, rel)
                queue.append(nxt)
    return depth, parent

def path_to(target, parent):
    edges = []
    while target in parent:
        prev, rel = parent[target]
        edges.append((prev, rel, target))
        target = prev
    return list(reversed(edges))

depth, parent = bfs("Mira", 2)
order = sorted(depth, key=lambda n: (depth[n], n))
print("reached", order)
for node in order:
    print(node, "depth", depth[node])
print("Vector Engine reached:", "Vector Engine" in depth)
for s, r, o in path_to("Parsec", parent):
    print("evidence", s, r, o)
print("answer", path_to("Parsec", parent)[-1][2])
```

Running it prints the reached set, confirms that Vector Engine is out of range, and lists the two evidence triples that end at Parsec.

## Combining graph and text

Graph neighbourhoods and text chunks do different jobs. The graph gives the structure: which entities connect and by which relation. The text gives the detail that a triple leaves out, such as a date, a source or a qualifying clause. A common pattern is to take the reached entities, pull the passages that mention them, and give the model both the triples and the passages. The triples show the route, and the passages supply the wording to cite.

## The cost of building the graph

Someone, or some model, has to turn text into triples first. That step is where most of the trouble lives.

- Duplicate nodes: "Lumen Labs" in one triple and "Lumen Lab" in another become two nodes, and the path breaks.
- Reversed relations: (Parsec, acquired, Lumen Labs) sends the walk the wrong way.
- Invented facts: a triple the text never stated adds an edge the walk will trust.
- Unresolved references: "the firm" must be linked back to Lumen Labs, or the fact is lost.

Errors compound with depth. A two-hop answer needs two correct extractions, so a small error rate on each edge adds up. Two-hop questions fail more often than one-hop ones. Checking triples against the source text, and merging names carefully, costs time that plain chunking does not need.

## Where this shows up in LLMs

Some retrieval-augmented systems use a language model to extract entities and relations from documents, store them as a graph, and retrieve by walking edges before writing the answer. The extraction is itself a language model task, so the errors above apply to it directly. A graph helps most when many questions need two or three hops. For single-passage questions, chunk retrieval is usually cheaper and just as good.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does chunk retrieval miss the answer to 'Which company did Mira's company acquire?'",
      "options": [
        "Embedding models cannot store names",
        "Each chunk is too short to contain a sentence",
        "The bridge entity Lumen Labs is not in the question, so the acquisition passage scores low",
        "Breadth-first search is too slow for passages"
      ],
      "answer": 2,
      "explain": "The acquisition passage names Lumen Labs and Parsec but not Mira, so its similarity to the question is low. The chunk length and search speed are not the cause."
    },
    {
      "q": "In the worked example, why is Vector Engine absent from the reached set?",
      "options": [
        "It is three edges from Mira, beyond the two-hop limit",
        "It has no outgoing edges",
        "Its triple uses the relation written_in, which the walk ignores",
        "The walk stops at Parsec because Parsec is an answer"
      ],
      "answer": 0,
      "explain": "The path Mira, Lumen Labs, Parsec, Vector Engine has three edges, and the search stops at depth 2. Vector Engine does have an outgoing edge, and the walk follows all relations alike."
    },
    {
      "q": "Which two triples form the evidence set for the answer Parsec?",
      "options": [
        "(Mira, lives_in, Porto) and (Porto, located_in, Portugal)",
        "(Parsec, makes, Vector Engine) alone",
        "(Lumen Labs, acquired, Parsec) alone",
        "(Mira, founded, Lumen Labs) and (Lumen Labs, acquired, Parsec)"
      ],
      "answer": 3,
      "explain": "Reaching Parsec from Mira needs both hops, so both triples are evidence. The acquisition triple alone does not connect to Mira, and the Porto triples were reached but do not support the answer."
    },
    {
      "q": "The extractor wrote 'Lumen Lab' in one triple and 'Lumen Labs' in another. What is the most likely effect on the walk?",
      "options": [
        "The walk becomes deeper than the limit",
        "The graph holds two nodes for one company, so the path from Mira to Parsec breaks",
        "The relation names become too long to match",
        "The reached set grows to include every node"
      ],
      "answer": 1,
      "explain": "Two spellings create two nodes, and the edge out of one does not connect to the other, so the path is lost. The other options describe effects this error does not cause."
    }
  ]
}
```
