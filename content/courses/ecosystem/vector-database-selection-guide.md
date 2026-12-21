---
title: "Vector database selection guide"
summary: "Choosing a vector store means balancing index memory, recall, latency, filtering, and operational load against the scale of your embeddings."
---

A retrieval pipeline turns documents into numeric vectors called embeddings, then searches for the vectors closest to a query. At a few thousand items, almost any array scan feels instant. Once a collection grows into millions of chunks, storage shape, index memory, and filter support decide whether the system stays fast and affordable.

Drag left and right across the sketch below to change the collection size from 1 million to 20 million vectors (at 1,024 dimensions). Watch how quickly the planning memory for an HNSW graph index grows under FP32, FP16, INT8, and binary storage, compared with the fixed base-layer graph overhead.

```p5
// @title Planning memory by vector storage format
// @height 340
// @caption Drag left and right to change vector count from 1M to 20M (1,024 dims, m = 16).
function sketch(p, size) {
  var countM = 2;
  var d = 1024;
  var m = 16;
  var idBytes = 4;
  var alpha = 1.25;
  var gib = 1024 * 1024 * 1024;
  var formats = [
    { name: "FP32 (4 bytes)", b: 4, col: [110, 118, 129] },
    { name: "FP16 (2 bytes)", b: 2, col: [36, 70, 216] },
    { name: "INT8 (1 byte)", b: 1, col: [14, 140, 122] },
    { name: "Binary (1 bit)", b: 0.125, col: [255, 79, 31] }
  ];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    countM = Math.round(p.constrain(p.map(p.mouseX, 120, p.width - 40, 1, 20), 1, 20));
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 132, R = p.width - 104, T = 56, B = p.height - 58;
    var maxGiB = 100;
    function X(v) { return L + Math.min(1, v / maxGiB) * (R - L); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 5; g++) {
      var gx = X(g * 20);
      p.line(gx, T, gx, B);
      p.noStroke();
      p.fill(110, 118, 129);
      p.textSize(13);
      p.textAlign(p.CENTER, p.TOP);
      p.text((g * 20) + " GiB", gx, B + 8);
      p.stroke(20, 24, 31, 30);
    }
    var n = countM * 1000000;
    var graphGiB = (n * 2 * m * idBytes * alpha) / gib;
    var rowH = (B - T) / formats.length;
    for (var i = 0; i < formats.length; i++) {
      var f = formats[i];
      var vecGiB = (n * d * f.b * alpha) / gib;
      var total = vecGiB + graphGiB;
      var y = T + i * rowH + rowH * 0.5;
      p.noStroke();
      p.fill(20, 24, 31);
      p.textSize(13);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(f.name, L - 12, y);
      var wVec = Math.max(2, X(vecGiB) - L);
      var wGraph = Math.max(2, X(total) - X(vecGiB));
      p.fill(f.col[0], f.col[1], f.col[2]);
      p.rect(L, y - 12, wVec, 24, 2);
      p.fill(20, 24, 31, 30);
      p.rect(L + wVec, y - 12, wGraph, 24, 2);
      p.fill(110, 118, 129);
      p.textAlign(p.LEFT, p.CENTER);
      p.text(total.toFixed(1) + " GiB", L + wVec + wGraph + 8, y);
    }
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Collection size: " + countM + "M vectors  (shaded tail = graph + headroom)", L, 18);
  };
}
```

## Key axes when choosing a store

A **vector database** stores embeddings together with metadata fields and answers approximate nearest-neighbour (ANN) queries. Before picking a product, decide along four practical axes.

**Deployment shape.** An embedded local index runs inside your application process and works well for prototypes, desktop apps, or read-only snapshots. A vector extension inside an existing relational database keeps transactions, permissions, and backups in one place. A dedicated vector service earns its operational cost only when write throughput, multi-tenancy, or cluster-wide RAM exceeds what one database node can serve.

**Index structure and recall.** An exact flat scan compares the query against every stored vector, giving perfect **recall** (the fraction of true nearest neighbours found) at the price of scanning all bytes on every query. An **HNSW** (Hierarchical Navigable Small World) index builds a layered proximity graph that reaches high recall in milliseconds, but keeps graph links in memory alongside the vectors. An **IVF** (inverted file) index clusters vectors into buckets and probes only a few buckets per query, trading extra tuning and slightly lower recall for lower memory and faster builds.

**Quantization.** Storing each number as a 32-bit float (FP32) takes 4 bytes per dimension. Scalar quantization (INT8) compresses each number to 1 byte, and binary quantization compresses it to a single bit. Tighter quantization cuts RAM sharply, though aggressive compression such as binary search usually needs a second-stage **rerank** that fetches the top candidates at higher precision.

**Filtering and hybrid queries.** Production queries rarely ask for vectors alone; they filter by tenant, date, or permission tag, and often blend dense vectors with keyword scores. Post-filtering drops matches after the vector search and can return too few results when a filter is selective. Pre-filtering or inline graph filtering applies predicates during search so recall stays steadier.

## Planning memory formula

Most HNSW deployments keep both the vectors and the graph links in RAM. A simple lower-bound planning estimate for a single replica is:

$$
M_{\text{plan}} = \alpha \cdot N \cdot \left(d \cdot b + 2 \cdot m \cdot s_{\text{id}}\right)
$$

Here $M_{\text{plan}}$ is estimated memory in bytes, $N$ is the number of vectors, $d$ is the embedding dimension, and $b$ is bytes per component (4 for FP32, 2 for FP16, 1 for INT8, and 0.125 for 1-bit binary). The term $2 \cdot m \cdot s_{\text{id}}$ estimates base-layer neighbour pointers for graph degree parameter $m$ (each node stores up to $2m$ links in common implementations) and pointer size $s_{\text{id}}$ in bytes (commonly 4). The factor $\alpha$ adds headroom for upper graph layers, metadata, and allocator overhead. Actual engines vary, so treat this as a sizing estimate before benchmarking your real workload.

## The worked example

Consider an illustrative corpus of $N = 2{,}000{,}000$ document chunks with $d = 1{,}024$ dimensions, HNSW parameter $m = 16$, $s_{\text{id}} = 4$ bytes per pointer, and planning factor $\alpha = 1.25$. Divide bytes by $1024^3$ to express sizes in GiB.

| Configuration | Vector memory | Base graph | Planning total |
|---|---|---|---|
| Exact flat FP32 (no graph, $\alpha = 1.0$) | 7.629 GiB | 0.000 GiB | 7.629 GiB |
| HNSW FP32 | 7.629 GiB | 0.238 GiB | 9.835 GiB |
| HNSW FP16 | 3.815 GiB | 0.238 GiB | 5.066 GiB |
| HNSW INT8 | 1.907 GiB | 0.238 GiB | 2.682 GiB |
| HNSW binary (1-bit) | 0.238 GiB | 0.238 GiB | 0.596 GiB |

Moving HNSW from FP32 to INT8 saves 7.153 GiB per replica. Notice the total shrinks by 3.667x rather than 4x because the 0.238 GiB of graph links stays fixed while the vectors shrink. With binary quantization, graph pointers actually equal the compressed vector payload (0.238 GiB each), yet fetching the top 100 full FP32 vectors from disk for reranking reads only 400.0 KiB.

For contrast, an exact flat FP32 scan stores 8.192 decimal GB. At an illustrative memory bandwidth of 50 GB/s, streaming those bytes once for a single query takes 163.8 ms before any distance math or CPU contention.

## Code

This script reproduces the sizing table, compression ratio, and scan-time bound from the worked example.

```python
GIB = 1024 ** 3
GB = 1000 ** 3

N = 2_000_000
d = 1024
m = 16
s_id = 4
alpha = 1.25
bw_gbps = 50.0 * GB

configs = [
    ("Exact flat FP32", 4.0, 0, 1.0),
    ("HNSW FP32", 4.0, m, alpha),
    ("HNSW FP16", 2.0, m, alpha),
    ("HNSW INT8", 1.0, m, alpha),
    ("HNSW Binary (1-bit)", 0.125, m, alpha),
]

for name, b, m_deg, ovh in configs:
    vec_bytes = N * d * b
    graph_bytes = N * 2 * m_deg * s_id
    total_bytes = (vec_bytes + graph_bytes) * ovh
    print(f"{name:20s} | vec: {vec_bytes / GIB:.3f} GiB | graph: {graph_bytes / GIB:.3f} GiB | plan: {total_bytes / GIB:.3f} GiB")

flat_bytes = N * d * 4
print("Flat FP32 decimal GB:", round(flat_bytes / GB, 3))
print("Flat scan time at 50 GB/s (ms):", round((flat_bytes / bw_gbps) * 1000, 1))

fp32_plan = (N * d * 4 + N * 2 * m * s_id) * alpha
int8_plan = (N * d * 1 + N * 2 * m * s_id) * alpha
print("HNSW FP32/INT8 ratio:", round(fp32_plan / int8_plan, 3))
print("HNSW savings FP32->INT8 (GiB):", round((fp32_plan - int8_plan) / GIB, 3))
print("Top-100 FP32 rerank (KiB):", round((100 * d * 4) / 1024, 1))
```

## Where this shows up in LLMs

Vector stores back retrieval-augmented generation, semantic response caches, and long-term memory for agents. Teams often start with a vector extension inside their existing relational store so permission filters stay consistent with application data. They migrate to a quantized or dedicated cluster once RAM cost, write rate, or tenant isolation makes the single-node setup impractical.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does an exact flat scan become slow as a vector collection reaches millions of items?",
      "options": [
        "It cannot compute cosine similarity on FP32 vectors",
        "It needs to rebuild an HNSW graph on every query",
        "Every query must read all stored vector bytes from memory",
        "Metadata filters cannot run before an exact scan"
      ],
      "answer": 2,
      "explain": "An exact scan achieves perfect recall by checking every vector, so read latency grows directly with total stored bytes. Graph indexes avoid scanning the full table."
    },
    {
      "q": "In the worked example, why does switching HNSW from FP32 to INT8 reduce total planning RAM by 3.667x instead of 4x?",
      "options": [
        "The graph pointer overhead stays the same while vector bytes shrink by 4x",
        "INT8 uses 2 bytes per vector component in HNSW",
        "The planning factor alpha increases from 1.25 to 2.0",
        "HNSW stores a full FP32 copy in the base layer"
      ],
      "answer": 0,
      "explain": "Vector bytes drop from 7.629 GiB to 1.907 GiB (4x), but the 0.238 GiB of base-layer neighbour pointers does not shrink with scalar quantization."
    },
    {
      "q": "What is the main risk of using post-filtering on a highly selective metadata rule like a single small customer tenant?",
      "options": [
        "It doubles the RAM needed for the vector payload",
        "It forces the embedding model to re-encode documents",
        "It disables quantization during query execution",
        "The top vector hits may be discarded, returning too few or zero valid results"
      ],
      "answer": 3,
      "explain": "Post-filtering checks metadata only after retrieving the top-k vector neighbours. If few of those neighbours belong to the requested tenant, most candidates are dropped."
    },
    {
      "q": "When is binary (1-bit) quantization most practical in a retrieval pipeline?",
      "options": [
        "When exact nearest neighbours must be returned with zero recall loss",
        "When paired with a rerank step that scores the top candidates at higher precision",
        "When you have fewer than 1,000 vectors and no memory limit",
        "When you want to remove metadata indexes completely"
      ],
      "answer": 1,
      "explain": "One-bit codes sharply cut memory for the initial search, and rescoring the top shortlist (for example, 100 FP32 vectors at 400.0 KiB) recovers much of the ranking quality."
    }
  ]
}
```
