---
title: "Vector search and approximate nearest neighbours"
summary: "Exact vector search compares a query with every stored vector. Approximate methods such as IVF and HNSW search a small part of the index and trade a little recall for speed."
---

A retrieval system may hold millions of chunk vectors, and each user question must find the closest ones in milliseconds. Comparing the query with every stored vector is simple and correct, but it gets slow as the collection grows. Approximate nearest-neighbour (ANN) search keeps most of the answers and skips most of the comparisons.

Drag the amber point in the sketch below. The eight dots are vectors, and the two shaded groups are cells of a small index. The two rings mark the exact nearest neighbours. Watch what happens when the query sits close to the boundary between cells.

```p5
// @title Exact search versus one IVF cell
// @height 360
// @caption Drag the amber point. Blue dots are in the cell that IVF searches. Rings mark the exact top 2.
function sketch(p, size) {
  var pts = [[0.10,0.20],[0.20,0.10],[0.90,0.80],[1.00,0.90],[0.80,0.20],[0.20,0.90],[0.10,0.80],[0.55,0.60]];
  var cellOf = [0,0,1,1,1,0,0,0];
  var cents = [[0.23,0.52],[0.90,0.633]];
  var q = [0.70, 0.45];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    q[0] = p.constrain(p.map(p.mouseX, 40, p.width - 40, 0, 1), 0, 1);
    q[1] = p.constrain(p.map(p.mouseY, p.height - 40, 40, 0, 1), 0, 1);
  };
  function X(v) { return 40 + v * (p.width - 80); }
  function Y(v) { return p.height - 40 - v * (p.height - 80); }
  p.draw = function () {
    p.background(250, 250, 251);
    var dist = pts.map(function (pt) { return Math.hypot(pt[0] - q[0], pt[1] - q[1]); });
    var order = [0,1,2,3,4,5,6,7].sort(function (a, b) { return dist[a] - dist[b]; });
    var top = order.slice(0, 2);
    var cd = cents.map(function (c) { return Math.hypot(c[0] - q[0], c[1] - q[1]); });
    var probe = cd[0] < cd[1] ? 0 : 1;
    var found = 0;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(40, p.height - 40, p.width - 40, p.height - 40);
    p.line(40, 40, 40, p.height - 40);
    // Centroids
    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    for (var c = 0; c < 2; c++) {
      p.line(X(cents[c][0]) - 7, Y(cents[c][1]), X(cents[c][0]) + 7, Y(cents[c][1]));
      p.line(X(cents[c][0]), Y(cents[c][1]) - 7, X(cents[c][0]), Y(cents[c][1]) + 7);
    }
    // Lines from the query to the probed centroid
    p.stroke(255, 79, 31, 120);
    p.strokeWeight(1.5);
    p.line(X(q[0]), Y(q[1]), X(cents[probe][0]), Y(cents[probe][1]));
    // Vectors
    p.noStroke();
    for (var i = 0; i < pts.length; i++) {
      var inProbe = cellOf[i] === probe;
      if (inProbe && top.indexOf(i) >= 0) found++;
      if (inProbe) p.fill(36, 70, 216); else p.fill(110, 118, 129, 150);
      p.circle(X(pts[i][0]), Y(pts[i][1]), 11);
    }
    // Exact top 2
    p.noFill();
    p.stroke(20, 24, 31);
    p.strokeWeight(2);
    for (var t = 0; t < 2; t++) {
      p.circle(X(pts[top[t]][0]), Y(pts[top[t]][1]), 22);
    }
    // Query
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(X(q[0]), Y(q[1]), 14);
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Searched cell " + (probe === 0 ? "A" : "B") + ": recall@2 = " + (found / 2).toFixed(2), 44, 14);
    p.fill(110, 118, 129);
    p.text("teal crosses are cell centroids", 44, 32);
  };
}
```

## The idea

Exact search is a scan. For a query vector $\mathbf{q}$ and $N$ stored vectors of $d$ numbers each, the system computes $N$ distances, and each distance touches $d$ numbers. One query costs about $N \cdot d$ multiplications. That is fine for a thousand chunks and painful for a hundred million.

Approximate search accepts a small chance of missing a true neighbour in return for touching far fewer vectors. The quality of the search is measured by recall. If the exact top $k$ are the true answers, recall@$k$ is the fraction of them that the approximate method also returns.

An inverted file index (IVF) is the simplest route to this trade. Before any query arrives, the vectors are grouped into cells. Each cell has a centroid, which is the average of its members. A query first finds the nearest few centroids, then scans only the vectors in those cells. The number of cells to visit is the parameter nprobe. Small nprobe is fast and may miss neighbours near a cell boundary. Large nprobe is slower and more accurate. With nprobe equal to the number of cells, IVF becomes exact search again.

Product quantisation (PQ) attacks a different cost, memory. It splits each vector into short pieces and replaces each piece with the index of its nearest entry in a small learned codebook. The vector is then stored as a few small integers, and distances are estimated from lookup tables. The estimates are rougher than exact distances, so PQ is usually combined with IVF or a re-ranking step on the full vectors.

HNSW (hierarchical navigable small world) takes yet another route. It builds a layered graph in which each vector links to a few nearby vectors. The top layer has few nodes with long links, and the bottom layer holds every vector. A query enters at the top, moves greedily towards the query, and drops a layer each time it stops improving, so it reaches the neighbourhood of the answer after visiting a small fraction of the graph.

## The worked example

The sketch uses eight vectors in two dimensions, numbered 0 to 7. The query is $\mathbf{q} = (0.70, 0.45)$ and we want $k = 2$. Distances are Euclidean.

**Exact search.** Compute all eight distances. The closest are vector 7 at $0.212$ and vector 4 at $0.269$. The next is vector 2 at $0.403$, so the exact top-2 is {7, 4}.

**IVF with two cells.** The index puts vectors 0, 1, 5, 6 and 7 in cell A, and vectors 2, 3 and 4 in cell B. The centroids are A = (0.23, 0.52) and B = (0.90, 0.63). The query is 0.475 from A and 0.271 from B, so B is the nearest centroid.

- With nprobe = 1, the search scans cell B only: vectors 2, 3 and 4. The best two in that set are 4 (distance 0.269) and 2 (distance 0.403). Vector 7 sits in cell A and is never compared. Recall@2 is 1 out of 2, so it is 0.5. The search touched 3 vectors instead of 8.
- With nprobe = 2, both cells are scanned, which is every vector here. The top-2 is {7, 4} and recall@2 is 1.0. On this tiny example, two probes is no saving at all, but on a real index the same choice visits a small fraction of the data.

The lesson is that the miss came from a boundary. The true nearest vector sat in the cell the query did not visit. Raising nprobe is the usual fix, and tuning it is a measurement exercise: pick a target recall, then choose the smallest nprobe that reaches it on sample queries.

## Try it in Python

This reproduces both searches and prints the recall values above.

```python
import numpy as np

# Eight toy vectors in 2-d. Real embeddings have hundreds of dimensions.
V = np.array([
    [0.10, 0.20], [0.20, 0.10], [0.90, 0.80], [1.00, 0.90],
    [0.80, 0.20], [0.20, 0.90], [0.10, 0.80], [0.55, 0.60],
])
q = np.array([0.70, 0.45])
k = 2

# Exact search: measure the distance to every vector.
dist = np.linalg.norm(V - q, axis=1)
exact = np.argsort(dist)[:k]
print("exact top-2:", exact.tolist(), "distances:", [round(float(dist[i]), 3) for i in exact])

# A tiny IVF index with two cells. Cell membership is set by hand here;
# a real system would run k-means to choose the cells.
cells = {"A": [0, 1, 5, 6, 7], "B": [2, 3, 4]}
centroids = {c: V[idx].mean(axis=0) for c, idx in cells.items()}
for c in cells:
    print("centroid", c, centroids[c].round(3).tolist(),
          "distance to query", round(float(np.linalg.norm(centroids[c] - q)), 3))

def ivf_search(nprobe):
    # Rank the cells by distance from the query to their centroids.
    ranked = sorted(cells, key=lambda c: np.linalg.norm(centroids[c] - q))
    searched = [i for c in ranked[:nprobe] for i in cells[c]]
    best = sorted(searched, key=lambda i: dist[i])[:k]
    recall = len(set(best) & set(exact.tolist())) / k
    return sorted(searched), best, recall

for nprobe in (1, 2):
    searched, best, recall = ivf_search(nprobe)
    print("nprobe", nprobe, "searched", searched, "top-2", best,
          "recall@2", round(recall, 3))
```

Expected output:

```text
exact top-2: [7, 4] distances: [0.212, 0.269]
centroid A [0.23, 0.52] distance to query 0.475
centroid B [0.9, 0.633] distance to query 0.271
nprobe 1 searched [2, 3, 4] top-2 [4, 2] recall@2 0.5
nprobe 2 searched [0, 1, 2, 3, 4, 5, 6, 7] top-2 [7, 4] recall@2 1.0
```

## Where this shows up in LLMs

Retrieval systems for chat assistants and document search store embeddings in an ANN index so that a question can be matched against a large corpus in milliseconds. Many vector databases expose the same knobs as the example: a number of cells or graph links to build, and a search-time setting that trades speed against recall. Model quality sets the ceiling on what retrieval can find, and the index sets how much of that ceiling you keep.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the cost of exact nearest-neighbour search for one query over N vectors of d dimensions?",
      "options": [
        "About N + d operations, because the index is sorted",
        "About N times d operations, because every vector is compared",
        "About log N times d operations, because of the graph",
        "Constant, because the cells are precomputed"
      ],
      "answer": 1,
      "explain": "Exact search computes a distance to every stored vector, and each distance uses d numbers. IVF and HNSW exist to avoid that full scan. The log N option describes graph search, not exact search."
    },
    {
      "q": "In the worked example, nprobe = 1 gives recall@2 of 0.5. Why is the true neighbour 7 missed?",
      "options": [
        "Vector 7 has a distance above 1.0 from the query",
        "The centroid of cell B is the exact answer",
        "Vector 7 lies in cell A, and the query only searched cell B",
        "The distances were rounded to three decimals"
      ],
      "answer": 2,
      "explain": "IVF only compares vectors in the probed cells. Vector 7 is in cell A, which the query never searched, so it cannot be returned. Rounding and distance size do not explain the miss."
    },
    {
      "q": "Which change most directly raises recall in an IVF index?",
      "options": [
        "Increasing nprobe so more cells are searched",
        "Lowering k from 2 to 1",
        "Replacing the Euclidean distance with a sorted list",
        "Storing fewer vectors in the index"
      ],
      "answer": 0,
      "explain": "Searching more cells reaches more candidates, which raises the chance of finding each true neighbour. Lowering k does not add candidates, and storing fewer vectors removes the very data you need."
    },
    {
      "q": "What does product quantisation mainly reduce?",
      "options": [
        "The number of queries a user can send",
        "The need for a query embedding model",
        "The dimension of the query text",
        "The memory needed to store each vector"
      ],
      "answer": 3,
      "explain": "PQ replaces pieces of each vector with short codebook indices, so the index takes far less memory. Its distances are estimates, which is why it is often paired with a re-ranking step."
    }
  ]
}
```
