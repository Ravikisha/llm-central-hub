---
title: "Lab: retrieval recall at k"
summary: "Move the retrieval cutoff k across ranked results to measure the trade-off between Recall@k and Precision@k."
---

A retrieval-augmented generation (RAG) system feeds the top $k$ retrieved passages into a language model's prompt. If you set $k$ too small, the system misses relevant evidence and the model has to guess. If you set $k$ too large, you fill the context window with irrelevant text and raise latency and token cost.

## Hypothesis

Raising the cutoff $k$ should make mean Recall@$k$ climb monotonically (or stay flat) until every relevant document is included. Over the same sweep, mean Precision@$k$ should generally drop because later ranks tend to hold fewer relevant hits per slot added.

## Interactive experiment

Drag the orange slider at the bottom of the sketch (or drag left and right inside the grid) to move the cutoff $k$ from 1 to 8. Each row shows an illustrative query's top 8 ranked results: filled teal squares are relevant documents and hollow squares are irrelevant. Slots left of the orange cutoff line are sent to the model. Below the grid, watch mean Recall@$k$ (blue) climb while mean Precision@$k$ (teal) trends downward.

```p5
// @title Retrieval Recall@k and Precision@k
// @height 380
// @caption Drag the slider or grid to move the cutoff k from 1 to 8.
function sketch(p, size) {
  var k = 3, dragging = false;
  var labels = ["Q1 (2)", "Q2 (2)", "Q3 (1)", "Q4 (3)"];
  var data = [
    [1, 0, 0, 1, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 1, 0],
    [0, 0, 1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 1, 0, 0, 1]
  ];
  var totals = [2, 2, 1, 3];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function metricsAt(cut) {
    var sumR = 0, sumP = 0, hits = 0;
    for (var q = 0; q < data.length; q++) {
      var h = 0;
      for (var j = 0; j < cut; j++) h += data[q][j];
      hits += h; sumR += h / totals[q]; sumP += h / cut;
    }
    return { r: sumR / data.length, pr: sumP / data.length, hits: hits };
  }
  function updateK() {
    var L = 76, R = p.width - 36;
    k = Math.round(1 + p.constrain((p.mouseX - L) / (R - L), 0, 1) * 7);
  }
  p.mousePressed = function () {
    if (p.mouseY > 40 && p.mouseY < p.height - 10) { dragging = true; updateK(); }
  };
  p.mouseDragged = function () { if (dragging) updateK(); };
  p.mouseReleased = function () { dragging = false; };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 76, R = p.width - 36, gridT = 48, rowH = 26, colW = (R - L) / 8;
    var m = metricsAt(k);
    p.noStroke(); p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("k = " + k + "   Mean Recall@k = " + m.r.toFixed(3) + "   Mean Precision@k = " + m.pr.toFixed(3) + "   Hits = " + m.hits + "/8", L - 20, 14);
    for (var q = 0; q < data.length; q++) {
      var cy = gridT + q * rowH + rowH / 2;
      p.noStroke(); p.fill(110, 118, 129); p.textAlign(p.RIGHT, p.CENTER);
      p.text(labels[q], L - 10, cy);
      for (var c = 0; c < 8; c++) {
        var cx = L + c * colW + colW / 2, inside = c < k;
        if (data[q][c] === 1) {
          p.noStroke(); p.fill(inside ? p.color(14, 140, 122) : p.color(110, 118, 129));
          p.rect(cx - 10, cy - 8, 20, 16, 3);
        } else {
          p.stroke(inside ? p.color(20, 24, 31) : p.color(20, 24, 31, 30));
          p.strokeWeight(1); p.noFill(); p.rect(cx - 10, cy - 8, 20, 16, 3);
        }
      }
    }
    var cutX = L + k * colW;
    p.stroke(255, 79, 31); p.strokeWeight(2.5); p.line(cutX, gridT - 2, cutX, gridT + 4 * rowH + 2);
    var pT = 186, pB = p.height - 84;
    function PX(rank) { return L + ((rank - 1) / 7) * (R - L); }
    function PY(v) { return pB - v * (pB - pT); }
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    for (var g = 0; g <= 1.01; g += 0.5) {
      p.line(L, PY(g), R, PY(g));
      p.noStroke(); p.fill(110, 118, 129); p.textAlign(p.RIGHT, p.CENTER);
      p.text(g.toFixed(1), L - 10, PY(g));
      p.stroke(20, 24, 31, 30);
    }
    p.noFill(); p.strokeWeight(2.5);
    p.stroke(36, 70, 216); p.beginShape();
    for (var i = 1; i <= 8; i++) p.vertex(PX(i), PY(metricsAt(i).r));
    p.endShape();
    p.stroke(14, 140, 122); p.beginShape();
    for (i = 1; i <= 8; i++) p.vertex(PX(i), PY(metricsAt(i).pr));
    p.endShape();
    p.noStroke(); p.fill(255, 79, 31);
    p.circle(PX(k), PY(m.r), 9); p.circle(PX(k), PY(m.pr), 9);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(36, 70, 216); p.text("Recall@k", L + 6, pT - 18);
    p.fill(14, 140, 122); p.text("Precision@k", L + 78, pT - 18);
    var sy = p.height - 40, sx = PX(k);
    p.stroke(20, 24, 31, 30); p.strokeWeight(4); p.line(L, sy, R, sy);
    p.stroke(14, 140, 122); p.line(L, sy, sx, sy);
    p.noStroke(); p.fill(255, 79, 31); p.circle(sx, sy, 16);
    p.fill(110, 118, 129); p.textAlign(p.LEFT, p.TOP); p.text("k = 1", L, sy + 14);
    p.textAlign(p.RIGHT, p.TOP); p.text("k = 8", R, sy + 14);
  };
}
```

## The formula

For a query $q$ with $R_q$ total relevant documents in the corpus, let $h_q(k)$ be how many relevant documents appear in the top $k$ retrieved results:

$$
\text{Recall}_q@k = \frac{h_q(k)}{R_q}, \qquad \text{Precision}_q@k = \frac{h_q(k)}{k}, \qquad \text{MRR} = \frac{1}{|Q|}\sum_{q \in Q}\frac{1}{\text{rank}_q}
$$

Here $|Q|$ is the number of evaluated queries and $\text{rank}_q$ is the 1-based position of the first relevant document for query $q$. Macro-averaging computes Recall@$k$ and Precision@$k$ per query first, then averages across queries so a query with many relevant documents does not drown out a query with only one.

## Worked example

Consider four illustrative queries whose relevant documents (`1`) and irrelevant documents (`0`) appear across their top 8 retrieved slots:

- **Q1** ($R_1 = 2$): hits at ranks 1 and 4.
- **Q2** ($R_2 = 2$): hits at ranks 2 and 7.
- **Q3** ($R_3 = 1$): hit at rank 3.
- **Q4** ($R_4 = 3$): hits at ranks 1, 5, and 8.

Compute **Recall@3** and **Precision@3** step by step:

- Q1 has 1 hit in top 3: Recall = $1/2 = 0.500$, Precision = $1/3 = 0.333$.
- Q2 has 1 hit in top 3: Recall = $1/2 = 0.500$, Precision = $1/3 = 0.333$.
- Q3 has 1 hit in top 3: Recall = $1/1 = 1.000$, Precision = $1/3 = 0.333$.
- Q4 has 1 hit in top 3: Recall = $1/3 = 0.333$, Precision = $1/3 = 0.333$.

Averaging across the four queries gives mean **Recall@3 = 0.583** and mean **Precision@3 = 0.333**, with 4 of 8 total relevant documents found.

At $k = 5$, Q1 reaches $1.000$, Q2 stays at $0.500$, Q3 stays at $1.000$, and Q4 climbs to $0.667$. Mean **Recall@5 = 0.792**, while mean **Precision@5 drops to 0.300**. Across the full lists, the first hits occur at ranks 1, 2, 3, and 1, giving mean reciprocal rank **MRR** $= (1 + 0.5 + 0.333 + 1) / 4 = 0.708$.

## Run the experiment in Python

This script reproduces the per-cutoff metrics and MRR for all four illustrative queries.

```python
import numpy as np

queries = {
    "Q1": [1, 0, 0, 1, 0, 0, 0, 0],
    "Q2": [0, 1, 0, 0, 0, 0, 1, 0],
    "Q3": [0, 0, 1, 0, 0, 0, 0, 0],
    "Q4": [1, 0, 0, 0, 1, 0, 0, 1],
}

totals = {q: sum(rels) for q, rels in queries.items()}
print("relevant per query:", totals, "total:", sum(totals.values()))

rr = []
for q, rels in queries.items():
    first_rank = rels.index(1) + 1
    rr.append(1.0 / first_rank)
    print(f"{q}: first relevant at rank {first_rank}, RR = {1/first_rank:.3f}")
print("MRR:", round(float(np.mean(rr)), 3))

print("\nPer-cutoff metrics:")
for k in range(1, 9):
    recalls = []
    precisions = []
    hits = 0
    for q, rels in queries.items():
        h = sum(rels[:k])
        hits += h
        recalls.append(h / totals[q])
        precisions.append(h / k)
    print(
        f"k={k}: hits={hits}/8  "
        f"per_q_recall={[round(r, 3) for r in recalls]}  "
        f"mean_Recall={np.mean(recalls):.3f}  "
        f"mean_Precision={np.mean(precisions):.3f}"
    )
```

## Results table to fill in

Drag the slider to $k = 2$, $k = 4$, and $k = 7$ to fill the missing rows, then confirm against Python.

| Cutoff $k$ | Hits found | Mean Recall@$k$ | Mean Precision@$k$ | Matches hypothesis? |
|---|---|---|---|---|
| 1 | 2/8 | 0.208 | 0.500 | Yes |
| 2 | Fill from sketch | Fill from sketch | Fill from sketch | Fill in |
| 3 | 4/8 | 0.583 | 0.333 | Yes |
| 4 | Fill from sketch | Fill from sketch | Fill from sketch | Fill in |
| 5 | 6/8 | 0.792 | 0.300 | Yes |
| 7 | Fill from sketch | Fill from sketch | Fill from sketch | Fill in |
| 8 | 8/8 | 1.000 | 0.250 | Yes |

## What to observe and common mistakes

Look closely at the jump from $k = 5$ to $k = 6$. Zero new relevant documents appear at rank 6 across all four queries, so Recall@6 stays flat at $0.792$ while Precision@6 falls from $0.300$ to $0.250$. That flat recall shelf shows the cost of extra noise slots.

Notice also the difference between macro-averaged recall and micro-averaged hit fraction. At $k = 3$, 4 out of 8 total relevant documents are found ($4/8 = 0.500$), yet mean Recall@3 is $0.583$ because Q3 only needed 1 hit to reach $1.000$. A common mistake is evaluating Recall@$k$ only against the documents returned by the retriever instead of all relevant documents in the corpus, which artificially inflates scores. Another trap is assuming a high MRR guarantees high Recall@5: if a query has three relevant documents at ranks 1, 9, and 12, its reciprocal rank is a perfect $1.000$ while Recall@5 is only $0.333$.

## Where this shows up in LLMs

Production RAG pipelines tune $k$ in two stages. First-stage retrieval (dense, BM25, or hybrid) typically uses a larger $k$ to prioritize high Recall@$k$, ensuring the right evidence enters the candidate pool. A cross-encoder reranker then scores those candidates and trims the list down to a smaller final $k$ for the prompt, keeping Precision@$k$ high while staying within context budgets.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why is mean Recall@3 equal to 0.583 even though only 4 of the 8 total relevant documents are retrieved?",
      "options": [
        "Macro-averaging computes each query's recall separately first, and Q3 hits 1.000 with just 1 document",
        "Precision and recall are averaged together",
        "Rank 3 counts twice in the formula",
        "Q4 is dropped from the average"
      ],
      "answer": 0,
      "explain": "Per-query recalls at k = 3 are 0.500, 0.500, 1.000, and 0.333. Their average is 2.333 / 4 = 0.583, higher than the pooled hit fraction 4 / 8 = 0.500."
    },
    {
      "q": "What is the value of mean Precision@5 in the worked example?",
      "options": ["0.792", "0.250", "0.300", "0.583"],
      "answer": 2,
      "explain": "At k = 5, hits per query are 2, 1, 1, and 2 (6 hits across 20 total retrieved slots). Thus mean Precision@5 = 6 / 20 = 0.300."
    },
    {
      "q": "Can increasing k from 5 to 6 ever lower Recall@k for a fixed ranked list?",
      "options": [
        "Yes, whenever rank 6 is irrelevant",
        "Yes, whenever Precision@6 drops",
        "Only if MRR is below 0.5",
        "No, adding another slot can keep or increase the number of hits found"
      ],
      "answer": 3,
      "explain": "Recall@k divides cumulative hits by a fixed denominator R_q. Adding a slot cannot remove an earlier hit, so Recall@k either rises or stays flat."
    },
    {
      "q": "In a two-stage RAG pipeline, what metric does the first-stage retriever usually prioritize before reranking?",
      "options": [
        "Exact match at rank 1 only",
        "High Recall@k so relevant passages enter the candidate pool",
        "Lowest possible k regardless of misses",
        "Precision@100 above 0.9"
      ],
      "answer": 1,
      "explain": "A reranker cannot recover evidence that the first stage missed. First-stage retrieval therefore aims for high Recall@k, and reranking raises precision in the final prompt."
    }
  ]
}
```
