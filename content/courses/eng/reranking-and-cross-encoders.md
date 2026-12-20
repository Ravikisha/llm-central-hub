---
title: "Reranking and cross-encoders"
summary: "A cheap retriever picks candidates, then a cross-encoder reads each query and document pair together to reorder them. Accuracy rises, and so does cost."
---

A search system may need to look through millions of documents, but a careful model can only afford to read a handful of them. Reranking handles this by splitting the job in two. A fast method picks a shortlist from the whole collection, and a slow, accurate method puts that shortlist in order.

Drag left and right in the sketch below to change how many candidates the first stage passes on. Watch which relevant documents, marked with the orange dots, make it through the cut.

```p5
// @title Two stages: a cheap cut, then a careful reorder
// @height 300
// @caption Drag left and right to change how many candidates the first stage keeps.
function sketch(p, size) {
  var K = 2;
  var docs = [
    { id: "A", bi: 0.81, rel: false },
    { id: "B", bi: 0.78, rel: true },
    { id: "C", bi: 0.74, rel: false },
    { id: "D", bi: 0.70, rel: false },
    { id: "E", bi: 0.52, rel: true }
  ];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    K = p.constrain(Math.round(p.map(p.mouseX, 0, p.width, 1, 5)), 1, 5);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var found = 0;
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Stage 1, the cheap retriever, passes on the top " + K + " of 5", 16, 14);
    for (var i = 0; i < docs.length; i++) {
      var d = docs[i];
      var y = 44 + i * 44;
      var kept = i < K;
      if (kept && d.rel) { found++; }
      p.noStroke();
      if (kept) { p.fill(36, 70, 216, 30); } else { p.fill(20, 24, 31, 8); }
      p.rect(16, y, p.width - 32, 34, 6);
      p.fill(kept ? 20 : 110, kept ? 24 : 118, kept ? 31 : 129);
      p.textAlign(p.LEFT, p.CENTER);
      p.text("Doc " + d.id + "   bi-encoder score " + d.bi.toFixed(2), 30, y + 17);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(kept ? "passed on" : "dropped", p.width - 60, y + 17);
      if (d.rel) {
        p.fill(255, 79, 31);
        p.circle(p.width - 40, y + 17, 12);
      }
    }
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Relevant documents passed on: " + found + " of 2", 16, p.height - 26);
  };
}
```

## The idea

Two-stage retrieval has a first stage and a second stage. The first stage is the retriever. It is cheap enough to run over every document, and it usually relies on an index built ahead of time. Its job is recall: do not lose the good documents. The second stage is the reranker. It only looks at the top candidates, so it can spend more computation on each one. Its job is precision: put the good documents at the top.

The reranker is usually a cross-encoder, and the retriever is usually a bi-encoder. The difference is when the query meets the document.

A bi-encoder encodes the query and each document separately. Each document becomes a vector once, when the collection is indexed. At query time, the query is encoded once and compared with the stored vectors using a fast operation such as cosine similarity. This is why bi-encoders suit the first stage. Adding a million documents adds a million stored vectors, but no model has to run over them when a query arrives.

A cross-encoder takes the query and the document together as one input and outputs a single relevance score. Every query and document pair needs its own pass through the model. Nothing can be stored in advance, because the output depends on both texts at once.

### Why cross-encoders are more accurate

A bi-encoder must squeeze everything about a document into one fixed vector before it knows the query. Details that matter only for one particular question can be lost in that squeeze. A cross-encoder reads the document while it has the query in view, so it can notice that "refunds are issued within 30 days" answers "can I get my money back?" even when the two texts share few words.

### Why cross-encoders are slower

The same design that makes them accurate makes them slow. Ranking a million documents with a cross-encoder would mean a million model passes for one query, which is far too slow for a live request. The cross-encoder therefore only sees a shortlist, and the bi-encoder decides which documents make the shortlist.

### Choosing the candidate count

The candidate count, written $K$, is how many documents the first stage passes on. It sets a ceiling on the whole system. If the relevant document is not among the top $K$, no reranker can recover it. Raising $K$ improves recall at the candidate stage, but the reranker's cost grows in a straight line with $K$, because it scores $K$ pairs per query.

Teams usually measure recall at several values of $K$ on a set of queries with known relevant documents. They then choose the smallest $K$ that reaches their recall target within their latency budget. The right value depends on the data and the budget, so measure it rather than copying a default.

## The formula

Write the query as $q$ and a document as $d$. A bi-encoder scores a pair by comparing two separate encodings:

$$
\text{score}_{\text{bi}}(q, d) = \cos\big(E_q(q),\; E_d(d)\big)
$$

Here $E_q$ and $E_d$ are the query encoder and the document encoder, and $\cos$ is cosine similarity. A cross-encoder uses one network $C$ that reads the pair:

$$
\text{score}_{\text{ce}}(q, d) = C(q, d)
$$

The bi-encoder splits into two halves that never meet, so its document half can run in advance. The cross-encoder cannot be split, which is the source of both its accuracy and its cost.

Two measures evaluate the stages. Recall at $k$ is the share of relevant documents that appear in the top $k$. Precision at $k$ is the share of the top $k$ that are relevant:

$$
\text{recall@}k = \frac{|\text{relevant} \cap \text{top } k|}{|\text{relevant}|}, \qquad \text{precision@}k = \frac{|\text{relevant} \cap \text{top } k|}{k}
$$

Use recall at the candidate stage, with $k = K$, to judge the retriever. Use precision at the final stage, with a small $k$, to judge the reranker.

## The worked example

Five documents, A to E, are candidates for the query "how do I get a refund". A person has labelled B and E as relevant. The scores below are illustrative, not taken from a real model.

| Doc | Bi-encoder score | Cross-encoder score | Relevant |
|---|---|---|---|
| A | 0.81 | 0.12 | no |
| B | 0.78 | 0.88 | yes |
| C | 0.74 | 0.20 | no |
| D | 0.70 | 0.35 | no |
| E | 0.52 | 0.91 | yes |

Sort by the bi-encoder score and the order is A, B, C, D, E. The top two are A and B. One of them is relevant, and there are two relevant documents in total, so recall@2 is 1 out of 2, or 0.5. Precision@2 is also 0.5, because one of the two documents shown is relevant.

Sort by the cross-encoder score and the order is E (0.91), B (0.88), D (0.35), C (0.20), A (0.12). The top two are E and B, and both are relevant. Recall@2 rises to 1.0, and precision@2 rises to 1.0.

Look at what changed. Document E is still in the candidate pool, so the candidate stage did not lose it. Its vector sat far from the query vector, so the bi-encoder ranked it last. The cross-encoder read the query and E together and scored it high. Document A ranked first under the bi-encoder, but the cross-encoder scored it low. The candidate recall at $K = 5$ is 1.0, which means reranking had everything it needed. It only had to fix the order.

## Code

The block below computes both rankings and reproduces the numbers above.

```python
bi = {"A": 0.81, "B": 0.78, "C": 0.74, "D": 0.70, "E": 0.52}
ce = {"A": 0.12, "B": 0.88, "C": 0.20, "D": 0.35, "E": 0.91}
relevant = {"B", "E"}

def hits(ranking, k):
    return len([d for d in ranking[:k] if d in relevant])

def recall_at(ranking, k):
    return hits(ranking, k) / len(relevant)

def precision_at(ranking, k):
    return hits(ranking, k) / k

bi_rank = sorted(bi, key=bi.get, reverse=True)
ce_rank = sorted(ce, key=ce.get, reverse=True)

print("bi-encoder order", " ".join(bi_rank))
print("cross-encoder order", " ".join(ce_rank))
print("recall@2 before", round(recall_at(bi_rank, 2), 3))
print("recall@2 after", round(recall_at(ce_rank, 2), 3))
print("precision@2 before", round(precision_at(bi_rank, 2), 3))
print("precision@2 after", round(precision_at(ce_rank, 2), 3))
print("recall@5 candidates", round(recall_at(bi_rank, 5), 3))
```

Expected output: the bi-encoder order is A B C D E, the cross-encoder order is E B D C A, recall@2 is 0.5 before and 1.0 after, precision@2 is 0.5 before and 1.0 after, and recall@5 at the candidate stage is 1.0.

## Where this shows up in LLMs

Retrieval-augmented systems often place a cross-encoder reranker between the retriever and the language model, so the model reads only the best passages and the prompt stays short. LLMs can also serve as relevance judges. A model can be prompted with a query and a passage and asked how well the passage answers it, or it can choose the best passages from a list. This follows detailed rules about what counts as relevant, but it costs far more per pair than a small cross-encoder. Any model used as a judge should be checked against human labels using the same recall and precision measures, because a model can be confidently wrong about relevance.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why can a bi-encoder store document vectors in advance, while a cross-encoder cannot?",
      "options": [
        "Bi-encoders skip the query entirely",
        "A bi-encoder encodes each document alone, so its vector does not depend on the query",
        "Cross-encoders use fewer parameters than bi-encoders",
        "Vectors are always smaller than the text they describe"
      ],
      "answer": 1,
      "explain": "The document encoder never sees the query, so its output can be computed once and stored. A cross-encoder needs the query and the document together, so each pair must be scored at query time. Bi-encoders still use the query, but only through a separate encoding."
    },
    {
      "q": "In the worked example, what is recall@2 for the bi-encoder ranking, and why?",
      "options": [
        "1.0, because the cheap ranking keeps every relevant document",
        "0.0, because neither top document is relevant",
        "0.8, because the two scores average out",
        "0.5, because the top two contain one of the two relevant documents"
      ],
      "answer": 3,
      "explain": "The bi-encoder's top two are A and B. Only B is relevant, out of two relevant documents, so recall is 0.5. The 1.0 in option one belongs to the cross-encoder after reranking, not to the cheap ranking."
    },
    {
      "q": "If the candidate count K rises from 20 to 200, what is the most direct effect?",
      "options": [
        "Recall at the candidate stage stays the same or rises, while reranking cost grows with K",
        "Recall at the candidate stage falls, and reranking cost stays the same",
        "Precision at the final stage is guaranteed to rise",
        "The bi-encoder vectors must be recomputed for every query"
      ],
      "answer": 0,
      "explain": "A larger pool can only add relevant documents, so candidate recall cannot drop. The cross-encoder scores K pairs per query, so its cost grows with K. Final precision is not guaranteed to rise, and the stored vectors do not change with K."
    },
    {
      "q": "A retriever's recall@K is 0.6. Which change can raise final precision@2 but cannot lift recall@K?",
      "options": [
        "Raising K",
        "Replacing the first-stage retriever with a better one",
        "Adding a cross-encoder reranker over the existing candidates",
        "Lowering K"
      ],
      "answer": 2,
      "explain": "A reranker only reorders the candidates it receives, so it can move relevant documents up but cannot add ones the retriever missed. Raising K or replacing the retriever can change which documents are in the pool, so they can raise recall."
    }
  ]
}
```
