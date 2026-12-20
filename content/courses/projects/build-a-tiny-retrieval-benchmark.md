---
title: "Project: build a tiny retrieval benchmark"
summary: "Evaluate ranked retrieval lists over a small labelled dataset with Recall@k, precision, MRR and hit rate, verified by hand-checked assertions."
---

A retrieval-augmented system only answers well when its retriever pulls up the right documents. Changing a chunk size, swap-testing an embedding model, or tuning hybrid search all feel like guesswork until you score them on a fixed labelled set. This project builds that measurement harness in plain Python and verifies every number against a hand-calculated table.

## What you will build

A lightweight retrieval benchmark with zero external dependencies. It takes a dictionary mapping query IDs to sets of relevant document IDs, plus a dictionary mapping each query ID to a ranked list of retrieved document IDs. From those two inputs, the module computes four standard metrics: Recall@k, Hit@k, Precision@k, and Mean Reciprocal Rank (MRR). It also deduplicates rankings so a buggy retriever cannot pad scores with repeated IDs, and validates inputs against empty relevance sets.

In production LLM pipelines, this exact harness sits behind offline regression tests for RAG. Before shipping a new prompt, chunker, or vector index, teams run a golden query set through the benchmark and check whether the retriever still brings the needed evidence into the top few slots that fit inside the model's context window.

## The design

The benchmark compares each query's predicted ranking against its ground-truth relevance set, computes per-query scores, and averages them equally across all queries.

```mermaid
flowchart LR
    Q["labelled queries (relevant sets)"] --> E["evaluate retriever"]
    R["ranked lists (per query)"] --> D["deduplicate in rank order"]
    D --> E
    E --> K["slice top k"]
    K --> M1["Recall@k"]
    K --> M2["Hit@k"]
    K --> M3["Precision@k"]
    D --> M4["MRR (first relevant rank)"]
```

Separating deduplication from slicing keeps the scoring honest. If a retriever returns `[d1, d1, d1]` when `d1` is relevant, counting duplicates would falsely award three hits in the top three slots. Keeping only the first occurrence of each document ID prevents that game.

## Step by step

1. **Validate inputs.** For every query ID in the ground-truth dictionary, verify its relevant set $R_q$ is non-empty. A query with zero relevant documents makes Recall@k undefined, so raise a `ValueError` instead of dividing by zero.
2. **Deduplicate rankings.** Walk each retrieved list in rank order and keep each document ID the first time it appears.
3. **Compute Recall@k.** For the deduplicated top-$k$ list $T_{q,k}$, divide the count of relevant documents found by the total number of relevant documents for that query:
   $$\text{Recall@}k(q) = \frac{|T_{q,k} \cap R_q|}{|R_q|}$$
4. **Compute Hit@k.** Record 1 if at least one relevant document appears in $T_{q,k}$, and 0 otherwise.
5. **Compute Precision@k.** Divide the count of relevant documents in $T_{q,k}$ by $k$:
   $$\text{Precision@}k(q) = \frac{|T_{q,k} \cap R_q|}{k}$$
   Here $k$ is the cutoff length chosen for evaluation, so retrieving fewer than $k$ unique items still divides by $k$.
6. **Compute Mean Reciprocal Rank (MRR).** For each query, find the 1-based position $r_q$ of the first relevant document in the full deduplicated ranking and take $1 / r_q$ (or 0 if none appears). Average across all $|Q|$ queries:
   $$\text{MRR} = \frac{1}{|Q|}\sum_{q \in Q} \frac{1}{r_q}$$
7. **Aggregate and test invariants.** Average Recall@k, Hit@k, and Precision@k over all queries. Assert bounds between 0 and 1, monotonicity as $k$ grows, and that Hit@k is never smaller than Recall@k.

## The worked example

Take four illustrative queries over a small pool of six documents (`d1` through `d6`). Each query has a labelled relevant set and a retriever's ranked top-5 output:

| Query | Relevant set $R_q$ | Retrieved ranking (top 5) |
| --- | --- | --- |
| q1 | {d1, d4} | [d1, d2, d3, d4, d5] |
| q2 | {d2} | [d5, d2, d1, d3, d6] |
| q3 | {d3, d6} | [d1, d4, d5, d3, d2] |
| q4 | {d5} | [d5, d1, d2, d3, d4] |

Evaluate at cutoff $k = 3$:

| Query | Top 3 hits | Recall@3 | Hit@3 | Precision@3 | First relevant rank | Reciprocal rank |
| --- | --- | --- | --- | --- | --- | --- |
| q1 | {d1} (1 of 2) | 0.5 | 1 | 1/3 | 1 | 1.0 |
| q2 | {d2} (1 of 1) | 1.0 | 1 | 1/3 | 2 | 0.5 |
| q3 | none (0 of 2) | 0.0 | 0 | 0.0 | 4 | 0.25 |
| q4 | {d5} (1 of 1) | 1.0 | 1 | 1/3 | 1 | 1.0 |

Averaging each column across the four queries gives exact terminating decimals:

- Mean Recall@3 = $(0.5 + 1.0 + 0.0 + 1.0) / 4 = 2.5 / 4 = 0.625$
- Hit@3 = $(1 + 1 + 0 + 1) / 4 = 3 / 4 = 0.75$
- Mean Precision@3 = $(1/3 + 1/3 + 0 + 1/3) / 4 = 1 / 4 = 0.25$
- MRR = $(1.0 + 0.5 + 0.25 + 1.0) / 4 = 2.75 / 4 = 0.6875$

Changing the cutoff shows the expected trade-off. At $k = 1$, only q1 finds one of its two relevant documents and q4 finds its one, giving mean Recall@1 = $(0.5 + 0 + 0 + 1.0) / 4 = 0.375$, Hit@1 = $0.5$, and mean Precision@1 = $0.5$. At $k = 5$, q1 finds both relevant documents while q3 still misses `d6`, giving mean Recall@5 = $(1.0 + 1.0 + 0.5 + 1.0) / 4 = 0.875$, Hit@5 = $1.0$, and mean Precision@5 = $0.25$. Notice that Recall@k climbs as $k$ widens (0.375 to 0.625 to 0.875), whereas Precision@k drops from 0.5 to 0.25 because extra slots pull in more irrelevant documents.

## The code

Run the block below. It evaluates the illustrative table at $k = 1$, $k = 3$, and $k = 5$, prints the exact averages, compares against a duplicate-gaming input and a second retriever, and checks every invariant with assertions.

```python
def deduplicate(ranked):
    seen = set()
    out = []
    for doc_id in ranked:
        if doc_id not in seen:
            seen.add(doc_id)
            out.append(doc_id)
    return out

def evaluate(qrels, results, k):
    if k <= 0:
        raise ValueError("k must be positive")
    if not qrels:
        raise ValueError("qrels must not be empty")

    recalls, hits, precisions, rrs = [], [], [], []
    for qid, relevant in qrels.items():
        if not relevant:
            raise ValueError(f"query {qid} has no relevant documents")
        ranked = deduplicate(results.get(qid, []))
        top_k = ranked[:k]
        found = sum(1 for doc_id in top_k if doc_id in relevant)

        recalls.append(found / len(relevant))
        hits.append(1.0 if found > 0 else 0.0)
        precisions.append(found / k)

        rr = 0.0
        for rank, doc_id in enumerate(ranked, start=1):
            if doc_id in relevant:
                rr = 1.0 / rank
                break
        rrs.append(rr)

    n = len(qrels)
    return {
        "k": k,
        "recall": sum(recalls) / n,
        "hit": sum(hits) / n,
        "precision": sum(precisions) / n,
        "mrr": sum(rrs) / n,
    }

qrels = {
    "q1": {"d1", "d4"},
    "q2": {"d2"},
    "q3": {"d3", "d6"},
    "q4": {"d5"},
}
retriever_a = {
    "q1": ["d1", "d2", "d3", "d4", "d5"],
    "q2": ["d5", "d2", "d1", "d3", "d6"],
    "q3": ["d1", "d4", "d5", "d3", "d2"],
    "q4": ["d5", "d1", "d2", "d3", "d4"],
}

scores = {}
for k in (1, 3, 5):
    m = evaluate(qrels, retriever_a, k)
    scores[k] = m
    print(
        f"k={k}: recall={round(m['recall'], 3)} "
        f"hit={round(m['hit'], 3)} "
        f"precision={round(m['precision'], 3)} "
        f"mrr={round(m['mrr'], 4)}"
    )

# Duplicate-gaming check: repeating d1 must count only once
dup_results = {"q1": ["d1", "d1", "d1"]}
dup_scores = evaluate({"q1": {"d1", "d4"}}, dup_results, k=3)
print("dup test recall:", round(dup_scores["recall"], 3), "precision:", round(dup_scores["precision"], 3))

# Tests
assert scores[3]["recall"] == 0.625
assert scores[3]["hit"] == 0.75
assert abs(scores[3]["precision"] - 0.25) < 1e-12
assert scores[3]["mrr"] == 0.6875

assert scores[1]["recall"] == 0.375
assert scores[1]["hit"] == 0.5
assert scores[1]["precision"] == 0.5

assert scores[5]["recall"] == 0.875
assert scores[5]["hit"] == 1.0
assert abs(scores[5]["precision"] - 0.25) < 1e-12

for m in scores.values():
    assert 0.0 <= m["recall"] <= 1.0
    assert 0.0 <= m["hit"] <= 1.0
    assert 0.0 <= m["precision"] <= 1.0
    assert 0.0 <= m["mrr"] <= 1.0
    assert m["hit"] >= m["recall"]

assert scores[1]["recall"] <= scores[3]["recall"] <= scores[5]["recall"]
assert scores[1]["hit"] <= scores[3]["hit"] <= scores[5]["hit"]
assert dup_scores["recall"] == 0.5
assert abs(dup_scores["precision"] - 1 / 3) < 1e-12

# Error handling tests
try:
    evaluate({"q_empty": set()}, {"q_empty": ["d1"]}, k=1)
    assert False, "expected ValueError for empty relevant set"
except ValueError:
    pass

try:
    evaluate(qrels, retriever_a, k=0)
    assert False, "expected ValueError for k=0"
except ValueError:
    pass

print("all tests passed")
```

Notice how `evaluate` does not depend on any specific retrieval algorithm. You can pass outputs from BM25, dense vector search, hybrid fusion, or a reranker into the exact same function and compare them side by side.

## Extend it

1. Add normalised discounted cumulative gain (NDCG@k) so graded relevance labels like 0, 1, and 2 reward stronger matches near the top.
2. Add a `compare_retrievers` helper that prints per-query wins and losses between two ranked result dictionaries so you can inspect regressions directly.
3. Load queries and judgements from a JSONL file and report both macro-averaged Recall@k and a failure list of queries where Hit@k equals zero.

## Where this shows up in LLMs

Before tuning a RAG generator, teams evaluate retrieval separately with ranking metrics such as recall at $k$ and MRR so missing context is not blamed on the language model. Even a small labeled benchmark catches regressions when chunking, embeddings, or hybrid weights change.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example at k = 3, what is the mean Recall@3 across the four queries?",
      "options": [
        "0.25",
        "0.5",
        "0.625",
        "0.75"
      ],
      "answer": 2,
      "explain": "The per-query recalls are 0.5, 1.0, 0.0, and 1.0, which average to 2.5 / 4 = 0.625. Hit@3 is 0.75 and Precision@3 is 0.25."
    },
    {
      "q": "Why does the benchmark deduplicate each ranked list before slicing the top k?",
      "options": [
        "To stop a retriever from inflating recall and precision by repeating one relevant document ID",
        "To sort document IDs alphabetically",
        "To remove queries that have no relevant documents",
        "To make MRR depend on k"
      ],
      "answer": 0,
      "explain": "Without deduplication, returning [d1, d1, d1] for a relevant d1 would count as three hits. Deduplicating keeps only the first appearance of each document in rank order."
    },
    {
      "q": "For a query whose relevant set has two documents, which relationship always holds between Hit@k and Recall@k?",
      "options": [
        "Recall@k is always larger than Hit@k",
        "Hit@k is always greater than or equal to Recall@k",
        "Hit@k always equals Precision@k",
        "They are unrelated and can flip in either order"
      ],
      "answer": 1,
      "explain": "If zero relevant documents appear in the top k, both Hit@k and Recall@k are 0. If at least one appears, Hit@k jumps to 1 while Recall@k is at most 1."
    },
    {
      "q": "In the worked example, why does q3 contribute 0.25 to MRR even though its Hit@3 is 0?",
      "options": [
        "MRR awards 0.25 as a minimum baseline for every query",
        "MRR ignores q3 and divides by 3 instead of 4",
        "MRR uses Precision@1 instead of rank",
        "MRR inspects the full ranking, and q3's first relevant document d3 sits at rank 4"
      ],
      "answer": 3,
      "explain": "Because d3 appears at 1-based rank 4 in the full deduplicated list, its reciprocal rank is 1 / 4 = 0.25. Hit@3 only checks the top three positions."
    }
  ]
}
```
