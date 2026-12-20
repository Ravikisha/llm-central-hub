---
title: "Capstone: retrieval assistant"
summary: "Build a hybrid retrieval assistant with chunking, reciprocal rank fusion, grounded citations, and automated recall assertions."
---

Answering questions over private technical documents breaks down when a model guesses from memory or misses exact identifiers. In this capstone, you build a complete retrieval-augmented assistant from ingestion to grounded response evaluation. The goal is not a flashy chat interface, but a measurable pipeline whose citation accuracy and retrieval recall you can prove on a test set.

## System overview

Trace the full pipeline before writing code. Raw documents are split into overlapping chunks and indexed twice: once with a keyword index and once with dense vectors. At query time, both retrievers return candidate lists, reciprocal rank fusion combines their rankings, and the generator answers using only the top passages with inline source identifiers.

```mermaid
flowchart LR
    D["Source docs"] --> C["Chunker (size + overlap)"]
    C --> BM["Keyword index (BM25)"]
    C --> VE["Dense index (vectors)"]
    Q["User question"] --> BM
    Q --> VE
    BM --> RRF["Rank fusion (RRF)"]
    VE --> RRF
    RRF --> K["Top-k passages"]
    K --> G["Generator + citations"]
    G --> E["Eval suite (Recall@k, MRR)"]
```

## Project scope

You will deliver a command-line or notebook-runnable retrieval assistant over a small, clean corpus of 20 to 50 technical notes (such as API guides, release notes, or course summaries you own or write yourself). The assistant must run end to end on a single command, return both the answer and the exact passage IDs used, and report automated metrics over at least 20 hand-labeled question-passage pairs.

Keep the first version modest. A single-turn pipeline that cleanly logs retrieved chunks, fusion scores, and missing-answer abstentions is far stronger than a fragile multi-step agent with no metrics.

Out of scope for this capstone: training custom embedding models, distributed vector databases, and complex front-end styling. Use an in-memory index and local or simple keyword/vector baselines first so every failure mode stays easy to inspect.

## Milestones

Work through four sequential stages. Do not jump to prompt tuning until the retrieval stage passes its own checks.

1. **Corpus and chunking.** Collect or author 20 to 50 short documents, assign stable document and chunk IDs, and implement a configurable chunker (for example, 150 words with 30 words of overlap). Write tests confirming no empty chunks and no lost tail sentences.
2. **Hybrid retrieval.** Build both a keyword ranker (BM25) and a dense or TF-IDF cosine ranker over the same chunk store. Combine them with reciprocal rank fusion and inspect cases where the two retrievers disagree.
3. **Grounded generation and abstention.** Format the top-$k$ chunks into a prompt that requires inline citations like `[D2]` and instructs the model to abstain when the passages lack the answer. Add a simple check verifying every cited ID actually appeared in the retrieved context.
4. **Evaluation and ablation.** Author at least 20 test questions covering exact keyword lookups, paraphrases, and at least 3 unanswerable questions. Run an ablation comparing keyword-only, dense-only, and hybrid retrieval, recording Recall@$k$, MRR, and abstention accuracy.

## Fusion and retrieval metrics

Reciprocal rank fusion merges rankings without calibrating raw score scales:

$$
\text{RRF}(d) = \sum_{r} \frac{1}{k + \text{rank}_r(d)}, \qquad \text{Recall}@K = \frac{|G \cap T_K|}{|G|}
$$

Here $r$ runs over the retriever lists, $\text{rank}_r(d)$ is the 1-based position of document $d$ in ranking $r$, $k$ is a smoothing constant (commonly $60$), $G$ is the set of gold relevant documents, and $T_K$ is the set of top-$K$ retrieved documents. Mean reciprocal rank (MRR) averages $1 / \text{rank}_{\text{first}}$ across queries, where $\text{rank}_{\text{first}}$ is the earliest position of a gold document.

## Worked example

Consider one illustrative query over four passages (`D1`, `D2`, `D3`, `D4`) whose gold relevant set is $G = \{\text{D2}, \text{D4}\}$.

Suppose BM25 returns `["D2", "D1", "D3", "D4"]` and dense search returns `["D4", "D2", "D3", "D1"]`. With $k = 60$:

- `D2` is rank 1 in BM25 and rank 2 in dense: $1/61 + 1/62 = 0.01639 + 0.01613 = 0.0325$.
- `D4` is rank 4 in BM25 and rank 1 in dense: $1/64 + 1/61 = 0.01563 + 0.01639 = 0.0320$.
- `D1` is rank 2 in BM25 and rank 4 in dense: $1/62 + 1/64 = 0.01613 + 0.01563 = 0.0318$.
- `D3` is rank 3 in both lists: $1/63 + 1/63 = 0.0317$.

The fused order is `["D2", "D4", "D1", "D3"]`. At $K = 2$, BM25 alone returns `["D2", "D1"]` for Recall@2 $= 1/2 = 0.500$, whereas the fused list returns `["D2", "D4"]` for Recall@2 $= 2/2 = 1.000$. The first relevant document appears at rank 1, so reciprocal rank is $1.000$.

## Evaluation rubric

Score your finished project against these criteria before calling it complete.

| Criterion | Meets expectations | Strong submission |
|---|---|---|
| Chunking and indexing | Deterministic chunk IDs, zero empty chunks, repeatable rebuild | Sweep of two chunk sizes with measured impact on Recall@$k$ |
| Hybrid retrieval | Keyword and dense lists fused cleanly via RRF | Error table explaining 5 disagreements between retrievers |
| Citation grounding | Every emitted citation ID matches a retrieved chunk | Automated verifier catches invented citations and unanswerable prompts |
| Evaluation report | Recall@$k$ and MRR reported on 20+ queries across 3 methods | Clear failure taxonomy separating chunking, retrieval, and generation errors |

## What to hand in

Package a single repository folder containing:

- Your source code and a short README explaining how to run indexing, querying, and evaluation.
- The corpus and labeled evaluation file (JSON or CSV) with gold document IDs and unanswerable flags.
- A one-page results note summarizing your ablation table, two concrete error examples, and the next change you would test.

## Common pitfalls and stretch goals

Three mistakes show up repeatedly in first retrieval projects. The first is tuning prompts before measuring retrieval: if the right passage never enters the top-$k$ list, no wording tweak can make the answer faithful. The second is splitting documents blindly by character count, which breaks tables, code blocks, and headings mid-sentence and lowers Recall@$k$ on exact lookups. The third is forgetting unanswerable questions in the test set, leaving you blind to whether the assistant confesses ignorance or fabricates confident citations.

Once your core pipeline passes every assertion and logs its ablation table, pick one stretch goal:

- Add a lightweight reranker (for example, scoring question-passage overlap or a small cross-encoder) on top of the fused top candidates and compare MRR before and after reranking.
- Persist chunk IDs and document hashes so re-indexing skips unchanged files and stays reproducible across runs.
- Include an abstention threshold that declines to answer whenever the top retrieved similarity score drops below a calibrated floor.

## Python starter with assertions

This self-contained starter implements reciprocal rank fusion, Recall@$K$, reciprocal rank, and a citation verifier, then checks every number from the worked example with assertions. Extend it by replacing the hand-written rankings with your real BM25 and vector retrievers.

```python
def reciprocal_rank_fusion(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))

def recall_at_k(retrieved, gold, k):
    top_k = set(retrieved[:k])
    return len(top_k & set(gold)) / len(gold)

def reciprocal_rank(retrieved, gold):
    gold_set = set(gold)
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in gold_set:
            return 1.0 / rank
    return 0.0

def valid_citations(cited_ids, retrieved_ids):
    return set(cited_ids).issubset(set(retrieved_ids))

bm25_rank = ["D2", "D1", "D3", "D4"]
dense_rank = ["D4", "D2", "D3", "D1"]
gold = {"D2", "D4"}

fused = reciprocal_rank_fusion([bm25_rank, dense_rank], k=60)
fused_ids = [doc_id for doc_id, _ in fused]

for doc_id, score in fused:
    print(f"{doc_id}: {score:.4f}")

r2_bm25 = recall_at_k(bm25_rank, gold, k=2)
r2_fused = recall_at_k(fused_ids, gold, k=2)
rr_fused = reciprocal_rank(fused_ids, gold)

print(f"BM25 Recall@2: {r2_bm25:.3f}")
print(f"Fused Recall@2: {r2_fused:.3f}")
print(f"Fused RR: {rr_fused:.3f}")

assert fused_ids == ["D2", "D4", "D1", "D3"]
assert round(r2_bm25, 3) == 0.500
assert round(r2_fused, 3) == 1.000
assert round(rr_fused, 3) == 1.000
assert valid_citations(["D2", "D4"], fused_ids[:2]) is True
assert valid_citations(["D2", "D9"], fused_ids[:2]) is False
print("All starter assertions passed.")
```

## Where this shows up in LLMs

Production retrieval-augmented systems rely on the exact loop you build here: separate lexical and semantic candidate generation, rank fusion to blend incompatible score scales, strict citation checking to deter hallucination, and query-level ablation tables so updates are judged by Recall@$k$ rather than intuition.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does this capstone use reciprocal rank fusion instead of adding raw BM25 and cosine similarity scores directly?",
      "options": [
        "Cosine similarity is always negative",
        "BM25 scores and cosine similarities live on incompatible scales, while ranks share a common scale",
        "RRF eliminates the need to chunk documents",
        "BM25 cannot return more than two documents"
      ],
      "answer": 1,
      "explain": "BM25 is unbounded and corpus-dependent, whereas cosine similarity is bounded between -1 and 1. Combining 1 / (k + rank) avoids one retriever dominating by sheer magnitude."
    },
    {
      "q": "In the worked example, what is Recall@2 for BM25 alone when gold = {D2, D4}?",
      "options": ["0.000", "0.250", "0.500", "1.000"],
      "answer": 2,
      "explain": "BM25's top two results are D2 and D1. Only D2 is in the gold set of size 2, so Recall@2 is 1 / 2 = 0.500."
    },
    {
      "q": "Which check directly catches invented source IDs in a generated answer?",
      "options": [
        "Verifying every cited ID is a subset of the retrieved top-k IDs",
        "Increasing the chunk overlap from 20 to 80 words",
        "Raising sampling temperature above 1.2",
        "Sorting the corpus alphabetically"
      ],
      "answer": 0,
      "explain": "A subset check between parsed citations and the retrieved context catches references to nonexistent or unretrieved documents immediately."
    }
  ]
}
```
