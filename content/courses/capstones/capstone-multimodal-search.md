---
title: "Capstone: multimodal search"
summary: "Build a shared-space image-and-text search prototype with metadata filters, cross-modal retrieval, and Recall@K, MRR, and NDCG checks."
---

Keyword search fails on visual content unless someone tags every photo by hand. A multimodal retrieval system maps both images and text queries into one shared vector space, so a plain sentence can retrieve matching images, diagrams, or captions by geometry. In this capstone, you build a local shared-space search engine with metadata filtering and verify ranking quality with standard retrieval metrics.

## Search pipeline

Read the diagram from left to right. Offline indexing encodes catalog items (images or captions) into unit-length vectors stored alongside structured metadata such as media type. At query time, a text query enters the same embedding space, metadata filters remove ineligible items before ranking, cosine similarity scores the remaining candidates, and the evaluation harness checks Recall@K, MRR, and NDCG@K against labeled relevance judgments.

```mermaid
flowchart LR
    I["Catalog items + tags"] --> E1["Shared encoder"]
    E1 --> X["Normalized index"]
    Q["Text query + filter"] --> E2["Shared encoder"]
    E2 --> F["Metadata filter"]
    X --> F
    F --> S["Cosine similarity top-K"]
    S --> M["Eval (Recall@K, MRR, NDCG)"]
```

## Project scope

Build a local Python search prototype over a catalog of at least 30 items spanning at least two media types or metadata tags (for example: `photo`, `diagram`, and `slide`). You may use precomputed embeddings from a dual-encoder model you run locally or start with deterministic synthetic vectors to verify the index and metrics before plugging in an encoder.

Your prototype must:

- Normalize every stored vector and query vector to unit length so dot products equal cosine similarity.
- Support optional metadata filtering (such as `tag="photo"`) before taking the top $K$ results.
- Return ranked IDs, cosine scores, and captions for each query.
- Evaluate at least 10 labeled text queries with Recall@K, MRR, and NDCG@K, comparing unfiltered and filtered runs where appropriate.

Out of scope for this capstone: distributed vector databases, live web scraping, and fine-tuning a vision-language backbone from scratch. Keeping the index in memory with NumPy lets you focus on clean normalization, filtering semantics, and trustworthy retrieval evaluation.

## Milestones

Complete each stage in order and freeze your query relevance labels before tweaking ranking logic.

1. **Catalog and index.** Assemble 30+ catalog records with unique IDs, media-type tags, short captions, and fixed-dimension embeddings. Assert that no vector has zero norm and every vector normalizes to length 1.0.
2. **Search and metadata filters.** Implement cosine similarity search with optional tag filters applied *before* slicing `top_k`. Write a unit test proving that filtering removes an otherwise high-scoring wrong-type item without shrinking the returned result list prematurely.
3. **Evaluation harness.** Label relevant item IDs for at least 10 queries. Implement Recall@K, reciprocal rank (RR), and NDCG@K, then aggregate mean Recall@K, MRR, and mean NDCG@K across all queries.
4. **Error analysis.** Inspect every query where Recall@K or NDCG@K falls below 1.0. Record whether the miss came from ambiguous phrasing, missing tags, or weak separation in the embedding space.

## Metrics and worked example

Let $\hat{\mathbf{q}}$ and $\hat{\mathbf{d}}$ be unit-length query and catalog vectors, and let $R$ be the set of relevant item IDs for a query. Three standard metrics capture complementary aspects of a ranked list:

$$
\cos(\mathbf{q}, \mathbf{d}) = \hat{\mathbf{q}} \cdot \hat{\mathbf{d}}, \qquad \text{Recall@}K = \frac{|T_K \cap R|}{|R|}, \qquad \text{RR} = \frac{1}{\text{rank}_1}
$$

$$
\text{NDCG@}K = \frac{\text{DCG@}K}{\text{IDCG@}K}, \qquad \text{DCG@}K = \sum_{i=1}^{K} \frac{\mathbb{I}[d_i \in R]}{\log_2(i + 1)}
$$

Here $T_K$ is the set of the top $K$ returned IDs, $\text{rank}_1$ is the 1-based position of the first relevant result, $\mathbb{I}[d_i \in R]$ equals 1 if the item at rank $i$ is relevant and 0 otherwise, and $\text{IDCG@}K$ is the best possible DCG@K when all relevant items sit at the top. MRR averages RR across all queries.

Consider an illustrative 6-item catalog embedded in a 4-D toy space representing `(mountain/outdoor, water/coastal, city/night, food/coffee)`:

| ID | Tag | Caption | Vector |
|---|---|---|---|
| I1 | `photo` | Alpine lake at sunrise | `(0.8, 0.6, 0.0, 0.0)` |
| I2 | `photo` | Rainy neon street | `(0.0, 0.2, 0.9, 0.1)` |
| I3 | `diagram` | Espresso brew ratio | `(0.0, 0.0, 0.1, 1.0)` |
| I4 | `photo` | Snowy ridge trail | `(1.0, 0.1, 0.0, 0.0)` |
| I5 | `photo` | Harbor boats at dusk | `(0.1, 0.9, 0.3, 0.0)` |
| I6 | `photo` | Cafe terrace in rain | `(0.0, 0.3, 0.5, 0.8)` |

Now evaluate three illustrative queries:

- **Q1 (`"snowy mountain hike"`, no filter, relevant = `{I4, I1}`):** Top 3 are `I4:0.999`, `I1:0.830`, `I5:0.154`. Both relevant items sit at ranks 1 and 2, so Recall@2 = `1.000`, RR = `1.000`, NDCG@3 = `1.000`.
- **Q2 (`"quiet ocean harbor"`, `photo`, relevant = `{I5}`):** Top 3 are `I5:0.977`, `I1:0.677`, `I6:0.352`. Recall@2 = `1.000`, RR = `1.000`, NDCG@3 = `1.000`.
- **Q3 (`"rainy street lights"`, `photo`, relevant = `{I2, I6}`):** Top 3 are `I2:0.916`, `I5:0.783`, `I6:0.755`. Here `I2` hits rank 1, so RR = `1.000`. Because `I6` falls to rank 3 behind `I5`, Recall@2 drops to `0.500` and NDCG@3 becomes $(1 + 1/\log_2 4) / (1 + 1/\log_2 3) = 1.500 / 1.631 = 0.920$.

Across the three queries, **mean Recall@2 = 0.833**, **MRR = 1.000**, and **mean NDCG@3 = 0.973**. Notice why a single metric misleads: MRR looks perfect because every query placed *one* hit first, while Recall@2 and NDCG@3 expose the missed second item in Q3.

Finally, a coffee query `[0.0, 0.2, 0.4, 0.9]` illustrates pre-filtering: unfiltered top 3 returns `['I6', 'I3', 'I2']` (including the espresso diagram `I3`), while filtering to `tag="photo"` returns `['I6', 'I2', 'I5']` with a full list of three photos.

## Evaluation rubric

| Criterion | Meets expectations | Strong submission |
|---|---|---|
| Embedding hygiene | Unit-norm check on all catalog and query vectors | Zero-vector guard plus automated cosine range assertion in `[-1, 1]` |
| Filtering correctness | Pre-filtering by metadata returns full top-K when eligible items exist | Combined multi-tag filters plus unit tests comparing pre-filter vs post-filter |
| Metric rigor | Recall@K, MRR, and NDCG@K implemented and averaged cleanly | Per-query metric table exposing cases where MRR masks lower recall |
| Error analysis | Failed or imperfect queries inspected with concrete notes | Side-by-side comparison of raw query wording vs improved phrasing |

## What to hand in

Submit a self-contained repository containing:

- The catalog metadata file and embedding matrix (synthetic or locally computed).
- The search/filtering module, retrieval metrics module, and unit tests.
- A short evaluation report showing per-query scores, aggregate Recall@K, MRR, and NDCG@K, a pre-filtering check, and brief notes on the weakest queries.

## Common pitfalls and stretch goals

Multimodal search prototypes break in subtle ways. The first trap is **post-filtering**: grabbing the global top 3 and dropping disallowed tags afterward shrinks the result list to fewer than 3 items (for example, turning `['I6', 'I3', 'I2']` into just `['I6', 'I2']` instead of backfilling `I5`). Always filter before truncating to top $K$. The second trap is forgetting vector normalization, which turns cosine similarity into a dot product biased toward long vectors. The third trap is reporting only MRR when queries have multiple relevant items, which hides buried hits like `I6` at rank 3 in Q3.

Once the starter passes, try one stretch goal:

- Swap the 4-D toy vectors for embeddings from an open dual-encoder model running locally on CPU and compare the same metrics on real captions and photos.
- Add hybrid fusion (Reciprocal Rank Fusion) combining caption keyword search (BM25) with the shared-space vector ranking.
- Support graded relevance (for example: 0 = irrelevant, 1 = partial match, 2 = exact match) inside NDCG@K using $(2^{\text{rel}} - 1) / \log_2(i + 1)$.

## Python starter with assertions

This NumPy starter implements vector normalization, pre-filtered cosine search, Recall@K, RR, and NDCG@K, reproducing every figure from the worked example.

```python
import math
import numpy as np

# Illustrative 4-D shared embedding space:
# [mountain/outdoor, water/coastal, city/night, food/coffee]
catalog = [
    ("I1", "photo", "Alpine lake at sunrise", [0.8, 0.6, 0.0, 0.0]),
    ("I2", "photo", "Rainy neon street", [0.0, 0.2, 0.9, 0.1]),
    ("I3", "diagram", "Espresso brew ratio", [0.0, 0.0, 0.1, 1.0]),
    ("I4", "photo", "Snowy ridge trail", [1.0, 0.1, 0.0, 0.0]),
    ("I5", "photo", "Harbor boats at dusk", [0.1, 0.9, 0.3, 0.0]),
    ("I6", "photo", "Cafe terrace in rain", [0.0, 0.3, 0.5, 0.8]),
]

queries = [
    ("Q1", "snowy mountain hike", [0.95, 0.05, 0.0, 0.0], None, {"I4", "I1"}),
    ("Q2", "quiet ocean harbor", [0.1, 0.95, 0.1, 0.0], "photo", {"I5"}),
    ("Q3", "rainy street lights", [0.0, 0.5, 0.7, 0.2], "photo", {"I2", "I6"}),
]

def normalize(vec):
    arr = np.array(vec, dtype=float)
    return arr / np.linalg.norm(arr)

def search(query_vec, items, tag_filter=None, top_k=3):
    q = normalize(query_vec)
    scored = []
    for item_id, tag, caption, vec in items:
        if tag_filter is not None and tag != tag_filter:
            continue
        score = float(np.dot(q, normalize(vec)))
        scored.append((item_id, score, caption))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]

def recall_at_k(ranked_ids, relevant, k):
    hits = len(set(ranked_ids[:k]) & relevant)
    return hits / len(relevant)

def reciprocal_rank(ranked_ids, relevant):
    for rank, item_id in enumerate(ranked_ids, start=1):
        if item_id in relevant:
            return 1.0 / rank
    return 0.0

def ndcg_at_k(ranked_ids, relevant, k):
    dcg = 0.0
    for i, item_id in enumerate(ranked_ids[:k], start=1):
        if item_id in relevant:
            dcg += 1.0 / math.log2(i + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0

recalls, rrs, ndcgs = [], [], []
for qid, text, qvec, tag_filter, rel in queries:
    hits = search(qvec, catalog, tag_filter=tag_filter, top_k=3)
    ids = [h[0] for h in hits]
    r2 = recall_at_k(ids, rel, k=2)
    rr = reciprocal_rank(ids, rel)
    ndcg3 = ndcg_at_k(ids, rel, k=3)
    recalls.append(r2)
    rrs.append(rr)
    ndcgs.append(ndcg3)
    scores_str = ", ".join(f"{iid}:{sc:.3f}" for iid, sc, _ in hits)
    print(f"{qid} ({text}) filter={tag_filter} -> [{scores_str}]")
    print(f"  Recall@2={r2:.3f}, RR={rr:.3f}, NDCG@3={ndcg3:.3f}")

mean_r2 = sum(recalls) / len(recalls)
mrr = sum(rrs) / len(rrs)
mean_ndcg3 = sum(ndcgs) / len(ndcgs)
print(f"mean Recall@2: {mean_r2:.3f}")
print(f"MRR: {mrr:.3f}")
print(f"mean NDCG@3: {mean_ndcg3:.3f}")

# Metadata filter demo: coffee query excludes diagram I3 when filtered to photo
coffee_q = [0.0, 0.2, 0.4, 0.9]
unfiltered = [h[0] for h in search(coffee_q, catalog, tag_filter=None, top_k=3)]
filtered = [h[0] for h in search(coffee_q, catalog, tag_filter="photo", top_k=3)]
print("coffee unfiltered:", unfiltered)
print("coffee filtered(photo):", filtered)

assert "I3" in unfiltered
assert "I3" not in filtered
assert round(recalls[2], 3) == 0.500
assert round(rrs[2], 3) == 1.000
assert round(ndcgs[2], 3) == 0.920
assert round(mean_r2, 3) == 0.833
assert round(mrr, 3) == 1.000
assert round(mean_ndcg3, 3) == 0.973
print("All starter assertions passed.")
```

## Where this shows up in LLMs

Contrastive dual encoders and multimodal retrieval pipelines power image search, document-page lookup, visual RAG over slides and PDFs, and design-asset libraries. Separating vector similarity from metadata filtering and evaluating with Recall@K, MRR, and NDCG@K keeps retrieval quality measurable as catalogs grow.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why is MRR equal to 1.000 while mean Recall@2 is only 0.833?",
      "options": [
        "MRR only checks the rank of the first relevant item, so it ignores that Q3's second relevant item (I6) fell to rank 3",
        "MRR divides by K instead of the number of queries",
        "Recall@2 ignores rank 1 matches",
        "MRR is always fixed at 1.000 for cosine similarity"
      ],
      "answer": 0,
      "explain": "All three queries placed a relevant item at rank 1, giving RR = 1.000 for each. Recall@2 dropped to 0.500 on Q3 because I6 landed at rank 3 behind I5."
    },
    {
      "q": "What happens if you apply tag='photo' AFTER taking the global top 3 for the coffee query ['I6', 'I3', 'I2']?",
      "options": [
        "It returns ['I6', 'I2', 'I5'] with a full top-3 list",
        "It returns the exact same unfiltered list including 'I3'",
        "It drops 'I3' and leaves only 2 results instead of backfilling 'I5'",
        "It flips cosine similarity scores to negative values"
      ],
      "answer": 2,
      "explain": "Post-filtering trims an already sliced list, shrinking top-K whenever a disallowed item ranks inside the top K. Filtering before sorting or slicing prevents missing slots."
    },
    {
      "q": "Why must both catalog vectors and query vectors be normalized to unit length before computing a dot product for cosine similarity?",
      "options": [
        "To sort IDs alphabetically",
        "To remove vector length so the dot product depends only on the angle between vectors",
        "To convert 4-D vectors into binary flags",
        "To ensure all scores are strictly greater than 0.5"
      ],
      "answer": 1,
      "explain": "Cosine similarity equals the dot product divided by the product of vector norms. Normalizing beforehand guarantees scores measure direction rather than magnitude."
    },
    {
      "q": "In the worked example, what is NDCG@3 for Q3 (relevant = {'I2', 'I6'}, ranked = ['I2', 'I5', 'I6'])?",
      "options": [
        "0.500",
        "1.000",
        "0.833",
        "0.920"
      ],
      "answer": 3,
      "explain": "DCG@3 is 1/log2(2) + 1/log2(4) = 1.0 + 0.5 = 1.5. IDCG@3 is 1/log2(2) + 1/log2(3) ≈ 1.631. Dividing gives 1.5 / 1.631 ≈ 0.920."
    }
  ]
}
```
