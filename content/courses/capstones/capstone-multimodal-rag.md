---
title: "Capstone: multimodal RAG"
summary: "Build a multimodal retrieval-augmented pipeline combining text and image indexes with reciprocal rank fusion, token-budget packing, and citation checks."
---

Text-only retrieval misses the answers hidden inside charts, architecture diagrams, screenshots, and scanned tables. Adding images to retrieval-augmented generation (RAG) creates two new engineering problems: image embeddings live on a different scale from keyword or text scores, and every image passed to a vision-language model consumes hundreds of context tokens that compete with text chunks. In this capstone, you build a multimodal RAG harness that fuses text and visual rankings with reciprocal rank fusion (RRF), packs mixed-modality context inside a hard token budget, and rejects answers that cite items outside the packed context.

## Multimodal pipeline

Read the diagram from left to right. Source documents split into text chunks and rendered page or figure images, each carrying a document ID and page number. Dual indexes retrieve ranked lists from both modalities separately. RRF merges the two rankings into one candidate list, a packer selects items that fit inside the token budget, and a citation verifier checks every ID the generator references.

```mermaid
flowchart LR
    D["PDF / slide docs"] --> T["Text chunks"]
    D --> I["Page / figure images"]
    T --> TI["Text index"]
    I --> VI["Visual index"]
    TI --> F["RRF fusion (k = 60)"]
    VI --> F
    F --> P["Context budget packer"]
    P --> G["Multimodal generator"]
    G --> V["Citation verifier"]
    V --> O["Grounded answer"]
```

## Project scope

Build a local Python pipeline that evaluates multimodal retrieval, context packing, and citation checking over a small document collection containing both prose and figures. You can start with precomputed rankings or small local embeddings so every evaluation runs deterministically in seconds.

Your pipeline must:

- Index text chunks and images with shared metadata (`id`, `modality`, `page`, and token cost).
- Merge separate text and visual rankings using RRF and report `Recall@2` and mean reciprocal rank (`MRR`) across text-only, visual-only, and hybrid modes.
- Enforce a fixed context token budget where image token costs follow an explicit base-plus-tile formula, recording which items were packed and which were skipped.
- Verify that every cited identifier in the answer belongs to the packed context, flagging hallucinated or skipped-item citations.

Out of scope for this capstone: training a custom vision-language encoder, optical character recognition engines built from scratch, and distributed vector databases.

## Milestones

Complete these stages in order and verify each milestone with assertions before moving on.

1. **Modality-aware corpus and token estimator.** Prepare a small corpus of text chunks and figures (at least 12 items across several pages) with exact source IDs. Implement the tile-based image token formula and assert that image and text items share one consistent budget unit.
2. **Dual retrieval and RRF fusion.** Produce separate text and visual rankings for at least 12 evaluation queries spanning text-only, visual-only, and cross-modal questions. Merge both rankings with RRF and verify tie-breaking is deterministic.
3. **Budgeted context packer.** Pack fused candidates greedily up to a strict token ceiling, logging total used tokens, leftover tokens, and skipped items. Verify the packer never exceeds the budget even when a large figure sits near the top.
4. **Citation guard and error audit.** Validate cited IDs against the packed set (not the full corpus) and report retrieval metrics by query type. Inspect failure cases where a relevant figure was retrieved but dropped by the token budget.

## Formulas and worked example

Under a tile-based vision tokenizer (illustrative accounting model), one image consumes:

$$
T_{\text{img}} = t_{\text{base}} + n_{\text{tiles}} \cdot t_{\text{tile}}
$$

Here $t_{\text{base}}$ is the fixed token overhead for the image, $n_{\text{tiles}}$ is the number of image patches or tiles, and $t_{\text{tile}}$ is the token cost per tile.

To combine text and visual rankings without normalizing incompatible similarity scales, reciprocal rank fusion scores each candidate $d$ as:

$$
\text{RRF}(d) = \sum_{r \in \{\text{text}, \text{vis}\}} \frac{1}{k + \text{rank}_r(d)}
$$

Here $\text{rank}_r(d)$ is the 1-based position of candidate $d$ in ranking $r$, and $k$ is a smoothing constant (commonly $k = 60$).

Retrieval quality is measured with mean reciprocal rank across query set $Q$:

$$
\text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}(q)}
$$

Here $\text{rank}(q)$ is the position of the first relevant item returned for query $q$.

Take an illustrative 4-query evaluation set with $k = 60$. For cross-modal query `Q1`, the relevant items are `doc_text_a` and `doc_chart_a`. Text search ranks `doc_text_a` first and `doc_chart_a` fourth, while visual search ranks `doc_chart_a` first and `doc_text_a` second. Their RRF scores are:

- `doc_text_a`: $1/61 + 1/62 = 0.0325$
- `doc_chart_a`: $1/64 + 1/61 = 0.0320$
- `doc_text_b`: $1/62 + 1/64 = 0.0318$
- `doc_chart_b`: $1/63 + 1/63 = 0.0317$

Across all four illustrative queries (one text-only, one visual-only, and two cross-modal), hybrid RRF beats both single-modality retrievers:

| Retrieval mode | Recall@2 | MRR |
|---|---:|---:|
| Text only | 0.500 | 0.812 |
| Visual only | 0.750 | 0.833 |
| Hybrid RRF (`k = 60`) | 1.000 | 0.875 |

Now apply a context budget of 1,000 tokens. Using illustrative settings $t_{\text{base}} = 85$, $n_{\text{tiles}} = 2$, and $t_{\text{tile}} = 170$, each image costs $425$ tokens, while each text chunk costs $150$ tokens. Suppose four candidates arrive in order: `C1` (text, 150), `F1` (image, 425), `C2` (text, 150), and `F2` (image, 425). Greedy packing takes `C1` (150), `F1` (575), and `C2` (725), then skips `F2` because adding 425 tokens would reach 1,150. That leaves 275 unused tokens. If a generated answer cites `["C1", "F1"]`, the citation guard passes; if it cites `["C1", "F2"]`, the guard rejects it and reports `F2` as missing from packed context.

## Evaluation rubric

| Criterion | Meets expectations | Strong submission |
|---|---|---|
| Dual retrieval and fusion | Computes text-only, visual-only, and RRF rankings with `k = 60` | Deterministic tie-breaking and per-query-type metric breakdown |
| Token budgeting | Tracks text and image token costs under one hard ceiling | Reports skipped relevant items and tests smaller image tile counts |
| Citation verification | Rejects cited IDs missing from the packed context | Verifies page metadata alongside IDs and checks post-generation grounding |
| Failure analysis | Lists at least two retrieval or packing misses | Separates retriever failures from budget-packing drops |

## What to hand in

Submit a self-contained repository containing:

- The multimodal corpus manifest, query set with relevance labels, and dual-ranking RRF module.
- The token-budget packer and citation verifier with unit tests covering budget overflow and skipped-item citations.
- A brief report showing `Recall@2`, `MRR`, budget utilization, and examples of cross-modal wins plus packing trade-offs.

## Common pitfalls and stretch goals

Multimodal RAG fails in ways text-only pipelines never see. The first trap is budgeting images as if they were free or fixed at one token; a handful of high-resolution pages silently blows past the context cap or crowds out relevant prose. The second trap is checking citations against the entire corpus instead of the packed context, which lets answers pretend they read a figure that was actually skipped. The third trap is averaging raw cosine scores across two different embedding models whose distributions do not match, whereas RRF relies only on ranks.

Once the starter assertions pass, try one stretch goal:

- Add a dynamic resolution rule that drops a skipped figure from 2 tiles to a 1-tile thumbnail when remaining budget is tight, then measure whether Recall improves.
- Test sensitivity to $k$ in RRF (for example, $k = 10$, $60$, and $120$) on a larger query set.
- Compute image token costs directly from aspect ratio and patch dimensions instead of a fixed tile count.

## Python starter with assertions

This standard-library starter reproduces the RRF scores, the modality comparison table, the 1,000-token packing trace, and the citation verifier check.

```python
# Part A: Tile-based image token budget (illustrative model)
BASE_IMG_TOKENS = 85
TOKENS_PER_TILE = 170
TILES_PER_FIG = 2
TOKENS_PER_IMAGE = BASE_IMG_TOKENS + TILES_PER_FIG * TOKENS_PER_TILE
BUDGET_TOKENS = 1000

print(f"tokens_per_image={TOKENS_PER_IMAGE} (base={BASE_IMG_TOKENS}, tiles={TILES_PER_FIG}*{TOKENS_PER_TILE})")

# Part B: Hybrid RRF over text and visual rankings (k = 60)
RRF_K = 60

queries = [
    {
        "id": "Q1",
        "type": "cross_modal",
        "relevant": {"doc_chart_a", "doc_text_a"},
        "text_rank": ["doc_text_a", "doc_text_b", "doc_chart_b", "doc_chart_a"],
        "vis_rank":  ["doc_chart_a", "doc_text_a", "doc_chart_b", "doc_text_b"],
    },
    {
        "id": "Q2",
        "type": "visual",
        "relevant": {"doc_chart_b"},
        "text_rank": ["doc_text_b", "doc_text_a", "doc_chart_a", "doc_chart_b"],
        "vis_rank":  ["doc_chart_b", "doc_chart_a", "doc_text_b", "doc_text_a"],
    },
    {
        "id": "Q3",
        "type": "text",
        "relevant": {"doc_text_b"},
        "text_rank": ["doc_text_b", "doc_text_a", "doc_chart_b", "doc_chart_a"],
        "vis_rank":  ["doc_chart_a", "doc_chart_b", "doc_text_b", "doc_text_a"],
    },
    {
        "id": "Q4",
        "type": "cross_modal",
        "relevant": {"doc_chart_b", "doc_text_c"},
        "text_rank": ["doc_text_c", "doc_text_a", "doc_chart_b", "doc_chart_a"],
        "vis_rank":  ["doc_chart_b", "doc_text_c", "doc_text_a", "doc_chart_a"],
    },
]

def rrf_fuse(rankings, k=RRF_K):
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))

def eval_retrieval(qs, mode, top_k=2):
    recalls, rrs = [], []
    for q in qs:
        if mode == "text_only":
            ranked = q["text_rank"]
        elif mode == "vis_only":
            ranked = q["vis_rank"]
        else:
            ranked = [doc_id for doc_id, _ in rrf_fuse([q["text_rank"], q["vis_rank"]])]
        top = set(ranked[:top_k])
        recalls.append(len(top & q["relevant"]) / len(q["relevant"]))
        rr = 0.0
        for rank, doc_id in enumerate(ranked, start=1):
            if doc_id in q["relevant"]:
                rr = 1.0 / rank
                break
        rrs.append(rr)
    return sum(recalls) / len(recalls), sum(rrs) / len(rrs)

print("Q1 RRF scores:")
for doc_id, score in rrf_fuse([queries[0]["text_rank"], queries[0]["vis_rank"]]):
    print(f"  {doc_id}: {score:.4f}")

for mode in ("text_only", "vis_only", "hybrid_rrf"):
    rec, mrr = eval_retrieval(queries, mode, top_k=2)
    print(f"{mode:10s}: Recall@2={rec:.3f} MRR={mrr:.3f}")

# Part C: Context budget packing and citation guard
candidates = [
    {"id": "C1", "modality": "text",  "tokens": 150, "page": 2},
    {"id": "F1", "modality": "image", "tokens": TOKENS_PER_IMAGE, "page": 3},
    {"id": "C2", "modality": "text",  "tokens": 150, "page": 5},
    {"id": "F2", "modality": "image", "tokens": TOKENS_PER_IMAGE, "page": 7},
]

def pack_context(items, budget):
    packed, skipped = [], []
    used = 0
    for item in items:
        if used + item["tokens"] <= budget:
            packed.append(item)
            used += item["tokens"]
        else:
            skipped.append(item)
    return packed, skipped, used

def verify_citations(cited_ids, packed_items):
    allowed = {item["id"] for item in packed_items}
    missing = [cid for cid in cited_ids if cid not in allowed]
    return len(missing) == 0, missing

packed, skipped, used = pack_context(candidates, BUDGET_TOKENS)
print("packed:", [p["id"] for p in packed], "used:", used, "leftover:", BUDGET_TOKENS - used)
print("skipped:", [s["id"] for s in skipped])

ok_good, miss_good = verify_citations(["C1", "F1"], packed)
ok_bad, miss_bad = verify_citations(["C1", "F2"], packed)
print(f"cite_check_good={ok_good} missing={miss_good}")
print(f"cite_check_bad={ok_bad} missing={miss_bad}")

assert TOKENS_PER_IMAGE == 425
assert used == 725
assert BUDGET_TOKENS - used == 275
assert [p["id"] for p in packed] == ["C1", "F1", "C2"]
assert [s["id"] for s in skipped] == ["F2"]
assert ok_good and not ok_bad and miss_bad == ["F2"]
print("Multimodal RAG starter assertions passed.")
```

## Where this shows up in LLMs

Technical assistants for manuals, scientific papers, and slide decks pair keyword or dense text retrieval with visual page retrievers so diagrams and tables remain searchable. Token-budget packers and strict citation checks keep multimodal context windows affordable and prevent answers from claiming support from unviewed pages.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does multimodal RAG often fuse text and visual rankings with RRF instead of adding raw similarity scores?",
      "options": [
        "Text and visual retrievers produce scores on incompatible scales, while RRF uses only rank positions",
        "Raw scores cannot be sorted in Python",
        "RRF shrinks image token costs to zero",
        "RRF eliminates the need for a visual index"
      ],
      "answer": 0,
      "explain": "Keyword scores and visual embedding similarities live on different numerical scales. RRF combines rank positions cleanly without extra score calibration."
    },
    {
      "q": "In the worked example with a 1,000-token budget, why is figure F2 skipped while C2 is packed?",
      "options": [
        "F2 has a lower page number than C2",
        "Images cost 425 tokens each, so adding F2 after C1 and F1 would reach 1,150 tokens",
        "The packer only allows one image per query",
        "Text chunks always bypass the budget check"
      ],
      "answer": 1,
      "explain": "After packing C1 (150), F1 (425), and C2 (150) for 725 tokens, adding F2 (425) would hit 1,150, exceeding the 1,000-token cap."
    },
    {
      "q": "What should the citation verifier compare an answer's cited IDs against?",
      "options": [
        "All documents ever indexed in the corpus",
        "The top 100 items from text search alone",
        "Only the items actually packed into the generator's context window",
        "Only the query string tokens"
      ],
      "answer": 2,
      "explain": "An item that was retrieved but skipped by the token budget was never seen by the generator, so citing it is ungrounded."
    },
    {
      "q": "In the 4-query worked example, how did hybrid RRF compare with text-only and visual-only retrieval on Recall@2?",
      "options": [
        "0.500 versus 0.750 and 1.000",
        "0.812 versus 0.833 and 0.875",
        "All three tied at 0.750",
        "1.000 versus 0.500 (text only) and 0.750 (visual only)"
      ],
      "answer": 3,
      "explain": "Hybrid RRF reached Recall@2 of 1.000 and MRR of 0.875, beating both single-modality baselines. The values 0.812, 0.833, and 0.875 are MRR scores, not Recall@2."
    }
  ]
}
```
