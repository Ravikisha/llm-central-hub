---
title: "Capstone: research assistant with citations"
summary: "Build a multi-step research assistant that synthesizes cited reports, verifies claim support, and gates output on precision, recall, and coverage."
---

A single retrieval pass rarely answers a complex research question. When a model blends several passages into a brief, it can invent a source ID, attach a real source to the wrong sentence, or leave a claim uncited. In this capstone, you build a research assistant that splits questions, gathers evidence under a step cap, verifies claim support, and blocks reports that fail a citation gate.

## Multi-step synthesis and audit flow

Read the diagram from left to right. A question splits into sub-questions, and a retriever gathers passages with stable IDs into a shared source pool. The writer produces a draft where each factual claim carries inline brackets like `[S1]`. An auditor checks ID existence and claim support, triggering one follow-up search or an abstention before evaluation and the release gate.

```mermaid
flowchart LR
    Q["Research question"] --> P["Query planner (sub-questions)"]
    P --> R["Hybrid retriever (step cap)"]
    R --> S["Source pool (stable IDs)"]
    S --> W["Draft writer (inline citations)"]
    W --> A["Claim audit (ID and support)"]
    A -->|"gap, budget left"| R
    A -->|"no source"| F["Abstain or prune"]
    A --> E["Metrics (precision, recall, coverage)"]
    F --> E
    E --> G["Release gate (pass / hold)"]
```

## Project scope

Build a local Python pipeline over 40 to 80 short technical notes or abstracts you own or write. Give each chunk a deterministic ID (`S1`, `S2`, and so on) with title metadata so every bracketed reference resolves cleanly.

Your assistant must:

- Split each question into two to four sub-questions under a fixed cap on search rounds and passages.
- Write a brief where every factual sentence cites retrieved source IDs, supporting multi-source claims like `[S3][S4]`.
- Audit ID validity and claim support, allow at most one follow-up search for unsupported claims, and abstain when no source exists.
- Log draft versus revised metrics: precision, recall, F1, fabricated-ID rate, and coverage.

Leave live crawling, PDF layout parsing, and web interfaces out of scope so retrieval stays reproducible across ablations.

## Milestones

Complete these stages in order and freeze your questions before tuning prompts or verifier rules.

1. **Source pool and questions.** Index the corpus with stable IDs and write at least 12 multi-part questions, including three unanswerable sub-claims to test abstention.
2. **Planner and synthesizer.** Implement query decomposition, hybrid retrieval (keyword plus dense vectors) with a round cap, and inline citations parsed by regex.
3. **Claim-level audit.** Add a verifier (a natural-language inference verifier, a structured verifier prompt, or a rule-based baseline) to prune irrelevant citations, run one follow-up search, and mark unverified claims abstained.
4. **Ablation and gate.** Score the draft, audited revision, and an over-cautious baseline on the frozen questions. Verify the gate rejects both fabricated IDs and heavy abstention.

## Citation metrics and formulas

Checking that every cited ID exists in the retrieved pool catches invented identifiers, but it misses a real source attached to the wrong sentence. A sound audit measures four quantities over the kept (non-abstained) factual claims $C_{\text{kept}}$ out of total planned claims $C_{\text{total}}$:

$$
\text{Precision} = \frac{N_{\text{support}}}{N_{\text{cited}}}, \qquad
\text{Recall} = \frac{N_{\text{grounded}}}{C_{\text{kept}}}, \qquad
\text{F1} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}
$$

$$
\text{Coverage} = \frac{C_{\text{kept}}}{C_{\text{total}}}, \qquad
\text{Fabricated-ID rate} = \frac{N_{\text{cited}} - N_{\text{valid}}}{N_{\text{cited}}}
$$

Here $N_{\text{cited}}$ is the count of emitted citation brackets, $N_{\text{valid}}$ counts how many appear in the retrieved pool, and $N_{\text{support}}$ counts valid citations that genuinely support their claim. $N_{\text{grounded}}$ counts kept claims whose required evidence is covered by valid cited sources, and the unsupported-claim rate is $1 - \text{Recall}$. Tracking coverage stops a system from hitting 1.000 by refusing most claims.

## Worked example

Consider an illustrative 6-claim research brief (`C1` through `C6`) evaluated under a release gate requiring precision at least `0.80`, recall at least `0.90`, zero fabricated IDs, and coverage at least `0.80`.

The retrieved draft pool contains `S1` through `S5`. Ground-truth support requires `S1` for `C1` and `C2`, both `S3` and `S4` for the joint claim `C3`, `S6` for `C4` (missing from the initial draft pool), no source in the corpus for `C5`, and `S2` for `C6`.

| Claim | Required sources | Draft citations | Audited revision | Over-cautious baseline |
|---|---|---|---|---|
| `C1` | `S1` | `[S1]` | `[S1]` | `[S1]` |
| `C2` | `S1` | `[S1][S2]` | `[S1]` | `[S1]` |
| `C3` | `S3`, `S4` | `[S3][S4]` | `[S3][S4]` | `[S3][S4]` |
| `C4` | `S6` (follow-up) | `[S5]` | `[S6]` | abstained |
| `C5` | none in corpus | `[S9]` | abstained | abstained |
| `C6` | `S2` | none | `[S2][S5]` | abstained |

Compare the three runs on the same claims:

- **Draft report:** Keeps 6 of 6 claims (coverage `1.000`) with 7 citations (`6` valid, `1` fabricated `S9`, rate `0.143`). Four citations support their claims (`S1` on `C1`, `S1` on `C2`, `S3` and `S4` on `C3`), giving precision `0.571`. Three claims (`C1` to `C3`) are grounded, so recall is `0.500`, unsupported rate is `0.500`, and F1 is `0.533`. Gate: `False`.
- **Audited revision:** Follow-up search adds `S6` for `C4`. The auditor drops `S2` from `C2`, links `S2` to `C6` (leaving irrelevant `S5`), and abstains on `C5`. That keeps 5 of 6 claims (coverage `0.833`) with 7 valid citations (`0` fabricated) and 6 supporting citations: precision `0.857`, recall `1.000`, and F1 `0.923`. Gate: `True`.
- **Over-cautious baseline:** Abstaining on `C4` to `C6` gives precision `1.000`, recall `1.000`, and F1 `1.000` with zero fabricated IDs, but coverage drops to `0.500`. Gate: `False`.

## Evaluation rubric

| Criterion | Meets expectations | Strong submission |
|---|---|---|
| Bounded research loop | Decomposes questions with explicit round and passage caps | Logs sub-question queries and new source IDs added per round |
| Citation parsing | Extracts bracket IDs and verifies membership in the retrieved pool | Handles multi-source claims and rejects duplicate or malformed tags |
| Claim-level audit | Separates fabricated IDs, irrelevant citations, and unsupported claims | Runs follow-up retrieval and abstention under a logged budget |
| Gate and ablation | Compares draft versus audited revision against fixed thresholds | Includes an over-cautious baseline proving coverage catches silent refusal |

## What to hand in

Submit a single project folder with:

- The frozen corpus, stable source ID manifest, and labeled question bank.
- Code for the bounded planner, hybrid retriever, citation parser, claim auditor, and release gate.
- A short results note reporting your draft, audited, and over-cautious tables plus two concrete failure traces.

## Common pitfalls and stretch goals

Three mistakes undermine citation capstones. Checking only ID membership lets `C4` pass in the draft above even though `S5` does not support it. Dropping coverage from the gate rewards models that skip hard claims to protect precision. Allowing unlimited follow-up searches turns a short brief into an unbounded loop.

Once the starter assertions pass, pick one stretch goal:

- Swap the hand-labeled support map for a local natural-language inference model and measure agreement on 30 claim-source pairs.
- Deduplicate overlapping passages before indexing so repeated text cannot inflate citation counts.
- Flag contradicting passages when two retrieved sources disagree on the same factual claim.

## Python experiment with assertions

This standard-library experiment reproduces the draft report, audited revision, and over-cautious baseline from the worked example and verifies every metric and gate outcome.

```python
import re

# Parse inline bracket citations like "[S1]" or "[S3][S4]" from a sentence.
def parse_citations(sentence):
    return re.findall(r"\[(S\d+)\]", sentence)

def audit_report(claims, retrieved_pool, requirements):
    """Compute citation precision, recall, F1, coverage, and error rates."""
    emitted_claims = [c for c in claims if not c["abstained"]]
    total_claims = len(claims)
    kept_claims = len(emitted_claims)
    abstained = total_claims - kept_claims

    total_citations = 0
    valid_citations = 0
    supporting_citations = 0
    supported_claims = 0

    for c in emitted_claims:
        cited = c["citations"]
        cited_set = set(cited)
        req = requirements[c["id"]]
        valid_support = req if req is not None else set()

        total_citations += len(cited)
        for sid in cited:
            if sid in retrieved_pool:
                valid_citations += 1
                if sid in valid_support:
                    supporting_citations += 1

        # Claim is supported only if it has a required source set,
        # every required source is in the retrieved pool, and all are cited.
        if req is not None and req.issubset(retrieved_pool) and req.issubset(cited_set):
            supported_claims += 1

    precision = supporting_citations / total_citations if total_citations else 0.0
    recall = supported_claims / kept_claims if kept_claims else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fabricated_count = total_citations - valid_citations
    fabricated_rate = fabricated_count / total_citations if total_citations else 0.0
    unsupported_rate = 1.0 - recall
    coverage = kept_claims / total_claims if total_claims else 0.0

    return {
        "total_claims": total_claims,
        "kept_claims": kept_claims,
        "abstained": abstained,
        "coverage": coverage,
        "total_citations": total_citations,
        "valid_citations": valid_citations,
        "supporting_citations": supporting_citations,
        "fabricated_count": fabricated_count,
        "fabricated_rate": fabricated_rate,
        "supported_claims": supported_claims,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "unsupported_rate": unsupported_rate,
    }

def check_gate(m):
    return (
        m["precision"] >= 0.80
        and m["recall"] >= 0.90
        and m["fabricated_count"] == 0
        and m["coverage"] >= 0.80
    )

def print_metrics(label, m):
    print(f"=== {label} ===")
    print(f"claims kept: {m['kept_claims']}/{m['total_claims']} (abstained: {m['abstained']}, coverage: {m['coverage']:.3f})")
    print(f"citations: {m['supporting_citations']} supporting / {m['valid_citations']} valid / {m['total_citations']} total")
    print(f"fabricated IDs: {m['fabricated_count']} (rate: {m['fabricated_rate']:.3f})")
    print(f"citation precision: {m['precision']:.3f}")
    print(f"citation recall: {m['recall']:.3f} (unsupported rate: {m['unsupported_rate']:.3f})")
    print(f"citation F1: {m['f1']:.3f}")
    print(f"release gate pass: {check_gate(m)}")

# Illustrative ground-truth source requirements per factual claim.
# A value of None means no source in the corpus supports the claim.
requirements = {
    "C1": {"S1"},
    "C2": {"S1"},
    "C3": {"S3", "S4"},  # joint claim requiring both sources
    "C4": {"S6"},        # requires follow-up retrieval to find S6
    "C5": None,          # unsupported by the entire corpus
    "C6": {"S2"},
}

draft_pool = {"S1", "S2", "S3", "S4", "S5"}
draft_claims = [
    {"id": "C1", "citations": parse_citations("Claim one [S1]."),        "abstained": False},
    {"id": "C2", "citations": parse_citations("Claim two [S1][S2]."),    "abstained": False},
    {"id": "C3", "citations": parse_citations("Claim three [S3][S4]."),  "abstained": False},
    {"id": "C4", "citations": parse_citations("Claim four [S5]."),       "abstained": False},
    {"id": "C5", "citations": parse_citations("Claim five [S9]."),       "abstained": False},
    {"id": "C6", "citations": parse_citations("Claim six."),             "abstained": False},
]

# Revised pool adds S6 after one targeted follow-up retrieval step.
revised_pool = {"S1", "S2", "S3", "S4", "S5", "S6"}
revised_claims = [
    {"id": "C1", "citations": parse_citations("Claim one [S1]."),        "abstained": False},
    {"id": "C2", "citations": parse_citations("Claim two [S1]."),        "abstained": False},
    {"id": "C3", "citations": parse_citations("Claim three [S3][S4]."),  "abstained": False},
    {"id": "C4", "citations": parse_citations("Claim four [S6]."),       "abstained": False},
    {"id": "C5", "citations": [],                                        "abstained": True},
    {"id": "C6", "citations": parse_citations("Claim six [S2][S5]."),    "abstained": False},
]

cautious_claims = [
    {"id": "C1", "citations": ["S1"], "abstained": False},
    {"id": "C2", "citations": ["S1"], "abstained": False},
    {"id": "C3", "citations": ["S3", "S4"], "abstained": False},
    {"id": "C4", "citations": [], "abstained": True},
    {"id": "C5", "citations": [], "abstained": True},
    {"id": "C6", "citations": [], "abstained": True},
]

m_draft = audit_report(draft_claims, draft_pool, requirements)
m_rev = audit_report(revised_claims, revised_pool, requirements)
m_cautious = audit_report(cautious_claims, draft_pool, requirements)

print_metrics("Draft report", m_draft)
print()
print_metrics("Audited revision", m_rev)
print()
print_metrics("Over-cautious baseline", m_cautious)

assert round(m_draft["precision"], 3) == 0.571
assert round(m_draft["recall"], 3) == 0.500
assert round(m_draft["f1"], 3) == 0.533
assert round(m_draft["fabricated_rate"], 3) == 0.143
assert m_draft["fabricated_count"] == 1
assert round(m_draft["coverage"], 3) == 1.000
assert check_gate(m_draft) is False

assert round(m_rev["precision"], 3) == 0.857
assert round(m_rev["recall"], 3) == 1.000
assert round(m_rev["f1"], 3) == 0.923
assert round(m_rev["fabricated_rate"], 3) == 0.000
assert m_rev["fabricated_count"] == 0
assert round(m_rev["coverage"], 3) == 0.833
assert check_gate(m_rev) is True

assert round(m_cautious["precision"], 3) == 1.000
assert round(m_cautious["recall"], 3) == 1.000
assert round(m_cautious["coverage"], 3) == 0.500
assert check_gate(m_cautious) is False
print("All assertions passed.")
```

## Where this shows up in LLMs

Research and deep-synthesis assistants pair language models with multi-step search, inline citation rendering, and automated entailment checks. Separating citation precision, citation recall, fabricated-ID rate, and claim coverage stops teams from shipping reports that look well-sourced while misattributing real passages or skipping hard questions.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why is citation precision 0.857 rather than 1.000 for the audited revision?",
      "options": [
        "Claim C5 still cites the fabricated ID S9",
        "Claim C3 is missing one of its two required sources",
        "Claim C6 includes S5, which exists in the pool but does not support C6",
        "Claim C4 was abstained instead of revised"
      ],
      "answer": 2,
      "explain": "All 7 emitted citations are valid IDs in the revised pool, so the fabricated-ID rate is 0.000. However, S5 does not support C6, leaving 6 supporting citations out of 7 (6/7 = 0.857)."
    },
    {
      "q": "Why does checking only whether each cited ID exists in the retrieved pool fail to catch misattribution?",
      "options": [
        "A real source ID can still be attached to a claim it does not support",
        "Membership checks cannot parse more than one bracket per sentence",
        "Retrieved pools do not preserve document order",
        "Valid IDs automatically raise citation recall to 1.000"
      ],
      "answer": 0,
      "explain": "In the draft report, C4 cites S5, which is present in the retrieved pool, yet S5 does not entail C4. Support verification is required beyond ID lookup."
    },
    {
      "q": "Why does the over-cautious baseline fail the release gate despite scoring 1.000 on precision, recall, and F1?",
      "options": [
        "Its fabricated-ID rate is above zero",
        "Its joint claim C3 exceeds the source budget",
        "Its citation parser drops brackets on C1 and C2",
        "It abstains on 3 of 6 claims, dropping coverage to 0.500 below the 0.80 floor"
      ],
      "answer": 3,
      "explain": "Precision and recall are computed over kept claims and emitted citations, so heavy abstention inflates them. The coverage threshold (0.80) forces the assistant to answer enough of the brief."
    },
    {
      "q": "In the draft report, what is the fabricated-ID rate across all 7 emitted citations?",
      "options": [
        "0.000",
        "0.143",
        "0.500",
        "0.571"
      ],
      "answer": 1,
      "explain": "Only S9 on C5 is missing from the draft pool {S1, S2, S3, S4, S5}, so 1 of 7 emitted citations is fabricated (1/7 = 0.143). The value 0.500 is the unsupported-claim rate, and 0.571 is precision."
    }
  ]
}
```
