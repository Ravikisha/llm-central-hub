---
title: "Evaluating retrieval-augmented generation"
summary: "Score retrieval and generation separately. Use recall@k and MRR for the search, and faithfulness and answer relevance for the answer, with a judge whose labels are checked."
---

A retrieval-augmented system can fail in two places. The search can fail to fetch the right passage, or the model can fail to use the passage it was given. If you score only the final answer, a bad answer tells you that something is wrong without telling you where. Evaluation for RAG therefore splits the system in two and measures each half.

The diagram below shows the split. The top path is the search, and it is measured against known relevant passages. The bottom path is the answer, and it is measured against the passages that were actually retrieved. Both paths start from the same labelled test set.

```mermaid
flowchart LR
    T["Labelled test set: question, gold passages, reference facts"] --> R["Retriever"]
    R --> M1["Retrieval metrics: recall@k, MRR"]
    R --> G["Generator, given the retrieved passages"]
    G --> M2["Generation metrics: faithfulness, answer relevance"]
    M2 --> J["LLM judge returns yes or no per claim"]
```

## The idea

The retrieval half needs labels. For each test question, a person names the passages that answer it. These are the gold passages. Then the retriever is run and its ranked list is compared with the gold set. The metrics come from ranks, not from the text of the answer, so they are cheap to compute once the labels exist.

The generation half asks different questions. Is each claim in the answer supported by the passages the model was given? That is faithfulness. Does the answer address what the user asked? That is answer relevance. A fluent answer can score well on relevance and still be unfaithful, and the reverse can also happen.

Because the two halves are separate, a change can be judged on the stage it touches. A new chunking rule should move the retrieval metrics. A new prompt should move faithfulness while leaving retrieval unchanged.

## The formulas

Recall at $k$ asks whether the answer was found in the top $k$ results. For each question, it is 1 if at least one gold passage appears in the top $k$, and 0 otherwise. Averaged over $Q$ questions:

$$
\text{recall@}k = \frac{1}{|Q|} \sum_{q \in Q} \mathbf{1}\left[\text{some gold passage of } q \text{ is in the top } k\right]
$$

Here $\mathbf{1}[\cdot]$ is 1 when the condition holds and 0 otherwise, and $|Q|$ is the number of questions.

Mean reciprocal rank (MRR) also rewards finding the answer early. Let $\text{rank}_q$ be the position of the first gold passage for question $q$, counting from 1:

$$
\text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}_q}
$$

A first hit at position 1 scores 1, at position 2 scores 0.5, and at position 5 scores 0.2. If no gold passage is ever returned, the reciprocal rank is taken as 0.

Faithfulness is measured over claims. Split an answer into claims, label each claim as supported or not by the retrieved passages, then divide:

$$
\text{faithfulness} = \frac{\text{number of supported claims}}{\text{number of claims in all answers}}
$$

## The worked example

Four questions. For each, the table gives the rank of the first gold passage in the retriever's list, and one label per claim in the generated answer. The labels are 1 for supported and 0 for not supported.

| Question | First gold rank | Claim labels |
|---|---|---|
| Q1 | 1 | 1, 1, 1 |
| Q2 | 3 | 1, 0 |
| Q3 | 5 | 1, 0 |
| Q4 | 2 | 1, 1, 1 |

**Recall@3.** Q1, Q2 and Q4 have a gold passage in the top 3. Q3 does not, because its gold passage is at rank 5. So recall@3 = 3 / 4 = 0.75.

**MRR.** The reciprocal ranks are 1, 1/3, 1/5 and 1/2. Their sum is 2.033, and dividing by 4 gives MRR = 0.508. Note that Q3 contributes 0.2 here even though recall@3 counts it as a miss. MRR uses the whole ranking, so it shows how far down the gold passage sat.

**Faithfulness.** The claims are 3 + 2 + 2 + 3 = 10 in total, and the labels show 8 supported (three in Q1, one in Q2, one in Q3, three in Q4). So claim-level faithfulness = 8 / 10 = 0.8. Taken per answer instead, only Q1 and Q4 have every claim supported, so the answer-level rate is 2 / 4 = 0.5. The two numbers answer different questions. The claim rate says how much of the text is grounded. The answer rate says how many answers are fully grounded.

**Reading the numbers together.** Q3 is the clearest case. The gold passage was never in the top 3, so the generator never saw it, and its two claims could not be fully supported. Retrieval is the first thing to fix there. Q2 is different. Its gold passage was found at rank 3, and one of its claims is still unsupported, so the fault lies in generation.

## Judges, and their caveats

Labelling every claim by hand does not scale, so teams often use a language model as a judge. The judge reads the question, the passages and one claim, and returns yes or no. Keep its output as that structured label, one per claim, and not as a single overall score. A label can be counted, audited and compared between runs. A vague score cannot.

Judges have known biases, and they should be checked before their numbers are trusted:

- **Position bias.** A judge may prefer the answer shown first when two are compared side by side. Randomise the order and check that the verdicts hold.
- **Self-preference.** A judge may rate outputs from its own model family more kindly. Use a judge that is different from the generator, and check a sample by hand.
- **Verbosity.** Longer answers can look more thorough and collect more supported claims. Report the length alongside the score.

The sound practice is to hand-label a sample of cases, measure how often the judge agrees with the humans, and report that agreement next to the judge's scores.

## Try it in Python

This reproduces the retrieval and generation numbers above.

```python
# Four labelled questions. rank is the position of the first gold passage
# in the retrieved list (1 = top). claims holds one judge label per claim
# in the answer: 1 = supported by the retrieved passages, 0 = not supported.
test_set = [
    {"q": "Q1", "rank": 1, "claims": [1, 1, 1]},
    {"q": "Q2", "rank": 3, "claims": [1, 0]},
    {"q": "Q3", "rank": 5, "claims": [1, 0]},
    {"q": "Q4", "rank": 2, "claims": [1, 1, 1]},
]
K = 3

# Retrieval metrics
hits = [1 if item["rank"] <= K else 0 for item in test_set]
recall_at_3 = sum(hits) / len(test_set)
reciprocal = [1 / item["rank"] for item in test_set]
mrr = sum(reciprocal) / len(test_set)
print("hits@3", hits)
print("recall@3", round(recall_at_3, 3))
print("reciprocal ranks", [round(r, 3) for r in reciprocal])
print("MRR", round(mrr, 3))

# Generation metrics
supported = sum(sum(item["claims"]) for item in test_set)
total = sum(len(item["claims"]) for item in test_set)
print("supported claims", supported, "of", total)
print("claim faithfulness", round(supported / total, 3))
fully = sum(1 for item in test_set if all(item["claims"]))
print("answers fully supported", fully, "of", len(test_set))
print("answer-level faithfulness", round(fully / len(test_set), 3))
```

Expected output:

```text
hits@3 [1, 1, 0, 1]
recall@3 0.75
reciprocal ranks [1.0, 0.333, 0.2, 0.5]
MRR 0.508
supported claims 8 of 10
claim faithfulness 0.8
answers fully supported 2 of 4
answer-level faithfulness 0.5
```

## Where this shows up in LLMs

Teams that build chat assistants over their own documents use this split in practice: a labelled set of questions with known source passages, retrieval metrics computed from ranks, and a judge that labels each claim as grounded or not. The judge is itself a model, so its agreement with human labels is part of the measurement. Answer relevance is scored separately, so that a grounded but off-topic answer is not counted as a success.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A retriever returns the gold passage at rank 2 for one question and at rank 4 for another. What is the reciprocal rank for each?",
      "options": [
        "2 and 4",
        "0.5 and 0.5",
        "0.5 and 0.25",
        "1 and 1"
      ],
      "answer": 2,
      "explain": "Reciprocal rank is 1 divided by the rank of the first gold passage, so 1/2 and 1/4. The raw ranks are not averaged, and a rank of 4 is not counted as a hit at k = 2."
    },
    {
      "q": "Using the worked example, what does the claim-level faithfulness of 0.8 tell you that the answer-level rate of 0.5 does not?",
      "options": [
        "How quickly the retriever returns results",
        "How many of the answer's claims are grounded, which shows how much of the text is supported",
        "Which question had the highest MRR",
        "That the judge agrees with the humans"
      ],
      "answer": 1,
      "explain": "Claim-level faithfulness counts every grounded statement, while the answer-level rate counts only answers where every claim is grounded. The retrieval speed and judge agreement are separate measurements."
    },
    {
      "q": "Q3 has its gold passage at rank 5 and claim labels 1 and 0. Which stage should you look at first?",
      "options": [
        "The judge prompt, because it returned a 0",
        "The answer length, because it has two claims",
        "The MRR, because it is above 0",
        "The chunk size of the retriever, because the gold passage was not in the top 3"
      ],
      "answer": 3,
      "explain": "The generator never saw the gold passage in its top 3, so the missing support points at retrieval. A judge fault is possible, but it should be checked by hand, and the two-claim length does not explain the miss."
    },
    {
      "q": "Why keep judge output as one yes or no label per claim rather than a single overall quality score?",
      "options": [
        "A single score cannot be computed by a language model",
        "Labels make the judge faster than a score",
        "Labels can be counted, audited and compared between runs",
        "Labels remove the need to check the judge against humans"
      ],
      "answer": 2,
      "explain": "Per-claim labels can be aggregated into faithfulness rates and inspected one by one. They do not remove the need for human checks, and a judge can produce a score as easily as a label."
    }
  ]
}
```
