---
title: "Named entity recognition"
summary: "Named entity recognition finds people, places, organizations and other spans in text by assigning a boundary tag to every token."
---

Finding who, where and when inside raw prose turns unstructured text into fields a database or tool can query. In `"Maya Lin joined Northstar Labs in Oslo on Monday."`, a reader immediately spots a person, an organization, a place and a date. **Named entity recognition (NER)** automates that span extraction by labeling every token with both an entity type and a boundary marker.

Read the diagram from left to right. First, the text splits into tokens. Next, a tagger assigns one **BIO** tag per token. Finally, consecutive tags merge into typed entity spans that can be scored against gold labels.

```mermaid
flowchart LR
    T["tokens: Maya | Lin | joined | Northstar | Labs | in | Oslo"] --> B1["Maya: B-PER"]
    T --> B2["Lin: I-PER"]
    T --> B3["joined: O"]
    T --> B4["Northstar: B-ORG"]
    T --> B5["Labs: I-ORG"]
    T --> B6["in: O"]
    T --> B7["Oslo: B-LOC"]
    B1 --> S1["PER: Maya Lin"]
    B2 --> S1
    B4 --> S2["ORG: Northstar Labs"]
    B5 --> S2
    B7 --> S3["LOC: Oslo"]
```

## The idea

An entity often spans more than one word, such as `"Northstar Labs"` or `"Maya Lin"`. A flat label like `PER` on each token breaks down when two people appear right next to each other, because you cannot tell where the first name ends and the next begins.

The **BIO scheme** solves this with three prefixes:

- **`B-TYPE`**: the first (beginning) token of an entity of that type.
- **`I-TYPE`**: a continuation (inside) token of the same entity.
- **`O`**: outside any entity.

With BIO tags, `"Maya Lin"` followed immediately by `"Tomas Berg"` is tagged `B-PER I-PER B-PER I-PER`. The second `B-PER` cleanly starts a new span.

Common entity types include `PER` (person), `ORG` (organization), `LOC` (location) and `DATE` (date), though domain tasks add custom labels like drug names, error codes or product SKUs. Over time, NER systems moved from hand-written rules and gazetteer lists, to probabilistic sequence models such as conditional random fields (CRFs) that learn valid tag transitions, to fine-tuned transformer encoders with a token-classification head.

## Why token accuracy misleads

Most tokens in normal text are `O`, so a system that misses entities can still score high on per-token accuracy. Real NER evaluation converts tags back into spans `(type, start, end)` and requires an **exact match** on all three fields: the start token, the end token and the entity type. A single boundary mistake (predicting `"Northstar"` instead of `"Northstar Labs"`) hurts twice: the predicted span is a false positive, and the missed gold span is a false negative.

$$
P = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad
R = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad
F_1 = \frac{2PR}{P + R}
$$

Here $\text{TP}$ (true positives) is the count of predicted spans that exactly match a gold span, $\text{FP}$ (false positives) is the count of predicted spans with no exact gold match, and $\text{FN}$ (false negatives) is the count of gold spans the system failed to match exactly. Precision $P$ measures how often predicted spans are right, recall $R$ measures how many gold spans were found, and $F_1$ is their harmonic mean.

## The worked example

Consider two short sentences with 16 tokens total:

`"Maya Lin joined Northstar Labs in Oslo on Monday . She met Tomas Berg near Oslo"`

| Index | Token | Gold tag | Predicted tag | Match? |
|---:|---|---|---|---|
| 0 | Maya | `B-PER` | `B-PER` | Yes |
| 1 | Lin | `I-PER` | `I-PER` | Yes |
| 2 | joined | `O` | `O` | Yes |
| 3 | Northstar | `B-ORG` | `B-ORG` | Yes |
| 4 | Labs | `I-ORG` | `O` | No (boundary cut) |
| 5 | in | `O` | `O` | Yes |
| 6 | Oslo | `B-LOC` | `B-ORG` | No (wrong type) |
| 7 | on | `O` | `O` | Yes |
| 8 | Monday | `B-DATE` | `B-DATE` | Yes |
| 9 | . | `O` | `O` | Yes |
| 10 | She | `O` | `O` | Yes |
| 11 | met | `O` | `O` | Yes |
| 12 | Tomas | `B-PER` | `B-PER` | Yes |
| 13 | Berg | `I-PER` | `I-PER` | Yes |
| 14 | near | `O` | `O` | Yes |
| 15 | Oslo | `B-LOC` | `O` | No (missed) |

Token accuracy looks decent: 13 of 16 tokens match, giving `13 / 16 = 0.8125` (81.3%).

Now score exact spans:

- **Gold spans (6):** `('PER', 'Maya Lin')`, `('ORG', 'Northstar Labs')`, `('LOC', 'Oslo' at 6)`, `('DATE', 'Monday')`, `('PER', 'Tomas Berg')`, `('LOC', 'Oslo' at 15)`.
- **Predicted spans (5):** `('PER', 'Maya Lin')`, `('ORG', 'Northstar')`, `('ORG', 'Oslo' at 6)`, `('DATE', 'Monday')`, `('PER', 'Tomas Berg')`.
- **True positives (3):** `Maya Lin`, `Monday`, `Tomas Berg`.
- **False positives (2):** `('ORG', 'Northstar')` and `('ORG', 'Oslo' at 6)`.
- **False negatives (3):** `('ORG', 'Northstar Labs')`, `('LOC', 'Oslo' at 6)` and `('LOC', 'Oslo' at 15)`.

Compute the span-level metrics:

- Precision: $P = 3 / (3 + 2) = 0.600$.
- Recall: $R = 3 / (3 + 3) = 0.500$.
- $F_1 = 2 \times 0.600 \times 0.500 / (0.600 + 0.500) = 0.600 / 1.100 \approx 0.545$.

That gap between `0.8125` token accuracy and `0.545` exact-span F1 shows why teams never rely on token accuracy alone for NER.

## Code

This script parses BIO tags into `(type, start, end)` spans (starting a new span safely if a stray `I-` tag appears) and reproduces every count and metric above.

```python
tokens = [
    "Maya", "Lin", "joined", "Northstar", "Labs", "in", "Oslo", "on", "Monday", ".",
    "She", "met", "Tomas", "Berg", "near", "Oslo",
]
gold = [
    "B-PER", "I-PER", "O", "B-ORG", "I-ORG", "O", "B-LOC", "O", "B-DATE", "O",
    "O", "O", "B-PER", "I-PER", "O", "B-LOC",
]
pred = [
    "B-PER", "I-PER", "O", "B-ORG", "O", "O", "B-ORG", "O", "B-DATE", "O",
    "O", "O", "B-PER", "I-PER", "O", "O",
]

def bio_to_spans(tags):
    spans = set()
    cur_type, start = None, None
    for i, tag in enumerate(tags):
        if tag.startswith("B-"):
            if cur_type is not None:
                spans.add((cur_type, start, i - 1))
            cur_type, start = tag[2:], i
        elif tag.startswith("I-"):
            t = tag[2:]
            if cur_type == t:
                continue
            if cur_type is not None:
                spans.add((cur_type, start, i - 1))
            cur_type, start = t, i
        else:
            if cur_type is not None:
                spans.add((cur_type, start, i - 1))
                cur_type, start = None, None
    if cur_type is not None:
        spans.add((cur_type, start, len(tags) - 1))
    return spans

tok_correct = sum(g == p for g, p in zip(gold, pred))
print(f"token accuracy: {tok_correct}/{len(tokens)} = {round(tok_correct / len(tokens), 4)}")

gold_spans = bio_to_spans(gold)
pred_spans = bio_to_spans(pred)
tp = len(gold_spans & pred_spans)
fp = len(pred_spans - gold_spans)
fn = len(gold_spans - pred_spans)
precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)
print(f"TP={tp}, FP={fp}, FN={fn}")
print(f"span P={round(precision, 3)}, R={round(recall, 3)}, F1={round(f1, 3)}")

for label, group in [("matched", gold_spans & pred_spans),
                     ("false positives", pred_spans - gold_spans),
                     ("false negatives", gold_spans - pred_spans)]:
    readable = [(t, " ".join(tokens[s:e + 1]), f"{s}-{e}") for t, s, e in sorted(group, key=lambda x: x[1])]
    print(f"{label}: {readable}")
```

## Where this shows up in LLMs

When you have labeled data and high document volume, a fine-tuned encoder model predicting BIO tags is still fast, cheap and deterministic. When entity definitions are new or labeled examples are scarce, modern instruction-tuned LLMs can extract entities zero-shot by returning structured JSON or tagged spans. Even then, teams evaluate outputs with exact-span precision, recall and F1 because a model that drops one word from an organization name breaks downstream database lookups.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does NER use B- and I- prefixes instead of a single label like PER?",
      "options": [
        "To compress the vocabulary of words",
        "To allow adjacent entities of the same type to remain separate spans",
        "To remove punctuation before tagging",
        "To avoid evaluating recall"
      ],
      "answer": 1,
      "explain": "With only PER, two adjacent names become one merged run. A B-PER tag signals the start of a new person span even right after an I-PER tag."
    },
    {
      "q": "In the worked example, predicting ('ORG', 'Northstar') instead of ('ORG', 'Northstar Labs') creates which error count?",
      "options": [
        "1 false positive only",
        "1 false negative only",
        "0 errors, because the first word matches",
        "1 false positive and 1 false negative"
      ],
      "answer": 3,
      "explain": "Exact-span evaluation requires start, end and type to match. The shorter predicted span does not match any gold span (1 FP), and the gold span goes unmatched (1 FN)."
    },
    {
      "q": "Why can token accuracy look high even when an NER tagger performs poorly?",
      "options": [
        "Most tokens in running text are tagged O, so predicting O scores easy points",
        "Token accuracy ignores true positives",
        "Precision is always larger than token accuracy",
        "Token accuracy divides by the number of entities instead of tokens"
      ],
      "answer": 0,
      "explain": "In the worked example, token accuracy is 0.8125 while exact-span F1 is only 0.545 because non-entity O tokens inflate token-level agreement."
    },
    {
      "q": "What is the exact-span F1 of a model with precision 0.600 and recall 0.500?",
      "options": ["0.550", "0.500", "0.545", "0.600"],
      "answer": 2,
      "explain": "F1 is the harmonic mean 2PR/(P+R) = 0.600/1.100, which rounds to 0.545. The arithmetic mean 0.550 is slightly higher than the harmonic mean."
    }
  ]
}
```
