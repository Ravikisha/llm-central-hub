---
title: "Evaluating multimodal models"
summary: "Multimodal evaluation checks exact answers, whether each claim is grounded in the image, and where human preference tests can mislead."
---

A multimodal model can give a smooth, confident answer that matches the right tone and still describes objects that do not exist in the picture. Standard text accuracy checks miss half the story: a short-answer score ignores extra fabricated details, while a fluent paragraph can hide factual errors from a busy human reader. Good multimodal evaluation checks accuracy, visual grounding, and human preference separately.

Read the diagram from top to bottom. One model response feeds three distinct evaluation tracks, each designed to catch a different failure mode before the results are combined in a report.

```mermaid
flowchart TB
    IN["Image and question"] --> MOD["Multimodal model"]
    MOD --> ANS["Model answer"]
    ANS --> NORM["Normalised short answer"]
    NORM --> EM["Exact match"]
    ANS --> CLM["Atomic claims"]
    CLM --> CHK["Check against image"]
    CHK --> GRD["Grounded claim rate"]
    ANS --> PAIR["Blind A/B comparison"]
    PAIR --> HUM["Human preference"]
    EM --> REP["Evaluation report"]
    GRD --> REP
    HUM --> REP
```

## The idea

Each of the three tracks measures a different property of the response.

**Exact match (EM)** is simple and fast. You normalise both the predicted answer and the reference answer (usually lowercasing, stripping punctuation, and collapsing whitespace) and check whether the two strings are identical. Exact match works well for tight questions with one clear answer ("two", "yellow"). It breaks on harmless wording differences ("Yes, wide open" versus "yes"), and it cannot tell whether an answer added false claims beyond the core fact.

**Grounding and hallucination checks** look inside the answer. You split the response into short, self-contained factual statements called **atomic claims** (for example, "The bus is yellow" and "It has a blue stripe"). Each claim is checked directly against the image by a human annotator or a verifier model. A claim supported by pixels in the image is **grounded**; one that contradicts the image or invents absent objects is a **hallucination**. Multimodal models hallucinate mainly because language priors are strong: once a model mentions "plate", text statistics nudge it to mention "fork" even when the table is bare.

**Human preference evaluations** ask raters to compare two anonymous answers side by side and pick the better one. They capture helpfulness, clarity, and instruction-following that string matching misses. However, preference scores carry four common caveats:

- **Verbosity bias.** Raters often prefer longer, richer answers, even though adding more claims increases the chance of sneaking in an unsupported detail.
- **Fluency bias.** Confident, well-formatted prose can distract raters from checking every object or number in the photo.
- **Rater disagreement.** Two people can weigh thoroughness, conciseness, and minor errors differently.
- **Shallow grounding checks.** Under time pressure, raters may judge whether an answer sounds plausible instead of verifying every claim against the image.

## The formula

Given $N$ test items, let $\hat{y}_i$ be the normalised prediction and $y_i$ the normalised reference for item $i$. Let $c_i$ be the number of atomic claims in response $i$, and $g_i$ the number of those claims supported by the image:

$$
\text{EM} = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}\!\left[\hat{y}_i = y_i\right]
$$

$$
\text{Grounding}_{\text{micro}} = \frac{\sum_{i=1}^{N} g_i}{\sum_{i=1}^{N} c_i}, \qquad \text{Hallucination}_{\text{micro}} = 1 - \text{Grounding}_{\text{micro}}
$$

$$
\text{Grounding}_{\text{macro}} = \frac{1}{N} \sum_{i=1}^{N} \frac{g_i}{c_i}
$$

Here $\mathbf{1}[\cdot]$ equals 1 if the condition is true and 0 otherwise. Micro grounding pools every claim across the whole dataset, so verbose answers with many claims carry more weight. Macro grounding computes the fraction for each item first and then averages equally across all $N$ items.

## The worked example

Here is an illustrative 5-item image-question set scored with both exact match and grounded-claim counts.

| Item | Reference | Model short answer | EM | Claims ($c_i$) | Grounded ($g_i$) | Item ratio ($g_i / c_i$) |
|---|---|---|---|---|---|---|
| 1. How many mugs? | `two` | `Two.` | 1 | 2 | 2 | 1.0 |
| 2. Colour of the bus? | `yellow` | `Yellow` | 1 | 3 | 1 | 0.333 |
| 3. Is the door open? | `yes` | `Yes, wide open` | 0 | 2 | 2 | 1.0 |
| 4. Fruit on the plate? | `apple` | `pear` | 0 | 2 | 1 | 0.5 |
| 5. Animal in the grass? | `cat` | `Cat` | 1 | 1 | 1 | 1.0 |

Compute each summary metric step by step:

- **Exact match.** Items 1, 2, and 5 match after normalisation (`"two"`, `"yellow"`, `"cat"`), so $\text{EM} = 3 / 5 = 0.6$.
- **Why both metrics matter.** On item 2, exact match awards 1 for `"Yellow"`, yet the full answer made 2 unsupported claims (imagine `"It has a blue stripe"` and `"A dog sits inside"`). On item 3, exact match awards 0 because `"Yes, wide open"` does not equal `"yes"`, even though both of its claims are grounded in the image.
- **Micro grounding precision.** Total grounded claims are $2 + 1 + 2 + 1 + 1 = 7$. Total stated claims are $2 + 3 + 2 + 2 + 1 = 10$. So $\text{Grounding}_{\text{micro}} = 7 / 10 = 0.7$, and the micro hallucination rate is $1 - 0.7 = 0.3$ (3 unsupported claims out of 10).
- **Macro grounding precision.** Averaging the five per-item ratios gives $(1.0 + 1/3 + 1.0 + 0.5 + 1.0) / 5 = (23 / 6) / 5 = 23 / 30 \approx 0.767$.

Notice the gap between micro ($0.7$) and macro ($0.767$). Item 2 stated 3 claims and got 2 of them wrong, so pooling all claims (micro) penalises that chatty, hallucination-heavy response more sharply than averaging per item (macro).

## Code

This script normalises the short answers, scores exact match, and computes micro and macro grounding plus the hallucination rate.

```python
items = [
    {"id": 1, "ref": "two", "pred": "Two.", "claims": 2, "grounded": 2},
    {"id": 2, "ref": "yellow", "pred": "Yellow", "claims": 3, "grounded": 1},
    {"id": 3, "ref": "yes", "pred": "Yes, wide open", "claims": 2, "grounded": 2},
    {"id": 4, "ref": "apple", "pred": "pear", "claims": 2, "grounded": 1},
    {"id": 5, "ref": "cat", "pred": "Cat", "claims": 1, "grounded": 1},
]

def normalize(text):
    cleaned = "".join(ch.lower() for ch in text if ch.isalnum() or ch.isspace())
    return " ".join(cleaned.split())

em_hits = 0
per_item_ratios = []
total_claims = 0
total_grounded = 0

for item in items:
    match = int(normalize(item["pred"]) == normalize(item["ref"]))
    ratio = item["grounded"] / item["claims"]
    em_hits += match
    per_item_ratios.append(ratio)
    total_claims += item["claims"]
    total_grounded += item["grounded"]
    print(f"item {item['id']}: em={match}, grounded={item['grounded']}/{item['claims']}, ratio={round(ratio, 3)}")

em = em_hits / len(items)
micro = total_grounded / total_claims
hallucination = 1 - micro
macro = sum(per_item_ratios) / len(items)

print("EM:", round(em, 3))
print("total grounded / claims:", f"{total_grounded}/{total_claims}")
print("unsupported claims:", total_claims - total_grounded)
print("micro grounding:", round(micro, 3))
print("micro hallucination:", round(hallucination, 3))
print("macro grounding:", round(macro, 3))
```

The script prints each item line (`item 1: em=1, grounded=2/2, ratio=1.0` through `item 5: em=1, grounded=1/1, ratio=1.0`), then `EM: 0.6`, `total grounded / claims: 7/10`, `unsupported claims: 3`, `micro grounding: 0.7`, `micro hallucination: 0.3`, and `macro grounding: 0.767`.

## Where this shows up in LLMs

Evaluation suites for multimodal assistants rarely trust a single headline score. Teams pair automatic exact-match checks on short factual tasks with claim-level hallucination audits (checking objects, attributes, and counts against the image) and carefully instructed human comparisons that penalise unsupported claims rather than rewarding length.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, item 2 gets 1 on exact match but only 1/3 on grounding. What does this gap show?",
      "options": [
        "The normalisation function removed the word yellow",
        "Exact match cannot handle numbers",
        "Macro grounding ignores item 2 completely",
        "Exact match checks only the target answer and misses extra unsupported claims"
      ],
      "answer": 3,
      "explain": "The model answered 'Yellow' correctly, so exact match scored 1, but two additional claims in the response were not supported by the image. Grounding checks catch those hallucinations."
    },
    {
      "q": "Why is micro grounding precision (0.7) lower than macro grounding precision (0.767) in the worked example?",
      "options": [
        "Item 2 made the most claims (3) and missed 2 of them, so pooling claims weights it more heavily",
        "Micro grounding divides by 6 instead of 5",
        "Macro grounding drops item 4 from the average",
        "Exact match errors are subtracted from micro grounding"
      ],
      "answer": 0,
      "explain": "Micro grounding counts every claim equally across all 10 claims, so item 2 contributes 30 percent of the denominator. Macro grounding gives each item equal weight (20 percent each), softening the effect of item 2."
    },
    {
      "q": "Which limitation of exact match does item 3 ('Yes, wide open' vs 'yes') illustrate?",
      "options": [
        "Exact match always ignores punctuation",
        "Exact match detects hallucinations too aggressively",
        "A grounded, correct answer can score 0 simply because its wording differs from the reference",
        "Exact match requires an image encoder to run"
      ],
      "answer": 2,
      "explain": "Both claims in item 3 are supported by the image, yet normalised string equality rejects 'yes wide open' against 'yes'. Short-answer exact match is brittle to extra phrasing."
    },
    {
      "q": "Why can human preference rankings disagree with grounded-claim precision?",
      "options": [
        "Human raters always count atomic claims first",
        "Raters often reward longer, fluent prose even when extra details are unsupported by the image",
        "Exact match is identical to human preference",
        "Grounded-claim precision ignores whether objects appear in the picture"
      ],
      "answer": 1,
      "explain": "Verbosity and fluency biases lead raters to favour confident, detailed replies unless they explicitly verify each claim against the pixels. An answer can win preference while carrying a higher hallucination rate."
    }
  ]
}
```
