---
title: "Open model licences and compliance"
summary: "Open-weight models carry very different legal rights and duties. Checking grants, restrictions, notices, and data provenance keeps deployments compliant."
---

Downloading a language model's weights takes minutes, yet the licence attached to those weights can restrict how your product ships for years. Not every downloadable model is open source, and not every team can redistribute fine-tuned variants freely. This lesson covers the engineering checks required before putting an external model into production. It is an operational guide, not legal advice.

Follow the diagram from top to bottom. Start with the licence attached to the exact weight artifact you plan to use, then pass through derivative obligations, commercial restrictions, and notice duties before approving a deployment path.

```mermaid
flowchart TB
    A["Download candidate model weights"] --> B["Classify licence terms"]
    B --> C["Permissive (e.g., MIT, Apache 2.0)"]
    B --> D["Copyleft (share-alike)"]
    B --> E["Custom community / research-only"]
    C --> F["Check notice and attribution duties"]
    D --> G["Check derivative release obligations"]
    E --> H["Check commercial, scale, and use caps"]
    G --> H
    H --> I{"Any hard blocker?"}
    F --> J["Verify training-data provenance"]
    I -- "Yes" --> K["Block for planned use"]
    I -- "No" --> J
    J --> L["Approve or route to legal review"]
```

## Open source versus open weight

A useful first distinction separates **open-source** AI models from **open-weight** models. Under established open-source principles, users receive broad freedoms to use, study, modify, and redistribute the software and its components without discriminating against commercial use. In practice, many language models release only the trained parameter files (**open weights**) under a custom licence while keeping training datasets, recipes, or filtering code private.

Because custom licences vary widely, teams should never assume "free to download" means "free for commercial products." Read the licence attached to the exact checkpoint, and check whether separate terms govern the tokenizer, evaluation code, or bundled adapter weights.

## Four compliance dimensions

**Licence category.** Permissive licences such as MIT or Apache 2.0 allow commercial use, modification, and redistribution with minimal conditions, typically keeping the copyright notice and licence text. Apache 2.0 also requires preserving any `NOTICE` file and stating material changes, and includes an express patent grant clause. Copyleft (share-alike) licences require qualifying derivative works to be released under the same licence terms. Custom community licences may prohibit competing services, restrict specific industries, or require separate permission above a user or revenue threshold.

**Derivatives, fine-tuning, and distillation.** Teams rarely deploy base weights untouched. Fine-tuning, quantization, merging, or training a smaller student model on outputs from a larger teacher model (**distillation**) may trigger licence obligations inherited from the original model. Some custom licences explicitly restrict using model outputs to train competing models.

**Attribution and notice propagation.** When redistributing weights, containers, or desktop applications, compliance requires shipping the original copyright notice, licence text, and required attribution statements in a traceable bundle. Teams often maintain a software and model bill of materials (a structured inventory of every artifact and licence) alongside each release.

**Training-data provenance.** Even a permissive weight licence does not guarantee the underlying training corpus was free of third-party copyright, personal data, or incompatible terms. Clear documentation of data sources and filtering reduces downstream risk, especially in regulated sectors.

## A triage scoring rubric

Legal counsel makes final calls, but engineering teams benefit from a repeatable **weighted risk score** to triage candidate models before escalating. This is an illustrative internal rubric, not a legal standard:

$$
R = \frac{\sum_{i=1}^{k} w_i \, s_i}{\sum_{i=1}^{k} w_i}
$$

Here $R$ is the composite risk score, $k$ is the number of audit criteria, $w_i$ is the positive importance weight assigned to criterion $i$, and $s_i \in \{0, 1, 2, 3\}$ is the assessed risk rating (0 cleared, 1 minor duty such as notices, 2 conditional restriction requiring legal review, 3 hard blocker for the planned use).

In practice, an average cannot cancel a prohibition. Apply a **hard-gate rule**: if any mandatory criterion scores 3, block the model regardless of $R$. If no score is 3, route to legal review when any criterion scores 2 or when $R \ge 1.0$; otherwise approve for standard engineering onboarding.

## The worked example

Suppose a team plans to fine-tune an open-weight model, ship it inside a commercial SaaS product, and redistribute the fine-tuned weights to enterprise customers. Five illustrative criteria have weights $w = (4, 3, 2, 1, 2)$, summing to 12: commercial use grant (4), redistribution rights (3), derivative and distillation terms (2), notice and attribution effort (1), and training-data provenance clarity (2).

| Criterion (weight) | Model A (permissive) | Model B (community, capped) | Model C (research-only) |
|---|---|---|---|
| Commercial use (4) | 0 | 0 | 3 |
| Redistribution (3) | 0 | 2 | 0 |
| Derivative / distillation (2) | 0 | 2 | 0 |
| Notice effort (1) | 1 | 1 | 1 |
| Data provenance (2) | 1 | 2 | 0 |
| Weighted sum / 12 | 3 / 12 | 15 / 12 | 13 / 12 |
| Score $R$ | 0.250 | 1.250 | 1.083 |
| Hard gate triggered | No | No | Yes |
| Triage decision | Approve | Legal review | Block |

Look closely at Model C. Its composite score ($R = 1.083$) is actually lower than Model B's ($R = 1.250$), because its other criteria look clean. Yet Model C fails the commercial-use hard gate (score 3), so it is blocked immediately. Model B triggers no hard gate and goes to legal review to verify whether its conditional redistribution and distillation caps fit the product roadmap.

## Code

This script applies the illustrative rubric and reproduces every score and routing decision above.

```python
criteria = [
    ("Commercial use grant", 4),
    ("Redistribution rights", 3),
    ("Derivative & distillation terms", 2),
    ("Notice & attribution effort", 1),
    ("Training-data provenance", 2),
]

models = {
    "Model A (permissive)": [0, 0, 0, 1, 1],
    "Model B (community, capped)": [0, 2, 2, 1, 2],
    "Model C (research-only)": [3, 0, 0, 1, 0],
}

weights = [w for _, w in criteria]
total_w = sum(weights)
print("Total weight:", total_w)

for name, scores in models.items():
    weighted_sum = sum(w * s for w, s in zip(weights, scores))
    risk = weighted_sum / total_w
    blocked = any(s == 3 for s in scores)
    needs_review = any(s == 2 for s in scores)
    if blocked:
        decision = "block"
    elif needs_review or risk >= 1.0:
        decision = "legal review"
    else:
        decision = "approve"
    print(f"{name:28s} | sum: {weighted_sum:2d}/{total_w} | R: {risk:.3f} | gate_block: {blocked} | decision: {decision}")
```

## Where this shows up in LLMs

Modern stacks combine base models, LoRA adapters, quantized exports, embedding models, and synthetic training datasets generated by larger models. Each layer can carry its own licence. Recording every artifact's origin and applying hard-gate checks in model registries prevents a restricted checkpoint or disallowed teacher output from slipping into a customer release.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What usually distinguishes an open-weight model from a fully open-source model?",
      "options": [
        "Open-weight models cannot run on local hardware",
        "Open-weight releases publish parameters under custom licences that may omit training data or restrict commercial use",
        "Open-source models never require preserving copyright notices",
        "Open-weight models always use copyleft share-alike terms"
      ],
      "answer": 1,
      "explain": "Many downloadable models release only the weights with custom restrictions such as field-of-use limits or scale caps, rather than providing full freedoms and reproducible training pipelines."
    },
    {
      "q": "In the worked example, why is Model C blocked even though its weighted risk score (1.083) is lower than Model B's (1.250)?",
      "options": [
        "Its training-data provenance score is too low",
        "Its notice and attribution effort exceeds the budget",
        "Model B uses Apache 2.0, which bypasses review",
        "It triggers a hard gate with a score of 3 on commercial use"
      ],
      "answer": 3,
      "explain": "A low average cannot override a prohibition. Model C forbids the planned commercial use (score 3), so the hard-gate rule blocks it regardless of its lower composite score."
    },
    {
      "q": "Which obligation typically applies when redistributing software or model artifacts under Apache 2.0?",
      "options": [
        "Preserving the licence text, copyright notices, any NOTICE file, and stating material changes",
        "Publishing all private customer prompts used at inference time",
        "Paying a royalty based on monthly active users",
        "Prohibiting all commercial deployment inside SaaS products"
      ],
      "answer": 0,
      "explain": "Apache 2.0 is a permissive licence that allows commercial use and modification, provided you retain required notices and licence files and document significant changes."
    },
    {
      "q": "Why should teams check distillation and derivative terms before generating synthetic training data with a strong model?",
      "options": [
        "Synthetic data automatically deletes all copyright metadata",
        "Quantization is forbidden whenever synthetic data is used",
        "Some model licences restrict using outputs to train competing models",
        "Permissive licences prohibit running inference through an API"
      ],
      "answer": 2,
      "explain": "Custom licences often place conditions on using model outputs to train other models. Checking those clauses before running a distillation job avoids rebuilding datasets later."
    }
  ]
}
```
