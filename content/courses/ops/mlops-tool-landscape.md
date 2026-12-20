---
title: "MLOps tool categories"
summary: "Every production ML stack fills six core jobs, from data versioning to live monitoring, each solving a specific failure mode."
---

A machine learning script on a laptop only has to run once. A production system has to repeat the same result next month, roll back a broken release in minutes, and warn you when input data shifts. People often shop for tools by brand name, yet almost every production stack breaks down into six tool categories, each built to stop one specific failure mode.

Read the diagram from left to right. Artifacts move forward from raw data to live traffic, and dashed feedback arrows carry alerts back to earlier stages when a model drifts or degrades.

```mermaid
flowchart LR
    Data["Data and feature pipelines"] --> Exp["Experiment tracking"]
    Exp --> Reg["Model registry"]
    Reg --> CI["Packaging and CI/CD"]
    CI --> Serve["Serving runtime"]
    Serve --> Obs["Observability and feedback"]
    Obs -.->|"drift or error alert"| Data
    Obs -.->|"new eval cases"| Exp
```

## The six categories

Treat each category as a job description, not a shopping list. Add a category when the matching failure mode starts costing you real time.

| Category | Question it answers | Core artifact stored | Failure mode without it |
|---|---|---|---|
| Data and feature pipelines | Which inputs built this run? | Versioned datasets, schemas, transforms | Training fails to reproduce or leaks future data |
| Experiment tracking | Why did run B beat run A? | Parameters, metrics, code commit, seed | Teams repeat dead-end runs and forget settings |
| Model registry | Which artifact is live right now? | Named weights, stage tag, lineage link | Bad weights overwrite good ones with no rollback |
| Packaging and CI/CD | Does this candidate pass release checks? | Container image, test report, deploy script | Broken prompts or dependencies reach users |
| Serving runtime | Can we answer traffic within latency limits? | Batched endpoint, routing rules, cache | Timeouts, idle GPUs, or slow cold starts |
| Observability and feedback | Is the live model still healthy? | Latency, error logs, drift checks, user flags | Silent quality drops go unnoticed for weeks |

Small teams do not need six separate platforms on day one. A shared folder with content hashes, a simple log file, and automated tests can cover early stages until traffic or team size forces dedicated systems. What matters is keeping clear boundaries between categories so you can swap one layer without rewriting the others.

Notice also how each stage adds operational surface area. Every extra service sitting between a user request and an answer can fail on its own, which creates a tension between capability and reliability.

## Serial availability

When a live request passes through $m$ independent stages in sequence, every stage must stay up for the request to succeed. If stage $i$ has availability $A_i$ (the fraction of time it responds properly), the combined availability is the product:

$$
A_{\text{total}} = \prod_{i=1}^{m} A_i
$$

The expected downtime over a 30-day month of $T = 43{,}200$ minutes is:

$$
D = (1 - A_{\text{total}}) \cdot T
$$

If you protect a fragile stage with two independent copies running in active-active redundancy, both copies must fail together before the stage goes down. That lifts a stage with availability $A_k$ to:

$$
A_k^{\text{red}} = 1 - (1 - A_k)^2
$$

Adding a category to the offline path (like experiment tracking) does not hurt live availability, because users never wait on it. Adding an unguarded hop to the live serving path does.

## The worked example

Consider an illustrative live inference stack with four serial stages:

- Data ingestion: $A_1 = 0.998$
- Feature service: $A_2 = 0.999$
- Model server: $A_3 = 0.997$
- Gateway router: $A_4 = 0.999$

1. **Four-stage baseline.** Multiply the four availabilities: $0.998 \times 0.999 \times 0.997 \times 0.999 = 0.99302$. Over 43,200 minutes, expected downtime is $(1 - 0.99302) \times 43{,}200 = 301.67$ minutes per month.
2. **Adding a fifth live hop.** Suppose the team inserts an extra synchronous guard service with availability $0.995$. Combined availability drops to $0.99302 \times 0.995 = 0.98805$, pushing monthly downtime up to $516.16$ minutes. That single extra hop adds more than three and a half hours of potential outage.
3. **Making the weakest stage redundant.** Instead of adding hops blindly, put two independent model servers behind the gateway. The model server stage rises from $0.997$ to $1 - (1 - 0.997)^2 = 0.999991$. The four-stage availability climbs to $0.996$, cutting expected downtime to $172.97$ minutes per month. That saves $128.7$ minutes of downtime every month.

The lesson is simple: separate offline tools (which help teams move faster with zero runtime risk) from online tools (which belong on the request path only when their value exceeds their failure rate or when redundancy backs them up).

## Code

This script reproduces the baseline, extra-hop, and redundant calculations.

```python
import math

stages = {
    "data_ingestion": 0.998,
    "feature_service": 0.999,
    "model_server": 0.997,
    "gateway_router": 0.999,
}

minutes_per_month = 30 * 24 * 60
a_total = math.prod(stages.values())
downtime_min = (1.0 - a_total) * minutes_per_month
print("4-stage availability:", round(a_total, 5))
print("4-stage downtime (min/30d):", round(downtime_min, 2))

a_five = a_total * 0.995
downtime_five = (1.0 - a_five) * minutes_per_month
print("5-stage availability:", round(a_five, 5))
print("5-stage downtime (min/30d):", round(downtime_five, 2))

redundant_model = 1.0 - (1.0 - stages["model_server"]) ** 2
stages_red = dict(stages)
stages_red["model_server"] = redundant_model
a_red = math.prod(stages_red.values())
downtime_red = (1.0 - a_red) * minutes_per_month
print("redundant model_server:", round(redundant_model, 6))
print("redundant 4-stage availability:", round(a_red, 5))
print("redundant 4-stage downtime (min/30d):", round(downtime_red, 2))
print("downtime saved (min/30d):", round(downtime_min - downtime_red, 2))
```

## Where this shows up in LLMs

LLM applications keep the same six categories, with different artifacts inside each box. Experiment tracking logs prompt templates, system instructions, sampling settings, and evaluation datasets alongside model weights; registries version prompts and adapter checkpoints together with base models. Serving runtimes manage KV caches and streaming tokens, while observability watches token counts, refusal spikes, and retrieval hit rates next to ordinary HTTP latency.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which tool category stops a team from losing track of which settings produced the best model?",
      "options": [
        "Serving runtime",
        "Gateway router",
        "Experiment tracking",
        "Active-active redundancy"
      ],
      "answer": 2,
      "explain": "Experiment tracking logs parameters, metrics, code commits, and seeds for every run. Serving runtimes and gateway routers only handle live traffic."
    },
    {
      "q": "In the worked example, why did adding a fifth synchronous stage at 0.995 availability raise monthly downtime from 301.67 to 516.16 minutes?",
      "options": [
        "Serial availabilities multiply, so each extra required stage lowers the overall uptime",
        "The model server stopped using redundancy",
        "Offline tools always slow down live traffic",
        "The month length changed to 31 days"
      ],
      "answer": 0,
      "explain": "When every stage in a chain must succeed, the probabilities multiply together, so adding a 0.995 hop lowers total availability from 0.99302 to 0.98805. Offline tools do not sit on the live path."
    },
    {
      "q": "What happens to a 0.997 model server stage when two independent copies run in active-active redundancy?",
      "options": [
        "Its availability drops to 0.994",
        "Its availability stays at 0.997",
        "It halves monthly downtime automatically for all stages",
        "Its availability rises to 0.999991 because both copies must fail together"
      ],
      "answer": 3,
      "explain": "Parallel redundancy fails only when every copy fails at once, giving 1 - (1 - 0.997)^2 = 0.999991. That lowers total four-stage downtime from 301.67 to 172.97 minutes."
    },
    {
      "q": "Why should a small team avoid buying six separate platforms on day one?",
      "options": [
        "Versioned datasets cannot work with automated tests",
        "What matters first is covering the failure modes with clear boundaries, adding dedicated tools as pain grows",
        "Experiment tracking only works for billion-parameter models",
        "Production models do not need monitoring until traffic hits one million requests"
      ],
      "answer": 1,
      "explain": "Lightweight practices can fill the six categories early, and clean boundaries let you adopt heavier tools later without rewriting the stack. Monitoring matters as soon as real users depend on outputs."
    }
  ]
}
```
