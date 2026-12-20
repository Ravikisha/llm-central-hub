---
title: "LLM application architecture"
summary: "A production LLM app wraps the model in gateways, guardrails, retrieval, fallback routing, sandboxes, validators and async observability to survive real failures."
---

Calling a model endpoint directly from a web handler works in a prototype. In production, upstream providers time out, prompts contain untrusted text, retrieval misses key facts and models emit malformed JSON. A reliable LLM application treats the model as one component inside a defensive pipeline with clear budgets for latency, availability and cost.

Follow a request left to right in the diagram below. The synchronous path validates input, gathers context, routes to a primary or backup model (optionally invoking tools in a sandbox) and checks the output, while observability runs asynchronously off the critical path.

```mermaid
flowchart LR
    U["User request"] --> GW["API gateway (auth, limits)"]
    GW --> IG["Input guardrail"]
    IG --> CTX["Context and retrieval"]
    CTX --> RT["Model router and cache"]
    RT --> M1["Primary model"]
    RT -.fallback.-> M2["Fallback model"]
    M1 --> TL["Tool sandbox"]
    M1 --> OG["Output validator"]
    M2 --> OG
    OG --> OBS["Observability and eval log"]
```

## Core components of a production app

Each layer isolates one failure mode so the rest of the system stays predictable. Rather than hiding retries, prompting, security and logging inside one sprawling function, clean boundaries let engineers test and upgrade each stage independently.

- **API gateway:** handles authentication, per-user rate limits, request sizes and end-to-end timeouts before any paid compute starts.
- **Input guardrail:** rejects malformed payloads, detects obvious prompt injection patterns and strips sensitive personal data before anything reaches an external model.
- **Context and retrieval:** assembles versioned prompt templates, retrieves relevant passages (often hybrid keyword plus dense search) and enforces a hard token cap so oversized documents do not crowd out instructions.
- **Model router and cache:** caches identical or prefix-shared requests, chooses the right model tier for the task and manages retries plus failover to a secondary provider.
- **Tool sandbox:** executes external actions (database lookups, code, webhooks) with strict permissions, timeouts and step limits so a loop cannot run away or access unauthorized data.
- **Output validator:** verifies JSON schemas, checks citations against retrieved text and falls back to a safe refusal or one targeted repair retry if validation fails.
- **Observability and eval log:** records traces, token counts, latencies, costs and user feedback asynchronously so failed requests feed straight back into the golden set.

Notice that versioned prompts and model identifiers belong in the trace log alongside every output. Without them, debugging a sudden drop in quality after a rollout becomes pure guesswork.

## Common failure modes and mitigations

| Failure mode | Impact | Concrete mitigation |
|---|---|---|
| Upstream timeout or outage | Dropped requests, tail-latency spikes | Tight per-call timeout, bounded retries, fallback provider |
| Rate limit exhaustion | Bursts fail with HTTP 429 errors | Token-bucket throttling, queue with priority, tier fallback |
| Prompt injection | Untrusted input overrides instructions | Delimit untrusted text, least-privilege tool permissions |
| Malformed structured output | Downstream parser crashes | Schema validation with constrained decoding or one repair retry |
| Retrieval miss | Unsupported or invented claims | Hybrid search, relevance threshold, explicit "not found" path |
| Runaway tool loop | Sudden cost spike and hung request | Hard cap on iterations, tokens and wall-clock budget |

## Serial availability and fallback math

In a serial pipeline, **every** component must work for a request to succeed. If step $i$ has availability $A_i$, the pipeline succeeds with probability:

$$
A_{\text{serial}} = \prod_{i=1}^{k} A_i
$$

Adding a secondary fallback model with independent availability $A_{\text{backup}}$ turns the model step into a parallel pair whose combined availability is:

$$
A_{\text{pair}} = 1 - (1 - A_{\text{primary}})(1 - A_{\text{backup}})
$$

Here $A_{\text{primary}}$ and $A_{\text{backup}}$ are the probabilities each provider is up at a given moment. Independence matters: a backup hosted in the same region or sharing the same upstream dependency fails at the same time and delivers far less protection than the formula suggests. Once the model pair is redundant, the **weakest remaining serial step** becomes your bottleneck.

End-to-end latency on the critical path sums the serial step durations:

$$
L_{\text{total}} = \sum_{i=1}^{k} L_i
$$

Here $L_i$ is the duration of step $i$. Async logging runs outside this sum so it adds zero user-visible latency.

## The worked example

All numbers below are **illustrative**.

Consider a four-step serial pipeline: gateway and guardrail ($A_1 = 0.999$), retrieval ($A_2 = 0.995$), primary model ($A_3 = 0.990$) and output validator ($A_4 = 0.999$). Assume a 30-day month has $30 \times 24 \times 60 = 43{,}200$ minutes.

- **Without fallback:** $A_{\text{serial}} = 0.999 \times 0.995 \times 0.990 \times 0.999 \approx 0.9831$ (98.31 percent), or about **730.9 minutes** of downtime per month.
- **With an independent backup model ($A_{\text{backup}} = 0.990$):** the model layer rises to $1 - (0.01 \times 0.01) = 0.9999$. Overall availability climbs to $0.999 \times 0.995 \times 0.9999 \times 0.999 \approx 0.9929$ (99.29 percent), or about **306.2 minutes** of downtime per month.

Adding the fallback cuts downtime by **58.1 percent** (from 730.9 to 306.2 minutes). Just as importantly, retrieval (0.995) is now the weakest link in the chain, not the model (0.9999).

For the illustrative latency budget (target 2,000 ms non-streaming):

| Step | Critical-path ms (normal) | Critical-path ms (naive retry) |
|---|---|---|
| Gateway and guardrail | 50 | 50 |
| Retrieval and rerank | 250 | 250 |
| Model call | 1,500 | 3,200 (timeout + 200 backoff + retry) |
| Output validator | 40 | 40 |
| Async observability | 0 | 0 |
| **Total** | **1,840 ms** | **3,540 ms** |

The normal path clears the 2,000 ms target with 160 ms of headroom. A naive full retry blows the budget by 1,540 ms.

## Code

```python
month_minutes = 30 * 24 * 60

# Serial availability without fallback
a_gw, a_ret, a_mod, a_val = 0.999, 0.995, 0.990, 0.999
a_serial = a_gw * a_ret * a_mod * a_val
down_serial = (1 - a_serial) * month_minutes

# Adding an independent backup model (same 0.990 availability)
a_backup = 0.990
a_mod_pair = 1 - (1 - a_mod) * (1 - a_backup)
a_fallback = a_gw * a_ret * a_mod_pair * a_val
down_fallback = (1 - a_fallback) * month_minutes

print("serial availability:", round(a_serial, 4), "downtime min:", round(down_serial, 1))
print("model pair availability:", round(a_mod_pair, 4))
print("fallback availability:", round(a_fallback, 4), "downtime min:", round(down_fallback, 1))
print("downtime reduction %:", round((down_serial - down_fallback) / down_serial * 100, 1))

# Latency budget (illustrative, non-streaming, target 2000 ms)
normal_ms = {"gateway": 50, "retrieval": 250, "model": 1500, "validator": 40, "logging": 0}
retry_ms = dict(normal_ms, model=1500 + 200 + 1500)
target = 2000
print("\nnormal total ms:", sum(normal_ms.values()), "headroom:", target - sum(normal_ms.values()))
print("naive retry total ms:", sum(retry_ms.values()), "over budget:", sum(retry_ms.values()) - target)
```

## Where this shows up in LLMs

Production chat assistants, RAG services and coding agents all share this skeleton, even when the underlying model changes. Separating routing, guardrails, sandboxing and evaluation logging lets teams swap models, contain outages and debug bad outputs without rewriting the product layer.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why does retrieval become the reliability bottleneck after adding a backup model?",
      "options": [
        "The backup model disables retrieval",
        "The model pair reaches 0.9999 availability, leaving retrieval at 0.995 as the lowest factor in the serial product",
        "Retrieval always runs slower than the model",
        "Output validation reduces retrieval availability"
      ],
      "answer": 1,
      "explain": "Once the model layer climbs from 0.990 to 0.9999, retrieval (0.995) accounts for most of the remaining downtime in the serial product."
    },
    {
      "q": "Which step keeps observability from adding latency to the user's request?",
      "options": [
        "Writing traces and eval logs asynchronously off the critical path",
        "Disabling the output validator",
        "Removing timeouts from the API gateway",
        "Retrying failed model calls three times"
      ],
      "answer": 0,
      "explain": "Async enqueueing removes logging from the serial latency sum, so users do not wait for analytics storage to respond."
    },
    {
      "q": "In the illustrative latency budget (2,000 ms target), how much over budget is the naive retry path?",
      "options": ["160 ms", "200 ms", "1,540 ms", "3,540 ms"],
      "answer": 2,
      "explain": "The retry path takes 3,540 ms total, which is 1,540 ms above the 2,000 ms target. The 160 ms value is the headroom on the normal path (1,840 ms)."
    },
    {
      "q": "Which mitigation directly stops a buggy tool-calling loop from causing a sudden cost spike?",
      "options": [
        "Increasing the model's temperature",
        "Enforcing hard caps on tool iterations, tokens and wall-clock time inside the sandbox",
        "Removing input guardrails",
        "Using a larger context window"
      ],
      "answer": 1,
      "explain": "Bounded iteration and budget limits guarantee every request terminates cleanly even if the model gets stuck calling a tool repeatedly."
    }
  ]
}
```
