---
title: "Langfuse LLM tracing walkthrough"
summary: "Model Langfuse traces, nested observations, prompt versions, token cost and evaluation scores offline without any network calls."
---

Generic request logs tell you when an API returned HTTP 200 and how long it took. They rarely tell you which prompt version produced a weak answer, how many tokens each model call consumed, or which step drove the bill. Langfuse is an open-source LLM observability and tracing platform built around those exact questions. In this walkthrough you build its core data model offline in Python to compare two prompt versions on cost, latency and quality.

Follow the diagram from top to bottom. A session groups related user turns into separate traces. Inside one trace, a retrieval span wraps a model generation linked to a prompt version, an event marks a guardrail check, and an evaluation score attaches directly to the trace so you can aggregate quality per version.

```mermaid
flowchart TB
    S["Session (sess-42)"] --> T1["Trace tr-1 (rag-qa v1)"]
    S --> T2["Trace tr-3 (rag-qa v2)"]
    T2 --> O1["Span: retrieve (110 ms)"]
    O1 --> O2["Generation: answer (600 in, 120 out)"]
    T2 --> O3["Event: guardrail_pass"]
    P["Prompt: rag-qa v2"] --> O2
    SC["Score: faithfulness = 0.90"] --> T2
    T1 --> AG["Version rollup: cost, latency, score"]
    T2 --> AG
```

## The Langfuse data model

Four objects carry most production debugging workflows in Langfuse:

- **Session.** A lightweight identifier (`session_id`) that ties multiple user turns together into one conversation.
- **Trace.** One end-to-end execution of your application, such as a single retrieval-augmented question. Traces store metadata such as the prompt name and version used.
- **Observation.** A step inside a trace. Observations come in three types: a **span** measures a non-model step (retrieval, parsing), a **generation** captures an LLM call (prompt tokens, completion tokens, latency), and an **event** records a point-in-time marker (a cache hit or guardrail result) with zero duration.
- **Score.** A numeric, categorical or boolean judgment attached to a trace or observation. Scores come from user feedback, automated evaluators or human reviewers.

Nesting observations with `parent_id` lets you separate retrieval slowness from model generation latency. Linking `prompt_version` to each trace turns raw logs into a controlled comparison whenever you rewrite a system prompt.

## Cost and version rollups

Once every generation logs its token counts, cost attribution is simple arithmetic. Using illustrative unit rates per million tokens:

$$C_g = \frac{n_{\text{in}} \cdot r_{\text{in}} + n_{\text{out}} \cdot r_{\text{out}}}{10^6}$$

Here $C_g$ is the cost of generation $g$, $n_{\text{in}}$ and $n_{\text{out}}$ are input and output token counts, and $r_{\text{in}}$ and $r_{\text{out}}$ are illustrative prices per million input and output tokens.

To compare prompt versions fairly, average the evaluation scores across all scored traces that share the same version $v$:

$$\bar{s}_v = \frac{1}{|T_v|} \sum_{t \in T_v} s_t$$

Here $T_v$ is the set of traces tagged with prompt version $v$, $|T_v|$ is the number of traces in that set, and $s_t$ is the numeric score on trace $t$.

## The worked example

Consider an illustrative session `sess-42` with four traces across two versions of the prompt `rag-qa`. The illustrative rates are `$2.00` per million input tokens and `$8.00` per million output tokens. These rates are for teaching only and do not represent any specific provider's pricing.

Every trace contains a `retrieve` span, a child `answer` generation, a zero-duration `guardrail_pass` event, and a `faithfulness` score:

| Trace | Version | Input tokens | Output tokens | Latency (ms) | Cost ($) | Faithfulness |
|---|---|---|---|---|---|---|
| `tr-1` | v1 | 800 | 150 | 760 | 0.00280 | 0.70 |
| `tr-2` | v1 | 900 | 200 | 920 | 0.00340 | 0.80 |
| `tr-3` | v2 | 600 | 120 | 630 | 0.00216 | 0.90 |
| `tr-4` | v2 | 500 | 100 | 590 | 0.00180 | 0.94 |

For `tr-1`, the token cost is $(800 \times 2.00 + 150 \times 8.00) / 10^6 = 2800 / 10^6 = \$0.00280$, and total latency is $120 + 640 + 0 = 760$ ms.

Rolling up by prompt version makes the trade-off immediate. Version `v1` spends `$0.00620` across two traces, averages `840.0` ms, and scores `0.75` on faithfulness. Version `v2` trims redundant context instructions: it spends `$0.00396` total (`36.1%` lower cost), averages `610.0` ms (`27.4%` faster), and scores `0.92` (`+0.17` higher faithfulness).

With a tiny sample like two traces per version, treat those deltas as a signal to run a larger offline dataset evaluation, not final proof. Even so, storing scores alongside prompt versions and token usage ensures you catch regressions immediately when a shorter prompt accidentally drops needed facts.

## Code

This standard-library script builds the offline Langfuse-style records, rolls up latency, cost and score by prompt version, and prints every figure from the table above without network calls.

```python
INPUT_RATE_PER_M = 2.00   # illustrative USD per 1M input tokens
OUTPUT_RATE_PER_M = 8.00  # illustrative USD per 1M output tokens

def token_cost(prompt_tokens, completion_tokens):
    return (prompt_tokens * INPUT_RATE_PER_M + completion_tokens * OUTPUT_RATE_PER_M) / 1_000_000

traces = [
    {"id": "tr-1", "session_id": "sess-42", "prompt_name": "rag-qa", "prompt_version": 1},
    {"id": "tr-2", "session_id": "sess-42", "prompt_name": "rag-qa", "prompt_version": 1},
    {"id": "tr-3", "session_id": "sess-42", "prompt_name": "rag-qa", "prompt_version": 2},
    {"id": "tr-4", "session_id": "sess-42", "prompt_name": "rag-qa", "prompt_version": 2},
]

observations = [
    {"id": "o1", "trace_id": "tr-1", "type": "span", "name": "retrieve", "latency_ms": 120},
    {"id": "o2", "trace_id": "tr-1", "type": "generation", "name": "answer", "parent_id": "o1",
     "prompt_tokens": 800, "completion_tokens": 150, "latency_ms": 640},
    {"id": "o3", "trace_id": "tr-1", "type": "event", "name": "guardrail_pass", "latency_ms": 0},

    {"id": "o4", "trace_id": "tr-2", "type": "span", "name": "retrieve", "latency_ms": 140},
    {"id": "o5", "trace_id": "tr-2", "type": "generation", "name": "answer", "parent_id": "o4",
     "prompt_tokens": 900, "completion_tokens": 200, "latency_ms": 780},
    {"id": "o6", "trace_id": "tr-2", "type": "event", "name": "guardrail_pass", "latency_ms": 0},

    {"id": "o7", "trace_id": "tr-3", "type": "span", "name": "retrieve", "latency_ms": 110},
    {"id": "o8", "trace_id": "tr-3", "type": "generation", "name": "answer", "parent_id": "o7",
     "prompt_tokens": 600, "completion_tokens": 120, "latency_ms": 520},
    {"id": "o9", "trace_id": "tr-3", "type": "event", "name": "guardrail_pass", "latency_ms": 0},

    {"id": "o10", "trace_id": "tr-4", "type": "span", "name": "retrieve", "latency_ms": 130},
    {"id": "o11", "trace_id": "tr-4", "type": "generation", "name": "answer", "parent_id": "o10",
     "prompt_tokens": 500, "completion_tokens": 100, "latency_ms": 460},
    {"id": "o12", "trace_id": "tr-4", "type": "event", "name": "guardrail_pass", "latency_ms": 0},
]

scores = [
    {"trace_id": "tr-1", "name": "faithfulness", "value": 0.70},
    {"trace_id": "tr-2", "name": "faithfulness", "value": 0.80},
    {"trace_id": "tr-3", "name": "faithfulness", "value": 0.90},
    {"trace_id": "tr-4", "name": "faithfulness", "value": 0.94},
]

trace_summary = []
for tr in traces:
    tid = tr["id"]
    obs = [o for o in observations if o["trace_id"] == tid]
    gen = [o for o in obs if o["type"] == "generation"][0]
    sc = [s["value"] for s in scores if s["trace_id"] == tid and s["name"] == "faithfulness"][0]
    total_ms = sum(o["latency_ms"] for o in obs)
    cost = token_cost(gen["prompt_tokens"], gen["completion_tokens"])
    row = {
        "trace_id": tid,
        "version": tr["prompt_version"],
        "prompt_tokens": gen["prompt_tokens"],
        "completion_tokens": gen["completion_tokens"],
        "total_ms": total_ms,
        "cost_usd": cost,
        "score": sc,
    }
    trace_summary.append(row)
    print(f"{tid} (v{row['version']}): {row['prompt_tokens']} in, {row['completion_tokens']} out, "
          f"{row['total_ms']} ms, cost=${row['cost_usd']:.5f}, score={row['score']:.2f}")

by_ver = {}
for v in sorted({r["version"] for r in trace_summary}):
    rows = [r for r in trace_summary if r["version"] == v]
    tot_cost = sum(r["cost_usd"] for r in rows)
    avg_ms = sum(r["total_ms"] for r in rows) / len(rows)
    avg_score = sum(r["score"] for r in rows) / len(rows)
    by_ver[v] = {"cost": tot_cost, "avg_ms": avg_ms, "avg_score": avg_score}
    print(f"version v{v}: traces={len(rows)}, total_cost=${tot_cost:.5f}, "
          f"avg_ms={avg_ms:.1f}, avg_score={avg_score:.2f}")

cost_drop_pct = (1 - by_ver[2]["cost"] / by_ver[1]["cost"]) * 100
score_gain = by_ver[2]["avg_score"] - by_ver[1]["avg_score"]
latency_drop_pct = (1 - by_ver[2]["avg_ms"] / by_ver[1]["avg_ms"]) * 100
print(f"v2 vs v1: cost_drop={cost_drop_pct:.1f}%, score_gain=+{score_gain:.2f}, latency_drop={latency_drop_pct:.1f}%")
```

Expected output: `v1` totals `$0.00620` at `840.0` ms and `0.75` score; `v2` totals `$0.00396` at `610.0` ms and `0.92` score; cost drops `36.1%`, latency drops `27.4%`, and faithfulness rises `+0.17`.

## Where this shows up in LLMs

Production RAG assistants and multi-step agents mix retrieval calls, tool invocations and several model prompts inside a single user turn. Tracing those runs in Langfuse connects prompt edits directly to downstream token spend and evaluator scores, making it practical to audit regressions before rolling a prompt change out to all traffic.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the Langfuse data model, which observation type is designed specifically for an LLM call that tracks input and output tokens?",
      "options": ["event", "generation", "session", "span"],
      "answer": 1,
      "explain": "A generation stores model-specific fields such as prompt tokens and completion tokens. Spans measure general steps like retrieval, and events mark zero-duration moments."
    },
    {
      "q": "Why does a trace attach a guardrail check as an event rather than a generation?",
      "options": [
        "Events automatically lower token cost",
        "Events cannot belong to a session",
        "Events accept evaluation scores but traces do not",
        "An event records a point-in-time marker with zero duration rather than a token-consuming model call"
      ],
      "answer": 3,
      "explain": "Events mark discrete occurrences such as a guardrail passing or a cache hit without pretending they generated tokens. Scores attach to traces or observations."
    },
    {
      "q": "Using the worked example's illustrative rates ($2/1M input, $8/1M output), what is the total cost of prompt v2 across tr-3 and tr-4?",
      "options": ["$0.00396", "$0.00620", "$0.00216", "$0.00180"],
      "answer": 0,
      "explain": "tr-3 costs $0.00216 and tr-4 costs $0.00180, which sum to $0.00396. $0.00620 is the total for v1, and the other two options are single-trace costs."
    },
    {
      "q": "You roll out a shorter prompt v2 and observe lower cost per trace. What else must you inspect before declaring v2 a win?",
      "options": [
        "Only the guardrail event count",
        "The session_id format",
        "Evaluation scores across a sufficient sample of traces",
        "Whether the trace IDs sort alphabetically"
      ],
      "answer": 2,
      "explain": "A shorter prompt can save tokens while dropping important context and hurting answer quality. Comparing evaluation scores over enough traces checks whether quality held or improved."
    }
  ]
}
```
