---
title: "OpenTelemetry tracing for LLM walkthrough"
summary: "Build an offline OpenTelemetry-style trace tree with W3C context propagation, token metrics and tail-based export for an LLM pipeline."
---

An LLM answer rarely comes from one service call. A request hits an API gateway, queries a retriever, builds a prompt, and calls a model served by vLLM inside Ray Serve. Without a shared trace format, each service logs its own timestamps and you cannot stitch a slow answer back together. OpenTelemetry provides a vendor-neutral format for traces, metrics and logs, so you can export the same telemetry to tools such as Langfuse for trace inspection and Prometheus for latency and token counters.

Follow the sequence diagram from top to bottom. The gateway creates a trace and passes a W3C `traceparent` header downstream so every child span shares the same `trace_id`. Completed spans flow to an OpenTelemetry collector (via OTLP), which routes full traces to Langfuse and aggregated counts to Prometheus.

```mermaid
sequenceDiagram
    participant U as User
    participant G as "API Gateway"
    participant R as Retriever
    participant V as "vLLM on Ray Serve"
    participant C as "OTLP Collector"
    participant B as "Langfuse / Prometheus"
    U->>G: POST /chat
    G->>R: "search (traceparent)"
    R-->>G: 4 docs
    G->>V: "generate (traceparent)"
    V-->>G: 121 tokens
    G-->>U: final answer
    G->>C: export spans and metrics
    C->>B: traces and histograms
```

## Context propagation and the W3C header

OpenTelemetry connects spans across processes using the W3C `traceparent` header:

`00-<32-hex-trace-id>-<16-hex-span-id>-<flags>`

The first field is the format version (`00`). The `trace_id` stays identical across every span in one user request. The `span_id` belongs to the caller and becomes the downstream span's `parent_id`. The `flags` field (`01` for sampled, `00` for not sampled) signals whether the caller recorded the trace.

Attach structured attributes to each span instead of dumping raw user text into default logs. Useful LLM attributes include `doc_count`, `prompt_tokens`, `completion_tokens` and `ttft_ms` (time to first token).

## Self-time and decode throughput

Two calculations turn raw spans into actionable bottlenecks. First, when child spans run sequentially inside a parent span $p$, the parent's **self-time** exposes uninstrumented overhead such as middleware, serialization, or queueing:

$$t_{\text{self}}(p) = t_{\text{total}}(p) - \sum_{c \in \text{children}(p)} t_{\text{total}}(c)$$

Here $t_{\text{total}}(p)$ is the duration of parent span $p$ and $t_{\text{total}}(c)$ is the duration of each direct child span $c$.

Second, on a streaming generation span, subtract time to first token from total duration to isolate the decode phase:

$$\text{TPS} = \frac{N_{\text{out}} - 1}{(t_{\text{gen}} - t_{\text{ttft}}) / 1000}$$

Here $N_{\text{out}}$ is total completion tokens, $t_{\text{gen}}$ is the generation span duration in milliseconds, and $t_{\text{ttft}}$ is time to first token in milliseconds. Subtracting 1 counts only the tokens emitted *after* the first token arrived.

## The worked example

Consider an illustrative RAG request traced from start to finish with `trace_id` `4bf92f3577b34da6a3ce929d0e0e4736` and root span `00f067aa0ba902b7`:

| Span | Start (ms) | End (ms) | Duration (ms) | Key attributes |
|---|---|---|---|---|
| `handle_request` | 0 | 860 | 860 | `route=/chat` |
| `retrieve_docs` | 15 | 115 | 100 | `doc_count=4` |
| `build_prompt` | 120 | 135 | 15 | `prompt_tokens=620` |
| `llm_generate` | 140 | 840 | 700 | `completion_tokens=121`, `ttft_ms=100` |

The three sequential child spans sum to $100 + 15 + 700 = 815$ ms. That leaves $860 - 815 = 45$ ms of root self-time spent outside the child spans (for example, request parsing and response framing).

For `llm_generate`, the decode phase lasts $700 - 100 = 600$ ms for $121 - 1 = 120$ remaining tokens. Decode throughput is $120 / 0.600 = 200.0$ tokens/s, which is an inter-token latency of $600 / 120 = 5.0$ ms per token.

Alongside individual traces, Prometheus tracks latency histograms across requests using cumulative buckets. For five illustrative requests lasting 420, 680, 860, 1150 and 1840 ms, the buckets record `le=500ms: 1`, `le=1000ms: 3`, `le=2000ms: 5` and `le=+Inf: 5`.

Finally, an OTLP collector can apply tail-based sampling so errors are never dropped. Across 1,000 requests with a 3% error rate and 10% sampling on healthy traffic, it exports 30 error traces and 97 healthy traces, for 127 total traces (an 87.3% volume reduction).

## Code

This standard-library script builds the `traceparent` header, links every span, computes self-time, decode throughput, Prometheus-style histogram buckets, and tail-based export volume with no network calls.

```python
def make_traceparent(trace_id, span_id, sampled=True):
    flags = "01" if sampled else "00"
    return f"00-{trace_id}-{span_id}-{flags}"

def parse_traceparent(header):
    version, trace_id, parent_id, flags = header.split("-")
    return {"version": version, "trace_id": trace_id, "parent_id": parent_id, "flags": flags}

def span(name, trace_id, span_id, parent_id, start_ms, end_ms, status="OK", attrs=None):
    return {
        "name": name,
        "trace_id": trace_id,
        "span_id": span_id,
        "parent_id": parent_id,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "dur_ms": end_ms - start_ms,
        "status": status,
        "attrs": dict(attrs or {}),
    }

trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
root_id = "00f067aa0ba902b7"

header = make_traceparent(trace_id, root_id, sampled=True)
ctx = parse_traceparent(header)
print("traceparent:", header)

spans = [
    span("handle_request", trace_id, root_id, None, 0, 860, attrs={"route": "/chat"}),
    span("retrieve_docs", ctx["trace_id"], "1111111111111111", ctx["parent_id"], 15, 115, attrs={"doc_count": 4}),
    span("build_prompt", ctx["trace_id"], "2222222222222222", ctx["parent_id"], 120, 135, attrs={"prompt_tokens": 620}),
    span(
        "llm_generate",
        ctx["trace_id"],
        "3333333333333333",
        ctx["parent_id"],
        140,
        840,
        attrs={"prompt_tokens": 620, "completion_tokens": 121, "ttft_ms": 100},
    ),
]

root = spans[0]
children = [s for s in spans if s["parent_id"] == root["span_id"]]
child_sum = sum(s["dur_ms"] for s in children)
self_time = root["dur_ms"] - child_sum
all_linked = all(s["trace_id"] == trace_id for s in spans)

llm = next(s for s in spans if s["name"] == "llm_generate")
decode_ms = llm["dur_ms"] - llm["attrs"]["ttft_ms"]
decode_tokens = llm["attrs"]["completion_tokens"] - 1
tps = decode_tokens / (decode_ms / 1000.0)
itl_ms = decode_ms / decode_tokens

print("all_linked_to_trace:", all_linked)
print("root_dur_ms:", root["dur_ms"])
print("child_sum_ms:", child_sum)
print("root_self_time_ms:", self_time)
print("decode_ms:", decode_ms)
print("decode_tokens:", decode_tokens)
print("decode_tps:", round(tps, 1))
print("itl_ms:", round(itl_ms, 2))

# Prometheus-style cumulative histogram buckets for 5 illustrative requests (ms)
latencies = [420, 680, 860, 1150, 1840]
buckets = [500, 1000, 2000]
print("histogram_buckets:")
for b in buckets:
    count = sum(1 for x in latencies if x <= b)
    print(f"  le={b}ms: {count}")
print(f"  le=+Inf: {len(latencies)}")

# Tail-based export volume for 1,000 requests (3% errors, 10% healthy sample)
total_reqs = 1000
err_rate = 0.03
healthy_sample = 0.10
error_traces = int(total_reqs * err_rate)
healthy_traces = round((total_reqs - error_traces) * healthy_sample)
exported = error_traces + healthy_traces
reduction_pct = (1 - exported / total_reqs) * 100.0
print("error_traces:", error_traces)
print("healthy_traces:", healthy_traces)
print("exported_traces:", exported)
print("reduction_pct:", round(reduction_pct, 1))
```

Expected output: `all_linked_to_trace: True`, `child_sum_ms: 815`, `root_self_time_ms: 45`, `decode_ms: 600`, `decode_tokens: 120`, `decode_tps: 200.0`, `itl_ms: 5.0`, buckets `le=500ms: 1`, `le=1000ms: 3`, `le=2000ms: 5`, and `exported_traces: 127` (`87.3%` reduction).

## Where this shows up in LLMs

Production LLM systems combine web gateways, retrieval services, and GPU servers such as vLLM and Ray Serve. Emitting OpenTelemetry spans and Prometheus histograms gives one consistent timeline across services without locking your code to a single backend, so teams can inspect individual slow prompts in Langfuse while alerting on aggregate tail latency and token throughput.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the W3C traceparent header, which field stays identical across every span in a single user request?",
      "options": [
        "trace_id",
        "span_id",
        "parent_id",
        "dur_ms"
      ],
      "answer": 0,
      "explain": "Every span created during the request shares the same 32-hex trace_id so collectors can group them into one tree. Each individual span gets its own unique span_id."
    },
    {
      "q": "In the worked example, why is the root self-time equal to 45 ms?",
      "options": [
        "retrieve_docs took 45 ms longer than expected",
        "llm_generate spent 45 ms waiting on the first token",
        "handle_request lasted 860 ms while its sequential children summed to 815 ms",
        "The OTLP collector dropped 45 ms of logs"
      ],
      "answer": 2,
      "explain": "Self-time is root duration minus the sum of sequential children: 860 - (100 + 15 + 700) = 45 ms. Time to first token was 100 ms, not 45 ms."
    },
    {
      "q": "Why does the decode throughput formula use N_out - 1 in the numerator?",
      "options": [
        "The last token is never logged by vLLM",
        "One token arrived at t_ttft, so only the remaining tokens were generated during the decode interval",
        "Prometheus counters always start at -1",
        "The prompt token count must be subtracted from completion tokens"
      ],
      "answer": 1,
      "explain": "The first completion token arrives at the end of prefill (t_ttft). Subtracting 1 counts only the tokens emitted during the remaining (t_gen - t_ttft) window."
    },
    {
      "q": "Using the worked example's 1,000 requests (3% error rate, 10% healthy sample), how many traces are exported under tail-based sampling?",
      "options": [
        "100 traces",
        "30 traces",
        "130 traces",
        "127 traces"
      ],
      "answer": 3,
      "explain": "There are 30 error traces (all kept) and 970 healthy requests, of which 10% equals 97 traces, giving 127 exported traces total. 130 mistakenly samples 10% of 1,000 instead of 970."
    }
  ]
}
```
