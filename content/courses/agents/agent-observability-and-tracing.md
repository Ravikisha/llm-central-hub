---
title: "Agent observability and tracing"
summary: "Traces capture every model and tool call as timed spans so you can find slow steps, broken arguments, and token spikes."
---

When an agent takes ten seconds or gives a wrong answer, a flat log file rarely explains why. Requests interleave, tool outputs feed back into later prompts, and token usage climbs silently across turns. Tracing records every step in a run as a tree of timed spans so you can inspect the exact path the agent took.

Drag left and right across the waterfall below to move the orange cursor through an illustrative support-agent run (`tr-104`). Watch which span is active at that instant, how long it took, and how cumulative token usage jumps on the two model calls.

```p5
// @title Trace waterfall for an illustrative agent run
// @height 340
// @caption Drag or click across the timeline to inspect the active span and running tokens.
function sketch(p, size) {
  var totalMs = 2450;
  var cursorMs = 1080;
  var spans = [
    { name: "agent_run (root)", start: 0, end: 2450, kind: "root", tok: 0 },
    { name: "llm_1", start: 20, end: 670, kind: "llm", tok: 500 },
    { name: "tool_lookup", start: 680, end: 1480, kind: "tool", tok: 0 },
    { name: "tool_policy", start: 1490, end: 1690, kind: "tool", tok: 0 },
    { name: "llm_2", start: 1700, end: 2430, kind: "llm", tok: 1120 }
  ];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateCursor() {
    var L = 138, R = p.width - 24;
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      cursorMs = p.constrain(p.map(p.mouseX, L, R, 0, totalMs), 0, totalMs);
    }
  }
  p.mouseDragged = updateCursor;
  p.mousePressed = updateCursor;
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 138, R = p.width - 24, T = 56, rowH = 42;
    function X(ms) { return L + (ms / totalMs) * (R - L); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var t = 0; t <= 2500; t += 500) {
      var gx = X(Math.min(t, totalMs));
      if (t <= totalMs) { p.line(gx, T - 8, gx, T + spans.length * rowH); }
    }

    var active = spans[0];
    var cumTok = 0;
    for (var i = 0; i < spans.length; i++) {
      var s = spans[i];
      var y = T + i * rowH + 10;
      var bw = Math.max(4, X(s.end) - X(s.start));
      var isHit = cursorMs >= s.start && cursorMs <= s.end;
      if (isHit && i > 0) { active = s; }
      if (s.tok > 0 && cursorMs >= s.end) { cumTok += s.tok; }

      p.noStroke();
      if (s.kind === "root") { p.fill(110, 118, 129); }
      else if (s.kind === "llm") { p.fill(36, 70, 216); }
      else { p.fill(14, 140, 122); }
      p.rect(X(s.start), y, bw, 20, 3);

      if (isHit && i > 0) {
        p.noFill();
        p.stroke(255, 79, 31);
        p.strokeWeight(2);
        p.rect(X(s.start) - 1, y - 1, bw + 2, 22, 4);
      }

      p.noStroke();
      p.fill(isHit && i > 0 ? 20 : 110, isHit && i > 0 ? 24 : 118, isHit && i > 0 ? 31 : 129);
      p.textSize(13);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(s.name, L - 10, y + 10);
    }

    var cx = X(cursorMs);
    p.stroke(255, 79, 31);
    p.strokeWeight(2);
    p.line(cx, T - 12, cx, T + spans.length * rowH + 4);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(cx, T - 12, 8);

    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.CENTER, p.TOP);
    for (var k = 0; k <= 2000; k += 500) { p.text(k + " ms", X(k), T + spans.length * rowH + 8); }
    p.textAlign(p.RIGHT, p.TOP);
    p.text("2450 ms", R, T + spans.length * rowH + 8);

    var dur = active.end - active.start;
    var pct = (100 * dur / totalMs).toFixed(1);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("Time: " + Math.round(cursorMs) + " ms   |   Active: " + active.name + " (" + dur + " ms, " + pct + "%)", L - 118, 22);
    p.fill(36, 70, 216);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text("Tokens finished: " + cumTok, R, 22);
  };
}
```

## Traces, spans, and context

Observability for an agent starts with two identifiers. A **trace ID** links every operation inside a single user request or background run. Inside that trace, each model call, tool call, retrieval lookup, or guardrail check is recorded as a **span**.

A span stores its own span ID, its parent span ID, start and end timestamps, a status (such as `ok` or `error`), and structured key-value attributes. For a model span, typical attributes include input tokens, output tokens, and finish reason. For a tool span, record the tool name, a timeout flag, any retry events, and a concise error code if it fails.

Because every child points to its parent, the collector can rebuild the full execution tree even when spans arrive out of order. That parent-child link also lets you answer questions plain logs cannot: which user request triggered a slow database lookup, and which tool output caused the next model turn to double in length.

## Three signals to track

**Latency breakdown.** Total wall-clock time hides whether the run waited on the model, a slow external API, or your own glue code. A waterfall chart separates each span so the dominant delay stands out right away.

**Token and cost attribution.** In multi-turn agents, each model call usually sends the previous messages and tool outputs again. Tracking tokens per span shows why a late summary turn often costs far more than the opening planning turn.

**Structured failure attribution.** When a run fails, tag where it broke: bad tool selection, invalid arguments rejected by schema validation, a transient timeout, or a downstream service error. Counts by failure category show what to fix first.

## Privacy and sampling

Full prompts and tool outputs often contain private user data or secrets. Redact or hash sensitive fields before exporting spans to storage, and keep retention windows short for raw payloads.

Recording every healthy run gets expensive at high traffic. Many teams use **tail-based sampling**: keep all traces that hit an error or exceed a latency threshold, and store only a small random fraction of fast, normal runs.

## The formula

For a parent span $s$ whose children do not overlap in time, **self time** is the parent duration minus the sum of its direct children:

$$
\text{self}(s) = d(s) - \sum_{c \in \text{children}(s)} d(c), \qquad \text{share}(s) = \frac{d(s)}{d(\text{root})}
$$

Here $d(s)$ is the inclusive duration of span $s$ (end minus start), $\text{children}(s)$ are the direct child spans under $s$, and $d(\text{root})$ is the total duration of the root run. Self time captures orchestration overhead such as prompt formatting, schema checks, and queue waits. When child spans run in parallel, subtract the length of the union of child intervals instead of summing them, or self time can turn negative.

## The worked example

Consider an illustrative two-turn support-agent run (`tr-104`) lasting 2,450 ms from start to finish. All token counts and rates below are illustrative numbers chosen for easy arithmetic: \$0.002 per 1,000 input tokens and \$0.006 per 1,000 output tokens.

| Span | Start–end (ms) | Duration (ms) | Latency share | Tokens (in / out) | Illustrative cost |
|---|---|---:|---:|---|---:|
| `llm_1` | 20–670 | 650 | 26.5% | 420 / 80 | \$0.00132 |
| `tool_lookup` | 680–1,480 | 800 | 32.7% | 0 / 0 | \$0.00000 |
| `tool_policy` | 1,490–1,690 | 200 | 8.2% | 0 / 0 | \$0.00000 |
| `llm_2` | 1,700–2,430 | 730 | 29.8% | 980 / 140 | \$0.00280 |
| `root_self` | overhead | 70 | 2.9% | 0 / 0 | \$0.00000 |

The four child spans add up to $650 + 800 + 200 + 730 = 2{,}380$ ms, leaving $2{,}450 - 2{,}380 = 70$ ms (2.9%) of orchestration overhead in `root`.

Notice the contrast between speed and cost. In latency, `tool_lookup` is the largest slice at 800 ms (32.7%). In cost, the run uses $1{,}400$ input tokens and $220$ output tokens ($1{,}620$ total) for an illustrative total of \$0.00412. The second model call `llm_2` accounts for $\$0.00280 / \$0.00412 = 68.0\%$ of the token cost, even though it takes only 29.8% of the wall-clock time. Adding the lookup results inflated its prompt from 420 to 980 input tokens.

If you want this run faster, cache or speed up `tool_lookup`. If you want it cheaper, trim the tool output before feeding it into `llm_2`.

## Code

This Python script computes every duration, share, self time, token total, and cost figure from the worked example.

```python
# Trace analysis for illustrative run tr-104 (values in ms, tokens, USD)
spans = [
    {"id": "llm_1", "parent": "root", "start": 20, "end": 670, "in_tok": 420, "out_tok": 80, "status": "ok"},
    {"id": "tool_lookup", "parent": "root", "start": 680, "end": 1480, "in_tok": 0, "out_tok": 0, "status": "ok"},
    {"id": "tool_policy", "parent": "root", "start": 1490, "end": 1690, "in_tok": 0, "out_tok": 0, "status": "ok_after_retry"},
    {"id": "llm_2", "parent": "root", "start": 1700, "end": 2430, "in_tok": 980, "out_tok": 140, "status": "ok"},
]
root_start, root_end = 0, 2450
root_dur = root_end - root_start

# Illustrative per-1k-token rates (not a specific provider price)
IN_RATE_PER_1K = 0.002
OUT_RATE_PER_1K = 0.006

child_sum = 0
total_in = 0
total_out = 0
total_cost = 0.0

print("span latency and cost breakdown:")
for s in spans:
    dur = s["end"] - s["start"]
    child_sum += dur
    total_in += s["in_tok"]
    total_out += s["out_tok"]
    cost = (s["in_tok"] / 1000.0) * IN_RATE_PER_1K + (s["out_tok"] / 1000.0) * OUT_RATE_PER_1K
    total_cost += cost
    share_lat = 100.0 * dur / root_dur
    print(f"  {s['id']:>12}: {dur:4d} ms ({round(share_lat, 1):4.1f}%), cost ${round(cost, 5):.5f}")

self_root = root_dur - child_sum
print(f"  {'root_self':>12}: {self_root:4d} ms ({round(100.0 * self_root / root_dur, 1):4.1f}%)")
print("root inclusive ms:", root_dur)
print("child sum ms:", child_sum)
print("total tokens:", total_in + total_out, f"(in={total_in}, out={total_out})")
print("total illustrative cost: $", round(total_cost, 5), sep="")

for s in spans:
    if s["in_tok"] > 0:
        cost = (s["in_tok"] / 1000.0) * IN_RATE_PER_1K + (s["out_tok"] / 1000.0) * OUT_RATE_PER_1K
        print(f"  {s['id']} share of token cost: {round(100.0 * cost / total_cost, 1)}%")

ordered = sorted(spans, key=lambda x: x["start"])
assert all(ordered[i]["end"] <= ordered[i + 1]["start"] for i in range(len(ordered) - 1))
assert self_root == 70
print("checks passed")
```

## Where this shows up in LLMs

Production agent runtimes attach trace and span IDs across every model request, tool execution, and retrieval query so engineers can debug failures end to end. Comparing traces across prompt versions also helps catch silent regressions, such as an extra retry loop or a bloated context window, before users notice higher latency or cost.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the main purpose of passing a parent span ID to each child span?",
      "options": [
        "To let the model skip repeating earlier tokens",
        "To encrypt sensitive arguments inside the log collector",
        "To rebuild the exact call tree inside a trace even if spans arrive out of order",
        "To double the maximum timeout on external tool calls"
      ],
      "answer": 2,
      "explain": "Parent-child links preserve causality inside a single trace ID regardless of delivery order. Encryption, caching, and timeouts are handled separately."
    },
    {
      "q": "In the worked example (tr-104), which span drives the largest share of latency, and which drives the largest share of token cost?",
      "options": [
        "tool_lookup drives latency (32.7%) and llm_2 drives cost (68.0%)",
        "llm_1 drives both latency and cost",
        "tool_policy drives latency and root_self drives cost",
        "llm_2 drives both latency and cost"
      ],
      "answer": 0,
      "explain": "tool_lookup takes 800 ms out of 2,450 ms (32.7%). llm_2 only takes 730 ms (29.8%), yet its larger prompt and output bring it to $0.00280 out of $0.00412 (68.0%)."
    },
    {
      "q": "When can subtracting the sum of child durations from the parent duration give a negative self time?",
      "options": [
        "When the trace contains more than two model calls",
        "When two or more child spans run in parallel and overlap in time",
        "When token counts are omitted from tool spans",
        "When tail-based sampling drops normal traces"
      ],
      "answer": 1,
      "explain": "Overlapping parallel children are double-counted if you sum their durations. Measuring the union of child intervals avoids negative self time."
    },
    {
      "q": "Why do high-traffic agent systems often prefer tail-based sampling over keeping every trace?",
      "options": [
        "Healthy runs cannot produce valid span IDs",
        "It prevents the model from seeing previous tool outputs",
        "It guarantees zero latency on every tool call",
        "It retains all errors and slow runs while limiting storage cost from fast, normal runs"
      ],
      "answer": 3,
      "explain": "Most production runs succeed quickly and look alike. Tail-based sampling keeps the rare failures and outliers that engineers actually need to inspect."
    }
  ]
}
```
