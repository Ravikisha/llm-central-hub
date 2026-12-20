---
title: "Observability and tracing"
summary: "Record parent-child spans for every step in an LLM request to locate the critical path, cut tail latency and control trace volume."
---

Aggregate metrics tell you that an LLM endpoint got slower, not which step caused the delay. A single answer often passes through an input guardrail, a vector retriever, a profile lookup, a prompt builder, a model call and an output guardrail. Distributed tracing records each step as a timed span linked to one request identifier, so you can open a slow request and see exactly where the milliseconds went.

Drag left and right in the sketch below to slide the `fetch_user_profile` span from sequential execution into full parallel overlap with `retrieve_docs`. Watch the orange total-latency bar shrink from 900 ms to 815 ms, and notice which bars stay on the critical path.

```p5
// @title Request waterfall: sequential versus parallel spans
// @height 340
// @caption Drag left and right to overlap fetch_user_profile with retrieve_docs.
function sketch(p, size) {
  var overlap = 0;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function updateOverlap() {
    var L = 148, R = p.width - 28;
    overlap = p.constrain(p.map(p.mouseX, L, R, 0, 1), 0, 1);
  }

  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateOverlap();
    }
  };

  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateOverlap();
    }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 148, R = p.width - 28, T = 54, maxMs = 950;
    function X(ms) { return L + (ms / maxMs) * (R - L); }

    var profStart = 18 + (1 - overlap) * 120;
    var branchEnd = Math.max(18 + 120, profStart + 85);
    var buildStart = branchEnd;
    var llmStart = buildStart + 12;
    var outStart = llmStart + 640;
    var totalMs = outStart + 25;

    var spans = [
      { label: "guardrail_in", start: 0, dur: 18, crit: true },
      { label: "retrieve_docs", start: 18, dur: 120, crit: true },
      { label: "fetch_user_profile", start: profStart, dur: 85, crit: profStart + 85 > 138 },
      { label: "prompt_build", start: buildStart, dur: 12, crit: true },
      { label: "llm_generate", start: llmStart, dur: 640, crit: true },
      { label: "guardrail_out", start: outStart, dur: 25, crit: true }
    ];

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var t = 0; t <= 900; t += 150) {
      p.line(X(t), T, X(t), T + 216);
    }

    p.noStroke();
    p.textSize(13);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (var g = 0; g <= 900; g += 150) {
      p.text(g + " ms", X(g), T + 224);
    }

    for (var i = 0; i < spans.length; i++) {
      var s = spans[i];
      var y = T + 10 + i * 34;
      p.noStroke();
      p.fill(20, 24, 31);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(s.label, L - 10, y + 10);

      if (s.label === "llm_generate") {
        p.fill(255, 79, 31);
      } else if (s.crit) {
        p.fill(36, 70, 216);
      } else {
        p.fill(14, 140, 122);
      }
      var bx = X(s.start);
      var bw = Math.max(4, X(s.start + s.dur) - bx);
      p.rect(bx, y, bw, 20, 3);
    }

    p.stroke(255, 79, 31);
    p.strokeWeight(2);
    p.line(X(totalMs), T - 4, X(totalMs), T + 216);

    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.BOTTOM);
    var mode = overlap > 0.98 ? "parallel" : (overlap < 0.02 ? "sequential" : "partial overlap");
    p.text("Total latency: " + Math.round(totalMs) + " ms (" + mode + ")", L, T - 14);
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Overlap: " + Math.round(overlap * 100) + "%  |  cobalt: critical path  |  teal: non-critical  |  orange: model call", 24, p.height - 26);
  };
}
```

## Spans, context and the critical path

A trace is a tree of spans sharing one trace identifier. Every span stores its own span identifier, its parent identifier, a start timestamp, an end timestamp and structured attributes such as model name, token counts, retrieval top-k or cache hit status. Passing the trace and parent identifiers across service boundaries is called context propagation; without it, a retriever service and an inference server write unrelated records that cannot be stitched back together.

When steps run sequentially, total latency is the sum of all span durations. When two or more steps run in parallel behind a fan-out call, the downstream step waits for the slowest sibling. The **critical path** is the longest chain of dependent spans from request start to final response. Cutting time off a non-critical span does not reduce end-to-end latency at all.

In LLM applications, attach model-specific attributes directly to the generation span: prompt token count, completion token count, time to first token, finish reason, prompt version identifier and retrieval document identifiers. Keep raw user prompts out of default span attributes until privacy and retention rules allow it, or store scrubbed hashes instead.

## The formulas

For a single sequential stage followed by two parallel branches $a$ and $b$, then a remaining sequential tail, total duration is:

$$T_{\text{parallel}} = t_{\text{pre}} + \max(t_a, t_b) + t_{\text{tail}}$$

Here $t_{\text{pre}}$ is the duration before the fan-out, $t_a$ and $t_b$ are the durations of the two parallel child spans, and $t_{\text{tail}}$ is the sum of sequential spans after both finish.

Tracing every healthy request at high traffic gets expensive fast. A common compromise keeps every failing request and samples a small fraction of healthy requests:

$$N_{\text{stored}} = N \cdot e + N \cdot (1 - e) \cdot s$$

Here $N$ is total requests per window, $e$ is the fraction of requests that error, and $s$ is the sampling rate for healthy requests. Retaining errors requires tail-based sampling, where a collector buffers a trace briefly until its final status is known.

## The worked example

Consider an illustrative trace for one retrieval-augmented request with six spans:

| Span | Duration (ms) | Sequential start (ms) | Parallel start (ms) |
|---|---|---|---|
| `guardrail_in` | 18 | 0 | 0 |
| `retrieve_docs` | 120 | 18 | 18 |
| `fetch_user_profile` | 85 | 138 | 18 |
| `prompt_build` | 12 | 223 | 138 |
| `llm_generate` | 640 | 235 | 150 |
| `guardrail_out` | 25 | 875 | 790 |

1. **Sequential total.** Adding all six durations gives $18 + 120 + 85 + 12 + 640 + 25 = 900$ ms.
2. **Parallel total.** Running `retrieve_docs` and `fetch_user_profile` together replaces $120 + 85 = 205$ ms with $\max(120, 85) = 120$ ms. Total latency drops to $815$ ms, saving 85 ms (9.4%).
3. **Where optimization works.** In the parallel trace, `llm_generate` accounts for $640 / 815 = 0.785$ (78.5%) of total latency. Speeding up `fetch_user_profile` from 85 ms to 20 ms leaves the total at 815 ms because `retrieve_docs` still takes 120 ms. Shaving 200 ms off `llm_generate` cuts total latency straight down to 615 ms.
4. **Trace volume.** At 10,000 requests per hour with a 2% error rate, keeping 100% of errors yields 200 error traces. Sampling 5% of the remaining 9,800 healthy requests yields 490 healthy traces, for 690 stored traces per hour. That reduces trace volume by 93.1% while keeping every failure available for inspection.

## Code

The script below reproduces the sequential and parallel critical paths, both optimization checks and the sampling calculation.

```python
spans_seq = [
    ("guardrail_in", 0, 18),
    ("retrieve_docs", 18, 120),
    ("fetch_user_profile", 138, 85),
    ("prompt_build", 223, 12),
    ("llm_generate", 235, 640),
    ("guardrail_out", 875, 25),
]

seq_total = max(start + dur for _, start, dur in spans_seq)

branch_end = 18 + max(120, 85)
spans_par = [
    ("guardrail_in", 0, 18),
    ("retrieve_docs", 18, 120),
    ("fetch_user_profile", 18, 85),
    ("prompt_build", branch_end, 12),
    ("llm_generate", branch_end + 12, 640),
    ("guardrail_out", branch_end + 12 + 640, 25),
]

par_total = max(start + dur for _, start, dur in spans_par)
saved_ms = seq_total - par_total
print("seq_total_ms", seq_total)
print("par_total_ms", par_total)
print("saved_ms", saved_ms)
print("saved_pct", round(saved_ms / seq_total, 3))
print("llm_share_par", round(640 / par_total, 3))

# Optimizing a non-critical sibling saves nothing
opt_profile_total = 18 + max(120, 20) + 12 + 640 + 25
opt_llm_total = par_total - 200
print("opt_profile_total_ms", opt_profile_total)
print("opt_llm_total_ms", opt_llm_total)

# Keep 100% of error traces and 5% of healthy traces
reqs_per_hour = 10000
err_rate = 0.02
healthy_sample_rate = 0.05
error_traces = int(reqs_per_hour * err_rate)
healthy_traces = int(reqs_per_hour * (1 - err_rate) * healthy_sample_rate)
stored_traces = error_traces + healthy_traces
print("error_traces", error_traces)
print("healthy_traces", healthy_traces)
print("stored_traces", stored_traces)
print("volume_reduction", round(1 - stored_traces / reqs_per_hour, 3))
```

Expected output: `seq_total_ms 900`, `par_total_ms 815`, `saved_ms 85`, `saved_pct 0.094`, `llm_share_par 0.785`, `opt_profile_total_ms 815`, `opt_llm_total_ms 615`, `error_traces 200`, `healthy_traces 490`, `stored_traces 690`, and `volume_reduction 0.931`.

## Where this shows up in LLMs

Agentic and retrieval-augmented LLM apps call tools, rerankers and multiple model turns inside one user message. Without parent-child spans, a slow multi-step agent looks like a single opaque timeout. Tracing lets engineers attribute both latency and token spend to each step, spot redundant tool loops and keep every failing trace without paying to store millions of routine ones.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the parallel worked example, why does reducing fetch_user_profile from 85 ms to 20 ms leave total latency at 815 ms?",
      "options": [
        "Guardrails run after the user profile fetch",
        "retrieve_docs runs in parallel and still takes 120 ms, so it sets the branch completion time",
        "llm_generate expands automatically to fill the saved time",
        "Tracing adds 65 ms of collector overhead"
      ],
      "answer": 1,
      "explain": "Because both spans run in parallel, prompt_build waits for max(120, 20) = 120 ms. Making a non-critical sibling faster does not shorten the critical path."
    },
    {
      "q": "What is required to retain 100% of error traces while sampling only 5% of healthy traces?",
      "options": [
        "Disable context propagation between services",
        "Drop every span shorter than 50 ms",
        "Tail-based sampling, which decides after the trace outcome is known",
        "Randomly pick 5% of requests at the API gateway before they execute"
      ],
      "answer": 2,
      "explain": "Head-based sampling decides before the request finishes, so it drops 95% of errors too. Tail-based sampling waits for the final status before deciding what to store."
    },
    {
      "q": "Which share of total latency belongs to llm_generate in the parallel worked example?",
      "options": [
        "78.5%",
        "45.0%",
        "64.0%",
        "90.0%"
      ],
      "answer": 0,
      "explain": "640 ms divided by 815 ms equals 0.785, or 78.5%. Dividing by 1,000 ms instead of the actual 815 ms total gives the tempting wrong answer of 64.0%."
    },
    {
      "q": "Why must services pass trace and parent span identifiers on outbound calls?",
      "options": [
        "To lower the model's token count",
        "To encrypt user prompts in transit",
        "To bypass rate limits on downstream APIs",
        "To stitch spans from separate services into one request tree"
      ],
      "answer": 3,
      "explain": "Context propagation links child spans created in a retriever or model server back to the parent request trace. Without those identifiers, spans appear as disconnected entries."
    }
  ]
}
```
