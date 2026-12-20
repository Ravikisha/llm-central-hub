---
title: "Latency SLOs: TTFT and TPOT"
summary: "Serving latency splits into time to first token and time per output token, tracked with tail percentiles to set enforceable SLOs."
---

Average request latency hides what users actually experience when streaming an LLM answer. A response of 100 tokens can finish in 3 seconds and still feel broken if the user stares at a blank screen for 2 seconds before the first word appears, or if the stream freezes mid-sentence. Inference engineers split latency into distinct phases and track tail percentiles against **service-level objectives (SLOs)**.

Drag the two sliders below to adjust **queue wait** and **time per output token (TPOT)** for an illustrative 100-token response with 150 ms of prefill. Watch the timeline bar stretch and see when the request violates either the TTFT target (500 ms) or the TPOT target (35 ms).

```p5
// @title Request streaming timeline and SLO check
// @height 360
// @caption Drag the top slider for queue wait and the bottom slider for TPOT.
function sketch(p, size) {
  var queueMs = 120;
  var prefillMs = 150;
  var tpotMs = 25;
  var nTokens = 100;
  var active = 0;
  var left = 24;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateSlider(which) {
    var right = p.width - 24;
    var f = p.constrain((p.mouseX - left) / (right - left), 0, 1);
    if (which === 1) {
      queueMs = Math.round(f * 700);
    } else if (which === 2) {
      tpotMs = Math.round(15 + f * 45);
    }
  }
  p.mousePressed = function () {
    if (p.mouseX < 0 || p.mouseX > p.width || p.mouseY < 0 || p.mouseY > p.height) { return; }
    if (p.mouseY >= 210 && p.mouseY <= 270) {
      active = 1;
      updateSlider(1);
    } else if (p.mouseY >= 275 && p.mouseY <= 335) {
      active = 2;
      updateSlider(2);
    } else {
      active = 0;
    }
  };
  p.mouseDragged = function () {
    if (active === 1 || active === 2) {
      updateSlider(active);
    }
  };
  p.mouseReleased = function () { active = 0; };
  p.draw = function () {
    p.background(250, 250, 251);
    var right = p.width - 24;
    var barW = right - left;
    var maxMs = 6800;
    var ttft = queueMs + prefillMs;
    var decodeMs = (nTokens - 1) * tpotMs;
    var e2e = ttft + decodeMs;
    var ttftOk = ttft <= 500;
    var tpotOk = tpotMs <= 35;

    function X(ms) { return left + (Math.min(ms, maxMs) / maxMs) * barW; }

    p.noStroke();
    p.textSize(13);
    p.textAlign(p.LEFT, p.CENTER);
    p.fill(20, 24, 31);
    p.text("TTFT: " + ttft + " ms  (SLO <= 500 ms)", left, 32);
    if (ttftOk) { p.fill(14, 140, 122); } else { p.fill(255, 79, 31); }
    p.textAlign(p.RIGHT, p.CENTER);
    p.text(ttftOk ? "TTFT pass" : "TTFT violation", right, 32);

    p.textAlign(p.LEFT, p.CENTER);
    p.fill(20, 24, 31);
    p.text("TPOT: " + tpotMs + " ms  (SLO <= 35 ms)   |   E2E: " + e2e + " ms", left, 58);
    if (tpotOk) { p.fill(14, 140, 122); } else { p.fill(255, 79, 31); }
    p.textAlign(p.RIGHT, p.CENTER);
    p.text(tpotOk ? "TPOT pass" : "TPOT violation", right, 58);

    var barY = 96;
    var barH = 38;
    p.fill(20, 24, 31, 30);
    p.rect(left, barY, barW, barH, 4);

    var qW = X(queueMs) - left;
    var pW = X(ttft) - X(queueMs);
    var dW = X(e2e) - X(ttft);
    if (qW > 0) {
      p.fill(110, 118, 129);
      p.rect(left, barY, qW, barH);
    }
    p.fill(36, 70, 216);
    p.rect(X(queueMs), barY, Math.max(pW, 2), barH);
    if (tpotOk) { p.fill(14, 140, 122); } else { p.fill(255, 79, 31); }
    p.rect(X(ttft), barY, Math.max(dW, 2), barH);

    p.stroke(255, 79, 31);
    p.strokeWeight(2);
    p.line(X(500), barY - 10, X(500), barY + barH + 10);

    p.noStroke();
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Grey: queue  |  Blue: prefill (150 ms)  |  Teal/orange: 99 decode steps  |  Line: 500 ms TTFT SLO", left, barY + barH + 18);

    p.fill(20, 24, 31);
    p.text("Queue wait: " + queueMs + " ms (0 to 700 ms)", left, 214);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(4);
    p.line(left, 244, right, 244);
    p.noStroke();
    p.fill(36, 70, 216);
    p.circle(left + (queueMs / 700) * barW, 244, 14);

    p.fill(20, 24, 31);
    p.text("TPOT: " + tpotMs + " ms/token (15 to 60 ms)", left, 276);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(4);
    p.line(left, 306, right, 306);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(left + ((tpotMs - 15) / 45) * barW, 306, 14);
  };
}
```

## The core latency metrics

Four measurements describe what happens to a streaming request from arrival to completion.

**Time to first token (TTFT)** is the elapsed time from when a request arrives until the first output token is emitted. It includes queue wait, prefill compute over the prompt, and the first token step. High TTFT usually points to long prompts, overloaded prefill capacity, or requests stuck behind a busy queue.

**Time per output token (TPOT)** is the average time between consecutive output tokens after the first one has arrived. It reflects steady-state decode speed: how quickly the text scrolls onto the user's screen. High TPOT usually points to memory-bandwidth saturation, large active batches, or interference from long prefill runs sharing the same GPU.

**Inter-token latency (ITL)** records each individual gap between token $k - 1$ and token $k$. While TPOT summarizes a whole request into one average, ITL catches mid-stream freezes caused by request preemption or a massive unchunked prefill blocking the decode step.

**End-to-end (E2E) latency** measures the full time from request arrival to the final token.

## Indicators, objectives, percentiles, and goodput

Teams organize these measurements into three layers: a **service-level indicator (SLI)** is the metric itself (such as p95 TTFT over a sliding window), a **service-level objective (SLO)** is the internal target on that metric (such as p95 TTFT at or below 500 ms), and a **service-level agreement (SLA)** is the external commitment with users or customers, normally looser than the internal SLO to leave a safety margin.

Always set SLOs on **tail percentiles** rather than averages. Latency distributions skew heavily to the right because of traffic bursts and uneven prompt lengths. The median (**p50**) shows what a typical request sees, while **p95** and **p99** expose the slowest 5% and 1% of requests that drive user frustration.

Finally, raw throughput (requests or tokens per second) treats a late answer as equal to a fast one. **Goodput** counts only the requests per second that satisfy *every* SLO target simultaneously.

## The formulas

For a response with $N \ge 1$ output tokens, the first token takes $\text{TTFT}$, and the remaining $N - 1$ tokens arrive with average spacing $\text{TPOT}$:

$$
L_{\text{E2E}} = \text{TTFT} + (N - 1) \cdot \text{TPOT}
$$

When $N > 1$, rearranging gives the request's average decode pace:

$$
\text{TPOT} = \frac{L_{\text{E2E}} - \text{TTFT}}{N - 1}
$$

Here $L_{\text{E2E}}$, $\text{TTFT}$, and $\text{TPOT}$ are measured in milliseconds (or seconds, consistently), and $N$ is the count of generated output tokens. Note that a small variation exists across benchmarking tools on whether the very first token step is grouped into TTFT or counted separately; using $N - 1$ gaps after token 1 matches the standard streaming stopwatch definition.

Over a measurement window of duration $W$ seconds, goodput is:

$$
\text{Goodput} = \frac{C_{\text{pass}}}{W}
$$

where $C_{\text{pass}}$ is the number of completed requests in the window that passed all latency SLOs (both TTFT and TPOT).

## The worked example

Consider an **illustrative** 10-second window containing 10 streaming requests on an interactive chat endpoint. The internal SLO targets are **TTFT $\le$ 500 ms** and **TPOT $\le$ 35 ms**. Percentiles below use linear interpolation (the default in `numpy.percentile`).

| Request | TTFT (ms) | Tokens $N$ | TPOT (ms) | E2E (ms) | SLO result |
|---|---|---|---|---|---|
| R1 | 180 | 61 | 20.0 | 1380.0 | pass |
| R2 | 210 | 101 | 22.0 | 2410.0 | pass |
| R3 | 240 | 81 | 24.0 | 2160.0 | pass |
| R4 | 260 | 121 | 25.0 | 3260.0 | pass |
| R5 | 290 | 101 | 27.0 | 2990.0 | pass |
| R6 | 310 | 101 | 52.0 | 5510.0 | fail TPOT |
| R7 | 350 | 91 | 29.0 | 2960.0 | pass |
| R8 | 410 | 111 | 32.0 | 3930.0 | pass |
| R9 | 620 | 101 | 44.0 | 5020.0 | fail both |
| R10 | 880 | 101 | 26.0 | 3480.0 | fail TTFT |

Notice how each metric tells a different story:

| Metric | Mean | p50 | p95 | p99 | SLO target |
|---|---|---|---|---|---|
| TTFT (ms) | 375.0 | 300.0 | 763.0 | 856.6 | $\le$ 500 |
| TPOT (ms) | 30.1 | 26.5 | 48.4 | 51.3 | $\le$ 35 |
| E2E (ms) | 3310.0 | 3125.0 | 5289.5 | 5465.9 | — |

If the team tracked only averages, both **mean TTFT (375.0 ms)** and **mean TPOT (30.1 ms)** would look healthy. Yet **p95 TTFT is 763.0 ms** and **p95 TPOT is 48.4 ms**, failing both targets. Three requests violated at least one SLO (R6 on TPOT, R10 on TTFT, and R9 on both), leaving 7 passing requests out of 10. Raw throughput is **1.0 req/s**, whereas **goodput is 0.7 req/s** (70.0% attainment).

Now look at how a single freeze hides inside a passing TPOT. Take a 101-token output ($N - 1 = 100$ inter-token gaps). Suppose 99 gaps take 22.0 ms and one gap stalls for **822.0 ms** while another request runs a long prefill. Total decode time is 3000.0 ms, so **mean TPOT is 30.0 ms** (passing the 35 ms SLO), even though the user suffered a nearly one-second pause (**max ITL = 822.0 ms**).

## Code

This script reproduces the request table, the mean and percentile summaries, goodput, and the hidden ITL stall.

```python
import numpy as np

# (id, ttft_ms, n_output_tokens, tpot_ms) over an illustrative 10-second window
requests = [
    ("R1", 180, 61, 20.0),
    ("R2", 210, 101, 22.0),
    ("R3", 240, 81, 24.0),
    ("R4", 260, 121, 25.0),
    ("R5", 290, 101, 27.0),
    ("R6", 310, 101, 52.0),
    ("R7", 350, 91, 29.0),
    ("R8", 410, 111, 32.0),
    ("R9", 620, 101, 44.0),
    ("R10", 880, 101, 26.0),
]

ttft_slo, tpot_slo, window_s = 500.0, 35.0, 10.0
ttfts = np.array([r[1] for r in requests], dtype=float)
tpots = np.array([r[3] for r in requests], dtype=float)
e2es = np.array([r[1] + (r[2] - 1) * r[3] for r in requests], dtype=float)

good = 0
for (rid, ttft, n, tpot), e2e in zip(requests, e2es):
    ok_ttft, ok_tpot = ttft <= ttft_slo, tpot <= tpot_slo
    good += int(ok_ttft and ok_tpot)
    print(f"{rid:>3}: TTFT={ttft} ms, TPOT={tpot} ms, E2E={round(float(e2e), 1)} ms, pass={ok_ttft and ok_tpot}")

for name, arr in [("TTFT", ttfts), ("TPOT", tpots), ("E2E", e2es)]:
    p50, p95, p99 = [round(float(x), 1) for x in np.percentile(arr, [50, 95, 99])]
    print(f"{name:>4}: mean={round(float(arr.mean()), 1)}, p50={p50}, p95={p95}, p99={p99}")

print("raw throughput:", round(len(requests) / window_s, 2), "req/s")
print("goodput:", round(good / window_s, 2), "req/s", f"({round(good / len(requests) * 100, 1)}%)")

itl_gaps = np.array([22.0] * 99 + [822.0])
print("stall decode_ms:", round(float(itl_gaps.sum()), 1), "mean_TPOT:", round(float(itl_gaps.mean()), 1), "max_ITL:", round(float(itl_gaps.max()), 1))
```

## Where this shows up in LLMs

Different applications set very different SLO pairs. Code autocomplete needs very low TTFT so suggestions keep up with typing, while interactive chat balances moderate TTFT with a TPOT fast enough to exceed human reading pace, and offline summarization cares mainly about total throughput and batch deadlines. Inference benchmarks sweep request arrival rates to map the highest load a cluster can handle before p95 or p99 crosses the SLO line (its maximum goodput). Techniques such as chunked prefill, disaggregated prefill and decode, and priority scheduling all target one piece of this breakdown: cutting queue wait for TTFT, or stopping long prefills from creating max-ITL pauses during decode.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A streaming response emits 101 tokens with TTFT = 210 ms and TPOT = 22 ms. What is its E2E latency?",
      "options": ["2,222 ms", "2,410 ms", "2,432 ms", "2,200 ms"],
      "answer": 1,
      "explain": "After the first token arrives at 210 ms, there are N - 1 = 100 remaining gaps of 22 ms, giving 210 + 100 * 22 = 2,410 ms. Using N = 101 gives the tempting wrong answer of 2,432 ms."
    },
    {
      "q": "Why do inference teams define latency SLOs on p95 or p99 instead of the mean?",
      "options": [
        "Means cannot be computed from streaming responses",
        "Percentiles always produce smaller numbers than means",
        "Means can only be measured in offline batch jobs",
        "Right-skewed spikes hide inside a healthy mean while degrading real user experience"
      ],
      "answer": 3,
      "explain": "In the worked example, mean TTFT (375.0 ms) and mean TPOT (30.1 ms) both look under target, yet p95 TTFT (763.0 ms) and p95 TPOT (48.4 ms) fail their SLOs."
    },
    {
      "q": "In the worked example's 10-second window, why is goodput 0.7 req/s even though raw throughput is 1.0 req/s?",
      "options": [
        "Three requests failed at least one latency SLO target",
        "Only 70% of the prompt tokens fit in the KV cache",
        "The window excluded requests with fewer than 100 output tokens",
        "Goodput divides request count by mean E2E latency"
      ],
      "answer": 0,
      "explain": "Goodput counts only requests meeting all SLOs simultaneously. R6 failed TPOT, R10 failed TTFT, and R9 failed both, leaving 7 passing requests over 10 seconds (0.7 req/s)."
    },
    {
      "q": "A request meets its TPOT SLO of 35 ms with an average of 30.0 ms, yet users report a freeze mid-stream. Which metric best reveals the issue?",
      "options": [
        "Total prompt token count",
        "Raw token throughput per GPU",
        "Max inter-token latency (ITL)",
        "Average GPU utilization"
      ],
      "answer": 2,
      "explain": "TPOT averages out all inter-token gaps, so 99 fast gaps (22 ms) plus one stall (822 ms) still average to 30.0 ms. Max ITL immediately flags the 822 ms pause."
    }
  ]
}
```
