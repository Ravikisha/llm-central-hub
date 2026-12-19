---
title: "Observability and drift"
summary: "Record what each request did, summarise it as metrics, and compare recent inputs and outputs with a reference window to catch drift before users do."
---

A model service can work well on the day it launches and get worse without anyone changing the code. Users start asking different questions, a provider updates a model, or an upstream tool changes its output format. Observability is the habit of recording enough about each request that you can see these changes. Drift is the name for a change in the data or the behaviour over time.

The diagram shows how one request leaves three kinds of record behind, and how a drift check reads them.

```mermaid
flowchart LR
    R["Incoming request"] --> L["Log: one record per request"]
    L --> M["Metrics: counts and percentiles per window"]
    L --> T["Trace: timed steps for one request"]
    M --> D["Drift check against a reference window"]
    D -->|distance above threshold| A["Alert a person"]
    D -->|distance normal| OK["No action"]
```

## Logs, metrics and traces

A log is one structured record per request. It holds the time, the model name, input and output token counts, latency, status and the reason for any error. Be careful with raw user text in logs. Store it only after a privacy review.

A metric is a number summarised over a time window, such as request count, error rate, or token totals. Latency is usually reported as percentiles. The p50 is the median, the value half of requests beat. The p95 is the value 95 percent of requests come in under, and the p99 is the slow tail. Averages hide the tail, because a few very slow requests move the mean only a little, while the p99 shows them directly.

A trace follows one request through its steps: retrieval, the model call, any tool call. Each step is a span with a start time and a duration. The trace answers the question "where did the time go?" for a single slow request.

## Input drift and output drift

Input drift means the requests change. Their length, language or topic mix shifts. Output drift means the answers change. Their length, refusal rate or label distribution shifts. Both can happen with no code change at all.

You usually cannot see whether each answer was correct in production, because the correct answer is not known at the time. So a common approach is to compare distributions of things you can observe, such as request length, against a reference window. A reference window is a past period you judged to be normal. The current window is the recent period you are checking.

## A simple drift check

Bin the feature into a few ranges, then turn the counts into shares that add up to 1. A histogram of shares is the simplest comparison. To compare a reference histogram $p$ with a current histogram $q$, use the total variation distance:

$$\mathrm{TVD}(p, q) = \frac{1}{2} \sum_{i} \left| p_i - q_i \right|$$

Here $p_i$ is the share of reference requests in bin $i$, $q_i$ is the share of current requests in bin $i$, and the bars mean absolute value. The distance is 0 when the two histograms are identical and 1 when they share no mass at all. The factor one half keeps it on that scale.

## The worked example

Take two windows of 8 requests each, measured in tokens. The reference window has lengths 40, 62, 75, 120, 88, 45, 160 and 95. The current window has lengths 180, 200, 130, 75, 210, 160, 90 and 175. These numbers are illustrative. Use three bins: under 100, 100 to 149, and 150 and up.

The reference window has 6, 1 and 1 requests in the three bins. Its shares are 0.75, 0.125 and 0.125. The current window has 2, 1 and 5 requests, so its shares are 0.25, 0.125 and 0.625.

The absolute differences are $|0.75 - 0.25| = 0.5$, $|0.125 - 0.125| = 0$ and $|0.125 - 0.625| = 0.5$. They sum to 1.0, and half of that is 0.5. The total variation distance is 0.5. The mean length also moved from about 85.6 to 152.5 tokens, which matches the shift in the histogram.

Notice the small window. Each request is worth 0.125 of a share, so moving one request into a different bin changes the distance by 0.125. A distance that large can come from a single request, which is a warning about how to set thresholds.

Latency gets a percentile. For the ten latencies 120, 135, 150, 160, 180, 210, 240, 260, 300 and 450 milliseconds, the median is 195 ms. The p95, using linear interpolation between the two values around position 0.95 times 9, is 382.5 ms. Other tools use slightly different percentile definitions, so expect small differences between systems.

```python
import math
import statistics

# Illustrative request lengths in tokens, for two windows of 8 requests
reference = [40, 62, 75, 120, 88, 45, 160, 95]
current = [180, 200, 130, 75, 210, 160, 90, 175]

# Three bins: under 100, 100 to 149, and 150 and up
edges = [0, 100, 150, float("inf")]
labels = ["under 100", "100 to 149", "150 and up"]

def histogram(values):
    counts = [0] * len(labels)
    for v in values:
        for i in range(len(labels)):
            if edges[i] <= v < edges[i + 1]:
                counts[i] += 1
                break
    return [c / len(values) for c in counts]

def total_variation(p, q):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))

ref_shares = histogram(reference)
cur_shares = histogram(current)
print("reference shares", [round(x, 3) for x in ref_shares])
print("current shares", [round(x, 3) for x in cur_shares])
print("total variation distance", round(total_variation(ref_shares, cur_shares), 3))
print("mean length", statistics.mean(reference), statistics.mean(current))

def p95(values):
    s = sorted(values)
    k = 0.95 * (len(s) - 1)
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)

latency_ms = [120, 135, 150, 160, 180, 210, 240, 260, 300, 450]
print("p50 latency ms", statistics.median(latency_ms))
print("p95 latency ms", round(p95(latency_ms), 1))
```

Expected output: reference shares `[0.75, 0.125, 0.125]`, current shares `[0.25, 0.125, 0.625]`, total variation distance 0.5, mean length 85.625 and 152.5, p50 195 ms, and p95 382.5 ms.

## Alerting thresholds and false alarms

An alert should fire when something needs a person. A threshold on the distance is the simplest rule. Choose it from history rather than from a guess. Measure the distance between normal windows, and set the alert above the range you normally see. Require the breach to persist for several windows before paging anyone.

False alarms come from predictable sources. Small windows are noisy, as the example shows. Weekday and weekend traffic differ, so a comparison across them will fire every weekend. A planned launch also changes the inputs on purpose. Alerts that fire too often get ignored, which is worse than no alert. A drift check should send a person to investigate. Latency and error-rate alerts, which users feel directly, are usually the ones to page on.

## Where this shows up in LLMs

Language model services change under you. A provider can update a model, your team can edit a prompt, and users can change how they write. Each of these shifts inputs or outputs, and the logs are how you notice. Token counts also drive cost, so they belong in the same dashboard as latency. Watching both the input mix and the output mix is the practical way to tell whether a change in quality came from the users or from the system.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A team sees request lengths shift toward longer prompts, while the model and the code have not changed. Which kind of drift is this?",
      "options": [
        "Output drift, because the answers are longer",
        "Input drift, because the requests changed",
        "Latency drift, because the p99 went up",
        "Model drift, because the provider was not told"
      ],
      "answer": 1,
      "explain": "The inputs changed, so this is input drift. Output drift is a change in the answers, such as length or refusal rate. A rise in latency may follow, but it is a metric, not the drift itself."
    },
    {
      "q": "Using the worked example, what is the total variation distance between the reference and current windows?",
      "options": [
        "0.125",
        "0.25",
        "0.5",
        "1.0"
      ],
      "answer": 2,
      "explain": "The absolute share differences are 0.5, 0 and 0.5. Their sum is 1.0, and half of that is 0.5. The 1.0 is the sum before the factor one half, which is the tempting wrong answer."
    },
    {
      "q": "In an 8-request window, moving one request into another bin changes the distance by 0.125. What does this imply about alert thresholds?",
      "options": [
        "A threshold near 0.125 can fire on a single request, so small windows need care",
        "Thresholds should always be exactly zero",
        "Windows of 8 requests are large enough to trust any threshold",
        "The distance cannot change when one request moves"
      ],
      "answer": 0,
      "explain": "One request is worth 1/8, which is 0.125, of a share. A threshold close to that value reacts to noise. Use bigger windows or a threshold set from the normal range of the distance."
    },
    {
      "q": "For the ten latencies in the worked example, what is the p95 using linear interpolation?",
      "options": [
        "195 ms",
        "300 ms",
        "450 ms",
        "382.5 ms"
      ],
      "answer": 3,
      "explain": "195 ms is the median, or p50. The p95 sits 55 percent of the way from the 300 ms value to the 450 ms value, which gives 382.5 ms."
    }
  ]
}
```
