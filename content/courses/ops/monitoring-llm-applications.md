---
title: "Monitoring LLM applications"
summary: "Track latency percentiles, error rates, token cost per request and sampled quality checks to catch silent degradation in live LLM apps."
---

A classic web service looks healthy when it returns HTTP 200 quickly. An LLM application can return HTTP 200 quickly and still fail its users: it can truncate answers, burn twice as many tokens as expected, or stall on the slowest five percent of prompts. Monitoring LLM applications pairs standard service health metrics with token cost and sampled quality checks.

Drag left and right in the sketch below to change the latency of the slowest request in a batch of 20. Notice how the orange mean line climbs steadily and the cobalt p95 line shifts upward, while the teal p50 (median) line never moves at all.

```p5
// @title How one slow request moves mean, p50 and p95
// @height 330
// @caption Drag left and right to stretch the slowest request from 600 ms to 2400 ms.
function sketch(p, size) {
  var base = [120, 140, 150, 160, 170, 180, 190, 200, 210, 220, 240, 250, 260, 280, 300, 320, 350, 400, 600];
  var tailMs = 1200;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function updateTail() {
    tailMs = p.constrain(Math.round(p.map(p.mouseX, 56, p.width - 24, 600, 2400)), 600, 2400);
  }

  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateTail();
    }
  };

  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateTail();
    }
  };

  function percentile(sorted, q) {
    var k = (q / 100) * (sorted.length - 1);
    var lo = Math.floor(k);
    var hi = Math.ceil(k);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (k - lo);
  }

  p.draw = function () {
    p.background(250, 250, 251);
    var arr = base.concat([tailMs]);
    var sum = 0;
    for (var i = 0; i < arr.length; i++) { sum += arr[i]; }
    var meanVal = sum / arr.length;
    var p50Val = percentile(arr, 50);
    var p95Val = percentile(arr, 95);

    var L = 56, R = p.width - 24, T = 56, B = p.height - 44;
    var yMax = 2500;
    function Y(ms) { return B - (ms / yMax) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 2500; g += 500) {
      p.line(L, Y(g), R, Y(g));
    }

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 2500; g += 500) {
      p.text(g, L - 8, Y(g));
    }

    // Bars
    var step = (R - L) / arr.length;
    for (var j = 0; j < arr.length; j++) {
      var bx = L + j * step + 2;
      var bw = Math.max(4, step - 4);
      var by = Y(arr[j]);
      if (j === arr.length - 1) {
        p.fill(255, 79, 31);
      } else {
        p.fill(110, 118, 129);
      }
      p.rect(bx, by, bw, B - by);
    }

    // Guide lines
    p.strokeWeight(2);
    p.stroke(14, 140, 122);
    p.line(L, Y(p50Val), R, Y(p50Val));
    p.stroke(255, 79, 31);
    p.line(L, Y(meanVal), R, Y(meanVal));
    p.stroke(36, 70, 216);
    p.line(L, Y(p95Val), R, Y(p95Val));

    // Readouts (two rows so labels fit on narrow screens)
    p.noStroke();
    p.textAlign(p.LEFT, p.TOP);
    p.fill(14, 140, 122);
    p.text("p50: " + p50Val.toFixed(1) + " ms", L, 12);
    p.fill(255, 79, 31);
    p.text("Mean: " + meanVal.toFixed(1) + " ms", L + 140, 12);
    p.fill(36, 70, 216);
    p.text("p95: " + p95Val.toFixed(1) + " ms", L, 32);
    p.fill(20, 24, 31);
    p.text("Slowest: " + tailMs + " ms", L + 140, 32);

    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    p.text("20 sorted requests (slowest on the right)", (L + R) / 2, B + 12);
  };
}
```

## Four core signals

Live LLM monitoring focuses on four metrics computed per time window (for example, every minute or hour):

- **Latency percentiles:** report p50 (the typical user) and p95 (the slow tail affecting 1 in 20 requests), not just the average. For streaming responses, split latency into time to first token and total generation time.
- **Error rate:** the fraction of requests that fail: $\text{error rate} = \text{failed} / \text{total}$. Keep operational failures (timeouts, provider errors, malformed structured output) separate from normal policy refusals so alerts reflect real outages.
- **Cost per request in tokens:** log input tokens and output tokens separately. Output tokens require sequential decoding and usually carry a higher cost per token than input tokens. Tracking both catches silent cost spikes caused by longer prompts or verbose outputs.
- **Quality sampling:** you rarely have ground-truth labels in real time, and scoring every live response is expensive. Sample a fraction of traffic, check clear criteria (valid format, grounded facts, complete answer) with human reviewers or a calibrated grader, and track the pass rate over time.

## The percentile formula

Given $n$ sorted latencies $x_0 \le x_1 \le \dots \le x_{n-1}$, linear interpolation computes percentile $q$ by finding the fractional index $k$ and blending its two neighbours:

$$k = \frac{q}{100}(n - 1), \qquad P_q = x_{\lfloor k \rfloor} + (k - \lfloor k \rfloor)\left(x_{\lceil k \rceil} - x_{\lfloor k \rfloor}\right)$$

Here $q$ is the percentile (such as 50 or 95), $n$ is the sample count, $k$ is the zero-based position, and $\lfloor k \rfloor$ and $\lceil k \rceil$ are the floor and ceiling integers around $k$. Different monitoring tools sometimes use a nearest-rank rule instead, which can differ slightly on small windows.

## The worked example

Take 20 illustrative request latencies (in milliseconds), sorted here for clarity:

`120, 140, 150, 160, 170, 180, 190, 200, 210, 220, 240, 250, 260, 280, 300, 320, 350, 400, 600, 1200`

1. **Mean:** the 20 values sum to 5,940 ms, so the mean is $5940 / 20 = 297.0$ ms.
2. **p50 (median):** $k = 0.50 \times 19 = 9.5$. Blending index 9 (220 ms) and index 10 (240 ms) gives $220 + 0.5 \times (240 - 220) = 230.0$ ms.
3. **p95:** $k = 0.95 \times 19 = 18.05$. Blending index 18 (600 ms) and index 19 (1200 ms) gives $600 + 0.05 \times (1200 - 600) = 630.0$ ms. (A nearest-rank tool picks the 19th value directly, 600 ms.)

Now suppose the slowest request jumps by 1,000 ms, from 1,200 ms to 2,200 ms. The total rises to 6,940 ms, so the mean rises by 50 ms to 347.0 ms, and p95 rises by 50 ms to 680.0 ms. Meanwhile p50 stays at 230.0 ms, untouched by the tail spike.

For the other three signals on the same illustrative 20-request window:

- **Errors:** 2 requests failed (1 timeout and 1 invalid JSON output), giving an error rate of $2 / 20 = 0.10$ (10.0%).
- **Token cost:** the window consumed 9,000 input tokens and 3,000 output tokens (12,000 total). Average input is 450.0 tokens per request and average output is 150.0 tokens per request. If output tokens carry an illustrative cost weight of 3 relative to input tokens, each request averages $450 + 3 \times 150 = 900.0$ weighted token units. Notice that output tokens are only 25% of total tokens, yet generate 50% of the weighted cost.
- **Quality sample:** reviewing 20% of the window gives 4 requests. If 3 pass and 1 fails, the pass rate is $3 / 4 = 75.0\%$. A 4-request sample is far too noisy for alerting, because a single extra failure would swing the rate by 25 percentage points; teams aggregate samples across larger windows before acting.

## Code

This script takes the 20 latencies in unsorted order, computes mean, p50 and p95, compares the tail-spike case, and prints the error rate, token cost and quality-sample numbers.

```python
import math

def percentile(values, q):
    s = sorted(values)
    k = (q / 100) * (len(s) - 1)
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)

# Fixed list of 20 illustrative latencies in milliseconds (unsorted)
latencies_ms = [
    200, 1200, 160, 280, 120, 350, 240, 190, 600, 140,
    260, 170, 400, 220, 300, 150, 250, 320, 210, 180,
]

mean_ms = sum(latencies_ms) / len(latencies_ms)
p50_ms = percentile(latencies_ms, 50)
p95_ms = percentile(latencies_ms, 95)
print("count:", len(latencies_ms))
print("total ms:", sum(latencies_ms))
print("mean ms:", round(mean_ms, 1))
print("p50 ms:", round(p50_ms, 1))
print("p95 ms:", round(p95_ms, 1))

# Tail spike: slowest request rises from 1200 ms to 2200 ms
spiked_ms = [2200 if x == 1200 else x for x in latencies_ms]
print("spiked mean ms:", round(sum(spiked_ms) / len(spiked_ms), 1))
print("spiked p50 ms:", round(percentile(spiked_ms, 50), 1))
print("spiked p95 ms:", round(percentile(spiked_ms, 95), 1))

# Error rate, token cost and quality sampling on the 20-request window
n_req = len(latencies_ms)
failed_req = 2  # 1 timeout, 1 malformed JSON
print("error rate:", round(failed_req / n_req, 3))

input_tokens = 9000
output_tokens = 3000
output_weight = 3  # illustrative cost weight per output token vs input token
avg_in = input_tokens / n_req
avg_out = output_tokens / n_req
avg_total = avg_in + avg_out
avg_weighted = avg_in + output_weight * avg_out
out_token_share = avg_out / avg_total
out_cost_share = (output_weight * avg_out) / avg_weighted
print("avg input tokens:", round(avg_in, 1))
print("avg output tokens:", round(avg_out, 1))
print("avg total tokens:", round(avg_total, 1))
print("avg weighted units:", round(avg_weighted, 1))
print("output token share:", round(out_token_share, 3))
print("output weighted cost share:", round(out_cost_share, 3))

sampled_total = 4
sampled_passed = 3
print("quality sample pass rate:", round(sampled_passed / sampled_total, 3))
```

The script prints total 5,940 ms, mean 297.0 ms, p50 230.0 ms, p95 630.0 ms, spiked mean 347.0 ms, spiked p50 230.0 ms, spiked p95 680.0 ms, error rate 0.1, average tokens 450.0 input and 150.0 output (600.0 total), 900.0 weighted units, output token share 0.25, output weighted cost share 0.5, and quality sample pass rate 0.75.

## Where this shows up in LLMs

Production LLM services often combine an upstream model API, retrieval calls and post-processing validators. Each layer can degrade independently: a retrieval slowdown pushes p95 up, a verbose prompt edit raises output tokens per request, and a subtle provider update can lower sampled quality while keeping HTTP status codes green. Watching all four signals together separates speed issues, cost spikes and answer quality drops immediately.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Using linear interpolation on the 20 latencies in the worked example, what are p50 and p95?",
      "options": [
        "297.0 ms and 600.0 ms",
        "220.0 ms and 1200.0 ms",
        "230.0 ms and 630.0 ms",
        "240.0 ms and 680.0 ms"
      ],
      "answer": 2,
      "explain": "At n = 20, p50 uses index 9.5 between 220 and 240 ms (230.0 ms), and p95 uses index 18.05 between 600 and 1200 ms (630.0 ms). 297.0 ms is the mean, and 600.0 ms is the nearest-rank estimate."
    },
    {
      "q": "When the slowest request rises from 1200 ms to 2200 ms, which metric stays unchanged?",
      "options": [
        "The mean latency",
        "The p50 (median) latency",
        "The p95 latency",
        "The total latency sum"
      ],
      "answer": 1,
      "explain": "Only the last value changed, so the middle indices (9 and 10) stay at 220 and 240 ms, keeping p50 at 230.0 ms. Both the mean and p95 increase by 50 ms."
    },
    {
      "q": "In the worked example, output tokens are 25% of total tokens. With an illustrative 3x cost weight on output tokens, what share of weighted cost do they create?",
      "options": [
        "25%",
        "33%",
        "75%",
        "50%"
      ],
      "answer": 3,
      "explain": "Average weighted cost is 450 input units plus 3 times 150 = 450 output units, totaling 900 units. Output tokens account for 450 / 900 = 50% of the weighted cost."
    },
    {
      "q": "Why should error-rate alerts separate timeouts and malformed JSON from normal policy refusals?",
      "options": [
        "Timeouts and invalid outputs indicate system breakage, whereas refusals can be expected behaviour",
        "Policy refusals never count as requests",
        "Timeouts use zero input tokens",
        "Malformed JSON only happens during training"
      ],
      "answer": 0,
      "explain": "Mixing expected refusals into outage alerts creates false alarms or hides real failures. Tracking operational errors and refusal rates separately gives clear signals for each."
    }
  ]
}
```
