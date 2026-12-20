---
title: "AI backend and API design"
summary: "AI backends handle slow, variable generation through streaming protocols, token-based rate limits, bounded async queues, and idempotent request handling."
---

A typical web API returns a small JSON payload in tens of milliseconds. An LLM endpoint can run for several seconds, generate unpredictable output lengths, and fail halfway through if a client drops its connection. Backend and API design wraps that unpredictable model call inside predictable service contracts.

Drag left and right in the sketch below to change the number of output tokens (from 21 to 221, illustrative). Watch the orange bar for buffered delivery compared with the blue bar for streaming. When total generation time crosses the teal 4.0 s client timeout line, a buffered client receives nothing, while a streaming client has already read most of the answer.

```p5
// @title Streaming versus buffered response timing
// @height 330
// @caption Drag left and right to change output length and see how a 4.0 s timeout affects each mode.
function sketch(p, size) {
  var nTokens = 121;
  var ttft = 0.45;
  var tpot = 0.025;
  var maxSec = 6.0;
  var timeoutSec = 4.0;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    var raw = p.map(p.mouseX, 40, p.width - 40, 21, 221);
    nTokens = Math.round(p.constrain(raw, 21, 221));
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 48, R = p.width - 36, T = 58, B = p.height - 62;
    function X(sec) { return L + (Math.min(sec, maxSec) / maxSec) * (R - L); }
    var total = ttft + (nTokens - 1) * tpot;
    var timedOut = total > timeoutSec;
    var streamed = Math.min(nTokens, Math.floor((timeoutSec - ttft) / tpot) + 1);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var s = 0; s <= maxSec; s++) {
      p.line(X(s), T, X(s), B);
    }
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.CENTER, p.TOP);
    for (s = 0; s <= maxSec; s++) { p.text(s + " s", X(s), B + 8); }
    p.text("Elapsed time from request start", (L + R) / 2, B + 28);

    // Streaming timeline
    var y1 = T + 44;
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("Streaming (first byte at " + ttft.toFixed(2) + " s)", L, y1 - 8);
    p.fill(20, 24, 31, 30);
    p.rect(X(0), y1, X(ttft) - X(0), 28, 3);
    p.fill(36, 70, 216);
    var streamEnd = Math.min(total, maxSec);
    p.rect(X(ttft), y1, Math.max(2, X(streamEnd) - X(ttft)), 28, 3);

    // Buffered timeline
    var y2 = y1 + 88;
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.BOTTOM);
    var bufLabel = timedOut ? "Buffered (times out, 0 tokens delivered)" : "Buffered (first byte at " + total.toFixed(2) + " s)";
    p.text(bufLabel, L, y2 - 8);
    p.fill(20, 24, 31, 30);
    p.rect(X(0), y2, X(Math.min(total, maxSec)) - X(0), 28, 3);
    if (!timedOut) {
      p.fill(255, 79, 31);
      p.rect(X(total) - 8, y2, 8, 28, 2);
    }

    // Timeout marker
    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    p.line(X(timeoutSec), T - 4, X(timeoutSec), B);
    p.noStroke();
    p.fill(14, 140, 122);
    p.textAlign(p.CENTER, p.BOTTOM);
    p.text("4.0 s client timeout", X(timeoutSec), T - 8);

    // Summary header
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Output tokens: " + nTokens + "  |  Total: " + total.toFixed(2) + " s", L, 18);
    p.fill(36, 70, 216);
    p.textAlign(p.RIGHT, p.TOP);
    var deliveredText = timedOut ? "At 4.0 s: " + streamed + " streamed, 0 buffered" : "Both finish before 4.0 s";
    p.text(deliveredText, R, 18);
  };
}
```

## The idea

Three response patterns cover most AI endpoints. Short classification or extraction calls can use standard synchronous HTTP requests. Interactive chat and drafting use **streaming**, where the server sends each chunk as soon as the model produces it. Long tasks such as batch evaluation or archive indexing belong behind an **asynchronous job queue**: the API returns a job identifier right away, workers pull jobs from a bounded queue, and clients poll a status URL or receive a webhook when the job finishes.

**Streaming protocols.** Server-Sent Events (SSE) push one-way text events over ordinary HTTP, work cleanly through standard load balancers, and suit token streaming well. WebSockets keep a two-way socket open, which fits interactive voice or live sessions where client audio and server responses travel at the same time.

**Token-based rate limits.** Request-per-minute limits treat a 20-token prompt and a 4,000-token prompt as equal work. AI gateways enforce limits in tokens per minute using a **token bucket**. The bucket holds up to a maximum burst capacity and refills at a steady rate. Requests larger than the remaining balance receive an HTTP 429 error with a retry wait hint, protecting downstream GPUs from queue collapse.

**Idempotency, cancellation, and validation.** Networks drop packets, so clients retry requests. Without an **idempotency key** (a unique request identifier stored alongside the final status), a retry of a completed call charges the caller twice and repeats side effects. Failed rate-limit rejections are not cached as successes, so the client can safely retry with the same key after waiting. On the streaming path, the backend should propagate client disconnects so the inference engine stops decoding tokens nobody will read.

## The formula

For a single generation call, total end-to-end latency breaks into two parts:

$$
T_{\text{total}} = T_{\text{TTFT}} + (N - 1) \cdot T_{\text{TPOT}}
$$

Here $T_{\text{TTFT}}$ is time to first token (queue wait plus prompt prefill, in seconds), $N$ is the total number of generated tokens, and $T_{\text{TPOT}}$ is time per output token (seconds between consecutive tokens). A buffered client waits $T_{\text{total}}$ to see anything, whereas a streaming client starts displaying text at $T_{\text{TTFT}}$.

For token-bucket admission control, the available token balance at time $t$ is:

$$
b(t) = \min\!\left(B,\; b(t_0) + r \cdot (t - t_0)\right)
$$

Here $B$ is the bucket capacity (maximum burst), $b(t_0)$ is the balance left after the previous checked request at time $t_0$, and $r$ is the refill rate in tokens per second. A request costing $c$ tokens is admitted when $b(t) \ge c$, reducing the balance to $b(t) - c$. Otherwise, the gateway rejects it with wait time $(c - b(t)) / r$ seconds.

## The worked example

All numbers below are illustrative.

**Streaming versus buffered.** Suppose $T_{\text{TTFT}} = 0.45\text{ s}$ and $T_{\text{TPOT}} = 0.025\text{ s/token}$. For $N = 121$ tokens:

- Total latency is $0.45 + 120 \times 0.025 = 3.45\text{ s}$.
- A streaming client sees its first token at $0.45\text{ s}$, which is $3.45 / 0.45 = 7.667$ times sooner than a buffered client.
- If the request grows to $N = 161$ tokens, total latency reaches $4.45\text{ s}$. Under a $4.0\text{ s}$ client timeout, the buffered call returns $0$ tokens, while streaming delivers $142$ tokens before time runs out.

**Token bucket and idempotency.** Configure a bucket with capacity $B = 1{,}000$ tokens and refill rate $r = 200$ tokens/second (12,000 tokens per minute), starting full at $b(0) = 1{,}000$:

| Time | Key | Cost | Refilled | Available | Outcome | Remaining |
|---|---|---|---|---|---|---|
| 0.0 s | req-1 | 400 | 0 | 1,000 | 200 OK | 600 |
| 0.5 s | req-2 | 500 | 100 | 700 | 200 OK | 200 |
| 1.0 s | req-3 | 450 | 100 | 300 | 429 Too Many Requests | 300 |
| 2.0 s | req-3 | 450 | 200 | 500 | 200 OK | 50 |
| 2.2 s | req-1 | 400 | cached | unchanged | cached 200 OK | 50 |

At $t = 1.0\text{ s}$, `req-3` needs $450$ tokens but only $300$ are available, so the gateway returns HTTP 429 with a minimum retry wait of $(450 - 300) / 200 = 0.75\text{ s}$. Because `req-3` was rejected, its key is not stored as completed. The retry at $t = 2.0\text{ s}$ finds $500$ tokens available and succeeds with $50$ remaining. When a delayed duplicate of `req-1` arrives at $t = 2.2\text{ s}$, the gateway returns the cached result without deducting tokens again.

## Code

This Python block reproduces every timing value, timeout outcome, bucket transition, and idempotent retry check above.

```python
# Part A: Streaming vs buffered latency (illustrative)
ttft = 0.45       # seconds (queue wait + prompt prefill)
tpot = 0.025      # seconds per output token
n_tokens = 121    # generated tokens

total_time = ttft + (n_tokens - 1) * tpot
speedup = total_time / ttft

print("Part A: streaming vs buffered")
print("  TTFT (s):", round(ttft, 3))
print("  total latency (s):", round(total_time, 3))
print("  first-byte ratio (total / TTFT):", round(speedup, 3))

timeout_s = 4.0
for n in (41, 121, 161, 201):
    t = ttft + (n - 1) * tpot
    buffered = 0 if t > timeout_s else n
    streamed = min(n, int((timeout_s - ttft) / tpot) + 1)
    print(f"  n={n}: total={round(t, 3)}s, buffered_at_4s={buffered}, streamed_at_4s={streamed}")

# Part B: Token-bucket admission control + idempotency (illustrative)
capacity = 1000
refill_rate = 200  # tokens per second
balance = capacity
last_t = 0.0
seen = {}

requests = [
    (0.0, "req-1", 400),
    (0.5, "req-2", 500),
    (1.0, "req-3", 450),
    (2.0, "req-3", 450),
    (2.2, "req-1", 400),
]

print("\nPart B: token bucket + idempotency")
for t, key, cost in requests:
    if key in seen:
        print(f"  t={t:.1f}s {key}: cached ({seen[key]}), balance={round(balance, 1)}")
        continue
    elapsed = t - last_t
    balance = min(capacity, balance + refill_rate * elapsed)
    last_t = t
    if balance >= cost:
        balance -= cost
        seen[key] = "200 OK"
        print(f"  t={t:.1f}s {key} (cost {cost}): 200 OK, remaining={round(balance, 1)}")
    else:
        wait_s = (cost - balance) / refill_rate
        print(
            f"  t={t:.1f}s {key} (cost {cost}): 429 Too Many Requests, "
            f"available={round(balance, 1)}, retry_after={round(wait_s, 3)}s"
        )
```

## Where this shows up in LLMs

Hosted model APIs and internal inference gateways stream token deltas over SSE, return usage metadata once the final chunk arrives, and enforce both request-per-minute and token-per-minute limits. Production gateways also validate prompt sizes against the model context window before queuing work, cap queue depth so overload fails fast instead of timing out every caller, and expose request IDs for tracing slow calls across retries.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why do AI gateways prefer Server-Sent Events (SSE) over buffered JSON responses for interactive chat?",
      "options": [
        "SSE removes the need for rate limiting",
        "Clients see tokens starting at TTFT instead of waiting for the full generation time",
        "SSE reduces the number of tokens the model generates",
        "Buffered JSON cannot carry UTF-8 text"
      ],
      "answer": 1,
      "explain": "Streaming delivers the first chunk as soon as prompt prefill finishes, cutting perceived wait time and delivering partial progress before strict client timeouts trigger. It does not skip rate limits or shrink model output."
    },
    {
      "q": "In the worked example, why is req-3 rejected at t = 1.0 s and how long must the client wait at minimum?",
      "options": [
        "Bucket is empty; wait 2.25 s",
        "Idempotency key collided; wait 1.00 s",
        "Only 300 tokens are available for a 450-token request; wait 0.75 s",
        "Output exceeds the 4.0 s client timeout; wait 0.45 s"
      ],
      "answer": 2,
      "explain": "After req-2 leaves 200 tokens at t = 0.5 s, 0.5 s of refill at 200 tokens/s brings the balance to 300. The 150-token shortfall takes 150 / 200 = 0.75 s to refill."
    },
    {
      "q": "What happens in the worked example when a duplicate copy of req-1 arrives at t = 2.2 s?",
      "options": [
        "The gateway returns the cached 200 OK result and leaves the balance at 50",
        "The gateway charges another 400 tokens and triggers HTTP 429",
        "The gateway resets the token bucket to full capacity",
        "The gateway cancels req-3"
      ],
      "answer": 0,
      "explain": "Because req-1 succeeded earlier, its idempotency key is cached. Returning the stored outcome avoids double-charging the caller or duplicating side effects."
    },
    {
      "q": "When is an asynchronous job queue with polling or webhooks a better fit than streaming?",
      "options": [
        "When the client needs word-by-word chat updates under one second",
        "When the prompt has fewer than 50 tokens",
        "When the API only accepts GET requests",
        "When a batch job runs for minutes and does not need live token display"
      ],
      "answer": 3,
      "explain": "Long-running batch jobs risk dropped HTTP connections if held open for minutes. Returning a job ID and letting workers process the queue safely separates request acceptance from completion."
    }
  ]
}
```
