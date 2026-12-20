---
title: "System design for AI services"
summary: "Production AI services combine queueing, batching, caching, retrieval and backpressure to meet latency targets without exhausting compute or budget."
---

Serving a standard web page usually takes tens of milliseconds and a small slice of RAM. Serving an LLM is different: requests last seconds, token lengths vary wildly, GPU memory fills quickly with KV cache, and every token costs real money. Good system design connects operating systems, networking, replication and caching into one predictable pipeline.

Read the architecture diagram from left to right. Every request passes a rate limiter before reaching expensive compute. A cache hit returns immediately; a cache miss pulls context from retrieval, joins a bounded queue for dynamic batching, and streams tokens back over an open connection.

```mermaid
flowchart LR
    C["Client"] --> GW["API gateway + rate limit"]
    GW --> CA["Cache (exact / prefix)"]
    CA -->|"hit"| STR["Stream response (SSE)"]
    CA -->|"miss"| RET["Hybrid retrieval"]
    RET --> Q["Bounded request queue"]
    Q --> BAT["Dynamic batcher"]
    BAT --> GPU["Model workers (GPU)"]
    GPU --> STR
    GW -->|"overload"| FB["429 / fallback model"]
```

## The idea

Three traits make AI serving harder to size than typical APIs:

**Variable, long-lived work.** One prompt asks for a ten-word answer; the next triggers a 2,000-token explanation. A single worker cannot estimate exact finish time in advance, so **tail latency** (the 95th or 99th percentile, p95 and p99) degrades much faster than average latency (p50) when load rises.

**Memory-bound concurrency.** Each in-flight generation holds its own KV cache in GPU memory. Once that memory pool fills, adding more concurrent requests causes out-of-memory failures or forces eviction and recomputation. Serving engines therefore place incoming work in a **bounded request queue** and combine compatible prompts using **dynamic batching** (grouping requests to keep GPU cores busy).

**Backpressure and graceful degradation.** When arrival rate exceeds service capacity ($\lambda > \mu$), an unbounded queue grows until every request times out. Healthy gateways apply **backpressure**: they cap queue depth, reject excess traffic early with HTTP 429 or route simpler traffic to a smaller **fallback model**, keeping latency usable for accepted callers.

## The formula

**Little's Law** relates steady-state concurrency, arrival rate and latency regardless of the underlying job-length distribution:

$$
L = \lambda \cdot W
$$

Here $L$ is the average number of requests inside the system, $\lambda$ is the arrival rate (requests per second), and $W$ is the average time a request spends in the system (seconds). If each in-flight request holds $m$ GiB of KV cache and the GPU pool reserves $M$ GiB for KV cache, maximum safe arrival rate is bounded by $\lambda_{\max} \le (M / m) / W$.

For illustrative token-based pricing, the cost of one uncached request with $n_{\text{in}}$ input tokens and $n_{\text{out}}$ output tokens is:

$$
C_{\text{req}} = \frac{n_{\text{in}} \cdot p_{\text{in}} + n_{\text{out}} \cdot p_{\text{out}}}{10^6}
$$

Here $p_{\text{in}}$ and $p_{\text{out}}$ are illustrative prices per million input and output tokens.

## The worked example

Design an illustrative AI assistant handling $\lambda = 20.0$ requests/second. Each uncached request takes $W = 2.5$ s (0.3 s retrieval plus 2.2 s streaming generation) and uses 8,192 tokens of KV cache. Assume 128 KiB per token for illustrative sizing:

$$\text{KV per request} = \frac{8{,}192 \times 128\text{ KiB}}{1{,}024 \times 1{,}024\text{ KiB/GiB}} = 1.0\text{ GiB}$$

By Little's Law, the uncached system holds $L = 20.0 \times 2.5 = 50.0$ concurrent requests, needing **$50.0$ GiB** of KV cache. Suppose the GPU pool only has **$40.0$ GiB** available for KV cache after loading model weights. It can hold at most $40.0$ concurrent requests, capping uncached throughput at $\lambda_{\max} = 40.0 / 2.5 = 16.0$ req/s.

Now add a cache that serves **30%** of requests in $0.05$ s without touching the model:

- Average latency across all requests drops to $0.30 \times 0.05 + 0.70 \times 2.5 = 1.765$ s.
- Arrival rate reaching the model drops to $20.0 \times 0.70 = 14.0$ req/s.
- Model-tier concurrency drops to $14.0 \times 2.5 = 35.0$ requests, using **$35.0$ GiB** of KV cache and fitting inside the $40.0$ GiB budget.

With illustrative prices $p_{\text{in}} = \$1.00$ and $p_{\text{out}} = \$3.00$ per million tokens, a request with 1,500 input and 500 output tokens costs $(1{,}500 \times 1 + 500 \times 3) / 10^6 = \$0.003$. Across $1{,}000{,}000$ monthly requests, caching trims spend from $\$3{,}000.00$ to $\$2{,}100.00$.

Finally, watch what happens during a brief burst on an uncached cluster with capacity $\mu = 16$ req/s. If traffic jumps to $24$ req/s for 5 seconds and then falls to $10$ req/s, the backlog grows by 8 requests every second:

| Time (s) | Arrivals (req/s) | Backlog (requests) | Estimated wait (s) |
|---|---|---|---|
| 1 | 24 | 8 | 0.500 |
| 3 | 24 | 24 | 1.500 |
| 5 | 24 | 40 | 2.500 |
| 6 | 10 | 34 | 2.125 |
| 9 | 10 | 16 | 1.000 |
| 12 | 10 | 0 | 0.000 |

Even though the burst lasts only 5 seconds, the backlog peaks at 40 requests (an extra 2.5 s wait) and takes until second 12, seven seconds after traffic calms down, to drain completely.

## Code

This script reproduces the Little's Law sizing, caching gains, illustrative costs and burst-queue simulation.

```python
lam, w_miss, w_hit = 20.0, 2.5, 0.05
kv_gib_per_req = (8192 * 128) / (1024 * 1024)
kv_budget_gib = 40.0

L_nocache = lam * w_miss
max_conc = kv_budget_gib / kv_gib_per_req
print("kv_gib_per_req:", kv_gib_per_req, "L_nocache:", L_nocache, "max_lam:", max_conc / w_miss)

hit_rate = 0.30
w_avg_cached = hit_rate * w_hit + (1 - hit_rate) * w_miss
lam_model = lam * (1 - hit_rate)
L_model = lam_model * w_miss
print("w_avg_cached:", round(w_avg_cached, 3), "lam_model:", lam_model, "L_model:", L_model)

c_req = (1500 * 1.00 + 500 * 3.00) / 1_000_000
print("cost_per_req:", c_req, "monthly_nocache:", 1_000_000 * c_req, "monthly_cached:", 1_000_000 * (1 - hit_rate) * c_req)

mu = 16
backlog = 0
for sec, arr in enumerate([24] * 5 + [10] * 10, start=1):
    backlog = max(0, backlog + arr - mu)
    if sec in (1, 3, 5, 6, 9, 12):
        print(f"t={sec:2d}s: arr={arr}, backlog={backlog:2d}, wait={round(backlog / mu, 3)}s")
```

## Where this shows up in LLMs

Production inference engines use continuous batching and paged KV-cache management so GPU memory is allocated tightly and requests do not block behind the slowest prompt in a static batch. Above the model tier, LLM gateways tie together everything in this course: non-blocking event loops hold streaming SSE connections, pooled HTTP clients talk to retrieval and model workers, retry logic uses backoff with jitter, caches lower both cost and concurrency, and rate limits enforce backpressure before queues collapse.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Using Little's Law, a service receives 20 requests/second and each request averages 2.5 seconds in the system. How many requests are in flight on average?",
      "options": [
        "8 requests",
        "22.5 requests",
        "50 requests",
        "12.5 requests"
      ],
      "answer": 2,
      "explain": "Little's Law gives L = lambda * W = 20 * 2.5 = 50 concurrent requests on average. Dividing instead of multiplying gives 8, which is the tempting unit error."
    },
    {
      "q": "Why does the 30% cache in the worked example allow the service to fit inside its 40 GiB KV-cache budget?",
      "options": [
        "It shrinks each model weight by 30%",
        "It increases GPU clock speed",
        "It eliminates the need for a request queue",
        "It cuts model-tier arrival rate from 20 to 14 req/s, lowering concurrent KV memory from 50 GiB to 35 GiB"
      ],
      "answer": 3,
      "explain": "Cached hits never allocate KV cache. With 14 req/s reaching the model and W = 2.5 s, active KV cache drops to 35 requests (35 GiB), safely below 40 GiB."
    },
    {
      "q": "In the burst simulation (capacity 16 req/s, burst 24 req/s for 5 seconds, then 10 req/s), why is there still a backlog at second 9?",
      "options": [
        "The 40-request backlog built during the burst drains at only 6 req/s once arrivals fall to 10 req/s",
        "Because capacity dropped to zero after the burst",
        "Because Little's Law forbids queues from emptying",
        "Because caching doubled the backlog"
      ],
      "answer": 0,
      "explain": "At 10 req/s incoming and 16 req/s served, net drain is 6 req/s. Clearing 40 requests takes nearly 7 seconds, finishing at second 12."
    },
    {
      "q": "What is the purpose of backpressure (such as bounded queues and HTTP 429 responses) during a traffic spike?",
      "options": [
        "To let queues grow without limit so no caller sees an error",
        "To protect latency and memory for accepted requests by rejecting excess load early",
        "To skip TLS encryption under heavy load",
        "To increase write amplification in the database"
      ],
      "answer": 1,
      "explain": "Unbounded queues push every caller into timeouts and exhaust memory. Shedding excess load early keeps the service healthy and responsive for requests it can finish."
    }
  ]
}
```
