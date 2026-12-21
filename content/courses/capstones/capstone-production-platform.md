---
title: "Capstone: production platform"
summary: "Build a local LLM serving gateway with token-bucket rate limiting, circuit-breaker failover, canary SLO burn-rate gates, and latency percentile tracking."
---

A prototype LLM script that answers one prompt cleanly can collapse the moment real users arrive. Traffic bursts exhaust quotas, upstream timeouts hang worker threads, and a bad model or prompt update silently pushes error rates above your service target. In this capstone, you build a self-contained LLM gateway harness that protects backends with a token-bucket rate limiter and a circuit breaker, splits traffic between stable and candidate versions, measures tail latency percentiles, and triggers automatic rollbacks when the error budget burns too fast.

## Platform gateway flow

Read the diagram from left to right. Every incoming request passes tenant rate limiting and input validation before reaching a canary router that sends most traffic to the stable backend and a small slice to the candidate backend. Each backend sits behind a circuit breaker that opens after consecutive failures to stop cascading timeouts. Structured telemetry feeds an SLO gate that promotes healthy candidates or rolls back failing ones automatically.

```mermaid
flowchart LR
    C["Client request"] --> RL["Token-bucket limiter"]
    RL -->|"429 if empty"| R429["Rate-limit response"]
    RL --> CR["Canary router"]
    CR --> SB["Stable backend"]
    CR --> CB["Candidate + breaker"]
    CB -->|"open: fallback"| SB
    SB --> T["Telemetry (p50, p95, p99)"]
    CB --> T
    T --> G["SLO burn-rate gate"]
    G --> D["Promote or rollback"]
```

## Project scope

Build a deterministic Python gateway simulator that runs all reliability guards without needing live external APIs or a container orchestrator. Testing the control plane on recorded request traces makes failure injection and rollback verification repeatable.

Your gateway must:

- Implement a per-tenant token-bucket rate limiter that refills continuously over time up to a fixed capacity and returns `429` when depleted.
- Wrap backend calls in a circuit breaker that opens after a configurable streak of consecutive failures and resets to closed upon recovery.
- Route canary traffic to a candidate slice, track `p50`, `p95`, and `p99` latency percentiles, and compute observed error rate against a declared SLO target.
- Trigger an automated rollback decision whenever the candidate error-budget burn rate exceeds a fixed safety threshold.

Out of scope for this capstone: TLS termination, distributed Redis-backed rate counters across multiple gateway pods, billing invoice generation, and live Kubernetes deployment manifests.

## Milestones

Complete these stages in order and verify each safety guard with unit assertions before moving on.

1. **Token-bucket limiter.** Implement capacity, continuous refill rate, and timestamped admission checks. Test burst exhaustion, rejection before refill completes, and partial remaining tokens after a delayed request.
2. **Circuit breaker.** Track consecutive failures, transition from `closed` to `open` at the failure threshold, and recover back to `closed` on a healthy probe. Confirm callers never block waiting on an open breaker.
3. **Canary telemetry.** Collect request outcomes and latencies separately for `stable` and `candidate` slices. Implement percentile calculation for `p50`, `p95`, and `p99` and check boundary cases on small slices.
4. **Automated SLO rollback gate.** Compute error budget and burn rate from the declared SLO target. Inject a failing candidate trace and verify the gate flips from `promote` to `rollback` automatically.

## Formulas and worked example

A token bucket with capacity $C_{\text{cap}}$ and refill rate $r$ (tokens per second) updates its available balance at arrival time $t$ as:

$$
b(t) = \min\!\big(C_{\text{cap}},\; b(t_{\text{prev}}) + r \cdot (t - t_{\text{prev}})\big)
$$

Here $b(t_{\text{prev}})$ is the token balance after the previous event at time $t_{\text{prev}}$. If $b(t) \ge 1$, the request consumes one token and proceeds; otherwise it is rejected with status `429`.

For a service-level objective $\text{SLO}$ (expressed as a fraction such as $0.99$) over $N_{\text{total}}$ requests with $N_{\text{err}}$ failures, the error budget and burn rate are:

$$
B_{\text{err}} = (1 - \text{SLO}) \cdot N_{\text{total}}, \qquad \text{burn} = \frac{N_{\text{err}} / N_{\text{total}}}{1 - \text{SLO}}
$$

A burn rate of $1.0\times$ consumes the error budget exactly at the allowed pace. Values above the rollback threshold (here $2.0\times$) indicate the candidate is burning its error budget too quickly.

Consider an illustrative token bucket with $C_{\text{cap}} = 5$ requests and refill rate $r = 1.0$ request/second. Seven requests arrive at timestamps `[0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.2]` seconds:

| Request | Time (s) | Decision | Remaining tokens |
|---|---:|---|---:|
| req1 to req5 | 0.0 | `allow` | 4.000 down to 0.000 |
| req6 | 0.5 | `429` | 0.500 |
| req7 | 1.2 | `allow` | 0.200 |

Six requests pass and one is rate-limited (`429`). At $t = 0.5\text{ s}$ only half a token has refilled, so `req6` is rejected without draining the bucket. At $t = 1.2\text{ s}$ the balance reaches 1.200 tokens, so `req7` succeeds and leaves 0.200.

Now inspect an illustrative 200-request canary window with target $\text{SLO} = 99.0\%$ (allowed error rate $1.0\%$, giving a window error budget of 2.0 errors) and burn-rate rollback limit $2.0\times$:

| Slice | Requests | Errors | Error rate | Burn rate | Gate action |
|---|---:|---:|---:|---:|---|
| Stable | 180 | 1 | 0.56% | 0.56x | baseline |
| Candidate | 20 | 1 | 5.00% | 5.00x | `rollback` |

On the 20-request candidate slice, latencies span 180 ms to 620 ms, yielding `p50 = 240 ms`, `p95 = 480 ms`, and `p99 = 620 ms`. Although the entire 200-request window only suffered 2 errors (within the 2.0-error budget globally), evaluating the candidate slice independently exposes a 5.00% error rate (`5.00x` burn) and triggers `rollback`.

## Evaluation rubric

| Criterion | Meets expectations | Strong submission |
|---|---|---|
| Rate limiting | Token bucket handles bursts, refill, and `429` status accurately | Tests multiple independent tenants and concurrent burst patterns |
| Failure isolation | Circuit breaker opens on repeated errors and recovers cleanly | Includes a half-open probe state and timeout-based cooldown |
| Canary gating | Computes slice error rates, burn rate, and automated rollback | Adds a secondary latency gate using `p95` or `p99` thresholds |
| Telemetry tests | Prints `p50`, `p95`, `p99`, and structured decision logs | Verifies small-sample sensitivity notes alongside gate outcomes |

## What to hand in

Submit a self-contained repository containing:

- The token-bucket limiter, circuit breaker, percentile calculator, and canary SLO gate modules.
- Automated unit tests covering burst rejection, breaker open/close transitions, and rollback triggers.
- A short operational report presenting one healthy promotion trace and one failing rollback trace with latency percentiles and burn rates.

## Common pitfalls and stretch goals

Production platforms fail when guards interact carelessly. The first trap is mixing stable and candidate errors inside one global metric: in the example above, a 10% canary hiding inside 180 healthy requests would look acceptable overall even though candidate traffic is burning error budget at `5.00x`. The second trap is forgetting to cap retries or open a circuit breaker during an upstream outage, turning one slow backend into a retry storm. The third trap is alerting only on mean latency while `p95` and `p99` quietly double for users hitting long generations.

Once the starter assertions pass, try one stretch goal:

- Add a `half_open` cooldown state to the circuit breaker so it probes recovery once before sending full traffic back.
- Enforce per-tenant token-count budgets alongside request-count rate limits so giant prompts cannot starve small users.
- Combine an error-rate rollback gate with a `p95` latency regression threshold and test which rule fires first on slow-but-successful responses.

## Python starter with assertions

This standard-library starter reproduces the token-bucket trace, circuit-breaker state transitions, canary burn-rate rollback check, and candidate latency percentiles.

```python
import math

# Part A: Token-bucket rate limiter (illustrative limits)
class TokenBucket:
    def __init__(self, capacity, refill_per_sec, start_time=0.0):
        self.capacity = float(capacity)
        self.refill_per_sec = float(refill_per_sec)
        self.tokens = float(capacity)
        self.last_t = float(start_time)

    def allow(self, now, cost=1.0):
        elapsed = max(0.0, now - self.last_t)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_sec)
        self.last_t = now
        if self.tokens >= cost:
            self.tokens -= cost
            return True, round(self.tokens, 3)
        return False, round(self.tokens, 3)

bucket = TokenBucket(capacity=5, refill_per_sec=1.0, start_time=0.0)
arrivals = [0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.2]
decisions = []
for i, t in enumerate(arrivals, start=1):
    ok, rem = bucket.allow(t)
    decisions.append((i, t, ok, rem))
    status = "allow" if ok else "429"
    print(f"req{i} t={t:.1f}s -> {status:5s} (remaining={rem:.3f})")

allowed_count = sum(1 for _, _, ok, _ in decisions if ok)
rejected_count = len(decisions) - allowed_count
print(f"bucket summary: allowed={allowed_count} rejected={rejected_count}")

# Part B: Circuit breaker (opens after consecutive failures)
class CircuitBreaker:
    def __init__(self, fail_threshold=3):
        self.fail_threshold = fail_threshold
        self.failures = 0
        self.state = "closed"

    def record(self, ok):
        if ok:
            self.failures = 0
            self.state = "closed"
        else:
            self.failures += 1
            if self.failures >= self.fail_threshold:
                self.state = "open"
        return self.state

cb = CircuitBreaker(fail_threshold=3)
outcomes = [True, False, False, False, True]
states = [cb.record(ok) for ok in outcomes]
print("circuit states:", states)

# Part C: Canary rollout, SLO burn rate, and latency percentiles (illustrative)
SLO_TARGET = 0.99
ALLOWED_ERR = 1.0 - SLO_TARGET
BURN_LIMIT = 2.0

def percentile(values, p):
    ordered = sorted(values)
    idx = max(0, math.ceil(p * len(ordered)) - 1)
    return ordered[min(idx, len(ordered) - 1)]

stable_n, stable_err = 180, 1
cand_n, cand_err = 20, 1

stable_err_rate = stable_err / stable_n
cand_err_rate = cand_err / cand_n
stable_burn = stable_err_rate / ALLOWED_ERR
cand_burn = cand_err_rate / ALLOWED_ERR
total_err_budget = ALLOWED_ERR * (stable_n + cand_n)

cand_lats = [180, 190, 200, 205, 210, 215, 220, 225, 230, 240,
             250, 260, 270, 280, 300, 320, 350, 410, 480, 620]
p50 = percentile(cand_lats, 0.50)
p95 = percentile(cand_lats, 0.95)
p99 = percentile(cand_lats, 0.99)

action = "rollback" if cand_burn > BURN_LIMIT else "promote"
print(f"stable: n={stable_n} err={stable_err} err_rate={stable_err_rate*100:.2f}% burn={stable_burn:.2f}x")
print(f"cand:   n={cand_n} err={cand_err} err_rate={cand_err_rate*100:.2f}% burn={cand_burn:.2f}x action={action}")
print(f"window_error_budget={total_err_budget:.1f} errors")
print(f"cand_latency: p50={p50}ms p95={p95}ms p99={p99}ms")

assert allowed_count == 6 and rejected_count == 1
assert decisions[5][2] is False
assert decisions[6][3] == 0.2
assert states == ["closed", "closed", "closed", "open", "closed"]
assert round(cand_burn, 2) == 5.00
assert action == "rollback"
assert p50 == 240 and p95 == 480 and p99 == 620
print("Production platform starter assertions passed.")
```

## Where this shows up in LLMs

Production LLM API gateways sit between user applications and model backends to enforce per-tenant fairness, isolate failing model regions, and roll out prompt or checkpoint updates safely. Tracking slice-level burn rates and tail percentiles lets teams catch regressions in minutes instead of waiting for user complaints.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the token-bucket worked example (capacity 5, refill 1.0/s), why is req6 rejected at t = 0.5 s while req7 succeeds at t = 1.2 s?",
      "options": [
        "req6 arrived when only 0.500 tokens were available, while req7 arrived after 1.200 tokens had accumulated",
        "The bucket resets to zero every second",
        "req6 exceeded the circuit-breaker limit",
        "Capacity drops from 5 to 1 after a burst"
      ],
      "answer": 0,
      "explain": "At t = 0.5 s, less than 1 full token has refilled so req6 gets 429 without spending tokens. By t = 1.2 s, 1.200 tokens are available, letting req7 pass with 0.200 left."
    },
    {
      "q": "What is the main purpose of opening a circuit breaker after consecutive upstream failures?",
      "options": [
        "To increase the canary traffic percentage",
        "To stop sending requests to a failing backend and prevent cascading timeouts",
        "To reset the tenant's monthly billing counter",
        "To raise p99 latency intentionally"
      ],
      "answer": 1,
      "explain": "An open breaker fails fast or routes to a healthy fallback, protecting callers from waiting on an unresponsive backend."
    },
    {
      "q": "In the canary worked example, why does the SLO gate roll back the candidate even though the full 200-request window only has 2 total errors?",
      "options": [
        "Because the stable slice exceeded 5.00% errors",
        "Because p50 latency reached 620 ms",
        "Because the candidate slice alone has a 5.00% error rate, burning budget at 5.00x the allowed 1.0% pace",
        "Because rollback triggers whenever any single request succeeds"
      ],
      "answer": 2,
      "explain": "Checking the candidate slice separately catches the 1-in-20 failure rate (5.00x burn), which would be masked if averaged into the 180 healthy stable requests."
    },
    {
      "q": "Which latency metric best reveals whether the slowest 5% of candidate requests are stalling?",
      "options": [
        "Mean latency",
        "p50 latency",
        "Token bucket capacity",
        "p95 latency"
      ],
      "answer": 3,
      "explain": "The 95th percentile (p95) marks the threshold exceeded by the slowest 5% of requests. In the worked example, p95 is 480 ms even though p50 is only 240 ms."
    }
  ]
}
```
