---
title: "Capstone: model router"
summary: "Build a policy-driven model router that balances quality, latency, and cost across small and large models using held-out evaluation and fallback guards."
---

Sending every request to the largest available model wastes budget and adds latency on easy prompts. Sending every request to a small model saves money until difficult or high-risk requests fail quietly. In this capstone, you build a model router that chooses between a small model and a large model using a declared policy, enforces safety overrides, and measures the full quality-cost-latency frontier on held-out data.

## Routing pipeline

Read the diagram from left to right. Each incoming request enters a feature extractor that measures signals available before generation, such as prompt length, intent category, and risk flags. The policy engine applies safety overrides first and a score threshold $\tau$ second, dispatching to either the small model or the large model. An optional fallback path checks the small model's output confidence and escalates once to the large model if needed. Every decision writes telemetry for evaluation.

```mermaid
flowchart LR
    R["Incoming request"] --> F["Features (length, intent, risk)"]
    F --> P["Policy engine (override, tau)"]
    P --> S["Small model"]
    P --> L["Large model"]
    S --> V["Confidence / verifier check"]
    V -->|"escalate (max 1)"| L
    V -->|"accept"| T["Response + telemetry"]
    L --> T
```

## Project scope

Build a local Python routing harness that evaluates routing policies over pre-recorded outputs from two generic model tiers: a small model and a large model. Pre-recording both models' outputs, pass/fail grades, and latencies on the same dataset lets you sweep policies and verify guardrails deterministically without paying repeated API costs.

Your router must:

- Compare against three fixed baselines: always-small, always-large, and an oracle upper bound (picking the cheapest model that actually succeeds on each item).
- Support both an upfront routing policy (predicting before calling a model) and a cascading fallback policy (calling small first, then escalating once to large when confidence falls short).
- Enforce a hard safety override that routes high-risk or critical requests directly to the large model regardless of the router score.
- Report quality, mean unit cost, cost savings relative to always-large, mean latency, p95 tail latency, small-model fraction, and escalation count.

Out of scope for this capstone: live traffic splitting in production, fine-tuning a new routing model on GPU clusters, and multi-hop agent loops. Keeping scoring simple (for example, a lightweight linear scorer or rule-based estimator fit on a separate calibration split) keeps errors inspectable.

## Milestones

Complete these steps in order and lock your held-out test set before tuning any threshold.

1. **Frozen dataset and baseline logs.** Collect at least 40 requests spanning easy, hard, and critical categories. Save both models' pass/fail grades, unit costs, and latencies under unique item IDs, and split them into calibration and held-out test sets.
2. **Feature extractor and scorer.** Compute a predicted probability `p_small` that the small model will pass each item, using only prompt-time features. Fit or calibrate the scorer on the calibration split only.
3. **Policy engine and guardrails.** Implement upfront routing, cascading with a one-retry cap, and a critical-intent override. Log a reason code (`critical_override`, `above_tau`, `below_tau`, or `escalated`) for every request.
4. **Frontier sweep and test evaluation.** Sweep $\tau$ on the calibration split to inspect quality versus cost savings and p95 latency. Choose one operating point that meets a declared quality floor, freeze it, and report final results on the untouched test split.

## Formulas and worked example

For an upfront router over $n$ requests, let $f_s$ be the fraction routed to the small model and $f_l = 1 - f_s$ be the fraction routed to the large model. Using illustrative per-request unit costs $c_s$ and $c_l$:

$$
C(\tau) = f_s \cdot c_s + f_l \cdot c_l, \qquad Q(\tau) = \frac{1}{n} \sum_{i=1}^{n} q_i(\hat{m}_i), \qquad \text{savings} = 1 - \frac{C(\tau)}{c_l}
$$

Here $C(\tau)$ is mean unit cost at threshold $\tau$, $Q(\tau)$ is overall pass rate across items $i = 1 \dots n$, $\hat{m}_i$ is the chosen model for item $i$, and $q_i(\hat{m}_i) \in \{0, 1\}$ is whether that model passes the grader. When a cascading router tries the small model and escalates to the large model, that request pays both costs ($c_s + c_l$) and both latencies ($\text{lat}_s + \text{lat}_l$).

Consider an illustrative 10-request batch with unit costs $c_s = 1.0$ and $c_l = 10.0$ (arbitrary units, not vendor prices) and fixed latencies $\text{lat}_s = 120\text{ ms}$ and $\text{lat}_l = 600\text{ ms}$. Suppose the router predicts `p_small` for each request, and `Q10` is marked `critical = True`:

| ID | `p_small` | Small OK | Large OK | Critical |
|---|---:|---:|---:|---|
| Q1, Q2, Q3, Q5 | 0.92, 0.88, 0.81, 0.73 | 1 | 1 | No |
| Q4 | 0.76 | 0 | 1 | No |
| Q6 | 0.65 | 1 | 1 | No |
| Q7, Q8, Q9 | 0.55, 0.40, 0.30 | 0 | 1 | No |
| Q10 | 0.85 | 0 | 1 | Yes |

Running the starter policies gives these verified metrics:

| Policy | Quality | Mean cost | Savings | Mean latency | p95 latency | Escalated |
|---|---:|---:|---:|---:|---:|---:|
| Always small | 0.50 | 1.00 | 90.0% | 120.0 ms | 120 ms | 0 |
| Always large | 1.00 | 10.00 | 0.0% | 600.0 ms | 600 ms | 0 |
| Upfront (`tau = 0.70`, no guard) | 0.80 | 4.60 | 54.0% | 312.0 ms | 600 ms | 0 |
| Upfront (`tau = 0.70`, guarded) | 0.90 | 5.50 | 45.0% | 360.0 ms | 600 ms | 0 |
| Upfront (`tau = 0.80`, guarded) | 1.00 | 7.30 | 27.0% | 456.0 ms | 600 ms | 0 |
| Cascade (`tau = 0.70`, guarded) | 0.90 | 5.90 | 41.0% | 408.0 ms | 720 ms | 4 |
| Oracle upper bound | 1.00 | 5.50 | 45.0% | 360.0 ms | 600 ms | 0 |

Three lessons stand out from those numbers. First, the critical override rescues `Q10`, lifting quality from 0.80 to 0.90 while still cutting cost by 45.0% relative to always-large. Second, raising `tau` from 0.70 to 0.80 catches `Q4` and matches always-large quality (1.00), trading some savings (27.0% instead of 45.0%). Third, the cascade uses the same score as a simulated post-hoc verifier and escalates `Q6` through `Q9`; paying twice on those four requests raises mean cost from 5.50 to 5.90 and pushes p95 latency from 600 ms to 720 ms without fixing `Q4`, because `Q4` stayed overconfident at 0.76.

## Evaluation rubric

| Criterion | Meets expectations | Strong submission |
|---|---|---|
| Baseline and split hygiene | Always-small, always-large, and oracle reported on a held-out split | Threshold tuned strictly on calibration split with untouched test metrics |
| Policy and guardrails | Upfront router, cascade with retry cap, and critical override tested | Reason codes logged for every decision plus unit tests on fallback limits |
| Frontier evaluation | Sweeps multiple thresholds showing quality, cost, and latency | Compares upfront vs cascade explicitly on p95 tail latency and double billing |
| Operational telemetry | Structured per-request log with route, cost, latency, and grade | Error analysis inspecting miscalibrated overconfident failures like Q4 |

## What to hand in

Submit a self-contained repository containing:

- The labeled dataset split (calibration and held-out test JSONL files) with recorded small and large model outcomes.
- The scorer, policy engine, and evaluation script with unit tests covering critical overrides and the retry cap.
- A short summary report containing the policy comparison table, chosen operating threshold, and a brief note on the false-accept errors that slipped past the router.

## Common pitfalls and stretch goals

Model routers look deceptively strong when evaluated carelessly. The first trap is picking $\tau$ directly on the test set; a threshold tuned on 40 items overfits random noise and drops quality on new traffic. The second trap is forgetting to bill both calls when cascading, which makes fallback policies look cheaper than they are and hides p95 tail latency spikes. The third trap is trusting an uncalibrated confidence score on high-risk tasks: as `Q10` shows, a single overconfident mistake on a critical item can outweigh savings across dozens of easy prompts.

Once the starter assertions pass, try one stretch goal:

- Measure calibration directly (for example, expected calibration error or a reliability bucket table) to see where `p_small` is overconfident.
- Replace fixed per-request unit costs with token-length-aware cost formulas so long prompts affect routing decisions properly.
- Add a third tier (small, medium, large) and test whether the extra complexity beats a well-tuned two-tier policy.

## Python starter with assertions

This standard-library starter reproduces every policy metric from the illustrative worked example, including double-billing and tail latency for the cascading router.

```python
# Illustrative model router evaluation starter (no vendor names or real prices)

COST_SMALL = 1.0
COST_LARGE = 10.0
LAT_SMALL = 120   # ms
LAT_LARGE = 600   # ms

requests = [
    {"id": "Q1",  "p_small": 0.92, "small_ok": 1, "large_ok": 1, "critical": False},
    {"id": "Q2",  "p_small": 0.88, "small_ok": 1, "large_ok": 1, "critical": False},
    {"id": "Q3",  "p_small": 0.81, "small_ok": 1, "large_ok": 1, "critical": False},
    {"id": "Q4",  "p_small": 0.76, "small_ok": 0, "large_ok": 1, "critical": False},
    {"id": "Q5",  "p_small": 0.73, "small_ok": 1, "large_ok": 1, "critical": False},
    {"id": "Q6",  "p_small": 0.65, "small_ok": 1, "large_ok": 1, "critical": False},
    {"id": "Q7",  "p_small": 0.55, "small_ok": 0, "large_ok": 1, "critical": False},
    {"id": "Q8",  "p_small": 0.40, "small_ok": 0, "large_ok": 1, "critical": False},
    {"id": "Q9",  "p_small": 0.30, "small_ok": 0, "large_ok": 1, "critical": False},
    {"id": "Q10", "p_small": 0.85, "small_ok": 0, "large_ok": 1, "critical": True},
]

def p95(values):
    ordered = sorted(values)
    idx = max(0, int((0.95 * len(ordered)) + 0.999999) - 1)
    return ordered[min(idx, len(ordered) - 1)]

def evaluate_policy(items, policy_fn):
    qualities, costs, lats = [], [], []
    n_small = 0
    n_escalated = 0
    for item in items:
        route = policy_fn(item)
        if route == "small":
            qualities.append(item["small_ok"])
            costs.append(COST_SMALL)
            lats.append(LAT_SMALL)
            n_small += 1
        elif route == "large":
            qualities.append(item["large_ok"])
            costs.append(COST_LARGE)
            lats.append(LAT_LARGE)
        elif route == "cascade_escalate":
            qualities.append(item["large_ok"])
            costs.append(COST_SMALL + COST_LARGE)
            lats.append(LAT_SMALL + LAT_LARGE)
            n_escalated += 1
        else:
            raise ValueError(f"Unknown route: {route}")
    n = len(items)
    mean_cost = sum(costs) / n
    savings = 1.0 - (mean_cost / COST_LARGE)
    return {
        "quality": sum(qualities) / n,
        "mean_cost": mean_cost,
        "savings": savings,
        "mean_lat": sum(lats) / n,
        "p95_lat": p95(lats),
        "small_frac": n_small / n,
        "escalated": n_escalated,
    }

def always_small(item): return "small"
def always_large(item): return "large"
def oracle(item): return "small" if item["small_ok"] == 1 else "large"

def make_upfront_router(tau, protect_critical=True):
    def route(item):
        if protect_critical and item["critical"]:
            return "large"
        return "small" if item["p_small"] >= tau else "large"
    return route

def make_cascade_router(tau, protect_critical=True):
    def route(item):
        if protect_critical and item["critical"]:
            return "large"
        return "small" if item["p_small"] >= tau else "cascade_escalate"
    return route

policies = [
    ("always_small", always_small),
    ("always_large", always_large),
    ("upfront_0.70_no_guard", make_upfront_router(0.70, protect_critical=False)),
    ("upfront_0.70_guarded", make_upfront_router(0.70, protect_critical=True)),
    ("upfront_0.80_guarded", make_upfront_router(0.80, protect_critical=True)),
    ("cascade_0.70_guarded", make_cascade_router(0.70, protect_critical=True)),
    ("oracle", oracle),
]

for name, fn in policies:
    m = evaluate_policy(requests, fn)
    print(
        f"{name:22s} | Q={m['quality']:.2f} | cost={m['mean_cost']:.2f} | "
        f"savings={m['savings']*100:5.1f}% | mean_lat={m['mean_lat']:5.1f}ms | "
        f"p95={m['p95_lat']}ms | small_frac={m['small_frac']:.2f} | esc={m['escalated']}"
    )

m_small = evaluate_policy(requests, always_small)
m_large = evaluate_policy(requests, always_large)
m_up70 = evaluate_policy(requests, make_upfront_router(0.70, protect_critical=True))
m_cas70 = evaluate_policy(requests, make_cascade_router(0.70, protect_critical=True))
m_oracle = evaluate_policy(requests, oracle)

assert round(m_small["quality"], 2) == 0.50
assert round(m_large["quality"], 2) == 1.00
assert round(m_up70["quality"], 2) == 0.90
assert round(m_up70["mean_cost"], 2) == 5.50
assert round(m_up70["savings"], 2) == 0.45
assert round(m_cas70["mean_cost"], 2) == 5.90
assert m_cas70["p95_lat"] == 720
assert round(m_oracle["mean_cost"], 2) == 5.50
assert round(m_oracle["quality"], 2) == 1.00
print("Model router starter assertions passed.")
```

## Where this shows up in LLMs

Production LLM gateways routinely pair fast small models for classification, extraction, and simple queries with larger reasoning models for complex or high-stakes tasks. Comparing routers against always-small, always-large, and oracle baselines while tracking tail latency and escalation cost keeps routing gains honest.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why is the cascade policy at tau = 0.70 more expensive (mean cost 5.90) than the upfront router at the same threshold (5.50)?",
      "options": [
        "Because the cascade sends critical items to the small model",
        "Because escalated requests pay for both the small model and the large model",
        "Because the oracle ceiling changed",
        "Because the large model is cheaper inside a cascade"
      ],
      "answer": 1,
      "explain": "On the four escalated requests (Q6 through Q9), the cascade charges 1.0 + 10.0 = 11.0 units instead of 10.0, adding 0.40 to the mean cost across 10 items."
    },
    {
      "q": "What is the role of the oracle upper bound when evaluating a model router?",
      "options": [
        "It replaces the safety override in production",
        "It predicts future traffic volume",
        "It sets the threshold tau automatically on the test set",
        "It shows the best possible cost and quality if routing were perfect on each item"
      ],
      "answer": 3,
      "explain": "The oracle picks the cheapest model that actually succeeds on each item, measuring how much headroom remains between your router and perfect decisions."
    },
    {
      "q": "Why should the threshold tau be chosen on a calibration split instead of the final held-out test set?",
      "options": [
        "To avoid overfitting the threshold to noise in the final evaluation metrics",
        "Because p95 latency cannot be computed on a test set",
        "Because the small model only runs on calibration items",
        "To reduce the cost of the large model"
      ],
      "answer": 0,
      "explain": "Sweeping thresholds on the test set turns the test set into tuning data, making reported quality and savings look better than they will on unseen requests."
    },
    {
      "q": "In the worked example, what happens to p95 latency under the guarded cascade policy compared with the guarded upfront router at tau = 0.70?",
      "options": [
        "It drops from 600 ms to 120 ms",
        "It stays unchanged at 600 ms",
        "It rises from 600 ms to 720 ms",
        "It rises from 360 ms to 408 ms"
      ],
      "answer": 2,
      "explain": "Escalated requests wait for the small model (120 ms) and then the large model (600 ms), pushing p95 tail latency to 720 ms. The values 360 ms and 408 ms are mean latencies, not p95."
    }
  ]
}
```
