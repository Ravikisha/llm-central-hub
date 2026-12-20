---
title: "Incident response for LLM apps"
summary: "Structured incident response turns sudden LLM outages, hallucinations or prompt leaks into fast detection, safe containment and blameless fixes."
---

Traditional web incidents fail loudly with timeouts or HTTP 500 crashes. LLM incidents often return HTTP 200 while causing real harm: a prompt edit breaks JSON parsing, a poisoned document triggers wrong answers, or an injection leaks system instructions. Incident response gives a team a rehearsed sequence for catching the failure, stopping the bleeding fast, and preventing the same break from returning.

Follow the lifecycle from left to right. Notice that containment stops user harm before anyone hunts for the deep root cause, and learning feeds a permanent test back into the evaluation suite.

```mermaid
stateDiagram-v2
    [*] --> Detect
    Detect --> Triage: alert fires
    Triage --> Contain: severity assigned
    Contain --> Resolve: impact stopped
    Resolve --> Contain: regression seen
    Resolve --> Learn: metrics recover
    Learn --> [*]: test added
```

## Five stages and severity levels

Each stage has one clear job:

- **Detect.** Automated alerts catch rising parse failures, latency spikes, refusal jumps, or unexpected token-cost bursts.
- **Triage.** One incident lead confirms the scope, assigns severity, and opens a single status channel.
- **Contain.** Apply the fastest safe lever to stop user impact: roll back the prompt or model version, swap to a backup model, disable a risky tool permission, or tighten rate limits.
- **Resolve.** Confirm that live metrics return to normal, lift temporary guards carefully, and update affected users.
- **Learn.** Hold a blameless post-incident review covering the timeline, contributing factors, and concrete follow-ups such as new regression tests.

Severity levels set urgency so teams do not burn out treating minor bugs like emergencies:

| Severity | Criteria | Target contain time | Typical containment lever |
|---|---|---|---|
| SEV-1 | Major outage, data leak, or broken core output | Under 15 minutes | Instant rollback or safe fallback mode |
| SEV-2 | Degraded quality, high latency, or partial route failure | Under 1 hour | Traffic shift, rate limit, or feature flag off |
| SEV-3 | Minor bug affecting few queries with easy workaround | Next business day | Ticketed fix and eval test case |

Never try to debug a subtle prompt interaction while users are still seeing broken output. Roll back first, investigate on captured traces afterward.

## MTTR and error budgets

**Mean time to recovery (MTTR)** splits into four measurable intervals:

$$
\text{MTTR} = t_{\text{detect}} + t_{\text{triage}} + t_{\text{contain}} + t_{\text{verify}}
$$

Here each term is the time in minutes spent alerting, scoping, mitigating, and confirming recovery.

Over a 30-day month ($T = 43{,}200$ minutes), a target availability $A^*$ leaves a fixed **error budget**:

$$
B_{\text{month}} = (1 - A^*) \cdot T
$$

If an incident lasts $d$ minutes and harms a fraction $f$ of live traffic, its **effective downtime** is $d_{\text{eff}} = f \cdot d$, and the share of the monthly budget consumed is $d_{\text{eff}} / B_{\text{month}}$.

## The worked example

Consider an illustrative customer-support assistant targeting $A^* = 0.999$ availability (99.9%). The monthly error budget is $(1 - 0.999) \times 43{,}200 = 43.2$ minutes.

After a small system-prompt edit, citations stop matching the required JSON schema and fail downstream parsing on affected requests. Compare two teams responding to the exact same failure:

| Phase | Prepared team (min) | Unprepared team (min) |
|---|---|---|
| Detect | 9 | 35 |
| Triage | 6 | 20 |
| Contain | 4 | 25 |
| Verify | 5 | 10 |
| Total MTTR | 24 | 90 |

1. **Prepared team (full impact, $f = 1.0$).** Automated parse-error alerts page on-call in 9 minutes. Rolling back to the pinned prompt in the registry takes 4 minutes. Total MTTR is $9 + 6 + 4 + 5 = 24$ minutes, consuming $24 / 43.2 = 55.6\%$ of the monthly budget.
2. **Unprepared team (full impact, $f = 1.0$).** Waiting for customer tickets stretches detection to 35 minutes, and editing the live prompt by hand stretches containment to 25 minutes. Total MTTR hits 90 minutes, burning $90 / 43.2 = 208.3\%$ of the budget in one event.
3. **Partial impact ($f = 0.30$).** Suppose the prepared team had scoped the prompt edit to 30% of traffic first. Effective downtime drops to $0.30 \times 24 = 7.2$ minutes, using only $7.2 / 43.2 = 16.7\%$ of the monthly budget.

Every minute shaved from detection and containment directly preserves error budget for future releases.

## Code

This script reproduces the error budget and timeline comparisons.

```python
minutes_per_month = 30 * 24 * 60
target_availability = 0.999
budget_min = (1.0 - target_availability) * minutes_per_month
print("monthly budget (min):", round(budget_min, 2))

prepared = {"detect": 9, "triage": 6, "contain": 4, "verify": 5}
unprepared = {"detect": 35, "triage": 20, "contain": 25, "verify": 10}

for name, phases in (("prepared", prepared), ("unprepared", unprepared)):
    mttr = sum(phases.values())
    pct_budget = 100.0 * mttr / budget_min
    print(f"{name}: MTTR={mttr} min, budget_used={pct_budget:.1f}%")

impact_fraction = 0.30
eff_downtime = sum(prepared.values()) * impact_fraction
pct_partial = 100.0 * eff_downtime / budget_min
print("prepared partial (30%) effective min:", round(eff_downtime, 2))
print("prepared partial (30%) budget_used:", f"{pct_partial:.1f}%")
```

## Where this shows up in LLMs

LLM playbooks include containment switches that standard web apps rarely need: falling back to a smaller backup model during provider rate limits, turning off tool execution to shift an agent into read-only mode, disabling retrieval when a corrupted index returns bad passages, and pinning an older prompt version in the registry. After recovery, each confirmed failure (a jailbreak, hallucinated citation, or broken JSON output) enters the offline eval set so future releases cannot reintroduce it.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "During an active SEV-1 caused by a bad system-prompt change, what should the incident lead do first after triage?",
      "options": [
        "Contain user impact immediately, for example by rolling back to the pinned prompt version",
        "Rewrite the prompt from scratch and run a full benchmark",
        "Wait until the post-incident review to decide on a rollback",
        "Lower the severity to SEV-3 to pause alerts"
      ],
      "answer": 0,
      "explain": "Fast containment protects users while limiting error-budget burn. Deep debugging and rewriting belong after live metrics recover."
    },
    {
      "q": "Why can an LLM outage consume error budget while returning HTTP 200 responses?",
      "options": [
        "HTTP 200 automatically pauses the monthly SLA clock",
        "Error budgets apply only to GPU hardware failures",
        "Outputs can still fail silently through broken JSON, hallucinations, or leaked instructions",
        "HTTP status codes are ignored in production monitoring"
      ],
      "answer": 2,
      "explain": "LLM failures are often semantic or structural rather than network crashes. Alerts must watch parse rates, safety signals, and sampled quality alongside HTTP status."
    },
    {
      "q": "In the worked example (99.9% target, 43.2-minute budget), how much budget does the prepared team burn if the 24-minute incident hits 30% of traffic?",
      "options": [
        "55.6%",
        "16.7%",
        "208.3%",
        "30.0%"
      ],
      "answer": 1,
      "explain": "Effective downtime is 0.30 x 24 = 7.2 minutes, and 7.2 / 43.2 = 16.7%. Full-traffic impact uses 55.6%, and the unprepared full-traffic timeline uses 208.3%."
    },
    {
      "q": "What is the main output of the Learn stage after an LLM incident?",
      "options": [
        "Assigning blame to the engineer who merged the change",
        "Disabling alerts so the same page does not fire again",
        "Deleting the traces from the incident window",
        "A blameless review and new regression test cases added to the eval suite"
      ],
      "answer": 3,
      "explain": "Blameless reviews focus on system gaps rather than individuals, and turning real failure modes into permanent eval cases prevents the same regression from shipping twice."
    }
  ]
}
```
