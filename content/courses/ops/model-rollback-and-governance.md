---
title: "Model rollback and governance"
summary: "Pair atomic traffic rollback with approval gates and audit trails so faulty model releases expose fewer users and every live change stays traceable."
---

Every deployment process eventually ships a bad model version: an evaluation missed a rare failure mode, a quantized export degraded long answers or a system prompt mismatch broke tool calls. What separates a minor blip from a major outage is how fast traffic returns to the last known good version and whether records prove what ran. Rollback mechanics limit blast radius, while governance decides who may promote a model and what evidence is required first.

Read the state diagram from top to bottom. A model version cannot jump straight from training into active traffic; it must pass evaluation, receive explicit approval, survive a canary slice and always keep a live rollback pointer ready.

```mermaid
stateDiagram-v2
    [*] --> Draft
    Draft --> Evaluated: run offline suite
    Evaluated --> Draft: gate failed
    Evaluated --> Approved: model card and sign-off
    Approved --> Canary: route small traffic slice
    Canary --> Active: metrics hold
    Canary --> RolledBack: alert triggers
    Active --> RolledBack: atomic alias swap
    Active --> Retired: superseded cleanly
    RolledBack --> [*]
    Retired --> [*]
```

## Atomic rollback versus slow redeploys

Two deployment styles behave very differently during an incident:

- **In-place redeploy:** replaces the running model weights and waits for a container rebuild, image pull and model load. Rolling back takes as long as shipping forward, and every extra minute sends faulty replies to users.
- **Pointer or alias swap (blue/green):** keeps the previous healthy model warm (or rapidly reachable) behind an immutable version identifier. Production clients call a stable alias such as `prod-support`. Rolling back changes the routing rule back to the previous identifier in seconds.

Always pin rollback targets explicitly before promoting. If you forget which exact artifact ID, prompt hash and config version served healthy traffic yesterday, an emergency rollback turns into guesswork.

## Exposure math

The damage caused by a bad release depends on three levers: how long it takes to notice the fault ($T_{\text{detect}}$, mean time to detect), how long it takes to switch back ($T_{\text{recover}}$, recovery time), and what share of traffic ($s$) hits the new version:

$$E_{\text{bad}} = \lambda \cdot (T_{\text{detect}} + T_{\text{recover}}) \cdot s \cdot (p_{\text{bad}} - p_0)$$

Here $E_{\text{bad}}$ is the expected count of excess faulty responses, $\lambda$ is total requests per second, $T_{\text{detect}}$ and $T_{\text{recover}}$ are in seconds, $s \in (0, 1]$ is the fraction of traffic routed to the candidate, $p_{\text{bad}}$ is the faulty failure rate and $p_0$ is the baseline failure rate. Fast alerting shrinks $T_{\text{detect}}$, alias rollback shrinks $T_{\text{recover}}$, and canary routing shrinks $s$.

## Lightweight governance controls

Governance keeps fast rollouts safe without blocking teams under red tape. Four small controls cover most production risks:

- **Model card:** one short record naming the intended use, known limits, training or base model lineage and evaluation summary.
- **Approval gate:** a release checklist blocking promotion unless automated evals passed, a named owner signed off and a rollback target is set.
- **Audit log:** an append-only history capturing who promoted or rolled back each alias, when it happened and which artifact IDs moved.
- **Change freezes and retention:** pausing routine promotions during peak business windows and defining how long request logs and model artifacts stay retained for review.

## The worked example

Take an illustrative service handling $\lambda = 50$ requests per second. The healthy baseline has a 1% bad-output rate ($p_0 = 0.01$), and a faulty release raises it to 8% ($p_{\text{bad}} = 0.08$), giving an excess bad rate of $0.07$ (7%):

| Strategy | Detect (min) | Recover (min) | Window (s) | Traffic share | Requests hit | Excess bad replies |
|---|---|---|---|---|---|---|
| Manual redeploy | 12.0 | 18.0 | 1,800 | 100% | 90,000 | 6,300.0 |
| Alert + alias swap | 2.0 | 0.5 | 150 | 100% | 7,500 | 525.0 |
| Alert + alias + canary | 2.0 | 0.5 | 150 | 10% | 750 | 52.5 |

1. **Manual redeploy at 100%.** Waiting 12 minutes to spot the spike and 18 minutes to rebuild exposes 90,000 requests over 1,800 seconds, producing $90{,}000 \times 0.07 = 6{,}300$ excess bad replies.
2. **Automated alert plus atomic alias swap.** Cutting detection to 2 minutes and rollback to 30 seconds shrinks the window to 150 seconds (7,500 requests) and excess bad replies to 525, a 91.7% reduction.
3. **Adding a 10% canary slice.** Restricting the candidate to 10% of live traffic inside that same 150-second window exposes only 750 requests and about 52.5 excess bad replies, cutting damage by 99.2% compared with the manual redeploy.

## Code

This script reproduces all three exposure scenarios and runs a minimal governance gate check on a release record.

```python
rps = 50
p_baseline = 0.01
p_faulty = 0.08
excess_rate = p_faulty - p_baseline

def exposure(name, detect_min, recover_min, traffic_share=1.0):
    window_s = (detect_min + recover_min) * 60
    reqs = rps * window_s * traffic_share
    excess_bad = reqs * excess_rate
    print(f"{name:22s} window_s={window_s:6.0f} reqs={reqs:8.0f} excess_bad={excess_bad:7.1f}")
    return excess_bad

bad_manual = exposure("manual_redeploy_100%", 12, 18, 1.0)
bad_alias = exposure("alias_rollback_100%", 2, 0.5, 1.0)
bad_canary = exposure("alias_plus_canary_10%", 2, 0.5, 0.10)

print("reduction_alias_vs_manual", round((bad_manual - bad_alias) / bad_manual, 3))
print("reduction_canary_vs_manual", round((bad_manual - bad_canary) / bad_manual, 3))

# Minimal governance gate check
release = {
    "model_id": "support-llm-2026-q4-r2",
    "model_card": True,
    "eval_passed": True,
    "owner_signoff": True,
    "rollback_target": "support-llm-2026-q4-r1",
}
required = ["model_card", "eval_passed", "owner_signoff", "rollback_target"]
missing = [k for k in required if not release.get(k)]
print("missing_gates", missing)
print("promote_allowed", len(missing) == 0)
```

Expected output: `manual_redeploy_100%` hits 90,000 requests and 6,300.0 excess bad replies; `alias_rollback_100%` hits 7,500 requests and 525.0 (0.917 reduction); `alias_plus_canary_10%` hits 750 requests and 52.5 (0.992 reduction); `missing_gates []` and `promote_allowed True`.

## Where this shows up in LLMs

Because model weights, system prompts, retrieval indexes and tool definitions all change user-facing answers, regulated teams treat them as one versioned release bundle. An atomic rollback switches the bundle pointer back cleanly, while model cards and append-only audit logs let security and compliance teams confirm which version answered a specific query months later.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, how many excess bad replies occur when switching from manual redeploy (100%) to automated alerts plus atomic alias rollback (100%)?",
      "options": [
        "They drop from 6,300 to 525, a 91.7% reduction",
        "They drop from 6,300 to 52.5, a 99.2% reduction",
        "They stay at 6,300 because traffic stays at 100%",
        "They drop to 0 because alias swaps prevent detection delays"
      ],
      "answer": 0,
      "explain": "Shortening the window from 1,800 s to 150 s cuts affected requests from 90,000 to 7,500, lowering excess bad replies from 6,300 to 525 (91.7% fewer). The 52.5 figure also adds a 10% canary slice."
    },
    {
      "q": "Which three levers directly reduce excess bad responses in the exposure formula?",
      "options": [
        "Bigger model size, longer prompts and lower temperature",
        "More log retention, longer freeze windows and stricter passwords",
        "Shorter detection time, faster recovery time and smaller initial traffic share",
        "Removing the model card, dropping owner sign-off and skipping canary stages"
      ],
      "answer": 2,
      "explain": "Exposure equals traffic rate times (detect time + recover time) times candidate share times excess failure rate. Alerting, atomic rollback and canary routing shrink those exact three terms."
    },
    {
      "q": "Why must a release record pin an explicit rollback target before promoting a new model?",
      "options": [
        "Inference servers refuse to load weights without a backup GPU",
        "So an operator can atomically revert to the exact last known good artifact during an incident",
        "To let the model train on older predictions automatically",
        "To avoid writing an audit log entry"
      ],
      "answer": 1,
      "explain": "During an outage, knowing the exact healthy artifact ID, prompt hash and config prevents guesswork and makes rollback a single fast routing change."
    },
    {
      "q": "Which governance artifact records who promoted or rolled back a production alias and when?",
      "options": [
        "The token vocabulary file",
        "The KV cache",
        "A temperature schedule",
        "An append-only audit log"
      ],
      "answer": 3,
      "explain": "An append-only audit log preserves the tamper-evident timeline of alias transitions, actors and version IDs for incident reviews and compliance."
    }
  ]
}
```
