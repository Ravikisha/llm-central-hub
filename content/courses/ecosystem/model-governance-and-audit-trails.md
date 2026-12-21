---
title: "Model governance and audit trails"
summary: "Shipped models change over time. Lineage records, approval gates, immutable logs, and hash chains let teams prove which model made each decision."
---

When a production language model gives a harmful answer or a regulator asks why a request was escalated months ago, guessing is not enough. Teams need hard evidence: which exact model version ran, which policy prompt and dataset shaped it, who approved its release, and whether the log record has been altered since it was written. Model governance turns those questions into routine, verifiable records.

Read the diagram from left to right. Every model moves from versioned data through automated checks and explicit sign-off before serving traffic. Production calls write structured entries into an append-only audit log, and if monitoring flags a defect, traffic rolls back to an earlier registered version.

```mermaid
flowchart LR
    D["Dataset snapshot (ID)"] --> T["Training run (config hash)"]
    T --> E["Eval gate (metrics report)"]
    E --> R["Model registry (version)"]
    R --> A["Approval sign-off (owner)"]
    A --> P["Production inference"]
    P --> L["Append-only audit log"]
    L --> M["Sampling and incident review"]
    M -->|"rollback trigger"| R
```

## The idea

Governance works best as lightweight engineering rails built into the release pipeline rather than a binder of static rules. Four parts do most of the work.

**Artifact lineage.** Assign immutable identifiers (content hashes or fixed version tags) to every dataset snapshot, base checkpoint, system prompt template, retrieval index version, and evaluation report. Record those links inside a model registry when registering a candidate model. That way, if a defect appears in production, you can trace it straight back to the exact data and prompt change that introduced it.

**Risk tiers and approval gates.** Not every model needs the same review. An internal summarizer for public release notes carries low risk and may pass with automated regression checks. A customer-facing billing or medical-triage assistant carries high risk and should require red-team testing, a documented fallback to a human reviewer, and named sign-off before traffic shifts.

**Append-only, privacy-safe audit logs.** For each production call, log metadata needed to reconstruct the decision: request ID, timestamp, model version, policy version, retrieval document IDs, tool calls executed, and final action (`allow`, `block`, or `escalate`). Rather than dumping raw personal text into long-term audit storage, store cryptographic hashes of sensitive inputs and redacted summaries where retention rules allow.

**Tamper evidence and sampling.** Write audit logs to append-only storage with restricted delete permissions. Chaining each entry with a cryptographic hash makes silent edits detectable, because altering one old record breaks every hash that follows. Alongside automated alerts, teams periodically audit a random sample of logged traces with human reviewers to catch policy failures that automated filters miss.

## The formula

In a **hash chain**, each audit entry $i$ commits to both its own canonical record $m_i$ and the previous entry's digest $h_{i-1}$:

$$
h_i = H(h_{i-1} \parallel m_i)
$$

Here $H$ is a cryptographic hash function (such as SHA-256), $\parallel$ denotes concatenation (here separated by a delimiter), and $h_0$ is a fixed genesis value recorded when the log segment starts. Changing a single character inside $m_k$ produces a new $h_k$ and cascades through $h_{k+1}, h_{k+2}, \dots$ until verification fails.

To size a periodic **human audit sample**, suppose a true non-compliance rate $r$ exists in production logs. If you inspect $n$ randomly chosen traces, the probability of catching at least one failure is:

$$
P(\text{catch} \ge 1) = 1 - (1 - r)^n
$$

Solving for the minimum sample size $n$ needed to reach detection confidence $c$ gives:

$$
n = \left\lceil \frac{\ln(1 - c)}{\ln(1 - r)} \right\rceil
$$

Here $c$ is the target probability (for example, $0.95$), $r$ is the failure rate you want to detect ($0 < r < 1$), and $\lceil \cdot \rceil$ rounds up to the next whole trace.

## The worked example

All records and rates below are illustrative and contain no personal data.

### Part A: tamper-evident hash chain

A service logs three inference decisions using SHA-256 with genesis anchor `000000000000`. Each row is serialized with sorted keys and compact JSON before hashing. Showing the first 12 hex characters of each digest:

| Record | Request | Model | Policy | Decision | Previous hash | Stored hash |
|---|---|---|---|---|---|---|
| 1 | `req-101` | `support-v2.1` | `p4` | `allow` | `000000000000` | `1b4df1e401ea` |
| 2 | `req-102` | `support-v2.1` | `p4` | `escalate` | `1b4df1e401ea` | `5740307c5a86` |
| 3 | `req-103` | `support-v2.2` | `p5` | `allow` | `5740307c5a86` | `f79a920a9f8a` |

Now suppose someone edits record 2 in storage, changing `decision` from `escalate` to `allow`, while leaving the stored hashes untouched. Recomputing the chain verifies record 1 (`1b4df1e401ea`), then immediately flags record 2: expected `5740307c5a86`, computed `a05a1f23af85`. Even though record 3 was never edited, its recomputed hash changes from `f79a920a9f8a` to `3ca6cea2d6cc` because it links back to record 2.

Note one practical limit: a hash chain only detects tampering if the latest trusted digest (or checkpoint) is anchored somewhere separate from the mutable log itself. Otherwise, an attacker with write access to both could rewrite the entire chain from scratch.

### Part B: audit sample size

Suppose a governance team wants $c = 95\%$ confidence of spotting at least one policy violation during a review cycle:

| True failure rate $r$ | Minimum traces $n$ | Exact catch probability |
|---|---|---|
| 0.05 (5%) | 59 | 0.9515 |
| 0.02 (2%) | 149 | 0.9507 |
| 0.01 (1%) | 299 | 0.9505 |

Cutting the failure rate you want to detect in half roughly doubles the required review effort. If a team only has budget to inspect $n = 50$ traces when the true failure rate is $r = 0.02$, the chance of catching at least one violation drops to $1 - 0.98^{50} = 0.636$ (63.6%).

## Code

This standard-library script builds the hash chain, verifies it, simulates tampering with record 2, and calculates the audit sample sizes.

```python
import hashlib
import json
import math

def hash_link(prev_hash, record):
    payload = prev_hash + "|" + json.dumps(record, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def build_chain(records, genesis="000000000000"):
    chain = []
    prev = genesis
    for rec in records:
        digest = hash_link(prev, rec)
        chain.append((prev, rec, digest))
        prev = digest
    return chain

def verify_chain(records, stored_hashes, genesis="000000000000"):
    prev = genesis
    for i, (rec, expected) in enumerate(zip(records, stored_hashes), start=1):
        actual = hash_link(prev, rec)
        if actual != expected:
            return False, i, expected[:12], actual[:12]
        prev = actual
    return True, None, None, None

# Part A: Three illustrative audit records (no personal data)
records = [
    {"req": "req-101", "model": "support-v2.1", "policy": "p4", "decision": "allow"},
    {"req": "req-102", "model": "support-v2.1", "policy": "p4", "decision": "escalate"},
    {"req": "req-103", "model": "support-v2.2", "policy": "p5", "decision": "allow"},
]

chain = build_chain(records)
stored_hashes = [item[2] for item in chain]

print("Original chain (first 12 hex chars):")
for i, (prev, rec, digest) in enumerate(chain, start=1):
    print(f"  record {i} ({rec['req']}): prev={prev[:12]} hash={digest[:12]}")

ok, bad_idx, exp_h, act_h = verify_chain(records, stored_hashes)
print("verify_original:", ok)

# Simulate altering record 2 after logging
tampered = [dict(r) for r in records]
tampered[1]["decision"] = "allow"
ok_t, bad_idx, exp_h, act_h = verify_chain(tampered, stored_hashes)
print(f"verify_tampered: ok={ok_t}, first_bad_record={bad_idx}, expected={exp_h}, actual={act_h}")

tampered_chain = build_chain(tampered)
print("Tampered recomputed hashes (first 12 hex chars):")
for i, (_, rec, digest) in enumerate(tampered_chain, start=1):
    print(f"  record {i} ({rec['req']}): hash={digest[:12]}")

# Part B: Audit sampling size for 95% confidence
confidence = 0.95
print("Audit sample size for 95% confidence:")
for r in [0.05, 0.02, 0.01]:
    n = math.ceil(math.log(1 - confidence) / math.log(1 - r))
    check_p = 1 - (1 - r) ** n
    print(f"  rate={r:.2f}: n={n}, exact_prob={round(check_p, 4)}")

prob_50_at_2pct = 1 - (1 - 0.02) ** 50
print("prob_catch_n50_r0.02:", round(prob_50_at_2pct, 3))
```

## Where this shows up in LLMs

Because modern LLM applications combine base weights, system prompts, retrieval indexes, and tool permissions, a single behaviour change can come from any layer rather than model weights alone. Versioned registries, immutable trace logs, and periodic human audits let engineering and compliance teams diagnose incidents quickly, roll back unsafe updates, and document oversight without storing sensitive user text forever.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, when record 2 is secretly edited from 'escalate' to 'allow', what happens to the recomputed hash of record 3?",
      "options": [
        "It stays identical because record 3 itself was not edited",
        "It changes from f79a920a9f8a to 3ca6cea2d6cc because record 3 hashes the digest of record 2",
        "It resets back to the genesis value 000000000000",
        "Verification silently skips record 2 and accepts record 3"
      ],
      "answer": 1,
      "explain": "Each link in a hash chain incorporates the previous entry's digest. Altering record 2 changes h2, which in turn changes h3 even though record 3's fields never changed."
    },
    {
      "q": "Why must teams anchor the latest hash-chain digest outside the mutable log store?",
      "options": [
        "Because SHA-256 hashes cannot be stored inside JSON files",
        "To make inference latency faster",
        "So an attacker who rewrites an old log entry cannot simply recompute the entire chain unnoticed",
        "Because hash chains require a different genesis string for every request"
      ],
      "answer": 2,
      "explain": "A hash chain alone proves internal consistency, not honesty. Comparing against a separately anchored checkpoint stops someone from rewriting both records and stored hashes."
    },
    {
      "q": "Using the audit sampling formula from the worked example, roughly how many random traces are needed for 95% confidence of catching at least one violation if the true failure rate is 2%?",
      "options": [
        "20 traces",
        "59 traces",
        "299 traces",
        "149 traces"
      ],
      "answer": 3,
      "explain": "ceil(ln(0.05) / ln(0.98)) = 149 traces (exact probability 0.9507). 59 corresponds to a 5% rate, and 299 corresponds to a 1% rate."
    },
    {
      "q": "For an LLM application, why is logging only the model weight version not enough to reproduce an old decision?",
      "options": [
        "Outputs also depend on the system prompt, policy version, retrieved document IDs, and tool calls",
        "Model weight versions are erased every hour automatically",
        "Audit logs are only allowed to store GPU temperatures",
        "Crypto hashes replace the need for version numbers"
      ],
      "answer": 0,
      "explain": "An LLM product behaves like a multi-layer system. Recording prompt, policy, retrieval, and tool metadata alongside the model ID lets teams trace what caused a specific decision."
    }
  ]
}
```
