---
title: "Feature flags for model releases"
summary: "Decouple deployment from release using deterministic flags, progressive rollouts and kill switches to control which users see each model."
---

Deploying new serving code and turning on a new model do not need to happen at the same moment. If a model change requires a full redeploy to enable or roll back, a bad checkpoint turns into a slow emergency. Feature flags solve this by checking a lightweight configuration rule on every request. The serving code supports both the control model and the candidate model at once, while a flag decides who gets which one.

Follow the request flow from top to bottom. The kill switch is checked first so operators can stop a bad release instantly without touching code or waiting for containers to restart.

```mermaid
flowchart TB
    R["Incoming request"] --> KS{"Kill switch active?"}
    KS -->|yes| C["Serve control model (v1)"]
    KS -->|no| AL{"In allowlist?"}
    AL -->|yes| N["Serve candidate model (v2)"]
    AL -->|no| H["Hash salt + flag_key + user_id mod 100"]
    H --> T{"Bucket < rollout_pct?"}
    T -->|yes| N
    T -->|no| C
    N --> E["Fallback to v1 if flag store fails"]
```

## Four building blocks

A production flag evaluator combines four simple rules in strict priority order:

- **Kill switch.** A single boolean override that forces 100% of traffic back to the safe default (`model_v1`). Evaluating it first guarantees even allowlisted users drop back immediately during an incident.
- **Targeting rules.** Explicit allowlists send internal engineers, test accounts, or a specific plan tier to the candidate model before exposing general users.
- **Percentage rollout.** A deterministic hash maps each user or session ID onto a bucket from 0 to 99. Comparing that bucket against `rollout_pct` sends roughly that percentage of traffic to the candidate.
- **Safe fallback.** Read flags from an in-memory cache refreshed in the background. If the remote flag store becomes unreachable, fall back to the last known state or the hardcoded safe default (`model_v1`).

## Deterministic hashing and salt

Randomly flipping a coin per request sends the same user back and forth between two models on consecutive turns. Instead, compute a repeatable bucket number from the user or session ID $u$, the flag key $f$, and a salt string:

$$
b(u, f) = \operatorname{int}\!\left(\operatorname{hash}(\text{salt} \mathbin{\Vert} f \mathbin{\Vert} u)\right) \bmod 100
$$

Here $\mathbin{\Vert}$ means string concatenation, $\operatorname{hash}$ is a fast deterministic hash function such as SHA-256 (taking the first 8 hex digits as an unsigned integer), and $\bmod 100$ maps the result evenly onto $\{0, 1, \dots, 99\}$.

Including the flag key $f$ is essential. If two flags (`model_v2` and `prompt_v2`) hash only the user ID, both assign the exact same users to buckets 0 through 9. Every user testing the new model also gets the new prompt, making it impossible to separate the two effects.

For $N$ independent users at rollout fraction $p$, the expected number of users in the candidate group is $N p$, with standard deviation:

$$
\sigma = \sqrt{N p (1 - p)}
$$

So a 10% rollout on 1,000 users rarely hits exactly 100 users. Deviations of one or two standard deviations are normal random variance, not a bug in the hash function.

## The worked example

Take 1,000 illustrative user IDs (`user-0000` through `user-0999`) and salt `exp-2026`. Using the first 8 hex characters of SHA-256 modulo 100 gives these buckets for four sample users:

| User ID | `model_v2` bucket | `prompt_v2` bucket | Bucket without flag key |
|---|---|---|---|
| `user-0001` | 8 | 17 | 95 |
| `user-0042` | 77 | 93 | 58 |
| `user-0100` | 84 | 91 | 52 |
| `user-0777` | 48 | 92 | 9 |

Now turn on both flags at a 10% rollout (`bucket < 10`):

- **Independent hashing (flag key included):** `model_v2` receives 110 users and `prompt_v2` receives 94 users. The expected count is $1{,}000 \times 0.10 = 100.0$ with standard deviation $\sqrt{1{,}000 \times 0.10 \times 0.90} = 9.49$, so both 110 and 94 sit well within normal variance. Only 10 users receive both changes at once (right on the expected $10\% \times 10\% = 1\%$ overlap).
- **Correlated hashing (flag key omitted):** Both flags hit the exact same 89 users, so all 89 users receive both changes together (100% overlap). A metric regression could not be blamed on the model or the prompt alone.

Next ramp `model_v2` from 10% to 25%. Because `bucket < 10` guarantees `bucket < 25`, all 110 original users stay on `model_v2` (110 retained, 0 dropped), and 164 new users join them for 274 total.

Finally, test the kill switch with `user-0042` on the allowlist and `user-0001` in bucket 8. In normal mode at 10%, both receive `model_v2`. Flipping `kill_switch = True` overrides both the allowlist and the percentage rule, sending both users back to `model_v1` immediately.

## Flag hygiene

Flags are easy to add and easy to forget. Old flags create dead code branches, complicate debugging, and risk someone accidentally flipping an obsolete model back on. Record an owner and expiration date when creating each flag. Once a release reaches 100% and stabilizes, remove the flag check and delete the retired model branch in a follow-up pull request.

## Code

This standard-library script reproduces every bucket, overlap count, ramp check, and kill-switch override above.

```python
import hashlib
import math

def bucket(user_id, flag_key, salt="exp-2026", mod=100):
    raw = f"{salt}:{flag_key}:{user_id}".encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:8], 16) % mod

def bucket_no_flag(user_id, salt="exp-2026", mod=100):
    raw = f"{salt}:{user_id}".encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:8], 16) % mod

for u in ("user-0001", "user-0042", "user-0100", "user-0777"):
    print(f"{u}: model_v2={bucket(u, 'model_v2'):2d} prompt_v2={bucket(u, 'prompt_v2'):2d} no_flag={bucket_no_flag(u):2d}")

users = [f"user-{i:04d}" for i in range(1000)]
m_10 = {u for u in users if bucket(u, "model_v2") < 10}
p_10 = {u for u in users if bucket(u, "prompt_v2") < 10}
m_cor = {u for u in users if bucket_no_flag(u) < 10}
p_cor = {u for u in users if bucket_no_flag(u) < 10}

print(f"independent: model_v2={len(m_10)} prompt_v2={len(p_10)} both={len(m_10 & p_10)}")
print(f"correlated:  model_v2={len(m_cor)} prompt_v2={len(p_cor)} both={len(m_cor & p_cor)}")
print(f"expected={1000 * 0.10:.1f} std_dev={math.sqrt(1000 * 0.10 * 0.90):.2f}")

m_25 = {u for u in users if bucket(u, "model_v2") < 25}
print(f"ramp 10->25%: at_25={len(m_25)} retained={len(m_10 & m_25)} dropped={len(m_10 - m_25)} added={len(m_25 - m_10)}")

def evaluate_model(user_id, rollout_pct=10, kill_switch=False, allowlist=()):
    if kill_switch:
        return "model_v1"
    if user_id in allowlist:
        return "model_v2"
    return "model_v2" if bucket(user_id, "model_v2") < rollout_pct else "model_v1"

for u in ("user-0001", "user-0042"):
    print(u, "normal:", evaluate_model(u, 10, False, ("user-0042",)), "kill:", evaluate_model(u, 10, True, ("user-0042",)))
```

## Where this shows up in LLMs

An LLM application changes on many axes besides model weights: system prompts, temperature settings, retrieval chunk sizes, rerankers, and tool definitions. Teams wrap each change in its own salted flag, log the exact flag variant alongside every trace and user feedback event, and pair flag rollouts with canary metrics. When a provider deprecates a model or a prompt causes unexpected refusals, a kill switch lets on-call engineers revert traffic in seconds without waiting for a container build.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why did omitting the flag key from the hash produce 89 overlapping users between model_v2 and prompt_v2?",
      "options": [
        "Every user was placed in bucket 0",
        "SHA-256 produces fewer buckets without a flag key",
        "Both flags computed the exact same bucket for each user ID, so 100% of users in one rollout entered the other",
        "The allowlist forced all 89 users into both flags"
      ],
      "answer": 2,
      "explain": "Without the flag key, hash(salt:user_id) is identical for both experiments. Including the flag key breaks that correlation, dropping overlap from 89 users down to 10."
    },
    {
      "q": "Why should a kill switch be evaluated before allowlist and percentage rules?",
      "options": [
        "To guarantee even internal or allowlisted users fall back immediately during an incident",
        "To avoid hashing user IDs when rollouts are healthy",
        "To increase the rollout percentage automatically",
        "Because allowlists cannot override percentage rules"
      ],
      "answer": 0,
      "explain": "During a severe outage or regression, the kill switch must act as a top-level circuit breaker that sends all requests back to the safe default model."
    },
    {
      "q": "When ramping model_v2 from 10% to 25% in the worked example, how many of the original 110 users were dropped back to model_v1?",
      "options": [
        "10",
        "164",
        "11",
        "0"
      ],
      "answer": 3,
      "explain": "Every user with bucket < 10 also satisfies bucket < 25, so all 110 users stay on model_v2 and 164 new users join them (total 274)."
    },
    {
      "q": "A 10% rollout over 1,000 users assigns 110 users to model_v2. Is the hash function broken?",
      "options": [
        "Yes, deterministic hashing must always return exactly 100 users",
        "No, the standard deviation is 9.49, so 110 is just over one standard deviation from the expected 100",
        "Yes, modulo 100 cannot produce values above 100",
        "No, only because allowlisted users were excluded"
      ],
      "answer": 1,
      "explain": "For N = 1,000 and p = 0.10, expected count is 100 and std dev is sqrt(1000 x 0.10 x 0.90) = 9.49. Observing 110 or 94 is normal random variation across hash buckets."
    }
  ]
}
```
