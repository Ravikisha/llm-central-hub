---
title: "Project: build a minimal inference engine"
summary: "Build a continuous-batching inference engine with prefill, decode, and a KV budget, then prove it matches static batching outputs in fewer steps."
---

A single-request inference loop is easy to write, yet real serving systems must handle many requests whose prompts and answers have very different lengths. Static batching groups requests together and waits until the longest one finishes before starting the next batch, leaving finished batch slots idle. Continuous batching (iteration-level scheduling) checks every step: as soon as one request finishes, it frees its slot and KV memory so a waiting request can enter immediately.

## What you will build

A pure-NumPy inference engine pairing a tiny seeded causal attention model with two schedulers: a static batching baseline and a continuous-batching loop with a fixed `kv_budget`. Both engines run prefill once per prompt, decode one token per step using each request's KV cache, support greedy decoding and seeded temperature sampling, and record per-request time to first token (TTFT), finish step, slot utilization, and tokens per step.

## The design

Every engine iteration advances by one scheduling step. At the start of a step, the continuous scheduler admits waiting prompts whenever a batch slot and enough KV budget are free, runs one-token decode steps for existing active requests, and immediately retires any request that hits `eos_token` or `max_new`.

```mermaid
flowchart LR
    Q["waiting request queue"] --> AD{"slot and KV budget free?"}
    AD -->|"yes"| PF["prefill prompt, create KV cache"]
    AD -->|"no"| DC["decode 1 token per active request"]
    PF --> DC
    DC --> DN{"eos or max_new reached?"}
    DN -->|"yes"| RT["retire request, free slot and KV"]
    DN -->|"no"| NX["keep active for next step"]
    RT -.->|"next step"| AD
    NX -.->|"next step"| AD
```

Because each request carries its own KV cache tuple `(K, V)` and position counter `pos`, the scheduler can mix a newly prefilled request with older decoding requests in the exact same step without recomputing earlier tokens.

## Step by step

1. **Define the tiny causal model.** Build `TinyCausalLM` with token embeddings, positional embeddings, projection matrices `Wq`, `Wk`, `Wv`, `Wo`, and output head `Wu`. Implement `prefill` (full causal attention returning the first logits and initial `(K, V)` cache) and `decode_step` (appends one key and value row and attends over the cached history).
2. **Add deterministic token sampling.** Write `sample_token` so `temperature == 0.0` picks `argmax`, while positive temperatures divide logits by `temperature`, apply softmax, and sample with a seeded NumPy generator.
3. **Implement the static batching baseline.** Take `max_batch_size` requests from the queue, prefill them on the first step of the batch, and loop decoding until `all(st["done"] for st in states)`. Count `total_slots` including slots held idle by requests that finished early.
4. **Implement continuous batching.** On each step, add `max_batch_size` to `total_slots`. Admit waiting requests while `len(active) < max_batch_size` and `kv_used() + len(prompt) <= kv_budget`. Mark freshly prefilled requests so they do not also decode in the same step. Decode all remaining active requests that fit within `kv_budget`, then retire finished requests immediately.
5. **Measure utilization and throughput.** Define slot utilization and token throughput as:
   $$\text{utilization} = \frac{\text{active\_slots}}{\text{total\_slots}}, \qquad \text{throughput} = \frac{\text{total\_tokens}}{\text{steps}}$$
   Here `active_slots` counts every prefill or decode call that emits a token, `total_slots` counts all batch slot-steps allocated across the run, and `steps` is the total number of engine iterations until the queue and active list are both empty. Both metrics also track `ttft` (global step when the first token is emitted) and `finish` (global step when the final token is emitted) for each request.
6. **Verify exact equivalence.** Run both schedulers with greedy decoding on the same four requests and assert that every request generates the identical token sequence while continuous batching uses fewer steps, higher slot utilization, and higher throughput.

## The worked example

Run four illustrative requests with `max_batch_size = 2`, `kv_budget = 32`, and `eos_token = 0`: `R1` (prompt length 3, `max_new = 2`), `R2` (prompt length 4, `max_new = 7`), `R3` (prompt length 3, `max_new = 3`), and `R4` (prompt length 3, `max_new = 2`). Together they generate `2 + 7 + 3 + 2 = 14` tokens.

Under **static batching**, batch 1 runs `R1` and `R2`. `R1` finishes at step `2`, yet batch 1 cannot admit `R3` until `R2` finishes at step `7`, leaving one slot idle for five steps (`3` through `7`). Batch 2 starts `R3` and `R4` at step `8`: `R4` finishes at step `9` and `R3` finishes at step `10`, wasting one more slot. Total: `10` steps, `14/20 = 0.7` utilization, and `1.4` tokens per step.

Under **continuous batching**, the engine refills each freed slot immediately:

- **Steps 1 to 2:** `R1` and `R2` prefill at step `1`. `R1` emits its second token at step `2` and retires immediately.
- **Steps 3 to 5:** `R3` enters at step `3`, decodes at steps `4` and `5`, and retires right as `R2` finishes step `5`.
- **Steps 6 to 7:** `R4` enters at step `6`, decodes at step `7`, and finishes alongside `R2`. Total: `7` steps, `14/14 = 1.0` utilization, and `2.0` tokens per step.

| Request | Generated tokens | Static (TTFT, finish) | Continuous (TTFT, finish) |
| --- | --- | --- | --- |
| R1 | `[20, 3]` | (1, 2) | (1, 2) |
| R2 | `[19, 12, 13, 23, 16, 18, 6]` | (1, 7) | (1, 7) |
| R3 | `[2, 7, 8]` | (8, 10) | (3, 5) |
| R4 | `[6, 11]` | (8, 9) | (6, 7) |

Both schedulers produce the exact same token lists for all four requests. Continuous batching cuts `R3`'s finish step in half (from `10` to `5`), lowers `R3`'s TTFT from `8` to `3`, raises utilization from `0.7` to `1.0`, and boosts throughput from `1.4` to `2.0` tokens per step.

## The code

Run the block below to execute both schedulers on the seeded causal model, print the summary and per-request table, check seeded temperature sampling, and run all assertions.

```python
import numpy as np


def softmax(x):
    shifted = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=-1, keepdims=True)


class TinyCausalLM:
    def __init__(self, vocab_size=24, d_model=16, max_len=32, seed=0):
        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.E = rng.normal(0, 0.5, (vocab_size, d_model))
        self.P = rng.normal(0, 0.1, (max_len, d_model))
        self.Wq = rng.normal(0, d_model ** -0.5, (d_model, d_model))
        self.Wk = rng.normal(0, d_model ** -0.5, (d_model, d_model))
        self.Wv = rng.normal(0, d_model ** -0.5, (d_model, d_model))
        self.Wo = rng.normal(0, d_model ** -0.5, (d_model, d_model))
        self.Wu = rng.normal(0, d_model ** -0.5, (d_model, vocab_size))

    def prefill(self, prompt_tokens):
        n = len(prompt_tokens)
        X = self.E[prompt_tokens] + self.P[np.arange(n)]
        Q, K, V = X @ self.Wq, X @ self.Wk, X @ self.Wv
        S = (Q @ K.T) / np.sqrt(self.d_model)
        S[np.triu(np.ones((n, n), dtype=bool), 1)] = -np.inf
        H = X + (softmax(S) @ V) @ self.Wo
        return H[-1] @ self.Wu, (K, V)

    def decode_step(self, token_id, pos, kv_cache):
        Kc, Vc = kv_cache
        x = self.E[token_id] + self.P[pos]
        Kc = np.vstack([Kc, (x @ self.Wk)[None, :]])
        Vc = np.vstack([Vc, (x @ self.Wv)[None, :]])
        s = (Kc @ (x @ self.Wq)) / np.sqrt(self.d_model)
        h = x + (softmax(s) @ Vc) @ self.Wo
        return h @ self.Wu, (Kc, Vc)


def sample_token(logits, temperature=0.0, rng=None):
    if temperature == 0.0:
        return int(np.argmax(logits))
    probs = softmax(logits / temperature)
    return int(rng.choice(len(probs), p=probs))


def run_static_batch(model, requests, max_batch_size=2, eos_token=0):
    queue = list(requests)
    outputs, metrics = {}, {}
    step = total_slots = active_slots = 0

    while queue:
        batch_reqs = queue[:max_batch_size]
        queue = queue[max_batch_size:]

        step += 1
        states = []
        for req in batch_reqs:
            logits, kv = model.prefill(req["prompt"])
            tok = sample_token(logits, temperature=0.0)
            done = (tok == eos_token) or (1 >= req["max_new"])
            states.append({
                "id": req["id"],
                "ttft": step,
                "generated": [tok],
                "kv": kv,
                "pos": len(req["prompt"]),
                "max_new": req["max_new"],
                "done": done,
                "finish": step if done else None,
            })
            total_slots += 1
            active_slots += 1

        while not all(st["done"] for st in states):
            step += 1
            total_slots += max_batch_size
            for st in states:
                if st["done"]:
                    continue
                active_slots += 1
                logits, kv = model.decode_step(st["generated"][-1], st["pos"], st["kv"])
                tok = sample_token(logits, temperature=0.0)
                st["kv"] = kv
                st["pos"] += 1
                st["generated"].append(tok)
                if tok == eos_token or len(st["generated"]) >= st["max_new"]:
                    st["done"] = True
                    st["finish"] = step

        for st in states:
            outputs[st["id"]] = st["generated"]
            metrics[st["id"]] = {"ttft": st["ttft"], "finish": st["finish"]}

    return outputs, metrics, step, active_slots, total_slots


def run_continuous_batch(model, requests, max_batch_size=2, kv_budget=32, eos_token=0):
    queue = list(requests)
    active = []
    outputs, metrics = {}, {}
    step = total_slots = active_slots = 0

    def kv_used():
        return sum(st["kv"][0].shape[0] for st in active)

    while queue or active:
        step += 1
        total_slots += max_batch_size

        while queue and len(active) < max_batch_size:
            nxt = queue[0]
            if kv_used() + len(nxt["prompt"]) > kv_budget:
                break
            queue.pop(0)
            logits, kv = model.prefill(nxt["prompt"])
            tok = sample_token(logits, temperature=0.0)
            active.append({
                "id": nxt["id"],
                "ttft": step,
                "generated": [tok],
                "kv": kv,
                "pos": len(nxt["prompt"]),
                "max_new": nxt["max_new"],
                "done": (tok == eos_token) or (1 >= nxt["max_new"]),
                "prefilled_this_step": True,
            })
            active_slots += 1

        for st in active:
            if st["prefilled_this_step"]:
                st["prefilled_this_step"] = False
                continue
            if kv_used() + 1 > kv_budget:
                continue
            active_slots += 1
            logits, kv = model.decode_step(st["generated"][-1], st["pos"], st["kv"])
            tok = sample_token(logits, temperature=0.0)
            st["kv"] = kv
            st["pos"] += 1
            st["generated"].append(tok)
            if tok == eos_token or len(st["generated"]) >= st["max_new"]:
                st["done"] = True

        still_active = []
        for st in active:
            if st["done"]:
                outputs[st["id"]] = st["generated"]
                metrics[st["id"]] = {"ttft": st["ttft"], "finish": step}
            else:
                still_active.append(st)
        active = still_active

    return outputs, metrics, step, active_slots, total_slots


model = TinyCausalLM(vocab_size=24, d_model=16, max_len=32, seed=0)
requests = [
    {"id": "R1", "prompt": [3, 5, 7], "max_new": 2},
    {"id": "R2", "prompt": [2, 4, 6, 8], "max_new": 7},
    {"id": "R3", "prompt": [1, 9, 11], "max_new": 3},
    {"id": "R4", "prompt": [5, 10, 12], "max_new": 2},
]

s_out, s_met, s_steps, s_act, s_tot = run_static_batch(model, requests, max_batch_size=2, eos_token=0)
c_out, c_met, c_steps, c_act, c_tot = run_continuous_batch(model, requests, max_batch_size=2, kv_budget=32, eos_token=0)

total_tokens = sum(len(v) for v in s_out.values())
print(f"total generated tokens: {total_tokens}")
print(f"static:     steps={s_steps}, active_slots={s_act}/{s_tot} ({round(s_act / s_tot, 3)}), tok/step={round(total_tokens / s_steps, 3)}")
print(f"continuous: steps={c_steps}, active_slots={c_act}/{c_tot} ({round(c_act / c_tot, 3)}), tok/step={round(total_tokens / c_steps, 3)}")
for req in requests:
    rid = req["id"]
    print(f"  {rid}: tokens={c_out[rid]}, static=(ttft {s_met[rid]['ttft']}, finish {s_met[rid]['finish']}), cont=(ttft {c_met[rid]['ttft']}, finish {c_met[rid]['finish']})")

# Check that seeded temperature sampling returns valid token IDs
rng = np.random.default_rng(7)
logits, _ = model.prefill([3, 5, 7])
sampled = [sample_token(logits, temperature=0.8, rng=rng) for _ in range(5)]
print(f"sampled (T=0.8, seed=7): {sampled}")

assert s_out == c_out
assert c_steps == 7 and s_steps == 10
assert c_act == s_act == 14
assert c_tot == 14 and s_tot == 20
assert (c_act / c_tot) > (s_act / s_tot)
assert (total_tokens / c_steps) > (total_tokens / s_steps)
assert all(0 <= t < 24 for t in sampled)
print("all tests passed")
```

With `temperature = 0.8` and `seed = 7`, the sampler draws `[16, 22, 20, 8, 8]` from the first prompt's logits, confirming non-greedy decoding works deterministically. Note that a very small `kv_budget` could stall decoding if all active requests run out of room at once; production engines handle that by preempting the newest request back to the waiting queue.

## Extend it

1. Replace each request's `(K, V)` arrays with the `PagedKVCacheManager` from the KV cache manager project so the engine shares system-prompt blocks across concurrent requests.
2. Add preemption when `kv_used() + 1 > kv_budget` by returning the newest active request to the front of the queue and freeing its KV slots so older requests finish without stalling.
3. Add top-$p$ (nucleus) sampling inside `sample_token` and give each request its own `temperature` and `top_p` fields plus an optional arrival step.

## Where this shows up in LLMs

High-throughput LLM serving engines combine iteration-level continuous batching with paged KV cache management so GPUs stay saturated even when short chat replies and long reasoning traces arrive together. Separating prefill from decode scheduling also lets systems cap time to first token without starving already-streaming users.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does static batching waste 6 slot-steps in the worked example?",
      "options": [
        "Because prefill runs twice for every prompt",
        "Because finished requests keep occupying their batch slots until the longest request in the batch finishes",
        "Because greedy decoding skips every second step",
        "Because the KV cache budget is exceeded at step 5"
      ],
      "answer": 1,
      "explain": "R1 finishes at step 2 while R2 runs until step 7 (5 idle slots), and R4 finishes at step 9 while R3 runs until step 10 (1 idle slot). Continuous batching fills those slots right away."
    },
    {
      "q": "In the worked example, how much does continuous batching reduce R3's time to first token (TTFT) compared with static batching?",
      "options": [
        "From 8 down to 3",
        "From 10 down to 5",
        "From 7 down to 2",
        "It stays at 1 in both schedulers"
      ],
      "answer": 0,
      "explain": "In static batching, R3 cannot start until batch 1 ends after step 7, so its first token arrives at step 8. In continuous batching, R3 takes R1's freed slot at step 3. The 10-to-5 drop is R3's finish step, not its TTFT."
    },
    {
      "q": "Why does the continuous loop set prefilled_this_step = True when admitting a new request?",
      "options": [
        "To skip updating its KV cache during prefill",
        "To reset its position counter to zero",
        "Because prefill already emitted the request's first token on this step, so decoding it immediately would advance it twice",
        "To prevent it from counting toward total_slots"
      ],
      "answer": 2,
      "explain": "Prefill computes the prompt's KV cache and emits token 1 on the admission step. Without the flag, the decode loop right below would emit token 2 in the same iteration."
    },
    {
      "q": "What should a real engine do if kv_used() + 1 exceeds kv_budget for every active request during decode?",
      "options": [
        "Raise temperature to 2.0",
        "Ignore the causal mask to save memory",
        "Switch from continuous batching back to static batching permanently",
        "Preempt a request back to the waiting queue and free its KV slots so the others can finish"
      ],
      "answer": 3,
      "explain": "Merely skipping decode steps when all active requests are full would deadlock. Preempting one request frees memory so remaining requests finish and release their slots."
    }
  ]
}
```
