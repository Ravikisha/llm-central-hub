---
title: "Capstone: inference engine"
summary: "Build a minimal token-generation engine with a KV cache, continuous batching scheduler, latency tracking, and memory-bound correctness tests."
---

A language model generates text one token at a time, and naive decoding wastes compute by re-reading the entire prompt at every step. Serving multiple users at once adds a second problem: fixed batches leave GPU slots sitting idle while short requests wait for long ones to finish. In this capstone, you build a small local inference engine that fixes both issues with a key-value (KV) cache, an iteration-level scheduler, explicit memory accounting, and latency metrics.

## Serving pipeline

Read the diagram from left to right. Incoming requests enter a queue and wait for a slot in the continuous batching scheduler. Each iteration runs either a parallel prefill step for a newly admitted prompt or a single-token decode step for an active request, reading and appending to a bounded KV cache pool. Finished tokens stream back to the caller while a logger records latency, throughput, and memory use.

```mermaid
flowchart LR
    Q["Request queue"] --> S["Scheduler (max batch)"]
    S --> P["Prefill (prompt tokens)"]
    S --> D["Decode (one token)"]
    P --> KV["KV cache pool (bounded)"]
    D --> KV
    KV --> SM["Sampler (temp, top-p)"]
    SM --> O["Streamed tokens"]
    SM --> S
    O --> M["Metrics (TTFT, TPOT, tok/s)"]
```

## Project scope

Build a local Python prototype that simulates and verifies the core serving loop for a small decoder-only model. You do not need a GPU or a multi-billion-parameter checkpoint; a tiny NumPy attention block proves mathematical correctness, and a discrete-tick scheduler verifies batching behavior in under a second.

Your engine must:

- Implement cached single-token causal decoding and assert that its outputs match full-sequence recomputation within tight floating-point tolerance.
- Track KV cache bytes per active request and enforce a hard pool limit that queues or rejects new requests before memory overflows.
- Compare static batching (waiting for the longest request in a batch) against iteration-level continuous batching (admitting a waiting request as soon as a slot frees up).
- Report time to first token (TTFT), time per output token (TPOT), idle slot-ticks, and overall output token throughput.

Out of scope for this capstone: multi-GPU tensor parallelism, custom CUDA or Triton kernels, quantization schemes, and HTTP networking servers. Keeping the core loop in Python makes every scheduling and memory bug easy to reproduce and test.

## Milestones

Complete these stages in order and verify each one with assertions before moving on.

1. **Exact KV-cached decoding.** Write a naive full-sequence causal attention function and a step-by-step version that stores past keys and values. Verify that both produce identical outputs for a seeded random token sequence.
2. **Memory accounting and pool guard.** Implement the KV cache size formula and a fixed-capacity pool (or block table) that allocates slots on prefill and frees them on completion or cancellation. Write a unit test that fills the pool and confirms admission pauses instead of exceeding the cap.
3. **Iteration-level scheduler.** Build a tick-based simulator supporting both static batching and continuous batching for a fixed `max_batch` size. Record start tick, first-token tick, and completion tick for every request.
4. **Workload comparison.** Run both schedulers on at least three arrival patterns (uniform lengths, mixed short and long outputs, and bursty arrivals). Summarize TTFT, TPOT, idle slot-ticks, and throughput side by side.

## Formulas and worked example

For a decoder-only transformer storing keys and values in a KV cache, total cache memory across active sequences is:

$$
M_{\text{KV}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot S \cdot B \cdot b
$$

Here the factor of $2$ counts both key and value tensors, $L$ is the number of transformer layers, $n_{\text{kv}}$ is the number of key-value heads per layer, $d_{\text{head}}$ is the dimension of each head, $S$ is sequence length (prompt plus generated tokens), $B$ is batch size, and $b$ is bytes per element (such as 2 bytes for 16-bit floating point).

We measure serving performance with three core numbers:

- **TTFT** (time to first token): elapsed time from request arrival to the first output token, covering queueing plus prefill and the first decode step.
- **TPOT** (time per output token): average time between consecutive output tokens after the first token arrives.
- **Throughput**: total generated output tokens divided by total elapsed ticks or seconds.

Consider an illustrative small model with $L = 12$, $n_{\text{kv}} = 4$, $d_{\text{head}} = 64$, and $b = 2$ bytes. One token across all layers consumes:

$$
2 \times 12 \times 4 \times 64 \times 2 = 12{,}288\text{ bytes } (12.0\text{ KiB})
$$

With $B = 8$ concurrent sequences of length $S = 512$, the KV cache uses $12{,}288 \times 512 \times 8 = 50{,}331{,}648$ bytes ($48.0\text{ MiB}$, where $1\text{ MiB} = 1{,}048{,}576$ bytes). Raising sequence length fourfold to $S = 2048$ multiplies cache usage fourfold to $201{,}326{,}592$ bytes ($192.0\text{ MiB}$).

Now compare static and continuous batching on an illustrative trace with `max_batch = 2`. Each request needs 1 prefill tick when admitted, then generates 1 output token per decode tick:

- `R1`: arrives at tick 0, 1 prefill tick, 4 decode tokens.
- `R2`: arrives at tick 0, 1 prefill tick, 2 decode tokens.
- `R3`: arrives at tick 1, 1 prefill tick, 3 decode tokens.

| Scheduler | Total ticks | Idle slot-ticks | Output tokens | Throughput (tok/tick) | Mean TTFT (ticks) | R3 TTFT (ticks) |
|---|---:|---:|---:|---:|---:|---:|
| Static batching | 9 | 6 | 9 | 1.000 | 3.333 | 6 |
| Continuous batching | 7 | 2 | 9 | 1.286 | 2.667 | 4 |

Under static batching, `R2` finishes at tick 3, yet slot 2 stays idle during ticks 3 and 4 while `R1` finishes decoding. `R3` cannot enter until tick 5, runs alone in a second batch, and leaves slot 2 idle for ticks 5 through 8 (6 idle slot-ticks total). Under continuous batching, `R3` takes slot 2 at tick 3 immediately after `R2` exits, finishing at tick 7 with only 2 idle slot-ticks. Both schedulers give TPOT = 1.0 tick per token once decoding starts, while continuous batching lifts throughput from 1.000 to 1.286 tok/tick and cuts `R3`'s TTFT from 6 ticks to 4.

## Evaluation rubric

| Criterion | Meets expectations | Strong submission |
|---|---|---|
| Cache correctness | Cached decoding matches full recomputation with `np.allclose` | Tested across multiple sequence lengths and random seeds |
| Memory safety | KV bytes formula implemented with an explicit pool limit | Block-level allocation with verified cleanup on completion and cancellation |
| Scheduler efficiency | Static and continuous schedulers run on identical arrivals | Tested across bursty and mixed-length workloads with preemption notes |
| Metrics and reproducibility | Reports TTFT, TPOT, idle slots, and throughput from seeded inputs | Clean summary table comparing memory and latency trade-offs |

## What to hand in

Submit a self-contained repository containing:

- The cached attention check, KV memory pool module, and static/continuous scheduler implementation.
- Automated unit tests covering numerical equivalence, memory exhaustion guards, and slot release on request exit.
- A short report summarizing at least three workload traces with TTFT, TPOT, idle slot-ticks, throughput, and peak KV usage.

## Common pitfalls and stretch goals

Inference engines break in subtle ways when state crosses request boundaries. The first trap is mixing up causal masking during prefill and decode: when decoding token $t$ with a KV cache containing tokens $0 \dots t$, the query attends to every cached key and needs no future mask, whereas prefill still needs a causal mask. The second trap is leaking KV cache slots when a request ends early or hits a stop token, which silently drains capacity until the server stalls. The third trap is optimizing only average throughput while ignoring TTFT spikes for newly arrived requests waiting behind long decodes.

Once the starter assertions pass, try one stretch goal:

- Replace flat per-request buffers with fixed-size paged KV blocks (for example, 16 tokens per block) and track internal fragmentation waste.
- Add greedy and temperature-scaled sampling plus stop-token handling so requests exit dynamically instead of always running a preset length.
- Model prefill cost as proportional to prompt length instead of 1 fixed tick, and observe how long prompts delay active decodes (chunked prefill motivation).

## Python starter with assertions

This starter verifies the KV memory math, checks cached causal attention against full recomputation using NumPy, and reproduces the static versus continuous batching comparison.

```python
import numpy as np

# Part A: KV cache memory calculation (illustrative model)
layers = 12
n_kv_heads = 4
d_head = 64
bytes_per_elem = 2  # 16-bit floating point

bytes_per_token = 2 * layers * n_kv_heads * d_head * bytes_per_elem
mib = 1024 * 1024

for seq_len, batch_size in [(512, 8), (2048, 8)]:
    total_bytes = bytes_per_token * seq_len * batch_size
    print(f"KV S={seq_len} B={batch_size}: {total_bytes} bytes ({total_bytes / mib:.1f} MiB)")

print(f"bytes_per_token: {bytes_per_token} ({bytes_per_token / 1024:.1f} KiB)")

# Part B: Tiny cached vs uncached causal attention check
rng = np.random.default_rng(0)
seq = 5
d = 4
x = rng.normal(size=(seq, d))
Wq = rng.normal(size=(d, d))
Wk = rng.normal(size=(d, d))
Wv = rng.normal(size=(d, d))

def causal_attention_full(tokens):
    q = tokens @ Wq
    k = tokens @ Wk
    v = tokens @ Wv
    scores = (q @ k.T) / np.sqrt(d)
    mask = np.triu(np.ones((len(tokens), len(tokens)), dtype=bool), k=1)
    scores = np.where(mask, -np.inf, scores)
    scores -= scores.max(axis=-1, keepdims=True)
    w = np.exp(scores)
    w /= w.sum(axis=-1, keepdims=True)
    return w @ v

def decode_with_kv_cache(tokens):
    k_cache, v_cache, outputs = [], [], []
    for t in range(len(tokens)):
        tok = tokens[t : t + 1]
        q_t = tok @ Wq
        k_t = tok @ Wk
        v_t = tok @ Wv
        k_cache.append(k_t)
        v_cache.append(v_t)
        k_all = np.vstack(k_cache)
        v_all = np.vstack(v_cache)
        scores = (q_t @ k_all.T) / np.sqrt(d)
        scores -= scores.max(axis=-1, keepdims=True)
        w = np.exp(scores)
        w /= w.sum(axis=-1, keepdims=True)
        outputs.append(w @ v_all)
    return np.vstack(outputs)

full_out = causal_attention_full(x)
cached_out = decode_with_kv_cache(x)
max_diff = float(np.max(np.abs(full_out - cached_out)))
print(f"cached_vs_full_max_diff: {max_diff:.2e}")
assert np.allclose(full_out, cached_out, atol=1e-12)

# Part C: Static vs continuous batching simulation
requests_spec = [
    {"id": "R1", "arrive": 0, "prefill": 1, "decode": 4},
    {"id": "R2", "arrive": 0, "prefill": 1, "decode": 2},
    {"id": "R3", "arrive": 1, "prefill": 1, "decode": 3},
]
MAX_BATCH = 2

def summarize(name, finished, total_ticks, idle_slot_ticks):
    finished = sorted(finished, key=lambda r: r["id"])
    total_out = sum(r["decode"] for r in finished)
    ttfts = {r["id"]: r["first_tok"] - r["arrive"] for r in finished}
    tpots = {
        r["id"]: (r["done"] - r["first_tok"]) / (r["decode"] - 1) if r["decode"] > 1 else 0.0
        for r in finished
    }
    throughput = total_out / total_ticks
    mean_ttft = sum(ttfts.values()) / len(ttfts)
    return {
        "mode": name,
        "total_ticks": total_ticks,
        "idle_slot_ticks": idle_slot_ticks,
        "throughput": throughput,
        "ttfts": ttfts,
        "mean_ttft": mean_ttft,
        "tpots": tpots,
    }

def sim_static_batching(specs, max_batch):
    pending = [dict(r, first_tok=None, done=None, rem_p=r["prefill"], rem_d=r["decode"]) for r in specs]
    pending.sort(key=lambda r: (r["arrive"], r["id"]))
    active, finished = [], []
    tick, idle_slot_ticks = 0, 0
    while pending or active:
        if not active:
            arrived = [r for r in pending if r["arrive"] <= tick]
            if not arrived:
                tick += 1
                continue
            for r in arrived[:max_batch]:
                pending.remove(r)
                active.append(r)
        busy = 0
        for r in active:
            if r["rem_p"] > 0:
                r["rem_p"] -= 1
                busy += 1
            elif r["rem_d"] > 0:
                r["rem_d"] -= 1
                busy += 1
                if r["first_tok"] is None:
                    r["first_tok"] = tick + 1
                if r["rem_d"] == 0:
                    r["done"] = tick + 1
        idle_slot_ticks += max_batch - busy
        tick += 1
        if all(r["done"] is not None for r in active):
            finished.extend(active)
            active = []
    return summarize("static", finished, tick, idle_slot_ticks)

def sim_continuous_batching(specs, max_batch):
    pending = [dict(r, first_tok=None, done=None, rem_p=r["prefill"], rem_d=r["decode"]) for r in specs]
    pending.sort(key=lambda r: (r["arrive"], r["id"]))
    active, finished = [], []
    tick, idle_slot_ticks = 0, 0
    while pending or active:
        while len(active) < max_batch:
            arrived = [r for r in pending if r["arrive"] <= tick]
            if not arrived:
                break
            r = arrived[0]
            pending.remove(r)
            active.append(r)
        busy = 0
        newly_done = []
        for r in active:
            if r["rem_p"] > 0:
                r["rem_p"] -= 1
                busy += 1
            elif r["rem_d"] > 0:
                r["rem_d"] -= 1
                busy += 1
                if r["first_tok"] is None:
                    r["first_tok"] = tick + 1
                if r["rem_d"] == 0:
                    r["done"] = tick + 1
                    newly_done.append(r)
        idle_slot_ticks += max_batch - busy
        tick += 1
        for r in newly_done:
            active.remove(r)
            finished.append(r)
    return summarize("continuous", finished, tick, idle_slot_ticks)

st = sim_static_batching(requests_spec, MAX_BATCH)
co = sim_continuous_batching(requests_spec, MAX_BATCH)

for res in (st, co):
    print(
        f"{res['mode']}: ticks={res['total_ticks']} idle_slots={res['idle_slot_ticks']} "
        f"throughput={res['throughput']:.3f} tok/tick mean_ttft={res['mean_ttft']:.3f} "
        f"ttfts={res['ttfts']} tpots={res['tpots']}"
    )

assert bytes_per_token == 12288
assert st["total_ticks"] == 9
assert st["idle_slot_ticks"] == 6
assert round(st["throughput"], 3) == 1.000
assert round(st["mean_ttft"], 3) == 3.333
assert co["total_ticks"] == 7
assert co["idle_slot_ticks"] == 2
assert round(co["throughput"], 3) == 1.286
assert round(co["mean_ttft"], 3) == 2.667
print("Inference engine starter assertions passed.")
```

## Where this shows up in LLMs

Production LLM serving engines combine KV caching, paged block allocation, and iteration-level scheduling to handle thousands of concurrent requests without running out of memory. Understanding these mechanics explains why long contexts consume device memory linearly per token, why grouped-query attention shrinks $n_{\text{kv}}$ to save cache space, and why TTFT and TPOT move separately under heavy load.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the KV cache memory formula, what happens to total cache bytes if you quadruple the sequence length S while holding all other settings fixed?",
      "options": [
        "It stays the same because keys and values are overwritten",
        "It doubles",
        "It quadruples",
        "It increases sixteenfold"
      ],
      "answer": 2,
      "explain": "KV cache memory grows linearly with sequence length S. In the worked example, raising S from 512 to 2048 raises memory from 48.0 MiB to 192.0 MiB."
    },
    {
      "q": "Why does continuous batching beat static batching in the worked example?",
      "options": [
        "It admits R3 as soon as R2 finishes instead of leaving slot 2 idle until R1 completes",
        "It removes the need for a prefill step",
        "It cuts the size of the KV cache per token in half",
        "It stops R1 after two output tokens"
      ],
      "answer": 0,
      "explain": "Iteration-level scheduling frees finished slots immediately, cutting idle slot-ticks from 6 to 2 and reducing total ticks from 9 to 7."
    },
    {
      "q": "When running single-token decode with a KV cache holding tokens 0 through t, why is no future causal mask needed for token t?",
      "options": [
        "Because softmax ignores negative scores",
        "Because token t uses random keys",
        "Because future tokens are masked inside the sampler",
        "Because no future tokens exist in the cache yet"
      ],
      "answer": 3,
      "explain": "During step-by-step decoding, the cache only contains past tokens and the current token, so every cached key is valid to attend to."
    },
    {
      "q": "Which metric best captures how long a newly arrived user waits before seeing the first streamed token?",
      "options": [
        "TPOT",
        "TTFT",
        "KV bytes per layer",
        "Idle slot-ticks"
      ],
      "answer": 1,
      "explain": "Time to first token (TTFT) measures queueing delay plus prefill and the first decode step. TPOT only tracks spacing between later tokens."
    }
  ]
}
```
