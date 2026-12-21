---
title: "Research direction: agentic workload optimisation"
summary: "Multi-step agents repeat shared prefixes and stall on external tool calls, shifting the serving bottleneck toward KV reuse and parallel scheduling."
---

Single-turn chat processes one prompt and streams one answer. An **agentic workflow** loops: it reads a long system prompt and tool schemas, thinks, calls external tools, appends the results, and calls the model again. Without specialised scheduling, the server recomputes the same growing prefix on every turn and lets GPUs sit idle waiting for slow network tools.

Read the sequence diagram below from top to bottom. Comparing the naive loop with the optimised loop shows two separate wins: **prefix KV reuse** avoids re-prefilling shared history, and **parallel tool execution** collapses sequential wait time into the slowest branch.

```mermaid
sequenceDiagram
    participant U as User / Orchestrator
    participant M as LLM Server
    participant T as External Tools
    U->>M: Turn 1: system + tools + task (prefill)
    M-->>U: Emit 3 independent tool calls
    par Parallel tool wave
        U->>T: Call A (400 ms)
        U->>T: Call B (1200 ms)
        U->>T: Call C (350 ms)
    end
    T-->>U: Return all 3 results after 1200 ms
    U->>M: Turn 2: delta tokens only (reuse prefix KV)
    M-->>U: Final answer
```

## Existing work and established algorithms

This section separates **published results** from **proposed ideas** and **unverified hypotheses**.

**Published results.** PagedAttention (Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", 2023) introduced block-level KV sharing across requests, enabling copy-on-write branching and efficient prefix reuse. Production agentic runtimes build on three established strategies:

- **Prefix caching**, which stores KV blocks indexed by token hash or tree prefix so repeated system prompts and prior turns skip prefill math.
- **Parallel tool dispatch**, which parses independent tool calls and launches them concurrently instead of one at a time.
- **Constrained decoding**, which masks invalid tokens during sampling so tool arguments always match the expected JSON schema.

## Open problems and hypotheses

Agent trajectories branch unpredictably and mix bursty compute with long external pauses. Holding an idle agent's KV cache in GPU memory during a multi-second tool call wastes capacity that other users need, yet evicting it forces expensive recomputation when the tool returns.

- **Proposed idea (unverified hypothesis):** Predicting each tool's expected wait time from recent history could guide whether to pin the KV cache in GPU HBM, swap it to host DRAM, or recompute it on return.
- **Proposed idea (unverified hypothesis):** Speculatively starting the next model turn with partial streaming tool outputs (for example, the top search hits before a slow page fetch finishes) could reduce end-to-end latency on retrieval-heavy tasks.
- **Open problem:** Multi-agent graphs create correlated request bursts with shared root prompts; standard first-come-first-served schedulers fail to minimise total workflow completion time (makespan) instead of individual turn latency.

## The formula

For a $T$-step sequential agent trajectory starting with shared prefix length $S_0$ and appending $\Delta$ new tokens per step, total prefill tokens without versus with exact prefix caching are:

$$
N_{\text{naive}} = \sum_{t=0}^{T-1} (S_0 + t\Delta) = T S_0 + \Delta \frac{T(T - 1)}{2}, \qquad N_{\text{cached}} = S_0 + (T - 1)\Delta
$$

Here $T$ is the number of model turns, $S_0$ is the initial prompt and tool-schema length, and $\Delta$ is the new observation and reasoning length added each turn. When $m$ independent tool calls run in parallel instead of sequentially, wave wait time drops from $\sum_{j=1}^{m} L_j$ to $\max_j L_j$, where $L_j$ is tool call $j$'s latency.

## The worked example

The numbers below are illustrative. Take a $T = 6$-step agent trace with $S_0 = 1{,}500$ shared tokens, $\Delta = 300$ new tokens per turn, prefill rate $5{,}000$ tokens/s, decode time $450.0$ ms per turn ($2{,}700.0$ ms total), and six tool calls grouped into two parallel waves of three: `[400, 1200, 350]` ms and `[800, 250, 600]` ms.

| Scenario | Prefill tokens | Prefill time | Tool wait time | End-to-end latency |
|---|---|---|---|---|
| Naive + sequential tools | 13,500 | 2,700.0 ms | 3,600.0 ms | 9,000.0 ms |
| Cached + sequential tools | 3,000 | 600.0 ms | 3,600.0 ms | 6,900.0 ms |
| Cached + parallel tool waves | 3,000 | 600.0 ms | 2,000.0 ms | 5,300.0 ms |

Prefix caching cuts prefill tokens by $4.5\times$ ($13{,}500 \to 3{,}000$). Once prefill shrinks, sequential tool waits make up $52.2\%$ of the remaining $6{,}900.0$ ms latency. Running the two tool waves in parallel cuts tool wait time from $3{,}600.0$ ms to $1{,}200 + 800 = 2{,}000.0$ ms, yielding a $1.7\times$ end-to-end speedup ($9{,}000.0 \to 5{,}300.0$ ms).

## Code

This script checks the closed-form token totals and reproduces every latency figure above.

```python
import numpy as np

# Illustrative 6-step agent trajectory
T = 6
S0 = 1500          # shared system prompt + tool schemas
delta = 300        # new observation + reasoning tokens added per step
prefill_rate = 5000.0  # illustrative prefill throughput (tokens/s)
decode_ms_per_step = 450.0  # illustrative LLM decode time per turn

# Tool call latencies across two waves of 3 independent calls (ms)
tool_times = np.array([400, 1200, 350, 800, 250, 600], dtype=float)
wave1 = tool_times[:3]
wave2 = tool_times[3:]

# Naive vs cached prefill token counts
naive_per_step = [S0 + t * delta for t in range(T)]
cached_per_step = [S0] + [delta] * (T - 1)

naive_total = sum(naive_per_step)
cached_total = sum(cached_per_step)
reuse_ratio = naive_total / cached_total

# Closed-form check
closed_naive = T * S0 + delta * T * (T - 1) // 2
closed_cached = S0 + (T - 1) * delta
assert naive_total == closed_naive and cached_total == closed_cached

# Convert prefill token counts to ms
naive_prefill_ms = (naive_total / prefill_rate) * 1000.0
cached_prefill_ms = (cached_total / prefill_rate) * 1000.0
decode_total_ms = T * decode_ms_per_step

# Sequential tools vs two parallel waves (3 calls each)
seq_tool_ms = float(tool_times.sum())
par_tool_ms = float(wave1.max() + wave2.max())

# End-to-end latency scenarios
naive_seq_ms = naive_prefill_ms + decode_total_ms + seq_tool_ms
cached_seq_ms = cached_prefill_ms + decode_total_ms + seq_tool_ms
cached_par_ms = cached_prefill_ms + decode_total_ms + par_tool_ms

print("naive_per_step:", naive_per_step, "total:", naive_total)
print("cached_per_step:", cached_per_step, "total:", cached_total)
print("prefill_reduction_ratio:", round(reuse_ratio, 2))
print("prefill_ms naive vs cached:", round(naive_prefill_ms, 1), "vs", round(cached_prefill_ms, 1))
print("decode_total_ms:", round(decode_total_ms, 1))
print("tool_ms seq vs par_waves:", round(seq_tool_ms, 1), "vs", round(par_tool_ms, 1))
print("end_to_end_ms naive_seq:", round(naive_seq_ms, 1))
print("end_to_end_ms cached_seq:", round(cached_seq_ms, 1))
print("end_to_end_ms cached_par:", round(cached_par_ms, 1))
print("overall_speedup:", round(naive_seq_ms / cached_par_ms, 2))
print("tool_share_cached_seq_pct:", round(100.0 * seq_tool_ms / cached_seq_ms, 1))
```

## Implementation, benchmarks, and reproducibility

Evaluate agent schedulers on full recorded multi-turn traces rather than isolated single-turn prompts. Track **workflow makespan** (start to final answer), **KV cache hit rate**, **cache swap overhead**, **tool-wait critical path**, and **task completion accuracy** (since truncating observations breaks reasoning). Publish anonymized trace arrival timestamps, tool-latency distributions, cache eviction policies, and memory ceilings so others can replay identical contention patterns. High-value contributions include makespan-aware batch scheduling, tool-pause KV swap controllers, and trace-driven simulation benchmarks.

## Where this shows up in LLMs

Coding assistants, research agents, and automated customer-support workflows generate dozens of chained calls sharing massive system instructions and repository context. Optimising single-turn tokens per second helps, yet prefix reuse and parallel tool scheduling often dominate real user wait time. Tracking where each millisecond goes across prefill, decode, and external calls prevents engineering teams from accelerating a stage that contributes only a small slice of the trajectory.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the 6-step worked example (S_0 = 1,500, delta = 300), how many total prefill tokens does exact prefix caching eliminate?",
      "options": ["1,500 tokens", "3,000 tokens", "10,500 tokens", "13,500 tokens"],
      "answer": 2,
      "explain": "Naive prefill processes 13,500 tokens while cached prefill processes only 3,000 tokens, saving 10,500 tokens (a 4.5x reduction)."
    },
    {
      "q": "Why does parallel tool execution become the dominant next win after enabling prefix caching in the worked example?",
      "options": [
        "Tool calls drop to zero milliseconds",
        "After caching shrinks prefill to 600.0 ms, sequential tool waits account for 52.2% of total end-to-end latency",
        "Parallel tools shrink the shared system prompt",
        "Prefix caching disables decode computation"
      ],
      "answer": 1,
      "explain": "Once redundant prefill is removed, the 3,600.0 ms tool wait dominates the 6,900.0 ms trajectory; overlapping each 3-call wave trims it to 2,000.0 ms."
    },
    {
      "q": "What memory-management tension arises when an agent pauses on a slow external tool call?",
      "options": [
        "Pinning its KV cache consumes scarce GPU memory during idle waits, whereas evicting it triggers recomputation on return",
        "Tool calls erase the model weights from GPU HBM",
        "Slow tools force every prompt to use a new tokenizer",
        "KV caches cannot be copied across turns"
      ],
      "answer": 0,
      "explain": "Long tool pauses create a swap-versus-recompute trade-off that depends on expected wait duration and live cluster memory pressure."
    },
    {
      "q": "Which metric best measures serving quality for a multi-step agentic workflow?",
      "options": [
        "Vocabulary size",
        "Single-turn prefill FLOPs alone",
        "Number of JSON keys in the schema",
        "End-to-end workflow makespan alongside task completion accuracy"
      ],
      "answer": 3,
      "explain": "Optimising single-turn speed misses tool waits, prefix reuse, and branching delays; makespan captures the full user wait while accuracy catches harmful cache or truncation shortcuts."
    }
  ]
}
```
