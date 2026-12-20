---
title: "Disaggregated prefill and decode"
summary: "Running prefill and decode on separate worker pools stops compute-heavy prompts from stalling token generation, at the cost of transferring the KV cache."
---

A single inference server handles two opposite workloads at once. **Prefill** reads the entire prompt in parallel and saturates GPU compute units. **Decode** generates one token at a time and waits on memory bandwidth. When both phases share the same GPUs, a sudden wave of long prompts spikes decode pauses for everyone else.

Read the diagram from left to right. A router sends each incoming request to the **prefill pool**, which computes the prompt's KV cache and ships it across a high-speed link to the **decode pool**. Each pool keeps its own batch size, parallelism layout, and scaling count.

```mermaid
flowchart LR
    Req["Incoming request"] --> Router["Router"]
    Router --> P1["Prefill pool (compute-bound)"]
    P1 --> KV["KV cache transfer over link"]
    KV --> D1["Decode pool (memory-bound)"]
    D1 --> Out["Streamed tokens"]
    P1 -.->|"scale by prompt load"| PScale["P workers"]
    D1 -.->|"scale by token load"| DScale["D workers"]
```

## Why colocation hurts

Putting prefill and decode on the same GPU creates **phase interference**. Every time a long prompt joins a step, active decode requests wait longer for their next token, harming inter-token latency (ITL). Conversely, shrinking prompts into tiny chunks protects decode latency but lowers arithmetic efficiency for prefill.

Colocation also forces one hardware configuration on both phases. Prefill likes modest batch sizes (many tokens per prompt) and high compute throughput. Decode likes large batch sizes (one token per sequence) and high memory bandwidth. A parallelism layout tuned for fast time to first token (TTFT) is rarely optimal for cheap token generation.

## How disaggregation splits the work

**Disaggregated serving**, as studied by Zhong et al. in *DistServe* (2024), assigns prefill and decode to separate worker pools:

1. A prefill worker processes the prompt tokens and produces the KV cache tensors for every layer.
2. The KV cache is transferred to an assigned decode worker, either at the end of prefill or layer by layer as each layer finishes.
3. The decode worker appends the transferred KV cache to its local memory and generates output tokens without prefill interruptions.

Disaggregation replaces **compute interference** with a **communication cost**: moving the prompt's KV cache between workers. That trade pays off when the link is fast enough that transfer time stays small relative to the prompt compute time and latency target.

## The formulas

For a transformer using grouped-query attention, the size of the KV cache for one prompt (in bytes) is:

$$
M_{\text{KV}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot S \cdot b
$$

Here $L$ is the number of layers, $n_{\text{kv}}$ is the number of key-value heads, $d_h$ is the dimension of each head, $S$ is the prompt length in tokens, and $b$ is the byte width per element (2 for FP16 or BF16). The factor of 2 accounts for both keys and values.

Sending that cache across a link with effective bandwidth $B_{\text{link}}$ and fixed startup latency $\tau_0$ takes:

$$
T_{\text{xfer}} = \tau_0 + \frac{M_{\text{KV}}}{B_{\text{link}}}
$$

When transfer is not overlapped with compute, the request's time to first token becomes $T_{\text{TTFT}} = T_{\text{queue}} + T_{\text{prefill}} + T_{\text{xfer}}$.

To keep both pools evenly utilized, the ratio of prefill GPUs $N_P$ to decode GPUs $N_D$ should match the ratio of GPU-seconds each request consumes in each phase:

$$
\frac{N_P}{N_D} \approx \frac{g_{\text{prefill}}}{g_{\text{decode}}}
$$

Here $g_{\text{prefill}}$ is the prefill GPU-seconds spent per request and $g_{\text{decode}}$ is the decode GPU-seconds spent per request (total decode step time divided by decode batch size, summed over output tokens).

## The worked example

Consider an illustrative model with $L = 32$ layers, $n_{\text{kv}} = 8$ KV heads, $d_h = 128$, and FP16 precision ($b = 2$ bytes). A user sends a prompt of $S = 4096$ tokens.

First, compute KV bytes per token:

$$
2 \times 32 \times 8 \times 128 \times 2 = 131{,}072 \text{ bytes (128 KiB per token)}
$$

For a 4096-token prompt, total KV size is $4096 \times 131{,}072 = 536{,}870{,}912$ bytes, which is **512.0 MiB** (0.537 GB decimal). With a fixed startup latency of $\tau_0 = 0.2$ ms, transfer time varies dramatically with link speed:

| Link class (illustrative) | Bandwidth | Data time | Total transfer ($+\tau_0$) |
|---|---|---|---|
| High-speed intra-node link | 100 GiB/s | 5.0 ms | 5.2 ms |
| Fast cluster fabric | 25 GiB/s | 20.0 ms | 20.2 ms |
| 10 Gb/s Ethernet | 1.25 GiB/s | 400.0 ms | 400.2 ms |

Over a 100 GiB/s link, shipping 512 MiB adds only 5.2 ms to TTFT. Over 10 Gb/s Ethernet, the transfer alone adds 400.2 ms, which overwhelms the latency savings for most interactive apps.

Next, size a 6-GPU cluster. Suppose each request takes $g_{\text{prefill}} = 0.40$ GPU-seconds of prefill, and generates 256 output tokens in a decode batch of 32 where each step takes 25 ms. Then $g_{\text{decode}} = 256 \times 0.025 / 32 = 0.20$ GPU-seconds. The ideal ratio is $0.40 / 0.20 = 2.0$, or two prefill GPUs for every decode GPU.

- A balanced **4P:2D** split supports $4 / 0.40 = 10.0$ req/s in prefill and $2 / 0.20 = 10.0$ req/s in decode, giving **10.0 req/s** overall.
- A naive **3P:3D** split gives $7.5$ req/s in prefill and $15.0$ req/s in decode, bottlenecking the cluster at **7.5 req/s** while leaving half of decode capacity idle.

Rebalancing from 3P:3D to 4P:2D lifts system throughput by **33.3%** with the exact same hardware.

## Code

This script verifies the KV cache size, transfer latencies, and cluster pool sizing.

```python
L = 32
n_kv = 8
d_h = 128
b = 2
S = 4096

bytes_per_token = 2 * L * n_kv * d_h * b
total_bytes = bytes_per_token * S
print("bytes_per_token:", bytes_per_token, f"({bytes_per_token // 1024} KiB)")
print("total_bytes:", total_bytes, f"({round(total_bytes / 1024**2, 1)} MiB, {round(total_bytes / 1e9, 3)} GB)")

tau0_ms = 0.2
for name, bw_gibs in [
    ("intra-node (100 GiB/s)", 100.0),
    ("cluster fabric (25 GiB/s)", 25.0),
    ("10 Gb/s Ethernet (1.25 GiB/s)", 1.25),
]:
    data_ms = total_bytes / (bw_gibs * 1024**3 / 1000.0)
    print(f"  {name}: data={round(data_ms, 2)} ms, total={round(tau0_ms + data_ms, 2)} ms")

g_prefill = 0.40
g_decode = 256 * 0.025 / 32
print("g_prefill:", round(g_prefill, 3), "g_decode:", round(g_decode, 3), "ideal P:D:", round(g_prefill / g_decode, 3))

for np_g in (3, 4):
    nd_g = 6 - np_g
    cap_p = np_g / g_prefill
    cap_d = nd_g / g_decode
    print(f"  {np_g}P:{nd_g}D -> P={round(cap_p, 2)} req/s, D={round(cap_d, 2)} req/s, sys={round(min(cap_p, cap_d), 2)} req/s")

print("gain 3P:3D -> 4P:2D:", round((10.0 - 7.5) / 7.5 * 100, 1), "%")
```

## Where this shows up in LLMs

Large-scale serving deployments increasingly adopt disaggregated pools when workloads mix long context prompts (retrieval, codebases, documents) with strict interactive token-streaming targets. When a prompt hits a prefix cache, the decode pool only needs to fetch or reuse cached KV blocks instead of running full prefill. Modern systems also overlap KV transfer layer by layer so the first layer's cache moves while deeper layers are still computing, hiding much of $T_{\text{xfer}}$ behind prefill itself.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the main trade-off introduced by disaggregating prefill and decode onto separate GPU pools?",
      "options": [
        "Higher model parameter count in exchange for lower accuracy",
        "KV cache transfer overhead in exchange for eliminating phase interference",
        "Removing the need for attention masks",
        "Running decode in CPU memory instead of GPU memory"
      ],
      "answer": 1,
      "explain": "Separating the pools stops long prompts from stalling decode steps, but the prompt's KV cache must be sent from the prefill worker to the decode worker over a network or interconnect."
    },
    {
      "q": "Why does grouped-query attention (smaller n_kv) help disaggregated serving?",
      "options": [
        "It eliminates the need for a router",
        "It lets prefill run without matrix multiplications",
        "It shrinks the KV cache bytes transferred per prompt token",
        "It doubles the startup latency tau_0"
      ],
      "answer": 2,
      "explain": "KV cache size scales linearly with n_kv. Fewer KV heads reduce both GPU memory usage and the time spent shipping the cache between pools."
    },
    {
      "q": "In the worked example, why does a 4P:2D split outperform a 3P:3D split on 6 GPUs?",
      "options": [
        "Each request takes twice as many GPU-seconds in prefill (0.40) as in decode (0.20)",
        "Decode GPUs cannot hold KV caches larger than 512 MiB",
        "A 3P:3D split doubles the KV transfer latency",
        "Prefill GPUs run at twice the clock speed in a 4P:2D split"
      ],
      "answer": 0,
      "explain": "With g_prefill = 0.40 and g_decode = 0.20, matching pool capacities requires a 2:1 ratio. 4P:2D balances both pools at 10.0 req/s, whereas 3P:3D hits a prefill ceiling at 7.5 req/s."
    },
    {
      "q": "If a 512 MiB KV cache must transfer in under 10 ms (with 0.2 ms startup overhead), which illustrative link from the worked example meets the goal?",
      "options": [
        "10 Gb/s Ethernet (1.25 GiB/s)",
        "Fast cluster fabric (25 GiB/s)",
        "None of them",
        "High-speed intra-node link (100 GiB/s)"
      ],
      "answer": 3,
      "explain": "The 100 GiB/s link finishes in 5.2 ms. The 25 GiB/s fabric takes 20.2 ms and 10 Gb/s Ethernet takes 400.2 ms, both above 10 ms."
    }
  ]
}
```
