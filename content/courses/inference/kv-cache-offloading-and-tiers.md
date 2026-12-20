---
title: "KV cache offloading and tiers"
summary: "When GPU memory fills up, inactive KV blocks move to CPU RAM or SSD. Bandwidth and prefetch math decide whether tiering helps or stalls."
---

Even with paged allocation and quantization, a busy serving cluster runs out of GPU memory (HBM). Dropping old KV blocks forces the server to recompute long prompts from scratch when a user continues a chat or reuses a shared document. **KV cache offloading** solves this by placing evicted blocks in cheaper, larger tiers below the GPU: host CPU RAM and local NVMe SSD storage.

Follow the diagram from left to right. A cache hit in HBM feeds attention immediately, while hits in CPU RAM or SSD must travel across slower links before the GPU can use them. Only a miss in all three tiers triggers full prefill recomputation.

```mermaid
flowchart LR
    REQ["Incoming prefix"] --> CHECK["Check block hash"]
    CHECK -->|"hit"| HBM["Tier 0: GPU HBM (3000 GB/s)"]
    CHECK -->|"miss"| DRAM["Tier 1: CPU DRAM (50 GB/s)"]
    DRAM -->|"hit: PCIe copy"| HBM
    DRAM -->|"miss"| SSD["Tier 2: NVMe SSD (7 GB/s)"]
    SSD -->|"hit: read to DRAM"| DRAM
    SSD -->|"miss"| RECOMP["Recompute prefill"]
    RECOMP --> HBM
```

## The memory hierarchy trade-off

Moving down one tier gives much more capacity for the same budget, at the cost of much lower bandwidth:

- **Tier 0 (GPU HBM).** Fastest access, smallest pool. Active decode steps always read from HBM.
- **Tier 1 (CPU DRAM).** Much larger pool, connected over PCIe (or a fast host-GPU interconnect). Good for warm prefixes from paused multi-turn conversations.
- **Tier 2 (NVMe SSD).** Largest local pool, slowest transfer. Useful for cold, shared documents that many requests read occasionally.

Offloading only pays off when fetching a cached prefix takes less time than recomputing it. That gives a simple **break-even bandwidth**:

$$
B_{\text{min}} = \frac{M_{\text{prefix}}}{T_{\text{recompute}}}
$$

Here $B_{\text{min}}$ is the minimum effective read bandwidth needed to beat recomputation, $M_{\text{prefix}}$ is the byte size of the cached KV prefix, and $T_{\text{recompute}}$ is the time the GPU would spend running prefill on those same tokens. If a tier is faster than $B_{\text{min}}$, offloading wins.

## Expected latency across tiers

In a real workload, requests hit different tiers with different probabilities. The average time to make a prefix ready in HBM is the weighted sum:

$$
\mathbb{E}[T] = p_{\text{hbm}} T_{\text{hbm}} + p_{\text{dram}} T_{\text{dram}} + p_{\text{ssd}} T_{\text{ssd}} + p_{\text{miss}} T_{\text{recompute}}
$$

Here each $p$ is the fraction of requests served from that tier (summing to 1), and each $T$ is the time to load or recompute the prefix from that tier.

## Hiding transfer time with prefetching

A transformer runs one layer at a time. That creates an opportunity: while the GPU computes attention and MLP math for layer $l$, a background transfer stream can copy the KV cache for layer $l + 1$ from CPU RAM into HBM.

For each layer, the visible stall is:

$$
T_{\text{stall}} = \max\!\left(0,\; T_{\text{transfer,layer}} - T_{\text{compute,layer}}\right)
$$

Here $T_{\text{transfer,layer}}$ is the time to fetch one layer's KV slice, and $T_{\text{compute,layer}}$ is the GPU compute time spent on the current layer. When the transfer finishes before the compute window closes, the stall drops to zero and the link is completely hidden. Notice that offloading works far better for long prefills and paused sessions than for tiny per-step decodes where compute per layer is very brief.

## The worked example

Use an illustrative 32-layer model with 8 KV heads, head dimension 128 and FP16 precision (`2` bytes per element). Each token stores $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$ bytes (`128.0 KiB`). For a `4,096`-token prefix, the full KV cache is `512.0 MiB` (`536.871 MB` in decimal units, matching bandwidth specs in GB/s), or `16.777 MB` per layer.

Assume illustrative one-way effective bandwidths: `3000 GB/s` for HBM, `50 GB/s` for CPU DRAM over PCIe, and `7 GB/s` for a local NVMe SSD. Assume an illustrative prefill recompute rate of `20,000 tokens/s`, so recomputing `4,096` tokens takes $4{,}096 / 20{,}000 = 204.800\text{ ms}$.

| Source | Effective bandwidth | Load time (4,096 tokens) | Speedup vs recompute |
|---|---|---|---|
| GPU HBM | 3000 GB/s | 0.179 ms | not applicable |
| CPU DRAM | 50 GB/s | 10.737 ms | 19.1x faster |
| NVMe SSD | 7 GB/s | 76.696 ms | 2.7x faster |
| Recompute prefill | 20,000 tok/s | 204.800 ms | 1.0x |

The break-even bandwidth against recomputation is $536.871 / 204.800 = 2.62\text{ GB/s}$. Both DRAM (`50 GB/s`) and local NVMe (`7 GB/s`) clear that bar, so offloading saves time over recomputing.

Now check **layer-wise prefetching** with an illustrative `0.500 ms` GPU compute window per layer:

- **From CPU DRAM:** one layer (`16.777 MB`) takes $16.777 / 50 = 0.336\text{ ms}$. Since `0.336 ms <= 0.500 ms`, the stall is `0.000 ms`.
- **From NVMe SSD:** one layer takes $16.777 / 7 = 2.397\text{ ms}$. The GPU stalls for `1.897 ms` on every layer waiting for storage.

Finally, compare expected prefix latency when `60%` of requests hit HBM. Without offloading, the remaining `40%` recompute, averaging $0.60(0.179) + 0.40(204.800) = 82.027\text{ ms}$. Adding DRAM (`25%` hits) and SSD (`10%` hits), leaving only `5%` full misses, lowers the average to `20.701 ms`. That is a `3.96x` speedup (`74.8%` less average latency).

## Code

This script reproduces every transfer time, prefetch stall and expected latency above.

```python
# Illustrative model geometry: 32 layers, 8 KV heads, 128 dim, FP16
layers, n_kv, d_h, bpe = 32, 8, 128, 2
bytes_per_token = 2 * layers * n_kv * d_h * bpe
seq_len = 4096
prefix_bytes = bytes_per_token * seq_len
prefix_mb = prefix_bytes / 1e6     # decimal MB to align with GB/s
layer_mb = prefix_mb / layers

print(f"Bytes/token: {bytes_per_token} ({bytes_per_token / 1024:.1f} KiB)")
print(f"4096-token KV: {prefix_bytes / 1024**2:.1f} MiB = {prefix_mb:.3f} MB")
print(f"Per-layer KV: {layer_mb:.3f} MB")

# Illustrative effective bandwidths (GB/s) and prefill rate (tokens/s)
bw_hbm, bw_dram, bw_ssd = 3000.0, 50.0, 7.0
t_hbm = prefix_mb / bw_hbm
t_dram = prefix_mb / bw_dram
t_ssd = prefix_mb / bw_ssd
t_recompute = (seq_len / 20000.0) * 1000.0

print("\nFull prefix load times:")
print(f"  HBM:       {t_hbm:.3f} ms")
print(f"  DRAM:      {t_dram:.3f} ms ({t_recompute / t_dram:.1f}x faster)")
print(f"  SSD:       {t_ssd:.3f} ms ({t_recompute / t_ssd:.1f}x faster)")
print(f"  Recompute: {t_recompute:.3f} ms")
print(f"  Break-even bandwidth: {prefix_mb / t_recompute:.2f} GB/s")

# Layer-wise prefetch overlap against 0.500 ms compute window
t_comp = 0.500
for name, bw in [("DRAM", bw_dram), ("SSD", bw_ssd)]:
    t_xfer = layer_mb / bw
    print(f"\nPrefetch {name}: {t_xfer:.3f} ms/layer, stall {max(0.0, t_xfer - t_comp):.3f} ms")

# Expected latency
e_hbm_only = 0.60 * t_hbm + 0.40 * t_recompute
e_tiered = 0.60 * t_hbm + 0.25 * t_dram + 0.10 * t_ssd + 0.05 * t_recompute
print(f"\nExpected latency HBM-only: {e_hbm_only:.3f} ms")
print(f"Expected latency 3-tier:   {e_tiered:.3f} ms")
print(f"Speedup: {e_hbm_only / e_tiered:.2f}x ({(1 - e_tiered / e_hbm_only) * 100:.1f}% reduction)")
```

## Where this shows up in LLMs

Production LLM serving systems pair prefix hashing with multi-tier KV pools so multi-turn chats and shared retrieval corpora survive HBM pressure. When an engine runs in **disaggregated** or **elastic** deployments, offloaded KV blocks can also live in a shared host-DRAM or network pool across replicas. The hardware limit stays the same: fast prefill on newer GPUs raises the break-even bandwidth, so offloading helps most on long contexts where recomputation is expensive.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "When does fetching a KV prefix from a slower tier stop beating recomputation?",
      "options": [
        "Whenever the sequence is longer than 512 tokens",
        "Whenever the KV cache is stored in FP16",
        "When effective read bandwidth drops below prefix size divided by recompute time",
        "When GPU memory is more than half full"
      ],
      "answer": 2,
      "explain": "Break-even bandwidth is M_prefix / T_recompute. Below that speed, waiting on the transfer takes longer than recomputing the prefill on the GPU."
    },
    {
      "q": "In the worked example, why does layer-wise prefetching hide CPU DRAM transfers completely but stall on NVMe SSD?",
      "options": [
        "DRAM transfer per layer (0.336 ms) is shorter than layer compute (0.500 ms), while SSD (2.397 ms) is longer",
        "NVMe SSDs cannot transfer individual layers",
        "PCIe transfers do not use HBM bandwidth",
        "SSD reads always recompute attention scores"
      ],
      "answer": 0,
      "explain": "Overlap hides transfer only when T_transfer,layer <= T_compute,layer. DRAM finishes with 0.164 ms to spare, while SSD leaves the GPU waiting 1.897 ms per layer."
    },
    {
      "q": "With the worked example's hit rates (60% HBM, 25% DRAM, 10% SSD, 5% miss), roughly how much does expected prefix latency fall versus HBM-only?",
      "options": [
        "It drops by 10 percent",
        "It drops by about 75 percent (from 82.027 ms to 20.701 ms)",
        "It increases because SSD reads are slow",
        "It stays identical because HBM hits stay at 60 percent"
      ],
      "answer": 1,
      "explain": "Without offloading, all 40% of HBM misses pay the 204.800 ms recompute cost. Catching 25% in DRAM and 10% on SSD cuts average latency by 74.8 percent."
    },
    {
      "q": "Suppose next-generation GPUs cut recompute time for the same 4,096-token prefix in half. What happens to the break-even bandwidth?",
      "options": [
        "It drops in half",
        "It stays unchanged",
        "It falls to zero",
        "It doubles"
      ],
      "answer": 3,
      "explain": "Since B_min = M_prefix / T_recompute, halving the denominator doubles the required transfer speed. Faster GPUs make offloading harder to justify unless link bandwidth or KV compression also improves."
    }
  ]
}
```
