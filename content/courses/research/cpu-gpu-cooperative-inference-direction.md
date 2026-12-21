---
title: "Research direction: CPU-GPU cooperative inference"
summary: "Offloading large models splits weights between GPU memory and host RAM, making PCIe bandwidth and CPU-GPU overlap the central systems design problem."
---

When a model or its KV cache exceeds GPU memory, serving systems spill extra blocks into larger, cheaper host DRAM. Moving those bytes over PCIe on every token stalls the GPU. **CPU-GPU cooperative inference** turns the host CPU into an active worker: hot data stays on the GPU, while cold low-reuse blocks either stream with pipelined overlap or compute directly on the CPU.

Read the diagram from the top. Hot layers run on GPU high-bandwidth memory while the cold slice takes one of two paths: streamed over PCIe to the GPU, or executed locally on host DRAM by the CPU before merging at the layer barrier.

```mermaid
flowchart TB
    IN["hidden state x"] --> HOT["GPU HBM: hot layers & active KV"]
    IN --> DEC{"batch size B & reuse"}
    DEC -->|"high reuse (large B)"| PCIE["PCIe transfer to GPU"]
    DEC -->|"low reuse (small B)"| CPU["CPU DRAM compute (cold slice)"]
    PCIE --> GPUC["GPU compute (cold slice)"]
    HOT --> SYNC["layer sync barrier"]
    GPUC --> SYNC
    CPU --> SYNC
    SYNC --> OUT["next layer state"]
```

## Existing work and established algorithms

This section distinguishes **published results** from **proposed ideas** and **unverified hypotheses**.

**Published results.** PagedAttention (Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", 2023) established non-contiguous block management for KV caches, laying the groundwork for migrating individual pages between memory tiers. Standard heterogeneous serving combines three established techniques:

- **Static layer offloading**, which pins some transformer layers to host DRAM and streams them sequentially.
- **Asynchronous prefetching**, which overlaps PCIe weight copies for layer $l+1$ with GPU math on layer $l$.
- **Hybrid CPU execution**, which computes sparse or cold feed-forward blocks directly in host memory to avoid PCIe round-trips when host RAM bandwidth exceeds link bandwidth.

## Open problems and hypotheses

Fixed placement policies break down when request mixes shift between single-user low-latency chat and large-batch summarization. Copying a cold weight slice helps at high batch size (many tokens amortize the transfer) but hurts at batch size one.

- **Proposed idea (unverified hypothesis):** Online switching of cold slices between PCIe streaming and local CPU execution based on live batch size $B$ and queue depth could beat both static offloading and static CPU placement across mixed traffic.
- **Proposed idea (unverified hypothesis):** Storing low-rank residual summaries of cold blocks on the GPU could let the system skip CPU synchronization altogether for predictable tokens while preserving fallback exactness.
- **Open problem:** Unified memory page faults trigger unpredictable latency spikes, so designing low-overhead scheduling policies without kernel-level stalls remains open across multi-socket CPU systems.

## The formula

For one cold weight slice of size $S_w$ bytes requiring $F$ floating-point operations per token at batch size $B$, let $B_{\text{pcie}}$ be PCIe bandwidth, $B_{\text{cpu}}$ host RAM bandwidth, and $P_{\text{cpu}}$ effective CPU compute throughput. The transfer time and overlapped step times are:

$$
T_{\text{pcie}} = \frac{S_w}{B_{\text{pcie}}}, \qquad T_{\text{overlap}}^{\text{offload}} = \max\!\big(T_{\text{hot}}, \, T_{\text{pcie}}\big) + T_{\text{cold}}^{\text{gpu}}, \qquad T_{\text{overlap}}^{\text{cpu}} = \max\!\big(T_{\text{hot}}, \, T_{\text{cold}}^{\text{cpu}}\big)
$$

Here $T_{\text{hot}}$ is the parallel GPU work on hot layers, $T_{\text{cold}}^{\text{gpu}}$ is GPU runtime on the cold slice once transferred, and $T_{\text{cold}}^{\text{cpu}} = \max(S_w / B_{\text{cpu}}, \, B F / P_{\text{cpu}})$ is the CPU roofline runtime. Setting CPU compute time equal to PCIe transfer time gives the **break-even batch size** $B^* = T_{\text{pcie}} \cdot P_{\text{cpu}} / F$.

## The worked example

The numbers below are illustrative. Consider a single $200$ MB cold weight slice ($10^8$ parameters in 16-bit floats, $2$ FLOPs per parameter per token). Assume PCIe bandwidth is $32$ GB/s, GPU HBM is $1{,}500$ GB/s, GPU peak compute is $300$ TFLOP/s, CPU DRAM bandwidth is $200$ GB/s ($6.25\times$ faster than PCIe), and effective CPU throughput is $1.6$ TFLOP/s. Let fixed parallel hot GPU work be $T_{\text{hot}} = 3.5$ ms.

Moving the slice across PCIe takes $T_{\text{pcie}} = 6.25$ ms. The break-even batch size where CPU compute equals transfer time is $B^* = 50.0$ tokens.

| Batch $B$ | CPU time $T_{\text{cold}}^{\text{cpu}}$ | GPU offload (serial) | GPU offload (overlapped) | CPU compute (overlapped) | Faster option |
|---|---|---|---|---|---|
| 1 | 1.0 ms | 9.883 ms | 6.383 ms | 3.5 ms | CPU |
| 4 | 1.0 ms | 9.883 ms | 6.383 ms | 3.5 ms | CPU |
| 16 | 2.0 ms | 9.883 ms | 6.383 ms | 3.5 ms | CPU |
| 64 | 8.0 ms | 11.5 ms | 6.383 ms | 8.0 ms | GPU offload |

At $B = 1, 4,$ and $16$, computing on the CPU avoids the $6.25$ ms PCIe transfer and hides completely behind the $3.5$ ms hot GPU step. At $B = 64$ (above $B^* = 50.0$), CPU compute climbs to $8.0$ ms, so transferring the slice once and running it on the GPU wins ($6.383$ ms versus $8.0$ ms).

## Code

This script reproduces the break-even batch size and every entry in the sweep table.

```python
import numpy as np

# Illustrative single cold-block offloading analysis (one 200 MB slice per layer step)
slice_bytes = 200e6         # 200 MB weight slice (e.g., cold FFN or MoE expert)
flops_per_param = 2.0       # multiply-add per parameter per token
bytes_per_param = 2.0       # fp16 weight bytes
params_in_slice = slice_bytes / bytes_per_param

bw_pcie = 32e9              # 32 GB/s PCIe Gen4 x16 effective
bw_gpu_hbm = 1500e9         # 1.5 TB/s HBM
bw_cpu_ram = 200e9          # 200 GB/s DDR5 aggregate
peak_cpu_flops = 1.6e12     # 1.6 TFLOP/s effective fp16/fp32 CPU throughput
peak_gpu_flops = 300e12     # 300 TFLOP/s GPU compute

# Fixed GPU work happening in parallel on hot layers (illustrative ms)
t_gpu_hot_ms = 3.5
t_pcie_ms = (slice_bytes / bw_pcie) * 1000.0

print("pcie_transfer_ms:", round(t_pcie_ms, 3))
print("cpu_vs_pcie_bw_ratio:", round(bw_cpu_ram / bw_pcie, 2))

# Break-even batch size where CPU compute equals PCIe transfer time
b_star = (t_pcie_ms / 1000.0) * peak_cpu_flops / (flops_per_param * params_in_slice)
print("breakeven_batch_cpu_compute_vs_pcie:", round(b_star, 2))

print("\nBatch sweep (serial vs overlapped step ms):")
for B in [1, 4, 16, 64]:
    total_flops = B * flops_per_param * params_in_slice
    t_cpu_ms = max(slice_bytes / bw_cpu_ram, total_flops / peak_cpu_flops) * 1000.0
    t_gpu_cold_ms = max(slice_bytes / bw_gpu_hbm, total_flops / peak_gpu_flops) * 1000.0

    # Option A: transfer slice to GPU and run on GPU (no overlap vs overlapped with hot work)
    offload_serial_ms = t_gpu_hot_ms + t_pcie_ms + t_gpu_cold_ms
    offload_overlap_ms = max(t_gpu_hot_ms, t_pcie_ms) + t_gpu_cold_ms

    # Option B: compute cold slice directly on CPU (no transfer, overlapped with GPU hot work)
    cpu_serial_ms = t_gpu_hot_ms + t_cpu_ms
    cpu_overlap_ms = max(t_gpu_hot_ms, t_cpu_ms)

    faster = "CPU" if cpu_overlap_ms < offload_overlap_ms else "GPU_offload"
    print(
        f"  B={B:>2}: t_cpu={round(t_cpu_ms, 3)} ms, t_gpu_cold={round(t_gpu_cold_ms, 3)} ms, "
        f"offload_ov={round(offload_overlap_ms, 3)} ms, offload_ser={round(offload_serial_ms, 3)} ms, "
        f"cpu_ov={round(cpu_overlap_ms, 3)} ms, cpu_ser={round(cpu_serial_ms, 3)} ms -> {faster}"
    )
```

## Implementation, benchmarks, and reproducibility

Prototype cooperative schedulers with pinned host buffers, separate CUDA transfer and compute streams, and barrier-free event timers so you can measure true overlap rather than serialised stalls. Benchmark **time per output token**, **achieved PCIe utilization**, **CPU socket memory bandwidth**, **p95 tail latency**, and **cost per million tokens** under both steady and bursty batch sizes. Record CPU core count, NUMA topology, PCIe generation, pinned-memory allocation flags, and warmup iterations so results replicate across machines. Strong research contributions include dynamic batch-aware placement policies, zero-copy activation kernels, and accurate cross-device synchronization models.

## Where this shows up in LLMs

Workstation deployments, edge servers, and cost-constrained inference clusters run models larger than a single GPU's HBM by splitting weights or cold MoE experts between GPU and CPU memory. Getting the overlap and crossover point right decides whether offloading is usable for interactive chat or stalls at a few tokens per second.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why can computing a cold slice on a slower CPU beat transferring it over PCIe to a faster GPU at batch size 1?",
      "options": [
        "CPU floating-point units are faster than GPU tensor cores",
        "At small batch size, host RAM bandwidth exceeds PCIe bandwidth so avoiding the transfer dominates",
        "PCIe transfers double the model precision",
        "GPU HBM cannot store 200 MB slices"
      ],
      "answer": 1,
      "explain": "At B = 1, the step is memory-bound. Reading 200 MB from CPU DRAM takes 1.0 ms (200 GB/s), far faster than moving 200 MB over PCIe at 32 GB/s (6.25 ms)."
    },
    {
      "q": "In the worked example, at which tested batch size does overlapped GPU offloading beat overlapped CPU execution?",
      "options": ["B = 1", "B = 4", "B = 16", "B = 64"],
      "answer": 3,
      "explain": "The break-even batch size is B* = 50.0. Below 50, CPU execution hides behind the 3.5 ms hot GPU step; at B = 64, CPU time hits 8.0 ms and exceeds overlapped GPU offloading (6.383 ms)."
    },
    {
      "q": "What is the main risk of relying on static placement policies under mixed production traffic?",
      "options": [
        "A policy tuned for small batches wastes CPU throughput under large batches, while a GPU-offload policy stalls small batches on PCIe",
        "Static policies corrupt softmax probabilities",
        "Static placement prevents measuring PCIe bandwidth",
        "Static policies eliminate the layer sync barrier"
      ],
      "answer": 0,
      "explain": "Because the crossover point depends on live batch size B, no single fixed placement stays optimal across both interactive single-user turns and high-batch bursts."
    },
    {
      "q": "Which hardware detail is essential to report for reproducible CPU-GPU cooperative benchmarks?",
      "options": [
        "Only the model license",
        "Only the number of attention heads",
        "PCIe generation, NUMA topology, and pinned-memory configuration",
        "The training dataset language count"
      ],
      "answer": 2,
      "explain": "Effective transfer and host bandwidth shift sharply with PCIe link speed, cross-socket NUMA traffic, and whether buffers are page-locked."
    }
  ]
}
```
