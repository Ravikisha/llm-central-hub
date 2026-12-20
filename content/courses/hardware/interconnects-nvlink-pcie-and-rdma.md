---
title: "Interconnects: NVLink, PCIe and RDMA"
summary: "Multi-GPU training and inference depend on moving bytes fast. PCIe, NVLink and RDMA differ sharply in bandwidth, latency and how they scale."
---

A large model rarely fits on a single accelerator, and even when it does, training needs many chips working together. Once arithmetic speeds climb high enough, waiting for gradients or activations to move between chips becomes the bottleneck. Three interconnects carry most of that traffic in an AI cluster: PCIe, NVLink and RDMA.

Read the diagram from left to right. Inside one server, GPUs talk to each other over a high-bandwidth scale-up fabric such as NVLink, while the host CPU links to GPUs and network cards (NICs) over PCIe. Across servers, NICs exchange data directly over a scale-out RDMA network switch without copying bytes through the CPU kernel.

```mermaid
flowchart LR
    subgraph S1["Server 1"]
        CPU1["CPU"] -- "PCIe host bus" --- G1["GPU 0"]
        CPU1 -- "PCIe host bus" --- G2["GPU 1"]
        G1 <-- "NVLink (scale-up)" --> G2
        G1 -- "PCIe" --- N1["NIC 1"]
    end
    subgraph S2["Server 2"]
        N2["NIC 2"] -- "PCIe" --- G3["GPU 2"]
        G3 <-- "NVLink (scale-up)" --> G4["GPU 3"]
        CPU2["CPU"] -- "PCIe host bus" --- G3
        CPU2 -- "PCIe host bus" --- G4
    end
    SW["Network switch"]
    N1 <-- "RDMA (scale-out)" --> SW
    SW <-- "RDMA (scale-out)" --> N2
```

## The idea

Every interconnect is described by two numbers. **Bandwidth** is how many bytes per second a link can sustain once a transfer is moving. Always check whether a spec quotes **unidirectional** bandwidth (one way) or **bidirectional** bandwidth (sending and receiving at the same time, which doubles the headline figure). **Latency** is the fixed startup delay before the first byte of a message arrives.

**PCIe** (Peripheral Component Interconnect Express) is the general-purpose bus inside a server. It links CPUs to GPUs, storage drives and network cards across lanes (commonly x16 for GPUs). As a rough textbook reference, PCIe Gen4 x16 carries about 31.5 GB/s unidirectional (roughly 63 GB/s bidirectional) after encoding overhead, and PCIe Gen5 x16 doubles that to about 63 GB/s unidirectional. PCIe is flexible, but GPUs sharing a CPU root complex contend for bandwidth and pay extra hops.

**NVLink** is a dedicated **scale-up** interconnect built specifically for direct GPU-to-GPU traffic inside a node or tightly coupled rack domain. It bypasses the CPU root complex and delivers much higher per-GPU bandwidth and lower latency than PCIe x16. When people say a cluster has a strong scale-up domain, they mean how many GPUs sit inside one NVLink-style fabric.

**RDMA** (Remote Direct Memory Access) is how clusters **scale out** across separate servers. Normal TCP/IP networking copies packets through the operating system kernel and wakes the CPU. RDMA lets a network card read or write another server's memory directly, bypassing the kernel. It runs over fabrics such as InfiniBand or RoCE (RDMA over Converged Ethernet). Direct GPU-to-NIC variants move tensors straight between GPU memory and the network card without detouring through host DRAM.

## The formula

To see why both bandwidth and latency matter, consider a **ring all-reduce** across $N$ GPUs summing a tensor of size $M$ bytes. The ring runs in two phases: a reduce-scatter (each GPU ends up with one summed $M/N$ shard) followed by an all-gather (sharing the summed shards back out). Each phase takes $N - 1$ steps, for $2(N - 1)$ steps total.

Using the classic $\alpha$-$\beta$ cost model, each GPU sends:

$$
B_{\text{gpu}} = 2 \cdot \frac{N - 1}{N} \cdot M
$$

and the total transfer time is:

$$
T_{\text{ring}} = 2(N - 1)\alpha + \frac{2(N - 1)}{N} \cdot \frac{M}{\beta}
$$

Here $N$ is the number of GPUs in the ring, $M$ is the tensor size in bytes, $\alpha$ is the per-step startup latency in seconds, and $\beta$ is the effective unidirectional link bandwidth in bytes per second. The first term is fixed latency overhead that stays the same even if $M$ shrinks to a few bytes. The second term is transfer time, which scales with $M$.

## The worked example

Take a ring of $N = 8$ GPUs. Use **illustrative** effective unidirectional bandwidths and step latencies to compare the three interconnect classes:

- **NVLink-class:** $\beta = 400\text{ GB/s}$, $\alpha = 2\,\mu\text{s}$
- **PCIe-class:** $\beta = 50\text{ GB/s}$, $\alpha = 10\,\mu\text{s}$
- **RDMA-class (per NIC):** $\beta = 40\text{ GB/s}$, $\alpha = 5\,\mu\text{s}$

Compare a **large tensor** ($M = 1\text{ GB}$, typical of gradient synchronization) and a **small tensor** ($M = 1\text{ MB}$, typical of a single decode-step activation). In both cases, there are $2(8 - 1) = 14$ steps, and each GPU sends $2 \times \frac{7}{8} \times M = 1.75 M$ bytes.

| Tensor $M$ | Link class | Bytes/GPU (MB) | Latency term (ms) | Bandwidth term (ms) | Total (ms) | Latency share |
|---|---|---|---|---|---|---|
| 1 GB | NVLink-class | 1750.00 | 0.028 | 4.375 | 4.403 | 0.6% |
| 1 GB | PCIe-class | 1750.00 | 0.140 | 35.000 | 35.140 | 0.4% |
| 1 GB | RDMA-class | 1750.00 | 0.070 | 43.750 | 43.820 | 0.2% |
| 1 MB | NVLink-class | 1.75 | 0.028 | 0.004 | 0.032 | 86.5% |
| 1 MB | PCIe-class | 1.75 | 0.140 | 0.035 | 0.175 | 80.0% |
| 1 MB | RDMA-class | 1.75 | 0.070 | 0.044 | 0.114 | 61.5% |

For the 1 GB tensor, bandwidth dominates completely: NVLink-class finishes in 4.403 ms, roughly eight times faster than PCIe-class and ten times faster than a single RDMA link. For the 1 MB tensor, the picture flips: latency accounts for 61.5% to 86.5% of total time. That is why RDMA-class actually beats PCIe-class on the 1 MB message in this illustrative model (0.114 ms vs 0.175 ms), despite having lower bandwidth.

## Code

This Python block reproduces every row of the table above.

```python
def ring_allreduce(M_bytes, N, beta_GBps, alpha_us):
    steps = 2 * (N - 1)
    bytes_per_gpu = 2 * (N - 1) / N * M_bytes
    lat_ms = steps * alpha_us / 1000.0
    bw_ms = (bytes_per_gpu / 1e9) / beta_GBps * 1000.0
    total_ms = lat_ms + bw_ms
    return bytes_per_gpu, lat_ms, bw_ms, total_ms, (lat_ms / total_ms) * 100.0

links = [
    ("NVLink-class", 400.0, 2.0),
    ("PCIe-class", 50.0, 10.0),
    ("RDMA-class", 40.0, 5.0),
]

N = 8
for label, M in [("1 GB", 1e9), ("1 MB", 1e6)]:
    print(f"Tensor M = {label}, N = {N} GPUs:")
    for name, beta, alpha in links:
        bpg, lat, bw, tot, share = ring_allreduce(M, N, beta, alpha)
        print(
            f"  {name:13s}  bytes/gpu={bpg / 1e6:.2f} MB  "
            f"lat={lat:.3f} ms  bw={bw:.3f} ms  "
            f"total={tot:.3f} ms  lat_share={share:.1f}%"
        )
```

## Where this shows up in LLMs

Cluster engineers match each parallelism strategy to the link that fits its traffic pattern. **Tensor parallelism** runs small, frequent all-reduces inside every transformer layer, so it is latency- and bandwidth-sensitive and almost always stays inside an NVLink scale-up domain. **Pipeline parallelism** and **data parallelism** send larger, less frequent messages (activations at stage boundaries or gradients once per training step), so they can overlap with compute and run across scale-out RDMA links. In disaggregated serving, RDMA also transfers KV caches directly between prefill servers and decode servers.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does a ring all-reduce have a factor of 2 in 2(N - 1) steps?",
      "options": [
        "Every message must be sent twice for error checking",
        "It runs a reduce-scatter phase followed by an all-gather phase",
        "Unidirectional links only carry half of each float",
        "PCIe splits every tensor into two lanes"
      ],
      "answer": 1,
      "explain": "Reduce-scatter takes N - 1 steps so each GPU holds a summed shard, and all-gather takes N - 1 more steps to share every shard with every GPU."
    },
    {
      "q": "What is the main advantage of RDMA over standard TCP/IP networking across servers?",
      "options": [
        "It removes the need for physical network switches",
        "It doubles the memory capacity of each GPU",
        "It uses PCIe cables between racks",
        "It transfers bytes directly between remote memories while bypassing the OS kernel and CPU copy path"
      ],
      "answer": 3,
      "explain": "Bypassing the kernel reduces latency and frees CPU cycles. RDMA still uses switches and network cables, and it does not change GPU memory capacity."
    },
    {
      "q": "In the worked example, why is latency share above 60% for the 1 MB tensor but below 1% for the 1 GB tensor?",
      "options": [
        "The per-step startup latency is fixed, whereas the transfer term grows linearly with tensor size",
        "Small tensors cannot use ring all-reduce",
        "Bandwidth drops by 1000x for large tensors",
        "Large tensors skip the reduce-scatter phase"
      ],
      "answer": 0,
      "explain": "All 14 startup latencies add up to the same fixed time (0.028 ms on NVLink-class) regardless of M. At 1 GB the bandwidth term dwarfs it; at 1 MB the bandwidth term shrinks by 1000x and startup latency dominates."
    },
    {
      "q": "Which parallelism strategy is the strongest match to keep inside a single NVLink-style scale-up domain?",
      "options": [
        "Data parallelism across unrelated datasets",
        "Offline evaluation of separate prompts",
        "Tensor parallelism, because it runs frequent small all-reduces inside every layer",
        "Checkpointing model weights to SSD"
      ],
      "answer": 2,
      "explain": "Tensor parallelism synchronizes activations inside every transformer block on the critical path, so it needs the lowest latency and highest bandwidth fabric available."
    }
  ]
}
```
