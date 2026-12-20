---
title: "Apple Silicon and NPUs"
summary: "Unified memory removes PCIe copies between CPU, GPU and NPU, while low-power NPUs trade flexibility for efficient edge inference."
---

Datacenter clusters assume abundant wall power and racks full of high-bandwidth memory (HBM) accelerators. Laptops, tablets and phones face a different problem: tight battery limits, passive cooling and no room for a discrete graphics card. To run LLMs locally without burning through a battery, modern systems-on-chip (SoCs) such as Apple Silicon combine two ideas: **unified memory** and a dedicated **neural processing unit (NPU)**.

Read the diagram from top to bottom. On the left, a discrete GPU keeps its own fast VRAM separate from system RAM, so overflowing weights must travel across the PCIe link. On the right, a unified memory SoC wires the CPU, GPU and NPU directly to one shared pool of memory, letting every processor read the same tensor without copying it.

```mermaid
flowchart LR
    subgraph D["Discrete GPU system"]
        HR["Host RAM"] --- C1["CPU"]
        C1 <-- "PCIe copy bottleneck" --> G1["GPU"]
        G1 --- VR["VRAM (limited)"]
    end
    subgraph U["Unified memory SoC"]
        UM["Shared memory pool"]
        C2["CPU"] --- UM
        G2["GPU"] --- UM
        N2["NPU"] --- UM
    end
```

## The idea

In a **discrete GPU** setup, the CPU and GPU own separate physical memory pools. Moving a tensor from system RAM to GPU memory requires copying bytes over PCIe. If a model fits completely inside VRAM, inference stays fast. If even a fraction of the model spills into host RAM, every generated token must drag those spilled weights across PCIe, turning a high-speed GPU into a waiting queue.

A **unified memory SoC** places the CPU, GPU, NPU and memory controllers on one package attached to a single high-bandwidth pool of low-power DRAM (LPDDR-class memory). All three processors share the same physical addresses. A model loaded once by the CPU is immediately readable by the GPU or NPU with zero copy overhead. Because laptop and desktop SoCs often ship with much larger unified memory pools than typical consumer GPU VRAM, they can hold models that would otherwise crash or spill on a discrete card.

The **NPU** (neural processing unit) complements the GPU. Rather than running arbitrary shaders or graphics code, an NPU is a compact, low-power matrix and convolution engine tuned for quantized inference (commonly INT8 or FP16). It delivers far fewer peak operations than a datacenter GPU, yet uses far fewer watts to run speech, vision or small language models continuously on battery power.

Unified memory does not make a laptop as fast as an HBM server. Its memory bandwidth is usually several times lower than datacenter HBM, so single-user token generation remains strictly limited by how fast the chip can stream weights out of memory.

## The formula

During autoregressive decode at batch size 1, the model reads every weight byte (plus the KV cache) from memory once per generated token. Assuming memory reads dominate and compute never stalls, the ideal decode ceiling is:

$$
\text{tokens/s} \le \frac{B}{S + S_{\text{kv}}}
$$

Here $B$ is effective memory bandwidth in bytes per second, $S$ is the size of the model weights in bytes, and $S_{\text{kv}}$ is the size of the KV cache read at the current context length. Real systems reach a fraction of this ceiling (often roughly 60% to 80%) because of kernel launch overhead, metadata and imperfect bus utilization.

When a discrete GPU spills part of the model into host RAM over PCIe, each token pays two sequential transfers:

$$
t_{\text{token}} = \frac{S_{\text{vram}}}{B_{\text{vram}}} + \frac{S_{\text{host}}}{B_{\text{pcie}}}
$$

Here $S_{\text{vram}}$ and $S_{\text{host}}$ are the weight bytes stored in VRAM and host RAM, while $B_{\text{vram}}$ and $B_{\text{pcie}}$ are their respective bandwidths. The slower link quickly dominates total time.

## The worked example

All numbers below are **illustrative** and use decimal gigabytes ($1\text{ GB} = 10^9$ bytes). Take an 8-billion-parameter (8B) LLM:

- **FP16 weights** (2 bytes per parameter): $S = 8 \times 10^9 \times 2 = 16.0\text{ GB}$.
- **4-bit quantized weights** (0.5 bytes per parameter, ignoring small scale metadata): $S = 8 \times 10^9 \times 0.5 = 4.0\text{ GB}$.

Compare the single-user decode ceiling $B / S$ (and a 70% efficiency estimate) across three illustrative memory bandwidth tiers, first ignoring the KV cache:

| Illustrative tier | Bandwidth | FP16 (16 GB) ideal / 70% | 4-bit (4 GB) ideal / 70% |
|---|---|---|---|
| Base laptop unified memory | 100 GB/s | 6.25 / 4.38 tok/s | 25.00 / 17.50 tok/s |
| Workstation unified memory | 400 GB/s | 25.00 / 17.50 tok/s | 100.00 / 70.00 tok/s |
| Datacenter HBM accelerator | 2,000 GB/s | 125.00 / 87.50 tok/s | 500.00 / 350.00 tok/s |

Now add an illustrative FP16 KV cache for 32 layers, 8 key-value heads, head dimension 128 and 4,096 tokens: $2 \times 32 \times 8 \times 128 \times 2 \times 4096 = 0.537\text{ GB}$. On the 100 GB/s tier with 4-bit weights, the ideal ceiling drops from $25.00$ to $100 / 4.537 = 22.04\text{ tok/s}$.

Next, test the **PCIe spill penalty**. Suppose a discrete GPU has 12 GB of 500 GB/s VRAM and must run the 16 GB FP16 model, leaving 4 GB in host RAM over a unidirectional 31.5 GB/s PCIe Gen4 x16 link:

- Reading 12 GB from VRAM takes $12 / 500 = 24.0\text{ ms}$.
- Streaming 4 GB over PCIe takes $4 / 31.5 = 127.0\text{ ms}$.
- Total time per token is $151.0\text{ ms}$, giving only $6.62\text{ tok/s}$ (versus $31.25\text{ tok/s}$ if all 16 GB fit in VRAM). Only 25% of the weights spilled, yet PCIe accounts for 84.1% of the token time.

Finally, compare power on an illustrative 60 Wh battery. A 4 W NPU runs for 15.0 hours, while a 20 W GPU runs for 3.0 hours. If both sustain 20 tok/s on a small model, the NPU delivers $5.00\text{ tok/J}$ versus $1.00\text{ tok/J}$ for the GPU.

## Code

This script reproduces every bandwidth, KV cache, spill penalty and energy number from the worked example.

```python
params = 8e9
s_fp16 = params * 2 / 1e9
s_4bit = params * 0.5 / 1e9
print("weights GB (FP16, 4-bit):", s_fp16, s_4bit)

tiers = [
    ("Base laptop", 100.0),
    ("Workstation", 400.0),
    ("HBM server", 2000.0),
]
for name, bw in tiers:
    for label, size in [("FP16", s_fp16), ("4-bit", s_4bit)]:
        ideal = bw / size
        print(f"{name:12s} | {label:5s} | ideal={ideal:.2f} tok/s | 70%={ideal*0.7:.2f} tok/s")

kv_gb = (2 * 32 * 8 * 128 * 2 * 4096) / 1e9
print("KV cache GB:", round(kv_gb, 3))
print("100 GB/s 4-bit + KV ideal:", round(100.0 / (s_4bit + kv_gb), 2), "tok/s")

t_vram = 12.0 / 500.0
t_pcie = 4.0 / 31.5
t_total = t_vram + t_pcie
print("spill ms (vram, pcie, total):", round(t_vram*1000, 1), round(t_pcie*1000, 1), round(t_total*1000, 1))
print("PCIe share %:", round(t_pcie / t_total * 100, 1))
print("spill ceiling:", round(1 / t_total, 2), "vs fit:", round(500.0 / 16.0, 2))

print("battery hrs (4W NPU, 20W GPU):", 60.0 / 4.0, 60.0 / 20.0)
print("tok/J at 20 tok/s (NPU, GPU):", round(20 / 4.0, 2), round(20 / 20.0, 2))
```

## Where this shows up in LLMs

Local inference tools rely heavily on unified memory SoCs because a single laptop or compact desktop can load quantized 30B to 70B+ parameter models completely in memory without splitting them across multiple consumer GPUs. Meanwhile, NPUs handle smaller on-device assistants, wake-word detection, vision encoders and embedding generation in the background where battery life matters more than raw peak throughput. Both designs shift the bottleneck away from PCIe copies and back toward memory bandwidth per watt.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the main architectural advantage of unified memory over a discrete GPU with separate VRAM?",
      "options": [
        "Unified memory eliminates the need for quantization",
        "CPU, GPU and NPU share one memory pool without copying tensors over PCIe",
        "Unified memory always provides higher bandwidth than datacenter HBM",
        "Unified memory allows training without gradients"
      ],
      "answer": 1,
      "explain": "All processors on the SoC address the same physical DRAM pool, avoiding slow PCIe transfers and copies. HBM still typically offers much higher bandwidth than LPDDR-class unified memory."
    },
    {
      "q": "In the PCIe spill worked example, 25% of the model sits in host RAM. What share of the total token time is spent transferring those bytes over PCIe?",
      "options": [
        "25.0%",
        "50.0%",
        "84.1%",
        "15.9%"
      ],
      "answer": 2,
      "explain": "The 4 GB host transfer takes 127.0 ms out of 151.0 ms total (127.0 / 151.0 = 84.1%). The slower link dominates token latency even when only a quarter of the model spills."
    },
    {
      "q": "Why does switching an 8B model from FP16 to 4-bit weights roughly quadruple the single-user decode ceiling?",
      "options": [
        "It cuts weight bytes read per token by 4x on a bandwidth-bound workload",
        "It reduces the number of transformer layers by 4x",
        "It doubles the number of CPU cores",
        "It removes the KV cache entirely"
      ],
      "answer": 0,
      "explain": "Single-user decode streams all weights once per token. Shrinking weights from 16 GB to 4 GB drops memory traffic by 4x, raising B / S by 4x (before metadata and KV cache)."
    },
    {
      "q": "For an always-on assistant running on a laptop battery, why might an NPU beat a faster GPU?",
      "options": [
        "NPUs run arbitrary graphics shaders faster",
        "NPUs hold more system RAM than the CPU",
        "NPUs remove the need for any model weights",
        "NPUs deliver more tokens per joule for fixed-function quantized inference"
      ],
      "answer": 3,
      "explain": "NPUs strip out general-purpose programmability to spend less power per operation, extending battery life and reducing heat on steady inference workloads."
    }
  ]
}
```
