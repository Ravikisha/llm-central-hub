---
title: "torch.compile and TorchInductor"
summary: "TorchDynamo captures Python bytecode into FX graphs with guards, AOTAutograd adds backward passes, and TorchInductor generates fused Triton or C++ kernels."
---

Eager PyTorch executes each line of Python immediately, which makes debugging easy but adds two costs on every step: Python interpreter dispatch and separate accelerator kernel launches. `torch.compile` keeps Python syntax intact while shifting execution into a just-in-time (JIT) compiler stack that captures graphs, fuses operators, and emits native kernels.

## The compilation flow

Read the diagram from top to bottom. Python bytecode passes through TorchDynamo, which records tensor operations into a graph while installing guards. AOTAutograd traces both forward and backward passes ahead of time, and TorchInductor lowers the result into fused Triton kernels (for GPUs) or C++ kernels (for CPUs). When Python hits code it cannot capture, a graph break sends execution back to eager mode.

```mermaid
flowchart TB
    PY["Python function (bytecode)"] --> DYN["TorchDynamo (frame hook)"]
    DYN --> G{"Guards valid?"}
    G -- "No" --> RE["Recompile new graph"]
    RE --> FX["FX graph"]
    G -- "Yes" --> FX
    DYN -- "Graph break" --> EAG["Eager Python fallback"]
    FX --> AOT["AOTAutograd (fwd + bwd)"]
    AOT --> IND["TorchInductor (loop IR + fusion)"]
    IND --> K["Triton (GPU) or C++ (CPU)"]
```

## How each layer works

**TorchDynamo** hooks into CPython's frame evaluation mechanism to inspect bytecode right before a function runs. As it steps through instructions, it symbolically traces tensor operations into an **FX graph** (a lightweight Python-level graph representation). It also attaches **guards**, fast runtime checks on assumptions such as tensor shapes, data types, device placement, and Python constants. If a later call satisfies the guards, the cached compiled graph runs directly; if a guard fails, TorchDynamo recompiles a specialized version.

A **graph break** occurs when TorchDynamo encounters Python code it cannot safely capture into the graph, such as a data-dependent branch (`if x.sum() > 0:`), printing a tensor value, or calling an unsupported C extension. Rather than failing, TorchDynamo finishes the current subgraph, drops back to eager Python for the unsupported line, and starts a new subgraph afterward. That preserves correctness, yet every break adds a Python round-trip and stops fusion across the boundary.

**AOTAutograd** (ahead-of-time autograd) traces through PyTorch's automatic differentiation engine before execution to produce joint forward and backward graphs. It then partitions them so intermediates saved for the backward pass can be minimised or recomputed instead of written out blindly.

**TorchInductor** is the default backend compiler. It lowers each FX operator into a small define-by-run loop-level IR, identifies fusible pointwise and reduction chains, and generates **Triton** kernels for GPUs or C++ with OpenMP for CPUs. By lowering to a compact loop IR instead of calling hand-written kernel templates, TorchInductor fuses long operator chains automatically.

## Latency and graph break model

For a chain of operations split into $S$ compiled subgraphs (so there are $S - 1$ graph breaks), an illustrative latency model sums memory transfer time and per-subgraph launch overhead:

$$
T(S) = \frac{B(S)}{\beta} + S \cdot (T_{\text{py}} + T_{\text{launch}})
$$

Here $S$ is the number of subgraphs, $B(S)$ is the total bytes transferred between global memory and the accelerator, $\beta$ is memory bandwidth (bytes per microsecond), $T_{\text{py}}$ is Python dispatch overhead per subgraph entry, and $T_{\text{launch}}$ is GPU kernel launch overhead per kernel. When one fused kernel covers an entire chain, $S = 1$ and $B(1)$ reads the input once and writes the output once.

## The worked example

Consider an illustrative 6-operation pointwise chain on an fp16 (2 bytes per element) tensor of shape `(2048, 2048)`. The tensor holds $4{,}194{,}304$ elements, which is `8,388,608` bytes (8.389 MB decimal). Use illustrative hardware and runtime constants: $\beta = 1{,}000$ GB/s (1,000,000 bytes/$\mu$s), $T_{\text{py}} = 15.0\ \mu$s per entry, and $T_{\text{launch}} = 10.0\ \mu$s per launch.

Assume each subgraph launches one fused kernel that reads its input tensor once and writes its output tensor once (`2 * 8.389` MB per subgraph):

| Execution mode | Subgraphs $S$ | Bytes moved (MB) | Memory time ($\mu$s) | Overhead ($\mu$s) | Total ($\mu$s) |
|---|---|---|---|---|---|
| Eager (6 separate ops) | 6 | 100.663 | 100.66 | 150.0 | 250.66 |
| Compiled, 0 graph breaks | 1 | 16.777 | 16.78 | 25.0 | 41.78 |
| Compiled, 2 graph breaks | 3 | 50.332 | 50.33 | 75.0 | 125.33 |

Removing all breaks delivers a 6.0x speedup over eager execution (`250.66 / 41.78`). Introducing two graph breaks splits the six operations into three subgraphs of two operations each. It still beats eager execution by 2.0x (`250.66 / 125.33`), yet it runs 3.0x slower than the clean compiled graph (`125.33 / 41.78`) because intermediates cross every break boundary through memory and trigger extra dispatch overhead.

Now trace a short sequence of 8 requests through a guard cache keyed by `(shape, dtype)`: two calls with `((4, 128), fp16)`, one `((8, 128), fp16)`, one `((4, 128), fp16)`, one `((8, 128), bf16)`, one `((8, 128), fp16)`, and two `((4, 256), fp16)`. Four unique signatures trigger 4 compilations, and the other 4 calls hit the cache. In production, dynamic shape handling avoids recompiling for every distinct sequence length or batch size.

## Code

This script reproduces the illustrative latency table and the guard-cache simulation.

```python
N = 2048 * 2048
elem_bytes = 2
tensor_bytes = N * elem_bytes
beta_bytes_per_us = 1000e9 / 1e6

T_py = 15.0
T_launch = 10.0
num_ops = 6

def estimate(num_subgraphs):
    bytes_moved = 2 * num_subgraphs * tensor_bytes
    mem_us = bytes_moved / beta_bytes_per_us
    overhead_us = num_subgraphs * (T_launch + T_py)
    total_us = mem_us + overhead_us
    return {
        "subgraphs": num_subgraphs,
        "bytes_mb": round(bytes_moved / 1e6, 3),
        "mem_us": round(mem_us, 2),
        "overhead_us": round(overhead_us, 2),
        "total_us": round(total_us, 2),
    }

eager = estimate(num_ops)
clean = estimate(1)
breaks = estimate(3)

print("tensor_bytes:", tensor_bytes, "MB:", round(tensor_bytes / 1e6, 3))
print("eager:", eager)
print("compiled_clean:", clean)
print("compiled_breaks:", breaks)
print("speedup clean vs eager:", round(eager["total_us"] / clean["total_us"], 2))
print("speedup breaks vs eager:", round(eager["total_us"] / breaks["total_us"], 2))
print("slowdown breaks vs clean:", round(breaks["total_us"] / clean["total_us"], 2))

cache = set()
requests = [
    ((4, 128), "fp16"),
    ((4, 128), "fp16"),
    ((8, 128), "fp16"),
    ((4, 128), "fp16"),
    ((8, 128), "bf16"),
    ((8, 128), "fp16"),
    ((4, 256), "fp16"),
    ((4, 256), "fp16"),
]
hits = compiles = 0
for guard in requests:
    if guard in cache:
        hits += 1
    else:
        cache.add(guard)
        compiles += 1
print("guard requests:", len(requests), "compiles:", compiles, "hits:", hits)
```

## Where this shows up in LLMs

Training and inference scripts for transformer models frequently call `torch.compile` on individual decoder layers or the full model to fuse RMSNorm, residual additions, rotary embeddings, and MLP activations into fewer Triton kernels. Guard checks also explain why variable-length chat workloads can suffer latency spikes if each new prompt length forces recompilation, unless dynamic shapes or length bucketing are enabled.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the role of a guard in TorchDynamo?",
      "options": [
        "It encrypts model weights before code generation",
        "It checks runtime assumptions like shape and dtype before reusing a cached compiled graph",
        "It replaces the backward pass with finite differences",
        "It prevents Triton from fusing elementwise operators"
      ],
      "answer": 1,
      "explain": "TorchDynamo caches compiled graphs under assumptions captured at trace time. Guards verify those assumptions cheaply on future calls and trigger recompilation when they change."
    },
    {
      "q": "In the worked example, why is the compiled run with 2 graph breaks 3.0x slower than the clean compiled run?",
      "options": [
        "It splits the chain into 3 subgraphs, tripling both memory traffic and dispatch/launch overhead",
        "It runs all matrix multiplications on the CPU",
        "It turns fp16 tensors into fp64",
        "AOTAutograd disables gradient checkpointing on graph breaks"
      ],
      "answer": 0,
      "explain": "Two breaks split 6 ops into 3 subgraphs. In the illustrative model, total bytes rise from 16.777 MB to 50.332 MB and overhead rises from 25.0 us to 75.0 us, turning 41.78 us into 125.33 us."
    },
    {
      "q": "Which layer in the stack converts the FX graph into fused Triton or C++ kernels?",
      "options": [
        "Python bytecode parser",
        "AOTAutograd",
        "TorchInductor",
        "The garbage collector"
      ],
      "answer": 2,
      "explain": "TorchDynamo captures the FX graph, AOTAutograd prepares forward and backward graphs, and TorchInductor lowers loop-level IR into Triton (GPU) or C++ (CPU) kernels."
    },
    {
      "q": "In the 8-request guard cache simulation, why are there 4 compilations and 4 hits?",
      "options": [
        "The cache can only hold 4 entries at a time",
        "Every odd-numbered request forces a graph break",
        "Data types are ignored by guards",
        "There are 4 distinct (shape, dtype) pairs, so each unseen pair compiles once and repeats hit"
      ],
      "answer": 3,
      "explain": "Changing either shape or dtype creates a new guard signature. Across the 8 requests, 4 unique pairs appear, yielding 4 compiles and 4 cache hits."
    }
  ]
}
```
