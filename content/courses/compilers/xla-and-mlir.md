---
title: "XLA and MLIR"
summary: "XLA compiles whole static-shape graphs for accelerators, while MLIR replaces monolithic IRs with reusable dialects that lower step by step across hardware."
---

Writing a dedicated compiler from every machine learning framework to every hardware accelerator quickly becomes unmanageable. Two major compiler projects address this complexity from complementary angles: **XLA** (Accelerated Linear Algebra) optimises whole static-shape computation graphs end to end, and **MLIR** (Multi-Level Intermediate Representation) provides a shared infrastructure for building and lowering layered dialects.

## Progressive lowering across dialects

Follow the diagram from top to bottom. Multiple model frontends translate into a single portable graph dialect (such as StableHLO, the stable versioned dialect derived from XLA's graph representation). Instead of jumping straight from matrix operations to machine instructions, MLIR lowers step by step across smaller dialects until hardware-specific code generators take over.

```mermaid
flowchart TB
    F1["Framework A"] --> SH["StableHLO / XLA HLO (tensors)"]
    F2["Framework B"] --> SH
    F3["Framework C"] --> SH
    SH --> LN["Linalg (structured ops on tensors)"]
    LN --> MR["MemRef and SCF (buffers and loops)"]
    MR --> LV["LLVM dialect (CPU)"]
    MR --> NV["NVVM / GPU dialect (GPU)"]
    MR --> AC["Accelerator backend"]
```

## XLA and whole-program compilation

XLA takes an entire computation graph encoded in **HLO** (High-Level Optimizer IR) and compiles it together. Because XLA sees the full graph, it can run aggressive global passes before launching a single executable:

- **Algebraic simplification** removes redundant transposes, reshapes, and identity operations.
- **Operator fusion** combines elementwise and reduction subgraphs into single accelerator kernels.
- **Layout assignment** chooses contiguous tensor layouts tailored to the target device so matrix engines read memory cleanly.
- **Buffer assignment** analyses tensor liveness statically to reuse fixed memory regions without calling a dynamic allocator during execution.

XLA's core trade-off is **static shapes**. Knowing every tensor dimension at compile time enables tight memory planning and fast execution, especially on accelerator pods. However, variable-length inputs cannot run through a single compiled shape without either recompiling or **bucketing** (padding each request up to the next precompiled length boundary).

## MLIR and dialects

Traditional compilers often force every optimisation into one monolithic IR. High-level tensor transformations lose structure if lowered too early, while low-level loop optimisations are awkward to write on high-level nodes.

MLIR solves this by letting engineers define modular **dialects**. Each dialect bundles a coherent set of operations, types, and attributes for one level of abstraction. An MLIR pass converts operations from a higher dialect into a lower dialect in small steps, called **progressive lowering**. For example, tensor operations in StableHLO lower to structured linear algebra (`Linalg`), bufferisation turns immutable tensors into explicit memory references (`MemRef`) with structured control-flow loops (`SCF`), and final passes target the LLVM dialect for CPUs or GPU dialects for accelerators.

## Two simple cost formulas

Sharing a hub dialect turns a quadratic integration problem into a linear one. Connecting $M$ frontends directly to $N$ backends requires $M \times N$ pairwise translators. Routing everything through one shared hub IR requires:

$$
\text{Translators}_{\text{hub}} = M + N
$$

Here $M$ is the number of frameworks and $N$ is the number of hardware targets.

When serving variable-length prompts on a static-shape compiler like XLA, each request of length $L_i$ is padded to its smallest bucket $B(L_i) \ge L_i$. The wasted fraction of padded tokens and padded quadratic attention entries are:

$$
W_{\text{tok}} = \frac{\sum_i (B(L_i) - L_i)}{\sum_i B(L_i)}, \qquad W_{\text{quad}} = \frac{\sum_i (B(L_i)^2 - L_i^2)}{\sum_i B(L_i)^2}
$$

Here $L_i$ is the real token length of request $i$, and $B(L_i)$ is the padded bucket length assigned to it.

## The worked example

First, check the bridge count for $M = 4$ frameworks and $N = 5$ hardware targets. Direct pairwise compilers need $4 \times 5 = 20$ bridges, whereas a shared MLIR hub needs $4 + 5 = 9$ bridges. Adding one more hardware backend ($N = 6$) forces 4 new pairwise bridges (24 total), but only 1 new bridge into the hub (10 total).

Second, evaluate static-shape bucketing for six illustrative prompt lengths: `[110, 128, 195, 250, 300, 500]`. The actual token sum is `1,483`, and the actual sum of squared lengths $\sum L_i^2$ (a proxy for attention score-matrix entries) is `469,009`. Compare three bucket schemes:

| Scheme | Buckets | Padded tokens | Token waste | Padded $\sum B^2$ | Attention waste | Compiled executables used |
|---|---|---|---|---|---|---|
| Single max | `[512]` | 3,072 | 51.7% | 1,572,864 | 70.2% | 1 |
| Coarse | `[128, 256, 512]` | 1,792 | 17.2% | 688,128 | 31.8% | 3 |
| Fine | `[128, 192, 256, 384, 512]` | 1,664 | 10.9% | 573,440 | 18.2% | 4 |

Look at the trade-off. Padding everything to `512` needs only 1 compiled executable, yet 51.7% of tokens and 70.2% of quadratic attention work are wasted padding. Adding two coarse buckets (`128` and `256`) slashes attention waste from 70.2% down to 31.8% at the cost of compiling 3 executables. The fine scheme trims attention waste further to 18.2%, and only 4 of its 5 buckets (`128`, `256`, `384`, `512`) are actually used by these six requests because none falls between `129` and `192`.

## Code

This script checks the bridge counts and computes token and quadratic padding waste for all three bucket schemes.

```python
M, N = 4, 5
print("M=4, N=5 -> pairwise:", M * N, "hub:", M + N)
print("M=4, N=6 -> pairwise:", M * (N + 1), "hub:", M + (N + 1))

lengths = [110, 128, 195, 250, 300, 500]
actual_tokens = sum(lengths)
actual_quad = sum(L * L for L in lengths)

schemes = {
    "single_512": [512],
    "coarse_3":   [128, 256, 512],
    "fine_5":     [128, 192, 256, 384, 512],
}

print("actual_tokens:", actual_tokens, "actual_quad:", actual_quad)
for name, buckets in schemes.items():
    chosen = [next(b for b in buckets if b >= L) for L in lengths]
    pad_tokens = sum(chosen)
    token_waste = (pad_tokens - actual_tokens) / pad_tokens
    pad_quad = sum(b * b for b in chosen)
    quad_waste = (pad_quad - actual_quad) / pad_quad
    executables = len(set(chosen))
    print(f"{name}: chosen={chosen}, pad_tokens={pad_tokens}, "
          f"token_waste={round(token_waste * 100, 1)}%, "
          f"pad_quad={pad_quad}, quad_waste={round(quad_waste * 100, 1)}%, "
          f"executables={executables}")
```

## Where this shows up in LLMs

Large-scale LLM training and serving on TPUs, GPUs, and custom AI accelerators heavily use XLA (via JAX, PyTorch/XLA, and OpenXLA) and MLIR-based stacks. Serving teams routinely choose a small ladder of sequence-length buckets so prompts avoid slow recompilations while keeping quadratic attention padding low. StableHLO lets models move between frameworks and hardware compiler backends without rewriting operator lowerings for every pair.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does routing M frameworks and N backends through a shared MLIR hub scale better than direct compilers?",
      "options": [
        "It eliminates the need for backend code generators",
        "It replaces M * N pairwise bridges with M + N bridges",
        "It turns every quadratic attention layer into linear time",
        "It removes all memory allocation passes"
      ],
      "answer": 1,
      "explain": "With 4 frameworks and 5 backends, pairwise compilers require 20 bridges, while a shared hub needs 9 bridges and only 1 extra bridge per new backend."
    },
    {
      "q": "In the worked example, how much quadratic attention waste occurs when all six prompts are padded to 512?",
      "options": [
        "10.9%",
        "18.2%",
        "31.8%",
        "70.2%"
      ],
      "answer": 3,
      "explain": "Padded squared lengths sum to 1,572,864 versus 469,009 actual squared lengths, so (1,572,864 - 469,009) / 1,572,864 = 70.2% waste."
    },
    {
      "q": "What is progressive lowering in MLIR?",
      "options": [
        "Converting operations step by step across dialects from high-level tensors down to hardware code",
        "Lowering model precision from fp32 to int4 automatically",
        "Removing unused layers from the top of a transformer",
        "Padding dynamic sequence lengths down to the shortest prompt"
      ],
      "answer": 0,
      "explain": "Progressive lowering keeps each optimisation at the abstraction level where it is clearest, such as fusing in tensor dialects before lowering to buffers, loops, and LLVM."
    },
    {
      "q": "What happens in XLA serving when you add more fine-grained sequence-length buckets?",
      "options": [
        "Both padding waste and compiled executable count drop to zero",
        "Padding waste increases while compile count drops",
        "Padding waste drops, but you must compile and cache more static executables",
        "Buckets disable layout assignment"
      ],
      "answer": 2,
      "explain": "Finer buckets fit prompt lengths more tightly (dropping attention waste from 70.2% to 18.2% in the example), at the cost of compiling and storing an executable for each distinct bucket."
    }
  ]
}
```
