---
title: "Compiler architecture and intermediate representations"
summary: "ML compilers lower model graphs through staged intermediate representations so passes can remove wasted work and reuse memory before code generation."
---

A neural network written in Python looks like a sequence of library calls. Running each call one by one forces the runtime to dispatch work repeatedly, allocate fresh buffers, and ignore redundancies across operations. An AI compiler solves this by reading the whole computation first, rewriting it into simpler forms, and emitting fast hardware kernels.

## The compilation pipeline

Follow the diagram from top to bottom. A model enters through a frontend, moves through a graph-level intermediate representation (IR) and a loop-level IR, and ends as machine code for a target device. Separating these stages keeps hardware-independent rewrites away from chip-specific scheduling.

```mermaid
flowchart TB
    M["Model code (Python)"] --> FE["Frontend capture"]
    FE --> GIR["Graph IR (tensors and ops, SSA)"]
    GIR --> GP["Graph passes (fold, CSE, DCE)"]
    GP --> LIR["Loop IR (loops, buffers, strides)"]
    LIR --> SC["Schedule and tiling"]
    SC --> CG["Code generation"]
    CG --> K["Hardware kernel (GPU or CPU)"]
```

## Intermediate representations

An intermediate representation (IR) is the internal data structure a compiler reads and rewrites between input code and machine code. AI compilers usually maintain at least two levels of IR because different optimisations need different information.

A **graph-level IR** represents a computation as tensor operators, shapes, data types, and edges. It usually uses **static single assignment (SSA)** form, meaning every named value is assigned exactly once. SSA makes data dependencies explicit, so the compiler can see immediately when two operators compute the same result or when an operator's output is never read.

A **loop-level IR** lowers each tensor operator into explicit nested loops, memory buffers, index expressions, and strides. Graph passes cannot easily express thread binding, shared-memory tiling, or vectorisation. Loop-level IR makes memory accesses visible so the compiler can optimise them for a specific processor.

## Classic graph passes

Three standard passes clean up a graph IR before lowering:

- **Constant folding** evaluates operations whose inputs are already known constants at compile time, replacing the operation with a single constant node.
- **Common subexpression elimination (CSE)** detects two pure operations with the same operator and identical inputs, keeps the first, and redirects consumers of the second to reuse its result.
- **Dead code elimination (DCE)** walks backward from the graph outputs and drops any node that no output depends on.

Each pass is simple on its own, yet their order matters. Running constant folding before CSE can expose identical expressions, and running CSE before DCE leaves the duplicate node unused so DCE removes it.

## Cost and memory formulas

To measure what passes save, track floating-point operations (FLOPs) and tensor byte sizes. For a dense tensor with dimensions $d_1, d_2, \dots, d_k$ and element size $b$ bytes, the tensor footprint is:

$$
\text{bytes} = b \prod_{i=1}^{k} d_i
$$

Here $b$ is the byte width of one element (4 bytes for fp32, 2 bytes for fp16), and each $d_i$ is one axis length. For a matrix multiplication of shapes $(m, k)$ and $(k, n)$, counting one multiply and one add per inner product gives:

$$
\text{FLOPs}_{\text{matmul}} = 2 m k n
$$

Here $m$, $k$, and $n$ are the row, shared, and column dimensions.

A compiler also tracks **liveness**, the span from when an intermediate tensor is produced until its last consumer reads it. Once no later operation needs a tensor, its memory buffer can be reused for a newer tensor.

## The worked example

Consider this small fp32 ($b = 4$ bytes) SSA program whose sole output is `t9`:

| Node | Operation | Inputs | Shape | Intermediate bytes | FLOPs |
|---|---|---|---|---|---|
| `t0` | `param` | none | (64, 128) | input | 0 |
| `t1` | `param` | none | (128, 64) | input | 0 |
| `t2` | `const(2.0)` | none | (1,) | const | 0 |
| `t3` | `const(3.0)` | none | (1,) | const | 0 |
| `t4` | `mul` | `t2, t3` | (1,) | 4 | 1 |
| `t5` | `matmul` | `t0, t1` | (64, 64) | 16,384 | 1,048,576 |
| `t6` | `matmul` | `t0, t1` | (64, 64) | 16,384 | 1,048,576 |
| `t7` | `mul` | `t5, t4` | (64, 64) | 16,384 | 4,096 |
| `t8` | `add` | `t6, t7` | (64, 64) | 16,384 | 4,096 |
| `t9` | `relu` | `t8` | (64, 64) | 16,384 | 4,096 |
| `t10` | `relu` | `t0` | (64, 128) | 32,768 | 8,192 |

Before optimisation, there are 11 total nodes, 7 compute operations, 2 matrix multiplications, 2,117,633 FLOPs, and 114,692 bytes summed across intermediate outputs. Run the three passes in order:

1. **Constant folding** replaces `t4 = mul(t2, t3)` with `const(6.0)`. Compute ops drop from 7 to 6, FLOPs drop by 1 to 2,117,632, and intermediate byte sum drops by 4 to 114,688 bytes.
2. **CSE** sees that `t6` computes the same `matmul(t0, t1)` as `t5`. It redirects `t8` to `add(t5, t7)` and drops `t6`. Compute ops fall to 5, matrix multiplications fall from 2 to 1, FLOPs fall to 1,069,056, and intermediate byte sum drops to 98,304 bytes.
3. **DCE** traces backward from `t9` and finds that `t2`, `t3`, and `t10` are unreachable. It deletes all three. The final IR has 7 nodes, 4 compute operations, 1,060,864 FLOPs (a 49.9% reduction), and 65,536 bytes across intermediate tensors (a 42.9% reduction).

Now check liveness on the final schedule (`t5`, `t7`, `t8`, `t9`). When `t8` runs, `t5`, `t7`, and `t8` are all live, totalling 49,152 bytes. Both `t5` and `t7` end at `t8` and are freed before `t9` runs, so `t9` reuses space and peak live memory stays at 49,152 bytes. That is 25.0% below the 65,536-byte sum of all four intermediate buffers.

## Code

This script implements the SSA IR, runs constant folding, CSE, and DCE, and prints the FLOPs, byte sums, and peak live memory from the example.

```python
BYTES_PER_FP32 = 4

ir = [
    ("t0", "param",  (),           (64, 128)),
    ("t1", "param",  (),           (128, 64)),
    ("t2", "const",  (2.0,),       (1,)),
    ("t3", "const",  (3.0,),       (1,)),
    ("t4", "mul",    ("t2", "t3"), (1,)),
    ("t5", "matmul", ("t0", "t1"), (64, 64)),
    ("t6", "matmul", ("t0", "t1"), (64, 64)),
    ("t7", "mul",    ("t5", "t4"), (64, 64)),
    ("t8", "add",    ("t6", "t7"), (64, 64)),
    ("t9", "relu",   ("t8",),      (64, 64)),
    ("t10", "relu",  ("t0",),      (64, 128)),
]
output = "t9"

def numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n

def node_bytes(node):
    return numel(node[3]) * BYTES_PER_FP32

def node_flops(node, by_name):
    _, op, args, shape = node
    if op == "matmul":
        m, k = by_name[args[0]][3]
        _, n = by_name[args[1]][3]
        return 2 * m * k * n
    if op in ("mul", "add", "relu"):
        return numel(shape)
    return 0

def stats(prog, out_name):
    by_name = {n[0]: n for n in prog}
    compute_ops = [n for n in prog if n[1] not in ("param", "const")]
    flops = sum(node_flops(n, by_name) for n in prog)
    matmuls = sum(1 for n in prog if n[1] == "matmul")
    sum_inter = sum(node_bytes(n) for n in compute_ops)
    last_use = {}
    for i, (_, op, args, _) in enumerate(prog):
        if op not in ("param", "const"):
            for a in args:
                if a in by_name and by_name[a][1] not in ("param", "const"):
                    last_use[a] = i
    last_use[out_name] = len(prog)
    live, peak = set(), 0
    for i, (name, op, _, _) in enumerate(prog):
        if op not in ("param", "const"):
            live.add(name)
            peak = max(peak, sum(node_bytes(by_name[x]) for x in live))
            live = {x for x in live if last_use.get(x, -1) > i}
    return {"nodes": len(prog), "compute_ops": len(compute_ops), "matmuls": matmuls,
            "flops": flops, "sum_inter_bytes": sum_inter, "peak_live_bytes": peak}

def constant_fold(prog):
    consts, out = {}, []
    for name, op, args, shape in prog:
        if op == "const":
            consts[name] = args[0]
            out.append((name, op, args, shape))
        elif op == "mul" and all(a in consts for a in args):
            val = consts[args[0]] * consts[args[1]]
            consts[name] = val
            out.append((name, "const", (val,), shape))
        else:
            out.append((name, op, args, shape))
    return out

def cse(prog, out_name):
    seen, remap, out = {}, {}, []
    for name, op, args, shape in prog:
        if op in ("param", "const"):
            out.append((name, op, args, shape))
            continue
        new_args = tuple(remap.get(a, a) for a in args)
        key = (op, new_args)
        if key in seen:
            remap[name] = seen[key]
        else:
            seen[key] = name
            out.append((name, op, new_args, shape))
    return out, remap.get(out_name, out_name)

def dce(prog, out_name):
    by_name = {n[0]: n for n in prog}
    needed, stack = set(), [out_name]
    while stack:
        cur = stack.pop()
        if cur in needed or cur not in by_name:
            continue
        needed.add(cur)
        _, op, args, _ = by_name[cur]
        if op not in ("param", "const"):
            stack.extend(args)
    return [n for n in prog if n[0] in needed]

before = stats(ir, output)
print("before:", before)
ir1 = constant_fold(ir)
print("after fold:", stats(ir1, output))
ir2, out2 = cse(ir1, output)
print("after cse:", stats(ir2, out2))
ir3 = dce(ir2, out2)
after = stats(ir3, out2)
print("after dce:", after)
print("flop reduction:", round((before["flops"] - after["flops"]) / before["flops"] * 100, 1), "%")
print("inter byte sum reduction:", round((before["sum_inter_bytes"] - after["sum_inter_bytes"]) / before["sum_inter_bytes"] * 100, 1), "%")
print("peak live reduction vs sum:", round((after["sum_inter_bytes"] - after["peak_live_bytes"]) / after["sum_inter_bytes"] * 100, 1), "%")
```

## Where this shows up in LLMs

Every major LLM training and serving stack relies on staged IRs and these exact cleanup passes. Model graphs exported for inference often contain static scaling factors, dropout layers turned into no-ops, and duplicate shape calculations that constant folding, CSE, and DCE strip out automatically. Liveness-based buffer reuse also lets serving engines fit larger batches and longer contexts into fixed GPU memory without changing model outputs.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why do AI compilers usually separate graph-level IR from loop-level IR?",
      "options": [
        "Graph IR exposes tensor dependencies while loop IR exposes memory accesses and tiling",
        "Graph IR only works on CPUs and loop IR only works on GPUs",
        "Loop IR cannot represent matrix multiplications",
        "Graph IR removes the need for code generation"
      ],
      "answer": 0,
      "explain": "Graph passes like CSE and DCE reason over whole operators and SSA values, whereas loop-level passes need explicit buffers, indices, and strides to tile and vectorise code."
    },
    {
      "q": "In the worked example, why does the compiler eliminate 1,048,576 FLOPs during CSE?",
      "options": [
        "It replaces the ReLU activation with a constant",
        "It folds 2.0 * 3.0 into 6.0",
        "It merges the duplicate matmul t6 into t5 and reuses t5 in t8",
        "It shrinks the input matrix t0 to half its size"
      ],
      "answer": 2,
      "explain": "Constant folding removes only 1 FLOP (t4). The large drop comes from deduplicating the second (64, 128) by (128, 64) matrix multiplication, which saves 2 * 64 * 128 * 64 = 1,048,576 FLOPs."
    },
    {
      "q": "Which pass removes the unused node t10 = relu(t0) in the worked example?",
      "options": [
        "Constant folding",
        "Dead code elimination",
        "Common subexpression elimination",
        "Buffer liveness analysis"
      ],
      "answer": 1,
      "explain": "Nothing needed for the output t9 reads t10, so dead code elimination walks backward from t9 and discards t10 along with the now-unused constants t2 and t3."
    },
    {
      "q": "In the final optimised IR, why is peak live intermediate memory 49,152 bytes instead of 65,536 bytes?",
      "options": [
        "All tensors are automatically compressed to fp16",
        "Matrix multiplication writes its output to disk",
        "The output t9 is never stored in memory",
        "Both t5 and t7 finish their last use at t8, so t9 reuses freed memory"
      ],
      "answer": 3,
      "explain": "Summing all four 16,384-byte intermediates gives 65,536 bytes. Tracking liveness shows only three buffers (t5, t7, t8) coexist at the peak, and t5 and t7 are freed before t9 is written."
    }
  ]
}
```
