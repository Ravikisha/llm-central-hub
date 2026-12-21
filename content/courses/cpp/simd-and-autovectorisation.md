---
title: "SIMD and auto-vectorisation"
summary: "How a C++ compiler decides whether a loop can be auto-vectorised, which patterns block it, and how to unlock vector code."
---

The earlier lesson on SIMD and vectorised loops showed how vector lane width $W$ and scalar tails govern loop step counts. In practice, writing a fast loop is not enough: the compiler must prove that packing $W$ iterations into one vector instruction produces the exact same result as running them one by one. If it cannot prove safety, it silently emits scalar code.

Read the flowchart below from top to bottom. Each diamond is a safety check the compiler's auto-vectoriser must pass before emitting packed vector instructions for a loop.

```mermaid
flowchart TB
    A["Plain C++ loop"] --> B{"Trip count known and simple?"}
    B -- "no" --> F["Emit scalar loop + remark"]
    B -- "yes" --> C{"Unit-stride contiguous memory?"}
    C -- "no" --> F
    C -- "yes" --> D{"Pointers provably disjoint?"}
    D -- "no" --> R{"Emit runtime overlap check?"}
    R -- "no" --> F
    R -- "yes" --> E{"Dependence d >= W and FP order ok?"}
    D -- "yes" --> E
    E -- "no" --> F
    E -- "yes" --> G["Emit SIMD loop + scalar tail"]
```

## How the compiler proves safety

Under the C++ "as-if" rule, an optimisation may rewrite a loop only when observable behaviour stays unchanged. Auto-vectorisation commonly breaks down on four issues:

1. **Pointer aliasing.** Two raw pointers passed to a function might overlap in memory. If `out` starts one element after `a`, writing `out[i]` alters `a[i + 1]` for the very next iteration. Compilers either emit a runtime overlap check (adding branch cost and code size) or bail out to scalar. Adding `__restrict__` (a widely supported compiler extension, not standard ISO C++) promises the buffers do not overlap.
2. **Loop-carried dependencies.** Reading a value written by an earlier iteration is only safe to vectorise if the write happened at least $W$ iterations ago. Reading `a[i - 1]` forces sequential execution.
3. **Strict floating-point reductions.** Turning `sum += x[i]` into $W$ partial lane sums re-associates floating-point additions. Because floating-point rounding is not associative, compilers refuse unless you allow re-association (for example with `-ffast-math` or a reduction directive) or write multiple explicit accumulators.
4. **Complex control flow and alignment.** Unpredictable branches can stop packed execution unless the compiler converts them into masked selects. When base addresses are not aligned to the register width, the compiler emits unaligned loads or a short scalar prologue loop ("peeling") to reach an aligned offset.

```cpp
// Not runnable here: hinting non-overlap for the compiler.
#include <cstddef>

void scale_add(float* __restrict__ out,
               const float* __restrict__ a,
               const float* __restrict__ b,
               std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = 2.0f * a[i] + b[i];
  }
}
```

## Reading compiler remarks and knowing when to stop

Before rewriting a loop by hand, ask the compiler why it stayed scalar. GCC-style compilers expose flags like `-fopt-info-vec-missed` and Clang-style compilers provide `-Rpass-missed=loop-vectorize`. Typical messages pinpoint the blocker directly: possible aliasing, a loop-carried dependence, or an unsafe floating-point reduction.

Auto-vectorisation handles elementwise ops, scales, and simple dot products well. When an inner loop needs unusual bit-unpacking (such as 4-bit quantised weights), byte-level table lookups, or tuned register shuffles, engineers usually switch to explicit SIMD intrinsics.

## The safety formulas

For a loop writing `a[i]` while reading `a[i - d]` with SIMD lane width $W$ elements:

$$
d \ge W
$$

Here $d$ is the backward dependence distance in iterations, and $W$ is the vector register width in elements. When $d < W$, a single vector chunk reads elements that earlier lanes in the same chunk were supposed to overwrite first.

For two buffers `a` and `out` spanning $N$ elements each, the buffers are disjoint (no aliasing) when:

$$
(\text{out} + N \le a) \quad \text{or} \quad (a + N \le \text{out})
$$

Here $a$ and $\text{out}$ are starting element addresses, and $N$ is the loop length in elements.

## The worked example

First, see why aliasing breaks naive vectorisation. Start with a 9-element array `a = [1, 2, 3, 4, 5, 6, 7, 8, 9]`, set `out` to start at index 1 of `a`, and run `out[i] = a[i] * 2` for $i = 0 \dots 7$ (equivalently `a[i + 1] = a[i] * 2`).

- **Scalar execution (correct):** each step uses the freshly written value. `a[1] = 2`, `a[2] = 4`, ..., `a[8] = 256`, yielding `[1, 2, 4, 8, 16, 32, 64, 128, 256]`.
- **Naive 4-wide vectorisation (wrong):**
  - Chunk `i = 0..3` reads `[1, 2, 3, 4]`, doubles it, and writes `[2, 4, 6, 8]` into `a[1..4]`. The array becomes `[1, 2, 4, 6, 8, 6, 7, 8, 9]`.
  - Chunk `i = 4..7` reads `[8, 6, 7, 8]`, doubles it, and writes `[16, 12, 14, 16]` into `a[5..8]`. The final array is `[1, 2, 4, 6, 8, 16, 12, 14, 16]`, completely wrong.

Second, test the dependence distance rule on `a[i] = a[i - d] + 1` for length 16 (starting at $i = d$):

| Distance $d$ | Width $W = 4$ | Width $W = 8$ | Why |
|---|---|---|---|
| 1 | Fails | Fails | $1 < 4$ and $1 < 8$: chunk reads overwritten values inside itself |
| 4 | Matches | Fails | $4 \ge 4$ passes, but $4 < 8$ fails on 8-wide lanes |
| 8 | Matches | Matches | $8 \ge 4$ and $8 \ge 8$: every lane reads already-finished data |

## Reproducing both checks in Python

This block runs the aliased scalar loop against a naive 4-wide chunked version and checks dependence distances `d = 1, 4, 8` at lane widths `W = 4` and `W = 8`.

```python
def scalar_alias(arr, n):
    out = arr[:]
    for i in range(n):
        out[i + 1] = out[i] * 2
    return out

def naive_vec_alias(arr, n, w=4):
    out = arr[:]
    for i in range(0, n, w):
        chunk = [out[j] * 2 for j in range(i, i + w)]
        for k, val in enumerate(chunk):
            out[i + 1 + k] = val
    return out

init = [1, 2, 3, 4, 5, 6, 7, 8, 9]
sc = scalar_alias(init, 8)
nv = naive_vec_alias(init, 8, w=4)
print("init:  ", init)
print("scalar:", sc)
print("naive4:", nv)
print("alias match?", sc == nv)

def scalar_dep(n, d):
    a = [0] * n
    for i in range(d, n):
        a[i] = a[i - d] + 1
    return a

def vec_dep(n, d, w):
    a = [0] * n
    i = d
    while i + w <= n:
        vals = [a[i + k - d] + 1 for k in range(w)]
        for k in range(w):
            a[i + k] = vals[k]
        i += w
    while i < n:
        a[i] = a[i - d] + 1
        i += 1
    return a

for d in (1, 4, 8):
    ref = scalar_dep(16, d)
    for w in (4, 8):
        got = vec_dep(16, d, w)
        print(f"d={d}, W={w}: match={got == ref}, rule_safe={d >= w}")
```

## Where this shows up in LLMs

Custom C++ kernels for activations (SiLU, GELU, ReLU), RMSNorm, RoPE, and residual additions rely heavily on auto-vectorisation. Annotating disjoint tensor pointers with `__restrict__`, avoiding unnecessary branches inside the hot loop, and checking compiler missed-vectorisation remarks keep those layers streaming at full SIMD width without writing assembly.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the aliased loop out[i] = a[i] * 2 where out = a + 1, what did naive 4-wide vectorisation produce on [1, 2, 3, 4, 5, 6, 7, 8, 9]?",
      "options": [
        "[1, 2, 4, 8, 16, 32, 64, 128, 256]",
        "[2, 4, 6, 8, 10, 12, 14, 16, 18]",
        "[1, 1, 1, 1, 1, 1, 1, 1, 1]",
        "[1, 2, 4, 6, 8, 16, 12, 14, 16]"
      ],
      "answer": 3,
      "explain": "Chunk 0 reads [1, 2, 3, 4] before writing [2, 4, 6, 8] to a[1..4], missing the sequential chain. Chunk 1 then reads the partly updated slice [8, 6, 7, 8] and writes [16, 12, 14, 16]."
    },
    {
      "q": "For a[i] = a[i - d] + 1 with lane width W = 8, which dependence distance d is safe to vectorise?",
      "options": ["d = 1", "d = 8", "d = 4", "d = 2"],
      "answer": 1,
      "explain": "Safety requires d >= W. Only d = 8 guarantees every lane in an 8-element vector reads values computed before the current vector chunk began."
    },
    {
      "q": "What promise does adding __restrict__ to two pointer arguments make to the compiler?",
      "options": [
        "Both pointers are aligned to 64-byte boundaries",
        "Both arrays have lengths divisible by 8",
        "The memory regions accessed through those pointers do not overlap",
        "The loop contains no floating-point numbers"
      ],
      "answer": 2,
      "explain": "__restrict__ is a non-aliasing promise. It lets the compiler skip runtime overlap checks and emit vector loads and stores safely, though violating the promise causes undefined behaviour."
    },
    {
      "q": "Why can a plain floating-point reduction sum += x[i] stop auto-vectorisation without extra flags?",
      "options": [
        "Vectorising into lane accumulators re-associates floating-point additions, which can alter rounding",
        "SIMD registers cannot hold floating-point numbers",
        "Addition cannot run inside a loop body",
        "Compilers never vectorise loops that read from memory"
      ],
      "answer": 0,
      "explain": "Strict floating-point rules forbid changing addition order because rounding is not associative. Flags such as -ffast-math or explicit reduction directives relax that rule."
    }
  ]
}
```
