---
title: "Templates and zero-cost abstractions"
summary: "C++ templates compile one generic kernel into separate tight loops per dtype, trading compile time and binary size for zero inner-loop dispatch."
---

An AI runtime rarely supports only one number format. Training runs often use 32-bit floats or half-precision floats, scientific checks may use 64-bit doubles, and quantized inference uses 8-bit integers. Writing a separate copy of every kernel for each type is error-prone, while checking a type tag on every element inside a loop slows the CPU down.

Read the diagram from the top. One generic template is stamped out by the compiler into three separate machine-code loops, one for each pair of input type and accumulator type. No type tag survives into the running loop.

```mermaid
flowchart TB
    T["Template source: dot(T, Acc)"] --> C["C++ compiler: instantiation"]
    C --> F["float input, float sum (4 B)"]
    C --> D["double input, double sum (8 B)"]
    C --> I["int8 input, int32 sum (1 B)"]
    F --> M1["Direct float multiply-add"]
    D --> M2["Direct double multiply-add"]
    I --> M3["Direct integer multiply-add"]
```

## Zero-cost abstraction in words

C++ calls templates a **zero-cost abstraction** because you do not pay a runtime tax for writing generic code. The compiler performs **monomorphisation**: for every combination of type arguments your program uses, it generates a specialized function containing only the instructions for those exact types.

Compare that with runtime dispatch:

- **Runtime dispatch** keeps one function that receives a type tag (or a virtual pointer) and chooses the arithmetic instruction while the program runs. Inside a hot inner loop, a branch or indirect call per element blocks compiler optimizations and prevents SIMD vectorization.
- **Compile-time templates** move that choice to build time. Calling `dot<float, float>` jumps straight into a loop of raw float multiply-adds, identical to code written by hand for `float` alone.

The abstraction is free at runtime, though it is not free everywhere. Each extra instantiation takes time to compile and adds another copy of the machine code to the compiled binary, which can enlarge instruction-cache pressure if you instantiate dozens of unnecessary variants. Compiler error messages for templates can also be verbose when a caller passes an unsupported type, so modern C++ code pairs templates with `static_assert` checks or concepts to fail clearly on invalid combinations.

In practice, teams instantiate only the exact dtype pairs a model needs. For example, a runtime might expose `float` weights with `float` accumulation, half-precision weights with `float` accumulation, and 8-bit integer weights with `int32_t` accumulation. That keeps the binary small while preserving straight-line loops for every hot path.

## The dot product formula

For two vectors $\mathbf{a}$ and $\mathbf{b}$ of length $n$, the typed dot product sums products converted to an accumulator type $\text{Acc}$:

$$
\text{dot}(\mathbf{a}, \mathbf{b}) = \sum_{i=0}^{n-1} \operatorname{Acc}(a_i) \cdot \operatorname{Acc}(b_i)
$$

Here $a_i$ and $b_i$ are elements of input type $T$, $n$ is the vector length, and $\operatorname{Acc}(\cdot)$ widens each value into the accumulator type before multiplying and adding. Separating $T$ from $\text{Acc}$ prevents overflow when $T$ is narrow, such as 8-bit integers.

## The worked example

Here is a short C++ function template parameterized on input type `T` and accumulator type `Acc`:

```cpp
// Not runnable here: dtype-generic dot product template.
#include <cstddef>
#include <cstdint>

template <typename T, typename Acc>
Acc dot(const T* a, const T* b, std::size_t n) {
  Acc sum = static_cast<Acc>(0);
  for (std::size_t i = 0; i < n; ++i) {
    sum += static_cast<Acc>(a[i]) * static_cast<Acc>(b[i]);
  }
  return sum;
}
```

Take two tiny 4-element vectors: $\mathbf{a} = [1, -2, 3, 4]$ and $\mathbf{b} = [2, 5, -1, 3]$. The term-by-term products are $2$, $-10$, $-3$ and $12$. Their sum is $2 - 10 - 3 + 12 = 1$. Every instantiation (`float`, `double`, and `int8_t` with `int32_t` accumulator) returns `1`.

Now scale the same idea to an illustrative vector of $n = 1{,}024$ elements where every element of $\mathbf{a}$ and $\mathbf{b}$ equals `10`:

| Input type $T$ | Bytes per element | Bytes for $n = 1{,}024$ | Safe accumulator $\text{Acc}$ |
|---|---|---|---|
| `double` | 8 B | 8,192 B | `double` |
| `float` | 4 B | 4,096 B | `float` |
| `int8_t` | 1 B | 1,024 B | `int32_t` |

Using `int8_t` shrinks the stored vector by 4x compared to `float` and 8x compared to `double`. However, each product is $10 \times 10 = 100$, so the sum across $1{,}024$ elements is $102{,}400$. That number exceeds the maximum of `int8_t` (127) and even `int16_t` (32,767), while fitting comfortably inside `int32_t` (max 2,147,483,647).

## Try it in Python

NumPy selects specialized C loops using each array's `dtype` at call time, mirroring the three instantiated C++ kernels. The script reproduces the 4-element dot product, the 1,024-element byte counts, and the integer range check.

```python
import numpy as np

a_vals = [1, -2, 3, 4]
b_vals = [2, 5, -1, 3]

for dtype, acc in [
    (np.float32, np.float32),
    (np.float64, np.float64),
    (np.int8, np.int32),
]:
    a = np.array(a_vals, dtype=dtype)
    b = np.array(b_vals, dtype=dtype)
    total = np.sum(a.astype(acc) * b.astype(acc), dtype=acc)
    print(f"T={dtype.__name__:<7} Acc={acc.__name__:<7} dot={total}")

n = 1024
print("--- n = 1024 storage ---")
for dtype in (np.float64, np.float32, np.int8):
    item = np.dtype(dtype).itemsize
    print(f"{dtype.__name__:<7}: {item} B/elem, {n * item} B total")

a_q = np.full(n, 10, dtype=np.int8)
b_q = np.full(n, 10, dtype=np.int8)
exact = int(np.sum(a_q.astype(np.int32) * b_q.astype(np.int32), dtype=np.int32))
print(f"int8 dot of 10s (length {n}): exact={exact}")
for acc in (np.int8, np.int16, np.int32):
    limit = np.iinfo(acc).max
    print(f"  fits in {acc.__name__:<5} (max {limit}): {exact <= limit}")
```

Expected output: all three typed 4-element dot products print `1`, the 1,024-element sizes print `8192 B`, `4096 B` and `1024 B`, the exact sum of the 1,024 `10 * 10` products prints `102400`, and only `int32` reports `True` for fitting the result.

## Where this shows up in LLMs

Production inference engines implement attention, layer normalization, and matrix multiplication as templates over numeric types such as FP32, FP16, BF16, and quantized integers. Separating input type `T` from accumulator type `Acc` lets models store huge weight matrices in compact formats while accumulating dot products in wider precision to avoid overflow and rounding collapse.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the dot product of 1,024 int8_t pairs equal to (10, 10), why must Acc be int32_t instead of int16_t?",
      "options": [
        "int16_t cannot represent negative numbers",
        "The exact sum is 102,400, which exceeds the int16_t maximum of 32,767",
        "int16_t uses more bytes than int32_t",
        "C++ templates do not allow int16_t as a type parameter"
      ],
      "answer": 1,
      "explain": "1,024 times 100 equals 102,400, which overflows both int8_t (max 127) and int16_t (max 32,767). int32_t holds up to 2,147,483,647."
    },
    {
      "q": "What does 'zero-cost abstraction' mean for C++ function templates?",
      "options": [
        "Templates reduce compile time to zero seconds",
        "Templates eliminate all memory usage for tensors",
        "The compiled code has no extra runtime dispatch cost compared to hand-specialized loops",
        "Templates prevent every possible runtime overflow"
      ],
      "answer": 2,
      "explain": "Monomorphisation resolves the type at compile time, emitting a direct loop per type. You still pay compile time and binary size, and you still must choose a safe accumulator type."
    },
    {
      "q": "What is the main downside of instantiating a large template for many type combinations?",
      "options": [
        "Longer compile times and larger compiled binaries",
        "Every call requires a runtime switch statement",
        "Heap memory leaks on every function return",
        "Arrays can no longer be stored contiguously"
      ],
      "answer": 0,
      "explain": "Each distinct instantiation generates its own copy of the machine code. Too many variants slow down builds and increase binary size."
    }
  ]
}
```
