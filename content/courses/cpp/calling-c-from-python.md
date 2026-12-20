---
title: "Calling C and C++ from Python"
summary: "Python stays fast for AI by passing raw buffer pointers and lengths to C or C++ through ctypes or pybind11 without copying."
---

Python is pleasant for wiring up models and experiments, yet a Python `for` loop over millions of floats is far too slow for inference. The standard pattern keeps orchestration in Python and runs tight numerical loops in C or C++. The trick that keeps the handoff fast is **zero-copy** sharing: Python sends the memory address and shape of a buffer instead of copying every number.

Read the sequence diagram top to bottom. Python owns the array buffer, hands only a pointer and length across the boundary, and immediately sees the updated floats when the C++ kernel returns.

```mermaid
sequenceDiagram
    participant Py as "Python (NumPy array)"
    participant BP as "Buffer protocol (ptr, shape, strides)"
    participant Cpp as "C/C++ kernel (scale_inplace)"
    Py->>BP: Expose contiguous float32 memory
    BP->>Cpp: Pass (float* data, size_t n, float alpha)
    Cpp->>Cpp: Loop i = 0..n-1, multiply data[i] *= alpha
    Cpp-->>Py: Return immediately (same buffer address)
```

## Two common bridges: ctypes and pybind11

Python offers several ways to invoke native code. Two cover most day-to-day AI systems work:

- **`ctypes`** ships inside the Python standard library. It loads a compiled shared library that exposes a plain C interface (`extern "C"`), letting you declare argument and return types from Python. It needs no binding compiler step, though you manually verify pointer types, array bounds, and lifetimes.
- **`pybind11`** is a header-only C++ library used to compile a native Python extension module. It understands C++ classes, templates, exceptions, and NumPy arrays directly, and validates shapes and dtypes at the boundary so invalid calls raise Python exceptions instead of crashing the process.

Choose `ctypes` when you already have a small C library and want zero build tooling for the wrapper. Choose `pybind11` when your kernel exposes C++ types, needs strict dtype and dimension checks, or will be called heavily from user-facing library code.

## The buffer protocol

Both bridges rely on the idea behind Python's **buffer protocol**. A NumPy array or `memoryview` describes its underlying raw memory block using a compact header:

- the starting byte address (pointer),
- the byte size of one element (`itemsize`),
- the `shape` tuple (elements per axis),
- the `strides` tuple (bytes to step per axis),
- a flag confirming whether the memory is C-contiguous.

Passing that descriptor crosses the language boundary in constant time. On a 64-bit machine, a raw pointer (8 bytes) plus an integer length (8 bytes) is just 16 bytes, even when the tensor itself holds millions of floats. Always check that the array is C-contiguous and has the expected dtype before passing its pointer to a kernel that expects packed elements; if a slice is strided, NumPy's `np.ascontiguousarray` creates a packed copy safely at the boundary.

For element $i$ of a contiguous 1D array starting at byte address $\text{base}$ with element size $b$ bytes, its memory address is:

$$
\text{addr}(i) = \text{base} + i \cdot b
$$

Here $\text{base}$ is the starting byte address of the buffer, $i$ is the zero-based element index, and $b$ is the element byte size (`4` for `float32`).

## The worked example

Here is a minimal C-callable kernel written in C++. The `extern "C"` linkage disables C++ name mangling so a loader such as `ctypes` can find the exact symbol name `scale_inplace`:

```cpp
// Not runnable here: C ABI kernel callable via ctypes or pybind11.
#include <cstddef>

extern "C" void scale_inplace(float* data, std::size_t n, float alpha) {
  for (std::size_t i = 0; i < n; ++i) {
    data[i] *= alpha;
  }
}
```

Take a contiguous 4-element `float32` array `x = [1.5, 2.0, -3.5, 4.0]`. With $n = 4$ and $b = 4$ bytes per `float32`, the total buffer occupies $4 \times 4 = 16$ bytes. Suppose the buffer starts at an illustrative base address `0x1000`:

| Index $i$ | Byte offset ($i \cdot 4$) | Illustrative address | Before | After (`alpha = 2.0`) |
|---|---|---|---|---|
| 0 | 0 | `0x1000` | `1.5` | `3.0` |
| 1 | 4 | `0x1004` | `2.0` | `4.0` |
| 2 | 8 | `0x1008` | `-3.5` | `-7.0` |
| 3 | 12 | `0x100C` | `4.0` | `8.0` |

When the kernel finishes, the array contents are `[3.0, 4.0, -7.0, 8.0]`, and the buffer's starting address is unchanged because no memory was copied or reallocated. Notice also who keeps the memory alive: the Python NumPy array owns the buffer, so the C++ function must not `free` it or keep the raw pointer after the call returns.

## Try it in Python with ctypes

Because this browser environment has no C++ compiler, we cannot compile a shared library here. Instead, the script inspects the NumPy array via `memoryview` (the buffer protocol), obtains a real `ctypes` `float*` pointer to the array's address, scales the elements in place through that pointer, and verifies the address never changed.

```python
import ctypes
import numpy as np

x = np.array([1.5, 2.0, -3.5, 4.0], dtype=np.float32)
mv = memoryview(x)
print("buffer protocol:", "shape=", mv.shape, "strides=", mv.strides,
      "itemsize=", mv.itemsize, "nbytes=", mv.nbytes, "format=", mv.format,
      "c_contiguous=", mv.c_contiguous)

# Pointer and length metadata
addr_before = x.ctypes.data
length = x.shape[0]
c_float_bytes = ctypes.sizeof(ctypes.c_float)
print("c_float bytes:", c_float_bytes, "length:", length, "offsets:", [i * c_float_bytes for i in range(length)])

# Cast the NumPy buffer address to a ctypes POINTER(c_float) and mutate in place
ptr = x.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
alpha = 2.0
before = [ptr[i] for i in range(length)]
for i in range(length):
    ptr[i] = ptr[i] * alpha

print("before:", before)
print("after:", x.tolist())
print("same buffer address:", x.ctypes.data == addr_before)
```

Expected output: `shape= (4,)`, `strides= (4,)`, `itemsize= 4`, `nbytes= 16`, `format= f`, `c_contiguous= True`, `c_float bytes: 4 length: 4 offsets: [0, 4, 8, 12]`, `before: [1.5, 2.0, -3.5, 4.0]`, `after: [3.0, 4.0, -7.0, 8.0]`, and `same buffer address: True`.

## Where this shows up in LLMs

Every major deep-learning framework is a thin Python control layer sitting on top of compiled C++, CUDA, or Metal kernels. When Python calls a linear layer, RMSNorm, or a tokenizer, it passes buffer pointers, shapes, and strides instead of converting tensors into Python objects. Bugs at that boundary usually come from two mistakes: passing a non-contiguous slice to a kernel that assumes stride 1, or letting Python garbage-collect a buffer while native code still holds a raw pointer to it.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why does x.ctypes.data stay the same before and after scaling through the ctypes pointer?",
      "options": [
        "NumPy copies the result back into a fixed global address",
        "The pointer writes directly into the existing buffer in place with zero copying",
        "ctypes creates a read-only shadow buffer automatically",
        "float32 arrays are immutable in Python"
      ],
      "answer": 1,
      "explain": "ctypes accesses the raw memory owned by the NumPy array. Modifying ptr[i] updates the exact same bytes that x references."
    },
    {
      "q": "Which four values describe a 1D contiguous buffer in the buffer protocol?",
      "options": [
        "Data pointer, element size, shape and strides",
        "Variable name, line number, module path and hash",
        "Min value, max value, mean and variance",
        "Compiler flag, optimization level, OS version and CPU count"
      ],
      "answer": 0,
      "explain": "Those fields tell C or C++ code where the bytes start, how wide each element is, how many elements exist, and how far to step between elements."
    },
    {
      "q": "Why does the C++ kernel signature use extern \"C\" when called via ctypes?",
      "options": [
        "It makes floating-point multiplication run twice as fast",
        "It disables garbage collection inside Python",
        "It forces the compiler to use 64-bit doubles instead of floats",
        "It disables C++ name mangling so ctypes can locate the symbol name"
      ],
      "answer": 3,
      "explain": "C++ encodes parameter types into symbol names to support overloading. extern \"C\" keeps the plain C symbol name that ctypes expects."
    }
  ]
}
```
