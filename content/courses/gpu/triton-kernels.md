---
title: "Writing kernels in Triton"
summary: "Triton lets you write GPU kernels in Python by describing blocks of work, with the compiler handling threads, memory layout and tuning."
---

A fast GPU kernel in CUDA C++ asks you to think about every thread: which element it owns, how threads share memory, and when they must wait for each other. Triton is a Python-embedded language that moves that bookkeeping to the level of blocks. You write what one block of work does, and Triton compiles it to GPU code.

The picture below shows the core idea. A launch creates a grid of programs, and each program handles its own block of data. The mask at the end is covered later.

```mermaid
flowchart TB
  G["Grid: 5 programs launched"] --> P0["Program 0: offsets 0 to 1023"]
  G --> P1["Program 1: offsets 1024 to 2047"]
  G --> P4["Program 4: offsets 4096 to 5119, mask keeps 4096 to 4999"]
```

## A Python-embedded language

Triton kernels are ordinary Python functions with a decorator, `@triton.jit`. The decorator tells Triton to compile the function rather than run it in the interpreter. The body uses a small set of operations from `triton.language`, such as loads, stores, arithmetic and `tl.dot` for matrix products. Compilation happens the first time the kernel runs, for the shapes and types it sees.

The language is deliberately narrow. It works on blocks of values, not single numbers, and it leaves choices such as thread assignment and shared-memory layout to the compiler. You trade some control for much shorter code.

## Programs instead of threads

In CUDA the unit you write is the thread. In Triton it is the **program**, one instance of your kernel working on one block of data. A launch takes a **grid** of programs. Inside a kernel, `tl.program_id(axis=0)` returns the index of the current program along that axis, so each program can compute which data is its own.

A program handles a block of `BLOCK_SIZE` elements at once. `BLOCK_SIZE` is a compile-time constant, so the compiler can plan the vector operations for it.

## Pointers, offsets and masks

A kernel receives pointers to tensors in GPU memory. To read a block, a program builds a vector of offsets, one per element it owns, and adds them to the base pointer. Because the last block of a tensor may run past the end, each load also takes a **mask**: a vector of True and False values. Lanes where the mask is False are not read or written, and they are filled with a default value if you ask for one.

Triton also has block pointers, created with `tl.make_block_ptr`. They describe a two-dimensional tile of a tensor by its shape, strides and offset, and they can do boundary checks for you. Matrix kernels often use them because the tile arithmetic reads more clearly.

## Autotuning

The best `BLOCK_SIZE` or tile shape depends on the GPU and the input size. Triton's `@triton.autotune` decorator takes a list of configurations and a key, such as the input length. For each new key value, Triton runs each configuration, times it, and keeps the fastest one for later calls. This turns tuning into a search you run once, instead of constants you guess.

## From the tiled matmul to a Triton kernel

The idea in the previous lesson maps straight onto Triton. Each program computes one output tile of $C$, which is a `BLOCK_M` by `BLOCK_N` block. It keeps an accumulator for that tile, loops over the shared dimension in steps of `BLOCK_K`, and at each step loads a tile of $A$ and a tile of $B$. It multiplies them with `tl.dot` and adds the product to the accumulator. At the end it stores the accumulator once. The loads are the copies into fast memory, and the accumulator is the reuse. Triton's compiler decides where the tiles live on the chip.

## The worked example: grid size for vector add

Take a vector add, $z_i = x_i + y_i$, over $n = 5000$ elements with `BLOCK_SIZE = 1024`. The grid needs enough programs to cover every element:

$$\text{programs} = \left\lceil \frac{n}{\text{BLOCK\_SIZE}} \right\rceil = \left\lceil \frac{5000}{1024} \right\rceil = \lceil 4.88 \rceil = 5$$

Here $\lceil \cdot \rceil$ rounds up. Five programs launch 5,120 lanes in total, so 120 lanes are past the end of the data. Program 4 starts at offset 4096. It owns offsets 4096 to 5119, but only 4096 to 4999 are real, which is 904 elements. Its mask keeps 904 lanes and turns off the other 120. Every other program is full.

## Code

This kernel needs an NVIDIA GPU (or another accelerator Triton supports) with Triton installed. It cannot run on this page, so it is shown as text. The Python block after it reproduces the grid and mask arithmetic, which runs anywhere.

```text
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)

# launch: grid = (triton.cdiv(n, BLOCK_SIZE),)
```

The block below checks the same numbers with plain Python:

```python
import math

n = 5000
BLOCK_SIZE = 1024

num_programs = math.ceil(n / BLOCK_SIZE)     # same value as triton.cdiv
print("programs:", num_programs)
print("lanes launched:", num_programs * BLOCK_SIZE)

counts = []
for pid in range(num_programs):
    start = pid * BLOCK_SIZE
    valid = sum(1 for o in range(start, start + BLOCK_SIZE) if o < n)  # the mask: offset < n
    counts.append(valid)
    print(f"program {pid}: start {start}, valid {valid}, masked {BLOCK_SIZE - valid}")

print("valid per program:", counts)
print("total masked lanes:", num_programs * BLOCK_SIZE - n)
print("elements covered:", sum(counts))
```

Expected output: 5 programs and 5120 lanes launched. Programs 0 to 3 each have 1024 valid lanes and 0 masked. Program 4 starts at 4096, has 904 valid lanes and 120 masked. The total masked count is 120, and the elements covered sum to 5000, which is exactly `n`.

## Where this shows up in LLMs

Writing a new kernel in Triton is a common way to add a fused operation to a model, such as an attention variant, a normalisation layer or a quantised matrix multiply. Several open-source inference engines include Triton kernels for these steps. The skill is the one from the worked example: choose a block size, cover the data with a grid, and mask the edges.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What does tl.program_id return inside a Triton kernel?",
      "options": [
        "The number of threads in the current block",
        "The address of the input tensor in GPU memory",
        "The size of the BLOCK_SIZE constant",
        "The index of the current program within the grid"
      ],
      "answer": 3,
      "explain": "A program is one instance of the kernel, and program_id tells it which block of data is its own. The thread count is hidden by the compiler, and BLOCK_SIZE is a separate constant."
    },
    {
      "q": "For n = 5000 and BLOCK_SIZE = 1024, how many programs does the vector add launch?",
      "options": [
        "4",
        "5",
        "6",
        "1"
      ],
      "answer": 1,
      "explain": "Five is ceil(5000 / 1024), since four programs cover only 4096 elements. Four is the tempting answer, but it leaves 904 elements unprocessed."
    },
    {
      "q": "How many lanes does the last program mask off in the vector add example?",
      "options": [
        "120",
        "904",
        "24",
        "0"
      ],
      "answer": 0,
      "explain": "Program 4 covers offsets 4096 to 5119, which is 1024 lanes. Only 4096 to 4999 are real, so 904 lanes are valid and 120 are masked off. The 904 answer is the valid count, not the masked count."
    },
    {
      "q": "What is the purpose of @triton.autotune?",
      "options": [
        "To compile the kernel to a CPU binary",
        "To remove the need for masks",
        "To time several configurations and keep the fastest for a given input key",
        "To let threads share memory automatically"
      ],
      "answer": 2,
      "explain": "Autotuning runs each candidate configuration, such as different block sizes, and caches the fastest for each key. It does not compile for a CPU, and it does not remove masks or manage thread memory."
    }
  ]
}
```
