---
title: "CUDA threads, blocks and memory"
summary: "CUDA organises threads into grids and blocks, maps each thread to a data element, and gets speed from coalesced memory access and shared memory."
---

A GPU does not run your program once. It runs one small function, called a **kernel**, on many thousands of threads at the same time. Someone has to decide which thread handles which element of the data. In CUDA, NVIDIA's platform for programming its GPUs, that decision is written as arithmetic on three built-in numbers, and the way threads are arranged decides how fast the memory traffic runs.

The diagram shows how one kernel launch is split up. Read it top to bottom, then keep the arrow to the index formula in mind.

```mermaid
flowchart TB
  G["Grid: one kernel launch"] --> B0["Block 0"]
  G --> B1["Block 1"]
  G --> B2["Block 2"]
  G --> B3["Block 3"]
  B3 --> T["Threads 0 to 255 inside block 3"]
  T --> I["i = blockIdx.x * blockDim.x + threadIdx.x"]
```

## Grids, blocks and threads

A **thread** is one execution of the kernel. Each thread has an index within its block, called `threadIdx.x`. A **block** is a group of threads that run on the same streaming multiprocessor. Threads in one block can share fast on-chip memory and wait for each other at a barrier. The block size is set by the programmer, up to a limit that the hardware imposes. A common limit is 1,024 threads per block, but the exact limit depends on the device.

A **grid** is every block launched by one kernel call. Blocks are independent. The hardware may run them in any order, on any number of SMs, so a block must never depend on another block having finished. Inside the kernel, the built-in variables tell each thread where it sits:

- `threadIdx.x` is the thread's index within its block.
- `blockIdx.x` is the block's index within the grid.
- `blockDim.x` is the number of threads in each block.
- `gridDim.x` is the number of blocks in the grid.

The `.x` part selects one dimension. CUDA also has `.y` and `.z` for two- and three-dimensional layouts, but a flat array only needs `.x`.

## Computing a global index

To give each thread one array element, the kernel computes a **global index**:

$$i = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x}$$

Here $i$ is the position in the array. The block index times the block size gives the offset of the block's first element. Adding the thread's index within the block picks out one element inside it.

The number of blocks needed for $N$ elements is the ceiling of $N$ divided by the block size. The launch often covers more threads than there are elements, so each thread checks that $i$ is less than $N$ before it touches memory. That check is called a **guard**.

## A vector-add kernel

Vector add computes $c_i = a_i + b_i$ for every $i$. The kernel below is CUDA C. It is shown for reading only, and it is not runnable on this site.

```cpp
// CUDA C, illustrative only. Not runnable on this site.
__global__ void vecAdd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {                 // guard: the last block may have spare threads
        c[i] = a[i] + b[i];
    }
}

// Host side: launch enough blocks to cover n elements.
// int threads = 256;
// int blocks = (n + threads - 1) / threads;
// vecAdd<<<blocks, threads>>>(a, b, c, n);
```

## The worked example: N = 1000 with block size 256

Take $N = 1{,}000$ elements and a block size of 256 threads.

- **Blocks needed.** The ceiling of $1{,}000 / 256 = 3.9$ is 4 blocks.
- **Threads launched.** $4 \times 256 = 1{,}024$ threads.
- **Index of the last thread launched.** Block 3 starts at $3 \times 256 = 768$, so its last thread has index $768 + 255 = 1{,}023$.
- **Last valid element.** Element 999 sits in block 3 at thread $999 - 768 = 231$.
- **Guard.** Threads with $i$ from 1,000 to 1,023 fail the check $i < 1{,}000$. That is 24 threads that do nothing.

## Coalesced and strided access

Global memory is read in aligned chunks. This lesson uses an illustrative rule: the hardware fetches each aligned 128-byte segment that a warp touches, once per segment. Suppose the 32 threads of a warp each read one 4-byte float.

- **Stride 1.** Thread $t$ reads element $t$. The 32 addresses cover 128 contiguous bytes, which is one segment. This is a **coalesced** access, and every fetched byte is used.
- **Stride 32.** Thread $t$ reads element $32t$. Each address lands 128 bytes after the last, so every thread touches a different segment. That is 32 segments, and only 4 bytes of each 128-byte chunk are used.

The same 32 floats cost one fetch in the first case and 32 in the second. The layout of the data in memory, and the order in which threads read it, decide which of those cases you get.

## Shared memory staging

Some kernels read the same data many times. A common pattern is tiling. The threads of a block cooperate to copy a tile of the input from global memory into **shared memory**. Each thread loads one element, so those loads are coalesced. The block then waits at a barrier, so every element of the tile is in place. After that, each thread reads the tile from fast shared memory as often as it needs. Global memory is touched once per element instead of once per use. Matrix multiplication is the standard example, and it is the subject of a later lesson in this course.

## The Python check

The block below reproduces the index mapping and the coalescing count. It uses the same illustrative rule as above.

```python
import math

N = 1000
BLOCK = 256
blocks = math.ceil(N / BLOCK)
print("blocks needed:", blocks)
print("threads launched:", blocks * BLOCK)
last_global = (blocks - 1) * BLOCK + (BLOCK - 1)
print("index of last thread launched:", last_global)
last_valid = N - 1
b = last_valid // BLOCK
t = last_valid % BLOCK
print("last valid element", last_valid, "is in block", b, "thread", t)
idle = blocks * BLOCK - N
print("threads that fail the guard i < N:", idle)

# Coalescing: 32 threads of one warp read 4-byte floats.
# Illustrative rule: one transaction per 128-byte aligned segment touched.
SEG = 128
ELEM = 4
def segments(stride, base=0, threads=32):
    addrs = [base + ELEM * stride * t for t in range(threads)]
    return len({a // SEG for a in addrs})

print("stride 1 segments:", segments(1))
print("stride 32 segments:", segments(32))
print("stride 1 bytes per segment used:", round(32 * ELEM / (segments(1) * SEG) * 100, 1), "percent")
print("stride 32 bytes per segment used:", round(32 * ELEM / (segments(32) * SEG) * 100, 1), "percent")
```

Expected output:

```text
blocks needed: 4
threads launched: 1024
index of last thread launched: 1023
last valid element 999 is in block 3 thread 231
threads that fail the guard i < N: 24
stride 1 segments: 1
stride 32 segments: 32
stride 1 bytes per segment used: 100.0 percent
stride 32 bytes per segment used: 3.1 percent
```

The first two lines of the worked example match the code: four blocks, and 1,024 threads launched. The last two lines show the cost of striding. Stride 1 uses every byte it fetches, while stride 32 uses about 3 percent.

## Where this shows up in LLMs

Tensors in a model are stored in a flat layout, and the fastest kernels read them so that neighbouring threads touch neighbouring addresses. Attention and matrix-multiply kernels stage tiles in shared memory for the same reason described above. When a framework reshapes or transposes a tensor before a kernel runs, it is often changing which accesses are coalesced.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A kernel is launched with blockDim.x = 128. A thread has blockIdx.x = 5 and threadIdx.x = 40. What is its global index?",
      "options": [
        "45",
        "680",
        "640",
        "165"
      ],
      "answer": 1,
      "explain": "The global index is blockIdx.x times blockDim.x plus threadIdx.x: 5 times 128 is 640, plus 40 gives 680. The 640 answer leaves out the thread's own offset."
    },
    {
      "q": "For N = 1,000 and block size 256, how many threads fail the guard i < N?",
      "options": [
        "0, because the launch covers exactly N threads",
        "256, a whole block",
        "232, the threads after element 768",
        "24, the threads with indices 1,000 to 1,023"
      ],
      "answer": 3,
      "explain": "Four blocks launch 1,024 threads, so indices 1,000 to 1,023 are idle. The 256 answer assumes the whole last block is idle, which it is not."
    },
    {
      "q": "Thirty-two threads of a warp read 4-byte floats with stride 1. Under the lesson's rule, how many 128-byte segments are touched?",
      "options": [
        "32",
        "4",
        "1",
        "128"
      ],
      "answer": 2,
      "explain": "Stride 1 reads 128 contiguous bytes, which fit in one aligned segment. Stride 32 is the case that touches 32 segments."
    },
    {
      "q": "Why does a tiled kernel copy data into shared memory and then wait at a barrier?",
      "options": [
        "So every thread can see the complete tile before any thread reads from it",
        "Shared memory is slower than global memory, so the copy speeds up reads",
        "Barriers reset the block index so the kernel can run again",
        "Global memory cannot be read by threads in a block"
      ],
      "answer": 0,
      "explain": "Threads load different parts of the tile, so a thread must wait until the whole tile is in place. The answer about shared memory being slower is backwards: it is faster, and the copy pays off because of that."
    }
  ]
}
```
