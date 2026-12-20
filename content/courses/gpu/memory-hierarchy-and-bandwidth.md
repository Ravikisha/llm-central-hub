---
title: "Memory hierarchy and bandwidth"
summary: "GPU memory trades size for speed across registers, shared memory, L2 and HBM; arithmetic intensity shows whether kernels wait on bytes or math."
---

A GPU can multiply and add numbers far faster than it can fetch them from main memory. If a kernel reads a number from off-chip memory, uses it once, and throws it away, the arithmetic units sit idle most of the time. Fast GPU code avoids that bottleneck by moving data through a stack of smaller, faster memories and reusing every byte it loads.

Read the diagram from top to bottom. As you move down each layer, storage capacity grows while bandwidth drops and waiting time increases.

```mermaid
flowchart TB
  REG["Registers: private to one thread, fastest and smallest"] --> SMEM["Shared memory: on chip, shared by one block"]
  SMEM --> L2["L2 cache: on chip, shared by the whole GPU"]
  L2 --> HBM["HBM (global memory): off chip, largest and slowest"]
```

## Four layers of memory

A GPU keeps four main memory layers between the math units and the full model weights:

- **Registers** sit closest to each thread and hold its private variables. Access is immediate, so compilers try to keep loop counters and accumulators here.
- **Shared memory** is a small on-chip scratchpad shared by all threads in one block. Unlike a cache, the kernel chooses what to copy into it and when to synchronise.
- **L2 cache** is a larger on-chip memory shared across all streaming multiprocessors. Hardware manages it automatically, catching data that multiple blocks read around the same time.
- **HBM (high-bandwidth memory)** is the off-chip global memory that holds tensors, weights and activations. It has the largest capacity, but moving bytes from HBM is the slowest and most energy-hungry step.

Exact sizes and speeds vary by GPU generation. The ordering stays the same: registers are fastest and smallest, while HBM is largest and slowest.

## Bandwidth and arithmetic intensity

**Memory bandwidth** is the rate at which a layer delivers bytes, measured in bytes per second (often GB/s or TB/s). To know whether a kernel is starved for bytes or busy doing math, we compute its **arithmetic intensity**:

$$
I = \frac{\text{FLOPs}}{\text{Bytes transferred}}
$$

Here $I$ is the arithmetic intensity in floating-point operations per byte (FLOPs/byte), FLOPs is the total number of floating-point operations the kernel performs, and Bytes transferred is the minimum number of bytes moved between HBM and the chip.

For a matrix multiplication $C = A B$, where $A$ has shape $M \times K$, $B$ has shape $K \times N$, and $C$ has shape $M \times N$:

$$
\text{FLOPs} = 2 M K N, \qquad \text{Bytes} = b\,(MK + KN + MN)
$$

Here the factor of $2$ counts one multiply and one add for each inner-product term, and $b$ is the number of bytes per element (2 bytes for FP16 or BF16, 4 bytes for FP32). This byte count assumes ideal reuse, meaning each element of $A$, $B$ and $C$ crosses the HBM boundary exactly once.

## Staging a tile in shared memory

In CUDA, programmers move a block of data from HBM into shared memory explicitly so every thread in the block can reuse it. The snippet below is illustrative CUDA C and is not runnable here.

```text
// CUDA C, illustrative only. Not runnable here.
__global__ void stageTile(const float* input, float* out, int n) {
    __shared__ float tile[256];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        tile[threadIdx.x] = input[i];   // read once from HBM into shared memory
    }
    __syncthreads();                    // wait until the whole block finishes loading
    if (i < n) {
        out[i] = tile[threadIdx.x];     // reuse from on-chip memory
    }
}
```

## The worked example

Consider multiplying $A$ ($M \times K$) by $B$ ($K \times N$) with $K = 256$ and $N = 128$. Compare a batched case ($M = 128$) against a single-vector case ($M = 1$), and compare FP16 ($b = 2$) against FP32 ($b = 4$).

For **$M = 128$, $K = 256$, $N = 128$ in FP16 ($b = 2$)**:

- FLOPs: $2 \times 128 \times 256 \times 128 = 8{,}388{,}608$.
- Elements: $MK + KN + MN = 32{,}768 + 32{,}768 + 16{,}384 = 81{,}920$.
- Bytes: $2 \times 81{,}920 = 163{,}840$ bytes (160.0 KiB).
- Arithmetic intensity: $8{,}388{,}608 / 163{,}840 = 51.2$ FLOPs/byte.

Switching the same shape to **FP32 ($b = 4$)** keeps the FLOPs identical but doubles the bytes to $327{,}680$, so intensity halves to $25.6$ FLOPs/byte.

Now shrink the batch to **$M = 1$, $K = 256$, $N = 128$ in FP16 ($b = 2$)**:

- FLOPs: $2 \times 1 \times 256 \times 128 = 65{,}536$.
- Elements: $256 + 32{,}768 + 128 = 33{,}152$.
- Bytes: $2 \times 33{,}152 = 66{,}304$ bytes.
- Arithmetic intensity: $65{,}536 / 66{,}304 \approx 0.988$ FLOPs/byte.

| Case | Shape $(M, K, N)$ | Bytes/elem | FLOPs | Bytes | FLOPs/byte |
|---|---|---|---|---|---|
| Batched, FP16 | (128, 256, 128) | 2 | 8,388,608 | 163,840 | 51.2 |
| Batched, FP32 | (128, 256, 128) | 4 | 8,388,608 | 327,680 | 25.6 |
| Single vector, FP16 | (1, 256, 128) | 2 | 65,536 | 66,304 | 0.988 |

Notice why batching matters so much. Matrix $B$ has $32{,}768$ elements and must be read from HBM in both FP16 cases. With $M = 1$, each weight in $B$ is used for only one output row, giving less than 1 FLOP per byte. With $M = 128$, the same weights serve 128 rows, raising arithmetic intensity by a factor of $51.8$.

## Code

This Python block computes the FLOPs, ideal HBM bytes and arithmetic intensity for all three cases, and checks the byte count directly against NumPy arrays.

```python
import numpy as np

def matmul_intensity(M, K, N, dtype):
    A = np.zeros((M, K), dtype=dtype)
    B = np.zeros((K, N), dtype=dtype)
    C = np.zeros((M, N), dtype=dtype)
    flops = 2 * M * K * N
    total_bytes = A.nbytes + B.nbytes + C.nbytes
    intensity = flops / total_bytes
    return flops, total_bytes, intensity

cases = [
    ("Batched FP16", 128, 256, 128, np.float16),
    ("Batched FP32", 128, 256, 128, np.float32),
    ("Single FP16", 1, 256, 128, np.float16),
]

intensities = {}
for name, M, K, N, dt in cases:
    flops, nbytes, ai = matmul_intensity(M, K, N, dt)
    intensities[name] = ai
    print(f"{name}: FLOPs={flops}, bytes={nbytes}, intensity={round(ai, 3)}")

print("Batched FP16 / Single FP16 ratio:", round(intensities["Batched FP16"] / intensities["Single FP16"], 1))
```

Expected output:

```text
Batched FP16: FLOPs=8388608, bytes=163840, intensity=51.2
Batched FP32: FLOPs=8388608, bytes=327680, intensity=25.6
Single FP16: FLOPs=65536, bytes=66304, intensity=0.988
Batched FP16 / Single FP16 ratio: 51.8
```

## Where this shows up in LLMs

LLM inference splits into two very different phases. During **prefill**, the model processes all prompt tokens at once, so $M$ is large and linear layers look like the batched case: high arithmetic intensity, reusing weights from shared memory and registers. During single-request **decode**, the model generates one token at a time ($M = 1$), so it reads every weight from HBM for just one vector product, making decode strongly limited by HBM bandwidth. That is why batching requests and storing weights in fewer bytes speed up decoding.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which GPU memory layer is shared by all threads in one block and explicitly managed by the kernel?",
      "options": [
        "Registers",
        "HBM",
        "Shared memory",
        "L2 cache"
      ],
      "answer": 2,
      "explain": "Shared memory is the on-chip scratchpad shared by a block and filled by the kernel. Registers are private to one thread, L2 is hardware-managed across the chip, and HBM is off-chip global memory."
    },
    {
      "q": "In the worked example, how many FLOPs per byte does the batched FP16 matmul (128, 256, 128) achieve under ideal reuse?",
      "options": [
        "51.2 FLOPs/byte",
        "25.6 FLOPs/byte",
        "0.988 FLOPs/byte",
        "160.0 FLOPs/byte"
      ],
      "answer": 0,
      "explain": "8,388,608 FLOPs divided by 163,840 bytes equals 51.2 FLOPs/byte. 25.6 is the FP32 result, 0.988 is the single-vector FP16 result, and 160.0 is the total size in KiB."
    },
    {
      "q": "What happens to a matrix multiplication's ideal arithmetic intensity if you switch inputs and outputs from FP32 to FP16 while keeping M, K and N fixed?",
      "options": [
        "It halves",
        "It stays the same",
        "It drops by a factor of four",
        "It doubles"
      ],
      "answer": 3,
      "explain": "The FLOP count depends only on M, K and N, while FP16 uses 2 bytes per element instead of 4. Halving the bytes doubles FLOPs per byte."
    },
    {
      "q": "Why is single-request LLM decoding usually limited by HBM bandwidth rather than compute?",
      "options": [
        "Decoding skips matrix multiplication entirely",
        "With one token at a time (M = 1), weights are loaded from HBM and used for very few FLOPs per byte",
        "HBM is faster than shared memory for small vectors",
        "Registers cannot store FP16 values"
      ],
      "answer": 1,
      "explain": "Generating one token behaves like a matrix-vector product with low arithmetic intensity. Most time goes to streaming model weights out of HBM."
    }
  ]
}
```
