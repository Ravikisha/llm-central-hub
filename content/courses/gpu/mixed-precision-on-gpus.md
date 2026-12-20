---
title: "Mixed precision on GPUs"
summary: "FP16 trades range for speed and can overflow, BF16 keeps FP32's range with fewer mantissa bits, and loss scaling protects small FP16 gradients."
---

Training and running large models in 32-bit floating point (FP32) uses twice the memory bandwidth and storage of 16-bit formats. Switching to 16-bit numbers lets a GPU move twice as many values per byte and run faster matrix math. The catch is that 16 bits cannot hold both the range and the precision of FP32, so you have to choose which one to give up.

Read the diagram from top to bottom. All three formats store a sign bit, exponent bits (which set the range) and mantissa bits (which set the precision).

```mermaid
flowchart TB
  F32["FP32 (32 bits): 1 sign | 8 exponent | 23 mantissa"] --> R32["Wide range, about 7 decimal digits"]
  B16["BF16 (16 bits): 1 sign | 8 exponent | 7 mantissa"] --> RB["Same exponent as FP32, about 2 to 3 digits"]
  F16["FP16 (16 bits): 1 sign | 5 exponent | 10 mantissa"] --> R16["Max 65,504, about 3 to 4 digits"]
```

## Range versus precision

A floating-point number writes a value in binary scientific notation:

$$
x = (-1)^s \times m \times 2^{e - \text{bias}}
$$

Here $s$ is the sign bit (0 for positive, 1 for negative), $e$ is the stored exponent, $\text{bias}$ shifts $e$ so both tiny and huge exponents can be represented, and $m$ is the significand built from the mantissa bits (for normal numbers, $1$ plus the stored fraction).

| Format | Sign | Exponent | Mantissa | Largest finite value | Smallest positive normal | Precision |
|---|---|---|---|---|---|---|
| FP32 | 1 | 8 | 23 | $\approx 3.40 \times 10^{38}$ | $\approx 1.18 \times 10^{-38}$ | $\approx 7$ digits |
| FP16 | 1 | 5 | 10 | $65{,}504$ | $\approx 6.10 \times 10^{-5}$ | $\approx 3$ to $4$ digits |
| BF16 | 1 | 8 | 7 | $\approx 3.39 \times 10^{38}$ | $\approx 1.18 \times 10^{-38}$ | $\approx 2$ to $3$ digits |

The trade-off is stark:

- **FP16** spends 10 bits on the mantissa, giving finer steps between nearby numbers, but only 5 bits on the exponent. Anything larger than $65{,}504$ overflows to infinity, and very small gradients underflow to zero.
- **BF16** (brain floating point) keeps the exact 8-bit exponent of FP32, so it practically never overflows or underflows relative to FP32. It pays for that range with only 7 mantissa bits, so rounding steps are eight times coarser than FP16.

## Mixed precision and loss scaling

Because 16-bit rounding errors add up during weight updates, training usually mixes precisions (Micikevicius et al., "Mixed Precision Training", 2018). Matrix multiplications run in FP16 or BF16 for speed, while master weights and optimizer states stay in FP32 so small updates do not vanish.

When training uses FP16, small gradients can fall below the smallest positive subnormal FP16 value ($2^{-24} \approx 5.96 \times 10^{-8}$) and round to zero. **Loss scaling** fixes this by multiplying the loss by a large factor $S$ before backpropagation. Every gradient scales up by $S$ into FP16's safe normal range, and is divided back down by $S$ in FP32 before the weight update. If any scaled gradient overflows to `inf` or `NaN`, the step is skipped and $S$ is reduced.

```text
// Illustrative pseudocode, not runnable here.
loss_fp32 = compute_loss(model_fp16(x), target)
scaled_loss = loss_fp32 * S             // push small gradients into FP16 range
backward_fp16(scaled_loss)              // compute gradients in FP16
grads_fp32 = to_fp32(grads_fp16) / S    // unscale in FP32
if all_finite(grads_fp32):
    update_master_weights_fp32(grads_fp32)
```

BF16 avoids most overflow and underflow problems because it shares FP32's exponent, so BF16 training typically does not need loss scaling.

## The worked example

We check three behaviours using exact binary numbers so every step can be verified by hand.

**FP16 overflow.** The value $40{,}000$ fits exactly in FP16 because it is below $65{,}504$. Adding $40{,}000 + 40{,}000 = 80{,}000$ exceeds $65{,}504$, so FP16 overflows to `inf`. Likewise, converting $70{,}000$ directly to FP16 produces `inf`.

**BF16 truncation on the same number.** Since BF16 shares FP32's 8-bit exponent, we can simulate BF16 truncation by zeroing the bottom 16 bits of an FP32 number's 23-bit mantissa (leaving 7 mantissa bits). At $2^{16} = 65{,}536$, the BF16 spacing is $2^{16-7} = 512$. Writing $70{,}000 = 65{,}536 + 4{,}464$, we have $4{,}464 = 8 \times 512 + 368$. Truncating drops the remainder $368$ and yields $65{,}536 + 4{,}096 = 69{,}632.0$. Real GPU hardware uses round-to-nearest-even (which would round up to $70{,}144.0$ here), whereas truncation rounds toward zero.

**FP16 underflow and loss scaling.** Take a tiny gradient $g = 2^{-26} \approx 1.490 \times 10^{-8}$. Half of FP16's smallest subnormal is $2^{-25}$, so `float16(g)` rounds to `0.0`. Multiplying by a scale factor $S = 4096 = 2^{12}$ lifts it to $2^{-14} \approx 6.104 \times 10^{-5}$, which is FP16's exact smallest positive normal value. Unscaling back in FP32 recovers $2^{-26}$ exactly.

**Precision gap.** Consider $x = 1 + 2^{-8} = 1.00390625$. FP16 has 10 mantissa bits (step $2^{-10}$ near 1.0), so it stores $x$ exactly. BF16 has only 7 mantissa bits (step $2^{-7}$ near 1.0), so truncating drops the $2^{-8}$ bit and returns `1.0`.

## Code

This NumPy script reproduces FP16 overflow, loss scaling recovery, and BF16 rounding simulated by truncating the lower 16 bits of FP32.

```python
import numpy as np

def to_bf16_trunc(x):
    # Truncate lower 16 mantissa bits of IEEE-754 FP32 (rounds toward zero)
    arr = np.array([x], dtype=np.float32)
    bits = arr.view(np.uint32)
    return (bits & np.uint32(0xFFFF0000)).view(np.float32)[0]

with np.errstate(over="ignore"):
    a = np.float16(40000.0)
    print("float16(40000):", float(a))
    print("float16(40000) + float16(40000):", float(a + a))
    print("float16(70000):", float(np.float16(70000.0)))

b70 = float(to_bf16_trunc(70000.0))
print("bf16 trunc(70000):", b70)
print("bf16 rounding error on 70000:", 70000.0 - b70)

g = 2.0 ** -26
S = 4096.0
g_fp16 = np.float16(g)
g_scaled = np.float16(g * S)
g_unscaled = float(np.float32(g_scaled) / np.float32(S))
print(f"tiny gradient g = 2^-26: {g:.3e}")
print("float16(g):", float(g_fp16))
print(f"scaled (g * 4096) in float16: {float(g_scaled):.3e}")
print(f"unscaled back to float32: {g_unscaled:.3e}")
print("exact match:", g_unscaled == g)

x = 1.0 + 2.0 ** -8
print("fp32(1 + 2^-8):", float(np.float32(x)))
print("fp16(1 + 2^-8):", float(np.float16(x)))
print("bf16 trunc(1 + 2^-8):", float(to_bf16_trunc(x)))
```

Expected output:

```text
float16(40000): 40000.0
float16(40000) + float16(40000): inf
float16(70000): inf
bf16 trunc(70000): 69632.0
bf16 rounding error on 70000: 368.0
tiny gradient g = 2^-26: 1.490e-08
float16(g): 0.0
scaled (g * 4096) in float16: 6.104e-05
unscaled back to float32: 1.490e-08
exact match: True
fp32(1 + 2^-8): 1.00390625
fp16(1 + 2^-8): 1.00390625
bf16 trunc(1 + 2^-8): 1.0
```

## Where this shows up in LLMs

Modern LLM pretraining almost always uses mixed precision with BF16 or FP16 matrix multiplications and FP32 master weights or accumulation. BF16 became widely favoured for large training runs because its wide exponent avoids frequent loss-scale tuning and overflow spikes. During inference, 16-bit weights halve HBM traffic compared with FP32, doubling the arithmetic intensity of every linear layer.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does BF16 avoid most overflows that hit FP16?",
      "options": [
        "BF16 uses 32 bits instead of 16 bits",
        "BF16 clamps every number to 65,504",
        "BF16 uses 10 mantissa bits instead of 7",
        "BF16 keeps the full 8-bit exponent of FP32"
      ],
      "answer": 3,
      "explain": "The exponent bits control the maximum and minimum magnitude. BF16 keeps FP32's 8 exponent bits, while FP16 only has 5 exponent bits and caps at 65,504."
    },
    {
      "q": "In the worked example, why does float16(2^-26) turn into 0.0 without loss scaling?",
      "options": [
        "It falls below half of FP16's smallest positive subnormal value (2^-24)",
        "FP16 cannot represent negative exponents at all",
        "NumPy forbids gradients smaller than 1.0",
        "The value exceeds 65,504 and wraps around"
      ],
      "answer": 0,
      "explain": "The smallest positive subnormal in FP16 is 2^-24, so values below 2^-25 round to 0.0. Loss scaling shifts the gradient up into the normal range before rounding."
    },
    {
      "q": "In the worked example, which number does truncating the lower 16 mantissa bits of FP32(1 + 2^-8) produce?",
      "options": [
        "1.00390625",
        "inf",
        "1.0",
        "0.0"
      ],
      "answer": 2,
      "explain": "BF16 only retains 7 mantissa bits (step 2^-7 near 1.0), so the 2^-8 bit sits in the dropped half and is zeroed out, leaving 1.0. FP16 keeps 10 mantissa bits and preserves 1.00390625."
    },
    {
      "q": "What is the role of FP32 master weights in mixed-precision training?",
      "options": [
        "They make the GPU store fewer bytes in HBM",
        "They preserve small gradient updates that would round away in 16-bit weights",
        "They replace the need for backpropagation",
        "They turn every BF16 number into FP16"
      ],
      "answer": 1,
      "explain": "Small learning rates multiplied by gradients can be smaller than the spacing between adjacent 16-bit values. Keeping master weights in FP32 prevents those tiny updates from vanishing."
    }
  ]
}
```
