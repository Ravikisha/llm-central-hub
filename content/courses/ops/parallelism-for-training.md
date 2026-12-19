---
title: "Parallelism for training"
summary: "Large models are trained by splitting work across devices. Data, tensor and pipeline parallelism split it in different ways, and sharding cuts the memory each device needs."
---

A large model often does not fit in the memory of one accelerator, and one device would take far too long to finish a training run. Parallelism solves both problems by spreading the work across many devices. There are several ways to split the job, and each one trades memory for communication between devices.

## The picture

Follow the arrows in this diagram. It shows data parallelism, the simplest split. Every device holds the same model, computes a gradient on its own slice of the batch, and then all devices average their gradients.

```mermaid
flowchart LR
  B["Batch split into 4 slices"] --> D1["Device 1: gradient g1"]
  B --> D2["Device 2: gradient g2"]
  B --> D3["Device 3: gradient g3"]
  B --> D4["Device 4: gradient g4"]
  D1 --> AR["All-reduce: average of g1 to g4"]
  D2 --> AR
  D3 --> AR
  D4 --> AR
  AR --> U["Every device applies the same update"]
```

## The idea

Data parallelism replicates the model. Each device sees a different slice of the batch, so each computes a different local gradient. If the slices are the same size and the loss is a mean, averaging the local gradients gives the same result as one device computing the gradient on the whole batch. The averaging step is called all-reduce: every device contributes its numbers, and every device receives the combined result. Its weak point is memory, because every device stores a full copy of the weights, the gradients and the optimiser state.

Tensor parallelism splits a single layer instead. A matrix multiply $Y = XW$ can be cut by the columns of $W$. Each device holds one column block, computes its piece of $Y$, and the pieces are joined. Because the devices must exchange data inside every layer, this method needs very fast links between them.

Pipeline parallelism splits the model by depth. Device 1 holds the first group of layers, device 2 holds the next group, and so on. A batch flows through the stages in order. Without tricks, most devices sit idle while one of them works. Cutting the batch into micro-batches fixes much of this. Stage 2 can start micro-batch 1 while stage 1 is already working on micro-batch 2. The idle time that remains is called the pipeline bubble.

Sharded optimiser state, as in ZeRO and FSDP, keeps the data-parallel pattern but stops every device from storing everything. Adam, for example, keeps two extra values per parameter. With sharding, each device stores only a slice of the optimiser state, and sometimes of the parameters and gradients too. It gathers the pieces it needs for the layer it is computing. This saves memory and costs extra communication. Frameworks differ in exactly what they shard, but the idea is the same.

## The formula

For $P$ devices, the averaged gradient is

$$
\bar{g} = \frac{1}{P} \sum_{i=1}^{P} g_i
$$

Here $\bar{g}$ is the averaged gradient, $P$ is the number of devices, and $g_i$ is the local gradient computed on device $i$.

For a pipeline with $p$ stages and $m$ micro-batches, the bubble fraction is

$$
\text{bubble} = \frac{p-1}{m+p-1}
$$

Here $p$ is the number of stages, $m$ is the number of micro-batches, and the bubble is the fraction of device time spent idle. This holds for an idealised schedule where all stages take the same time.

## The worked example

Four devices each compute a gradient on their own slice of the batch. For one weight, the local values are 0.8, 1.0, 0.6 and 1.2. Add them: 0.8 + 1.0 + 0.6 + 1.2 = 3.6. Divide by the 4 devices: 3.6 / 4 = 0.9. Every device then applies the same update using 0.9.

Now the communication cost. A 1B-parameter model with fp16 gradients uses 2 bytes per value, so one full gradient copy is 1 × 10⁹ × 2 = 2 GB. A ring all-reduce over $p$ devices sends $2(p-1)/p$ times the buffer from each device. With $p = 4$, that factor is 2 × 3/4 = 1.5, so each device sends 1.5 × 2 GB = 3 GB. The common planning rule rounds this up to about 2 times the buffer, which gives 4 GB per device. Use the rule for quick estimates and the exact factor when you need precision. Either way, this traffic happens on every training step.

The pipeline bubble is next. With $p = 4$ stages and $m = 8$ micro-batches, the bubble is (4 − 1) / (8 + 4 − 1) = 3 / 11, which is about 0.273. In this schedule, roughly 27% of device time is idle. Raising $m$ to 32 lowers the bubble to 3 / 35, or about 0.086. More micro-batches help, but each one holds its own activations in memory while it waits for the backward pass.

## Measure it

```python
import numpy as np

# Data parallelism: 4 devices, each with a full copy of the model.
# Each device computes a gradient on its own slice of the batch.
grads = np.array([
    [0.8, -0.2, 0.4],   # device 1
    [1.0,  0.0, 0.2],   # device 2
    [0.6, -0.4, 0.6],   # device 3
    [1.2, -0.2, 0.8],   # device 4
])
avg = grads.mean(axis=0)
print("local gradients:", grads.round(3).tolist())
print("averaged gradient:", avg.round(3).tolist())

# Communication for a 1B-parameter model with fp16 gradients (2 bytes each).
params = 1_000_000_000
buffer_bytes = params * 2
print("gradient buffer (GB):", round(buffer_bytes / 1e9, 3))
p = 4
exact = 2 * (p - 1) / p
print("ring factor for p=4:", round(exact, 3))
print("bytes sent per device, exact ring (GB):", round(exact * buffer_bytes / 1e9, 3))
print("standard approximation 2 x buffer (GB):", round(2 * buffer_bytes / 1e9, 3))

# Pipeline bubble fraction for an idealised schedule.
def bubble(p, m):
    return (p - 1) / (m + p - 1)

print("bubble fraction p=4, m=8:", round(bubble(4, 8), 3))
for m in [1, 4, 8, 16, 32]:
    print(f"  m={m:2d}: bubble = {bubble(4, m):.3f}")
```

Running this prints the averaged gradient as `[0.9, -0.2, 0.5]`, the gradient buffer as `2.0` GB, the exact ring traffic as `3.0` GB per device, and the bubble fraction as `0.273` for $m = 8$. The loop shows how the bubble shrinks as $m$ grows.

## Where this shows up in LLMs

Large language models are trained with combinations of these methods rather than one of them. A typical large run uses data parallelism across groups of devices, tensor parallelism inside a node where links are fastest, and sharded optimiser state to fit the memory budget. Pipeline parallelism is added when the model is too deep for one group of devices. The choice depends on the hardware, which is why training code is often tied closely to a cluster layout.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Four devices compute local gradient values 0.8, 1.0, 0.6 and 1.2 for one weight. Using the worked example, what is the averaged value?",
      "options": ["0.7", "3.6", "0.9", "1.2"],
      "answer": 2,
      "explain": "The sum is 3.6, and dividing by 4 devices gives 0.9. The value 3.6 is the sum before the division, so it forgets the averaging step."
    },
    {
      "q": "In tensor parallelism, why must devices communicate inside each layer?",
      "options": [
        "Each device computes only part of a matrix multiply, so the partial results must be combined",
        "Each device needs a copy of the full training data",
        "The optimiser state is stored on one device only",
        "Pipeline stages must share their micro-batches"
      ],
      "answer": 0,
      "explain": "Splitting the columns of a weight matrix means each device produces only part of the output. The parts have to be joined before the next step. Sharing the data or the optimiser state is a different method."
    },
    {
      "q": "A pipeline has p = 4 stages and m = 8 micro-batches. What is the bubble fraction for this ideal schedule?",
      "options": ["0.086", "0.429", "0.750", "0.273"],
      "answer": 3,
      "explain": "The formula gives (4 − 1) / (8 + 4 − 1) = 3 / 11, which is about 0.273. The value 0.086 is the answer for m = 32, so it uses the wrong number of micro-batches."
    },
    {
      "q": "Which change most directly shrinks the pipeline bubble?",
      "options": [
        "Fewer micro-batches",
        "More micro-batches",
        "Adding a fourth copy of the model on every device",
        "Removing the all-reduce step"
      ],
      "answer": 1,
      "explain": "Increasing m raises the denominator in (p − 1) / (m + p − 1), so the bubble shrinks. Extra copies and removing all-reduce change memory and gradient averaging, not the idle time between stages."
    }
  ]
}
```
