---
title: "Distributed training"
summary: "A large model does not fit on one GPU, either in compute time or in memory. Data, tensor and pipeline parallelism split the work, and ZeRO shards the training state."
---

A 7-billion-parameter model needs more memory than one GPU has once you include the optimiser's state. Training it on one GPU would also take far too long. Distributed training spreads the work over many GPUs, and the main design question is what to split: the data, the layers, the individual matrices, or the memory that holds the training state.

## The picture

The diagram shows data parallelism, the simplest form. Each GPU holds a full copy of the model and works on a different slice of the batch. After the backward pass, the GPUs combine their gradients so that every copy takes the same step.

```mermaid
flowchart TB
    B["global batch, split into shards"] --> G1["GPU 1: forward and backward on shard 1"]
    B --> G2["GPU 2: forward and backward on shard 2"]
    B --> G3["GPU 3: forward and backward on shard 3"]
    G1 --> AR["all-reduce: average the gradients"]
    G2 --> AR
    G3 --> AR
    AR --> U1["GPU 1: same optimiser step"]
    AR --> U2["GPU 2: same optimiser step"]
    AR --> U3["GPU 3: same optimiser step"]
```

Each GPU computes gradients from its own shard. The all-reduce step adds the gradients across GPUs and divides by the number of GPUs, so every GPU ends up with the average. Each then applies the same update, and the copies stay identical.

## Data parallelism

Data parallelism works well when the model fits on one device. It multiplies the batch size by the number of GPUs and reduces the time per step. Its cost is communication: every step, the full set of gradients moves across the network. It also does nothing for memory, because every GPU still stores the full model, gradients and optimiser state.

## Tensor parallelism

Tensor parallelism splits one large matrix multiplication across GPUs. For example, a weight matrix with 4,096 columns can be cut into two blocks of 2,048 columns, one per GPU. Each GPU computes its part of the output, and the parts are combined. This cuts the memory per GPU for the big matrices, but it needs many small exchanges inside each layer, so it is usually used between GPUs that share a fast link.

## Pipeline parallelism

Pipeline parallelism splits the layers into stages. GPU 1 might hold layers 1 to 8, GPU 2 layers 9 to 16, and so on. The batch is cut into micro-batches so that later stages can start while earlier stages move on to the next micro-batch. Some GPUs still sit idle while the pipeline fills and drains. That idle time is called the pipeline bubble, and more micro-batches make the bubble a smaller fraction of the total.

## ZeRO and sharding

Data parallelism wastes memory, because every GPU stores the same optimiser state. ZeRO (zero redundancy optimiser) removes that waste by giving each GPU only a slice of the training state. In its stages, it shards the optimiser states first, then the gradients, then the parameters themselves. Each GPU gathers the pieces it needs for the layer it is computing. The cost is more communication, in exchange for much less memory per GPU.

## The memory arithmetic

Take a 7-billion-parameter model, so $N = 7 \times 10^9$. Count bytes per parameter for each item.

| Item | Bytes per parameter | Total for 7B |
|---|---|---|
| fp16 weights | 2 | $7 \times 10^9 \times 2 = 14$ GB |
| fp32 weights | 4 | $7 \times 10^9 \times 4 = 28$ GB |
| fp32 gradients | 4 | 28 GB |
| Adam first moment $m$ (fp32) | 4 | 28 GB |
| Adam second moment $v$ (fp32) | 4 | 28 GB |

Inference only needs the weights, so the fp16 copy takes 14 GB and the fp32 copy takes 28 GB.

Training with everything in fp32 keeps four copies of each parameter: weights, gradients, $m$ and $v$. That is $4 + 4 + 4 + 4 = 16$ bytes per parameter, so $7 \times 10^9 \times 16 = 112$ GB.

Mixed precision uses fp16 for the weights and gradients, but keeps an fp32 master copy of the weights and fp32 Adam states for accuracy. The count is $2 + 2 + 4 + 4 + 4 = 16$ bytes per parameter, which is again 112 GB. Mixed precision mainly speeds up arithmetic and cuts activation memory. It does not shrink the training state, which is the main lesson of this table.

Now spread 112 GB over 8 GPUs with ZeRO stage 3, which shards all of the state. Each GPU holds $112 / 8 = 14$ GB of training state. That fits on a single 80 GB GPU with room for activations, which this arithmetic does not count.

## Measure it

```python
params = 7_000_000_000

bytes_fp16_weights = params * 2
bytes_fp32_weights = params * 4
bytes_training_fp32 = params * (4 + 4 + 4 + 4)      # weights, grads, m, v
bytes_training_mixed = params * (2 + 2 + 4 + 4 + 4)  # fp16 w and g, fp32 master, m, v

gb = 1e9
print(f"fp16 weights: {bytes_fp16_weights / gb:.0f} GB")
print(f"fp32 weights: {bytes_fp32_weights / gb:.0f} GB")
print(f"fp32 training state: {bytes_training_fp32 / gb:.0f} GB")
print(f"mixed training state: {bytes_training_mixed / gb:.0f} GB")
print(f"per GPU with ZeRO-3 on 8 GPUs: {bytes_training_mixed / 8 / gb:.0f} GB")
```

## Where this shows up in LLMs

Large pretraining runs usually combine all four ideas: data parallelism across groups of GPUs, tensor parallelism inside each node where the links are fast, pipeline stages across nodes, and ZeRO-style sharding to fit the optimiser state. The exact layout depends on the cluster. Most of the engineering effort goes into keeping the GPUs busy while the communication happens.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A 7B-parameter model is trained with fp32 weights, gradients, and Adam's two moments. How much training state is there in total?",
      "options": ["28 GB", "56 GB", "112 GB", "14 GB"],
      "answer": 2,
      "explain": "Four fp32 copies at 4 bytes each is 16 bytes per parameter. Times 7 billion gives 112 GB. The answer 28 GB counts only one copy."
    },
    {
      "q": "What does data parallelism fail to reduce?",
      "options": [
        "The time per step",
        "The memory each GPU needs for a full copy of the model and optimiser state",
        "The size of the global batch",
        "The number of GPUs needed"
      ],
      "answer": 1,
      "explain": "Each GPU in data parallelism holds the full model and optimiser state, so memory per GPU does not shrink. Splitting the batch does speed up each step."
    },
    {
      "q": "Using the worked example, a mixed precision run on 8 GPUs with ZeRO stage 3 holds how much training state per GPU?",
      "options": ["112 GB", "56 GB", "14 GB", "1.75 GB"],
      "answer": 2,
      "explain": "The mixed training state is 112 GB, and sharding it over 8 GPUs leaves 14 GB each. The 1.75 GB answer divides by 64 by mistake."
    },
    {
      "q": "What is the pipeline bubble?",
      "options": [
        "A memory leak in the optimiser",
        "Idle time on GPUs while the pipeline fills and drains",
        "The gap between two learning rates",
        "The all-reduce step in data parallelism"
      ],
      "answer": 1,
      "explain": "Early and late in each pipeline pass, some stages have no micro-batch to work on. That idle time is the bubble, and more micro-batches shrink it as a fraction of the total."
    }
  ]
}
```
