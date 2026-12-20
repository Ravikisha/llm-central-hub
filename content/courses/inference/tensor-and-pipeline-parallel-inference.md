---
title: "Tensor and pipeline parallel inference"
summary: "Splitting model weights across GPUs works either inside each layer (tensor parallelism) or across layers (pipeline parallelism), trading latency against communication."
---

A model that requires 64 GB of memory for its weights cannot run on a 24 GB GPU, even before allocating a single byte of KV cache. Serving it requires splitting the model across multiple GPUs. Two strategies dominate inference: **tensor parallelism (TP)** cuts every layer across GPUs, while **pipeline parallelism (PP)** assigns different groups of layers to different GPUs.

Drag left and right in the sketch below to change the number of **micro-batches** $M$ flowing through a 4-stage pipeline ($P = 4$). Blue blocks show active work on each GPU; light grey spaces show idle **bubble** time where a GPU waits for activations from an earlier stage.

```p5
// @title Pipeline bubble across 4 stages
// @height 340
// @caption Drag left and right to change micro-batches M from 1 to 16.
function sketch(p, size) {
  var M = 4;
  var P = 4;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function setM() {
    var f = p.constrain((p.mouseX - 56) / (p.width - 80), 0, 1);
    M = Math.max(1, Math.round(1 + f * 15));
  }
  p.mousePressed = setM;
  p.mouseDragged = setM;
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 58, R = p.width - 24, T = 58, B = p.height - 62;
    var slots = M + P - 1;
    var cw = (R - L) / slots;
    var ch = (B - T) / P;

    var bubble = (P - 1) / slots;
    var util = M / slots;

    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Stages P = " + P + "   Micro-batches M = " + M + "   Utilization = " + (util * 100).toFixed(1) + "%   Bubble = " + (bubble * 100).toFixed(1) + "%", L, 18);

    for (var s = 0; s < P; s++) {
      var y = T + s * ch;
      p.fill(110, 118, 129);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text("S" + s, L - 10, y + ch / 2);

      for (var t = 0; t < slots; t++) {
        var x = L + t * cw;
        var active = (t >= s && t < s + M);
        p.stroke(250, 250, 251);
        p.strokeWeight(1);
        if (active) {
          p.fill(36, 70, 216);
        } else {
          p.fill(20, 24, 31, 30);
        }
        p.rect(x + 1, y + 3, Math.max(2, cw - 2), ch - 6);
      }
    }

    p.noStroke();
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    p.text("time slots (total = M + P - 1 = " + slots + ")", (L + R) / 2, B + 12);
    p.fill(255, 79, 31);
    p.text("idle slots per stage = P - 1 = " + (P - 1), (L + R) / 2, B + 32);
  };
}
```

## Tensor parallelism inside each layer

In **tensor parallelism**, popularized for transformers by Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism* (2019), each weight matrix is sliced across $N$ GPUs. Every GPU reads only its own shard of the weights, performs matrix multiplication on its local slice, and combines partial results only when the math requires it.

An MLP block uses a clean pairing: split the first matrix by **columns** so each GPU computes a slice of the hidden activation independently, apply the nonlinearity locally, and split the second matrix by **rows** so each GPU produces a partial output vector. One **all-reduce** sums those partial vectors across all $N$ GPUs. Multi-head attention splits the same way by assigning subsets of heads to each GPU, needing one all-reduce after the output projection.

That gives **2 all-reduces per transformer layer**. Under a standard ring all-reduce for a tensor of $S$ bytes across $N$ GPUs, each GPU transfers:

$$
V_{\text{AR}} = 2 \cdot \frac{N - 1}{N} \cdot S
$$

Here $V_{\text{AR}}$ is the bytes transferred per GPU per all-reduce, $N$ is the number of GPUs, and $S$ is the size in bytes of the activation tensor being reduced. Because 2 all-reduces happen on every layer for every generated token, tensor parallelism needs very fast, low-latency links (such as intra-node high-speed interconnects). At batch size 1, each tensor is tiny, so synchronization latency often matters more than raw link bandwidth. In return, tensor parallelism **lowers per-token latency** because all GPUs compute every layer in parallel.

## Pipeline parallelism across layers

In **pipeline parallelism**, layers are divided sequentially into $P$ stages (one per GPU or node). Stage 0 holds layers 0 through $L/P - 1$, stage 1 holds the next group, and so on. Because each GPU stores only its own subset of layers, the weights and the KV cache for those layers are divided evenly across stages.

Each token or micro-batch passes its hidden state from stage $s$ to stage $s + 1$ using a single **point-to-point** send of $S$ bytes. There is no collective barrier inside a layer, and total activation traffic is tiny compared to tensor parallelism. That makes pipeline parallelism suitable across slower inter-node network links.

The cost is the **pipeline bubble**. While stage 0 computes micro-batch 0, stages 1 through $P - 1$ sit idle. With $P$ stages and $M$ equal-cost micro-batches, the fraction of idle GPU time is:

$$
f_{\text{bubble}} = \frac{P - 1}{M + P - 1}
$$

Here $f_{\text{bubble}}$ is the bubble fraction, $P$ is the number of pipeline stages, and $M$ is the number of micro-batches kept in flight. Pipeline parallelism improves total throughput when $M$ is large enough to keep every stage fed, but it does not cut the latency of a single request. When a stage waits for an unequal micro-batch (for example, a long prefill followed by short decodes), real bubble time can be even larger than this idealized formula predicts.

## The worked example

Consider an illustrative 32B-parameter model in fp16 (2 bytes per parameter): **64 GB** of weights total, $L = 32$ layers, and hidden size $d = 4{,}096$. Split it across 4 GPUs ($N = 4$ or $P = 4$). Both strategies cut weight memory to $64 / 4 = 16$ GB per GPU.

**Tensor parallelism ($N = 4$, 1-token decode):**
- Activation tensor size: $S = 4{,}096 \times 2 = 8{,}192$ bytes (8 KiB).
- Ring all-reduce volume per GPU: $2 \times \frac{3}{4} \times 8{,}192 = 12{,}288$ bytes (12 KiB).
- All-reduces per token: $2 \times 32 = 64$.
- Total bytes per GPU per token: $64 \times 12{,}288 = 786{,}432$ bytes (768 KiB).
- For a batch of 32 tokens: $S = 262{,}144$ bytes (256 KiB), so each GPU sends 24 MiB across the 64 all-reduces.

**Pipeline parallelism ($P = 4$, 1-token decode):**
- Inter-stage transfers per token: $P - 1 = 3$ point-to-point sends of 8 KiB, totaling $24{,}576$ bytes (24 KiB). That is **32 times less** data than TP's 768 KiB.
- Pipeline bubble across micro-batch counts:

| Micro-batches $M$ | Total slots $M + P - 1$ | Bubble fraction | GPU utilization |
|---|---|---|---|
| 1 | 4 | 75.0% | 25.0% |
| 2 | 5 | 60.0% | 40.0% |
| 4 | 7 | 42.9% | 57.1% |
| 8 | 11 | 27.3% | 72.7% |
| 12 | 15 | 20.0% | 80.0% |

Moving from $M = 1$ to $M = 12$ cuts the bubble from 75.0 percent down to 20.0 percent.

## Code

```python
params = 32e9
bytes_per_param = 2
total_weight_gb = params * bytes_per_param / 1e9
gpus = 4
print("total weight GB:", total_weight_gb, "per GPU GB:", total_weight_gb / gpus)

L = 32
d = 4096
S_tok = d * bytes_per_param                     # 8192 bytes (8 KiB)
ar_per_layer = 2
total_ar = L * ar_per_layer

# Tensor parallelism (ring all-reduce)
ar_bytes = 2 * (gpus - 1) / gpus * S_tok
tp_total_bytes = total_ar * ar_bytes
print("TP 1-token S (bytes):", S_tok)
print("TP bytes per all-reduce:", int(ar_bytes), "KiB:", ar_bytes / 1024)
print("TP all-reduces per token:", total_ar)
print("TP total bytes per GPU:", int(tp_total_bytes), "KiB:", tp_total_bytes / 1024)

# TP with batch of 32 tokens
tp_b32_mib = total_ar * (2 * (gpus - 1) / gpus * (32 * S_tok)) / (1024 * 1024)
print("TP batch=32 total MiB per GPU:", tp_b32_mib)

# Pipeline parallelism (point-to-point)
pp_total_bytes = (gpus - 1) * S_tok
print("PP total bytes per token:", pp_total_bytes, "KiB:", pp_total_bytes / 1024)
print("TP / PP traffic ratio:", round(tp_total_bytes / pp_total_bytes, 1))

print("\nM  | slots | bubble % | util %")
for M in [1, 2, 4, 8, 12]:
    slots = M + gpus - 1
    bubble = (gpus - 1) / slots * 100
    util = M / slots * 100
    print(f"{M:<2} | {slots:<5} | {bubble:<8.1f} | {util:.1f}")
```

## Where this shows up in LLMs

Large deployments usually combine both methods into **2D parallelism**: tensor parallelism within a single multi-GPU node (where links are fast enough for 64+ small all-reduces per token) and pipeline parallelism across nodes (where point-to-point sends avoid cross-node collective barriers). In both cases, remember that KV cache memory also splits across GPUs, raising the batch size the cluster can hold.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does Megatron-style tensor parallelism need only 2 all-reduces per transformer layer?",
      "options": [
        "Attention and MLP layers skip matrix multiplication on half the GPUs",
        "Pairing a column-parallel first linear with a row-parallel second linear defers communication to one sum at the end of each block",
        "All weights are replicated on every GPU",
        "Only the final layer communicates"
      ],
      "answer": 1,
      "explain": "Keeping the intermediate activation sharded between the column-split and row-split matrices eliminates communication between them, leaving one all-reduce per attention block and one per MLP block."
    },
    {
      "q": "In the worked example with 4 pipeline stages (P = 4), what is the pipeline bubble fraction when M = 12 micro-batches are in flight?",
      "options": ["20.0%", "25.0%", "42.9%", "75.0%"],
      "answer": 0,
      "explain": "The formula is (P - 1) / (M + P - 1) = 3 / 15 = 0.20, or 20.0 percent. The 42.9 percent figure corresponds to M = 4, and 75.0 percent to M = 1."
    },
    {
      "q": "In the worked example for a 1-token decode step across 4 GPUs, how much data does TP transfer per GPU compared to PP's total inter-stage sends?",
      "options": [
        "About the same",
        "2 times more",
        "32 times more (768 KiB vs 24 KiB)",
        "100 times less"
      ],
      "answer": 2,
      "explain": "TP performs 64 ring all-reduces of 12 KiB each (768 KiB), whereas PP makes 3 point-to-point sends of 8 KiB each (24 KiB), a 32x ratio."
    },
    {
      "q": "Which parallelism choice directly reduces decode latency for a single user request when fast intra-node links are available?",
      "options": [
        "Tensor parallelism",
        "Pipeline parallelism with M = 1",
        "Pipeline parallelism with M = 12",
        "Replicating the whole model on every GPU"
      ],
      "answer": 0,
      "explain": "Tensor parallelism splits every layer's computation across GPUs simultaneously, shortening each layer's compute time. Pipeline parallelism processes layers sequentially, so it improves throughput rather than single-request latency."
    }
  ]
}
```
