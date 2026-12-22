---
title: "Inference engineer track"
summary: "A 12-week plan for engineers optimising LLM serving speed, KV-cache memory, batching, quantization and hardware efficiency."
---

Training a language model happens once per release; serving it runs millions of times. Inference engineers care about latency, throughput, memory headroom and cost per token. Most decode steps stall waiting to move weights and cached keys and values from GPU memory, so small layout or batching changes can deliver large speedups without changing the model weights.

Drag left and right in the sketch below to vary sequence length from 512 to 8,192 tokens. Watch how the KV-cache memory bar climbs and how the estimated tokens per second drops for an illustrative batch of 16 requests sharing 2.0 GiB of model weights on 900 GB/s memory bandwidth.

```p5
// @title How sequence length shifts memory and decode speed
// @height 340
// @caption Drag left and right to change sequence length (512 to 8192 tokens).
function sketch(p, size) {
  var seqLen = 2048;
  var layers = 24, kvHeads = 8, headDim = 64, dtypeB = 2, batch = 16;
  var weightsGiB = 2.0;
  var bw = 900e9;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      seqLen = Math.round(p.constrain(p.map(p.mouseX, 20, p.width - 20, 512, 8192), 512, 8192) / 256) * 256;
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var kvBytes = 2 * layers * kvHeads * headDim * seqLen * batch * dtypeB;
    var kvGiB = kvBytes / (1024 * 1024 * 1024);
    var totalGiB = weightsGiB + kvGiB;
    var stepMs = (1000 * (weightsGiB * 1024 * 1024 * 1024 + kvBytes)) / bw;
    var tps = batch / (stepMs / 1000);
    var L = 24, R = p.width - 24, barW = R - L;
    var maxGiB = 8.5;
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Batch " + batch + "  |  seq length: " + seqLen + " tokens  |  illustrative 900 GB/s bandwidth", L, 18);
    var yBar = 72, hBar = 44;
    var wPix = (weightsGiB / maxGiB) * barW;
    var kvPix = Math.min((kvGiB / maxGiB) * barW, barW - wPix);
    p.fill(36, 70, 216);
    p.rect(L, yBar, wPix, hBar, 4);
    p.fill(255, 79, 31);
    p.rect(L + wPix + 2, yBar, kvPix, hBar, 4);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 8; g += 2) {
      var gx = L + (g / maxGiB) * barW;
      p.line(gx, yBar + hBar, gx, yBar + hBar + 8);
      p.noStroke();
      p.fill(110, 118, 129);
      p.textAlign(p.CENTER, p.TOP);
      p.text(g + " GiB", gx, yBar + hBar + 12);
      p.stroke(20, 24, 31, 30);
    }
    p.noStroke();
    p.textAlign(p.LEFT, p.TOP);
    p.fill(36, 70, 216);
    p.text("Weights read per step: " + weightsGiB.toFixed(2) + " GiB", L, 148);
    p.fill(255, 79, 31);
    p.text("KV cache read per step: " + kvGiB.toFixed(2) + " GiB", L, 172);
    p.fill(20, 24, 31);
    p.text("Total read: " + totalGiB.toFixed(2) + " GiB   |   Step time: " + stepMs.toFixed(2) + " ms", L, 206);
    p.fill(14, 140, 122);
    p.text("Estimated total throughput (bandwidth-bound): " + tps.toFixed(1) + " tok/s", L, 234);
    var tpsMax = 5500;
    var ty = 276, th = 28;
    p.fill(20, 24, 31, 30);
    p.rect(L, ty, barW, th, 4);
    p.fill(14, 140, 122);
    p.rect(L, ty, Math.min(1, tps / tpsMax) * barW, th, 4);
    p.fill(110, 118, 129);
    p.text("Throughput bar (0 to " + tpsMax + " tok/s)", L, ty + th + 6);
  };
}
```

## The role

Inference engineers own the path from trained checkpoint to fast, predictable token streams. They separate compute-bound prefill from bandwidth-bound decode, size KV-cache memory carefully, implement or tune continuous batching, apply weight and cache quantization, measure time to first token (TTFT) and time per output token (TPOT), and drop down to GPU kernels or compilers when high-level frameworks leave hardware idle.

Strong systems thinking matters as much as transformer knowledge. You need to reason about bytes moved, cache hierarchies, request queuing and tail latency before reaching for any optimisation.

## What it covers in this site

This track spans fifteen existing course folders (named here in plain text): `python`, `math` and `dl` establish linear algebra and network basics. `arch` explains attention, grouped-query attention and KV budgets. `computer-science`, `cpp` and `hardware` cover OS processes, cache lines, interconnects and low-precision number formats. `gpu` and `compilers` introduce GPU execution, tiled matrix multiplication, custom kernels and operator fusion. `inference` is the anchor course, covering prefill and decode, roofline analysis, FlashAttention, paged attention, continuous batching, speculative decoding, quantization and latency SLOs. `roadmap`, `ops`, `projects`, `capstones` and `papers` tie the stack into plans, capacity checks and end-to-end engines.

## Twelve-week study plan

This plan uses an illustrative pace of 12 hours per week, totalling 144 hours across 12 weeks. Because it spans both transformer internals and systems code, alternating reading and profiling weeks keeps momentum steady.

| Week | Hours | Course folders | Main output |
|---|---|---|---|
| 1 | 12 | `python`, `math`, `dl` | Matrix arithmetic and FLOP-count notes |
| 2 | 12 | `arch` | Attention and grouped-query KV budget sheet |
| 3 | 12 | `computer-science`, `hardware` | Memory hierarchy and bandwidth summary |
| 4 | 12 | `cpp` | Contiguous buffer layout exercise |
| 5 | 12 | `gpu` | SIMT execution, Triton and tiled matmul notes |
| 6 | 12 | `compilers` | Operator-fusion and IR walkthrough |
| 7 | 12 | `inference` | Prefill, decode and roofline calculations |
| 8 | 12 | `inference` | Paged attention and continuous-batching simulator |
| 9 | 12 | `inference`, `papers` | GPTQ/AWQ quantization and speculative decoding notes |
| 10 | 12 | `roadmap`, `ops` | Capacity plan for TTFT, TPOT and autoscaling |
| 11 | 12 | `projects`, `capstones` | Minimal engine with KV cache and batching |
| 12 | 12 | `capstones` | Latency benchmark report across batch sizes |

Work through the schedule in three four-week checkpoints:

- **Weeks 1 to 4 (cost models and memory):** Nail FLOP counting, KV-cache arithmetic and CPU/GPU memory hierarchies. Before moving on, verify you can predict whether a kernel is compute-bound or bandwidth-bound on paper.
- **Weeks 5 to 8 (kernels and serving internals):** Map GPU execution, operator fusion, FlashAttention, paged attention and continuous batching. Move on once you can trace how uneven request lengths fragment memory and stall decode steps.
- **Weeks 9 to 12 (compression and SLOs):** Add quantization, speculative decoding, prefix caching and CUDA-graph concepts, then validate end-to-end TTFT and TPOT targets under synthetic concurrent load.

## The formula

Estimate KV-cache memory in bytes for a transformer with $L$ layers:

$$
M_{\text{kv}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot S \cdot B \cdot b
$$

Here $2$ accounts for both keys and values, $n_{\text{kv}}$ is the number of key-value heads per layer, $d_h$ is the head dimension, $S$ is the sequence length in tokens, $B$ is the batch size, and $b$ is bytes per element (2 bytes for half precision).

## The worked example

At 12 hours per week, 12 weeks total 144 study hours.

Now size the KV cache for an illustrative transformer with 24 layers, 8 key-value heads, head dimension 64, sequence length 2,048 tokens and fp16 storage ($b = 2$ bytes):

- **Batch 1:** 100,663,296 bytes = 96.0 MiB (0.094 GiB).
- **Batch 8:** 805,306,368 bytes = 768.0 MiB (0.75 GiB).
- **Batch 16:** 1,610,612,736 bytes = 1536.0 MiB (1.5 GiB).

Next estimate bandwidth-bound decode throughput assuming 2.0 GiB of model weights read on every decode step and an illustrative memory bandwidth of 900 GB/s (decimal, $900 \times 10^9$ bytes/s):

- **Batch 1:** reads 2.094 GiB, takes 2.5 ms per step, reaches 400.3 tok/s.
- **Batch 8:** reads 2.75 GiB, takes 3.28 ms per step, reaches 2438.4 tok/s.
- **Batch 16:** reads 3.5 GiB, takes 4.18 ms per step, reaches 3831.7 tok/s.

Batching amortises the fixed weight read across more requests, pushing throughput up sharply even as per-step latency edges upward.

## Code

This script checks the 144-hour budget and reproduces every KV-cache and throughput number above.

```python
hours_per_week = 12
weeks = 12
total_hours = hours_per_week * weeks
print("Inference track total hours:", total_hours)

layers = 24
kv_heads = 8
head_dim = 64
seq_len = 2048
dtype_bytes = 2

for batch in [1, 8, 16]:
    kv_bytes = 2 * layers * kv_heads * head_dim * seq_len * batch * dtype_bytes
    kv_mib = kv_bytes / (1024 ** 2)
    kv_gib = kv_mib / 1024
    print(f"batch={batch:>2}: {kv_bytes} bytes = {round(kv_mib, 2)} MiB ({round(kv_gib, 3)} GiB)")

weights_bytes = 2 * (1024 ** 3)
bw_bytes_per_s = 900 * (10 ** 9)
for batch in [1, 8, 16]:
    kv_bytes = 2 * layers * kv_heads * head_dim * seq_len * batch * dtype_bytes
    total_read = weights_bytes + kv_bytes
    step_ms = 1000 * total_read / bw_bytes_per_s
    tok_per_s = batch / (step_ms / 1000)
    print(f"batch={batch:>2}: read={round(total_read / (1024**3), 3)} GiB, "
          f"step={round(step_ms, 2)} ms, total_tps={round(tok_per_s, 1)}")
```

## Skills checklist

Check off each item only after benchmarking or implementing the calculation yourself.

**Hardware and low-level systems**
- [ ] Apply a roofline check to separate compute-bound prefill from bandwidth-bound decode using bytes moved and FLOPs.
- [ ] Explain why contiguous memory layouts, coalesced loads and cache-line alignment matter in C++ buffers and GPU kernels.
- [ ] Profile a matrix-multiply or softmax loop and identify whether DRAM bandwidth, launch overhead or occupancy limits throughput.

**Attention, batching and quantization**
- [ ] Size KV-cache memory across batch size, sequence length, layer count, KV heads and dtype width without guessing.
- [ ] Trace how paged attention cuts memory waste on variable-length prompts and how continuous batching mixes prefill with decode.
- [ ] Compare weight-only quantization and KV-cache quantization on memory savings, bandwidth demand and output error.

**Serving SLOs and measurement**
- [ ] Measure TTFT, TPOT, peak VRAM and total throughput separately under controlled warm-up and concurrency sweeps.
- [ ] Explain how prefix caching, speculative decoding and tensor parallelism shift the latency-versus-cost curve.

## Project ideas

Pick one focused project per four-week block to turn theory into measurable numbers:

- **KV-cache allocator simulator:** Pair the KV-cache memory lab in `labs` with the KV-cache manager project in `projects`. Simulate mixed short and long requests, then compare wasted blocks under contiguous allocation versus paged blocks.
- **Quantization error and bandwidth sweep:** Start from the quantization-error lab in `labs` and the KV-cache quantizer in `projects`. Quantize sample activation and weight tensors from fp16 to lower bit widths, plotting error alongside estimated decode bytes saved.
- **Speculative decoding simulator:** Using the speculative decoder simulator in `projects` and the math lesson in `inference`, test draft-length and acceptance-rate combinations to map when speculation actually cuts expected step count.

## Capstone to build

Build a miniature inference engine that separates prefill from cached decode, adds dynamic or continuous batching for requests of uneven length, and tests one simple quantization experiment. Measure TTFT, TPOT and peak memory across batch sizes 1, 8 and 16, and explain where your implementation stops being memory-bound. Use `inference`, `projects`, `roadmap` and `capstones` as guides.

## Where this shows up in LLMs

Every serving stack makes these exact trade-offs. Choosing grouped-query attention shrinks $n_{\text{kv}}$ and directly cuts KV-cache bytes, paged memory reduces fragmentation across variable-length requests, and quantization lowers both weight and cache reads during decode.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why is there a factor of 2 in the KV-cache memory formula?",
      "options": [
        "Every layer computes two separate softmax operations",
        "Each token always generates two output tokens",
        "Half-precision floats occupy 2 bytes (already counted in b)",
        "Each layer stores both key and value tensors"
      ],
      "answer": 3,
      "explain": "Each cached token stores a key vector and a value vector per KV head per layer. Byte width is counted separately by b."
    },
    {
      "q": "In the worked example (24 layers, 8 KV heads, dim 64, seq 2048, fp16), how large is the KV cache at batch 16?",
      "options": [
        "96.0 MiB",
        "1.5 GiB",
        "0.75 GiB",
        "3.5 GiB"
      ],
      "answer": 1,
      "explain": "At batch 16, KV-cache memory is 1536.0 MiB, which equals 1.5 GiB. 96.0 MiB is batch 1, 0.75 GiB is batch 8, and 3.5 GiB adds the 2.0 GiB model weights."
    },
    {
      "q": "Why does raising batch size from 1 to 16 lift bandwidth-bound decode throughput from 400.3 to 3831.7 tok/s?",
      "options": [
        "It shrinks the sequence length automatically",
        "It removes the need for KV-cache reads",
        "It shares the fixed weight read across 16 tokens generated in one step",
        "It switches fp16 weights to int4 automatically"
      ],
      "answer": 2,
      "explain": "Every decode step reads the 2.0 GiB weights once regardless of batch size, so generating 16 tokens amortises that read while step time grows only from 2.5 ms to 4.18 ms."
    },
    {
      "q": "Which pair of latency metrics should the inference capstone report across batch sizes?",
      "options": [
        "Time to first token (TTFT) and time per output token (TPOT)",
        "Brier score and F1",
        "Training epochs and learning rate",
        "Input-to-output token ratio only"
      ],
      "answer": 0,
      "explain": "TTFT captures prefill and queueing delay, while TPOT captures decode speed per generated token. Brier score and F1 evaluate classification predictions, not serving latency."
    }
  ]
}
```
