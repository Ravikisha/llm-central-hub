---
title: "Research direction: distributed KV cache"
summary: "Long contexts and high traffic push the KV cache past one GPU. This lesson maps the memory math and open systems research problems."
---

During autoregressive decoding, a transformer caches the key and value vectors of every earlier token so it does not recompute them at each step. For short prompts that cache is tiny. As contexts stretch to tens of thousands of tokens across many concurrent users, the KV cache grows much larger than the model weights and overflows a single GPU.

Drag left and right across the chart to change the context length $L$ for a batch of 16 concurrent sequences on an illustrative 32-layer, 8B-parameter model (14.90 GiB weights). Compare full multi-head attention (MHA, 32 KV heads) against grouped-query attention (GQA, 8 KV heads) relative to an 80 GiB GPU ceiling.

```p5
// @title GPU memory as context length grows (batch = 16)
// @height 340
// @caption Drag left and right to adjust context length from 4k to 48k tokens. Watch both bars cross the 80 GiB ceiling.
function sketch(p, size) {
  var L = 32768;
  var weightsGiB = (8e9 * 2) / Math.pow(1024, 3);
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width) {
      L = p.constrain(Math.round(p.map(p.mouseX, 30, p.width - 30, 4096, 49152)), 4096, 49152);
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var left = 72;
    var right = p.width - 32;
    var top = 56;
    var bottom = p.height - 54;
    var maxGiB = 160;
    function yFor(gb) {
      return bottom - (Math.min(gb, maxGiB) / maxGiB) * (bottom - top);
    }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= maxGiB; g += 40) {
      p.line(left, yFor(g), right, yFor(g));
    }
    var mhaKV = (2 * 32 * 32 * 128 * 2 * L * 16) / Math.pow(1024, 3);
    var gqaKV = (2 * 32 * 8 * 128 * 2 * L * 16) / Math.pow(1024, 3);
    var barW = Math.min(110, (right - left) * 0.24);
    var cx1 = left + (right - left) * 0.30;
    var cx2 = left + (right - left) * 0.72;
    var bars = [
      { cx: cx1, kv: mhaKV, col: [255, 79, 31], name: "MHA (32 KV heads)" },
      { cx: cx2, kv: gqaKV, col: [14, 140, 122], name: "GQA (8 KV heads)" }
    ];
    for (var i = 0; i < bars.length; i++) {
      var b = bars[i];
      var wy = yFor(weightsGiB);
      var ty = yFor(weightsGiB + b.kv);
      p.noStroke();
      p.fill(36, 70, 216);
      p.rect(b.cx - barW / 2, wy, barW, bottom - wy);
      p.fill(b.col[0], b.col[1], b.col[2]);
      p.rect(b.cx - barW / 2, ty, barW, wy - ty);
      p.fill(20, 24, 31);
      p.textSize(13);
      p.textAlign(p.CENTER, p.BOTTOM);
      var tot = weightsGiB + b.kv;
      var note = tot > maxGiB ? tot.toFixed(0) + " GiB (clipped)" : tot.toFixed(1) + " GiB";
      p.text(note, b.cx, Math.max(top + 14, ty - 6));
      p.textAlign(p.CENTER, p.TOP);
      p.text(b.name, b.cx, bottom + 10);
    }
    var ceilY = yFor(80);
    p.stroke(20, 24, 31);
    p.strokeWeight(2);
    p.line(left, ceilY, right, ceilY);
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("80 GiB GPU ceiling", right, ceilY - 5);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Context L = " + L.toLocaleString() + " tokens (blue = weights, 14.9 GiB)", left, 18);
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= maxGiB; g += 40) {
      p.text(g + " GiB", left - 8, yFor(g));
    }
    p.textAlign(p.CENTER, p.TOP);
    p.text("Blue: model weights. Coloured: KV cache for 16 sequences.", (left + right) / 2, bottom + 30);
  };
}
```

## The idea

Model weights are static during serving, but the KV cache scales linearly with both context length and batch size. Single-GPU techniques push the memory wall back:

- **Grouped-query attention (GQA)** shares each key and value head across several query heads (Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints", 2023), cutting KV size by a constant factor.
- **Paged management** splits KV caches into fixed-size blocks so memory is not wasted on over-reserved contiguous buffers (Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", 2023).
- **Quantization** reduces each cached value from 16 bits down to 8 or 4 bits.

Even with those fixes, multi-user long-context serving still outgrows a single GPU. That turns KV caching into a **distributed systems** research problem with three active fronts:

1. **Disaggregated prefill and decode.** Prompt processing (prefill) is compute-bound, while token generation (decode) is memory-bandwidth-bound. Placing them on separate GPU pools lets each scale independently, but requires streaming the freshly computed KV cache across the network without delaying the first token.
2. **Tiered and shared prefix caches.** System prompts, shared documents and multi-turn histories repeat across requests. Storing reusable KV blocks across GPU memory, host RAM and local SSD turns repeated prefill compute into a cache lookup, raising open questions around eviction policies and routing affinity.
3. **Transfer versus recomputation trade-offs.** When a cluster link is slow or congested, re-running a prefix on a local GPU can be faster than pulling its KV cache over the network. Choosing dynamically between fetching, compressing or recomputing blocks remains an open scheduling problem.

## The formula

For a single sequence of length $L$, the KV cache footprint in bytes is:

$$
\text{KV}_{\text{bytes}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot L \cdot b
$$

Here $2$ accounts for both keys and values, $n_{\text{layers}}$ is the number of transformer layers, $n_{\text{kv}}$ is the number of key-value heads per layer, $d_{\text{head}}$ is the dimension of each head, $L$ is the sequence length in tokens, and $b$ is the byte width per element (for example, $2$ bytes for 16-bit floats).

Moving that sequence over a link with effective bandwidth $B_{\text{net}}$ (bytes per second) adds a minimum transfer delay of:

$$
t_{\text{transfer}} = \frac{\text{KV}_{\text{bytes}}}{B_{\text{net}}}
$$

Researchers compare $t_{\text{transfer}}$ directly against local prefix recomputation time to decide when caching across nodes pays off.

## The worked example

The numbers below are illustrative for a 32-layer, 8B-parameter model with $d_{\text{head}} = 128$ and $b = 2$ bytes (16-bit floats). Its weights take $8 \times 10^9 \times 2$ bytes, which is $16.00$ GB decimal or $14.90$ GiB binary ($1\text{ GiB} = 1024^3$ bytes). Leaving $4$ GiB for activations and runtime overhead leaves $61.10$ GiB of usable KV memory on one 80 GiB GPU.

Evaluate $L = 32{,}768$ tokens and a batch of 16 sequences:

| Configuration | Per token | Per 32k seq | Batch of 16 | Transfer @ 10 GB/s | Transfer @ 400 GB/s |
|---|---|---|---|---|---|
| MHA (32 KV heads) | 512.0 KiB | 16.00 GiB (17.18 GB) | 256.00 GiB | 1,718.0 ms | 42.9 ms |
| GQA (8 KV heads) | 128.0 KiB | 4.00 GiB (4.29 GB) | 64.00 GiB | 429.5 ms | 10.7 ms |

With MHA, a single 32k sequence consumes 16.00 GiB. Only 3 full sequences fit inside 61.10 GiB, and a batch of 16 needs 256.00 GiB (270.90 GiB including weights). Even with GQA, a batch of 16 needs 64.00 GiB of KV cache, leaving only 15 full sequences once you keep the 4 GiB overhead buffer.

Look at the network line too. Shipping one 32k GQA cache takes **429.5 ms** over an illustrative 10 GB/s network link (typical of effective 100 Gbps Ethernet), compared with **10.7 ms** over a 400 GB/s intra-node interconnect. A distributed cache only wins if the network transfer beats recomputing those 32,768 tokens.

## Code

This script reproduces the weight footprint, KV cache sizes, GPU capacity limits and transfer latencies.

```python
n_layers, d_head, b_bytes = 32, 128, 2
L, batch = 32768, 16
gib, gb = 1024 ** 3, 1000 ** 3

weights_gib = 8e9 * 2 / gib
usable_gib = 80.0 - 4.0 - weights_gib
print(f"Weights: {8e9 * 2 / gb:.2f} GB / {weights_gib:.2f} GiB | usable KV: {usable_gib:.2f} GiB")

for name, n_kv in [("MHA", 32), ("GQA", 8)]:
    per_tok = 2 * n_layers * n_kv * d_head * b_bytes
    per_seq = per_tok * L
    batch_b = per_seq * batch
    max_seqs = int(usable_gib // (per_seq / gib))
    max_L = int((usable_gib * gib) // (per_tok * batch))
    t_net = (per_seq / gb) / 10.0 * 1000.0
    t_fast = (per_seq / gb) / 400.0 * 1000.0
    print(f"{name}: {per_tok/1024:.1f} KiB/tok, {per_seq/gib:.2f} GiB/seq ({per_seq/gb:.2f} GB), "
          f"batch={batch_b/gib:.2f} GiB, max_seqs={max_seqs}, max_L={max_L}")
    print(f"  transfer: 10 GB/s -> {t_net:.1f} ms | 400 GB/s -> {t_fast:.1f} ms")
```

## Where this shows up in LLMs

Production inference servers increasingly treat the KV cache as a first-class distributed storage object rather than temporary scratch memory inside one process. Shared system prompts, retrieval-augmented context chunks and coding agents all create heavy prefix reuse across requests. A strong research project in this area usually measures both **time to first token (TTFT)** and **time per output token (TPOT)** across real traffic traces, showing exactly when moving or reusing KV blocks beats recomputing them.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why do inference researchers separate prefill and decode onto different GPU pools?",
      "options": [
        "Prefill cannot use attention layers",
        "Decode does not need model weights",
        "KV caches can only be stored on CPUs",
        "Prefill is compute-bound while decode is memory-bandwidth-bound, so each scales differently"
      ],
      "answer": 3,
      "explain": "Running both phases together forces latency-sensitive decode tokens to stall behind large prefill batches. Separating them prevents interference, at the cost of transferring KV caches between pools."
    },
    {
      "q": "In the KV cache formula, which change cuts the cache size by 4x without reducing context length?",
      "options": [
        "Changing d_head from 128 to 64",
        "Reducing n_kv from 32 heads to 8 heads with GQA",
        "Doubling the batch size",
        "Increasing b from 2 bytes to 4 bytes"
      ],
      "answer": 1,
      "explain": "KV cache size is linear in n_kv. Going from 32 to 8 KV heads divides memory by exactly 4. Halving d_head only gives a 2x reduction."
    },
    {
      "q": "Using the worked example, how many full 32,768-token MHA sequences fit inside the 61.10 GiB usable GPU budget?",
      "options": [
        "15 sequences",
        "1 sequence",
        "3 sequences",
        "16 sequences"
      ],
      "answer": 2,
      "explain": "Each MHA sequence takes 16.00 GiB, so 3 sequences use 48.00 GiB and a fourth would need 64.00 GiB, exceeding 61.10 GiB. Fifteen is the answer for GQA."
    },
    {
      "q": "When is recomputing a prefix locally better than fetching its KV cache from another node?",
      "options": [
        "When the network transfer delay exceeds the time to recompute the prefix on the local GPU",
        "Whenever the prompt uses grouped-query attention",
        "Only when the batch size is 1",
        "Never, because KV cache transfer is always instantaneous"
      ],
      "answer": 0,
      "explain": "As the 10 GB/s vs 400 GB/s comparison shows, slow interconnects can add hundreds of milliseconds per sequence. If local GPUs have spare compute, recomputation can beat waiting on the network."
    }
  ]
}
```
