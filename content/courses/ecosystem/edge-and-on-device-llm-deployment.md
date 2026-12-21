---
title: "Edge and on-device LLM deployment"
summary: "On-device models are limited by memory, bandwidth, and power. Quantization and KV-cache size decide what fits and how fast tokens stream."
---

Running a language model directly on a laptop, phone, or edge box removes network latency and keeps private prompts on the device. In exchange, the model must share tight unified memory with the operating system and run within a modest thermal and battery budget. Two numbers dominate whether a model works well on-device: how many bytes it needs to fit, and how fast memory can stream those bytes during generation.

Drag left and right in the sketch below to change the effective quantization bits per weight (from 2 to 16 bits) for an illustrative 4-billion-parameter model at a 4,096-token context. Watch the stacked memory bar cross the 6.0 GB usable budget line and see how the effective token speed changes.

```p5
// @title On-device memory and decode speed by quantization
// @height 340
// @caption Drag left and right to vary effective bits per weight from 2 to 16 (4B model, 4,096 context).
function sketch(p, size) {
  var qBits = 4.5;
  var P = 4e9;
  var L = 32, nKv = 8, dH = 128, bKv = 2, ctx = 4096;
  var rtGB = 0.50;
  var budgetGB = 6.0;
  var effBw = 60.0 * 0.65;
  var GB = 1e9;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    var raw = p.constrain(p.map(p.mouseX, 60, p.width - 60, 2, 16), 2, 16);
    qBits = Math.round(raw * 4) / 4;
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var padL = 56, padR = 40;
    var barW = p.width - padL - padR;
    var maxGB = 10.0;
    function X(gb) { return padL + Math.min(1, gb / maxGB) * barW; }

    var wGB = (P * (qBits / 8)) / GB;
    var kvGB = (2 * L * nKv * dH * ctx * bKv) / GB;
    var totalGB = wGB + kvGB + rtGB;
    var activeGB = wGB + kvGB;
    var tpsEff = effBw / activeGB;
    var fits = totalGB <= budgetGB;

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 10; g += 2) {
      var gx = X(g);
      p.line(gx, 96, gx, 186);
      p.noStroke();
      p.fill(110, 118, 129);
      p.textSize(13);
      p.textAlign(p.CENTER, p.TOP);
      p.text(g + " GB", gx, 192);
      p.stroke(20, 24, 31, 30);
    }

    var x0 = padL;
    var xW = X(wGB) - x0;
    var xK = X(wGB + kvGB) - X(wGB);
    var xR = X(totalGB) - X(wGB + kvGB);

    p.noStroke();
    p.fill(36, 70, 216);
    p.rect(x0, 118, Math.max(2, xW), 44, 2);
    p.fill(14, 140, 122);
    p.rect(x0 + xW, 118, Math.max(2, xK), 44, 2);
    p.fill(110, 118, 129);
    p.rect(x0 + xW + xK, 118, Math.max(2, xR), 44, 2);

    var bx = X(budgetGB);
    p.stroke(255, 79, 31);
    p.strokeWeight(2.5);
    p.line(bx, 86, bx, 188);
    p.noStroke();
    p.fill(255, 79, 31);
    p.textSize(13);
    p.textAlign(p.CENTER, p.BOTTOM);
    p.text("6.0 GB budget", bx, 82);

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Effective weight precision: " + qBits.toFixed(2) + " bits/weight", padL, 20);
    p.fill(fits ? 14 : 255, fits ? 140 : 79, fits ? 122 : 31);
    p.text("Total: " + totalGB.toFixed(2) + " GB (" + (fits ? "fits budget" : "exceeds budget") + ")", padL, 42);

    p.fill(20, 24, 31);
    p.text("Weights: " + wGB.toFixed(2) + " GB   KV cache: " + kvGB.toFixed(2) + " GB   Runtime: " + rtGB.toFixed(2) + " GB", padL, 232);
    p.fill(36, 70, 216);
    p.text("Estimated decode ceiling (39 GB/s effective): " + tpsEff.toFixed(1) + " tokens/s", padL, 258);
    p.fill(110, 118, 129);
    p.text("Colors: cobalt = weights, teal = KV cache, muted = runtime overhead", padL, 286);
  };
}
```

## Why on-device serving feels different

Cloud servers batch dozens of users together so one weight read feeds many token predictions. On a phone or laptop, the batch size is usually one.

Inference splits into two phases. During **prefill**, the prompt tokens run in parallel, so the processor spends most of its effort doing matrix math (**compute-bound**). During **decode**, the model generates one token at a time and must read nearly all of its weights plus the stored **KV cache** (cached attention keys and values from earlier tokens) for every single token (**memory-bandwidth-bound**).

**Quantization** shrinks weights from 16-bit floats (FP16) down to 8-bit (INT8) or 4-bit (INT4) integers, typically adding a small overhead for per-group scaling factors. That solves two problems at once: smaller weights fit inside tight device RAM, and fewer bytes are read per generated token, directly raising decode speed. On top of memory and bandwidth, sustained runs on mobile hardware hit **thermal throttling** and battery limits, so runtimes target accelerators such as CPU vector units, mobile GPUs, or neural processing units (NPUs).

## Memory and decode speed formulas

Using decimal gigabytes ($1\text{ GB} = 10^9\text{ bytes}$) to match hardware datasheets, total device memory is:

$$
M_{\text{bytes}} = P \cdot \frac{q}{8} + 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot c \cdot b_{\text{kv}} + M_{\text{rt}}
$$

Here $P$ is the parameter count, $q$ is the effective bits per weight (including scale and zero-point metadata), $L$ is the number of transformer layers, $n_{\text{kv}}$ is the number of key-value heads per layer (reflecting grouped-query attention), $d_h$ is head dimension, $c$ is active context length in tokens, $b_{\text{kv}}$ is bytes per KV-cache element (2 for FP16), the factor $2$ covers both keys and values, and $M_{\text{rt}}$ is runtime and activation overhead.

Because single-user decode streams the weights $M_{\text{w}} = P \cdot (q/8)$ and active KV cache $M_{\text{kv}}$ once per generated token, the memory-bandwidth ceiling on generation speed is:

$$
\text{TPS}_{\max} = \frac{\eta \cdot B}{M_{\text{w}} + M_{\text{kv}}}
$$

Here $B$ is peak memory bandwidth in bytes per second and $\eta \in (0, 1]$ is the fraction of peak bandwidth actually achieved in practice.

## The worked example

Consider an illustrative 4-billion-parameter model ($P = 4 \times 10^9$) with $L = 32$ layers, $n_{\text{kv}} = 8$ KV heads, $d_h = 128$, FP16 KV cache ($b_{\text{kv}} = 2$), and runtime overhead $M_{\text{rt}} = 0.50\text{ GB}$. Each token adds $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$ bytes (128.0 KiB) to the KV cache.

Assume a device with a 6.0 GB usable RAM budget, peak memory bandwidth $B = 60\text{ GB/s}$, and achieved efficiency $\eta = 0.65$ (39.0 GB/s effective bandwidth). We use $q = 8.25$ bits for INT8 and $q = 4.5$ bits for INT4 to reflect group-scale metadata.

| Setting | Weights | KV cache | Total RAM | Fits 6.0 GB | Effective speed |
|---|---|---|---|---|---|
| FP16, 4,096 tokens | 8.000 GB | 0.537 GB | 9.037 GB | No | 4.57 tok/s |
| INT8 (8.25 bits), 4,096 tokens | 4.125 GB | 0.537 GB | 5.162 GB | Yes | 8.37 tok/s |
| INT4 (4.5 bits), 4,096 tokens | 2.250 GB | 0.537 GB | 3.287 GB | Yes | 13.99 tok/s |
| INT4 (4.5 bits), 32,768 tokens | 2.250 GB | 4.295 GB | 7.045 GB | No | 5.96 tok/s |

The FP16 and 32,768-token rows exceed the 6.0 GB budget, so their speeds are shown strictly as theoretical ceilings if more memory were available at the same bandwidth. At 4,096 tokens, INT4 fits comfortably with 2.713 GB to spare and reaches 13.99 tokens/s effective (21.53 tokens/s peak). Stretch the context to 32,768 tokens, however, and the FP16 KV cache alone grows to 4.295 GB, nearly double the INT4 weights, pushing the model out of memory and cutting the effective ceiling to 5.96 tokens/s.

## Code

This script reproduces the memory footprints, fit checks, and bandwidth ceilings above.

```python
GB = 1000 ** 3

P = 4_000_000_000
L, n_kv, d_h, b_kv = 32, 8, 128, 2
runtime_gb = 0.50
usable_ram_gb = 6.0
bw_gbps = 60.0
eta = 0.65
eff_bw = bw_gbps * eta

kv_per_token = 2 * L * n_kv * d_h * b_kv
print(f"KV per token: {kv_per_token:,} bytes ({kv_per_token / 1024:.1f} KiB)")
print(f"Effective bandwidth: {eff_bw:.2f} GB/s")

def evaluate(label, q_bits, ctx):
    w_gb = P * (q_bits / 8) / GB
    kv_gb = (kv_per_token * ctx) / GB
    total_gb = w_gb + kv_gb + runtime_gb
    active_gb = w_gb + kv_gb
    tps_peak = bw_gbps / active_gb
    tps_eff = eff_bw / active_gb
    fits = "yes" if total_gb <= usable_ram_gb else "no"
    print(f"{label:16s} | w: {w_gb:.3f} | kv: {kv_gb:.3f} | total: {total_gb:.3f} | fits: {fits:3s} | peak: {tps_peak:.2f} | eff: {tps_eff:.2f}")

evaluate("FP16 @ 4096", 16.0, 4096)
evaluate("INT8 @ 4096", 8.25, 4096)
evaluate("INT4 @ 4096", 4.5, 4096)
evaluate("INT4 @ 32768", 4.5, 32768)
```

## Where this shows up in LLMs

On-device models power offline writing tools, local coding assistants, and privacy-sensitive mobile features that keep user data off remote servers. Many products pair a small quantized local model with a cloud model via **hybrid routing**: simple tasks finish locally at near-zero marginal cost, while complex reasoning requests fall back to a larger remote model.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why is single-user token generation (decode) usually memory-bandwidth-bound on a laptop or phone?",
      "options": [
        "Prompt tokens cannot be processed in parallel",
        "The operating system disables CPU caches during inference",
        "Every generated token reads nearly all weights and the active KV cache from memory once",
        "Floating-point multiplication is slower than network requests"
      ],
      "answer": 2,
      "explain": "At batch size 1, each decode step performs very little arithmetic per byte loaded, so the speed of moving weights and the KV cache from RAM sets the ceiling."
    },
    {
      "q": "In the worked example, why does the INT4 model fail to fit the 6.0 GB budget when the context grows from 4,096 to 32,768 tokens?",
      "options": [
        "The FP16 KV cache grows to 4.295 GB, pushing total RAM to 7.045 GB",
        "Quantization switches automatically back to FP16 at long contexts",
        "The weight matrix doubles in size for longer prompts",
        "Runtime overhead grows by a factor of eight"
      ],
      "answer": 0,
      "explain": "Weights stay at 2.250 GB, but KV-cache bytes grow linearly with context length. At 32,768 tokens, 128.0 KiB per token totals 4.295 GB, exceeding the usable budget."
    },
    {
      "q": "Why did the worked example use 4.5 effective bits per weight for INT4 instead of exactly 4.0?",
      "options": [
        "INT4 models require storing full FP32 gradients on the device",
        "Group-wise quantization stores extra metadata such as scaling factors and zero points",
        "Tokenizers are always counted inside weight precision",
        "Key-value cache precision is added into the weight bit count"
      ],
      "answer": 1,
      "explain": "Real 4-bit quantized formats pack small per-group scales (and often zero points) alongside the quantized integers, raising the effective bits per weight slightly above 4."
    },
    {
      "q": "Which model change helps both memory fit and decode speed during long-context on-device generation?",
      "options": [
        "Increasing the number of transformer layers",
        "Disabling grouped-query attention so every head keeps its own KV tensors",
        "Raising batch size from 1 to 16 for a single local user",
        "Using fewer KV heads or quantizing the KV cache in addition to the weights"
      ],
      "answer": 3,
      "explain": "Reducing KV heads or KV-cache precision shrinks both the memory footprint and the bytes streamed on every decode step, directly lifting speed at long contexts."
    }
  ]
}
```
