---
title: "Research direction: hardware-aware architecture"
summary: "Parameter count and FLOPs poorly predict LLM speed, so hardware-aware architecture aligns layer shapes, KV cache size, and tiling with silicon limits."
---

Two language models with nearly identical parameter counts and FLOP budgets can run at very different speeds on the same chip. During decoding, reading weights and the key-value (KV) cache from high-bandwidth memory (HBM) stalls arithmetic units long before they reach peak throughput. **Hardware-aware architecture** designs layer depth, width, attention-head layout, and tensor dimensions directly around the target accelerator's memory hierarchy and tile sizes.

Drag left and right across the chart below to vary **context length $L$** from $1{,}024$ to $16{,}384$ tokens (batch $B = 16$, 16-bit weights, illustrative compute-heavy Device X with $200$ TFLOP/s and $1.0$ TB/s HBM). Watch the three GQA-8 shapes stay close at short contexts, then spread apart sharply as KV-cache reads take over.

```p5
// @title Decode latency across four model shapes
// @height 340
// @caption Drag left and right to sweep context length L from 1,024 to 16,384 tokens on Device X.
function sketch(p, size) {
  var L = 8192;
  var B = 16;
  var bw = 1.0e12;
  var peak = 200e12;
  var shapes = [
    { name: "Deep-narrow", sub: "48L GQA-8", nL: 48, d: 3072, nQ: 24, nKV: 8, dFF: 10112, col: [36, 70, 216] },
    { name: "Balanced", sub: "32L MHA-32", nL: 32, d: 4096, nQ: 32, nKV: 32, dFF: 11008, col: [255, 79, 31] },
    { name: "Balanced", sub: "32L GQA-8", nL: 32, d: 4096, nQ: 32, nKV: 8, dFF: 11008, col: [14, 140, 122] },
    { name: "Wide-shallow", sub: "20L GQA-8", nL: 20, d: 5120, nQ: 40, nKV: 8, dFF: 14336, col: [110, 118, 129] }
  ];
  function stepMs(s, ctx) {
    var dH = 128;
    var attnP = s.d * (2 * s.nQ * dH + 2 * s.nKV * dH);
    var mlpP = 3 * s.d * s.dFF;
    var params = s.nL * (attnP + mlpP);
    var bytes = params * 2 + B * s.nL * 2 * s.nKV * dH * ctx * 2;
    var flops = 2 * B * params + 4 * B * s.nL * s.nQ * dH * ctx;
    return {
      ms: Math.max(bytes / bw, flops / peak) * 1000,
      ai: flops / bytes,
      kvGB: (B * s.nL * 2 * s.nKV * dH * ctx * 2) / 1e9
    };
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width) {
      var raw = p.map(p.mouseX, 40, p.width - 30, 1024, 16384);
      L = p.constrain(Math.round(raw / 256) * 256, 1024, 16384);
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var left = 64, right = p.width - 24, top = 50, bottom = p.height - 60;
    var maxMs = 160;
    function yFor(v) { return bottom - (Math.min(v, maxMs) / maxMs) * (bottom - top); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    var g;
    for (g = 0; g <= maxMs; g += 40) { p.line(left, yFor(g), right, yFor(g)); }
    var slotW = (right - left) / shapes.length;
    var barW = Math.min(82, slotW * 0.56);
    var i;
    for (i = 0; i < shapes.length; i++) {
      var s = shapes[i];
      var res = stepMs(s, L);
      var cx = left + slotW * (i + 0.5);
      p.noStroke();
      p.fill(s.col[0], s.col[1], s.col[2]);
      p.rect(cx - barW / 2, yFor(res.ms), barW, bottom - yFor(res.ms), 3);
      p.fill(20, 24, 31);
      p.textSize(13);
      p.textAlign(p.CENTER, p.BOTTOM);
      var lbl = res.ms > maxMs ? res.ms.toFixed(0) + "+" : res.ms.toFixed(1) + " ms";
      p.text(lbl, cx, Math.max(top + 14, yFor(res.ms) - 5));
      p.textAlign(p.CENTER, p.TOP);
      p.text(s.name, cx, bottom + 8);
      p.fill(110, 118, 129);
      p.text(s.sub, cx, bottom + 26);
    }
    p.stroke(20, 24, 31);
    p.strokeWeight(1);
    p.line(left, bottom, right, bottom);
    p.line(left, top, left, bottom);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= maxMs; g += 40) { p.text(g, left - 8, yFor(g)); }
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Context L = " + L.toLocaleString() + " tokens (B = 16, fp16)", left, 14);
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("Illustrative decode step time (ms)", right, 14);
  };
}
```

## Existing work and established algorithms

This section separates **published results** from **proposed ideas** and **unverified hypotheses**.

**Published results.** The roofline model (Williams, Waterman, and Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures", 2009) connects kernel speed to **arithmetic intensity**: floating-point operations per byte moved from memory. Kernels below the hardware ridge point (peak FLOP/s divided by memory bandwidth) stall on memory traffic. FlashAttention (Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", 2022) proved that keeping intermediate attention tiles in fast on-chip SRAM slashes HBM traffic without changing the math. Grouped-query attention (Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints", 2023) cuts KV-cache size by sharing key and value heads across groups of query heads.

Three standard hardware-aware design practices appear across modern models:

- **KV-head sharing**, which shrinks decode memory traffic and allows larger batches.
- **Dimension alignment**, which picks hidden sizes divisible by matrix-core tile widths (often $64$ or $128$) to avoid zero-padding waste.
- **Width-over-depth balancing**, which trades fewer sequential layers for wider parallel matrix multiplications and smaller per-token KV state.

## Open problems and hypotheses

Most scaling laws still optimize validation loss as a function of parameters or training FLOPs. They ignore interconnect latency, SRAM capacity, KV-cache footprint, and the gap between prefill (compute-bound) and decode (memory-bound).

- **Proposed idea (unverified hypothesis):** Replacing FLOP-normalized scaling fits with hardware-cost-normalized Pareto frontiers (loss per millisecond on a target chip class) could shift optimal depth-to-width ratios significantly shallower for long-context serving.
- **Proposed idea (unverified hypothesis):** Co-searching hybrid blocks (mixing fewer full-attention layers with cheap local or linear layers) against a fixed SRAM and network budget could match dense quality while raising arithmetic intensity on low-bandwidth accelerators.
- **Open problem:** Portable architectures remain hard to find because a shape tuned for a high-bandwidth accelerator can lose speed when deployed on a compute-heavy chip or a mobile processor with tighter SRAM.

## The formula

For a decode step processing batch $B$ at context length $L$, let $F$ be total FLOPs and $M$ be total bytes transferred (weights plus KV cache). Given accelerator peak compute $P_{\text{peak}}$ and memory bandwidth $\beta$, the roofline latency is:

$$
I = \frac{F}{M}, \qquad R = \frac{P_{\text{peak}}}{\beta}, \qquad T_{\text{step}} = \max\!\left(\frac{F}{P_{\text{peak}}},\; \frac{M}{\beta}\right)
$$

Here $I$ is arithmetic intensity (FLOPs per byte), $R$ is the hardware ridge point (FLOPs per byte), and $T_{\text{step}}$ is the lower-bound step time. When $I < R$, the workload is memory-bound and extra FLOPs cost nearly zero extra time; when $I > R$, it is compute-bound.

For matrix dimensions misaligned with a hardware tile width $k_{\text{tile}}$, padded compute waste is:

$$
\text{waste} = \frac{\lceil d / k_{\text{tile}} \rceil \cdot k_{\text{tile}} - d}{d}
$$

## The worked example

The numbers below are illustrative for four 16-bit SwiGLU architectures ($d_{\text{head}} = 128$, ignoring embeddings and norms) evaluated at decode batch $B = 16$, context $L = 8{,}192$, and prefill $B = 1, S = 4{,}096$. Device X is compute-heavy ($200$ TFLOP/s, $1.0$ TB/s, $R = 200$ FLOP/B). Device Y is high-bandwidth ($120$ TFLOP/s, $2.4$ TB/s, $R = 50$ FLOP/B).

| Architecture | Params | KV cache | AI (decode) | DevX decode | DevY decode | DevX prefill |
|---|---|---|---|---|---|---|
| Deep-narrow GQA-8 (48L, $d{=}3072$) | 5.68B | 25.77 GB | 7.0 F/B | 37.13 ms | 15.47 ms | 257.4 ms |
| Balanced MHA-32 (32L, $d{=}4096$) | 6.48B | 68.72 GB | 3.4 F/B | 81.67 ms | 34.03 ms | 287.2 ms |
| Balanced GQA-8 (32L, $d{=}4096$) | 5.67B | 17.18 GB | 8.8 F/B | 28.52 ms | 11.88 ms | 254.3 ms |
| Wide-shallow GQA-8 (20L, $d{=}5120$) | 5.66B | 10.74 GB | 10.6 F/B | 22.06 ms | 9.19 ms | 249.1 ms |

The three GQA-8 models stay within $0.35\%$ of the same parameter count ($5.66$B to $5.68$B) and within $3.3\%$ of the same prefill time ($249.1$ to $257.4$ ms), yet decode latency drops $1.68\times$ from deep-narrow ($37.13$ ms) to wide-shallow ($22.06$ ms) on Device X because fewer layers mean a much smaller KV cache ($10.74$ GB versus $25.77$ GB). Balanced MHA-32 holds only $14\%$ more parameters than Balanced GQA-8 but runs $2.86\times$ slower during decode ($81.67$ ms versus $28.52$ ms). For tile alignment at $k_{\text{tile}} = 128$, picking $d_{\text{ff}} = 11{,}009$ instead of $11{,}008$ forces padding to $11{,}136$, wasting $1.15\%$ compute for a single extra column.

## Code

This script reproduces every row in the table above and the tile-alignment check.

```python
import numpy as np

d_head, b, L, B, tile_k = 128, 2, 8192, 16, 128
archs = [
    ("Deep-narrow GQA-8",  48, 3072, 24, 8,  10112),
    ("Balanced MHA-32",    32, 4096, 32, 32, 11008),
    ("Balanced GQA-8",     32, 4096, 32, 8,  11008),
    ("Wide-shallow GQA-8", 20, 5120, 40, 8,  14336),
]
devices = [("DevX (R=200)", 200e12, 1.0e12), ("DevY (R=50)", 120e12, 2.4e12)]

for name, n_l, d, n_q, n_kv, d_ff in archs:
    params = n_l * (d * (2 * n_q * d_head + 2 * n_kv * d_head) + 3 * d * d_ff)
    w_bytes = params * b
    kv_bytes = B * n_l * 2 * n_kv * d_head * L * b
    tot_b = w_bytes + kv_bytes
    flops = 2 * B * params + 4 * B * n_l * n_q * d_head * L
    print(f"{name:19s} | P={params/1e9:.2f}B | KV={kv_bytes/1e9:.2f}GB | AI={flops/tot_b:.1f} F/B")
    for dname, peak, bw in devices:
        step = max(tot_b / bw, flops / peak) * 1000.0
        util = ((flops / peak) / (step / 1000.0)) * 100.0
        print(f"   {dname}: step={step:.2f} ms, cmp_util={util:.1f}%")

S = 4096
print("\nPrefill (B=1, S=4096, DevX):")
for name, n_l, d, n_q, n_kv, d_ff in archs:
    params = n_l * (d * (2 * n_q * d_head + 2 * n_kv * d_head) + 3 * d * d_ff)
    tot_b = params * b + n_l * 2 * n_kv * d_head * S * b
    flops = 2 * S * params + 2 * n_l * n_q * d_head * S * S
    print(f"  {name:19s} | AI={flops/tot_b:.1f} F/B | step={max(tot_b/1e12, flops/200e12)*1000:.1f} ms")

print("\nTile alignment (tile=128):")
for d_ff_t in [10112, 11008, 11009, 10900]:
    pad = int(np.ceil(d_ff_t / tile_k)) * tile_k
    print(f"  d_ff={d_ff_t} -> padded={pad} (+{(pad-d_ff_t)/d_ff_t*100:.2f}%)")
```

## Implementation, benchmarks, and reproducibility

Always evaluate candidate shapes with real kernels after warmup, not roofline estimates alone, because kernel launch overhead and tensor-core occupancy distort deep-narrow stacks. Report **validation loss**, **tokens per second**, **p95 decode latency**, **prefill latency**, **peak memory**, **precision**, and exact tensor shapes. Compare architectures at matched *wall-clock training budget* and matched *inference latency* on at least two hardware classes with different ridge points.

## Where this shows up in LLMs

Production LLM families routinely choose GQA head ratios, tile-aligned MLP widths, and shallower-wider layer counts specifically so models fit target accelerator memory and hit high throughput during long-context serving. Knowing where the roofline sits tells you whether a new layer idea actually saves wall-clock time or only trims FLOPs that were never the bottleneck.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why did Wide-shallow GQA-8 decode 1.68x faster than Deep-narrow GQA-8 despite having nearly the same parameter count?",
      "options": [
        "It uses 4-bit quantization automatically",
        "Its 20 layers store a much smaller KV cache (10.74 GB vs 25.77 GB), slashing memory reads per step",
        "Device X cannot execute 48 sequential layers",
        "It skips the MLP block during decoding"
      ],
      "answer": 1,
      "explain": "At B = 16 and L = 8,192, decode is strongly memory-bound. Both models read about 11.3 GB of weights, but fewer layers shrink the KV cache read by more than half."
    },
    {
      "q": "What happens when a workload's arithmetic intensity sits far below the hardware ridge point?",
      "options": [
        "Compute units reach 100% utilization",
        "Reducing FLOPs alone always speeds up runtime proportionally",
        "Runtime is limited by memory bandwidth, so reducing bytes moved matters most",
        "The model becomes numerically unstable"
      ],
      "answer": 2,
      "explain": "When I < R, step time equals M / beta. Shaving arithmetic operations that do not reduce weight or KV bytes leaves latency nearly unchanged."
    },
    {
      "q": "On a 128-wide hardware tile, how much compute is wasted by padding d_ff = 11,009?",
      "options": ["1.15%", "0.00%", "0.99%", "12.80%"],
      "answer": 0,
      "explain": "Rounding 11,009 up to the next multiple of 128 gives 11,136, adding 127 padded elements: 127 / 11,009 = 1.15%. The 0.99% value corresponds to d_ff = 10,900."
    },
    {
      "q": "Which claim in this lesson is a proposed hypothesis rather than an established result?",
      "options": [
        "GQA reduces KV cache size relative to MHA",
        "Roofline latency equals max(F / P_peak, M / beta)",
        "Misaligned dimensions can force padding on tiled matrix units",
        "Co-searching hybrid attention layers for fixed SRAM and network budgets could match dense quality with higher arithmetic intensity"
      ],
      "answer": 3,
      "explain": "Co-searching hybrid blocks against silicon budgets is framed explicitly as an unverified hypothesis, whereas GQA, the roofline bound, and tile padding are established facts."
    }
  ]
}
```
