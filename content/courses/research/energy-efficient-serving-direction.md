---
title: "Research direction: energy-efficient LLM serving"
summary: "Serving energy per token depends on batch utilization, memory bandwidth, and clock scaling, creating a direct trade-off with interactive latency."
---

Every decoded token reads the entire model's weights from memory, even for a single user. That leaves accelerators idling on memory bandwidth while burning static and dynamic power. **Energy-efficient serving** seeks to minimise joules per generated token without violating latency targets for interactive users.

Drag left and right across the plot below to vary **batch size** (from $1$ to $256$, log scale, illustrative 20B-parameter model). Watch energy per token (cobalt) plummet by more than two orders of magnitude as batch size amortizes weight reads, while the clock-capped setting ($f = 0.75$, teal) sits consistently lower across every operating point.

```p5
// @title Energy per token vs batch size (illustrative model)
// @height 340
// @caption Drag left and right to sweep batch size from 1 to 256 and compare baseline vs clock-capped energy.
function sketch(p, size) {
  var logB = Math.log(16);
  var wBytes = 40e9, flopsTok = 40e9, bwBase = 1000e9, peakBase = 200e12;
  var pStatic = 80.0, pDynMax = 320.0, gamma = 2.5;
  function energyPerTok(B, f) {
    var bw = bwBase * (0.4 + 0.6 * f);
    var tMem = wBytes / bw;
    var tComp = (B * flopsTok) / (peakBase * f);
    var tStep = Math.max(tMem, tComp);
    var util = Math.min(1.0, tComp / tStep);
    var pAvg = pStatic + pDynMax * Math.pow(f, gamma) * (0.45 + 0.55 * util);
    return { mj: ((pAvg * tStep) / B) * 1000.0, ms: tStep * 1000.0, watts: pAvg };
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width) {
      logB = p.constrain(p.map(p.mouseX, 44, p.width - 28, Math.log(1), Math.log(256)), Math.log(1), Math.log(256));
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var left = 64, right = p.width - 28, top = 52, bottom = p.height - 54;
    var lMin = Math.log(1), lMax = Math.log(256);
    var yMin = Math.log(40), yMax = Math.log(12000);
    function xFor(B) { return left + ((Math.log(B) - lMin) / (lMax - lMin)) * (right - left); }
    function yFor(e) { return bottom - ((Math.log(e) - yMin) / (yMax - yMin)) * (bottom - top); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    var yTicks = [50, 100, 500, 1000, 5000, 10000];
    var i;
    for (i = 0; i < yTicks.length; i++) { p.line(left, yFor(yTicks[i]), right, yFor(yTicks[i])); }
    var curves = [
      { f: 1.0, col: p.color(36, 70, 216) },
      { f: 0.75, col: p.color(14, 140, 122) }
    ];
    for (var ci = 0; ci < curves.length; ci++) {
      p.stroke(curves[ci].col);
      p.strokeWeight(2.5);
      p.noFill();
      p.beginShape();
      for (var s = 0; s <= 40; s++) {
        var bVal = Math.exp(lMin + (s / 40) * (lMax - lMin));
        p.vertex(xFor(bVal), yFor(energyPerTok(bVal, curves[ci].f).mj));
      }
      p.endShape();
    }
    var B = Math.max(1, Math.round(Math.exp(logB)));
    var e1 = energyPerTok(B, 1.0);
    var e2 = energyPerTok(B, 0.75);
    var cx = xFor(B);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1.5);
    p.line(cx, top, cx, bottom);
    p.noStroke();
    p.fill(255, 79, 31); p.circle(cx, yFor(e1.mj), 10);
    p.fill(14, 140, 122); p.circle(cx, yFor(e2.mj), 10);

    p.stroke(20, 24, 31);
    p.strokeWeight(1);
    p.line(left, bottom, right, bottom);
    p.line(left, top, left, bottom);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (i = 0; i < yTicks.length; i++) { p.text(yTicks[i], left - 8, yFor(yTicks[i])); }
    var xTicks = [1, 4, 16, 64, 256];
    p.textAlign(p.CENTER, p.TOP);
    for (i = 0; i < xTicks.length; i++) { p.text(xTicks[i], xFor(xTicks[i]), bottom + 6); }
    p.text("Batch size B (log scale, mJ/token on y-axis)", (left + right) / 2, bottom + 28);
    var saved = (1 - e2.mj / e1.mj) * 100;
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("B = " + B + "   f=1.0: " + e1.mj.toFixed(1) + " mJ (" + e1.ms.toFixed(1) + " ms)", left, 14);
    p.fill(14, 140, 122);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("f=0.75: " + e2.mj.toFixed(1) + " mJ (-" + saved.toFixed(1) + "%)", right, 14);
  };
}
```

## Existing work and established algorithms

This section distinguishes **published results** from **proposed ideas** and **unverified hypotheses**.

**Published results.** The roofline model (Williams, Waterman, and Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures", 2009) explains why small-batch LLM decoding stalls below peak FLOPs: each byte read from memory supports very little arithmetic. Speculative decoding (Leviathan, Kalman, and Matias, "Fast Inference from Transformers via Speculative Decoding", 2023) raises arithmetic intensity without altering the output distribution by verifying several draft tokens in parallel inside one forward pass.

In production systems, four established levers reduce energy per token:

- **Continuous batching**, which inserts new requests as soon as finished sequences leave, keeping hardware busy.
- **Dynamic voltage and frequency scaling (DVFS)**, which lowers core clocks to cut super-linear dynamic power.
- **Quantization and sparsity**, which shrink bytes moved per weight read.
- **Phase disaggregation**, which separates compute-heavy prefill from memory-bound decode onto differently tuned pools.

## Open problems and hypotheses

Aggressive clock caps save watts during quiet periods, yet slow down sudden traffic spikes and risk breaching time-to-first-token (TTFT) or inter-token latency (ITL) service goals. Software schedulers and hardware power governors still act mostly independently.

- **Proposed idea (unverified hypothesis):** Coupling a queue-aware continuous batcher with per-step DVFS targets could trim energy during slack windows while restoring peak clock only when predicted tail latency approaches the service limit.
- **Proposed idea (unverified hypothesis):** Adjusting speculative draft length based on live power headroom could cut joules per accepted token compared with a fixed draft length.
- **Open problem:** Accurate attribution of shared idle power, host CPU energy, and cooling overhead per tenant remains inconsistent across multi-tenant benchmarks.

## The formula

For one decode step of batch size $B$ running in time $T_{\text{step}}$ at scaled clock frequency $f \in (0, 1]$, a simplified analytical power and energy model is:

$$
P_{\text{avg}}(f, u) = P_{\text{static}} + P_{\text{dyn}} \, f^{\gamma} \big(a + (1 - a)\,u\big), \qquad E_{\text{tok}} = \frac{P_{\text{avg}}(f, u) \cdot T_{\text{step}}}{B}
$$

Here $P_{\text{static}}$ is idle power, $P_{\text{dyn}}$ is peak dynamic power at $f = 1$, $\gamma$ is the super-linear CMOS frequency exponent (set to $2.5$ as an illustration), $u \in [0, 1]$ is compute utilization ($T_{\text{comp}} / T_{\text{step}}$), $a$ is the utilization-independent share of dynamic power, and $E_{\text{tok}}$ is energy per generated token in joules.

## The worked example

The numbers below are illustrative and model a $20$B-parameter 16-bit model ($40$ GB weights read once per step, $40$ GFLOPs per token) on a single hypothetical accelerator ($1.0$ TB/s bandwidth, $200$ TFLOP/s peak compute, $P_{\text{static}} = 80$ W, $P_{\text{dyn}} = 320$ W, $a = 0.45$, $\gamma = 2.5$).

| Batch $B$ | Clock $f$ | Step time $T_{\text{step}}$ | Avg power | Energy/token | Throughput | Compute util |
|---|---|---|---|---|---|---|
| 1 | 1.0 | 40.0 ms | 224.9 W | 8,995.2 mJ | 25.0 tok/s | 0.005 |
| 16 | 1.0 | 40.0 ms | 238.1 W | 595.2 mJ | 400.0 tok/s | 0.08 |
| 64 | 1.0 | 40.0 ms | 280.3 W | 175.2 mJ | 1,600.0 tok/s | 0.32 |
| 256 | 1.0 | 51.2 ms | 400.0 W | 80.0 mJ | 5,000.0 tok/s | 1.0 |
| 64 | 0.75 | 47.06 ms (+17.6%) | 181.2 W | 133.27 mJ (-23.9%) | 1,360.0 tok/s | 0.363 |
| 256 | 0.75 | 68.27 ms (+33.3%) | 235.9 W | 62.9 mJ (-21.4%) | 3,750.0 tok/s | 1.0 |

Moving from $B = 1$ to $B = 256$ drops energy per token from $8{,}995.2$ mJ to $80.0$ mJ. Capping the clock to $f = 0.75$ at $B = 64$ raises step time by only $17.6\%$ (because memory scales less steeply than core clock) while saving $23.9\%$ energy per token.

## Code

This script reproduces every row in the table above.

```python
import numpy as np

# Illustrative single-GPU decode energy model (not a benchmark of a specific GPU)
weight_bytes = 40e9        # 40 GB weights read once per decode step
bw_base = 1000e9           # 1.0 TB/s memory bandwidth at f = 1.0
peak_flops_base = 200e12   # 200 TFLOP/s peak compute at f = 1.0
flops_per_token = 40e9     # 2 FLOPs per param for a 20B fp16 (40 GB) model

p_static = 80.0            # 80 W idle/static power
p_dyn_max = 320.0          # 320 W dynamic power at f = 1.0, full utilization
gamma = 2.5                # illustrative CMOS frequency exponent

def eval_point(batch, freq_scale):
    bw = bw_base * (0.4 + 0.6 * freq_scale)  # memory scales less strongly than core clock
    peak_flops = peak_flops_base * freq_scale
    total_flops = batch * flops_per_token
    t_mem = weight_bytes / bw
    t_comp = total_flops / peak_flops
    t_step = max(t_mem, t_comp)
    util = min(1.0, t_comp / t_step)
    # Mix memory/base dynamic power (0.45) and compute utilization dynamic power (0.55)
    p_dyn = p_dyn_max * (freq_scale ** gamma) * (0.45 + 0.55 * util)
    p_avg = p_static + p_dyn
    e_step_j = p_avg * t_step
    e_tok_mj = (e_step_j / batch) * 1000.0
    tok_per_s = batch / t_step
    return t_step * 1000.0, p_avg, e_tok_mj, tok_per_s, util

print("Baseline clock (f = 1.0):")
for B in [1, 4, 16, 64, 256]:
    ms, w, emj, tps, util = eval_point(B, 1.0)
    print(f"  B={B:>3}: t_step={round(ms, 2)} ms, P={round(w, 1)} W, E/tok={round(emj, 2)} mJ, tps={round(tps, 1)}, util={round(util, 3)}")

print("\nClock-capped (f = 0.75):")
for B in [16, 64, 256]:
    ms0, w0, e0, tps0, _ = eval_point(B, 1.0)
    ms1, w1, e1, tps1, util1 = eval_point(B, 0.75)
    e_save = (1.0 - e1 / e0) * 100.0
    lat_inc = (ms1 / ms0 - 1.0) * 100.0
    print(
        f"  B={B:>3}: t_step={round(ms1, 2)} ms (+{round(lat_inc, 1)}%), "
        f"P={round(w1, 1)} W, E/tok={round(e1, 2)} mJ ({round(e_save, 1)}% saved), "
        f"tps={round(tps1, 1)}, util={round(util1, 3)}"
    )
```

## Implementation, benchmarks, and reproducibility

Measure power directly from hardware telemetry counters at steady temperature after a multi-second warmup, because cold silicon draws less leakage power. Report **joules per output token**, **tokens per second per watt**, **p95 TTFT**, **p95 ITL**, ambient room temperature, clock lock settings, and idle baseline power. Subtracting idle power hides real datacenter cost, so always publish total system power alongside accelerator power. Promising contributions include latency-constrained DVFS controllers, carbon-aware request routing, and validated power models covering KV-cache growth.

## Where this shows up in LLMs

Large inference fleets spend much of their operating budget on electricity and cooling capacity. Understanding the gap between memory-bound low-batch decode and compute-bound batching explains why serving engines push batch sizes up and tune power limits differently for prefill and decode pools. When a model serves interactive users at low concurrency, batch size often cannot grow freely, so combining clock scaling with shorter speculative verification rounds or smaller quantized weights becomes the practical route to lower energy per token without missing latency targets.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the illustrative model at f = 1.0, why does energy per token drop from 8,995.2 mJ at B = 1 to 175.2 mJ at B = 64 while step time stays fixed at 40.0 ms?",
      "options": [
        "Static power becomes zero at B = 64",
        "The model switches to 4-bit weights automatically",
        "Reading the 40 GB weights once per step is amortized across 64 tokens instead of 1",
        "Memory bandwidth increases by 64x"
      ],
      "answer": 2,
      "explain": "At B <= 64 the step stays memory-bound at 40.0 ms, so power rises modestly (224.9 W to 280.3 W) while output tokens jump 64x."
    },
    {
      "q": "Why did capping the clock to f = 0.75 save 23.9% energy per token at B = 64 with only a 17.6% latency increase?",
      "options": [
        "Dynamic power scales super-linearly with frequency while memory-bound latency scales more gently",
        "Clock capping skips transformer layers",
        "Compute utilization drops to zero",
        "Latency never depends on clock frequency"
      ],
      "answer": 0,
      "explain": "Lowering f reduces dynamic power sharply via the exponent gamma = 2.5, while the memory-bound step grows from 40.0 ms to 47.06 ms."
    },
    {
      "q": "Which of the following should be logged for reproducible energy-serving experiments?",
      "options": [
        "Only final accuracy on a short quiz",
        "Thermal warmup state, clock caps, idle power, and p95 latency alongside joules per token",
        "Only peak theoretical FLOPs from a spec sheet",
        "Only the batch size at midnight"
      ],
      "answer": 1,
      "explain": "Power depends heavily on temperature, clock settings, and static draw; reporting energy without matching latency percentiles makes trade-offs impossible to compare."
    },
    {
      "q": "Which statement in this lesson is a proposed idea rather than an established serving technique?",
      "options": [
        "Continuous batching admits new requests as running sequences finish",
        "Speculative decoding verifies multiple draft tokens in parallel",
        "Phase disaggregation separates prefill and decode pools",
        "Adjusting speculative draft length based on live power headroom to lower joules per accepted token"
      ],
      "answer": 3,
      "explain": "Power-aware draft-length control is marked explicitly as an unverified hypothesis, whereas continuous batching, speculative decoding, and phase disaggregation are established methods."
    }
  ]
}
```
