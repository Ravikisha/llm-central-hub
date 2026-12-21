---
title: "Research direction: inference cost prediction"
summary: "Predicting LLM serving latency and cost requires modelling both memory-bound decode and compute-bound prefill rather than assuming linear per-token pricing."
---

Estimating serving cost by multiplying token count by a single constant fails sharply in practice. One decode token at batch size $1$ can take nearly as long as $128$ tokens generated together because reading weights dominates runtime. **Inference cost prediction** builds analytical and learned models that forecast latency, throughput, and hardware cost before deploying a model or changing batch policy.

Drag left and right across the **roofline plot** below to move **arithmetic intensity** (FLOPs per byte moved from memory, log scale) for an illustrative accelerator ($300$ TFLOP/s peak compute, $1.5$ TB/s memory bandwidth). Below the ridge point of $200$ FLOP/byte, attained throughput climbs linearly along the memory slope; above it, compute saturates at the flat roof.

```p5
// @title Accelerator roofline and operating regimes
// @height 340
// @caption Drag left and right to move arithmetic intensity across the ridge point (200 FLOP/byte).
function sketch(p, size) {
  var logI = Math.log(32);
  var peakTF = 300.0;
  var bwTB = 1.5; // TB/s -> FLOP/byte * TB/s = TFLOP/s
  var ridge = peakTF / bwTB; // 200
  function attained(I) { return Math.min(peakTF, bwTB * I); }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width) {
      logI = p.constrain(p.map(p.mouseX, 44, p.width - 28, Math.log(1), Math.log(1024)), Math.log(1), Math.log(1024));
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var left = 64, right = p.width - 28, top = 54, bottom = p.height - 54;
    var xMin = Math.log(1), xMax = Math.log(1024);
    var yMin = Math.log(1), yMax = Math.log(500);
    function xFor(I) { return left + ((Math.log(I) - xMin) / (xMax - xMin)) * (right - left); }
    function yFor(R) { return bottom - ((Math.log(R) - yMin) / (yMax - yMin)) * (bottom - top); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    var yTicks = [1, 10, 50, 100, 300];
    var i;
    for (i = 0; i < yTicks.length; i++) { p.line(left, yFor(yTicks[i]), right, yFor(yTicks[i])); }
    var xTicks = [1, 8, 32, 128, 200, 512, 1024];
    for (i = 0; i < xTicks.length; i++) { p.line(xFor(xTicks[i]), top, xFor(xTicks[i]), bottom); }

    // Roofline curve
    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    p.line(xFor(1), yFor(attained(1)), xFor(ridge), yFor(peakTF));
    p.line(xFor(ridge), yFor(peakTF), xFor(1024), yFor(peakTF));

    // Ridge point marker
    p.stroke(14, 140, 122);
    p.strokeWeight(1.5);
    for (var y = yFor(peakTF); y < bottom; y += 10) {
      p.line(xFor(ridge), y, xFor(ridge), Math.min(y + 5, bottom));
    }

    var I = Math.exp(logI);
    var R = attained(I);
    var cx = xFor(I), cy = yFor(R);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(cx, cy, 11);
    p.fill(14, 140, 122);
    p.circle(xFor(ridge), yFor(peakTF), 8);

    p.stroke(20, 24, 31);
    p.strokeWeight(1);
    p.line(left, bottom, right, bottom);
    p.line(left, top, left, bottom);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (i = 0; i < yTicks.length; i++) { p.text(yTicks[i], left - 8, yFor(yTicks[i])); }
    p.textAlign(p.CENTER, p.TOP);
    for (i = 0; i < xTicks.length; i++) { p.text(xTicks[i], xFor(xTicks[i]), bottom + 6); }
    p.text("Arithmetic intensity I (FLOPs/byte, log scale)", (left + right) / 2, bottom + 28);
    var regime = I < ridge ? "memory-bound" : "compute-bound";
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("I = " + I.toFixed(1) + " F/B   R = " + R.toFixed(1) + " TFLOP/s", left, 14);
    p.fill(I < ridge ? p.color(255, 79, 31) : p.color(14, 140, 122));
    p.textAlign(p.RIGHT, p.TOP);
    p.text("Regime: " + regime, right, 14);
    p.fill(14, 140, 122);
    p.textAlign(p.CENTER, p.BOTTOM);
    p.text("ridge 200", xFor(ridge), yFor(peakTF) - 8);
  };
}
```

## Existing work and established algorithms

This section distinguishes **published results** from **proposed ideas** and **unverified hypotheses**.

**Published results.** Two classical analytical results anchor cost prediction. The roofline model (Williams, Waterman, and Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures", 2009) bounds attainable compute throughput by the tighter of memory bandwidth and peak arithmetic rate. Little's Law (Little, "A Proof for the Queuing Formula: L = λW", 1961) links mean concurrency $L$, request arrival rate $\lambda$, and mean residence time $W$.

Modern serving predictors combine three established approaches:

- **Analytical operator models**, which sum roofline times plus fixed launch overhead per layer.
- **Regression or gradient-boosted predictors**, which fit measured latencies on small calibration sweeps.
- **Discrete-event simulators**, which replay request arrivals and continuous batching queues to estimate tail latency and GPU count.

## Open problems and hypotheses

Pure roofline formulas ignore kernel-launch overhead, tensor-core tile rounding, network collectives, and allocator fragmentation. Conversely, black-box regressors fail when extrapolating to unseen sequence lengths, quantization formats, or new accelerator generations.

- **Proposed idea (unverified hypothesis):** Grey-box models that fit a small residual correction on top of analytical roofline predictions could extrapolate to unseen batch sizes and context lengths using far fewer profiling runs than pure black-box training.
- **Proposed idea (unverified hypothesis):** Predicting latency distributions (quantiles) rather than single means could cut over-provisioning waste when sizing clusters for strict p99 latency targets.
- **Open problem:** Multi-tenant interference from shared memory bandwidth and interconnect congestion makes single-request cost models systematically optimistic under mixed traffic.

## The formula

For arithmetic intensity $I = F / D$ (operations $F$ divided by bytes moved $D$), accelerator peak compute $P_{\text{peak}}$, and memory bandwidth $B_{\text{mem}}$, the roofline bound, ridge point, Little's Law concurrency, and mean absolute percentage error (MAPE) across $m$ test points are:

$$
R(I) = \min\!\big(P_{\text{peak}}, \, B_{\text{mem}} \cdot I\big), \qquad I^* = \frac{P_{\text{peak}}}{B_{\text{mem}}}, \qquad L = \lambda W, \qquad \text{MAPE} = \frac{100}{m} \sum_{i=1}^{m} \left|\frac{\hat{y}_i - y_i}{y_i}\right|
$$

Here $R(I)$ is the upper-bound rate in FLOP/s, $I^*$ is the ridge point dividing memory-bound from compute-bound regimes, $\hat{y}_i$ is predicted latency, and $y_i$ is measured latency.

## The worked example

The numbers below are illustrative. Take a hypothetical accelerator with $P_{\text{peak}} = 300$ TFLOP/s and $B_{\text{mem}} = 1{,}500$ GB/s ($I^* = 200.0$ FLOP/byte), running a $14$ GB 16-bit model ($14 \times 10^9$ FLOPs per token). Synthetic observed times add $0.8$ ms of fixed launch overhead and small uniform jitter ($\pm 3\%$, seed `0`).

| Operating point | Intensity $I$ | Attained $R$ | Roofline $T_{\text{roof}}$ | Observed $T_{\text{obs}}$ | Regime |
|---|---|---|---|---|---|
| decode $B=1$ | 1.0 F/B | 1.5 TF/s | 9.33 ms | 10.22 ms | memory-bound |
| decode $B=8$ | 8.0 F/B | 12.0 TF/s | 9.33 ms | 9.99 ms | memory-bound |
| decode $B=32$ | 32.0 F/B | 48.0 TF/s | 9.33 ms | 9.85 ms | memory-bound |
| decode $B=128$ | 128.0 F/B | 192.0 TF/s | 9.33 ms | 9.84 ms | memory-bound |
| prefill $n=512$ | 512.0 F/B | 300.0 TF/s | 23.89 ms | 25.16 ms | compute-bound |
| prefill $n=1024$ | 1,024.0 F/B | 300.0 TF/s | 47.79 ms | 49.79 ms | compute-bound |

A naive linear-in-tokens baseline calibrated on `prefill n=1024` predicts `0.049 ms` at `decode B=1` against `10.22 ms` observed, yielding **52.9% MAPE**. Adding no fitted parameters, the bare roofline cuts MAPE to **5.8%**. Adding the $0.8$ ms fixed launch term lowers error further to **2.0% MAPE**. Separately, if mean arrival rate is $\lambda = 12.5$ req/s and mean latency is $W = 0.8$ s, Little's Law requires $L = 10.0$ concurrent active requests.

## Code

This script reproduces the roofline table, error metrics, and Little's Law calculation.

```python
import numpy as np

rng = np.random.default_rng(0)

# Illustrative accelerator roofline
peak_flops = 300e12       # 300 TFLOP/s
bw_mem = 1500e9           # 1.5 TB/s
ridge_point = peak_flops / bw_mem  # FLOPs / byte

# Illustrative 7B fp16 model (~14 GB weights, 14e9 FLOPs per token)
weight_bytes = 14e9
flops_per_tok = 14e9

print("ridge_point_flops_per_byte:", round(ridge_point, 1))

# Operating points: (label, tokens_in_step)
# For decode step, tokens_in_step = batch size B; weights are read once.
points = [
    ("decode B=1", 1),
    ("decode B=8", 8),
    ("decode B=32", 32),
    ("decode B=128", 128),
    ("prefill n=512", 512),
    ("prefill n=1024", 1024),
]

# Roofline prediction + synthetic observed latency (with fixed launch overhead + small noise)
overhead_ms = 0.8
labels = []
obs_ms = []
roof_ms = []

for name, k in points:
    flops = k * flops_per_tok
    intensity = flops / weight_bytes
    attained = min(peak_flops, bw_mem * intensity)
    t_roof_ms = (flops / attained) * 1000.0
    # Synthetic ground truth adds fixed launch overhead and ±3% measurement noise
    noise = 1.0 + rng.uniform(-0.03, 0.03)
    t_obs_ms = (t_roof_ms + overhead_ms) * noise
    labels.append(name)
    obs_ms.append(t_obs_ms)
    roof_ms.append(t_roof_ms)
    regime = "memory-bound" if intensity < ridge_point else "compute-bound"
    print(
        f"  {name:>14}: I={round(intensity, 1):>6} F/B, R={round(attained/1e12, 1):>5} TF/s, "
        f"roof={round(t_roof_ms, 2):>5} ms, obs={round(t_obs_ms, 2):>5} ms ({regime})"
    )

obs_ms = np.array(obs_ms)
roof_ms = np.array(roof_ms)

# Naive linear-in-tokens baseline calibrated solely on prefill n=1024
ms_per_tok_naive = obs_ms[-1] / 1024.0
naive_ms = np.array([k * ms_per_tok_naive for _, k in points])

# MAPE calculation
mape_naive = float(np.mean(np.abs(naive_ms - obs_ms) / obs_ms) * 100.0)
mape_roof = float(np.mean(np.abs(roof_ms - obs_ms) / obs_ms) * 100.0)

# Little's Law illustration: target latency W = 0.8 s, arrival rate lambda = 12.5 req/s
lam = 12.5
W = 0.8
L = lam * W

print("\nMAPE naive_linear:", round(mape_naive, 1), "%")
print("MAPE roofline_no_overhead:", round(mape_roof, 1), "%")
print("naive_pred B=1 ms:", round(float(naive_ms[0]), 3), "vs obs:", round(float(obs_ms[0]), 2))
print("roof_plus_oh MAPE:", round(float(np.mean(np.abs((roof_ms + overhead_ms) - obs_ms) / obs_ms) * 100.0), 1), "%")
print("littles_law concurrency L:", round(L, 1))
```

## Implementation, benchmarks, and reproducibility

Split evaluation data by **extrapolation regime**: train on short lengths or small batches, then test on longer prompts and larger batches so overfitting shows immediately. Report **MAPE**, **p95 absolute relative error**, **profiling budget (number of runs needed)**, and **bias by regime** (memory-bound versus compute-bound). Record exact accelerator model, software stack, dtype, batching mode, and warm-up count. Strong research contributions include grey-box cross-GPU predictors, quantile latency estimators, and open trace-calibrated serving simulators.

## Where this shows up in LLMs

Capacity planners, cloud routers, and autoscalers rely on cost predictors to pick GPU counts, compare quantization options, and set token pricing tiers without running expensive full-scale load tests for every candidate configuration. Getting the memory-bound versus compute-bound boundary right prevents two common mistakes: under-provisioning GPUs for interactive low-batch decode traffic, and overpaying for idle compute headroom on workloads that only saturate bandwidth.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example (300 TFLOP/s peak, 1,500 GB/s bandwidth), what is the ridge point dividing memory-bound and compute-bound regimes?",
      "options": ["20.0 FLOP/byte", "200.0 FLOP/byte", "512.0 FLOP/byte", "1,500.0 FLOP/byte"],
      "answer": 1,
      "explain": "I* = P_peak / B_mem = 300e12 / 1500e9 = 200.0 FLOP/byte. Below 200 F/B, memory bandwidth limits speed; above it, compute limits speed."
    },
    {
      "q": "Why did the naive linear-in-tokens baseline suffer 52.9% MAPE across the six operating points?",
      "options": [
        "It divided by batch size twice",
        "It ignored Little's Law",
        "Calibrated on compute-bound prefill, it missed that low-batch decode stays flat near 9.33 ms due to weight reads",
        "It used 32-bit floats instead of 16-bit floats"
      ],
      "answer": 2,
      "explain": "Linear scaling predicted 0.049 ms for decode B=1 when reading 14 GB of weights takes over 9 ms plus overhead (10.22 ms observed)."
    },
    {
      "q": "Using Little's Law (L = lambda * W), what mean concurrency is required for 12.5 requests per second at 0.8 s average residence time?",
      "options": ["10.0 requests", "15.6 requests", "12.5 requests", "0.8 requests"],
      "answer": 0,
      "explain": "L = 12.5 * 0.8 = 10.0 active requests in the system on average."
    },
    {
      "q": "Why should cost predictors be tested on unseen batch sizes and context lengths rather than random train-test splits?",
      "options": [
        "Random splits double the GPU memory",
        "Extrapolation splits reveal whether the model captures physical bottlenecks instead of interpolating a lookup table",
        "MAPE is undefined on random splits",
        "Hardware bandwidth changes only during random splits"
      ],
      "answer": 1,
      "explain": "Capacity planning asks what happens at larger batches or longer prompts than profiled, so interpolation scores hide poor extrapolation."
    }
  ]
}
```
