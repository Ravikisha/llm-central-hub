---
title: "Profiling GPU kernels"
summary: "Compare a kernel's time, achieved bandwidth and FLOPs per second against the hardware roofline to see whether it is memory-bound or compute-bound."
---

Optimising a GPU kernel without measuring it is guesswork. If a kernel spends almost all its time waiting for bytes from HBM, making its arithmetic shorter changes nothing. Profiling replaces guesses with two questions: how fast did the kernel actually run, and which hardware limit did it run into?

Drag left and right across the chart below to move the orange dot along an **illustrative roofline** (peak compute 100 TFLOP/s, peak bandwidth 2.0 TB/s). Both axes use a log scale. On the sloped left side, memory bandwidth caps speed; on the flat right side, compute caps speed.

```p5
// @title Roofline explorer (illustrative GPU peaks)
// @height 340
// @caption Drag left and right to change arithmetic intensity from 1 to 1,000 FLOPs/byte. Watch the regime switch at the ridge point (50 FLOPs/byte).
function sketch(p, size) {
  var ai = 10;
  var peakComp = 100;
  var peakBW = 2.0;
  var ridge = peakComp / peakBW;

  function setAI() {
    var L = 64, R = p.width - 28;
    var logI = p.constrain(p.map(p.mouseX, L, R, 0, 3), 0, 3);
    ai = Math.pow(10, logI);
  }

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = setAI;
  p.mouseDragged = setAI;

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 64, R = p.width - 28, T = 36, B = p.height - 54;
    var maxLogY = Math.log10(400);

    function X(val) { return L + (Math.log10(val) / 3) * (R - L); }
    function Y(val) { return B - (Math.log10(val) / maxLogY) * (B - T); }

    // Grid lines
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    var xTicks = [1, 10, 100, 1000];
    for (var i = 0; i < xTicks.length; i++) {
      p.line(X(xTicks[i]), T, X(xTicks[i]), B);
    }
    var yTicks = [1, 10, 100];
    for (var j = 0; j < yTicks.length; j++) {
      p.line(L, Y(yTicks[j]), R, Y(yTicks[j]));
    }

    // Axes
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    // Tick labels
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.CENTER, p.TOP);
    for (i = 0; i < xTicks.length; i++) {
      p.text(xTicks[i], X(xTicks[i]), B + 8);
    }
    p.text("Arithmetic intensity (FLOPs/byte, log scale)", (L + R) / 2, B + 28);
    p.textAlign(p.RIGHT, p.CENTER);
    for (j = 0; j < yTicks.length; j++) {
      p.text(yTicks[j], L - 8, Y(yTicks[j]));
    }
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("TFLOP/s", L, T - 10);

    // Ridge point marker
    p.stroke(14, 140, 122);
    p.strokeWeight(1.5);
    p.line(X(ridge), Y(1), X(ridge), Y(peakComp));
    p.noStroke();
    p.fill(14, 140, 122);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("ridge 50", X(ridge) - 6, Y(peakComp) - 6);

    // Roofline curve
    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    p.line(X(1), Y(peakBW * 1), X(ridge), Y(peakComp));
    p.line(X(ridge), Y(peakComp), X(1000), Y(peakComp));

    // Current point
    var perf = Math.min(peakComp, peakBW * ai);
    var px = X(ai), py = Y(perf);
    p.stroke(255, 79, 31);
    p.strokeWeight(1);
    p.line(px, py, px, B);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(px, py, 11);

    // Readout
    var regime = ai < ridge - 1 ? "Memory-bound" : (ai > ridge + 1 ? "Compute-bound" : "At ridge point");
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("I = " + ai.toFixed(1) + " FLOPs/byte  |  Ceiling = " + perf.toFixed(1) + " TFLOP/s  |  " + regime, L + 12, T + 4);
    p.fill(110, 118, 129);
    p.text("Illustrative peak: 100 TFLOP/s, 2.0 TB/s", L + 12, T + 24);
  };
}
```

## What to measure

Three measurements turn a slow kernel into a diagnosis:

- **Kernel time ($t$).** Time spent on the GPU itself, averaged over repeated runs after a warmup launch. Warmup avoids counting one-time setup or clock ramp-up.
- **Achieved memory throughput ($B_{\text{achieved}}$).** Minimum or measured bytes transferred divided by $t$. Compare it against the GPU's peak HBM bandwidth ($B_{\text{peak}}$).
- **Achieved compute rate ($P_{\text{achieved}}$).** Floating-point operations performed divided by $t$. Compare it against the GPU's peak compute rate ($P_{\text{peak}}$) for that precision.

Because kernel launches are asynchronous on a GPU, wrapping a launch with a plain CPU timer only measures how long it took to queue the work. In CUDA, you place events directly on the GPU stream. The snippet below is illustrative CUDA C and is not runnable here.

```text
// CUDA C, illustrative only. Not runnable here.
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);
cudaEventRecord(start);
myKernel<<<grid, block>>>(a, b, c, n);
cudaEventRecord(stop);
cudaEventSynchronize(stop);
float ms = 0.0f;
cudaEventElapsedTime(&ms, start, stop);
```

## Reading the roofline

The **roofline model** puts compute and bandwidth limits on one chart (Williams, Waterman and Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures", 2009):

$$
P_{\text{roof}}(I) = \min\!\left(P_{\text{peak}},\ B_{\text{peak}} \cdot I\right)
$$

Here $P_{\text{roof}}(I)$ is the highest achievable performance at arithmetic intensity $I$ (in FLOPs/byte), $P_{\text{peak}}$ is peak compute rate (FLOP/s), and $B_{\text{peak}}$ is peak HBM bandwidth (bytes/s). The two lines meet at the **ridge point**:

$$
I_{\text{ridge}} = \frac{P_{\text{peak}}}{B_{\text{peak}}}
$$

To compare a measured kernel against the roofline, compute:

$$
P_{\text{achieved}} = \frac{F}{t}, \qquad B_{\text{achieved}} = \frac{M}{t}
$$

Here $F$ is total FLOPs, $M$ is bytes moved between HBM and the chip, and $t$ is kernel time in seconds. If $I < I_{\text{ridge}}$, the kernel is **memory-bound** and the fastest way to speed it up is to move fewer bytes (for example, by fusing kernels or using lower precision). If $I > I_{\text{ridge}}$, the kernel is **compute-bound** and gains come from faster math paths, better tiling or keeping units fed.

The gap between your dot and the blue roofline ceiling is **headroom** you can recover with better kernel code. A dot already near the line means you must change the algorithm or data layout to go faster.

## The worked example

Use **illustrative** GPU peak values (not specs for any specific product) with SI decimal units ($1\text{ GB} = 10^9$ bytes, $1\text{ TB} = 10^{12}$ bytes, $1\text{ TFLOP} = 10^{12}$ FLOPs):

- $P_{\text{peak}} = 100.0\text{ TFLOP/s}$
- $B_{\text{peak}} = 2.0\text{ TB/s}$
- Ridge point: $I_{\text{ridge}} = 100.0 / 2.0 = 50.0\text{ FLOPs/byte}$.

Now profile two **illustrative** kernel runs:

**Kernel A (vector add, $N = 10^8$, FP32, measured time $t = 0.75\text{ ms}$).** It reads two arrays and writes one ($3 \times 4 = 12$ bytes per element) for one add per element:

- $F = 10^8$ FLOPs ($0.1$ GFLOP), $M = 1.2 \times 10^9$ bytes ($1.2$ GB).
- Intensity: $I = 10^8 / (1.2 \times 10^9) = 1/12 \approx 0.083$ FLOPs/byte. Since $0.083 < 50.0$, it is **memory-bound**.
- Roofline ceiling: $2.0 \times (1/12) \approx 0.167$ TFLOP/s.
- Achieved bandwidth: $1.2 \times 10^9 / 0.00075 = 1.6$ TB/s (80.0% of peak bandwidth).
- Achieved compute: $10^8 / 0.00075 \approx 0.133$ TFLOP/s (0.133% of peak compute, yet **80.0% of its roofline**).

**Kernel B (square matmul $3{,}000 \times 3{,}000$, FP16, measured time $t = 0.72\text{ ms}$).** With 2 bytes per element for $A$, $B$ and $C$:

- $F = 2 \times 3{,}000^3 = 54 \times 10^9$ FLOPs, $M = 3 \times 2 \times 3{,}000^2 = 54 \times 10^6$ bytes.
- Intensity: $I = 54 \times 10^9 / (54 \times 10^6) = 1{,}000.0$ FLOPs/byte. Since $1{,}000.0 > 50.0$, it is **compute-bound**.
- Roofline ceiling: $\min(100.0, 2.0 \times 1{,}000.0) = 100.0$ TFLOP/s.
- Achieved compute: $54 \times 10^9 / 0.00072 = 75.0$ TFLOP/s (75.0% of peak compute, **75.0% of its roofline**).
- Achieved bandwidth: $54 \times 10^6 / 0.00072 = 0.075$ TB/s (3.75% of peak bandwidth).

| Kernel (illustrative) | $I$ (FLOPs/B) | Regime | Roofline (TFLOP/s) | Achieved (TFLOP/s) | % Peak compute | % Peak BW | % Roofline |
|---|---|---|---|---|---|---|---|
| A: vector add | 0.083 | Memory-bound | 0.167 | 0.133 | 0.133% | 80.0% | 80.0% |
| B: FP16 matmul | 1000.0 | Compute-bound | 100.0 | 75.0 | 75.0% | 3.75% | 75.0% |

Reading raw "% peak compute" alone would make Kernel A look broken at 0.133%. The roofline reveals it is already running at 80.0% of what HBM can possibly supply.

## Code

This Python block builds the illustrative roofline calculation and prints every metric in the table above.

```python
# Illustrative GPU peak specifications (SI decimal units, not a real product)
PEAK_TFLOPS = 100.0        # 100e12 FLOP/s
PEAK_TBS = 2.0             # 2.0e12 bytes/s
ridge = PEAK_TFLOPS / PEAK_TBS
print("Illustrative ridge point (FLOPs/byte):", ridge)

def profile(name, flops, nbytes, time_ms):
    t = time_ms * 1e-3
    ai = flops / nbytes
    roof_tflops = min(PEAK_TFLOPS, PEAK_TBS * ai)
    achieved_tflops = (flops / t) / 1e12
    achieved_tbs = (nbytes / t) / 1e12
    regime = "memory-bound" if ai < ridge else "compute-bound"
    print(f"\n{name} ({regime}):")
    print(f"  intensity={round(ai, 3)} FLOPs/byte, roofline={round(roof_tflops, 3)} TFLOP/s")
    print(f"  achieved={round(achieved_tflops, 3)} TFLOP/s ({round(achieved_tflops / PEAK_TFLOPS * 100, 3)}% peak compute)")
    print(f"  bandwidth={round(achieved_tbs, 3)} TB/s ({round(achieved_tbs / PEAK_TBS * 100, 3)}% peak BW)")
    print(f"  share of roofline={round(achieved_tflops / roof_tflops * 100, 3)}%")

# Illustrative Kernel A: vector add of 10^8 FP32 elements in 0.75 ms
N = 100_000_000
profile("Kernel A (vector add)", N, 3 * 4 * N, 0.75)

# Illustrative Kernel B: 3000 x 3000 FP16 matmul in 0.72 ms
M = 3000
profile("Kernel B (FP16 matmul)", 2 * M**3, 3 * 2 * M**2, 0.72)
```

Expected output:

```text
Illustrative ridge point (FLOPs/byte): 50.0

Kernel A (vector add) (memory-bound):
  intensity=0.083 FLOPs/byte, roofline=0.167 TFLOP/s
  achieved=0.133 TFLOP/s (0.133% peak compute)
  bandwidth=1.6 TB/s (80.0% peak BW)
  share of roofline=80.0%

Kernel B (FP16 matmul) (compute-bound):
  intensity=1000.0 FLOPs/byte, roofline=100.0 TFLOP/s
  achieved=75.0 TFLOP/s (75.0% peak compute)
  bandwidth=0.075 TB/s (3.75% peak BW)
  share of roofline=75.0%
```

## Where this shows up in LLMs

Profiling separates the two halves of transformer serving. Elementwise operations such as LayerNorm, RMSNorm, residual adds and attention softmax sit far left of the ridge point, just like Kernel A, so engineers fuse them into fewer HBM passes. Large prefill matrix multiplications sit far right, like Kernel B, so teams focus on tensor-core throughput, tile shapes and lower-precision formats.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "On an illustrative GPU with 100 TFLOP/s peak compute and 2.0 TB/s peak bandwidth, what is the ridge point?",
      "options": [
        "200 FLOPs/byte",
        "50 FLOPs/byte",
        "0.02 FLOPs/byte",
        "102 FLOPs/byte"
      ],
      "answer": 1,
      "explain": "The ridge point is peak compute divided by peak bandwidth: 100 / 2.0 = 50 FLOPs/byte. Below 50, memory bandwidth limits performance; above 50, compute limits it."
    },
    {
      "q": "In the worked example, why is Kernel A's 0.133% of peak compute NOT a sign of a badly written kernel?",
      "options": [
        "Because vector add uses integer math instead of floating point",
        "Because the profiler forgot to run a warmup launch",
        "Because its arithmetic intensity is 0.083 FLOPs/byte, so it is memory-bound and already reaches 80.0% of its roofline",
        "Because peak compute only applies to CPU threads"
      ],
      "answer": 2,
      "explain": "Kernel A hits 1.6 TB/s out of 2.0 TB/s peak bandwidth (80.0% of its roofline ceiling). Memory cannot supply bytes fast enough to use more compute."
    },
    {
      "q": "You profile a kernel whose arithmetic intensity is far left of the ridge point. Which change is most likely to speed it up?",
      "options": [
        "Fuse it with neighbouring operations so fewer bytes travel to and from HBM",
        "Re-order its arithmetic instructions without changing memory traffic",
        "Add more FLOPs per element to raise peak compute",
        "Increase the clock speed of the CPU"
      ],
      "answer": 0,
      "explain": "Memory-bound kernels are limited by bytes moved across HBM. Kernel fusion eliminates intermediate writes and reads, raising arithmetic intensity and cutting time."
    },
    {
      "q": "Why do GPU profilers place timing events on the GPU stream instead of relying on a CPU wall-clock timer around a launch?",
      "options": [
        "CPU timers cannot measure milliseconds",
        "CUDA events automatically fuse neighbouring kernels",
        "CPU timers are always slower than the GPU",
        "Kernel launches are asynchronous, so a CPU timer may only measure queue overhead"
      ],
      "answer": 3,
      "explain": "When the CPU launches a kernel, control returns immediately before the GPU finishes. Stream events record timestamps directly on the GPU execution timeline."
    }
  ]
}
```
