---
title: "Testing and benchmarking C++ kernels"
summary: "Unit tests catch floating-point drift with tolerances, while steady-state timing avoids dead-code elimination, cold starts and outlier bias."
---

A C++ kernel can run twice as fast and still return wrong numbers. Reordering floating-point sums changes rounding, and an optimising compiler can even delete a benchmark loop whose output is never read. Reliable performance work checks correctness first and measures steady-state timing second.

Drag left and right in the sketch below to change how many initial warm-up runs are dropped from eight illustrative kernel timings (in microseconds). Notice how the raw mean drops sharply once the cold first runs are ignored, while the median barely moves even when a late spike remains.

```p5
// @title Warm-up runs and outlier sensitivity
// @height 340
// @caption Drag left and right to drop 0 to 4 warm-up runs and compare the mean and median of the rest.
function sketch(p, size) {
  var warmup = 2;
  var samples = [42.0, 28.5, 12.1, 12.0, 12.2, 12.1, 31.4, 12.0];
  var maxVal = 45.0;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function updateWarmup() {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      warmup = Math.round(p.constrain(p.map(p.mouseX, 40, p.width - 40, 0, 4), 0, 4));
    }
  }

  p.mouseDragged = updateWarmup;
  p.mousePressed = updateWarmup;

  function calcMedian(arr) {
    var copy = arr.slice().sort(function (a, b) { return a - b; });
    var mid = Math.floor(copy.length / 2);
    if (copy.length % 2 === 1) {
      return copy[mid];
    }
    return (copy[mid - 1] + copy[mid]) / 2;
  }

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 58;
    var R = p.width - 28;
    var T = 56;
    var B = p.height - 62;
    var n = samples.length;
    var slotW = (R - L) / n;
    var barW = Math.max(18, slotW * 0.62);

    var kept = samples.slice(warmup);
    var sum = 0;
    for (var k = 0; k < kept.length; k++) {
      sum += kept[k];
    }
    var mean = sum / kept.length;
    var med = calcMedian(kept);

    function Y(v) {
      return B - (v / maxVal) * (B - T);
    }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 45; g += 15) {
      p.line(L, Y(g), R, Y(g));
    }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);

    p.noStroke();
    p.textSize(13);
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (var yTick = 0; yTick <= 45; yTick += 15) {
      p.text(yTick, L - 8, Y(yTick));
    }

    for (var i = 0; i < n; i++) {
      var x = L + i * slotW + (slotW - barW) / 2;
      var y = Y(samples[i]);
      var h = B - y;
      p.noStroke();
      if (i < warmup) {
        p.fill(110, 118, 129, 70);
      } else if (samples[i] > 20) {
        p.fill(255, 79, 31);
      } else {
        p.fill(36, 70, 216);
      }
      p.rect(x, y, barW, h, 3);

      p.fill(110, 118, 129);
      p.textAlign(p.CENTER, p.TOP);
      p.text("r" + (i + 1), x + barW / 2, B + 6);
    }

    p.stroke(255, 79, 31);
    p.strokeWeight(2);
    p.line(L, Y(mean), R, Y(mean));

    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    p.line(L, Y(med), R, Y(med));

    p.noStroke();
    p.textAlign(p.LEFT, p.CENTER);
    p.fill(20, 24, 31);
    p.text("Warm-up dropped: " + warmup + " runs (kept " + kept.length + ")", L, 22);
    p.fill(255, 79, 31);
    p.text("Mean: " + mean.toFixed(2) + " us", L, 40);
    p.fill(14, 140, 122);
    p.text("Median: " + med.toFixed(2) + " us", L + 140, 40);

    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Grey: dropped warm-up. Blue: steady run. Orange: late spike.", L, B + 30);
  };
}
```

## Testing numerical kernels

Exact equality (`a == b`) is brittle for floating-point code. Floating-point addition is not associative, so vectorising a loop or changing accumulation order shifts the last few bits of a result. A fast kernel can be completely healthy and still differ slightly from a naive loop.

The standard fix is a combined absolute and relative tolerance check, often named `allclose`. Every output value is compared against a simple reference implementation written for clarity rather than speed, often in `double` precision (`float64`). Test small normal inputs, all-zero inputs, negative values, and odd lengths that trigger tail handling.

## The tolerance formula

$$
|a - b| \le \text{atol} + \text{rtol} \cdot |b|
$$

Here $a$ is the candidate kernel output, $b$ is the reference output, $\text{atol}$ is the absolute tolerance, and $\text{rtol}$ is the relative tolerance.

The two terms cover different scales. Near zero, $|b|$ is tiny, so $\text{rtol} \cdot |b|$ shrinks to almost nothing and $\text{atol}$ provides a small error floor. For large magnitudes, $\text{rtol} \cdot |b|$ scales the allowed difference proportionally to the size of the reference value.

## Benchmarking without fooling yourself

Correctness passes, so you time the loop. Three mistakes ruin most quick C++ benchmarks:

- **Dead-code elimination.** If your timed loop computes a float and never uses it, the compiler can prove the work has no observable effect and delete the entire loop. That produces suspiciously tiny timings near zero nanoseconds. Write the result to a `volatile` sink or compiler barrier so the value must be produced.
- **Cold start effects.** The first call or two often pay for instruction-cache misses, cold data caches, virtual memory page faults, or a CPU waking from a low clock state. Always execute unmeasured warm-up iterations before recording samples.
- **Mean-only summaries.** Operating system preemption and background tasks cause occasional long spikes. One spike drags the arithmetic mean upward, while the median stays near the steady-state cost. Report the median alongside a spread such as minimum, maximum, or the 90th percentile (p90).

A minimal C++ harness combines a monotonic clock (`std::chrono::steady_clock`), a `volatile` sink, and a separate correctness check:

```cpp
// Not runnable here: shows a tolerance check and steady-state timing pattern.
#include <chrono>
#include <cmath>
#include <vector>

bool approx_equal(float a, float b, float atol = 1e-5f, float rtol = 1e-4f) {
  return std::fabs(a - b) <= atol + rtol * std::fabs(b);
}

volatile float sink = 0.0f;

template <typename Fn>
double time_once_us(Fn&& kernel) {
  auto t0 = std::chrono::steady_clock::now();
  float out = kernel();
  sink = out;  // prevents the compiler from deleting the kernel call
  auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::micro>(t1 - t0).count();
}
```

Use a single-threaded, fixed-input comparison when testing two kernels side by side, and run both in the same session so background load affects them similarly.

## The worked example

First, check four illustrative outputs against a reference using $\text{atol} = 10^{-5}$ and $\text{rtol} = 10^{-4}$:

| Case | Kernel $a$ | Reference $b$ | $\|a - b\|$ | Limit $\text{atol} + \text{rtol}\cdot\|b\|$ | Result |
|---|---|---|---|---|---|
| 0 | 0.000005 | 0.0 | 0.000005 | 0.00001 | PASS |
| 1 | 1.00005 | 1.0 | 0.00005 | 0.00011 | PASS |
| 2 | 1000.08 | 1000.0 | 0.08 | 0.10001 | PASS |
| 3 | 2.502 | 2.5 | 0.002 | 0.00026 | FAIL |

Case 0 passes because `atol` sets a floor when the reference is zero. Case 2 passes because `rtol` scales the limit up to `0.10001` at magnitude 1,000. Case 3 exceeds its limit (`0.002 > 0.00026`) and catches a real numeric bug.

Next, inspect the eight illustrative timings from the sketch (in microseconds): `[42.0, 28.5, 12.1, 12.0, 12.2, 12.1, 31.4, 12.0]`.

- Across all 8 runs, the mean is `20.287` us and the median is `12.15` us.
- Dropping the first 2 warm-up runs leaves 6 steady runs: `[12.1, 12.0, 12.2, 12.1, 31.4, 12.0]`.
- On those 6 runs, the mean is `15.3` us, the median is `12.1` us, the minimum is `12.0` us, the maximum is `31.4` us, and the 90th percentile (p90) is `21.8` us.

Notice that the single spike of `31.4` us pulls the steady mean more than 3 microseconds above the typical `12.1` us cost, while the median stays steady.

## Simulating the checks in Python

This block reproduces every tolerance case and timing statistic above, compares a 256-element `float32` dot product against a `float64` reference, and times a Python loop against `np.dot` (the timing ratio is machine-dependent).

```python
import time
import numpy as np

# Part A: floating-point tolerance check (atol, rtol)
ref = np.array([0.0, 1.0, 1000.0, 2.5], dtype=np.float64)
got = np.array([5e-6, 1.00005, 1000.08, 2.502], dtype=np.float64)
atol = 1e-5
rtol = 1e-4

for i, (a, b) in enumerate(zip(got, ref)):
    diff = abs(a - b)
    limit = atol + rtol * abs(b)
    status = "PASS" if diff <= limit else "FAIL"
    print(f"case {i}: got={a}, ref={b}, diff={diff:.6g}, limit={limit:.6g}, {status}")

# Part B: warm-up and outlier effects on illustrative timings (microseconds)
timings_us = np.array([42.0, 28.5, 12.1, 12.0, 12.2, 12.1, 31.4, 12.0])
warmup = 2
steady = timings_us[warmup:]

print("all runs mean:", round(float(timings_us.mean()), 3))
print("all runs median:", round(float(np.median(timings_us)), 3))
print("steady mean:", round(float(steady.mean()), 3))
print("steady median:", round(float(np.median(steady)), 3))
print("steady min/max:", round(float(steady.min()), 3), round(float(steady.max()), 3))
print("steady p90:", round(float(np.percentile(steady, 90)), 3))

# Part C: check a float32 dot product against a float64 reference
rng = np.random.default_rng(0)
x64 = rng.normal(size=256)
y64 = rng.normal(size=256)
ref_dot = float(np.dot(x64, y64))
got_dot = float(np.dot(x64.astype(np.float32), y64.astype(np.float32)))
dot_diff = abs(got_dot - ref_dot)
dot_limit = 1e-5 + 1e-4 * abs(ref_dot)
print("dot ref (fp64):", round(ref_dot, 6))
print("dot got (fp32):", round(got_dot, 6))
print("dot diff:", round(dot_diff, 6), "limit:", round(dot_limit, 6), "pass:", dot_diff <= dot_limit)

# Part D: simple machine-dependent timing comparison (median of 5 steady runs)
def time_median(fn, warmup_runs=2, runs=5):
    for _ in range(warmup_runs):
        fn()
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(samples))

big_x = rng.normal(size=4096).astype(np.float32)
big_y = rng.normal(size=4096).astype(np.float32)

t_py = time_median(lambda: sum(float(a) * float(b) for a, b in zip(big_x, big_y)))
t_np = time_median(lambda: float(np.dot(big_x, big_y)))
print(f"machine-dependent ms (median): python_loop={round(t_py, 3)}, numpy_dot={round(t_np, 4)}, ratio={round(t_py / max(t_np, 1e-9), 1)}x")
```

For the seeded 256-element dot product, the `float64` reference is `10.364171`, the `float32` result is `10.364168`, and the difference `3e-06` passes against the limit `0.001046`.

## Where this shows up in LLMs

LLM inference engines test custom attention, normalisation and quantised matrix-multiply kernels against higher-precision references across odd token counts and edge shapes before shipping them. When benchmarking decode latency, teams warm up the model, pin measurements to steady state, and track median and tail percentiles rather than raw averages so occasional scheduling jitter does not hide real regressions.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does a benchmark sink the kernel's return value into a volatile variable?",
      "options": [
        "To flush the CPU data cache between runs",
        "To convert float32 results to float64 automatically",
        "To prevent the compiler from deleting the unused computation",
        "To lock the thread to a single CPU core"
      ],
      "answer": 2,
      "explain": "An optimising compiler can remove a loop whose output is never observed. Writing to a volatile sink forces the compiler to execute the calculation."
    },
    {
      "q": "In the worked example, why does case 0 (got = 0.000005, ref = 0.0) pass the tolerance check?",
      "options": [
        "atol provides a 1e-5 error floor even when |ref| is zero",
        "rtol multiplies zero to produce a large limit",
        "Zero values are skipped by allclose checks",
        "The difference is rounded down to zero before comparison"
      ],
      "answer": 0,
      "explain": "When the reference is zero, rtol * |b| equals zero, so only atol (1e-5) keeps the allowed limit positive. 5e-6 is below 1e-5, so case 0 passes."
    },
    {
      "q": "After dropping the 2 warm-up runs in the worked example, which metric better reflects the typical steady-state runtime?",
      "options": [
        "The raw 8-run mean (20.287 us)",
        "The maximum steady run (31.4 us)",
        "The steady mean (15.3 us)",
        "The steady median (12.1 us)"
      ],
      "answer": 3,
      "explain": "The late 31.4 us spike drags the steady mean up to 15.3 us, whereas the median (12.1 us) resists the single outlier and matches most runs."
    },
    {
      "q": "Why do numerical kernel unit tests avoid exact equality (a == b)?",
      "options": [
        "C++ forbids comparing two floats with ==",
        "Reordering floating-point additions changes rounding slightly",
        "Exact equality only works on unsigned integers",
        "Reference implementations always run in reverse order"
      ],
      "answer": 1,
      "explain": "Floating-point addition is not associative, so parallel or vectorised kernels produce slightly different rounding than a naive scalar loop even when both are correct."
    }
  ]
}
```
