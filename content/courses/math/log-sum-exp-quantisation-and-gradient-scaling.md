---
title: "Log-sum-exp, quantisation error, and gradient scaling"
summary: "Shifted log-sum-exp prevents softmax overflow, uniform quantisation noise scales as delta squared over 12, and power-of-two loss scaling shifts FP16 gradients into range."
---

Finite-precision floats impose hard ceilings on dynamic range and precision, as detailed in [Floating-point arithmetic and numerical stability](/courses/math/floating-point-and-numerical-stability). This lesson covers three core tricks that keep deep learning math accurate inside those limits: the shifted log-sum-exp identity, the uniform quantisation noise model, and power-of-two gradient scaling for FP16.

Drag left and right across the sketch below to change the power-of-two loss scale $S = 2^k$ (from $k = 0$ to $k = 18$). The horizontal axis shows gradient magnitudes $|g|$ on a base-2 log scale from $2^{-32}$ to $2^{20}$. The shaded cobalt bar is the set of gradients that stay inside FP16's normal range $[2^{-14}/S, 65{,}504/S]$. Watch the tiny gradient $2^{-26}$ move from underflow (orange) into the safe normal window (teal) once $k \ge 12$, while large gradients risk overflowing if $k$ grows too far.

```p5
// @title FP16 gradient scaling window on a log2 axis
// @height 300
// @caption Drag left and right to change the loss scale exponent k (S = 2^k).
function sketch(p, size) {
  var k = 12;
  var samples = [-26, -18, -10, -2, 6];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateK() {
    var L = Math.max(40, p.width * 0.06), R = p.width - 28;
    k = Math.round(p.constrain(p.map(p.mouseX, L, R, 0, 18), 0, 18));
  }
  function inside() { return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height; }
  p.mousePressed = function () { if (inside()) updateK(); };
  p.mouseDragged = function () { if (inside()) updateK(); };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = Math.max(40, p.width * 0.06), R = p.width - 28;
    var minExp = -32, maxExp = 20;
    var axisY = p.height * 0.56;
    var winT = axisY - 38, winB = axisY + 38;
    function X(e) { return L + ((e - minExp) / (maxExp - minExp)) * (R - L); }

    var lo = -14 - k;
    var hi = Math.log2(65504) - k;
    var wL = Math.max(L, X(lo));
    var wR = Math.min(R, X(hi));

    // Safe FP16 normal window
    p.noStroke();
    p.fill(20, 24, 31, 30);
    p.rect(wL, winT, Math.max(0, wR - wL), winB - winT);
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.line(wL, winT, wL, winB);
    p.line(wR, winT, wR, winB);
    p.line(wL, winT, wR, winT);
    p.line(wL, winB, wR, winB);

    // Axis
    p.stroke(20, 24, 31);
    p.strokeWeight(1.5);
    p.line(L, axisY, R, axisY);

    // Tick marks
    p.textSize(13);
    p.textAlign(p.CENTER, p.TOP);
    for (var e = -30; e <= 18; e += 8) {
      var tx = X(e);
      p.stroke(20, 24, 31, 30);
      p.strokeWeight(1);
      p.line(tx, axisY - 8, tx, axisY + 8);
      p.noStroke();
      p.fill(110, 118, 129);
      p.text("2^" + e, tx, winB + 10);
    }

    // Sample gradient dots
    for (var i = 0; i < samples.length; i++) {
      var ge = samples[i];
      var ok = ge >= lo && ge <= hi;
      p.noStroke();
      p.fill(ok ? 14 : 255, ok ? 140 : 79, ok ? 122 : 31);
      p.circle(X(ge), axisY, 12);
      p.fill(20, 24, 31);
      p.textAlign(p.CENTER, p.BOTTOM);
      p.text("2^" + ge, X(ge), axisY - 12);
    }

    // Header labels
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("Loss scale S = 2^" + k + " = " + Math.pow(2, k), L, 14);
    p.fill(36, 70, 216);
    p.text("Safe FP16 normal window: [2^" + lo.toFixed(0) + ", 2^" + hi.toFixed(1) + "]  (30.0 powers of two wide)", L, 36);
    p.fill(14, 140, 122);
    p.text("Teal: inside normal range", L, p.height - 28);
    p.fill(255, 79, 31);
    p.text("Orange: underflow or overflow", L + 190, p.height - 28);
  };
}
```

## Log-sum-exp

Evaluating $\operatorname{LSE}(x) = \log \sum_{j=1}^{n} e^{x_j}$ directly overflows whenever any $x_j$ exceeds roughly $88.7$ in FP32 ($e^{88.72} \approx 3.4 \times 10^{38}$) or underflows every term to $0$ when all $x_j$ are strongly negative, returning $\log 0 = -\infty$. Factor out $m = \max_j x_j$:

$$
\operatorname{LSE}(x) = m + \log \sum_{j=1}^{n} e^{x_j - m}
$$

Here $x \in \mathbb{R}^n$ is the input vector and $m$ is its maximum entry. Because every shifted exponent satisfies $x_j - m \le 0$, each term $e^{x_j - m}$ lies in $(0, 1]$ and at least one term equals $1$. Therefore $1 \le \sum_j e^{x_j - m} \le n$, which proves both numerical safety (no overflow, no $\log 0$) and the exact analytical sandwich bound:

$$
m \le \operatorname{LSE}(x) \le m + \log n
$$

Differentiating gives $\nabla_x \operatorname{LSE}(x) = \operatorname{softmax}(x)$, and subtracting $\operatorname{LSE}(x)$ from $x_i$ yields the stable log-softmax used in cross-entropy loss. For GPU implementations of this trick, see [Reductions and softmax kernels](/courses/gpu/reductions-and-softmax-kernels) and [FlashAttention and IO-aware attention](/courses/inference/flash-attention).

## Quantisation error

A uniform symmetric quantiser with step size $\Delta > 0$ and integer range $[-q_{\max}, q_{\max}]$ maps a real value $x$ to $Q(x) = \Delta \cdot \operatorname{clip}(\operatorname{round}(x / \Delta), -q_{\max}, q_{\max})$. Inside the non-clipping interval $[-q_{\max}\Delta, q_{\max}\Delta]$, the deterministic error bound is $|Q(x) - x| \le \Delta / 2$. Outside it, **clipping (overload) error** grows linearly with excess magnitude.

When $\Delta$ is small compared with the signal spread and clipping is negligible, the quantisation error $e = Q(x) - x$ is commonly modelled as independent $\operatorname{Uniform}[-\Delta/2, \Delta/2]$ noise:

$$
\mathbb{E}[e] = 0, \qquad \operatorname{Var}(e) = \int_{-\Delta/2}^{\Delta/2} \frac{e^2}{\Delta}\,de = \frac{\Delta^2}{12}
$$

Here $\mathbb{E}$ and $\operatorname{Var}$ denote expectation and variance. Halving $\Delta$ (adding 1 bit of precision) cuts error variance by a factor of $4$, raising the signal-to-quantisation-noise ratio (SQNR) by $10\log_{10}(4) \approx 6.02$ dB per bit. See [Quantization formats](/courses/inference/quantization-formats) for scale/zero-point layouts in model serving.

## Gradient scaling in mixed precision

In FP16, the positive normal range spans $[2^{-14}, 65{,}504]$, a ratio of $65{,}504 / 2^{-14} \approx 1.073 \times 10^9$ (about $30.00$ powers of two). Multiplying a scalar loss $L$ by a power-of-two scale factor $S = 2^k$ scales every gradient linearly by the chain rule, $\nabla_w (S L) = S \nabla_w L$. A gradient component $g$ stays inside FP16's normal range if and only if:

$$
\frac{2^{-14}}{S} \le |g| \le \frac{65{,}504}{S}
$$

Here $S$ slides the fixed 30-bit window downward along the log-magnitude axis without changing its width. Because $S = 2^k$ is a power of two, both multiplying and unscaling ($\tilde{g} / S$ in FP32) only adjust the binary exponent field and introduce zero mantissa rounding error for normal values (Micikevicius et al., "Mixed Precision Training", 2018).

## Worked example

1. **Log-sum-exp in FP32.** On logits $[100, 101, 99]$, naive $\log \sum e^{x_j}$ overflows to `inf`. Shifting by $m = 101$ gives $101.407608$, matching the FP64 reference $101.407606$ and lying strictly inside $[101.000, 102.099]$.
2. **Uniform quantisation error.** Sampling $20{,}000$ points uniformly on $[-1, 1]$ with symmetric step $\Delta = 1/q_{\max}$:

| Bits | $q_{\max}$ | Step $\Delta$ | Observed max $\|e\|$ | $\Delta/2$ | Empirical $\operatorname{Var}(e)$ | Theory $\Delta^2/12$ | SQNR |
|---|---|---|---|---|---|---|---|
| 4 | 7 | $0.142857$ | $0.071425$ | $0.071429$ | $1.701 \times 10^{-3}$ | $1.701 \times 10^{-3}$ | $22.89$ dB |
| 8 | 127 | $0.007874$ | $0.003937$ | $0.003937$ | $5.217 \times 10^{-6}$ | $5.167 \times 10^{-6}$ | $48.03$ dB |

3. **FP16 gradient scaling window.** With $S = 4096 = 2^{12}$, the normal window shifts from $[6.104 \times 10^{-5}, 65{,}504]$ to $[1.490 \times 10^{-8}, 15.99]$. A gradient $g = 2^{-26}$ underflows to `0.0` unscaled, but scaled to $2^{-14}$ fits cleanly in FP16 and unscales in FP32 back to $1.490 \times 10^{-8}$ with zero rounding error.

## Code

```python
import math
import numpy as np

print("=== 1. Log-sum-exp stability ===")
logits32 = np.array([100.0, 101.0, 99.0], dtype=np.float32)
with np.errstate(over="ignore"):
    lse_naive = float(np.log(np.sum(np.exp(logits32))))
m = np.max(logits32)
lse_stable = float(m + np.log(np.sum(np.exp(logits32 - m))))
lse_ref = float(101.0 + math.log(math.exp(-1.0) + 1.0 + math.exp(-2.0)))
print("logits:", logits32.tolist())
print("naive LSE (float32):", lse_naive)
print("stable LSE (float32):", round(lse_stable, 6))
print("reference LSE:       ", round(lse_ref, 6))
print("bounds [m, m+ln(n)]:", f"[{float(m):.3f}, {float(m) + math.log(len(logits32)):.3f}]")

print("\n=== 2. Uniform quantisation error ===")
rng = np.random.default_rng(0)
samples = rng.uniform(-1.0, 1.0, size=20000)
for bits in (4, 8):
    qmax = 2 ** (bits - 1) - 1
    delta = 1.0 / qmax
    q = np.clip(np.round(samples / delta), -qmax, qmax)
    err = q * delta - samples
    var_emp = float(np.mean(err ** 2))
    var_theory = (delta ** 2) / 12.0
    max_emp = float(np.max(np.abs(err)))
    sqnr = 10.0 * math.log10(float(np.mean(samples ** 2)) / var_emp)
    print(
        f"bits={bits}: qmax={qmax:3d}, delta={delta:.6f}, "
        f"max_err={max_emp:.6f} (delta/2={delta/2:.6f}), "
        f"var_emp={var_emp:.3e}, var_theory={var_theory:.3e}, SQNR={sqnr:.2f} dB"
    )

print("\n=== 3. Gradient scaling window in FP16 ===")
fp16_min_norm = 2.0 ** -14
fp16_max = 65504.0
span_ratio = fp16_max / fp16_min_norm
print(f"FP16 normal range: [{fp16_min_norm:.3e}, {fp16_max:.1f}]")
print(f"span ratio: {span_ratio:.3e} ({math.log2(span_ratio):.2f} powers of two)")
for S in (1.0, 1024.0, 4096.0):
    print(f"S={S:6.1f}: safe |g| in [{fp16_min_norm / S:.3e}, {fp16_max / S:.3e}]")
g_tiny = np.float32(2.0 ** -24)
g_raw_fp16 = float(np.float16(g_tiny))
g_sub_check = float(np.float16(np.float32(2.0 ** -26)))
S = np.float32(4096.0)
g_scaled = np.float16(np.float32(2.0 ** -26) * S)
g_recovered = float(np.float32(g_scaled) / S)
print(f"2^-24 in FP16 (min subnormal): {g_raw_fp16:.3e}")
print(f"2^-26 in FP16 (unscaled):      {g_sub_check:.3e}")
print(f"2^-26 * 4096 in FP16:          {float(g_scaled):.3e}")
print(f"unscaled back in FP32:         {g_recovered:.3e} (exact={g_recovered == 2.0 ** -26})")
```

## Where this shows up in AI systems

Inference engines use log-sum-exp online rescaling inside fused attention kernels so long-context logits never overflow. Post-training quantisation analyses rely on the $\Delta^2 / 12$ error variance model to allocate bit widths across weights and KV caches. Mixed-precision FP16 training loops apply dynamic power-of-two loss scaling on top of the IEEE 754 rules in [Floating-point arithmetic and numerical stability](/courses/math/floating-point-and-numerical-stability) so tiny gradients do not vanish to zero.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does the shifted log-sum-exp identity m + log(sum(exp(x_j - m))) with m = max_j x_j prevent both overflow and log(0)?",
      "options": [
        "It replaces all exponentials with linear functions",
        "Every exponent is at most 0 and at least one is exactly 0, so the inner sum always lies in [1, n]",
        "It clamps every logit to the interval [-1, 1]",
        "It converts all inputs from FP32 to FP64"
      ],
      "answer": 1,
      "explain": "Because x_j - m <= 0, each exp(x_j - m) lies in (0, 1], preventing overflow. Because at least one entry satisfies x_j = m, that term equals 1, so the sum is at least 1 and log(sum) lies in [0, log n]."
    },
    {
      "q": "In the uniform quantisation model with error uniform on [-delta/2, delta/2], how does variance change when step size delta is halved (adding 1 bit)?",
      "options": [
        "It stays constant",
        "It drops by half (+3.01 dB SQNR)",
        "It drops to zero",
        "It drops by a factor of four (+6.02 dB SQNR)"
      ],
      "answer": 3,
      "explain": "Because Var(e) = delta^2 / 12, halving delta divides variance by 2^2 = 4, increasing SQNR by 10 * log10(4) = 6.02 dB per added bit."
    },
    {
      "q": "Why is the loss scale S in FP16 mixed-precision training normally chosen as a power of two such as 4096 = 2^12?",
      "options": [
        "Multiplying and dividing by a power of two only shifts the binary exponent, adding zero mantissa rounding error for normal values",
        "It widens FP16's normal range from 30 powers of two to 60 powers of two",
        "It makes matrix multiplies run faster on integer hardware",
        "It eliminates overflow for arbitrarily large gradients"
      ],
      "answer": 0,
      "explain": "A power-of-two scale slides the fixed 30-bit FP16 window downward without altering its width or rounding the mantissa. Making S too large still causes large gradients to overflow."
    }
  ]
}
```
