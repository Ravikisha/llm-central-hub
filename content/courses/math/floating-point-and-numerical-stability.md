---
title: "Floating-point arithmetic and numerical stability"
summary: "IEEE 754 representation, machine epsilon, FP32/FP16/BF16 ranges, overflow, underflow, and catastrophic cancellation govern finite-precision math."
---

Every neural network runs on finite bit strings rather than exact real numbers. Two formulas that are identical on paper can return either an accurate result or complete nonsense in 32-bit or 16-bit arithmetic. Knowing how IEEE 754 floats round, amplify error, overflow, and underflow lets you spot numerical failures before they corrupt gradients or logits. For log-sum-exp, quantisation error, and mixed-precision gradient scaling, continue to [Log-sum-exp, quantisation error, and gradient scaling](/courses/math/log-sum-exp-quantisation-and-gradient-scaling).

Drag left and right across the sketch below to move a real value $x$ along a toy positive floating-point format with 3 mantissa bits (subnormals on $[0, 0.5)$ and normals on $[0.5, 4)$). The top line marks every representable number; watch the gap between neighbouring ticks double at $x = 0.5$, $1.0$, and $2.0$. The bottom curve plots the relative rounding error $|\hat{x} - x| / x$, staying below the unit roundoff $u = 2^{-4} = 0.0625$ everywhere in the normal range.

```p5
// @title Spacing and relative error in a 3-bit-mantissa float
// @height 340
// @caption Drag left and right to sweep x from 0.08 to 3.85. Watch the tick gap double at powers of two while normal relative error stays bounded by u = 0.0625.
function sketch(p, size) {
  var vals = [];
  for (var m = 1; m <= 7; m++) vals.push(m / 16);
  for (var i = 0; i < 8; i++) vals.push(0.5 + i * 0.0625);
  for (var j = 0; j < 8; j++) vals.push(1.0 + j * 0.125);
  for (var k = 0; k < 8; k++) vals.push(2.0 + k * 0.25);
  var x = 1.32, u = 0.0625;

  function nearestFloat(v) {
    var best = vals[0], bestD = Math.abs(v - best);
    for (var n = 1; n < vals.length; n++) {
      var d = Math.abs(v - vals[n]);
      if (d < bestD) { bestD = d; best = vals[n]; }
    }
    return best;
  }
  function updateX() {
    var L = Math.max(52, p.width * 0.08), R = p.width - 24;
    x = p.constrain(p.map(p.mouseX, L, R, 0.08, 3.74), 0.08, 3.74);
  }
  function inside() { return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height; }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { if (inside()) updateX(); };
  p.mouseDragged = function () { if (inside()) updateX(); };

  p.draw = function () {
    p.background(250, 250, 251);
    var L = Math.max(52, p.width * 0.08), R = p.width - 24;
    var axisY = 104, errT = 166, errB = p.height - 46, errMax = 0.14;
    function X(v) { return L + (v / 3.8) * (R - L); }
    function YE(e) { return errB - (Math.min(e, errMax) / errMax) * (errB - errT); }

    p.noStroke(); p.fill(20, 24, 31, 30);
    p.rect(X(0), errT, X(0.5) - X(0), errB - errT);

    p.stroke(20, 24, 31); p.strokeWeight(1.5);
    p.line(X(0), axisY, X(3.8), axisY);
    for (var n = 0; n < vals.length; n++) {
      var tx = X(vals[n]);
      p.stroke(vals[n] < 0.5 ? 255 : 110, vals[n] < 0.5 ? 79 : 118, vals[n] < 0.5 ? 31 : 129);
      p.line(tx, axisY - 8, tx, axisY + 8);
    }

    p.noStroke(); p.fill(110, 118, 129); p.textSize(13); p.textAlign(p.CENTER, p.TOP);
    var p2 = [0, 0.5, 1, 2, 3];
    for (var a = 0; a < p2.length; a++) p.text(p2[a], X(p2[a]), axisY + 12);

    p.stroke(14, 140, 122); p.strokeWeight(1.5); p.line(L, YE(u), R, YE(u));
    p.stroke(20, 24, 31); p.line(L, errB, R, errB); p.line(L, errT, L, errB);

    p.noFill(); p.stroke(36, 70, 216); p.strokeWeight(2);
    p.beginShape();
    for (var s = 0; s <= 220; s++) {
      var xv = 0.08 + (s / 220) * (3.74 - 0.08);
      p.vertex(X(xv), YE(Math.abs(nearestFloat(xv) - xv) / xv));
    }
    p.endShape();

    var xhat = nearestFloat(x), rel = Math.abs(xhat - x) / x;
    p.noStroke();
    p.fill(36, 70, 216); p.circle(X(x), axisY, 9);
    p.fill(255, 79, 31); p.circle(X(xhat), axisY, 9);
    p.fill(x < 0.5 ? 255 : 14, x < 0.5 ? 79 : 140, x < 0.5 ? 31 : 122);
    p.circle(X(x), YE(rel), 9);

    p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("x = " + x.toFixed(3) + "   rounded fl(x) = " + xhat.toFixed(4) + "   rel err = " + rel.toFixed(4), L, 12);
    p.fill(14, 140, 122);
    p.text("unit roundoff u = 2^-4 = 0.0625 (normal range [0.5, 4))", L, 34);
    p.fill(110, 118, 129); p.textAlign(p.RIGHT, p.CENTER);
    p.text("0.0625", L - 6, YE(u)); p.text("0", L - 6, errB);
    p.textAlign(p.LEFT, p.TOP); p.text("subnormal", X(0.02), errT + 6);
    p.textAlign(p.CENTER, p.TOP);
    p.text("real input x (tick gap doubles at 0.5, 1, and 2)", (L + R) * 0.5, errB + 14);
  };
}
```

## IEEE 754 representation

The **IEEE 754** standard encodes a finite binary floating-point number with three fields: a sign bit $s \in \{0, 1\}$, an unsigned $e_b$-bit stored exponent $E \in \{0, \dots, 2^{e_b} - 1\}$ with bias $b = 2^{e_b - 1} - 1$, and a $p$-bit fraction field representing integer $F \in \{0, \dots, 2^p - 1\}$.

- **Normal numbers** ($1 \le E \le 2^{e_b} - 2$) include an implicit leading $1$:
$$
x = (-1)^s \left(1 + \frac{F}{2^p}\right) 2^{E - b}
$$
- **Subnormal numbers** ($E = 0$, $F > 0$) drop the implicit leading $1$ and fix the exponent at $e_{\min} = 1 - b$, filling the gap toward zero uniformly:
$$
x = (-1)^s \left(\frac{F}{2^p}\right) 2^{1 - b}
$$
- **Zero** has $E = 0, F = 0$ (signed $+0$ and $-0$).
- **Special values** use $E = 2^{e_b} - 1$: $F = 0$ encodes $\pm\infty$, and $F \ne 0$ encodes `NaN` (not a number).

Here $s$, $E$, $F$, $b$, and $p$ denote sign, stored exponent, fraction integer, exponent bias, and mantissa bit count.

## Machine epsilon and rounding model

Within each binade $[2^k, 2^{k+1})$, normal numbers are spaced uniformly by the **unit in the last place**, $\operatorname{ulp}(x) = 2^{k - p}$. **Machine epsilon** $\varepsilon_{\text{mach}} = 2^{-p}$ is the spacing immediately above $1.0$, meaning the smallest positive power of two with $\operatorname{fl}(1 + \varepsilon_{\text{mach}}) > 1$.

Under IEEE 754 **round-to-nearest-even**, any real value $x$ in the normal range rounds to a float differing by at most half a step, so the relative error is bounded by the **unit roundoff** $u = \frac{1}{2}\varepsilon_{\text{mach}} = 2^{-(p+1)}$:

$$
\operatorname{fl}(x) = x(1 + \delta), \qquad |\delta| \le u
$$

Here $\operatorname{fl}(x)$ is the rounded result and $\delta$ is the relative rounding perturbation. Note that some texts call $u$ machine epsilon; this lesson distinguishes $\varepsilon_{\text{mach}} = 2^{-p}$ (which NumPy's `finfo.eps` reports) from $u = 2^{-(p+1)}$. Standard arithmetic operations obey $\operatorname{fl}(x \circ y) = (x \circ y)(1 + \delta)$ with $|\delta| \le u$ provided no overflow or underflow occurs.

## FP32, FP16, and BF16 formats

Hardware choices trade exponent bits (dynamic range) against mantissa bits (precision). Including FP64 for reference (standard Python floats):

| Format | Bits $(s / e_b / p)$ | Bias $b$ | Exponent $[e_{\min}, e_{\max}]$ | Max finite | Min positive normal | Min subnormal | $\varepsilon_{\text{mach}} = 2^{-p}$ | $u = 2^{-(p+1)}$ |
|---|---|---|---|---|---|---|---|---|
| FP64 | 1 / 11 / 52 | 1023 | $[-1022, 1023]$ | $1.798 \times 10^{308}$ | $2.225 \times 10^{-308}$ | $4.941 \times 10^{-324}$ | $2.220 \times 10^{-16}$ | $1.110 \times 10^{-16}$ |
| FP32 | 1 / 8 / 23 | 127 | $[-126, 127]$ | $3.403 \times 10^{38}$ | $1.175 \times 10^{-38}$ | $1.401 \times 10^{-45}$ | $1.192 \times 10^{-7}$ | $5.960 \times 10^{-8}$ |
| BF16 | 1 / 8 / 7 | 127 | $[-126, 127]$ | $3.390 \times 10^{38}$ | $1.175 \times 10^{-38}$ | $9.184 \times 10^{-41}$ | $7.812 \times 10^{-3}$ | $3.906 \times 10^{-3}$ |
| FP16 | 1 / 5 / 10 | 15 | $[-14, 15]$ | $65{,}504$ | $6.104 \times 10^{-5}$ | $5.960 \times 10^{-8}$ | $9.766 \times 10^{-4}$ | $4.883 \times 10^{-4}$ |

Here max finite equals $(2 - 2^{-p})2^{e_{\max}}$, min positive normal equals $2^{e_{\min}}$, and min positive subnormal equals $2^{e_{\min} - p}$. For practical training and hardware implications, see [Mixed precision training basics](/courses/dl/mixed-precision-training-basics) and [Mixed precision on GPUs](/courses/gpu/mixed-precision-on-gpus).

## Overflow and underflow

**Overflow** occurs when $|x|$ reaches or exceeds $(2 - 2^{-(p+1)})2^{e_{\max}}$ (half an ulp above the largest finite value $(2 - 2^{-p})2^{e_{\max}}$); round-to-nearest-even maps it to $\pm\infty$. Subsequent operations like $\infty - \infty$, $\infty / \infty$, or $0 \cdot \infty$ produce `NaN`, which propagates through every downstream operation.

**Underflow** occurs when $|x|$ falls below $2^{e_{\min}}$. With subnormal support (**gradual underflow**), values between $2^{e_{\min}-p}$ and $2^{e_{\min}}$ lose precision gracefully instead of collapsing to zero immediately, preserving the property $\operatorname{fl}(x - y) = 0 \iff x = y$. Without subnormals (**flush-to-zero**), any value below $2^{e_{\min}}$ becomes $0.0$.

## Catastrophic cancellation

Adding numbers of the same sign is well-conditioned. Subtracting two nearly equal rounded numbers $\tilde{a} = a(1 + \delta_a)$ and $\tilde{b} = b(1 + \delta_b)$ (with $|\delta_a|, |\delta_b| \le u$ and $a \ne b$) cancels their leading accurate digits and leaves the rounding errors exposed. By the triangle inequality, the relative error obeys:

$$
\frac{|(\tilde{a} - \tilde{b}) - (a - b)|}{|a - b|} \le u\,\frac{|a| + |b|}{|a - b|}
$$

Here $\kappa = (|a| + |b|)/|a - b|$ is the **condition number** of subtraction. When $a \approx b$, $\kappa$ blows up and wipes out accurate digits. The standard remedy is algebraic reformulation:

- Replace $\sqrt{x^2 + 1} - x$ (for large $x > 0$) with $1 / (\sqrt{x^2 + 1} + x)$, eliminating the subtraction.
- Replace the one-pass variance formula $\frac{1}{n}\sum x_i^2 - \bar{x}^2$ with the centered form $\frac{1}{n}\sum (x_i - \bar{x})^2$, where $\bar{x} = \frac{1}{n}\sum x_i$ is the sample mean.

## Worked example

**Catastrophic cancellation in FP32.** For $x = 10^4$, the exact value of $\sqrt{x^2 + 1} - x$ is $5.000000 \times 10^{-5}$. Because $\kappa = (|a| + |b|)/|a - b| \approx 4.000 \times 10^8$ exceeds $1 / u_{\text{FP32}}$, naive subtraction in FP32 returns `0.0` (relative error $1.000$), while the rationalised formula $1/(\sqrt{x^2 + 1} + x)$ returns $5.000000 \times 10^{-5}$ (relative error $2.28 \times 10^{-8}$). Similarly, for $[10000, 10001, 10002]$ (true variance $2/3 \approx 0.666667$), the one-pass formula gives `0.000000` in FP32 while the centered formula gives `0.666667`.

## Code

```python
import math
import numpy as np

print("=== 1. IEEE 754 parameters: FP64, FP32, BF16, FP16 ===")
def fmt_params(name, exp_bits, frac_bits):
    bias = (1 << (exp_bits - 1)) - 1
    e_min = 1 - bias
    e_max = bias
    max_val = (2.0 - 2.0 ** (-frac_bits)) * (2.0 ** e_max)
    min_norm = 2.0 ** e_min
    min_sub = 2.0 ** (e_min - frac_bits)
    eps_mach = 2.0 ** (-frac_bits)
    unit_ro = 2.0 ** (-(frac_bits + 1))
    print(
        f"{name:4s}: bias={bias:4d}, e=[{e_min:5d},{e_max:4d}], "
        f"max={max_val:.3e}, min_norm={min_norm:.3e}, min_sub={min_sub:.3e}, "
        f"eps={eps_mach:.3e}, u={unit_ro:.3e}"
    )

fmt_params("FP64", 11, 52)
fmt_params("FP32", 8, 23)
fmt_params("BF16", 8, 7)
fmt_params("FP16", 5, 10)

print("\nNumPy finfo check:")
print("FP32 eps:", f"{np.finfo(np.float32).eps:.3e}", "max:", f"{np.finfo(np.float32).max:.3e}")
print("FP16 eps:", f"{np.finfo(np.float16).eps:.3e}", "max:", f"{np.finfo(np.float16).max:.1f}")

print("\n=== 2. Catastrophic cancellation ===")
x32 = np.float32(1e4)
x64 = 1e4
exact = 1.0 / (math.sqrt(x64 * x64 + 1.0) + x64)
naive32 = float(np.sqrt(x32 * x32 + np.float32(1.0)) - x32)
stable32 = float(np.float32(1.0) / (np.sqrt(x32 * x32 + np.float32(1.0)) + x32))
print(f"x=1e4 exact:    {exact:.6e}")
print(f"x=1e4 naive32:  {naive32:.6e}, rel_err={abs(naive32 - exact) / exact:.3f}")
print(f"x=1e4 stable32: {stable32:.6e}, rel_err={abs(stable32 - exact) / exact:.2e}")

vals = np.array([10000.0, 10001.0, 10002.0], dtype=np.float32)
mean32 = np.mean(vals)
var_naive32 = float(np.mean(vals * vals) - mean32 * mean32)
var_center32 = float(np.mean((vals - mean32) ** 2))
var_exact = 2.0 / 3.0
print(f"var exact:      {var_exact:.6f}")
print(f"var naive32:    {var_naive32:.6f}, abs_err={abs(var_naive32 - var_exact):.6f}")
print(f"var center32:   {var_center32:.6f}, abs_err={abs(var_center32 - var_exact):.6f}")

a64 = math.sqrt(x64 * x64 + 1.0)
cond = (abs(a64) + abs(x64)) / abs(a64 - x64)
print(f"subtraction condition number at x=1e4: {cond:.3e}")
```

## Where this shows up in AI systems

Modern LLM training loops keep layer normalisation, cross-entropy loss, and optimiser accumulators in FP32 while running matrix multiplies in BF16 or FP16 to prevent cancellation and overflow. BF16 shares FP32's 8-bit exponent so large activations rarely overflow, while FP16 offers finer mantissa precision at the cost of a narrow exponent range. Continue to [Log-sum-exp, quantisation error, and gradient scaling](/courses/math/log-sum-exp-quantisation-and-gradient-scaling) for the three main stabilization techniques built on these bit layouts.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In IEEE 754 round-to-nearest-even with p mantissa bits, what bounds the relative rounding error of a normal number?",
      "options": [
        "The unit roundoff u = 2^(-(p+1)), which is half of machine epsilon 2^(-p)",
        "The exponent bias b = 2^(e_b - 1) - 1",
        "The largest finite value (2 - 2^(-p)) * 2^e_max",
        "The smallest positive subnormal 2^(e_min - p)"
      ],
      "answer": 0,
      "explain": "Within [2^k, 2^(k+1)), adjacent floats are spaced by 2^(k - p). Rounding to the nearest value incurs error at most half a step, so the relative error is at most 2^(k - p - 1) / 2^k = 2^(-(p+1))."
    },
    {
      "q": "In the worked example, why did the naive FP32 expression sqrt(x^2 + 1) - x collapse to 0.0 at x = 10,000?",
      "options": [
        "FP32 overflowed because 10,000^2 exceeds 3.403e38",
        "The square root of a negative number produced NaN",
        "Catastrophic cancellation: x^2 + 1 rounded to x^2, and subtracting two nearly equal numbers has condition number about 4.0e8",
        "FP32 cannot store integers above 65,504"
      ],
      "answer": 2,
      "explain": "At x = 1e4, x^2 = 1e8, so adding 1 changes the value relatively by only 1e-8, which is smaller than the unit roundoff u = 5.960e-8 (half of eps = 1.192e-7; at 1e8, half an ulp is 4.0). Rationalising to 1 / (sqrt(x^2 + 1) + x) removes the subtraction and achieves relative error 2.28e-8."
    },
    {
      "q": "Why does BF16 overflow much less often than FP16 during neural network training?",
      "options": [
        "BF16 uses 32 bits instead of 16",
        "BF16 uses 8 exponent bits like FP32, giving a max finite value around 3.390e38 instead of 65,504",
        "BF16 has more mantissa bits than FP16",
        "BF16 disables rounding entirely"
      ],
      "answer": 1,
      "explain": "BF16 trades mantissa bits (7 vs FP16's 10) for exponent bits (8 vs FP16's 5). That matches FP32's dynamic range while using fewer bits of relative precision."
    }
  ]
}
```
