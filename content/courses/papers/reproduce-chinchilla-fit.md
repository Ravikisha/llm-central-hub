---
title: "Reproduce a Chinchilla power-law fit"
summary: "Fit a power law to four illustrative compute-optimal points in log-log space using ordinary least squares, verify with NumPy, and check the token exponent."
---

The Chinchilla paper argued that optimal parameter count $N$ and training token count $D$ both grow as power laws of compute budget $C$. Before fitting curves across hundreds of real training runs, practice the fitting pipeline on four clean numbers where you can check every single step by hand. This reproduction fits a line in log-log space, compares your manual slope against `np.polyfit`, inspects residuals, and checks the implied token-scaling exponent.

Drag left and right in the sketch below to tilt the candidate exponent (slope) around the mean of the four **illustrative** points. Watch the blue line, the orange residual segments and the residual sum of squares (RSS) in log-log space. The RSS hits its minimum right near `0.497`.

```p5
// @title Log-log power-law fit to four points
// @height 340
// @caption Drag left and right to tilt the slope b. Watch the residuals shrink near b = 0.497.
function sketch(p, size) {
  var xs = [17, 18, 19, 20];
  var ys = [Math.log10(3.0e7), Math.log10(9.8e7), Math.log10(2.9e8), Math.log10(9.5e8)];
  var xMean = 18.5;
  var yMean = (ys[0] + ys[1] + ys[2] + ys[3]) / 4;
  var slope = 0.4973;
  var PL = 64, PR = 28, PT = 28, PB = 48;
  var X0 = 16.5, X1 = 20.5, Y0 = 7.0, Y1 = 9.5;
  function xOf(v) { return PL + (v - X0) / (X1 - X0) * (p.width - PL - PR); }
  function yOf(v) { return p.height - PB - (v - Y0) / (Y1 - Y0) * (p.height - PT - PB); }
  function inside() { return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height; }
  function setSlope(mx) {
    slope = p.constrain(p.map(mx, PL, p.width - PR, 0.2, 0.8), 0.2, 0.8);
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { if (inside()) setSlope(p.mouseX); };
  p.mouseDragged = function () { if (inside()) setSlope(p.mouseX); };
  p.keyPressed = function () {
    if (!inside()) return;
    if (p.keyCode === p.LEFT_ARROW) { slope = Math.max(0.2, slope - 0.01); return false; }
    if (p.keyCode === p.RIGHT_ARROW) { slope = Math.min(0.8, slope + 0.01); return false; }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var gx = 17; gx <= 20; gx++) p.line(xOf(gx), PT, xOf(gx), p.height - PB);
    for (var gy = 7.0; gy <= 9.5; gy += 0.5) p.line(PL, yOf(gy), p.width - PR, yOf(gy));

    p.stroke(20, 24, 31);
    p.line(PL, p.height - PB, p.width - PR, p.height - PB);
    p.line(PL, PT, PL, p.height - PB);

    // Best-fit reference line (teal)
    var bestB = 0.4973;
    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    p.line(xOf(X0), yOf(yMean + bestB * (X0 - xMean)), xOf(X1), yOf(yMean + bestB * (X1 - xMean)));

    // Candidate line (cobalt)
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.line(xOf(X0), yOf(yMean + slope * (X0 - xMean)), xOf(X1), yOf(yMean + slope * (X1 - xMean)));

    // Residual segments and data points
    var rss = 0;
    for (var i = 0; i < xs.length; i++) {
      var pred = yMean + slope * (xs[i] - xMean);
      var diff = ys[i] - pred;
      rss += diff * diff;
      p.stroke(255, 79, 31);
      p.strokeWeight(2);
      p.line(xOf(xs[i]), yOf(ys[i]), xOf(xs[i]), yOf(pred));
      p.noStroke();
      p.fill(255, 79, 31);
      p.circle(xOf(xs[i]), yOf(ys[i]), 10);
    }

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.CENTER, p.TOP);
    for (var tx = 17; tx <= 20; tx++) p.text("1e" + tx, xOf(tx), p.height - PB + 6);
    p.text("Compute budget C (log10 scale)", (PL + p.width - PR) / 2, p.height - 20);
    p.textAlign(p.RIGHT, p.CENTER);
    for (var ty = 7.0; ty <= 9.5; ty += 0.5) p.text(ty.toFixed(1), PL - 8, yOf(ty));

    p.textAlign(p.LEFT, p.TOP);
    p.fill(36, 70, 216);
    p.text("Candidate slope b = " + slope.toFixed(3), PL + 12, PT + 6);
    p.fill(20, 24, 31);
    p.text("Log10 RSS = " + rss.toFixed(6), PL + 12, PT + 26);
    p.fill(14, 140, 122);
    p.text("Best OLS slope = 0.4973 (teal line)", PL + 12, PT + 46);
  };
}
```

## The power-law equations

Assume optimal model size follows a power law of compute:

$$
N_{\text{opt}} = k \, C^{b}
$$

Here $C$ is the training compute budget in FLOPs, $N_{\text{opt}}$ is the parameter count achieving the lowest loss for that budget, $k$ is a constant prefactor, and $b$ is the scaling exponent. Taking the base-10 logarithm of both sides turns the curve into a straight line:

$$
\log_{10}(N_{\text{opt}}) = \underbrace{\log_{10}(k)}_{a} + b \log_{10}(C)
$$

Write $x_i = \log_{10}(C_i)$ and $y_i = \log_{10}(N_i)$. Ordinary least squares (OLS) gives the unique slope and intercept that minimize the sum of squared residuals $\sum_i (y_i - (a + b x_i))^2$:

$$
b = \frac{\sum_i (x_i - \bar{x})(y_i - \bar{y})}{\sum_i (x_i - \bar{x})^2}, \qquad a = \bar{y} - b\,\bar{x}, \qquad k = 10^{a}
$$

Here $\bar{x}$ and $\bar{y}$ are the sample means of $x_i$ and $y_i$.

Once $b$ is known, the compute approximation $C \approx 6 N D$ fixes the token-count scaling too: $D = C / (6 N) \propto C^{1 - b}$. That means the parameter exponent $b_N$ and the token exponent $b_D$ must sum to exactly `1.0`.

## The worked example

Start with four **illustrative** compute-optimal training runs (chosen to sit close to square-root scaling with small measurement noise, not measurements from the Chinchilla paper):

| Budget $C$ (FLOPs) | Optimal params $N$ | $x = \log_{10}(C)$ | $y = \log_{10}(N)$ |
|---|---|---|---|
| `1e17` | `30.0M` | `17.0` | `7.477` |
| `1e18` | `98.0M` | `18.0` | `7.991` |
| `1e19` | `290.0M` | `19.0` | `8.462` |
| `1e20` | `950.0M` | `20.0` | `8.978` |

Walk through the arithmetic step by step:

1. **Means.** $\bar{x} = (17 + 18 + 19 + 20) / 4 = 18.5$ and $\bar{y} = 8.227$.
2. **Sums of products and squares.** The centered $x$ values are `[-1.5, -0.5, 0.5, 1.5]`, so $S_{xx} = \sum (x_i - \bar{x})^2 = 5.0$. Computing with full floating-point precision gives $S_{xy} = \sum (x_i - \bar{x})(y_i - \bar{y}) = 2.486$.
3. **Slope and intercept.** $b = S_{xy} / S_{xx} = 0.4973$, and $a = \bar{y} - b\,\bar{x} = -0.9729$. Exponentiating the intercept yields the prefactor $k = 10^{-0.9729} = 0.1064$.
4. **Fit check.** Compute predictions $\hat{y}_i = a + b x_i$, residuals $y_i - \hat{y}_i$, residual sum of squares `RSS = 0.000380`, and $R^2 = 0.99969$.

| Budget $C$ | Actual $N$ | Fitted $\hat{N}$ | Log residual | Relative error |
|---|---|---|---|---|
| `1e17` | `30.0M` | `30.3M` | `-0.004` | `+0.94%` |
| `1e18` | `98.0M` | `95.2M` | `+0.0128` | `-2.89%` |
| `1e19` | `290.0M` | `299.1M` | `-0.0134` | `+3.13%` |
| `1e20` | `950.0M` | `939.9M` | `+0.0047` | `-1.07%` |

Every fitted point lands within about 3% of the observed value. Tilt the slope away from `0.4973` (while keeping the line anchored at $(\bar{x}, \bar{y})$) and the RSS jumps sharply: `0.000416` at `0.50`, `0.108863` at `0.35`, and `0.116969` at `0.65`.

5. **Implied token scaling and extrapolation.** Fitting `D = C / (6 N)` against `C` gives `b_D = 0.5027`, confirming `b_N + b_D = 1.0`. Extrapolating one order of magnitude to $C = 10^{21}$ FLOPs predicts `2.954B` parameters and `56.427B` tokens, a ratio of `19.104` tokens per parameter.

## Try it in Python

This NumPy script runs both the manual OLS formulas and `np.polyfit`, prints every residual and relative error, checks the conservation law `b_N + b_D = 1.0`, and compares wrong slopes.

```python
import numpy as np

# Four illustrative compute-optimal (C, N) points
C = np.array([1e17, 1e18, 1e19, 1e20], dtype=float)
N = np.array([3.0e7, 9.8e7, 2.9e8, 9.5e8], dtype=float)

x = np.log10(C)
y = np.log10(N)

x_mean = float(np.mean(x))
y_mean = float(np.mean(y))
dx = x - x_mean
dy = y - y_mean
s_xx = float(np.sum(dx * dx))
s_xy = float(np.sum(dx * dy))
b = s_xy / s_xx
a = y_mean - b * x_mean
k = 10.0 ** a

print("x = log10(C):", np.round(x, 3))
print("y = log10(N):", np.round(y, 3))
print("mean(x):", round(x_mean, 3), "mean(y):", round(y_mean, 3))
print("S_xx:", round(s_xx, 3), "S_xy:", round(s_xy, 3))
print("manual slope b:", round(b, 4))
print("manual intercept a:", round(a, 4))
print("prefactor k = 10^a:", f"{k:.4f}")

b_np, a_np = np.polyfit(x, y, deg=1)
print("polyfit slope:", round(float(b_np), 4), "intercept:", round(float(a_np), 4))
print("slope matches:", bool(np.isclose(b, b_np)))

y_hat = a + b * x
resid = y - y_hat
rss = float(np.sum(resid ** 2))
tss = float(np.sum(dy ** 2))
r2 = 1.0 - rss / tss
N_hat = 10.0 ** y_hat

print("log10 predictions:", np.round(y_hat, 4))
print("log10 residuals:", np.round(resid, 4))
print("RSS:", f"{rss:.6f}")
print("R^2:", round(r2, 5))
for ci, ni, nhi in zip(C, N, N_hat):
    rel_err = 100.0 * (nhi - ni) / ni
    print(f"C={ci:.0e}: actual={ni/1e6:>6.1f}M, fit={nhi/1e6:>6.1f}M, err={rel_err:>+5.2f}%")

D = C / (6.0 * N)
b_D, _ = np.polyfit(x, np.log10(D), deg=1)
print("implied token slope b_D:", round(float(b_D), 4))
print("b_N + b_D:", round(float(b + b_D), 6))

for cand in [0.35, 0.50, 0.65]:
    cand_y = y_mean + cand * (x - x_mean)
    print(f"RSS at slope {cand:.2f}: {float(np.sum((y - cand_y) ** 2)):.6f}")

N_21 = k * (1e21 ** b)
D_21 = 1e21 / (6.0 * N_21)
print("extrapolated N at 1e21 (billions):", round(float(N_21 / 1e9), 3))
print("extrapolated D at 1e21 (billions):", round(float(D_21 / 1e9), 3))
print("extrapolated D/N at 1e21:", round(float(D_21 / N_21), 3))
```

## Checklist for a full reproduction

When applying this fit to real training runs rather than four synthetic points, run these checks before trusting an extrapolation:

- [ ] **Exact compute accounting:** verify whether your FLOPs count uses the $6ND$ shortcut or includes embedding and attention costs, and keep the convention identical across all runs.
- [ ] **Wide budget span:** fit across several orders of magnitude of $C$; fitting only a 2x range lets small validation-loss noise swing the slope wildly.
- [ ] **Residual inspection:** plot residuals versus $\log_{10}(C)$. Curved residuals mean a single straight line (pure power law) is not capturing the true shape.
- [ ] **Hold-out budget check:** fit on the smallest budgets and test how closely the line predicts the largest budget you actually trained, instead of trusting $R^2$ on training points alone.
- [ ] **Exponent conservation check:** fit both $N_{\text{opt}}(C)$ and $D_{\text{opt}}(C)$ independently and assert $b_N + b_D \approx 1$.
- [ ] **Uncertainty bounds:** bootstrap or perturb individual points to see how sensitive the exponent is to noisy optimum estimates.

## Where this shows up in LLMs

Before launching a costly pretraining run, teams run smaller isoFLOP sweeps, extract the lowest-loss parameter count at each budget, and fit exactly this kind of log-log linear regression. Notice how sensitive extrapolation is: even a tiny change in slope compounds over multiple orders of magnitude of compute, so checking residuals and hold-out budgets matters far more than reporting a single rounded $R^2$.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why do we take logarithms of both C and N before running linear regression to fit a power law?",
      "options": [
        "Because logarithms remove all measurement noise",
        "Taking logs turns N = k C^b into a straight line whose slope is the exponent b and whose intercept is log(k)",
        "Because np.polyfit cannot accept numbers larger than 100",
        "To force the exponent b to equal exactly 0.5"
      ],
      "answer": 1,
      "explain": "Log-transforming converts multiplication and exponentiation into addition and scaling, allowing ordinary least squares to solve for the exponent and prefactor directly."
    },
    {
      "q": "In the worked example, the fitted parameter exponent is b_N = 0.4973. Using C = 6 N D, what is the implied token-count exponent b_D?",
      "options": [
        "0.4973",
        "1.4973",
        "0.5027",
        "0.2500"
      ],
      "answer": 2,
      "explain": "Since D = C / (6 N), subtracting exponents gives b_D = 1 - b_N = 1 - 0.4973 = 0.5027. The two exponents always sum to 1."
    },
    {
      "q": "What happened to the log10 residual sum of squares (RSS) when the slope was changed from the OLS fit (0.4973) to 0.35?",
      "options": [
        "It jumped from 0.000380 to 0.108863 (over 280x larger)",
        "It dropped to zero",
        "It stayed exactly the same",
        "It became negative"
      ],
      "answer": 0,
      "explain": "The OLS slope uniquely minimizes RSS. Tilting the line away to 0.35 leaves large squared vertical errors at the endpoints."
    },
    {
      "q": "Which check is strongest for verifying that a power-law fit will extrapolate reliably to a larger budget?",
      "options": [
        "Checking only that R^2 on the four fitted points exceeds 0.99",
        "Converting FLOPs to scientific notation",
        "Setting the learning rate to zero",
        "Holding out the largest budget run, fitting on the smaller runs, and measuring prediction error on the held-out point"
      ],
      "answer": 3,
      "explain": "High training R^2 across a few points does not catch curvature or noise sensitivity. A held-out budget directly tests extrapolation accuracy."
    }
  ]
}
```
