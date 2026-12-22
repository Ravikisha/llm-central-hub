---
title: "Rate-distortion and the information bottleneck"
summary: "Rate-distortion theory bounds the bits needed to stay within an error budget, and the information bottleneck trades compression for task relevance."
---

Lossless compression cannot beat entropy, yet many systems happily trade a small error for a smaller message. Rate-distortion theory gives the minimum bits per symbol required to stay inside an error budget. The information bottleneck adapts that tradeoff to representation learning, discarding nuisance input details while keeping information about a target. It builds on [Information and entropy](/courses/math/information-and-entropy) and [Gaussian distributions](/courses/math/gaussian-distributions).

## Trading bits for error

Drag across the plot to change the distortion budget $D$. Click either pill at the top right to switch between a binary source ($p = 0.3$, Hamming error) and a Gaussian source ($\sigma^2 = 4$, squared error). Watch the required rate drop to zero at the maximum useful distortion.

```p5
// @title Rate-distortion curves for binary and Gaussian sources
// @height 340
// @caption Drag across the plot to change distortion D. Click Binary or Gaussian to switch sources.
function sketch(p, size) {
  var mode = "binary", dBin = 0.10, dGauss = 1.00, pSrc = 0.3, varSrc = 4.0;
  function hb(v) {
    if (v <= 0 || v >= 1) return 0;
    return -(v * Math.log(v) + (1 - v) * Math.log(1 - v)) / Math.LN2;
  }
  function rate(d) {
    if (mode === "binary") return d >= pSrc ? 0 : hb(pSrc) - hb(Math.max(0, d));
    return d >= varSrc ? 0 : 0.5 * Math.log(varSrc / Math.max(0.15, d)) / Math.LN2;
  }
  function layout() {
    return { L: 58, R: p.width - 24, T: 52, B: p.height - 46,
      dMax: mode === "binary" ? 0.5 : 4.5, rMax: mode === "binary" ? 1.0 : 2.6 };
  }
  function pills() {
    return { b: { x: p.width - 228, y: 12, w: 104, h: 24 }, g: { x: p.width - 116, y: 12, w: 104, h: 24 } };
  }
  function updateD() {
    var lo = layout();
    if (p.mouseY < lo.T - 8 || p.mouseY > lo.B + 12) return;
    var f = p.constrain((p.mouseX - lo.L) / (lo.R - lo.L), 0, 1);
    if (mode === "binary") dBin = f * lo.dMax;
    else dGauss = Math.max(0.15, f * lo.dMax);
  }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mousePressed = function () {
    var pl = pills();
    if (p.mouseY >= 12 && p.mouseY <= 36) {
      if (p.mouseX >= pl.b.x && p.mouseX <= pl.b.x + pl.b.w) { mode = "binary"; return; }
      if (p.mouseX >= pl.g.x && p.mouseX <= pl.g.x + pl.g.w) { mode = "gaussian"; return; }
    }
    updateD();
  };
  p.mouseDragged = updateD;
  p.draw = function () {
    p.background(250, 250, 251);
    var lo = layout(), pl = pills();
    function X(d) { return lo.L + (d / lo.dMax) * (lo.R - lo.L); }
    function Y(r) { return lo.B - (r / lo.rMax) * (lo.B - lo.T); }
    function drawPill(box, label, active) {
      p.fill(active ? 36 : 250, active ? 70 : 250, active ? 216 : 251);
      p.stroke(active ? 36 : 20, active ? 70 : 24, active ? 216 : 31, active ? 255 : 30);
      p.rect(box.x, box.y, box.w, box.h, 5);
      p.noStroke(); p.textAlign(p.CENTER, p.CENTER); p.textSize(13);
      p.fill(active ? 250 : 20, active ? 250 : 24, active ? 251 : 31);
      p.text(label, box.x + box.w / 2, box.y + box.h / 2);
    }
    drawPill(pl.b, "Binary p=0.3", mode === "binary");
    drawPill(pl.g, "Gaussian var=4", mode === "gaussian");
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    var steps = mode === "binary" ? 5 : 4;
    for (var g = 0; g <= steps; g++) p.line(lo.L, Y((g / steps) * lo.rMax), lo.R, Y((g / steps) * lo.rMax));
    p.stroke(20, 24, 31);
    p.line(lo.L, lo.B, lo.R, lo.B); p.line(lo.L, lo.T, lo.L, lo.B);
    p.noStroke(); p.fill(110, 118, 129); p.textAlign(p.RIGHT, p.CENTER); p.textSize(13);
    for (g = 0; g <= steps; g++) p.text(((g / steps) * lo.rMax).toFixed(1), lo.L - 8, Y((g / steps) * lo.rMax));
    p.textAlign(p.CENTER, p.TOP);
    for (g = 0; g <= 5; g++) {
      var dv = (g / 5) * lo.dMax;
      p.text(dv.toFixed(mode === "binary" ? 2 : 1), X(dv), lo.B + 6);
    }
    p.text("Distortion budget D", (lo.L + lo.R) / 2, lo.B + 26);
    p.noFill(); p.stroke(36, 70, 216); p.strokeWeight(2.5);
    p.beginShape();
    var startD = mode === "binary" ? 0 : 0.15;
    for (var i = 0; i <= 180; i++) {
      var d = startD + (i / 180) * (lo.dMax - startD);
      p.vertex(X(d), Y(Math.min(rate(d), lo.rMax)));
    }
    p.endShape();
    var curD = mode === "binary" ? dBin : dGauss, curR = rate(curD);
    p.stroke(255, 79, 31); p.strokeWeight(1.5);
    p.line(X(curD), lo.B, X(curD), Y(curR));
    p.noStroke(); p.fill(255, 79, 31); p.circle(X(curD), Y(curR), 11);
    p.fill(20, 24, 31); p.textAlign(p.LEFT, p.TOP);
    p.text("D = " + curD.toFixed(2) + "  R(D) = " + curR.toFixed(3) + " bits", lo.L, 14);
    p.fill(14, 140, 122); p.textAlign(p.CENTER, p.BOTTOM);
    p.text("R = 0 here", X(mode === "binary" ? 0.3 : 4.0), lo.B - 8);
  };
}
```

## Rate-distortion function

Lossy coding maps source $X$ to reconstruction $\hat{X}$ via a channel $p(\hat{x} \mid x)$ while measuring mismatch with a non-negative distortion function $d(x, \hat{x})$.

**Mutual information** quantifies how much $\hat{X}$ reveals about $X$:

$$
I(X; \hat{X}) = \sum_{x, \hat{x}} p(x, \hat{x}) \log_2 \frac{p(x, \hat{x})}{p(x)p(\hat{x})} = H(X) - H(X \mid \hat{X})
$$

Here $p(x, \hat{x}) = p(x)p(\hat{x} \mid x)$ is the joint distribution, $H(X)$ is source entropy, and $H(X \mid \hat{X})$ is remaining uncertainty. Equivalently, $I(X; \hat{X}) = D_{\mathrm{KL}}(p(x, \hat{x}) \,\|\, p(x)p(\hat{x}))$ (see [KL divergence and maximum likelihood](/courses/math/kl-divergence-and-mle)).

The **information rate-distortion function** minimizes mutual information subject to average distortion at most $D$:

$$
R(D) = \min_{p(\hat{x} \mid x):\, \mathbb{E}[d(X, \hat{X})] \le D} I(X; \hat{X})
$$

Here $\mathbb{E}[d(X, \hat{X})]$ is expected distortion under $p(x)p(\hat{x} \mid x)$. For every source, $R(D)$ is non-negative, non-increasing, and convex in $D$: each additional bit buys less error reduction.

**Theorem (Shannon's rate-distortion theorem).** For an i.i.d. source $p(x)$ and bounded single-letter distortion $d(x, \hat{x})$, rate $R(D)$ is asymptotically achievable with long block codes at average distortion at most $D$, and no code below $R(D)$ meets that distortion bound. (For a Gaussian source under squared error, the same formula holds for any finite variance.)

## Binary source case

Let $X \sim \mathrm{Bernoulli}(p)$ with $0 \le p \le 1/2$ and **Hamming distortion** $d(x, \hat{x}) = 1$ if $x \ne \hat{x}$ else $0$, so expected distortion equals bit-flip probability $P(X \ne \hat{X})$.

Writing $H_b(v) = -v \log_2 v - (1 - v)\log_2(1 - v)$:

$$
R(D) = \begin{cases} H_b(p) - H_b(D), & 0 \le D \le p \\ 0, & D > p \end{cases}
$$

(If $p > 1/2$, replace $p$ by $\min(p, 1 - p)$.) At $D = 0$, $R(0) = H_b(p)$ recovers lossless coding. At $D = p$, always outputting $\hat{X} = 0$ spends $0$ bits with average error $p$.

The achieving test channel works backward: choose $\hat{X} \sim \mathrm{Bernoulli}(q)$ and flip it independently with probability $D$ to get $X$. Matching $P(X = 1) = p$ gives:

$$
q = \frac{p - D}{1 - 2D}
$$

which is valid ($0 \le q \le 1/2$) for $0 \le D \le p < 1/2$.

## Gaussian source case

Let $X \sim \mathcal{N}(0, \sigma^2)$ with $\sigma^2 > 0$ and **squared-error distortion** $d(x, \hat{x}) = (x - \hat{x})^2$, so $D$ is mean squared error (MSE). While lossless coding of a continuous value needs infinitely many bits, finite MSE needs only:

$$
R(D) = \begin{cases} \dfrac{1}{2} \log_2\!\left(\dfrac{\sigma^2}{D}\right), & 0 < D \le \sigma^2 \\ 0, & D > \sigma^2 \end{cases}
$$

In nats, use $\ln$ instead of $\log_2$. Every extra bit halves residual standard deviation and cuts MSE by $4$. At $D = \sigma^2$, outputting $\hat{X} = 0$ costs $0$ bits.

The achieving channel sets $\hat{X} \sim \mathcal{N}(0, \sigma^2 - D)$ and adds independent noise $E \sim \mathcal{N}(0, D)$, yielding $X = \hat{X} + E$ with $\mathrm{Var}(X) = \sigma^2$, MSE $D$, and $I(X; \hat{X}) = h(X) - h(X \mid \hat{X}) = \frac{1}{2}\log_2(\sigma^2 / D)$ bits (where $h$ is differential entropy). For independent Gaussians with unequal variances, reverse water-filling assigns zero bits to coordinates whose variance sits below a shared distortion threshold.

## Worked example

**Binary source.** Take $p = 0.3$ and $D = 0.1$. Here $H_b(0.3) = 0.8813$ and $H_b(0.1) = 0.4690$, so $R(0.1) = 0.4123$ bits. The backward parameter is $q = (0.3 - 0.1) / (1 - 0.2) = 0.25$, producing the joint distribution:

| | $\hat{X} = 0$ ($0.75$) | $\hat{X} = 1$ ($0.25$) | Row sum $P(X)$ |
|---|---|---|---|
| $X = 0$ | 0.675 | 0.025 | 0.700 |
| $X = 1$ | 0.075 | 0.225 | 0.300 |

Expected Hamming error is $0.025 + 0.075 = 0.100$. Computing $I(X; \hat{X})$ directly from these four entries returns $0.4123$ bits.

**Gaussian source.** For $\sigma^2 = 4$: at $D = 4.0$, $R = 0.0$ bits ($0.0$ nats); at $D = 1.0$, $R = 1.0$ bit ($0.6931$ nats); at $D = 0.25$, $R = 2.0$ bits ($1.3863$ nats).

## Information bottleneck objective

Rather than reconstructing raw input $X$, supervised learning usually aims to keep information about a target $Y$. The **information bottleneck (IB)** method (Naftali Tishby, Fernando C. Pereira, and William Bialek, 1999) forms a Markov chain $Y \to X \to Z$ (so representation $Z$ depends on $Y$ only through $X$) and minimizes:

$$
\mathcal{L}_{\mathrm{IB}}[p(z \mid x)] = I(X; Z) - \beta\, I(Z; Y)
$$

Here $I(X; Z)$ penalizes input bits kept in $Z$, $I(Z; Y)$ rewards task-relevant bits preserved about $Y$, and $\beta \ge 0$ controls the tradeoff. At $\beta = 0$, $Z$ collapses to a constant. As $\beta \to \infty$, preserving $I(Z; Y)$ dominates. Equivalently, IB replaces raw distortion with expected KL divergence $\mathbb{E}[D_{\mathrm{KL}}(p(y \mid x) \,\|\, p(y \mid z))]$.

## Representation learning

Suppose $X \in \{0, 1, 2, 3\}$ is uniform ($2$ bits), with states `0, 1` having $P(Y = 1 \mid x) = 0.9$ and states `2, 3` having $P(Y = 1 \mid x) = 0.1$. The lower bit of $X$ is pure nuisance noise, and $I(X; Y) = H_b(0.5) - H_b(0.1) = 0.531$ bits.

| Encoder $Z = f(X)$ | $I(X; Z)$ | $I(Z; Y)$ | $\mathcal{L}_{\mathrm{IB}}$ ($\beta = 0.5$) | $\mathcal{L}_{\mathrm{IB}}$ ($\beta = 3.0$) |
|---|---|---|---|---|
| Identity (`0, 1, 2, 3`) | 2.000 | 0.531 | 1.7345 | 0.407 |
| Shape only (`0, 0, 1, 1`) | 1.000 | 0.531 | 0.7345 | -0.593 |
| Constant (`0, 0, 0, 0`) | 0.000 | 0.000 | 0.0000 | 0.000 |

At $\beta = 0.5$, constant wins ($0.0$). At $\beta = 3.0$, shape only wins ($-0.593$): it drops the nuisance bit without losing any signal about $Y$.

Plotting $(I(X; Z), I(Z; Y))$ gives the **information plane**. In high dimensions, exact mutual information is intractable, so variational bottlenecks bound $I(X; Z)$ by a KL penalty to a prior and approximate $-I(Z; Y)$ with cross-entropy. Whether standard gradient descent always shows a distinct compression phase remains debated and depends on architecture and activations.

## Try it in Python

```python
import math
import numpy as np

def h_bin(v):
    if v <= 0.0 or v >= 1.0:
        return 0.0
    return -(v * math.log2(v) + (1.0 - v) * math.log2(1.0 - v))

def mutual_info(joint):
    joint = np.asarray(joint, dtype=float)
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    mask = joint > 0
    return float(np.sum(joint[mask] * np.log2(joint[mask] / (px @ py)[mask])))

# Binary rate-distortion: p = 0.3, D = 0.1
p, D = 0.3, 0.1
q = (p - D) / (1.0 - 2.0 * D)
joint_bin = np.array([
    [(1.0 - q) * (1.0 - D), q * D],
    [(1.0 - q) * D,         q * (1.0 - D)],
])
print("H_b(0.3):", round(h_bin(p), 4), "H_b(0.1):", round(h_bin(D), 4))
print("Binary R(0.1):", round(h_bin(p) - h_bin(D), 4))
print("q:", round(q, 4), "I(X; X_hat):", round(mutual_info(joint_bin), 4))
print("Hamming error:", round(joint_bin[0, 1] + joint_bin[1, 0], 4))

# Gaussian rate-distortion: variance = 4
var = 4.0
for d in [4.0, 1.0, 0.25]:
    print(f"Gaussian D={d:>4}: R={round(0.5 * math.log2(var / d), 4)} bits ({round(0.5 * math.log(var / d), 4)} nats)")

rng = np.random.default_rng(0)
x_hat = rng.normal(0.0, math.sqrt(var - 1.0), size=200000)
x = x_hat + rng.normal(0.0, math.sqrt(1.0), size=200000)
print("MC check (D=1): Var(X)=", round(float(np.var(x)), 3), "MSE=", round(float(np.mean((x - x_hat) ** 2)), 3))

# Discrete Information Bottleneck
p_x = np.array([0.25, 0.25, 0.25, 0.25])
p_y_given_x = np.array([[0.9, 0.1], [0.9, 0.1], [0.1, 0.9], [0.1, 0.9]])
joint_xy = p_x[:, None] * p_y_given_x
print("I(X; Y):", round(mutual_info(joint_xy), 4), "bits")

for name, mapping in [("identity", [0, 1, 2, 3]), ("shape_only", [0, 0, 1, 1]), ("constant", [0, 0, 0, 0])]:
    k_z = max(mapping) + 1
    joint_xz = np.zeros((4, k_z))
    joint_zy = np.zeros((k_z, 2))
    for i, z in enumerate(mapping):
        joint_xz[i, z] += p_x[i]
        joint_zy[z, :] += joint_xy[i, :]
    ixz, izy = mutual_info(joint_xz), mutual_info(joint_zy)
    print(f"{name:>10}: I(X;Z)={round(ixz, 4)}, I(Z;Y)={round(izy, 4)}, L(0.5)={round(ixz - 0.5 * izy, 4)}, L(3.0)={round(ixz - 3.0 * izy, 4)}")
```

## Where this shows up in LLMs

Weight quantization and KV-cache compression are applied rate-distortion problems: cutting precision shrinks memory while limiting output cross-entropy distortion. Because unequal variances require unequal bit allocation, outlier channels motivate per-channel scaling and mixed precision. Token compression, discrete latent autoencoders, and prompt summarization act like information bottlenecks, discarding surface phrasing while keeping task-relevant bits.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "For a Gaussian source with variance 4, how many bits per sample does reducing MSE from D = 1.0 to D = 0.25 require?",
      "options": ["0.5 extra bits", "1.0 extra bit", "2.0 extra bits", "4.0 extra bits"],
      "answer": 1,
      "explain": "At D = 1.0 the rate is 1.0 bit and at D = 0.25 the rate is 2.0 bits, so cutting MSE by 4 costs 1.0 extra bit per sample. Saying 2.0 confuses total rate with the difference."
    },
    {
      "q": "In the binary example (p = 0.3, D = 0.1), what happens when D rises to 0.3 or higher?",
      "options": [
        "R(D) becomes negative",
        "R(D) stays at 0.4123 bits",
        "R(D) equals 0.3 bits",
        "R(D) becomes 0 bits because predicting 0 always meets the error budget"
      ],
      "answer": 3,
      "explain": "Always outputting 0 needs zero bits and has Hamming error p = 0.3. Mutual information and R(D) cannot be negative."
    },
    {
      "q": "In the information bottleneck table at beta = 3.0, why does shape only beat identity?",
      "options": [
        "It keeps I(Z; Y) = 0.531 bits while cutting I(X; Z) from 2.0 to 1.0 bits",
        "It raises I(Z; Y) above I(X; Y)",
        "It lowers beta automatically",
        "It keeps more nuisance noise"
      ],
      "answer": 0,
      "explain": "No encoder can push I(Z; Y) above I(X; Y). Shape only ties identity on relevance (0.531 bits) while saving 1 full bit of compression cost."
    },
    {
      "q": "In L = I(X; Z) - beta * I(Z; Y), what does setting beta = 0 optimize?",
      "options": [
        "Lossless reconstruction of X",
        "Task accuracy regardless of representation size",
        "Pure compression, driving I(X; Z) to 0",
        "Hamming distortion directly"
      ],
      "answer": 2,
      "explain": "When beta = 0, the relevance term vanishes and the objective simply minimizes I(X; Z), reaching 0 for a constant representation independent of X."
    }
  ]
}
```
