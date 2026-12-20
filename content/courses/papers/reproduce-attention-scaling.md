---
title: "Reproduce attention scaling measurements"
summary: "Measure how self-attention score counts, causal pairs and block FLOPs grow with sequence length in NumPy, then fit their log-log scaling exponents."
---

Every transformer lesson warns that self-attention is quadratic in sequence length $n$. Instead of taking that claim on faith, measure it directly with NumPy. By constructing real query and key matrices across doubling sequence lengths, counting matrix entries and fitting power-law exponents in log-log space, you can watch exact quadratic scaling appear alongside two subtle cases whose fitted exponents sit slightly *below* 2 at short lengths.

Drag left and right in the sketch below to sweep sequence length $n$ from `16` to `512` on log-log axes. Compare the blue quadratic curve ($n^2$, score matrix size) against the teal causal curve ($n(n+1)/2$) and the grey linear reference ($n$). Notice how the gap widens rapidly as $n$ doubles.

```p5
// @title Score count scaling across sequence length
// @height 340
// @caption Drag left and right (or press arrow keys) to sweep sequence length n on log-log axes.
function sketch(p, size) {
  var logN = 6; // n = 64
  var X0 = 4, X1 = 9; // log2(16)=4 to log2(512)=9
  var Y0 = 1, Y1 = 6; // log10(10) to log10(1e6)
  var PL = 64, PR = 24, PT = 28, PB = 48;
  function xOf(ln2) { return PL + (ln2 - X0) / (X1 - X0) * (p.width - PL - PR); }
  function yOf(lv10) { return p.height - PB - (lv10 - Y0) / (Y1 - Y0) * (p.height - PT - PB); }
  function inside() { return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height; }
  function setLogN(mx) {
    logN = p.constrain(p.map(mx, PL, p.width - PR, X0, X1), X0, X1);
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { if (inside()) setLogN(p.mouseX); };
  p.mouseDragged = function () { if (inside()) setLogN(p.mouseX); };
  p.keyPressed = function () {
    if (!inside()) return;
    if (p.keyCode === p.LEFT_ARROW) { logN = Math.max(X0, logN - 0.1); return false; }
    if (p.keyCode === p.RIGHT_ARROW) { logN = Math.min(X1, logN + 0.1); return false; }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var lx = X0; lx <= X1; lx++) p.line(xOf(lx), PT, xOf(lx), p.height - PB);
    for (var ly = Y0; ly <= Y1; ly++) p.line(PL, yOf(ly), p.width - PR, yOf(ly));

    p.stroke(20, 24, 31);
    p.line(PL, p.height - PB, p.width - PR, p.height - PB);
    p.line(PL, PT, PL, p.height - PB);

    // Linear reference n (muted)
    p.stroke(110, 118, 129);
    p.strokeWeight(1.5);
    p.line(xOf(X0), yOf(Math.log10(Math.pow(2, X0))), xOf(X1), yOf(Math.log10(Math.pow(2, X1))));

    // Causal curve n(n+1)/2 (teal)
    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    var px = xOf(X0);
    var nStart = Math.pow(2, X0);
    var py = yOf(Math.log10(nStart * (nStart + 1) / 2));
    for (var s = X0 + 0.1; s <= X1 + 0.01; s += 0.1) {
      var ns = Math.pow(2, Math.min(s, X1));
      var nx = xOf(Math.min(s, X1));
      var ny = yOf(Math.log10(ns * (ns + 1) / 2));
      p.line(px, py, nx, ny);
      px = nx;
      py = ny;
    }

    // Full score count n^2 (cobalt)
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.line(xOf(X0), yOf(Math.log10(Math.pow(2, 2 * X0))), xOf(X1), yOf(Math.log10(Math.pow(2, 2 * X1))));

    // Active point
    var n = Math.round(Math.pow(2, logN));
    var scores = n * n;
    var causal = n * (n + 1) / 2;
    var cx = xOf(Math.log2(n));
    var cy = yOf(Math.log10(scores));
    p.stroke(255, 79, 31);
    p.strokeWeight(1.5);
    p.line(cx, p.height - PB, cx, cy);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(cx, cy, 12);

    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.CENTER, p.TOP);
    for (var tx = X0; tx <= X1; tx++) p.text(Math.pow(2, tx), xOf(tx), p.height - PB + 6);
    p.text("Sequence length n (log scale)", (PL + p.width - PR) / 2, p.height - 20);
    p.textAlign(p.RIGHT, p.CENTER);
    for (var ty = Y0; ty <= Y1; ty++) p.text("1e" + ty, PL - 8, yOf(ty));

    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("n = " + n + " tokens", PL + 12, PT + 6);
    p.fill(36, 70, 216);
    p.text("Full scores n^2 = " + scores.toLocaleString() + " (" + (scores * 4 / 1024).toFixed(1) + " KiB float32)", PL + 12, PT + 26);
    p.fill(14, 140, 122);
    p.text("Causal pairs = " + causal.toLocaleString() + " (" + (causal / scores).toFixed(3) + "x full)", PL + 12, PT + 46);
    p.fill(110, 118, 129);
    p.text("Grey line: linear n", PL + 12, PT + 66);
  };
}
```

## What we measure and how we fit it

When a query matrix $Q \in \mathbb{R}^{n \times d_k}$ multiplies $K^\top \in \mathbb{R}^{d_k \times n}$, the score matrix $S = Q K^\top$ has shape $n \times n$. Suppose any cost metric $M(n)$ follows a power law:

$$
M(n) = c \, n^{\alpha} \iff \log_{10} M(n) = \log_{10}(c) + \alpha \log_{10}(n)
$$

Here $n$ is the sequence length, $M(n)$ is the measured cost (score count, causal pair count, or FLOPs), $c$ is the prefactor, and $\alpha$ is the scaling exponent. Fitting a straight line with `np.polyfit(np.log10(lengths), np.log10(counts), deg=1)` recovers $\alpha$ as the slope and $\log_{10}(c)$ as the intercept.

We track three metrics at a fixed head width $d_k = 16$:

- **Full score count:** $S_{\text{full}}(n) = n^2$ (exact entries in `Q @ K.T`, occupying $4 n^2$ bytes in float32).
- **Causal pair count:** $S_{\text{causal}}(n) = \frac{n(n+1)}{2}$ (lower-triangular unmasked entries).
- **Illustrative single-head block FLOPs:** linear projections (`Q, K, V, O`) take $8 n d_k^2$ operations, while attention matmuls (`Q @ K.T` and `weights @ V`) take $4 n^2 d_k$ operations.

## The worked example

Run `Q @ K.T` for doubling sequence lengths from `16` to `512` with `d_k = 16` in float32:

| Length $n$ | Full scores `n^2` | Float32 bytes | Causal pairs | Attention FLOPs | Total block FLOPs |
|---|---|---|---|---|---|
| 16 | 256 | 1,024 | 136 | 16,384 | 49,152 |
| 32 | 1,024 | 4,096 | 528 | 65,536 | 131,072 |
| 64 | 4,096 | 16,384 | 2,080 | 262,144 | 393,216 |
| 128 | 16,384 | 65,536 | 8,256 | 1,048,576 | 1,310,720 |
| 256 | 65,536 | 262,144 | 32,896 | 4,194,304 | 4,718,592 |
| 512 | 262,144 | 1,048,576 | 131,328 | 16,777,216 | 17,825,792 |

Look at three numbers that jump straight out of the fit:

1. **Exact full score exponent.** Every doubling of $n$ multiplies `scores.size` by exactly `4.0` (`[4.0, 4.0, 4.0, 4.0, 4.0]`). The log-log fit returns exponent `2.0` and prefactor `1.0` exactly.
2. **Causal pair count sits just under 2.** Because $\frac{n(n+1)}{2} = \frac{1}{2}n^2 + \frac{1}{2}n$, the linear term nudges the fitted exponent over $n \in [16, 512]$ slightly down to `1.9843` (prefactor `0.5476`). The fraction of unmasked entries shrinks from `0.5312` at $n = 16$ to `0.501` at $n = 512$, approaching its limit of `0.5`.
3. **Total block FLOPs blend linear and quadratic.** At `d_k = 16` and short lengths, the linear projection cost $8 n d_k^2$ is large relative to $4 n^2 d_k$. At $n = 16$, projections account for two-thirds of the `49,152` FLOPs (`32,768` vs `16,384`). So the fitted exponent over `[16, 512]` is only `1.7074`, even though the quadratic term dominates completely at large $n$.

Memory adds up fast even for one head: in float32, a single $n \times n$ score matrix occupies `16.0 MiB` at $n = 2048$ and `64.0 MiB` at $n = 4096$. Multiply that by dozens of heads, multiple layers and a batch of sequences, and you see why materializing the full score matrix becomes a bottleneck.

## Try it in Python

This script creates real float32 `Q` and `K` matrices, measures `scores.size`, `scores.nbytes` and causal counts, fits all three exponents with `np.polyfit`, and prints the doubling ratios and memory estimates.

```python
import numpy as np

rng = np.random.default_rng(0)
d_k = 16
lengths = np.array([16, 32, 64, 128, 256, 512], dtype=int)

score_counts, score_bytes, causal_counts, total_flops = [], [], [], []

for n in lengths:
    Q = rng.standard_normal((n, d_k)).astype(np.float32)
    K = rng.standard_normal((n, d_k)).astype(np.float32)
    scores = Q @ K.T
    n_scores = int(scores.size)
    n_bytes = int(scores.nbytes)
    n_causal = int(np.tril(np.ones((n, n), dtype=bool)).sum())
    flops_proj = 8 * n * d_k * d_k
    flops_attn = 4 * n * n * d_k
    flops_all = flops_proj + flops_attn

    score_counts.append(n_scores)
    score_bytes.append(n_bytes)
    causal_counts.append(n_causal)
    total_flops.append(flops_all)
    print(
        f"n={n:>3d}: scores={n_scores:>6d}, bytes={n_bytes:>7d}, "
        f"causal={n_causal:>6d}, attn_flops={flops_attn:>8d}, total_flops={flops_all:>8d}"
    )

score_counts = np.array(score_counts, dtype=float)
causal_counts = np.array(causal_counts, dtype=float)
total_flops = np.array(total_flops, dtype=float)

lx = np.log10(lengths)
slope_scores, int_scores = np.polyfit(lx, np.log10(score_counts), deg=1)
slope_causal, int_causal = np.polyfit(lx, np.log10(causal_counts), deg=1)
slope_flops, _ = np.polyfit(lx, np.log10(total_flops), deg=1)

print("score count exponent:", round(float(slope_scores), 4), "prefactor:", round(float(10**int_scores), 4))
print("causal count exponent:", round(float(slope_causal), 4), "prefactor:", round(float(10**int_causal), 4))
print("total FLOPs exponent (d=16):", round(float(slope_flops), 4))
print("doubling ratios (scores):", [round(float(r), 3) for r in score_counts[1:] / score_counts[:-1]])
print("causal / full at n=16:", round(float(causal_counts[0] / score_counts[0]), 4))
print("causal / full at n=512:", round(float(causal_counts[-1] / score_counts[-1]), 4))

for n_big in [2048, 4096]:
    mb = (n_big * n_big * 4) / (1024 * 1024)
    print(f"single-head float32 score matrix at n={n_big}: {mb:.1f} MiB")
```

## Checklist for a full reproduction

If you extend this script from counts and FLOPs to real wall-clock latency measurements on a CPU or GPU, check these details:

- [ ] **Count first, time second:** confirm the theoretical score count, byte count and doubling ratios before interpreting noisy timing curves.
- [ ] **Warm up before timing:** run several discarded iterations so allocator setup and library compilation do not distort small-$n$ timings.
- [ ] **Watch cache boundaries:** short matrices fit inside CPU cache while longer matrices spill to RAM, which can create a sudden kink in the fitted wall-clock exponent.
- [ ] **Record precision and hardware:** float32, float16 and bfloat16 change both memory usage (4 bytes vs 2 bytes per score) and peak matmul throughput.
- [ ] **Separate regimes:** fit small $n$ (projection-dominated) and large $n$ (attention-dominated) separately so a single line does not blur the crossover point $n \approx 2 d_k$.
- [ ] **Include batch size and head count:** multiply single-head score memory by `batch_size * num_heads * num_layers` to reflect training activation memory.

## Where this shows up in LLMs

Long-context scaling is bounded directly by the $n^2$ growth measured here. Techniques such as FlashAttention avoid writing the full $n \times n$ matrix to slow GPU memory by computing softmax in small tiles, keeping peak memory linear in $n$ even though the underlying attention arithmetic stays quadratic. Meanwhile, the crossover between projection cost ($O(n d^2)$) and attention cost ($O(n^2 d)$) explains why short prompts spend most of their compute in linear layers while very long prompts shift into attention.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "When sequence length n doubles from 128 to 256, by what factor does the size of the full Q K^T score matrix grow?",
      "options": [
        "2.0x",
        "3.0x",
        "4.0x",
        "8.0x"
      ],
      "answer": 2,
      "explain": "Because score count equals n^2, doubling n multiplies the matrix size by 2^2 = 4.0 (from 16,384 to 65,536 entries)."
    },
    {
      "q": "In the worked example with d_k = 16, why was the fitted exponent for total single-head block FLOPs (1.7074) lower than 2.0?",
      "options": [
        "The linear projection FLOPs scale as O(n), which contributes a large share of total compute at short sequence lengths",
        "Matrix multiplication scales logarithmically in NumPy",
        "The causal mask removed all quadratic terms",
        "The sequence length array was not sorted"
      ],
      "answer": 0,
      "explain": "Total FLOPs equal 8 n d_k^2 + 4 n^2 d_k. Mixing a linear term with a quadratic term pulls the effective log-log slope below 2 over short lengths."
    },
    {
      "q": "As sequence length n increases from 16 to 512, what happens to the ratio of causal pairs n(n+1)/2 to full scores n^2?",
      "options": [
        "It grows from 0.500 toward 1.000",
        "It stays fixed at 0.250",
        "It shrinks toward 0.000",
        "It decreases from 0.5312 toward 0.500 (reaching 0.501 at n = 512)"
      ],
      "answer": 3,
      "explain": "n(n+1)/(2 n^2) simplifies to 0.5 + 1/(2n), which approaches 0.5 as n becomes large."
    },
    {
      "q": "How much memory does a single float32 attention score matrix occupy at n = 4,096?",
      "options": [
        "16.0 MiB",
        "64.0 MiB",
        "4.0 MiB",
        "256.0 MiB"
      ],
      "answer": 1,
      "explain": "4,096 x 4,096 = 16,777,216 floats. At 4 bytes per float32, that is 67,108,864 bytes, which equals exactly 64.0 MiB."
    }
  ]
}
```
