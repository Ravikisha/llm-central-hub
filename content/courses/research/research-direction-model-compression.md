---
title: "Research direction: model compression"
summary: "Quantization, pruning, and distillation shrink memory and bandwidth needs, but the real research question is balancing effective bit width against task accuracy."
---

Serving a large language model during autoregressive decoding is usually bound by memory bandwidth rather than raw arithmetic speed, because every generated token reads the full weight matrices from memory. **Model compression** lowers the bytes moved per forward pass by storing weights in fewer bits, removing unnecessary parameters, or transferring behavior into a smaller network. The hard part is cutting real bytes stored, including scaling metadata, without breaking rare outlier weights that carry disproportionate signal.

Drag left and right across the plot below to change the **quantization group size** $g$ (from $16$ to $256$) for a deterministic 256-weight sample containing two large outliers, quantized symmetrically to $4$ bits with a $16$-bit scale per group. Watch **relative L2 error** (orange) climb as wider groups let one outlier stretch the step size, while **effective bits per weight** (cobalt) falls closer to $4.0$.

```p5
// @title 4-bit group quantization error vs effective bits
// @height 340
// @caption Drag left and right to move group size g across 16, 32, 64, 128, and 256.
function sketch(p, size) {
  var groups = [16, 32, 64, 128, 256];
  var gSel = 64;
  var weights = [];
  (function build() {
    for (var i = 0; i < 256; i++) {
      var v = 0.02 * Math.sin(i * 1.31) + 0.015 * Math.cos(i * 2.73);
      if (i === 20) v = 0.28;
      if (i === 180) v = -0.25;
      weights.push(v);
    }
  })();
  function evalGroup(g) {
    var qmax = 7, sig = 0, err = 0, i, start;
    for (start = 0; start < weights.length; start += g) {
      var maxAbs = 0;
      for (i = start; i < start + g; i++) {
        var a = Math.abs(weights[i]);
        if (a > maxAbs) maxAbs = a;
      }
      var scale = maxAbs > 0 ? maxAbs / qmax : 1;
      for (i = start; i < start + g; i++) {
        var q = Math.round(weights[i] / scale);
        if (q > qmax) q = qmax;
        if (q < -qmax) q = -qmax;
        var diff = weights[i] - q * scale;
        sig += weights[i] * weights[i];
        err += diff * diff;
      }
    }
    return { relL2: Math.sqrt(err / sig), bEff: 4 + 16 / g };
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width) {
      var idx = p.constrain(Math.round(p.map(p.mouseX, 64, p.width - 28, 0, groups.length - 1)), 0, groups.length - 1);
      gSel = groups[idx];
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var left = 64, right = p.width - 64, top = 54, bottom = p.height - 54;
    function xFor(idx) { return left + (idx / (groups.length - 1)) * (right - left); }
    function yErr(v) { return bottom - (v / 0.6) * (bottom - top); }
    function yBit(b) { return bottom - ((b - 3.8) / 1.4) * (bottom - top); }
    var g, i;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (g = 0; g <= 6; g++) { p.line(left, yErr(g * 0.1), right, yErr(g * 0.1)); }
    p.stroke(255, 79, 31);
    p.strokeWeight(2.5);
    p.noFill();
    p.beginShape();
    for (i = 0; i < groups.length; i++) { p.vertex(xFor(i), yErr(evalGroup(groups[i]).relL2)); }
    p.endShape();
    p.stroke(36, 70, 216);
    p.beginShape();
    for (i = 0; i < groups.length; i++) { p.vertex(xFor(i), yBit(evalGroup(groups[i]).bEff)); }
    p.endShape();
    var selIdx = groups.indexOf(gSel);
    var cur = evalGroup(gSel);
    var bx = xFor(selIdx);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1.5);
    p.line(bx, top, bx, bottom);
    p.noStroke();
    p.fill(255, 79, 31); p.circle(bx, yErr(cur.relL2), 9);
    p.fill(36, 70, 216); p.circle(bx, yBit(cur.bEff), 9);
    p.stroke(20, 24, 31);
    p.strokeWeight(1);
    p.line(left, bottom, right, bottom);
    p.line(left, top, left, bottom);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 6; g += 2) { p.text((g * 0.1).toFixed(1), left - 8, yErr(g * 0.1)); }
    p.textAlign(p.LEFT, p.CENTER);
    for (var b = 4.0; b <= 5.01; b += 0.5) { p.text(b.toFixed(1) + "b", right + 8, yBit(b)); }
    p.textAlign(p.CENTER, p.TOP);
    for (i = 0; i < groups.length; i++) { p.text(groups[i], xFor(i), bottom + 6); }
    p.text("Group size g (weights sharing one 16-bit scale)", (left + right) / 2, bottom + 28);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("g = " + gSel + "   rel L2 = " + cur.relL2.toFixed(3), left, 14);
    p.fill(36, 70, 216);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("effective = " + cur.bEff.toFixed(3) + " bits/weight", right, 14);
  };
}
```

## Existing work and established algorithms

This section separates **published results** from **proposed ideas** and **unverified hypotheses**.

**Published results.** Three classical compression pillars anchor modern practice. Knowledge distillation trains a smaller student network to match the softened output distribution of a larger teacher (Hinton, Vinyals, and Dean, "Distilling the Knowledge in a Neural Network", 2015). Pruning, trained quantization, and entropy coding can be stacked into one pipeline to shrink deep networks sharply without retraining from scratch (Han, Mao, and Dally, "Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding", 2016). Integer-only quantization maps real values onto fixed grids with scale factors so inference uses fast integer arithmetic (Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", 2018).

In modern language models, practitioners rely on three main levers:

- **Post-training group quantization**, which assigns separate scale factors to small contiguous blocks of weights so outliers stay isolated.
- **Structured and unstructured pruning**, which zeros out whole channels, heads, or individual weights based on magnitude or sensitivity.
- **Distillation**, which transfers reasoning or chat ability from a large teacher into a compact dense student.

## Open problems and hypotheses

Compression ratios look cleaner on paper than in GPU memory. Sparse masks need index metadata and often run slower than dense matrices unless the accelerator supports structured sparsity natively. Low-bit quantization shrinks weights, yet dequantization overhead and activation outliers can erode wall-clock speedups.

- **Proposed idea (unverified hypothesis):** Assigning bit widths per tensor using layer sensitivity estimates measured on a tiny domain calibration set could cut total memory further than uniform 4-bit quantization at identical perplexity.
- **Proposed idea (unverified hypothesis):** Combining low-bit weights with low-rank residual adapters trained briefly on distillation targets could recover accuracy lost below 4 bits without storing full high-precision matrices.
- **Open problem:** Standard perplexity evaluations often look flat after aggressive compression while multi-step reasoning, long-context retrieval, and exact code generation degrade sharply.

## The formula

For a weight group $\mathbf{w}$ of length $g$, nominal bit width $b$, maximum signed integer $q_{\max} = 2^{b-1} - 1$, and scale metadata width $b_{\text{meta}}$ bits per group, symmetric uniform quantization and effective bit width are:

$$
s = \frac{\max_j |w_j|}{q_{\max}}, \qquad \hat{w}_j = s \cdot \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{w_j}{s}\right), \, -q_{\max}, \, q_{\max}\right), \qquad b_{\text{eff}} = b + \frac{b_{\text{meta}}}{g}
$$

Here $s$ is the step size for the group, $\hat{w}_j$ is the reconstructed weight, and $b_{\text{eff}}$ is the true average storage cost per weight. Signal-to-quantization-noise ratio (SQNR, in decibels) measures reconstruction quality as $10 \log_{10}(\|\mathbf{w}\|_2^2 / \|\mathbf{w} - \hat{\mathbf{w}}\|_2^2)$.

## The worked example

The numbers below are illustrative. First, compute weight memory for an 8-billion-parameter model with $b_{\text{meta}} = 16$ bits per group scale:

| Format | Effective bits $b_{\text{eff}}$ | Metadata overhead | Weight memory |
|---|---|---|---|
| `fp16` | 16.000 | 0.0% | 14.90 GiB |
| `int8_g128` | 8.125 | 1.6% | 7.57 GiB |
| `int4_g128` | 4.125 | 3.1% | 3.84 GiB |
| `int4_g32` | 4.500 | 12.5% | 4.19 GiB |

Now quantize $4{,}096$ weights (seed `0`) under two distributions: a pure normal vector, and an outlier-heavy copy where $1\%$ of weights are multiplied by $10$.

| Method | Normal rel L2 (SQNR) | Outlier rel L2 (SQNR) |
|---|---|---|
| 8-bit, $g = 4096$ | 0.0089 (41.0 dB) | 0.0285 (30.9 dB) |
| 4-bit, $g = 4096$ | 0.1622 (15.8 dB) | 0.5200 (5.7 dB) |
| 4-bit, $g = 128$ | 0.1153 (18.8 dB) | 0.2624 (11.6 dB) |
| 4-bit, $g = 32$ | 0.0954 (20.4 dB) | 0.1540 (16.2 dB) |
| 50% pruning (`fp16` + 1b mask) | 0.2740 (11.2 dB) | 0.2192 (13.2 dB) |

With per-tensor 4-bit quantization ($g = 4096$), the $1\%$ outliers collapse SQNR to $5.7$ dB (relative L2 error `0.52`). Shrinking the group size to $g = 32$ isolates those outliers and drops error to `0.154` ($16.2$ dB) for $0.375$ extra bits per weight over $g = 128$.

## Code

This script reproduces the memory table, quantization errors, and 50% magnitude pruning comparison.

```python
import numpy as np

rng = np.random.default_rng(0)

n_params = 8e9
meta_bits = 16
print("=== Illustrative 8B model weight memory ===")
for name, bits, g in [("fp16", 16, None), ("int8_g128", 8, 128), ("int4_g128", 4, 128), ("int4_g32", 4, 32)]:
    b_eff = bits if g is None else bits + (meta_bits / g)
    mem_gib = (n_params * b_eff) / 8.0 / (1024 ** 3)
    overhead = 0.0 if g is None else (meta_bits / g) / bits * 100.0
    print(f"  {name:>10}: b_eff={round(b_eff, 3)}, meta_overhead={round(overhead, 1)}%, mem={round(mem_gib, 2)} GiB")

n = 4096
w_normal = rng.normal(0.0, 0.02, size=n)
w_outlier = w_normal.copy()
out_idx = rng.choice(n, size=int(0.01 * n), replace=False)
w_outlier[out_idx] *= 10.0

def quantize_group(w, bits, group_size):
    qmax = (1 << (bits - 1)) - 1
    out = np.empty_like(w)
    for start in range(0, len(w), group_size):
        chunk = w[start:start + group_size]
        max_abs = np.max(np.abs(chunk))
        scale = max_abs / qmax if max_abs > 0 else 1.0
        q = np.clip(np.round(chunk / scale), -qmax, qmax)
        out[start:start + group_size] = q * scale
    return out

def error_metrics(w, w_hat):
    sig_pow = float(np.sum(w ** 2))
    err_pow = float(np.sum((w - w_hat) ** 2))
    return float(np.sqrt(err_pow / sig_pow)), 10.0 * np.log10(sig_pow / err_pow)

print("\n=== Symmetric uniform quantization (n=4096 weights) ===")
for w_name, w in [("normal", w_normal), ("outlier_1pct_10x", w_outlier)]:
    print(f"Distribution: {w_name}")
    for bits, g in [(8, 4096), (4, 4096), (4, 128), (4, 32)]:
        rel_l2, sqnr = error_metrics(w, quantize_group(w, bits, g))
        b_eff = bits + (meta_bits / g)
        print(f"  {bits}-bit, g={g:>4} (b_eff={round(b_eff, 3):>5}): rel_l2={round(rel_l2, 4)}, SQNR={round(sqnr, 1)} dB")

print("\n=== 50% unstructured magnitude pruning ===")
for w_name, w in [("normal", w_normal), ("outlier_1pct_10x", w_outlier)]:
    thresh = np.median(np.abs(w))
    w_pruned = np.where(np.abs(w) >= thresh, w, 0.0)
    rel_l2, sqnr = error_metrics(w, w_pruned)
    kept_pct = float(np.mean(w_pruned != 0.0)) * 100.0
    print(f"  {w_name}: kept={round(kept_pct, 1)}%, rel_l2={round(rel_l2, 4)}, SQNR={round(sqnr, 1)} dB")
```

## Implementation, benchmarks, and reproducibility

Report **effective bits per weight** (including scales, zero points, and sparse index masks) alongside **measured peak GPU memory** and **end-to-end tokens per second**, not just nominal bit width. Test compressed checkpoints across multiple task families: perplexity, exact-match reasoning, code generation, and long-context retrieval, because compression failures often surface on rare-token tasks first. Share calibration datasets, random seeds, rounding modes, and kernel implementations so comparisons stay fair. Strong open contributions include mixed-precision allocation rules, outlier-aware quantization formats, and fast low-bit dequantization kernels.

## Where this shows up in LLMs

On-device assistants, memory-constrained research workstations, and high-throughput serving clusters all rely on 4-bit and 8-bit weight quantization to fit larger models into fixed VRAM and speed up bandwidth-bound decoding. Knowledge distillation complements quantization by producing smaller dense models whose compute and KV-cache costs drop together.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the 8B-parameter memory table, what is the effective bit width and metadata overhead of int4 quantization with group size 32 and 16-bit scales?",
      "options": [
        "4.000 bits (0.0% overhead)",
        "4.125 bits (3.1% overhead)",
        "4.500 bits (12.5% overhead)",
        "8.125 bits (1.6% overhead)"
      ],
      "answer": 2,
      "explain": "One 16-bit scale shared across 32 weights adds 16 / 32 = 0.5 bits per weight, giving 4.500 effective bits (12.5% above 4 bits) and 4.19 GiB total."
    },
    {
      "q": "Why did shrinking group size from 4096 to 32 cut outlier quantization error from 0.520 to 0.154?",
      "options": [
        "Smaller groups isolate large outlier weights so they stretch the step size for fewer normal weights",
        "Smaller groups use 16-bit arithmetic for every weight",
        "Group size 32 deletes the top 1% of weights automatically",
        "Larger groups cannot use symmetric rounding"
      ],
      "answer": 0,
      "explain": "In per-tensor quantization, one large outlier widens the shared step size across all 4096 values. Grouping confines that wide scale to just 32 weights."
    },
    {
      "q": "Which weakness commonly hides behind flat perplexity scores after aggressive compression?",
      "options": [
        "Training loss increases on the calibration set only",
        "Multi-step reasoning, long-context retrieval, and exact code generation can degrade sharply",
        "Model parameter count doubles",
        "Byte-pair tokenizers stop functioning"
      ],
      "answer": 1,
      "explain": "Perplexity averages across common tokens, masking sharp accuracy drops on rare identifiers, exact arithmetic, and long-range retrieval."
    },
    {
      "q": "Why does 50% unstructured magnitude pruning fail to beat 4-bit group quantization on memory in the worked example?",
      "options": [
        "Pruning requires retraining from scratch with a teacher model",
        "Unstructured pruning cannot remove negative weights",
        "Halving the weights increases the number of transformer layers",
        "Keeping half the weights in fp16 plus a 1-bit mask still costs roughly 9 bits per weight, with higher error than 4-bit g=32"
      ],
      "answer": 3,
      "explain": "Half of 16 bits plus 1 bitmap bit per weight equals 9 bits effective, more than double 4.5 bits for int4_g32, while giving lower SQNR (11.2 dB vs 20.4 dB on normal weights)."
    }
  ]
}
```
