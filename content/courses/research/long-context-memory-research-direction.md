---
title: "Research direction: long-context memory and KV-cache compression"
summary: "Long prompts turn the KV cache into the main memory bottleneck, motivating eviction, quantization, and learned compression strategies."
---

Every token generated during autoregressive decoding needs the keys and values of all earlier tokens. Storing that **KV cache** avoids recomputing past layers, yet its memory grows linearly with both sequence length and batch size. For long documents or multi-turn chats, the cache can quickly rival or exceed the model weights themselves.

Drag left and right across the plot below to vary the **cache retention budget** (number of tokens kept out of $64$ in an illustrative spiky attention row). Watch how a **heavy-hitter** policy (teal) captures far more attention mass than a **recent-only** sliding window (orange) when key facts sit early in the prompt.

```p5
// @title Retained attention mass vs cache budget (64 tokens)
// @height 340
// @caption Drag left and right to change kept tokens from 4 to 48 and compare retention policies.
function sketch(p, size) {
  var budget = 16;
  var S = 64;
  // Deterministic illustrative spiky attention distribution (sinks + distant needles + recent)
  var weights = [];
  (function build() {
    var raw = [];
    var m = -1e9;
    var i;
    for (i = 0; i < S; i++) {
      var s = 0.2 * Math.sin(i * 1.7);
      if (i === 0) s = 3.1;
      if (i === 1) s = 2.4;
      if (i === 12 || i === 23 || i === 35 || i === 41) s = 3.8;
      if (i >= S - 4) s += 1.2;
      raw.push(s);
      if (s > m) m = s;
    }
    var sum = 0;
    for (i = 0; i < S; i++) {
      var e = Math.exp(raw[i] - m);
      weights.push(e);
      sum += e;
    }
    for (i = 0; i < S; i++) { weights[i] /= sum; }
  })();

  function evalMass(k) {
    var rec = 0, sink = 0, hh = 0, i;
    for (i = S - k; i < S; i++) rec += weights[i];
    if (k >= 1) sink += weights[0];
    if (k >= 2) sink += weights[1];
    for (i = S - Math.max(0, k - 2); i < S; i++) sink += weights[i];
    var sorted = weights.slice().sort(function (a, b) { return b - a; });
    for (i = 0; i < k; i++) hh += sorted[i];
    return { rec: rec, sink: sink, hh: hh };
  }

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width) {
      budget = p.constrain(Math.round(p.map(p.mouseX, 40, p.width - 40, 4, 48)), 4, 48);
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var left = 64, right = p.width - 28, top = 52, bottom = p.height - 54;
    function xFor(k) { return left + ((k - 4) / 44) * (right - left); }
    function yFor(v) { return bottom - v * (bottom - top); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 10; g += 2) {
      var gv = g / 10;
      p.line(left, yFor(gv), right, yFor(gv));
    }
    var policies = [
      { key: "hh", col: p.color(14, 140, 122), label: "Heavy-hitter oracle" },
      { key: "sink", col: p.color(36, 70, 216), label: "Sink + recent" },
      { key: "rec", col: p.color(255, 79, 31), label: "Recent only" }
    ];
    for (var pi = 0; pi < policies.length; pi++) {
      var pol = policies[pi];
      p.stroke(pol.col);
      p.strokeWeight(2.5);
      p.noFill();
      p.beginShape();
      for (var k = 4; k <= 48; k += 2) {
        p.vertex(xFor(k), yFor(evalMass(k)[pol.key]));
      }
      p.endShape();
    }
    var cur = evalMass(budget);
    var bx = xFor(budget);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1.5);
    p.line(bx, top, bx, bottom);
    p.noStroke();
    p.fill(14, 140, 122); p.circle(bx, yFor(cur.hh), 9);
    p.fill(36, 70, 216); p.circle(bx, yFor(cur.sink), 9);
    p.fill(255, 79, 31); p.circle(bx, yFor(cur.rec), 9);

    p.stroke(20, 24, 31);
    p.strokeWeight(1);
    p.line(left, bottom, right, bottom);
    p.line(left, top, left, bottom);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 10; g += 2) { p.text((g * 10) + "%", left - 8, yFor(g / 10)); }
    p.textAlign(p.CENTER, p.TOP);
    for (var xt = 8; xt <= 48; xt += 8) { p.text(xt, xFor(xt), bottom + 6); }
    p.text("Kept tokens (out of 64, illustrative spiky row)", (left + right) / 2, bottom + 28);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Budget k = " + budget + " (" + Math.round((budget / 64) * 100) + "%)", left, 14);
    p.fill(14, 140, 122);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("HH " + (cur.hh * 100).toFixed(0) + "%   Sink+rec " + (cur.sink * 100).toFixed(0) + "%   Rec " + (cur.rec * 100).toFixed(0) + "%", right, 14);
  };
}
```

## Existing work and established algorithms

This section separates **published results** from **proposed ideas** and **unverified hypotheses**.

**Published results.** Standard scaled dot-product attention (Vaswani et al., "Attention Is All You Need", 2017) requires every query to attend over all prior keys and values. IO-aware tiling in FlashAttention (Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", 2022) removes the quadratic intermediate score matrix from high-bandwidth memory, leaving the linear-in-length KV cache as the dominant decoding bottleneck.

Four established families shrink that cache:

- **Shared KV heads** (multi-query and grouped-query attention), which tie multiple query heads to fewer key-value heads.
- **Sliding-window and sink-token retention**, which keeps the first few anchor tokens plus a fixed tail window.
- **Eviction scoring**, which drops tokens whose cumulative past attention weight stays low.
- **Low-bit quantization**, which stores keys and values in 8-bit or 4-bit formats instead of 16-bit floats.

## Open problems and hypotheses

Past attention scores do not always predict future queries. A needle token ignored during reading can become vital fifty turns later, so greedy eviction silently deletes facts that cannot be recovered.

- **Proposed idea (unverified hypothesis):** Maintaining a small per-head sketch of rejected keys could let a decoder flag uncertain eviction decisions and fall back to host DRAM only when needed.
- **Proposed idea (unverified hypothesis):** Learning layer-specific compression budgets, allocating more slots to retrieval heads and fewer to local syntax heads, could beat uniform budgets across all layers at identical total memory.
- **Open problem:** Combining 4-bit KV quantization with aggressive token eviction often compounds rounding error in deep layers, and no universal stability rule predicts when accuracy collapses.

## The formula

For a transformer with $L$ layers, $n_{\text{kv}}$ key-value heads per layer, head dimension $d_h$, batch size $B$, sequence length $S$, and $b$ bytes per stored element, the KV-cache footprint is:

$$
M_{\text{KV}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot B \cdot S \cdot b, \qquad \epsilon_{\text{trunc}} = 1 - \sum_{j \in \mathcal{K}} \alpha_j
$$

Here the factor of $2$ counts both keys and values, $\mathcal{K}$ is the subset of retained token indices of size $m \le S$, $\alpha_j$ is the true softmax attention weight on token $j$, and $\epsilon_{\text{trunc}}$ is the **truncated attention mass** lost by dropping indices outside $\mathcal{K}$. When $\epsilon_{\text{trunc}}$ approaches zero, renormalising the kept weights approximates the exact output closely.

## The worked example

The numbers below are illustrative. Take a 32-layer model with $n_{\text{kv}} = 8$ key-value heads, $d_h = 128$, $B = 1$, and $b = 2$ bytes (16-bit floats). Each token consumes $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$ bytes ($128$ KiB):

| Sequence length $S$ | KV-cache memory (MiB) | KV-cache memory (GiB) |
|---|---|---|
| 4,096 | 512.0 MiB | 0.5 GiB |
| 32,768 | 4,096.0 MiB | 4.0 GiB |
| 131,072 | 16,384.0 MiB | 16.0 GiB |

Switching from 32 full multi-head KV heads to 8 grouped KV heads cuts memory by $4.0\times$ at $S = 32{,}768$.

Now simulate one 64-token attention row with two sink tokens, four distant needle tokens, and a cache budget of $m = 16$:

| Policy ($m = 16$) | Retained mass | Truncation error $\epsilon_{\text{trunc}}$ | Relative L2 output error |
|---|---|---|---|
| Recent only | 0.091 | 0.909 | 0.874 |
| Sink plus recent | 0.169 | 0.831 | 0.815 |
| Heavy-hitter oracle | 0.849 | 0.151 | 0.199 |

Because the distant needle tokens hold most of the probability mass, keeping only recent tokens loses $90.9\%$ of the attention weight. An oracle that knows the top 16 weights keeps $84.9\%$ and slashes relative output error from $0.874$ down to $0.199$.

## Code

This script computes the memory table and reproduces the 64-token eviction simulation.

```python
import numpy as np

# Part 1: KV-cache memory scaling for an illustrative 32-layer model
layers = 32
n_kv_heads = 8
d_head = 128
batch = 1
bytes_per_elem = 2  # fp16 / bf16

print("KV-cache memory (MiB / GiB):")
for seq_len in [4096, 32768, 131072]:
    mem_bytes = 2 * layers * n_kv_heads * d_head * batch * seq_len * bytes_per_elem
    mib = mem_bytes / (1024 ** 2)
    gib = mem_bytes / (1024 ** 3)
    print(f"  S={seq_len}: {round(mib, 1)} MiB ({round(gib, 2)} GiB)")

# Compare against full MHA (32 heads instead of 8 KV heads) at S=32768
mha_bytes = 2 * layers * 32 * d_head * batch * 32768 * bytes_per_elem
gqa_bytes = 2 * layers * n_kv_heads * d_head * batch * 32768 * bytes_per_elem
print("GQA reduction vs MHA at S=32768:", round(mha_bytes / gqa_bytes, 1), "x")

# Part 2: Spiky attention retention simulation (S=64, budget m=16)
rng = np.random.default_rng(0)
S = 64
budget = 16
d_v = 8
scores = rng.normal(0.0, 0.5, size=S)
# Plant 2 sink tokens and 4 distant "needle" tokens with high scores
scores[0] += 3.0
scores[1] += 2.2
needles = [12, 23, 35, 41]
for idx in needles:
    scores[idx] += 3.8
# Slightly boost the 4 most recent tokens
scores[-4:] += 1.2

scores_shift = scores - scores.max()
w = np.exp(scores_shift)
w = w / w.sum()
V = rng.standard_normal((S, d_v))
full_out = w @ V

def eval_mask(keep_idx):
    mask = np.zeros(S, dtype=bool)
    mask[keep_idx] = True
    mass = float(w[mask].sum())
    w_renorm = np.where(mask, w, 0.0)
    w_renorm = w_renorm / w_renorm.sum()
    approx_out = w_renorm @ V
    rel_err = float(np.linalg.norm(approx_out - full_out) / np.linalg.norm(full_out))
    return mass, 1.0 - mass, rel_err

window_idx = list(range(S - budget, S))
sink_win_idx = [0, 1] + list(range(S - (budget - 2), S))
hh_idx = np.argsort(w)[-budget:].tolist()

for name, idxs in [("recent_only", window_idx), ("sink_plus_recent", sink_win_idx), ("heavy_hitter_oracle", hh_idx)]:
    mass, trunc, err = eval_mask(idxs)
    print(f"{name}: retained_mass={round(mass, 3)}, trunc_err={round(trunc, 3)}, rel_l2_err={round(err, 3)}")
```

## Implementation, benchmarks, and reproducibility

Implement candidate eviction or quantization rules behind a single cache interface so memory allocation overhead stays constant across comparisons. Measure **needle-in-a-haystack retrieval accuracy**, **long-context perplexity**, **peak GPU memory**, **decode throughput**, and **error versus compression ratio** at matched cache budgets. Publish prompt templates, random seeds, calibration sets for quantizers, and exact bit widths (including group scaling metadata) so claimed savings reflect real bytes stored. Potential contributions include future-aware eviction predictors, per-head adaptive allocation policies, and error-bounded mixed-precision KV storage.

## Where this shows up in LLMs

Long-context chat assistants, repository-scale coding tools, and document analysis pipelines all bottleneck on KV-cache capacity before compute saturates. Real serving stacks layer grouped-query heads with paged allocation and quantization, because shrinking bytes per token directly increases concurrent batch size and lowers cost per request.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the illustrative 32-layer model (n_kv=8, d_h=128, 16-bit floats), how much KV-cache memory does a single 32,768-token sequence use?",
      "options": ["0.5 GiB", "4.0 GiB", "16.0 GiB", "32.0 GiB"],
      "answer": 1,
      "explain": "At 128 KiB per token, 32,768 tokens occupy 4,096.0 MiB, which equals 4.0 GiB. The 0.5 GiB and 16.0 GiB figures correspond to 4,096 and 131,072 tokens."
    },
    {
      "q": "Why did the heavy-hitter oracle beat sink-plus-recent by such a wide margin in the 64-token simulation?",
      "options": [
        "It increased the sequence length during decoding",
        "It replaced softmax with a linear sum",
        "It retained the four distant high-score needle tokens that fell outside the recent window",
        "It kept fewer total tokens than the sliding window"
      ],
      "answer": 2,
      "explain": "All three policies kept 16 tokens. The heavy-hitter policy captured the distant needle indices holding most of the attention mass, lifting retained mass from 0.169 to 0.849."
    },
    {
      "q": "What is the main risk of greedy past-attention eviction in multi-turn conversations?",
      "options": [
        "An ignored early fact may become essential for a later query and cannot be recovered once evicted",
        "Eviction always increases total GPU memory usage",
        "It prevents grouped-query attention from running",
        "It forces the model to use 32-bit floating point"
      ],
      "answer": 0,
      "explain": "Eviction policies score tokens using past queries, so they can permanently discard information that only matters in a future turn."
    },
    {
      "q": "Why must KV-cache quantization benchmarks report scaling metadata alongside bit width?",
      "options": [
        "Metadata determines the tokenizer vocabulary",
        "Metadata prevents causal masking",
        "Metadata only affects training loss, not memory",
        "Group scales and zero points consume real bytes that shrink the true compression ratio"
      ],
      "answer": 3,
      "explain": "Storing per-group scale factors alongside 4-bit integers raises effective bits per element and can erase part of the advertised memory savings."
    }
  ]
}
```
