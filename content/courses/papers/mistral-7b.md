---
title: "Mistral 7B"
summary: "Jiang et al. (2023) paired grouped-query attention with sliding window attention and a rolling KV buffer to cut memory traffic during long-context inference."
---

Jiang et al., "Mistral 7B" (2023), introduced a 7-billion-parameter decoder-only transformer engineered for strong performance and fast, memory-efficient inference. Rather than changing the whole transformer stack, the paper combined two targeted attention optimizations: grouped-query attention and sliding window attention backed by a rolling buffer cache.

## The problem

Standard causal self-attention lets every token attend to every earlier token in the sequence. That creates two bottlenecks as prompts grow long:

- **Quadratic compute.** Scoring every pair of tokens grows with the square of the sequence length.
- **Linear KV cache growth.** During decoding, the model stores keys and values for every past token in every layer, consuming GPU memory and memory bandwidth on every generated token.

A small model is only cheap to serve if its attention mechanism avoids drowning in memory traffic at long context lengths.

## The contribution

Mistral 7B keeps the core modern decoder-only layout (pre-RMSNorm, SwiGLU and rotary embeddings) across 32 layers of width $d = 4096$, 32 query heads ($d_h = 128$), feed-forward width $d_{\text{ff}} = 14336$ and a 32,000-token vocabulary. On top of that skeleton, it makes three linked engineering choices:

- **Grouped-query attention (GQA)** (Ainslie et al., 2023): 32 query heads share 8 key-value heads, shrinking KV cache size and K/V projection weights by 4x.
- **Sliding window attention (SWA)** (Child et al., 2019; Beltagy, Peters, and Cohan, 2020): each token attends only to a fixed window of recent tokens ($W = 4096$), keeping per-layer compute bounded.
- **Rolling buffer KV cache**: because each layer only reads the last $W$ positions, cached keys and values wrap around in a fixed-size ring buffer instead of growing indefinitely.

## The method

Drag left and right in the sketch below to change the number of stacked layers (from 1 to 3) with an inclusive window size of $W = 4$. Watch how token `t9` only reads 4 positions directly inside Layer 1, yet reaches further back across stacked layers as information hops leftward one window at a time.

```p5
// @title Receptive field growth across SWA layers
// @height 330
// @caption Drag left and right to change the layer count (1 to 3) with window W = 4.
function sketch(p, size) {
  var layers = 2;
  var T = 10;
  var W = 4;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    var t = p.constrain(p.map(p.mouseX, 30, p.width - 30, 1, 3.99), 1, 3.99);
    layers = Math.floor(t);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 40, R = p.width - 40;
    var stepX = (R - L) / T;
    var boxW = Math.min(44, stepX - 8);
    var boxH = 30;
    var target = T - 1;
    var reachStart = Math.max(0, target - layers * (W - 1));

    p.fill(20, 24, 31);
    p.noStroke();
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Window W = " + W + " | Stacked layers = " + layers + " | t9 sees " + (target - reachStart + 1) + " of " + T + " tokens", L, 20);
    p.fill(110, 118, 129);
    p.text("Signal: query t9. Cobalt: directly attended in top layer. Teal: reached via lower layers.", L, 40);

    for (var l = layers; l >= 0; l--) {
      var y = 88 + (layers - l) * 64;
      var start = Math.max(0, target - (layers - l) * (W - 1));
      p.fill(110, 118, 129);
      p.textAlign(p.LEFT, p.CENTER);
      p.text("L" + l, 12, y);

      if (l > 0) {
        var nextY = y + 64;
        var directStart = Math.max(0, target - (W - 1));
        for (var a = start; a <= target; a++) {
          var prevStart = Math.max(0, a - (W - 1));
          p.stroke(20, 24, 31, 30);
          p.strokeWeight(1.5);
          for (var b = prevStart; b <= a; b++) {
            var cx1 = L + (a + 0.5) * stepX;
            var cx2 = L + (b + 0.5) * stepX;
            p.line(cx1, y + boxH / 2, cx2, nextY - boxH / 2);
          }
        }
      }

      p.noStroke();
      for (var i = 0; i < T; i++) {
        var cx = L + (i + 0.5) * stepX;
        var isTarget = (i === target && l === layers);
        var inDirect = (l === layers - 1 && i >= target - (W - 1));
        var inReach = (i >= start && i <= target);
        if (isTarget) {
          p.fill(255, 79, 31);
        } else if (inDirect) {
          p.fill(36, 70, 216);
        } else if (inReach) {
          p.fill(14, 140, 122);
        } else {
          p.fill(20, 24, 31, 30);
        }
        p.rect(cx - boxW / 2, y - boxH / 2, boxW, boxH, 5);
        if (inReach || isTarget) {
          p.fill(250, 250, 251);
        } else {
          p.fill(20, 24, 31);
        }
        p.textAlign(p.CENTER, p.CENTER);
        p.text("t" + i, cx, y);
      }
    }
  };
}
```

With an inclusive window of size $W$, position $i$ attends only to positions in the range:

$$
j \in \{\max(0,\; i - W + 1), \dots, i\}
$$

Here $i$ is the query token index, $j$ is a visible key index, and $W$ is the window length. At each step through a layer, information can move backward by at most $W - 1$ tokens. Across $k$ stacked layers, the receptive field of token $i$ covers up to:

$$
R(k, W) = k(W - 1) + 1 \approx k W
$$

tokens, capped by the start of the sequence. With $W = 4096$ and $k = 32$ layers, information from far earlier in a long document can still reach the top layer indirectly.

To turn the window limit into real memory savings during generation, Mistral 7B stores cached keys and values in a rolling buffer of fixed length $W$. Token $i$ writes its key and value vectors into slot:

$$
\operatorname{slot}(i) = i \bmod W
$$

where $\bmod$ is the remainder after integer division. Once the sequence passes position $W - 1$, each new token overwrites the oldest slot that is no longer inside the active window.

## The worked example

First, check the parameter breakdown for Mistral 7B ($L = 32$, $d = 4096$, $H_q = 32$, $H_{\text{kv}} = 8$, $d_h = 128$, $d_{\text{ff}} = 14336$, vocabulary $32{,}000$). With GQA-8, $W_K$ and $W_V$ each map $4096 \to 1024$, using `8,388,608` parameters per layer instead of `33,554,432` for full MHA-32. Adding $W_Q$ and $W_O$ gives `41.94` million attention parameters per layer. The SwiGLU FFN holds `176.16` million parameters per layer. Across 32 layers, plus untied embeddings and norms, the total reaches `7.242` billion parameters.

Second, trace the inclusive window $W = 4$ on a 10-token sequence (`t0` through `t9`). Looking back from token `t9`:

- **Layer 1:** `t9` sees indices `[6, 7, 8, 9]` (4 tokens, maximum distance `3`).
- **Layer 2:** `t9` sees indices `[3, 4, 5, 6, 7, 8, 9]` (7 tokens, maximum distance `6`).
- **Layer 3:** `t9` sees indices `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]` (all 10 tokens, maximum distance `9`).

Notice every layer matches the formula $k(W - 1) + 1$ capped at sequence length 10. With $W = 4$, the rolling buffer stores only 4 slots. When `t4` arrives, slot `4 mod 4 = 0` overwrites `t0`. When `t9` arrives, slot `9 mod 4 = 1` overwrites `t5`, leaving `['t8', 't9', 't6', 't7']` in memory (the latest four tokens).

Third, compute KV cache memory for a long sequence of $S = 32{,}768$ tokens, batch size $B = 1$, and fp16 precision ($b = 2$ bytes):

| Attention configuration | Cached tokens | KV cache (MiB) | KV cache (GiB) | Reduction vs MHA-32 full |
|---|---|---|---|---|
| MHA-32, full cache | 32,768 | 16384.0 | 16.0 | 1.0x |
| GQA-8, full cache | 32,768 | 4096.0 | 4.0 | 4.0x |
| GQA-8, SWA rolling buffer | 4,096 | 512.0 | 0.5 | 32.0x |

Combining GQA-8 (4.0x) with a 4,096-token rolling buffer (8.0x at $S = 32{,}768$) cuts KV cache memory by **32.0x** overall, fitting inside half a gigabyte instead of sixteen.

## Try it in Python

This script reproduces the parameter count, layer reachability check, rolling buffer slot trace and long-context KV cache table.

```python
import numpy as np

L, d, H_q, H_kv, d_h, d_ff, vocab = 32, 4096, 32, 8, 128, 14336, 32000
q_proj = d * (H_q * d_h)
k_proj = d * (H_kv * d_h)
v_proj = d * (H_kv * d_h)
o_proj = (H_q * d_h) * d
attn_layer = q_proj + k_proj + v_proj + o_proj
ffn_layer = 3 * d * d_ff
total_params = L * (attn_layer + ffn_layer + 2 * d) + 2 * vocab * d + d

print("per-layer attn (M):", round(attn_layer / 1e6, 2))
print("per-layer K+V params:", k_proj + v_proj, "vs MHA:", 2 * q_proj)
print("per-layer FFN (M):", round(ffn_layer / 1e6, 2))
print("total Mistral 7B params (B):", round(total_params / 1e9, 3))

T, W = 10, 4
adj = np.zeros((T, T), dtype=int)
for i in range(T):
    for j in range(max(0, i - W + 1), i + 1):
        adj[i, j] = 1

print("\nInclusive window W = 4, T = 10:")
reach = np.eye(T, dtype=int)
for layer in range(1, 4):
    reach = (reach @ adj > 0).astype(int)
    seen = np.where(reach[9] == 1)[0]
    print(f"Layer {layer}: token 9 sees {seen.tolist()} ({len(seen)} tokens, max dist {9 - seen[0]})")

slots = [None] * W
print("\nRolling buffer slots (pos % 4):")
for pos in range(10):
    slot = pos % W
    evicted = slots[slot]
    slots[slot] = f"t{pos}"
    if pos in (3, 4, 8, 9):
        print(f"  pos {pos} -> slot {slot} (evicted: {evicted}) | buffer: {slots}")

S, B, b = 32768, 1, 2
def kv_mib(layers, kv_heads, head_dim, cached):
    return (2 * layers * cached * B * kv_heads * head_dim * b) / (1024 ** 2)

mha_full = kv_mib(L, 32, d_h, S)
gqa_full = kv_mib(L, 8, d_h, S)
gqa_swa = kv_mib(L, 8, d_h, 4096)
print("\nKV cache at S = 32768 (MiB / GiB):")
print("  MHA-32 full:", round(mha_full, 1), "MiB /", round(mha_full / 1024, 2), "GiB")
print("  GQA-8  full:", round(gqa_full, 1), "MiB /", round(gqa_full / 1024, 2), "GiB")
print("  GQA-8  SWA :", round(gqa_swa, 1), "MiB /", round(gqa_swa / 1024, 2), "GiB")
print("  Total reduction:", round(mha_full / gqa_swa, 1), "x")
```

## What to reproduce

You can benchmark the two attention optimizations cleanly on a small decoder:

1. **Implement the sliding mask.** Mask out keys with $j < i - W + 1$ in addition to the causal mask $j > i$.
2. **Verify indirect reachability.** Pass a gradient or perturbation at position `0` through 3 layers with $W = 4$ and confirm it affects position `9` at layer 3, not earlier.
3. **Add the rolling buffer.** Replace the growing KV tensor with a ring buffer of length $W$ indexed by `i % W`, and check that logits match the masked full-cache run up to numerical precision.
4. **Compare memory.** Measure peak KV cache allocation for long prompts with and without the ring buffer and GQA.

## Where the paper stops

The Mistral 7B technical report focuses on architecture, serving mechanics and benchmark comparisons, without releasing the full pretraining corpus recipe or compute budget. That limits direct reproduction of the exact trained weights.

Sliding window attention also trades exact direct recall for bounded memory: if a task needs an exact token from far beyond the window $W$ to be copied verbatim at layer 1, multi-hop propagation through intermediate layers can blur the signal.

### Where this shows up in LLMs

Grouped-query attention quickly became standard in open-weight transformers, and bounded sliding windows remain common in models designed for low-memory serving or interleaved local-global attention stacks. Long-prompt prefill chunking and ring-style KV buffers also appear widely inside modern inference engines.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "With an inclusive sliding window of W = 4, how many tokens can the final token t9 reach after 2 stacked layers?",
      "options": [
        "4 tokens",
        "8 tokens",
        "7 tokens",
        "10 tokens"
      ],
      "answer": 2,
      "explain": "Each layer extends the lookback by W - 1 = 3 tokens. After 2 layers, t9 reaches 2 * 3 + 1 = 7 tokens (indices 3 through 9)."
    },
    {
      "q": "In the rolling buffer with W = 4 from the worked example, which slot does token t9 overwrite?",
      "options": [
        "Slot 1, evicting t5",
        "Slot 0, evicting t4",
        "Slot 2, evicting t6",
        "Slot 3, evicting t7"
      ],
      "answer": 0,
      "explain": "The slot index is pos mod W = 9 mod 4 = 1, which previously stored t5. That leaves t6, t7, t8 and t9 inside the buffer."
    },
    {
      "q": "In the S = 32,768 KV cache comparison, how much memory does GQA-8 with a 4,096-token rolling buffer save compared with full MHA-32?",
      "options": [
        "4.0x less memory",
        "8.0x less memory",
        "16.0x less memory",
        "32.0x less memory"
      ],
      "answer": 3,
      "explain": "GQA-8 alone cuts cache memory 4.0x (16.0 GiB to 4.0 GiB). The rolling buffer keeps 4,096 instead of 32,768 tokens, another 8.0x cut (4.0 GiB to 0.5 GiB). Together, 4 * 8 = 32.0x."
    },
    {
      "q": "What is a key limitation of the Mistral 7B paper for researchers trying to reproduce its training results?",
      "options": [
        "It uses a proprietary activation function that is not described",
        "It omits full details of the pretraining dataset and compute budget",
        "It removes rotary embeddings completely",
        "It cannot run on sequences longer than 4,096 tokens"
      ],
      "answer": 1,
      "explain": "The architecture and serving mechanisms are clearly described, but the report does not publish the full pretraining data recipe or compute budget."
    }
  ]
}
```
