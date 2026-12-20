---
title: "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"
summary: "Ainslie et al. (2023) grouped query heads to share key-value heads, shrinking KV cache memory and decoding traffic while staying close to multi-head quality."
---

Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sanghai, "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints" (2023), EMNLP 2023. During autoregressive decoding, loading cached keys and values from GPU memory often limits speed more than matrix math. Grouped-query attention (GQA) sits directly between full multi-head attention and single-head multi-query attention, cutting cache traffic sharply without giving up model quality.

## The problem

In standard multi-head attention (MHA), every query head owns its own key head and value head. During generation, the server reads the entire cached key-value (KV) tensor from GPU memory for every new token. As context lengths and batch sizes grow, that memory bandwidth bottleneck dominates latency.

Multi-query attention (MQA), introduced by Shazeer (2019), shares a single key head and a single value head across all query heads. That reduces KV cache size dramatically, yet aggressive sharing can hurt quality and cause unstable training when converting existing MHA models.

## The contribution

GQA partitions the $H$ query heads into $G$ groups, where each group shares one key head and one value head. Setting $G = H$ recovers MHA, setting $G = 1$ recovers MQA, and choosing an intermediate $G$ (such as $G = 8$ for 32 query heads) interpolates smoothly between the two.

The authors also propose a practical **uptraining recipe**: take an existing pretrained MHA checkpoint, mean-pool the key and value projection weights inside each group, and continue training for roughly 5% of the original pretraining compute. In their T5 experiments, GQA achieved quality close to MHA while running at speeds close to MQA.

## The method

Drag left and right in the sketch below to step $G$ through the divisors of $H = 8$ query heads: `1` (MQA), `2` (GQA-2), `4` (GQA-4), and `8` (MHA). Watch the cobalt query heads wire into the teal KV heads, and compare the signal bar showing how much KV cache memory remains.

```p5
// @title Query-to-KV head grouping
// @height 330
// @caption Drag left and right to switch between MQA (G=1), GQA (G=2, 4), and MHA (G=8).
function sketch(p, size) {
  var choices = [1, 2, 4, 8];
  var idx = 2; // Start at G = 4
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    var t = p.constrain(p.map(p.mouseX, 30, p.width - 30, 0, choices.length - 0.01), 0, choices.length - 0.01);
    idx = Math.floor(t);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var H = 8;
    var G = choices[idx];
    var g = H / G;
    var L = 40, R = p.width - 40;
    var qY = 92, kvY = 200;

    function qX(i) { return L + ((i + 0.5) / H) * (R - L); }
    function kvX(k) { return L + ((k + 0.5) / G) * (R - L); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(2);
    for (var i = 0; i < H; i++) {
      var group = Math.floor(i / g);
      p.line(qX(i), qY + 14, kvX(group), kvY - 14);
    }

    p.noStroke();
    p.textSize(13);
    p.textAlign(p.CENTER, p.CENTER);

    for (i = 0; i < H; i++) {
      p.fill(36, 70, 216);
      p.rect(qX(i) - 18, qY - 14, 36, 28, 6);
      p.fill(250, 250, 251);
      p.text("Q" + i, qX(i), qY);
    }

    for (var k = 0; k < G; k++) {
      p.fill(14, 140, 122);
      p.rect(kvX(k) - 24, kvY - 14, 48, 28, 6);
      p.fill(250, 250, 251);
      p.text("KV" + k, kvX(k), kvY);
    }

    var label = G === 1 ? "MQA" : (G === H ? "MHA" : "GQA-" + G);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text(label + ": " + H + " query heads, " + G + " KV heads (" + g + " Q per KV)", L, 24);
    p.fill(110, 118, 129);
    p.text("Query heads (top) and shared KV heads (bottom)", L, 44);

    // KV cache relative memory bar
    var barY = 266, barW = R - L, frac = G / H;
    p.fill(20, 24, 31, 30);
    p.rect(L, barY, barW, 18, 4);
    p.fill(255, 79, 31);
    p.rect(L, barY, barW * frac, 18, 4);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("KV cache memory: " + (frac * 100).toFixed(1) + "% of MHA (" + (H / G) + "x smaller)", L, barY + 26);
  };
}
```

With $H$ query heads, $G$ KV heads ($G$ divides $H$), and group size $g = H / G$, query head $i \in \{0, \dots, H-1\}$ attends using KV head index:

$$
k(i) = \left\lfloor \frac{i}{g} \right\rfloor
$$

Here $\lfloor \cdot \rfloor$ rounds down to the nearest integer, so consecutive blocks of $g$ query heads share the same projected key and value tensors. During the forward pass, implementations logically repeat each KV head $g$ times without storing duplicate copies in the KV cache.

For a single token in one layer, the KV cache stores both a key vector and a value vector for each of the $G$ KV heads:

$$
M_{\text{KV, layer}} = 2 \cdot G \cdot d_h \cdot b
$$

Here $d_h$ is the dimension of each head, $b$ is bytes per element (2 bytes for fp16 or bf16), and the factor of $2$ accounts for keys and values. Across $L$ layers, sequence length $S$, and batch size $B$, total cache memory is:

$$
M_{\text{KV, total}} = 2 \cdot L \cdot S \cdot B \cdot G \cdot d_h \cdot b
$$

To uptrain a pretrained MHA checkpoint into GQA-$G$, the projection matrix for each new KV head is initialized as the elementwise mean of the $g$ original head matrices in its group:

$$
W_{K,\text{group } k} = \frac{1}{g} \sum_{i = kg}^{(k+1)g - 1} W_{K, i}
$$

The same mean-pooling rule initializes $W_{V,\text{group } k}$.

## The worked example

Use an illustrative 32-layer transformer with $L = 32$ layers, $H = 32$ query heads, head dimension $d_h = 128$ ($d_{\text{model}} = 4096$), precision $b = 2$ bytes (fp16), sequence length $S = 4096$, and batch size $B = 1$.

| Variant | KV heads $G$ | Q per KV $g$ | KV / token / layer (bytes) | KV / token all 32 layers (KiB) | Cache at $S=4096$ (MiB) | $W_K + W_V$ params (M) |
|---|---|---|---|---|---|---|
| MHA | 32 | 1 | 16,384 | 512.0 | 2048.0 | 1073.74 |
| GQA-8 | 8 | 4 | 4,096 | 128.0 | 512.0 | 268.44 |
| GQA-4 | 4 | 8 | 2,048 | 64.0 | 256.0 | 134.22 |
| MQA | 1 | 32 | 512 | 16.0 | 64.0 | 33.55 |

Step through the GQA-8 row:

1. **Per token, per layer:** $2 \times 8 \times 128 \times 2 = 4{,}096$ bytes.
2. **Across 32 layers:** $32 \times 4{,}096 = 131{,}072$ bytes, which is $128.0$ KiB per token.
3. **For 4,096 tokens:** $128.0\text{ KiB} \times 4{,}096 = 524{,}288\text{ KiB} = 512.0\text{ MiB}$, exactly **4.0x smaller** than MHA's $2048.0$ MiB.
4. **Projection weights:** $W_K$ and $W_V$ shrink from $1073.74$ million parameters to $268.44$ million, freeing memory bandwidth and parameter storage alike.

For a concrete mean-pooling check, consider a tiny 4-query-head layer converted to GQA-2 ($g = 2$) with $d_h = 2$:

- Suppose head 0 has $W_{K,0} = \begin{bmatrix} 1 & 2 \\ 3 & 0 \end{bmatrix}$ and head 1 has $W_{K,1} = \begin{bmatrix} 3 & 0 \\ 1 & 4 \end{bmatrix}$.
- Averaging them gives $W_{K,\text{group } 0} = \begin{bmatrix} 2 & 1 \\ 2 & 2 \end{bmatrix}$.
- For input $x = [1, 1]^{\top}$, both query head 0 and query head 1 receive the shared key vector $[3, 4]^{\top}$.

## Try it in Python

This script reproduces the full KV cache table, reduction ratios, and mean-pooling check.

```python
import numpy as np

L, H, d_h, b, S, B = 32, 32, 128, 2, 4096, 1
d_model = H * d_h

print("Variant | G  | Q/KV | Bytes/tok/layer | KiB/tok all L | MiB (S=4096) | W_K+W_V (M)")
for name, G in [("MHA", 32), ("GQA-8", 8), ("GQA-4", 4), ("MQA", 1)]:
    per_layer = 2 * G * d_h * b
    all_layers = L * per_layer
    total_mib = (all_layers * S * B) / (1024 ** 2)
    kv_params_m = (L * 2 * d_model * (G * d_h)) / 1e6
    print(f"{name:7s} | {G:2d} | {H//G:4d} | {per_layer:15d} | {all_layers/1024:13.1f} | {total_mib:12.1f} | {kv_params_m:11.2f}")

mha_mib = (2 * L * S * B * 32 * d_h * b) / (1024 ** 2)
print("MHA / GQA-8:", mha_mib / ((2 * L * S * B * 8 * d_h * b) / (1024 ** 2)))
print("MHA / MQA:  ", mha_mib / ((2 * L * S * B * 1 * d_h * b) / (1024 ** 2)))

# Tiny 4 -> 2 mean-pooling and routing check
W_K = np.array([
    [[1.0, 2.0], [3.0, 0.0]],
    [[3.0, 0.0], [1.0, 4.0]],
    [[0.0, 2.0], [4.0, 2.0]],
    [[2.0, 4.0], [0.0, 6.0]],
])
G_tiny, g_tiny = 2, 2
W_K_grouped = W_K.reshape(G_tiny, g_tiny, 2, 2).mean(axis=1)
x = np.array([1.0, 1.0])
keys_grouped = np.einsum("gij,j->gi", W_K_grouped, x)
print("group 0 W_K:\n", W_K_grouped[0])
for q_idx in range(4):
    kv_idx = q_idx // g_tiny
    print(f"Q{q_idx} -> KV{kv_idx}: k = {keys_grouped[kv_idx]}")
```

## What to reproduce

To test GQA directly:

1. **Add grouped head indexing.** Modify an attention block to project $G$ key and value heads, then broadcast each KV head across $H / G$ query heads before scoring.
2. **Convert an MHA checkpoint.** Mean-pool every group of $H / G$ key and value projection matrices and measure the immediate loss jump before uptraining.
3. **Measure decode throughput.** Run autoregressive generation across growing batch sizes and compare memory consumption and tokens per second for MHA, GQA, and MQA.

## Where the paper stops

Ainslie et al. (2023) ran their core experiments by uptraining encoder-decoder T5 checkpoints rather than pretraining large decoder-only LLMs from scratch. Even though GQA slashes KV cache size by a constant factor $H / G$, the cache still grows linearly with both sequence length $S$ and batch size $B$.

Picking the best group count $G$ remains a hardware-specific trade-off. Smaller $G$ saves more bandwidth, while larger $G$ preserves more capacity for tasks that rely on fine-grained retrieval across many heads.

### Where this shows up in LLMs

Grouped-query attention is now a standard architectural choice across modern open-weight decoder-only LLMs. Because a 4x or 8x smaller KV cache lets serving engines fit much larger batches and longer context windows on the same GPUs, GQA works directly alongside serving optimizations like PagedAttention and KV-cache quantization.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "For a model with H = 32 query heads and G = 8 KV heads, how many query heads share each KV head?",
      "options": [
        "1",
        "4",
        "8",
        "32"
      ],
      "answer": 1,
      "explain": "The group size is g = H / G = 32 / 8 = 4 query heads per KV head."
    },
    {
      "q": "In the worked example (L=32, H=32, d_h=128, fp16, S=4096, B=1), how much KV cache does GQA-8 use compared with MHA?",
      "options": [
        "512.0 MiB instead of 2048.0 MiB (4x smaller)",
        "1024.0 MiB instead of 2048.0 MiB (2x smaller)",
        "64.0 MiB instead of 2048.0 MiB (32x smaller)",
        "2048.0 MiB, the same as MHA"
      ],
      "answer": 0,
      "explain": "Reducing KV heads from 32 to 8 cuts KV cache memory by 32 / 8 = 4x, from 2048.0 MiB down to 512.0 MiB. The 64.0 MiB figure corresponds to MQA (G = 1)."
    },
    {
      "q": "How does the uptraining recipe initialize each shared KV projection matrix from a pretrained MHA checkpoint?",
      "options": [
        "By randomly re-initializing all key and value matrices",
        "By keeping only the first head in each group and discarding the rest",
        "By summing the query matrices into the key matrices",
        "By mean-pooling the key and value projection matrices within each group"
      ],
      "answer": 3,
      "explain": "Ainslie et al. (2023) mean-pool the projection matrices of the g original heads in each group before running a short uptraining stage."
    },
    {
      "q": "Which special cases does GQA recover at its two extremes?",
      "options": [
        "G = 1 is MHA and G = H is MQA",
        "G = 0 is MHA and G = H is cross-attention",
        "G = 1 is MQA and G = H is MHA",
        "G = 2 is always equivalent to MQA"
      ],
      "answer": 2,
      "explain": "One shared KV head (G = 1) is multi-query attention, and one KV head per query head (G = H) is standard multi-head attention."
    }
  ]
}
```
