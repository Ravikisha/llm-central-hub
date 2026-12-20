---
title: "Lab: KV cache memory"
summary: "Measure how context length, KV head count, batch size, and precision scale the memory needed for a transformer KV cache."
---

During autoregressive decoding, a transformer generates one token at a time. Recomputing keys and values for every earlier token on every step would waste compute, so serving engines save them in a key-value (KV) cache. As prompts grow longer and more users share a GPU, that cache often consumes more memory than you expect.

## Hypothesis

With layer count, head dimension, batch size, and precision held fixed, KV cache memory should grow strictly linearly with context length. Replacing multi-head attention (MHA) with grouped-query attention (GQA) or multi-query attention (MQA) should shrink the slope of that line by the exact ratio of KV heads.

## Interactive experiment

Drag the horizontal slider at the bottom of the sketch to sweep context length $S$ from 512 to 8,192 tokens for an illustrative 32-layer model ($d_h = 128$, batch size $B = 1$, 16-bit floats). Watch the three curves grow at constant slopes: MHA ($H_{kv} = 32$) in blue, GQA ($H_{kv} = 8$) in teal, and MQA ($H_{kv} = 1$) in grey. The orange dots mark the current sequence length.

```p5
// @title KV cache memory vs context length
// @height 360
// @caption Drag the slider to change context length S from 512 to 8,192 tokens.
function sketch(p, size) {
  var seqLen = 2048;
  var dragging = false;
  var layers = 32, headDim = 128, bytesPerElem = 2, gib = 1024 * 1024 * 1024, yMax = 4.5;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function cacheGiB(s, hKv) { return (2 * layers * s * hKv * headDim * bytesPerElem) / gib; }
  function updateSlider() {
    var L = 60, R = p.width - 36;
    seqLen = Math.round((512 + p.constrain((p.mouseX - L) / (R - L), 0, 1) * 7680) / 64) * 64;
  }
  p.mousePressed = function () {
    if (p.mouseY > p.height - 70 && p.mouseY < p.height - 10) { dragging = true; updateSlider(); }
  };
  p.mouseDragged = function () { if (dragging) updateSlider(); };
  p.mouseReleased = function () { dragging = false; };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 60, R = p.width - 36, T = 48, B = p.height - 92;
    function X(s) { return L + ((s - 512) / (8192 - 512)) * (R - L); }
    function Y(g) { return B - (g / yMax) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    var g;
    for (g = 0; g <= 4; g++) {
      p.line(L, Y(g), R, Y(g));
      p.noStroke();
      p.fill(110, 118, 129);
      p.textSize(13);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(g + " GiB", L - 8, Y(g));
      p.stroke(20, 24, 31, 30);
    }

    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    var ticks = [512, 2048, 4096, 6144, 8192];
    p.noStroke();
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (var i = 0; i < ticks.length; i++) {
      p.text(ticks[i], X(ticks[i]), B + 8);
    }

    var configs = [
      { name: "MHA (32)", h: 32, col: p.color(36, 70, 216) },
      { name: "GQA (8)", h: 8, col: p.color(14, 140, 122) },
      { name: "MQA (1)", h: 1, col: p.color(110, 118, 129) }
    ];

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1.5);
    p.line(X(seqLen), T, X(seqLen), B);

    for (var c = 0; c < configs.length; c++) {
      var cfg = configs[c];
      p.stroke(cfg.col);
      p.strokeWeight(2.5);
      p.line(X(512), Y(cacheGiB(512, cfg.h)), X(8192), Y(cacheGiB(8192, cfg.h)));
      var val = cacheGiB(seqLen, cfg.h);
      p.noStroke();
      p.fill(255, 79, 31);
      p.circle(X(seqLen), Y(val), 9);
      p.fill(cfg.col);
      p.textSize(13);
      p.textAlign(p.LEFT, p.BOTTOM);
      p.text(cfg.name + ": " + val.toFixed(3), L + 10, T + 20 + c * 18);
    }

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.textSize(13);
    p.text("Context S = " + seqLen + " tokens  (B = 1, 16-bit, L = 32, d_h = 128)", L, 16);

    var sy = p.height - 42;
    var sx = X(seqLen);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(4);
    p.line(L, sy, R, sy);
    p.stroke(14, 140, 122);
    p.line(L, sy, sx, sy);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(sx, sy, 16);
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.TOP);
    p.text("512 tokens", L, sy + 14);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("8,192 tokens", R, sy + 14);
  };
}
```

## The formula

Every transformer layer stores one key vector and one value vector for every token in the sequence, across every KV head and every request in the batch:

$$
\text{Bytes}_{\text{KV}} = 2 \cdot L \cdot B \cdot S \cdot H_{kv} \cdot d_h \cdot b
$$

Here $2$ accounts for both keys and values, $L$ is the number of layers, $B$ is the batch size, $S$ is the context length in tokens, $H_{kv}$ is the number of key-value heads, $d_h$ is the dimension of each head, and $b$ is bytes per stored number (2 bytes for 16-bit floats, 1 byte for 8-bit formats). Divide by $1024^3$ to convert bytes to gibibytes (GiB). Notice that every factor enters linearly: doubling any single one doubles the cache.

## Worked example

Use an illustrative model configuration with $L = 32$ layers, $d_h = 128$, $B = 1$ request, and $b = 2$ bytes per element (16-bit floats).

First compute the cost of one token and one KV head across the whole network:

$$
2 \times 32 \times 128 \times 2 = 16{,}384 \text{ bytes} = 16.0 \text{ KiB}
$$

Now multiply by the number of KV heads:

- **MHA ($H_{kv} = 32$):** $32 \times 16.0 = 512$ KiB, which is $0.5000$ MiB per token. At $S = 2{,}048$ tokens, the cache is $1{,}024$ MiB, or $1.000$ GiB. At $S = 4{,}096$ tokens, it doubles to $2.000$ GiB.
- **GQA ($H_{kv} = 8$):** $8 \times 16.0 = 128$ KiB, or $0.1250$ MiB per token. That is a $4\times$ reduction compared with MHA. At $S = 4{,}096$ tokens, the cache takes $0.500$ GiB.
- **MQA ($H_{kv} = 1$):** $16.0$ KiB, or $0.0156$ MiB per token. That is a $32\times$ reduction compared with MHA. At $S = 4{,}096$ tokens, the cache takes $0.0625$ GiB (64 MiB).

Batching multiplies these numbers directly. Serving $B = 8$ simultaneous requests of length $S = 4{,}096$ needs $16.0$ GiB with MHA in 16-bit precision, $4.0$ GiB with GQA in 16-bit, or $2.0$ GiB with GQA quantized to 8-bit ($b = 1$).

## Run the experiment in Python

This script reproduces the per-token cost, the context-length sweep, and the batch-size and quantization comparisons.

```python
layers = 32
batch_size = 1
head_dim = 128
bytes_per_elem = 2
GIB = 1024 ** 3

def kv_cache_gib(seq_len, kv_heads, batch=batch_size, b=bytes_per_elem):
    total_bytes = 2 * layers * batch * seq_len * kv_heads * head_dim * b
    return total_bytes / GIB

print("bytes per token per kv head:", 2 * layers * head_dim * bytes_per_elem)
print("KiB per token per kv head:", (2 * layers * head_dim * bytes_per_elem) / 1024)

for label, h_kv in [("MHA", 32), ("GQA", 8), ("MQA", 1)]:
    mib_per_tok = (2 * layers * h_kv * head_dim * bytes_per_elem) / (1024 ** 2)
    print(f"{label} (H_kv={h_kv}): {mib_per_tok:.4f} MiB/token")

print("\nKV cache size in GiB (B=1, 16-bit):")
for seq_len in [512, 1024, 2048, 4096, 6144, 8192]:
    print(
        f"S={seq_len:4d}: "
        f"MHA={kv_cache_gib(seq_len, 32):.3f} GiB  "
        f"GQA={kv_cache_gib(seq_len, 8):.3f} GiB  "
        f"MQA={kv_cache_gib(seq_len, 1):.3f} GiB"
    )

print("\nScaling checks at S=4096:")
print("MHA B=8, 16-bit:", round(kv_cache_gib(4096, 32, batch=8, b=2), 3), "GiB")
print("GQA B=8, 16-bit:", round(kv_cache_gib(4096, 8, batch=8, b=2), 3), "GiB")
print("MHA B=1,  8-bit:", round(kv_cache_gib(4096, 32, batch=1, b=1), 3), "GiB")
print("GQA B=8,  8-bit:", round(kv_cache_gib(4096, 8, batch=8, b=1), 3), "GiB")
```

## Results table to fill in

Drag the slider to $S = 1{,}024$ and $S = 6{,}144$ to fill the missing rows, then confirm them against the Python output.

| Context $S$ | MHA ($H_{kv}=32$) GiB | GQA ($H_{kv}=8$) GiB | MQA ($H_{kv}=1$) GiB | Matches hypothesis? |
|---|---|---|---|---|
| 1,024 | Fill from sketch | Fill from sketch | Fill from sketch | Fill in |
| 2,048 | 1.000 | 0.250 | 0.031 | Yes |
| 4,096 | 2.000 | 0.500 | 0.062 | Yes |
| 6,144 | Fill from sketch | Fill from sketch | Fill from sketch | Fill in |
| 8,192 | 4.000 | 1.000 | 0.125 | Yes |

## What to observe and common mistakes

Look at the slope of each line in the sketch. Even at $B = 1$, MHA reaches 4.000 GiB at 8,192 tokens. A common mistake is sizing a GPU only for model weights and leaving little headroom for the KV cache. Because weights are fixed once loaded while the KV cache scales with $B \times S$, concurrent long-context requests can exhaust memory even when a single short prompt runs comfortably.

Another frequent error is confusing the number of query heads $H_q$ with the number of KV heads $H_{kv}$. Under grouped-query attention, several query heads share each key-value head, so only $H_{kv}$ enters the cache equation. Also keep binary and decimal units distinct: a gibibyte (GiB) is $1024^3$ bytes, whereas a gigabyte (GB) is $10^9$ bytes, about 7% smaller. As a follow-up in Python, change `seq_len` to `32768` and see why long-context serving depends on both fewer KV heads and lower-precision caches.

## Where this shows up in LLMs

Modern open-weight transformers widely adopt grouped-query attention instead of full multi-head attention specifically to shrink the KV cache and reduce memory-bandwidth pressure during decoding. Serving frameworks pair that architectural change with paged memory allocation, prefix caching for shared system prompts, and 8-bit KV cache quantization so more requests fit on the same hardware.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example (L=32, d_h=128, B=1, 16-bit), how much KV cache does GQA with 8 KV heads need at S = 4,096 tokens?",
      "options": ["0.062 GiB", "0.500 GiB", "2.000 GiB", "4.000 GiB"],
      "answer": 1,
      "explain": "GQA uses 0.1250 MiB per token, so 4,096 tokens take 512 MiB, which equals 0.500 GiB. The 2.000 GiB figure is MHA (32 KV heads)."
    },
    {
      "q": "If a model switches from 32 KV heads to 8 KV heads while keeping every other setting unchanged, how does the KV cache change?",
      "options": [
        "It shrinks by a factor of 2",
        "It stays the same because query heads did not change",
        "It shrinks by a factor of 4",
        "It shrinks by a factor of 16"
      ],
      "answer": 2,
      "explain": "KV cache size is directly proportional to H_kv. Moving from 32 to 8 divides the cache by 32 / 8 = 4."
    },
    {
      "q": "Why does the formula include a leading factor of 2?",
      "options": [
        "Every token stores both a key vector and a value vector",
        "Queries and keys are stored together",
        "The cache duplicates each layer for safety",
        "16-bit floats always count twice"
      ],
      "answer": 0,
      "explain": "Keys and values must both be kept for past tokens; queries are only needed for the current step and are not cached. Precision is counted separately by b."
    },
    {
      "q": "With batch size B = 8 and S = 4,096 in the worked example, which configuration uses 2.0 GiB of KV cache?",
      "options": [
        "MHA in 16-bit",
        "GQA in 16-bit",
        "MHA in 8-bit",
        "GQA in 8-bit"
      ],
      "answer": 3,
      "explain": "GQA in 16-bit at B = 8 takes 4.0 GiB; dropping from 2 bytes to 1 byte per element halves it to 2.0 GiB. MHA at B = 8 takes 16.0 GiB in 16-bit and 8.0 GiB in 8-bit."
    }
  ]
}
```
