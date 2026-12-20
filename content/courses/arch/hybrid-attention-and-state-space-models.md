---
title: "Hybrid attention and state space models"
summary: "Hybrid backbones interleave cheap state space layers with a few full attention layers, keeping long-context memory small while preserving exact token recall."
---

Full attention remembers every past token directly, yet its key-value (KV) cache grows linearly with context length and fills GPU memory fast. State space models (SSMs) compress history into one fixed-size state vector, so their memory stays flat, yet exact lookup of an old detail gets harder as the state fills. Hybrid architectures combine both layers in the same stack to get most of the memory savings with far stronger recall.

Drag left and right in the sketch below to change how many of the 32 layers use full attention instead of an SSM. Watch the orange marker on the 131,072-token bar drop sharply as you replace attention layers with fixed-state layers.

```p5
// @title State memory across 32 layers by attention count
// @height 340
// @caption Drag left and right to change how many of the 32 layers use full attention.
function sketch(p, size) {
  var attnLayers = 4;
  var totalLayers = 32;
  var dModel = 2048;
  var dKv = 512;
  var dState = 16;
  var bytes = 2;
  var mib = 1024 * 1024;
  var lengths = [4096, 16384, 65536, 131072];
  var labels = ["4k", "16k", "64k", "128k"];

  function mem(la, n) {
    var ls = totalLayers - la;
    var kv = (la * 2 * n * dKv * bytes) / mib;
    var ssm = (ls * dModel * dState * bytes) / mib;
    return { kv: kv, ssm: ssm, total: kv + ssm };
  }

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function updateLayers() {
    var frac = p.constrain(p.map(p.mouseX, 40, p.width - 40, 0, 1), 0, 1);
    attnLayers = Math.round(frac * totalLayers);
  }

  p.mousePressed = function () { updateLayers(); };
  p.mouseDragged = function () { updateLayers(); };

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 66, R = p.width - 28, T = 56, B = p.height - 54;
    var maxMem = 8192;
    var plotW = R - L;
    var plotH = B - T;
    var ssmLayers = totalLayers - attnLayers;

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) {
      var gy = B - (g / 4) * plotH;
      p.line(L, gy, R, gy);
    }

    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 4; g++) {
      p.text(Math.round((g / 4) * maxMem), L - 8, B - (g / 4) * plotH);
    }

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Attention layers: " + attnLayers + "  |  SSM layers: " + ssmLayers, L, 16);
    p.fill(110, 118, 129);
    p.text("Per-sequence state (MiB) at four context lengths", L, 34);

    var slotW = plotW / lengths.length;
    var barW = Math.min(48, slotW * 0.32);

    for (var i = 0; i < lengths.length; i++) {
      var n = lengths[i];
      var cx = L + slotW * (i + 0.5);
      var pure = mem(totalLayers, n);
      var hyb = mem(attnLayers, n);

      var pureH = (pure.total / maxMem) * plotH;
      p.fill(20, 24, 31, 30);
      p.rect(cx - barW - 4, B - pureH, barW, pureH);

      var kvH = (hyb.kv / maxMem) * plotH;
      var ssmH = Math.max(2, (hyb.ssm / maxMem) * plotH);
      if (hyb.ssm === 0) { ssmH = 0; }
      p.fill(36, 70, 216);
      p.rect(cx + 4, B - kvH, barW, kvH);
      if (ssmH > 0) {
        p.fill(14, 140, 122);
        p.rect(cx + 4, B - kvH - ssmH, barW, ssmH);
      }

      if (i === lengths.length - 1) {
        p.fill(255, 79, 31);
        p.circle(cx + 4 + barW / 2, B - kvH - ssmH, 9);
        p.fill(20, 24, 31);
        p.textAlign(p.CENTER, p.BOTTOM);
        p.text(Math.round(hyb.total) + " MiB", cx + 4 + barW / 2, B - kvH - ssmH - 8);
      }

      p.fill(110, 118, 129);
      p.textAlign(p.CENTER, p.TOP);
      p.text(labels[i], cx, B + 8);
    }

    p.textAlign(p.LEFT, p.TOP);
    p.fill(110, 118, 129);
    p.text("Grey: pure attention   Blue: hybrid KV cache   Teal: SSM state", L, p.height - 22);
  };
}
```

## The idea

Attention and state space models fail in opposite ways. In attention, every token writes a key and value into a cache, so token 100,000 can look back directly at token 12 without losing precision. The price is that cache memory grows with every new token, and reading long prompts requires quadratic score work across the sequence.

An SSM replaces that growing cache with a fixed-size state vector updated at each step. That keeps per-token decoding fast and memory flat, even for very long documents. The weakness is associative recall: packing dozens of unrelated names, IDs, or exact quotes into one fixed vector forces older items to overwrite each other.

A hybrid backbone gives each layer type the job it handles best. Most layers in the stack are cheap SSM blocks (or gated linear recurrences) that mix local syntax, tone, and smooth running context in constant memory. Scattered at regular intervals are a small number of full self-attention layers that act as exact-recall checkpoints. Feed-forward MLP (or mixture-of-experts) blocks usually remain unchanged between them.

## The formula

Count the persistent state memory required for one sequence of length $n$ during generation (excluding model weights and short convolution buffers):

$$
M_{\text{hybrid}}(n) = L_{\text{attn}} \cdot 2 \, n \, d_{\text{kv}} \cdot b + L_{\text{ssm}} \cdot d_{\text{model}} \, d_{\text{state}} \cdot b
$$

Here $L_{\text{attn}}$ is the number of full attention layers, $L_{\text{ssm}}$ is the number of SSM layers, $n$ is the sequence length in tokens, $d_{\text{kv}}$ is the total key (or value) width per attention layer (the factor of $2$ counts both keys and values), $d_{\text{model}}$ is the model channel width, $d_{\text{state}}$ is the SSM state size per channel, and $b$ is the number of bytes per stored number (for example $2$ bytes for 16-bit floats).

The first term grows linearly with $n$. The second term does not contain $n$ at all. Setting one attention layer's cache equal to one SSM layer's state gives the crossover length:

$$
n_{\text{cross}} = \frac{d_{\text{model}} \, d_{\text{state}}}{2 \, d_{\text{kv}}}
$$

Beyond $n_{\text{cross}}$ tokens, every attention layer you replace with an SSM saves memory.

## The worked example

Take an illustrative 32-layer model with $d_{\text{model}} = 2048$, grouped-query attention width $d_{\text{kv}} = 512$ (four KV heads of dimension 128), SSM state width $d_{\text{state}} = 16$, and $b = 2$ bytes per value. Memory is reported in MiB ($1024^2$ bytes).

First find the crossover length: $n_{\text{cross}} = (2048 \times 16) / (2 \times 512) = 32$ tokens. For every context longer than 32 tokens, an SSM layer stores less state than an attention layer.

Compare three 32-layer stacks across three context lengths:

| Context $n$ | Pure attention (32 / 0) | Hybrid 1:7 (4 / 28) | Pure SSM (0 / 32) | Hybrid vs pure |
|---|---|---|---|---|
| `2,048` | `128.00 MiB` | `17.75 MiB` (`16.00` KV + `1.75` SSM) | `2.00 MiB` | `0.139` |
| `16,384` | `1024.00 MiB` | `129.75 MiB` (`128.00` KV + `1.75` SSM) | `2.00 MiB` | `0.127` |
| `131,072` | `8192.00 MiB` | `1025.75 MiB` (`1024.00` KV + `1.75` SSM) | `2.00 MiB` | `0.125` |

Walk through the `16,384`-token hybrid row by hand:
- KV cache for 4 attention layers: $4 \times 2 \times 16384 \times 512 \times 2 = 134{,}217{,}728$ bytes, which equals `128.00 MiB`.
- SSM state for 28 SSM layers: $28 \times 2048 \times 16 \times 2 = 1{,}835{,}008$ bytes, which equals `1.75 MiB`.
- Total hybrid state: `129.75 MiB`, against `1024.00 MiB` for pure attention (a ratio of `0.127`).

At `131,072` tokens, the pure transformer needs `8192.00 MiB` (8 GiB) for a single sequence's KV cache alone, while the 1:7 hybrid needs `1025.75 MiB` (about one eighth as much), and its 28 SSM layers still consume only `1.75 MiB`. The pure SSM ratio rounds to `0.000` at three decimals (`2.00 / 8192.00`, roughly `0.024%`), though it gives up direct attention lookup.

## Code

This script reproduces every number in the table and the crossover length.

```python
L_total = 32
d_model = 2048
d_kv = 512      # e.g., 4 KV heads x 128 dim (grouped-query attention)
d_state = 16    # SSM state size per channel
b_bytes = 2     # 16-bit floats
mib = 1024 ** 2


def cache_mib(L_attn, L_ssm, n):
    kv_bytes = L_attn * 2 * n * d_kv * b_bytes
    ssm_bytes = L_ssm * d_model * d_state * b_bytes
    return kv_bytes / mib, ssm_bytes / mib, (kv_bytes + ssm_bytes) / mib


configs = [
    ("Pure attention (32/0)", 32, 0),
    ("Hybrid 1:7 (4/28)", 4, 28),
    ("Pure SSM (0/32)", 0, 32),
]

for n in [2048, 16384, 131072]:
    print(f"--- n = {n} tokens ---")
    pure_total = cache_mib(32, 0, n)[2]
    for name, la, ls in configs:
        kv_m, ssm_m, tot_m = cache_mib(la, ls, n)
        ratio = tot_m / pure_total
        print(f"{name:24s} KV={kv_m:7.2f} MiB  SSM={ssm_m:5.2f} MiB  Total={tot_m:7.2f} MiB  vs pure={ratio:.3f}")

crossover_n = (d_model * d_state) / (2 * d_kv)
print("crossover tokens (1 attn == 1 ssm):", round(crossover_n, 1))
```

## Where this shows up in LLMs

Several recent open language models interleave Mamba-style SSM layers (or gated linear recurrences) with a minority of full self-attention layers, often keeping one attention layer for every several recurrent layers. Pairing those hybrids with grouped-query attention or mixture-of-experts blocks lets serving engines fit much longer prompts and larger batches into the same GPU memory while retaining strong retrieval accuracy.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why do hybrid models keep a small number of full attention layers instead of using only SSM layers?",
      "options": [
        "SSM layers cannot process sequences longer than 32 tokens",
        "Attention layers give exact content-based lookup across the past, which fixed-size SSM states struggle to preserve",
        "SSM layers require a larger KV cache than attention layers",
        "Attention layers do not need any floating-point memory"
      ],
      "answer": 1,
      "explain": "Compressing a long history into one fixed state makes arbitrary exact recall harder. Adding periodic attention checkpoints recovers strong lookup while keeping most layers cheap. SSMs work well on long sequences and use far smaller state memory."
    },
    {
      "q": "In the worked example at n = 16,384 tokens, how much memory does the 1:7 hybrid (4 attention, 28 SSM) use?",
      "options": [
        "1.75 MiB",
        "129.75 MiB",
        "1024.00 MiB",
        "128.00 MiB"
      ],
      "answer": 1,
      "explain": "The 4 attention layers need 128.00 MiB of KV cache and the 28 SSM layers add 1.75 MiB of fixed state, totalling 129.75 MiB. Both 128.00 MiB and 1.75 MiB count only one half of the hybrid stack."
    },
    {
      "q": "As sequence length n increases eightfold from 16,384 to 131,072 tokens, what happens to the SSM state memory in the hybrid model?",
      "options": [
        "It stays constant at 1.75 MiB",
        "It grows eightfold to 14.00 MiB",
        "It grows sixty-fourfold",
        "It drops to zero"
      ],
      "answer": 0,
      "explain": "The SSM term L_ssm * d_model * d_state * b does not depend on sequence length n. Only the attention KV cache grows with n."
    },
    {
      "q": "At very long contexts, what does the hybrid-to-pure memory ratio approach when 4 out of 32 layers use full attention?",
      "options": [
        "0.500",
        "1.000",
        "0.125",
        "0.000"
      ],
      "answer": 2,
      "explain": "Because the constant SSM state becomes negligible next to the growing KV cache, the ratio approaches L_attn / L_total = 4 / 32 = 0.125."
    }
  ]
}
```
