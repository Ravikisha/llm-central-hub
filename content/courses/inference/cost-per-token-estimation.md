---
title: "Cost per token estimation"
summary: "Estimating serving cost turns hourly GPU rent, real utilization, and input-output token ratios into a unit price per million tokens."
---

An LLM API bills by the million tokens, while cloud infrastructure bills by the GPU-hour. Turning one into the other requires knowing how fast a GPU runs each phase, how busy it stays across a real day of traffic, and how much overhead surrounds the chip. Skipping any of those factors produces prices that look cheap on paper and lose money in production.

Drag left and right below to change average **effective GPU utilization** from 10% to 90%. Watch the cost per million output tokens (blue curve) drop steeply as fixed hourly hardware cost spreads across more useful tokens, using illustrative values of `$2.50/GPU-hour` all-in and `1,600` peak output tokens per second.

```p5
// @title Output token cost vs GPU utilization
// @height 340
// @caption Drag left and right to change average utilization from 10% to 90%.
function sketch(p, size) {
  var u = 0.5;
  var cEff = 2.50;
  var rOut = 1600;
  var left = 60;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateU() {
    var f = p.constrain((p.mouseX - left) / (p.width - 2 * left), 0, 1);
    u = 0.1 + f * 0.8;
  }
  p.mousePressed = updateU;
  p.mouseDragged = updateU;
  function costAt(util) {
    return (cEff * 1e6) / (3600 * rOut * util);
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var R = p.width - 24;
    var T = 44;
    var B = p.height - 64;
    var maxCost = 4.6;
    function X(util) { return left + ((util - 0.1) / 0.8) * (R - left); }
    function Y(c) { return B - (Math.min(c, maxCost) / maxCost) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) { p.line(left, Y(g), R, Y(g)); }
    p.stroke(20, 24, 31);
    p.line(left, B, R, B);
    p.line(left, T, left, B);

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 4; g++) { p.text("$" + g, left - 8, Y(g)); }
    p.textAlign(p.CENTER, p.TOP);
    for (var pct = 10; pct <= 90; pct += 20) {
      p.text(pct + "%", X(pct / 100), B + 6);
    }

    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    var px = X(0.1), py = Y(costAt(0.1));
    for (var s = 0.11; s <= 0.901; s += 0.01) {
      var nx = X(s), ny = Y(costAt(s));
      p.line(px, py, nx, ny);
      px = nx;
      py = ny;
    }

    var cu = costAt(u);
    var cx = X(u), cy = Y(cu);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(cx, cy, 11);

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Utilization: " + (u * 100).toFixed(0) + "%   |   Output cost: $" + cu.toFixed(3) + " per 1M tokens", left, 14);
    p.fill(14, 140, 122);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("Illustrative: $2.50/hr, 1,600 tok/s peak", R, B - 8);

    p.textAlign(p.LEFT, p.TOP);
    p.fill(110, 118, 129);
    p.text("Drag to change average GPU utilization", left, p.height - 26);
  };
}
```

## Four ingredients of token cost

**All-in hourly rate.** You pay for more than the bare GPU. Host CPUs, system RAM, networking, logging, autoscaling headroom, and failover replicas add a multiplier on top of raw chip rent.

**Phase throughput.** Prefill processes prompt tokens in parallel and stays compute-bound, reaching high tokens per second per GPU. Decode generates one token at a time per sequence while rereading weights and the KV cache, so its sustained throughput per GPU is much lower. That gap explains why output tokens cost several times more than input tokens.

**Utilization.** Traffic arrives in peaks and valleys. A cluster sized for peak demand sits partly idle overnight, and rolling restarts or cancelled requests consume more capacity. Average utilization is therefore well below 100%.

**Context length.** Long prompts grow the KV cache per active sequence, which lowers the maximum batch size during decode. Smaller batches reduce output tokens per second and raise cost per token.

## The formulas

Let $C_{\text{gpu}}$ be raw hourly cost per GPU and $h$ be the non-GPU overhead fraction (for host, network, storage, and redundancy). The effective hourly cost is:

$$
C_{\text{eff}} = C_{\text{gpu}} \cdot (1 + h)
$$

For a phase with sustained peak throughput $R$ tokens per second per GPU and average utilization $u \in (0, 1]$, the **cost per million tokens** is:

$$
\text{cost}_{1\text{M}} = \frac{C_{\text{eff}} \cdot 10^6}{3600 \cdot R \cdot u}
$$

Here $3600$ converts hours to seconds. Because $u$ sits in the denominator, halving utilization doubles unit cost.

For a **blended request** with $L_{\text{in}}$ input tokens and $L_{\text{out}}$ output tokens, using peak rates $R_{\text{in}}$ and $R_{\text{out}}$, the total request cost is:

$$
C_{\text{req}} = \frac{C_{\text{eff}}}{3600 \cdot u} \cdot \left(\frac{L_{\text{in}}}{R_{\text{in}}} + \frac{L_{\text{out}}}{R_{\text{out}}}\right)
$$

Notice that the ratio of output price to input price equals $R_{\text{in}} / R_{\text{out}}$.

## The worked example

All figures below are **illustrative** for calculation practice (not quotes for any cloud provider or model).

Suppose one GPU costs `$2.00/hour` raw, with $h = 0.25$ (25% overhead) for host, networking, and redundancy. Then $C_{\text{eff}} = \$2.50/\text{GPU-hour}$. Suppose sustained peak throughput is $R_{\text{in}} = 8{,}000$ input tokens/sec and $R_{\text{out}} = 1{,}600$ output tokens/sec (a **5.0:1** throughput ratio).

| Average utilization $u$ | Input cost per 1M | Output cost per 1M |
|---|---|---|
| 100% (ideal ceiling) | $0.087 | $0.434 |
| 50% (realistic average) | $0.174 | $0.868 |
| 25% (spiky traffic) | $0.347 | $1.736 |

Now price a single request at $u = 0.50$ with $L_{\text{in}} = 1{,}500$ input tokens and $L_{\text{out}} = 500$ output tokens:

- Input GPU-seconds: $1500 / 8000 = 0.1875$ s (cost: `$0.000260`).
- Output GPU-seconds: $500 / 1600 = 0.3125$ s (cost: `$0.000434`).
- Total GPU-seconds: $0.500$ s (cost: **`$0.000694`**, or **`$0.694`** per 1,000 requests).

Even though output tokens are only **25.0%** of the total 2,000 tokens, decode consumes **62.5%** of the GPU time and cost.

**The single-price trap.** Suppose someone ignores the split and quotes one blended price across all 2,000 tokens: $\$0.000694 \times 10^6 / 2000 =$ **`$0.347`** per 1M tokens. If a customer shifts to a decode-heavy workload (2,000 output tokens and almost no prompt), the server spends `$0.001736` per request while billing only `$0.000694` — a **-60.0%** margin loss.

## Code

This script reproduces the utilization table, the blended request breakdown, and the single-price trap.

```python
c_gpu = 2.00
overhead = 0.25
c_eff = c_gpu * (1.0 + overhead)
r_in, r_out = 8000.0, 1600.0

print(f"c_eff=${c_eff:.2f}/GPU-hr, R_in/R_out={round(r_in / r_out, 1)}")

def cost_per_1m(rate, u):
    return (c_eff * 1e6) / (3600.0 * rate * u)

for u in (1.0, 0.5, 0.25):
    print(f"  u={u:.2f}: input=${round(cost_per_1m(r_in, u), 3)}/1M, output=${round(cost_per_1m(r_out, u), 3)}/1M")

u = 0.50
l_in, l_out = 1500, 500
g_in, g_out = l_in / r_in, l_out / r_out
g_tot = g_in + g_out
cost_per_gpu_s = c_eff / (3600.0 * u)
req_in, req_out = g_in * cost_per_gpu_s, g_out * cost_per_gpu_s
req_tot = req_in + req_out

print(f"request gpu_s: in={round(g_in, 4)}, out={round(g_out, 4)}, total={round(g_tot, 4)}")
print(f"out share of gpu_s={round(g_out / g_tot * 100, 1)}%, out share of tokens={round(l_out / (l_in + l_out) * 100, 1)}%")
print(f"req cost: in=${round(req_in, 6)}, out=${round(req_out, 6)}, total=${round(req_tot, 6)}, per_1k=${round(req_tot * 1000, 3)}")

blended = req_tot * 1e6 / (l_in + l_out)
pure_out_cost = 2000 * cost_per_1m(r_out, u) / 1e6
pure_out_rev = 2000 * blended / 1e6
print(f"blended=${round(blended, 3)}/1M, pure decode actual=${round(pure_out_cost, 6)}, billed=${round(pure_out_rev, 6)}, margin={round((pure_out_rev - pure_out_cost) / pure_out_cost * 100, 1)}%")
```

## Where this shows up in LLMs

Every major inference provider separates input and output token rates because prefill and decode hit different hardware limits. Discounted rates for cached prompt tokens exist because prefix caching skips most of the prefill compute, lowering $g_{\text{in}}$. Long-context surcharge tiers appear when growing KV caches cut maximum decode batch size, reducing $R_{\text{out}}$ and pushing real cost per token upward. Quantization, speculative decoding, and continuous batching all show up directly in the formula by raising sustained throughput $R$.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why do output tokens typically cost several times more than input tokens to serve?",
      "options": [
        "Input tokens are billed in bytes rather than tokens",
        "Prefill processes tokens in parallel while decode is memory-bandwidth-bound with lower throughput per GPU",
        "Output tokens require retraining the model weights",
        "Decode runs exclusively on host CPUs"
      ],
      "answer": 1,
      "explain": "Because decode emits one token per sequence while rereading weights and the KV cache, sustained R_out is far lower than R_in, raising cost per million output tokens."
    },
    {
      "q": "In the worked example at u = 0.50, what share of total GPU-seconds goes to generating the 500 output tokens in a (1500 in, 500 out) request?",
      "options": ["25.0%", "50.0%", "62.5%", "80.0%"],
      "answer": 2,
      "explain": "Output consumes 500 / 1600 = 0.3125 s out of 0.500 s total, which is 62.5%, even though output is only 25.0% of the total token count."
    },
    {
      "q": "Holding effective hourly cost and peak throughput fixed, what happens to cost per million tokens when average utilization drops from 50% to 25%?",
      "options": [
        "It halves",
        "It stays unchanged",
        "It increases by 25%",
        "It doubles"
      ],
      "answer": 3,
      "explain": "Utilization u is in the denominator of the cost formula, so halving u from 0.50 to 0.25 doubles input cost ($0.174 to $0.347) and output cost ($0.868 to $1.736)."
    },
    {
      "q": "What is the main risk of quoting a single blended price per million tokens instead of separate input and output rates?",
      "options": [
        "Decode-heavy traffic costs more to serve than the blended rate bills",
        "Input-heavy traffic forces the KV cache to shrink",
        "It doubles the startup time of the GPU",
        "Utilization automatically drops to zero"
      ],
      "answer": 0,
      "explain": "A blended rate assumes a fixed input-to-output ratio. If users send mostly output-heavy requests, real serving cost exceeds the blended rate (losing 60% margin in the worked example)."
    }
  ]
}
```
