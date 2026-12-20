---
title: "MoE expert-parallel inference"
summary: "Mixture-of-Experts models save compute per token, but expert parallelism adds all-to-all communication and straggler delays when routing is uneven."
---

A dense transformer passes every token through the same feed-forward network. A **Mixture-of-Experts (MoE)** model splits that layer into many smaller expert networks and sends each token to only a few of them. That cuts arithmetic per token, yet all expert weights still live in GPU memory, so serving relies on **expert parallelism**: placing different experts on different GPUs.

Drag left and right in the sketch below to skew the router's assignments across four GPUs sharing a 1024-token batch (top-$k = 2$, so 2048 total assignments). Watch GPU 0 turn orange as it becomes the **straggler** that forces the other three GPUs to wait idle at the barrier.

```p5
// @title Expert routing skew across 4 GPUs
// @height 340
// @caption Drag left and right to shift extra assignments onto GPU 0 (from 512 balanced up to 1120).
function sketch(p, size) {
  var load0 = 920;
  var totalAssign = 2048;
  var avg = 512;
  var left = 56;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateSkew() {
    var f = p.constrain((p.mouseX - left) / (p.width - 2 * left), 0, 1);
    load0 = Math.round(512 + f * (1120 - 512));
  }
  p.mousePressed = updateSkew;
  p.mouseDragged = updateSkew;
  p.draw = function () {
    p.background(250, 250, 251);
    var chartW = p.width - 2 * left;
    var rem = totalAssign - load0;
    var l1 = Math.round(rem * 0.425);
    var l2 = Math.round(rem * 0.319);
    var l3 = rem - l1 - l2;
    var loads = [load0, l1, l2, l3];
    var maxLoad = Math.max(loads[0], loads[1], loads[2], loads[3]);
    var maxAxis = 1200;
    var topY = 66;
    var botY = 236;
    var chartH = botY - topY;
    var avgY = botY - (avg / maxAxis) * chartH;

    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    var factor = maxLoad / avg;
    var idlePct = (1 - avg / maxLoad) * 100;
    p.text("Straggler factor: " + factor.toFixed(2) + "x   |   Idle GPU capacity: " + idlePct.toFixed(1) + "%", left, 32);

    var gap = 24;
    var barW = (chartW - 3 * gap) / 4;
    for (var i = 0; i < 4; i++) {
      var bx = left + i * (barW + gap);
      var bh = (loads[i] / maxAxis) * chartH;
      p.fill(loads[i] === maxLoad && maxLoad > avg ? p.color(255, 79, 31) : p.color(36, 70, 216));
      p.rect(bx, botY - bh, barW, bh);
      p.fill(20, 24, 31);
      p.textAlign(p.CENTER, p.BOTTOM);
      p.text(loads[i], bx + barW / 2, botY - bh - 4);
      p.fill(110, 118, 129);
      p.textAlign(p.CENTER, p.TOP);
      p.text("GPU " + i, bx + barW / 2, botY + 8);
    }
    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    p.line(left, avgY, left + chartW, avgY);
    p.noStroke();
    p.fill(14, 140, 122);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("Balanced target: 512", left + chartW, avgY - 4);

    p.textAlign(p.LEFT, p.TOP);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(4);
    p.line(left, p.height - 42, left + chartW, p.height - 42);
    var knobX = left + ((load0 - 512) / (1120 - 512)) * chartW;
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(knobX, p.height - 42, 14);
    p.fill(110, 118, 129);
    p.text("Drag to skew routing toward GPU 0", left, p.height - 20);
  };
}
```

## How an expert-parallel layer runs

Suppose a layer has $E$ experts sharded evenly across $P$ GPUs, so each GPU holds $E/P$ experts. Every incoming token runs through a small gating network (the router) that selects the top-$k$ experts. Serving that layer requires four steps:

1. **All-to-all dispatch.** Each GPU sends its token hidden states over the interconnect to whichever GPU holds each selected expert.
2. **Local expert compute.** Each GPU executes its local expert feed-forward matrices on the tokens it received.
3. **All-to-all combine.** Each GPU sends the processed expert outputs back to the tokens' originating GPUs.
4. **Weighted sum.** Each originating GPU combines the $k$ returned vectors using the router weights.

Unlike tensor parallelism, which splits every weight matrix, expert parallelism keeps each expert whole on one device. That keeps local matrix multiplications clean, but it introduces two new bottlenecks: **all-to-all communication** and **load imbalance**.

## The formulas

With $T$ tokens in the batch and $k$ active experts per token, there are $T \cdot k$ token-to-expert assignments. Under ideal uniform routing across $P$ GPUs, the average assignments per GPU is $\bar{n} = T k / P$, and a fraction $(P - 1) / P$ must cross to a different GPU.

Assuming no deduplication across experts placed on the same GPU, the expected bytes each GPU sends (counting both dispatch out and combine back) is:

$$
B_{\text{gpu}} = 2 \cdot \bar{n} \cdot \frac{P - 1}{P} \cdot d \cdot b
$$

Here $d$ is the hidden dimension, $b$ is bytes per element (2 for BF16 or FP16), and the factor of 2 covers dispatch and combine. Over a per-GPU link with effective bandwidth $B_{\text{link}}$ and fixed collective startup latency $\tau_0$, communication takes:

$$
T_{\text{comm}} = \tau_0 + \frac{B_{\text{gpu}}}{B_{\text{link}}}
$$

When routing is uneven, let $n_j$ be the assignments hitting GPU $j$. Because all GPUs synchronize before returning tokens, the **straggler factor** $\rho$ and resulting **idle capacity fraction** are:

$$
\rho = \frac{\max_j n_j}{\bar{n}}, \qquad f_{\text{idle}} = 1 - \frac{\bar{n}}{\max_j n_j}
$$

Some systems cap each GPU's buffer at $C \cdot \bar{n}$ assignments, where $C \ge 1$ is the **capacity factor**. Any assignment past that cap overflows and must be dropped or rerouted to a backup expert.

## The worked example

Consider an illustrative MoE layer with $E = 8$ experts spread across $P = 4$ GPUs (2 experts per GPU), hidden size $d = 4096$, top-$k = 2$, and BF16 activations ($b = 2$ bytes).

**Large batch ($T = 1024$ tokens, e.g. prefill).** There are $1024 \times 2 = 2048$ assignments, so $\bar{n} = 512$ per GPU. Under uniform routing, $(4 - 1)/4 = 0.75$ are remote, giving $512 \times 0.75 = 384$ remote assignments per GPU. Counting dispatch and combine:

$$
B_{\text{gpu}} = 2 \times 384 \times 4096 \times 2 = 6{,}291{,}456 \text{ bytes (6.0 MiB per GPU)}
$$

Compare two illustrative links per layer:

| Link class (illustrative) | Bandwidth | Startup $\tau_0$ | Data time | Total $T_{\text{comm}}$ |
|---|---|---|---|---|
| Intra-node interconnect | 50 GiB/s | 0.05 ms | 0.117 ms | 0.167 ms |
| Cross-node network | 12.5 GiB/s | 0.10 ms | 0.469 ms | 0.569 ms |

In a 32-layer model, that cross-node overhead adds up to over 18 ms per forward pass just for routing bytes back and forth (before counting compute or stragglers).

**Small-batch decode ($T = 8$ tokens).** Each GPU moves only **48.0 KiB** per layer. On the 50 GiB/s intra-node link, data time shrinks to **0.0009 ms**, yet the **0.05 ms** startup latency stays fixed. Low-batch MoE decode is therefore **latency-bound** on communication collectives and **memory-bandwidth-bound** on reading the weights of whichever experts wake up.

**Skewed routing ($T = 1024$).** Suppose real user prompts send `[920, 480, 360, 288]` assignments to the four GPUs (still summing to 2048). GPU 0 becomes the straggler:

- Straggler factor: $\rho = 920 / 512 = 1.797$ (nearly 1.8 times slower than balanced).
- Idle fraction: $f_{\text{idle}} = 1 - 512 / 920 = 0.443$, meaning **44.3%** of GPU capacity waits at the barrier.
- With a capacity factor $C = 1.25$, each GPU accepts at most $1.25 \times 512 = 640$ assignments. GPU 0 overflows by $920 - 640 = 280$ assignments, or **13.7%** of the entire batch.

## Code

This script reproduces the communication volumes, link times, skew metrics, and small-batch decode check.

```python
T, k, P, d, b = 1024, 2, 4, 4096, 2
total_assign = T * k
avg_per_gpu = total_assign / P
remote_frac = (P - 1) / P
remote_per_gpu = avg_per_gpu * remote_frac
bytes_per_gpu = 2 * remote_per_gpu * d * b

print("total_assignments:", total_assign, "avg_per_gpu:", round(avg_per_gpu, 1))
print("remote_per_gpu:", round(remote_per_gpu, 1), "bytes_per_gpu:", int(bytes_per_gpu), f"({round(bytes_per_gpu / 1024**2, 2)} MiB)")

for name, bw_gibs, lat_ms in [
    ("intra-node (50 GiB/s)", 50.0, 0.05),
    ("cross-node (12.5 GiB/s)", 12.5, 0.10),
]:
    data_ms = bytes_per_gpu / (bw_gibs * 1024**3 / 1000.0)
    print(f"  {name}: data={round(data_ms, 3)} ms, total={round(lat_ms + data_ms, 3)} ms")

loads = [920, 480, 360, 288]
max_load = max(loads)
print("skew_factor:", round(max_load / avg_per_gpu, 3), "idle_pct:", round((1 - avg_per_gpu / max_load) * 100, 1))

cap = int(1.25 * avg_per_gpu)
overflow = sum(max(0, n - cap) for n in loads)
print(f"cap={cap}, overflow={overflow}, overflow_pct={round(overflow / total_assign * 100, 1)}%")

dec_bytes = 2 * ((8 * k / P) * remote_frac) * d * b
dec_data_ms = dec_bytes / (50.0 * 1024**3 / 1000.0)
print(f"decode T=8: {round(dec_bytes / 1024, 1)} KiB, data={round(dec_data_ms, 4)} ms, startup=0.05 ms")
```

## Where this shows up in LLMs

Large sparse MoE models run with dozens or hundreds of experts and combine expert parallelism with tensor or data parallelism so all weights fit in GPU memory. During training, auxiliary load-balancing losses encourage uniform routing, yet real inference traffic often skews toward popular experts (for example, code or specific languages). Production servers soften stragglers by replicating hot experts across multiple GPUs, fusing dispatch and combine kernels, and keeping expert-parallel groups inside high-speed intra-node domains whenever possible.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In expert-parallel inference, what causes the two all-to-all collective calls inside every MoE layer?",
      "options": [
        "Computing softmax over the vocabulary",
        "Copying the entire KV cache to CPU RAM",
        "Dispatching tokens to the GPUs holding their chosen experts and combining outputs back",
        "Sharding the embedding table across nodes"
      ],
      "answer": 2,
      "explain": "Because experts live on different GPUs, tokens must be dispatched to the devices holding their selected top-k experts, and the expert outputs must be sent back for the weighted sum."
    },
    {
      "q": "In the worked example with loads [920, 480, 360, 288] and average 512, what is the idle GPU capacity fraction?",
      "options": ["13.7%", "25.0%", "79.7%", "44.3%"],
      "answer": 3,
      "explain": "The straggler handles 920 assignments, so f_idle = 1 - 512 / 920 = 0.443 (44.3%). 13.7% is the capacity-factor overflow rate at C = 1.25."
    },
    {
      "q": "For small-batch decode (T = 8) over the 50 GiB/s intra-node link, what dominates all-to-all communication time?",
      "options": [
        "Fixed collective startup latency (0.05 ms vs 0.0009 ms data time)",
        "Link bandwidth saturation",
        "Buffer overflow from capacity factor C = 1.25",
        "Attention score matrix multiplication"
      ],
      "answer": 0,
      "explain": "Only 48 KiB moves per GPU, which takes under one microsecond of bandwidth time, leaving the fixed 0.05 ms collective startup latency as almost the entire cost."
    },
    {
      "q": "How does replicating a heavily used 'hot' expert onto an extra GPU help inference?",
      "options": [
        "It shrinks the hidden dimension d",
        "It spreads assignments across more devices to lower the straggler factor",
        "It turns FP16 activations into FP32",
        "It removes the need for a gating router"
      ],
      "answer": 1,
      "explain": "If one expert attracts far more tokens than average, placing a copy on a second GPU lets the scheduler split its load and cut barrier wait time on the other devices."
    }
  ]
}
```
