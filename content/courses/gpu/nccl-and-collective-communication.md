---
title: "NCCL and collective communication"
summary: "Ring all-reduce splits tensors into chunks across GPUs so communication stays bounded by link bandwidth rather than growing linearly with GPU count."
---

Training a model across multiple GPUs means every device computes gradients on its own slice of data, then all devices must combine those gradients before updating the weights. Moving full tensors to one coordinator GPU quickly saturates that single device's links. Collective communication libraries such as NCCL (NVIDIA Collective Communications Library) solve this by organising GPUs into patterns like rings and trees so every link shares the work.

Drag left and right in the sketch below to change the message size $M$ from 1 MB to 256 MB (using illustrative values $\alpha = 20\,\mu\text{s}$ per step and $\beta = 50\text{ GB/s}$ per link). Watch how the ring curve stays nearly flat as GPU count grows, while the naive single-root curve climbs straight up. At very small messages, notice that the dashed teal latency floor takes up most of the ring time.

```p5
// @title Ring all-reduce vs naive root cost model
// @height 340
// @caption Drag left and right to vary message size M and compare latency vs bandwidth cost.
function sketch(p, size) {
  var mLog = 0.72; // maps [0,1] to [1 MB, 256 MB]
  var alphaMs = 0.02; // 20 us per step (illustrative)
  var betaMBps = 50000; // 50 GB/s = 50,000 MB/s (illustrative)
  var pMin = 2, pMax = 16;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      mLog = p.constrain(p.mouseX / p.width, 0, 1);
    }
  };

  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      mLog = p.constrain(p.mouseX / p.width, 0, 1);
    }
  };

  function msgMB() { return Math.pow(256, mLog); }
  function ringTime(P, M) { return 2 * (P - 1) * alphaMs + (2 * (P - 1) / P) * (M / betaMBps); }
  function latTime(P) { return 2 * (P - 1) * alphaMs; }
  function naiveTime(P, M) { return 2 * (P - 1) * alphaMs + 2 * (P - 1) * (M / betaMBps); }

  p.draw = function () {
    p.background(250, 250, 251);
    var M = msgMB();
    var L = 64, R = p.width - 24, T = 46, B = p.height - 46;
    var yMax = Math.max(naiveTime(pMax, M) * 1.1, latTime(pMax) * 1.5, 0.8);

    function X(P) { return L + ((P - pMin) / (pMax - pMin)) * (R - L); }
    function Y(ms) { return B - (ms / yMax) * (B - T); }

    // Grid lines
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) {
      var gy = T + (g / 4) * (B - T);
      p.line(L, gy, R, gy);
    }

    // Axes
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    // Axis labels
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 4; g++) {
      var val = yMax * (1 - g / 4);
      p.text(val.toFixed(val < 2 ? 2 : 1), L - 8, T + (g / 4) * (B - T));
    }
    p.textAlign(p.CENTER, p.TOP);
    var ticks = [2, 4, 8, 12, 16];
    for (var ti = 0; ti < ticks.length; ti++) {
      p.text(ticks[ti], X(ticks[ti]), B + 6);
    }
    p.text("Number of GPUs (P)", (L + R) / 2, B + 24);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("Time (ms)", L, T - 6);

    // Naive root curve (signal)
    p.stroke(255, 79, 31);
    p.strokeWeight(2.5);
    p.noFill();
    p.beginShape();
    for (var P = pMin; P <= pMax; P++) { p.vertex(X(P), Y(naiveTime(P, M))); }
    p.endShape();

    // Ring curve (cobalt)
    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    p.beginShape();
    for (P = pMin; P <= pMax; P++) { p.vertex(X(P), Y(ringTime(P, M))); }
    p.endShape();

    // Latency floor (teal dashed)
    p.stroke(14, 140, 122);
    p.strokeWeight(1.8);
    for (P = pMin; P < pMax; P++) {
      var x1 = X(P), y1 = Y(latTime(P)), x2 = X(P + 1), y2 = Y(latTime(P + 1));
      p.line(x1, y1, (x1 + x2) * 0.55, (y1 + y2) * 0.55);
    }

    // Readout markers at P = 8
    var pr = 8;
    p.noStroke();
    p.fill(36, 70, 216);
    p.circle(X(pr), Y(ringTime(pr, M)), 9);
    p.fill(255, 79, 31);
    p.circle(X(pr), Y(naiveTime(pr, M)), 9);

    // Legend
    p.textAlign(p.LEFT, p.CENTER);
    p.fill(20, 24, 31);
    p.text("Message M = " + M.toFixed(M < 10 ? 1 : 0) + " MB", L + 10, T + 12);
    p.fill(255, 79, 31);
    p.text("Naive root (" + naiveTime(pr, M).toFixed(2) + " ms at P=8)", L + 10, T + 30);
    p.fill(36, 70, 216);
    p.text("Ring (" + ringTime(pr, M).toFixed(2) + " ms at P=8)", L + 10, T + 48);
    p.fill(14, 140, 122);
    p.text("Ring latency floor", L + 10, T + 66);
  };
}
```

## Collectives and the ring algorithm

A **collective** is a communication call shared by a group of GPUs (often called ranks). Common collectives include **broadcast** (one GPU sends a tensor to all others), **reduce-scatter** (sum tensors elementwise and give each GPU one slice of the result), **all-gather** (collect one slice from each GPU so every GPU holds the whole tensor), and **all-reduce** (sum tensors and leave the full sum on every GPU). NCCL provides tuned implementations of these collectives over fast interconnects such as NVLink and InfiniBand.

Notice that an all-reduce equals a reduce-scatter followed immediately by an all-gather. **Ring all-reduce** arranges $P$ GPUs in a logical circle where each GPU sends only to its next neighbour and receives only from its previous neighbour. Every GPU splits its tensor of $M$ bytes into $P$ equal chunks, each of size $M / P$.

In **phase one (reduce-scatter)**, the ring runs $P - 1$ steps. In each step, every GPU sends one chunk forward and adds the chunk it receives from behind into its matching local chunk. After $P - 1$ steps, every GPU holds the finished sum for one distinct chunk.

In **phase two (all-gather)**, the ring runs $P - 1$ more steps. This time, each GPU simply forwards the completed chunk it received, overwriting its local incomplete copy. After $P - 1$ steps, every GPU holds all $P$ fully reduced chunks.

## The alpha-beta cost model

A standard textbook way to estimate collective time is the **alpha-beta model**. Every communication step pays a fixed startup latency $\alpha$ (time to initiate a transfer and synchronise) plus a transfer time proportional to message size divided by link bandwidth $\beta$.

For ring all-reduce, there are $2(P - 1)$ steps and each GPU sends one chunk of size $M / P$ per step:

$$T_{\text{ring}}(P, M) = 2(P - 1)\,\alpha + 2 \cdot \frac{P - 1}{P} \cdot \frac{M}{\beta}$$

Here $P$ is the number of GPUs, $M$ is the tensor size in bytes, $\alpha$ is the per-step startup latency in seconds, and $\beta$ is the unidirectional link bandwidth in bytes per second.

Compare that with a naive **gather-and-broadcast** through one root GPU. Assuming one full message crosses a link per step, the root receives $P - 1$ full tensors of size $M$ and sends $P - 1$ full tensors back:

$$T_{\text{naive}}(P, M) = 2(P - 1)\,\alpha + 2(P - 1) \cdot \frac{M}{\beta}$$

The bandwidth term is the big difference. As $P$ grows, the factor $2(P - 1) / P$ in ring all-reduce never exceeds $2$, so bandwidth time stays nearly flat. The naive factor $2(P - 1)$ grows linearly with $P$.

At tiny messages, the first term dominates instead. Because $2(P - 1)\alpha$ grows linearly with $P$, real libraries like NCCL switch to tree-based algorithms for small tensors so latency scales with $\log_2 P$ rather than $P$. Note that this simple model omits full-duplex overlap and pipelining details, so real wall times can differ by constant factors.

## The worked example

Use illustrative values with decimal units ($1\text{ MB} = 10^6\text{ bytes}$ and $1\text{ GB/s} = 10^9\text{ bytes/s}$): $P = 4$ GPUs, startup latency $\alpha = 20\,\mu\text{s}$ ($0.02\text{ ms}$), and link bandwidth $\beta = 50\text{ GB/s}$ ($50{,}000\text{ MB/s}$).

First, take a large gradient tensor, $M = 160\text{ MB}$.

| Metric | Ring all-reduce | Naive root |
|---|---|---|
| Total steps | 6 | 6 |
| Data per GPU (or through root) | 240.0 MB | 960.0 MB |
| Latency term | 0.120 ms | 0.120 ms |
| Bandwidth term | 4.800 ms | 19.200 ms |
| Total time | 4.920 ms | 19.320 ms |

With ring all-reduce, each chunk is $160 / 4 = 40\text{ MB}$. Six steps send $6 \times 40 = 240.0\text{ MB}$ per GPU, which matches $2 \cdot (3/4) \cdot 160 = 240.0\text{ MB}$. Latency is only $2.4\%$ of the total time, and the ring finishes $3.93\times$ faster than the naive root.

Now shrink the message to $M = 1\text{ MB}$ on the same four GPUs. Each GPU sends $1.5\text{ MB}$ in total, so bandwidth drops to $0.030\text{ ms}$, while latency stays at $0.120\text{ ms}$. The ring total is $0.150\text{ ms}$, and latency now accounts for $80.0\%$ of the time. The crossover message size where ring latency equals ring bandwidth is $M = \alpha P \beta = 4.0\text{ MB}$.

## Code

This script checks every number in the worked example and simulates the two phases of ring all-reduce on four small 4-element arrays.

```python
import numpy as np

def ring_cost(P, M_bytes, alpha_s, beta_Bps):
    steps = 2 * (P - 1)
    bytes_per_gpu = 2 * (P - 1) / P * M_bytes
    t_lat = steps * alpha_s
    t_bw = bytes_per_gpu / beta_Bps
    return steps, bytes_per_gpu, t_lat, t_bw, t_lat + t_bw

def naive_root_cost(P, M_bytes, alpha_s, beta_Bps):
    steps = 2 * (P - 1)
    bytes_through_root = 2 * (P - 1) * M_bytes
    t_lat = steps * alpha_s
    t_bw = bytes_through_root / beta_Bps
    return steps, bytes_through_root, t_lat, t_bw, t_lat + t_bw

P = 4
alpha_s = 20e-6       # 20 microseconds (illustrative)
beta_Bps = 50e9       # 50 GB/s (illustrative)

for M_mb in (160, 1):
    M_bytes = M_mb * 1e6
    steps, b_ring, lat_r, bw_r, tot_r = ring_cost(P, M_bytes, alpha_s, beta_Bps)
    _, b_naive, lat_n, bw_n, tot_n = naive_root_cost(P, M_bytes, alpha_s, beta_Bps)
    print(f"=== P={P}, M={M_mb} MB ===")
    print(f"  ring:  steps={steps}, sent/GPU={b_ring/1e6:.1f} MB, lat={lat_r*1e3:.3f} ms, bw={bw_r*1e3:.3f} ms, total={tot_r*1e3:.3f} ms")
    print(f"  naive: steps={steps}, root={b_naive/1e6:.1f} MB, lat={lat_n*1e3:.3f} ms, bw={bw_n*1e3:.3f} ms, total={tot_n*1e3:.3f} ms")
    print(f"  ratio naive/ring: {tot_n / tot_r:.2f}x, ring latency share: {lat_r / tot_r * 100:.1f}%")

M_cross = alpha_s * P * beta_Bps
print(f"Crossover M (lat == bw) for P={P}: {M_cross/1e6:.1f} MB")

# Simulate ring all-reduce on 4 GPUs with 4-element vectors
gpus = np.array([
    [1, 2, 3, 4],
    [10, 20, 30, 40],
    [100, 200, 300, 400],
    [1000, 2000, 3000, 4000],
], dtype=int)
expected = gpus.sum(axis=0)
buf = gpus.copy()

# Phase 1: reduce-scatter (P - 1 steps)
for s in range(P - 1):
    incoming = [None] * P
    for sender in range(P):
        chunk = (sender - s) % P
        incoming[(sender + 1) % P] = (chunk, buf[sender, chunk])
    for recv in range(P):
        chunk, val = incoming[recv]
        buf[recv, chunk] += val

print("After reduce-scatter:\n", buf)

# Phase 2: all-gather (P - 1 steps)
for s in range(P - 1):
    incoming = [None] * P
    for sender in range(P):
        chunk = (sender + 1 - s) % P
        incoming[(sender + 1) % P] = (chunk, buf[sender, chunk])
    for recv in range(P):
        chunk, val = incoming[recv]
        buf[recv, chunk] = val

print("All GPUs match expected sum:", all(np.array_equal(row, expected) for row in buf))
```

## Where this shows up in LLMs

Data-parallel LLM training runs all-reduce on model gradients after every backward pass, so ring bandwidth sets how fast synchronisation finishes. Tensor parallelism splits individual layers across GPUs and runs smaller all-reduce calls inside each forward and backward pass, where startup latency matters much more.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What are the two phases of ring all-reduce?",
      "options": [
        "Broadcast followed by reduce",
        "Reduce-scatter followed by all-gather",
        "All-gather followed by reduce-scatter",
        "Scatter followed by gather"
      ],
      "answer": 1,
      "explain": "Phase one sums chunks around the ring so each GPU ends with one completed slice (reduce-scatter). Phase two copies those completed slices to every GPU (all-gather)."
    },
    {
      "q": "In the worked example (P = 4, M = 160 MB), how many megabytes does each GPU send in ring all-reduce?",
      "options": ["160.0 MB", "480.0 MB", "240.0 MB", "960.0 MB"],
      "answer": 2,
      "explain": "Each GPU sends 6 chunks of 40 MB, which equals 240.0 MB (or 1.5 times M). The 960.0 MB figure is the total traffic through the root in the naive scheme."
    },
    {
      "q": "Why does ring all-reduce scale well in the bandwidth-bound regime as GPU count P grows?",
      "options": [
        "The per-GPU data factor 2(P - 1)/P stays below 2 instead of growing linearly with P",
        "It uses zero startup latency",
        "It skips sending data to half the GPUs",
        "It compresses gradients automatically"
      ],
      "answer": 0,
      "explain": "Because each GPU splits the tensor into P chunks and sends 2(P - 1) of them, total bytes per GPU approaches 2M from below. Naive root transfer grows as 2(P - 1)M."
    },
    {
      "q": "With P = 4, alpha = 20 us, and beta = 50 GB/s, what happens at M = 1 MB?",
      "options": [
        "Bandwidth takes 80% of the time",
        "Naive root is faster than ring",
        "Latency and bandwidth are equal",
        "Startup latency takes 80% of the ring time"
      ],
      "answer": 3,
      "explain": "At 1 MB, latency is 0.120 ms and bandwidth is only 0.030 ms, so 0.120 / 0.150 = 80.0%. Messages smaller than the 4.0 MB crossover are latency-bound."
    }
  ]
}
```
