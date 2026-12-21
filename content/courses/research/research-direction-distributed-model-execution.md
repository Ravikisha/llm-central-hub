---
title: "Research direction: distributed model execution"
summary: "Distributed execution splits models across devices with tensor and pipeline parallelism, bounded by collective communication and pipeline bubbles."
---

Once a language model's weights, activations, and KV cache outgrow a single GPU, execution must span multiple devices. Splitting the work introduces two immediate bottlenecks: synchronizing intermediate tensors across interconnects and keeping devices busy while waiting for neighbors. **Distributed model execution** studies how to partition layers, activations, and batches so compute stays saturated across fast and slow links alike.

Drag left and right across the timeline below to vary the number of micro-batches $m$ from $1$ to $16$ across $p = 4$ pipeline stages. Cobalt blocks show active stage compute; light grey blocks with orange edges mark idle **pipeline bubbles** during fill and drain. Watch efficiency climb as $m$ increases.

```p5
// @title Pipeline bubble fraction and stage timeline
// @height 340
// @caption Drag left and right to adjust micro-batches m (1 to 16) for 4 pipeline stages. Watch idle bubbles shrink.
function sketch(p, size) {
  var stages = 4;
  var m = 8;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width) {
      m = Math.round(p.constrain(p.map(p.mouseX, 40, p.width - 30, 1, 16), 1, 16));
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var left = 76, right = p.width - 24, top = 56, bottom = p.height - 54;
    var totalSlots = m + stages - 1;
    var slotW = (right - left) / totalSlots;
    var rowH = (bottom - top) / stages;
    var r, t;
    for (r = 0; r < stages; r++) {
      var ry = top + r * rowH + 4;
      var rh = rowH - 8;
      for (t = 0; t < totalSlots; t++) {
        var rx = left + t * slotW + 1;
        var rw = Math.max(2, slotW - 2);
        var active = t >= r && t < r + m;
        if (active) {
          p.noStroke();
          p.fill(36, 70, 216);
          p.rect(rx, ry, rw, rh, 2);
          if (rw > 22) {
            p.fill(250, 250, 251);
            p.textSize(13);
            p.textAlign(p.CENTER, p.CENTER);
            p.text(t - r + 1, rx + rw / 2, ry + rh / 2);
          }
        } else {
          p.fill(20, 24, 31, 30);
          p.stroke(255, 79, 31);
          p.strokeWeight(1);
          p.rect(rx, ry, rw, rh, 2);
        }
      }
      p.noStroke();
      p.fill(20, 24, 31);
      p.textSize(13);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text("Stage " + r, left - 10, ry + rh / 2);
    }
    var bubble = (stages - 1) / totalSlots;
    var eff = 1 - bubble;
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("m = " + m + " micro-batches   slots = " + totalSlots, left, 16);
    p.fill(255, 79, 31);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("bubble = " + (bubble * 100).toFixed(1) + "%   efficiency = " + (eff * 100).toFixed(1) + "%", right, 16);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    p.text("Time steps (cobalt = active compute, outlined grey = idle bubble)", (left + right) / 2, bottom + 22);
  };
}
```

## Existing work and established algorithms

This section separates **published results** from **proposed ideas** and **unverified hypotheses**.

**Published results.** Shoeybi et al., "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism" (2019), established intra-layer **tensor parallelism (TP)** for transformers by splitting attention heads and feed-forward matrices across GPUs and synchronizing with all-reduce collectives twice per layer. Huang et al., "GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism" (2019), formalized **pipeline parallelism (PP)**, placing contiguous layer groups on separate devices and splitting batches into micro-batches to shrink fill-and-drain idle bubbles. Rajbhandari et al., "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models" (2020), showed how sharding optimizer states, gradients, and parameters eliminates redundant memory replicas across data-parallel ranks.

Three axes dominate modern placement:

- **Tensor parallelism** keeps per-step latency low on a single request, yet demands high-bandwidth, low-latency interconnects for frequent all-reduces.
- **Pipeline parallelism** sends only boundary activations between stages, tolerating slower links at the cost of fill-and-drain bubbles unless many micro-batches stay in flight.
- **Data and sharded parallelism** replicate or shard state across groups to scale total throughput.

## Open problems and hypotheses

Real clusters mix fast intra-node interconnects with slower inter-node network links, turning static placement rules into suboptimal defaults when batch sizes or context lengths fluctuate.

- **Proposed idea (unverified hypothesis):** Switching dynamically between high-TP and high-PP execution plans based on live batch size and link congestion could improve both low-batch latency and high-batch throughput without redeploying separate model replicas.
- **Proposed idea (unverified hypothesis):** Splitting heterogeneous layers across mixed accelerator tiers using measured stage compute times rather than equal layer counts could cut pipeline bubbles on uneven hardware.
- **Open problem:** Fault tolerance during long-running or geo-distributed execution remains brittle. Losing one rank in a tight TP group stalls every layer, while recovering state over slow links carries steep restart penalties.

## The formula

For a synchronous fill-and-drain pipeline with $p$ equal stages and $m$ micro-batches, each stage stays busy for $m$ slots out of $m + p - 1$ total slots. The idle **bubble fraction** is:

$$
f_{\text{bubble}} = \frac{p - 1}{m + p - 1}
$$

To compare communication costs across a link with bandwidth $W$ (bytes per second) and per-hop latency $\alpha$ (seconds), a bandwidth-optimal ring all-reduce of a tensor of $B$ bytes across $p$ devices versus a single point-to-point stage handoff take:

$$
t_{\text{allreduce}} = 2(p - 1)\alpha + 2\frac{p - 1}{p}\frac{B}{W}, \qquad t_{\text{p2p}} = \alpha + \frac{B}{W}
$$

Here $p$ is the device count, $m$ is the number of micro-batches, $B$ is the activation tensor size in bytes, $W$ is effective link bandwidth, and $\alpha$ is per-hop latency.

## The worked example

The numbers below are illustrative for a 32-layer transformer with hidden dimension $d = 4{,}096$, 16-bit activations ($2$ bytes), and $p = 4$ GPUs. One chunk of $1{,}024$ tokens produces an activation tensor of $1{,}024 \times 4{,}096 \times 2 = 8{,}388{,}608$ bytes ($8.389$ MB decimal, or $8.00$ MiB). Assume total single-GPU compute for that chunk is $32.0$ ms, dividing ideally to $8.00$ ms per GPU under both TP and PP. Compare two links:

- **Intra-node link (illustrative):** $W = 400$ GB/s, $\alpha = 2\,\mu\text{s}$.
- **Inter-node link (illustrative):** $W = 25$ GB/s, $\alpha = 10\,\mu\text{s}$.

Under TP (2 all-reduces per layer, 64 total), one micro-batch runs in $8.00 + 2.781 = 10.781$ ms intra-node (25.8% communication), yet balloons to $8.00 + 36.052 = 44.052$ ms inter-node (81.8% communication). Under PP with $m = 8$ micro-batches (8,192 tokens total), the bubble fraction is $3 / 11 = 27.3\%$ (72.7% efficiency), while a 3-hop handoff takes just $0.069$ ms intra-node and $1.037$ ms inter-node. Because each hop is shorter than the $8.00$ ms stage compute, only the first micro-batch's 3 hops add to total critical-path wall time:

| Link (8 micro-batches, 8,192 tokens) | TP total | PP total | TP / PP ratio |
|---|---|---|---|
| Intra-node (400 GB/s, 2 us) | 86.25 ms | 88.07 ms | 0.98x |
| Inter-node (25 GB/s, 10 us) | 352.42 ms | 89.04 ms | 3.96x |

On the fast intra-node link, TP edges out PP slightly ($86.25$ ms versus $88.07$ ms). Crossing the slower inter-node link flips the outcome decisively: TP becomes nearly $4\times$ slower than PP ($352.42$ ms versus $89.04$ ms).

## Code

This script reproduces the tensor sizes, communication overheads, bubble fractions, and 8-micro-batch comparison.

```python
n_layers, d_model, elem_bytes, p = 32, 4096, 2, 4
tokens_per_step, single_gpu_compute_ms = 1024, 32.0
act_bytes = tokens_per_step * d_model * elem_bytes
print(f"Activation tensor: {act_bytes / 1e6:.3f} MB ({act_bytes / (1024**2):.2f} MiB)")

def ring_allreduce_ms(B, devices, bw_gbps, alpha_us):
    return (2 * (devices - 1) * (alpha_us * 1e-6) + 2 * ((devices - 1) / devices) * (B / (bw_gbps * 1e9))) * 1e3

def p2p_ms(B, bw_gbps, alpha_us):
    return ((alpha_us * 1e-6) + B / (bw_gbps * 1e9)) * 1e3

links = [("Intra-node (400 GB/s, 2 us)", 400.0, 2.0), ("Inter-node (25 GB/s, 10 us)", 25.0, 10.0)]
tp_compute_ms = single_gpu_compute_ms / p
n_ar = 2 * n_layers

print("Tensor parallelism (p=4, 64 all-reduces):")
for name, bw, alpha in links:
    one_ar = ring_allreduce_ms(act_bytes, p, bw, alpha)
    tot_comm = n_ar * one_ar
    tot = tp_compute_ms + tot_comm
    print(f"  {name}: 1 AR={one_ar:.4f} ms, 64 AR={tot_comm:.3f} ms, total={tot:.3f} ms, comm={tot_comm/tot*100:.1f}%")

print("Pipeline bubble fractions (p=4):")
for m in [1, 4, 8, 16]:
    bubble = (p - 1) / (m + p - 1)
    print(f"  m={m:2d}: bubble={bubble*100:5.1f}%, efficiency={(1 - bubble)*100:5.1f}%")

m = 8
print(f"Full batch m={m} (8,192 tokens) on p={p} GPUs:")
for name, bw, alpha in links:
    tp_tot = m * (tp_compute_ms + n_ar * ring_allreduce_ms(act_bytes, p, bw, alpha))
    pp_hops = (p - 1) * p2p_ms(act_bytes, bw, alpha)
    pp_tot = (m + p - 1) * tp_compute_ms + pp_hops
    print(f"  {name}: 3 hops={pp_hops:.3f} ms, TP={tp_tot:.2f} ms, PP={pp_tot:.2f} ms, ratio={tp_tot/pp_tot:.2f}x")
```

## Implementation, benchmarks, and reproducibility

Report **device count**, **link bandwidth and topology**, **model hidden dimension**, and **micro-batch size** whenever comparing parallel strategies. Separate **compute time**, **exposed communication time**, and **pipeline bubble time** with profiler traces rather than quoting aggregate throughput alone. Evaluate both single-request decode latency and full-batch prefill throughput, because optimal TP and PP splits rarely agree across phases.

## Where this shows up in LLMs

Frontier model clusters combine tensor parallelism inside high-bandwidth GPU nodes with pipeline and data parallelism across slower inter-node links. Inference serving inherits the same split: low-latency decode leans heavily on intra-node TP, while multi-node deployments keep cross-node traffic minimal by preferring PP or replicating smaller pools.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does tensor parallelism degrade much faster than pipeline parallelism over a slow inter-node link?",
      "options": [
        "Pipeline parallelism never transfers any data between GPUs",
        "Tensor parallelism cannot run on more than two GPUs",
        "Tensor parallelism executes frequent all-reduce collectives inside every layer, while pipeline parallelism sends only boundary activations between stages",
        "All-reduce always uses zero bytes regardless of hidden size"
      ],
      "answer": 2,
      "explain": "In the 32-layer model, TP triggers 64 ring all-reduces per micro-batch. PP transfers activations only across stage boundaries, cutting exposed communication dramatically on slower links."
    },
    {
      "q": "In a 4-stage pipeline, what is the idle bubble fraction with m = 4 micro-batches versus m = 16 micro-batches?",
      "options": [
        "42.9% for m = 4 and 15.8% for m = 16",
        "25.0% for m = 4 and 75.0% for m = 16",
        "15.8% for m = 4 and 42.9% for m = 16",
        "50.0% for both values of m"
      ],
      "answer": 0,
      "explain": "Using (p - 1) / (m + p - 1) with p = 4 gives 3 / 7 = 42.9% at m = 4 and 3 / 19 = 15.8% at m = 16. More micro-batches amortize the fixed fill-and-drain overhead."
    },
    {
      "q": "In the worked example on the 25 GB/s inter-node link (8 micro-batches), roughly how did TP and PP compare?",
      "options": [
        "TP was nearly 4x faster than PP",
        "They tied at exactly 88.07 ms",
        "PP failed to finish because hops exceeded 8.00 ms",
        "PP finished in 89.04 ms while TP took 352.42 ms (3.96x slower)"
      ],
      "answer": 3,
      "explain": "Sixty-four all-reduces added 36.052 ms per micro-batch to TP, driving total time to 352.42 ms. PP's three hops totaled only 1.037 ms, keeping total wall time at 89.04 ms."
    },
    {
      "q": "Which real-world cluster layout reflects the intra-node versus inter-node trade-off directly?",
      "options": [
        "Running tensor parallelism across continents and pipeline parallelism inside one GPU",
        "Placing tensor parallelism inside fast intra-node links and pipeline or data parallelism across slower inter-node links",
        "Eliminating all interconnects during multi-node execution",
        "Setting micro-batches m = 1 when maximizing pipeline efficiency"
      ],
      "answer": 1,
      "explain": "Matching frequent all-reduces to the highest-bandwidth local fabric while sending sparse stage boundaries across slower network links minimizes exposed communication."
    }
  ]
}
```
