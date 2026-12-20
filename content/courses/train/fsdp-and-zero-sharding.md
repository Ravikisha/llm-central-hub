---
title: "FSDP and ZeRO sharding"
summary: "ZeRO and FSDP remove duplicated training state across data-parallel GPUs by sharding optimiser states, gradients and parameters, trading extra collectives for far lower memory."
---

Standard distributed data parallelism (DDP) speeds up training by splitting each batch across GPUs, yet every GPU still stores a full copy of the model's parameters, gradients and optimiser states. For a 7-billion-parameter model in mixed precision, that duplicated state alone exceeds 80 GB before you store a single activation. ZeRO (Zero Redundancy Optimiser), from Rajbhandari et al. (2020), and PyTorch FSDP (Fully Sharded Data Parallel), described by Zhao et al. (2023), eliminate that waste by sharding the training state across the data-parallel group.

Drag left and right in the sketch below to change the number of GPUs $N_d$ from 1 to 64. Watch the stacked bars for DDP, ZeRO-1, ZeRO-2 and ZeRO-3 (full FSDP) on a 7B mixed-precision model, and see when each strategy drops below the 80 GB line.

```p5
// @title Per-GPU memory of a 7B model as GPUs scale
// @height 340
// @caption Drag left and right to change GPU count Nd (1 to 64).
function sketch(p, size) {
  var gpuChoices = [1, 2, 4, 8, 16, 32, 64];
  var idx = 3; // Nd = 8
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateIdx() {
    var f = p.constrain(p.map(p.mouseX, 60, p.width - 24, 0, gpuChoices.length - 1), 0, gpuChoices.length - 1);
    idx = Math.round(f);
  }
  p.mouseDragged = updateIdx;
  p.mousePressed = updateIdx;
  p.draw = function () {
    p.background(250, 250, 251);
    var Nd = gpuChoices[idx];
    var L = 60, R = p.width - 24, T = 44, B = p.height - 48;
    var yMax = 124;
    function Y(gb) { return B - (gb / yMax) * (B - T); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 120; g += 20) { p.line(L, Y(g), R, Y(g)); }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 120; g += 40) { p.text(g + " GB", L - 8, Y(g)); }
    // 80 GB reference line
    p.stroke(110, 118, 129);
    p.strokeWeight(1.5);
    for (var dx = L; dx < R; dx += 12) { p.line(dx, Y(80), Math.min(dx + 6, R), Y(80)); }
    p.noStroke();
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("80 GB GPU limit", R - 4, Y(80) - 4);
    var items = [
      { label: "DDP", par: 14, grd: 14, opt: 84 },
      { label: "ZeRO-1", par: 14, grd: 14, opt: 84 / Nd },
      { label: "ZeRO-2", par: 14, grd: 14 / Nd, opt: 84 / Nd },
      { label: "ZeRO-3", par: 14 / Nd, grd: 14 / Nd, opt: 84 / Nd }
    ];
    var slot = (R - L) / items.length;
    var bw = Math.min(72, slot * 0.56);
    for (var i = 0; i < items.length; i++) {
      var it = items[i];
      var cx = L + slot * (i + 0.5);
      var bx = cx - bw / 2;
      var y0 = B;
      var hOpt = (it.opt / yMax) * (B - T);
      var hGrd = (it.grd / yMax) * (B - T);
      var hPar = (it.par / yMax) * (B - T);
      p.fill(36, 70, 216);
      p.rect(bx, y0 - hOpt, bw, hOpt);
      y0 -= hOpt;
      p.fill(14, 140, 122);
      p.rect(bx, y0 - hGrd, bw, hGrd);
      y0 -= hGrd;
      p.fill(255, 79, 31);
      p.rect(bx, y0 - hPar, bw, hPar);
      y0 -= hPar;
      var tot = it.opt + it.grd + it.par;
      p.fill(20, 24, 31);
      p.textAlign(p.CENTER, p.BOTTOM);
      p.text(tot.toFixed(1) + " GB", cx, y0 - 4);
      p.textAlign(p.CENTER, p.TOP);
      p.text(it.label, cx, B + 8);
    }
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("GPUs Nd = " + Nd, L, 18);
    p.fill(255, 79, 31); p.rect(L + 115, 12, 12, 12);
    p.fill(20, 24, 31); p.text("params", L + 132, 18);
    p.fill(14, 140, 122); p.rect(L + 190, 12, 12, 12);
    p.fill(20, 24, 31); p.text("grads", L + 207, 18);
    p.fill(36, 70, 216); p.rect(L + 255, 12, 12, 12);
    p.fill(20, 24, 31); p.text("optimiser", L + 272, 18);
  };
}
```

## The idea

Mixed-precision Adam training keeps three kinds of state for every parameter: low-precision weights (2 bytes), low-precision gradients (2 bytes), and full-precision optimiser states made of master weights plus Adam's first and second moments (4 + 4 + 4 = 12 bytes). That totals 16 bytes per parameter, and optimiser states account for three quarters of the total.

ZeRO removes redundancy in three progressive stages across $N_d$ data-parallel GPUs:

- **ZeRO-1** shards only the optimiser states. Every GPU still holds full weights and full gradients, runs forward and backward locally, then updates only its $1/N_d$ slice of weights using a **reduce-scatter** of gradients followed by an **all-gather** of updated weights.
- **ZeRO-2** shards both optimiser states and gradients. As each layer finishes its backward pass, its gradients are reduce-scattered immediately so each GPU discards the gradient slices it does not own. This matches the FSDP `SHARD_GRAD_OP` strategy.
- **ZeRO-3 / FSDP (`FULL_SHARD`)** shards optimiser states, gradients and parameters alike. Before running a layer's forward or backward pass, the GPUs **all-gather** that layer's full weights into temporary memory, compute, and immediately free the non-local shards again.

Two collective primitives do all the work. **Reduce-scatter** sums gradients across all $N_d$ GPUs and leaves each GPU with only its $1/N_d$ slice. **All-gather** does the reverse: it broadcasts each GPU's $1/N_d$ slice so every GPU briefly holds the full tensor. Together, one reduce-scatter plus one all-gather transfers the exact same data volume as one standard **all-reduce**.

## The formulas

For a model with $\Psi$ parameters in mixed precision (2 bytes fp16 parameters, 2 bytes fp16 gradients, 12 bytes fp32 master weight and Adam moments) across $N_d$ GPUs, the persistent memory per GPU is:

$$
M_{\text{ZeRO-1}} = 2\Psi + 2\Psi + \frac{12\Psi}{N_d}, \qquad
M_{\text{ZeRO-2}} = 2\Psi + \frac{2\Psi + 12\Psi}{N_d}, \qquad
M_{\text{ZeRO-3}} = \frac{16\Psi}{N_d}
$$

Here $\Psi$ is the parameter count, $N_d$ is the number of data-parallel GPUs, and memory is in bytes. Standard DDP keeps all $16\Psi$ bytes on every GPU regardless of $N_d$.

For ring-based collectives transferring an fp16 buffer of size $B = 2\Psi$ bytes, one reduce-scatter or one all-gather moves $\frac{N_d - 1}{N_d} B$ bytes per GPU. Summing the collectives executed per training step gives:

$$
C_{\text{DDP}} = C_{\text{ZeRO-1}} = C_{\text{ZeRO-2}} = 2\frac{N_d - 1}{N_d}(2\Psi), \qquad
C_{\text{ZeRO-3}} = 3\frac{N_d - 1}{N_d}(2\Psi)
$$

ZeRO-1 and ZeRO-2 pay the **same** communication volume as DDP (one reduce-scatter plus one all-gather). ZeRO-3 / FSDP pays **$1.5\times$** the communication volume because it all-gathers each layer's parameters once in the forward pass, all-gathers them again in the backward pass (after freeing them during forward), and reduce-scatters the gradients in the backward pass.

## The worked example

Take a 7-billion-parameter model ($\Psi = 7 \times 10^9$) trained across $N_d = 8$ GPUs. Using decimal GB ($10^9$ bytes), one fp16 buffer is $B = 2 \times 7 \times 10^9 = 14.0\text{ GB}$, and the optimiser state is $12 \times 7 = 84.0\text{ GB}$.

| Strategy | Params (GB) | Grads (GB) | Optimiser (GB) | Total / GPU (GB) | Comm / GPU (GB) |
|---|---|---|---|---|---|
| DDP | 14.0 | 14.0 | 84.0 | 112.00 | 24.50 |
| ZeRO-1 | 14.0 | 14.0 | 10.5 | 38.50 | 24.50 |
| ZeRO-2 | 14.0 | 1.75 | 10.5 | 26.25 | 24.50 |
| ZeRO-3 / FSDP | 1.75 | 1.75 | 10.5 | 14.00 | 36.75 |

Check the communication volume at $N_d = 8$. The ring factor is $(8 - 1) / 8 = 0.875$.
- DDP, ZeRO-1 and ZeRO-2 each move $2 \times 0.875 \times 14.0 = 24.50\text{ GB}$ per GPU per step ($1.75\times$ one fp16 buffer).
- ZeRO-3 / FSDP moves $3 \times 0.875 \times 14.0 = 36.75\text{ GB}$ per GPU per step ($2.62\times$ one fp16 buffer), exactly $1.50\times$ DDP's traffic.

Note that this table counts persistent training state only. During a layer's computation, ZeRO-3 temporarily materialises that layer's weights alongside activations, which is why real runs overlap the next layer's all-gather with the current layer's matrix multiplications (prefetching).

## Code

This Python block reproduces every memory and communication number in the table.

```python
psi = 7_000_000_000
nd = 8
gb = 1e9

def report(name, par_b, grd_b, opt_b, comm_mult):
    factor = (nd - 1) / nd
    buf = 2 * psi / gb
    tot = (par_b + grd_b + opt_b) / gb
    comm = comm_mult * factor * buf
    print(
        f"{name:>7}: params={par_b/gb:5.2f}  grads={grd_b/gb:5.2f}  "
        f"opt={opt_b/gb:5.2f}  total={tot:6.2f} GB  comm={comm:5.2f} GB ({comm/buf:.2f}x buf)"
    )

report("DDP",    2 * psi,      2 * psi,      12 * psi,      2)
report("ZeRO-1", 2 * psi,      2 * psi,      12 * psi / nd, 2)
report("ZeRO-2", 2 * psi,      2 * psi / nd, 12 * psi / nd, 2)
report("ZeRO-3", 2 * psi / nd, 2 * psi / nd, 12 * psi / nd, 3)

print(f"ZeRO-3 / DDP comm ratio: {3 / 2:.2f}x")
```

## Where this shows up in LLMs

ZeRO and FSDP are standard backbones for training and fine-tuning multi-billion-parameter LLMs on GPU clusters. When a model already fits comfortably in memory with ZeRO-2, engineers often prefer it to avoid ZeRO-3's extra parameter all-gather traffic; when a model is too large or needs long contexts, ZeRO-3 / FSDP frees maximum memory and wraps blocks so communication overlaps with compute.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the 7B worked example on 8 GPUs, how much persistent training state does ZeRO-1 store per GPU?",
      "options": ["112.00 GB", "38.50 GB", "26.25 GB", "14.00 GB"],
      "answer": 1,
      "explain": "ZeRO-1 shards only the 84 GB optimiser state across 8 GPUs (10.5 GB each) while keeping full 14 GB fp16 weights and 14 GB fp16 gradients: 14 + 14 + 10.5 = 38.50 GB."
    },
    {
      "q": "Why does ZeRO-3 / FSDP transfer 1.5x more communication bytes per step than DDP, ZeRO-1 and ZeRO-2?",
      "options": [
        "It sends all optimiser states across the network on every token",
        "It multiplies every gradient by 1.5 before averaging",
        "It disables ring communication and uses point-to-point copies",
        "It all-gathers sharded parameters in both forward and backward passes in addition to reduce-scattering gradients"
      ],
      "answer": 3,
      "explain": "DDP, ZeRO-1 and ZeRO-2 move 2 buffers per step (reduce-scatter + all-gather). ZeRO-3 frees weights after forward, so it runs two all-gathers and one reduce-scatter: 3 buffers per step, a 1.5x ratio."
    },
    {
      "q": "Which collective sums gradients from every GPU and leaves each GPU with only its own 1/Nd shard?",
      "options": ["Reduce-scatter", "All-gather", "Broadcast", "All-reduce"],
      "answer": 0,
      "explain": "Reduce-scatter reduces across all GPUs and partitions the result so each GPU receives one shard. All-gather collects shards to reconstruct a full tensor, and all-reduce gives the full sum to every GPU."
    },
    {
      "q": "When might a team choose ZeRO-2 (or SHARD_GRAD_OP) over ZeRO-3 (FULL_SHARD)?",
      "options": [
        "When they need to shard parameters across more GPUs",
        "When the model fits in memory under ZeRO-2 and they want to avoid ZeRO-3's extra parameter all-gathers",
        "When they have only 1 GPU",
        "When they want zero communication across nodes"
      ],
      "answer": 1,
      "explain": "ZeRO-2 already shards the largest memory items (optimiser states and gradients) while keeping DDP's communication volume, so it is often faster whenever parameters fit comfortably on each GPU."
    }
  ]
}
```
