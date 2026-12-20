---
title: "Operator fusion and graph optimisation"
summary: "Fusing operators eliminates round-trips to main memory, raising arithmetic intensity and speeding up memory-bound layers without changing model math."
---

Modern accelerators perform arithmetic much faster than they fetch tensors from main memory. When a model runs a chain of simple operations as separate kernels, each kernel reads its input from memory, computes a tiny amount of math, and writes the entire result back out. Operator fusion merges those steps into one kernel so intermediate values stay inside fast registers or on-chip memory.

Drag left and right across the sketch below to change how many consecutive elementwise operations are fused into a single kernel. Watch the orange point on the illustrative roofline curve move rightward as bytes per operation fall, lifting achieved throughput even though the hardware peak never changes.

```p5
// @title Effect of fusion on a roofline curve
// @height 340
// @caption Drag left and right to fuse 1 to 6 elementwise ops and watch throughput rise.
function sketch(p, size) {
  var ops = 3;
  var peak = 100;
  var bw = 1.0;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      ops = Math.round(p.constrain(p.map(p.mouseX, 40, p.width - 40, 1, 6), 1, 6));
    }
  };
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      ops = Math.round(p.constrain(p.map(p.mouseX, 40, p.width - 40, 1, 6), 1, 6));
    }
  };
  function aiUnfused() { return 0.25; }
  function aiFused(k) { return 0.25 * k; }
  function perf(ai) { return Math.min(peak, ai * bw * 1000 / 1000); }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 62, R = p.width - 28, T = 36, B = p.height - 54;
    var maxX = 2.0;
    var maxY = 2.2;
    function X(ai) { return L + (ai / maxX) * (R - L); }
    function Y(tp) { return B - (tp / maxY) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var gy = 0; gy <= 2.0; gy += 0.5) {
      p.line(L, Y(gy), R, Y(gy));
    }
    for (var gx = 0; gx <= maxX; gx += 0.5) {
      p.line(X(gx), T, X(gx), B);
    }

    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (gy = 0; gy <= 2.0; gy += 0.5) {
      p.text(gy.toFixed(1), L - 8, Y(gy));
    }
    p.textAlign(p.CENTER, p.TOP);
    for (gx = 0; gx <= maxX; gx += 0.5) {
      p.text(gx.toFixed(1), X(gx), B + 8);
    }
    p.text("Arithmetic intensity (FLOP per byte)", (L + R) / 2, B + 28);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("Achieved TFLOP/s (memory-bound zoom, 1,000 GB/s)", L, T - 10);

    // Roofline slope (memory ceiling at 1,000 GB/s = 1 TFLOP/s per FLOP/byte)
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.line(X(0), Y(0), X(maxX), Y(maxX));

    // Unfused reference point
    var ux = X(aiUnfused()), uy = Y(perf(aiUnfused()));
    p.noStroke();
    p.fill(110, 118, 129);
    p.circle(ux, uy, 10);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Unfused (0.25 FLOP/B)", ux + 8, uy + 6);

    // Fused point
    var fai = aiFused(ops);
    var ftp = perf(fai);
    var fx = X(fai), fy = Y(ftp);
    p.stroke(14, 140, 122);
    p.strokeWeight(1.5);
    p.line(ux, uy, fx, uy);
    p.line(fx, uy, fx, fy);

    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(fx, fy, 13);
    p.fill(20, 24, 31);
    p.textAlign(fai > 1.3 ? p.RIGHT : p.LEFT, p.BOTTOM);
    var offX = fai > 1.3 ? -10 : 10;
    p.text("Fused " + ops + " ops: " + fai.toFixed(2) + " FLOP/B, " + ftp.toFixed(2) + " TFLOP/s", fx + offX, fy - 8);

    // Bottom selector bar hint
    p.fill(14, 140, 122);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Speedup vs unfused: " + ops + ".0x (fewer memory round-trips)", L + 12, T + 10);
  };
}
```

## Memory-bound vs compute-bound

Every operator balances two resources: arithmetic units and memory bandwidth. A large matrix multiplication performs many operations per byte loaded, so it is usually **compute-bound**. Elementwise steps such as bias addition, ReLU, and scaling touch each element once, so they are **memory-bound**: the chip spends almost all its time waiting for data from global memory.

Compilers classify two main fusion patterns:

- **Vertical fusion** merges a producer-consumer chain such as `add_bias -> relu -> scale`. One kernel reads the input once, runs all three operations in registers, and writes only the final output.
- **Horizontal fusion** merges independent operations that share an input, such as the query, key, and value projections sharing the same hidden state tensor. Reading the shared input once cuts duplicate memory traffic.

Beyond fusion, graph optimisers apply **layout transformations** (reordering tensor axes so neighbouring elements stay contiguous in memory) and **algebraic rewrites** (for instance, folding a constant scale factor directly into a weight matrix before inference).

## The roofline formulas

**Arithmetic intensity** $I$ measures how many floating-point operations run for each byte moved between main memory and the compute units:

$$
I = \frac{F}{B}
$$

Here $F$ is total floating-point operations and $B$ is total bytes read from and written to main memory.

The **roofline model** caps achievable throughput $P$ by the slower of the chip's peak compute rate and its memory bandwidth:

$$
P = \min(P_{\text{peak}}, \; I \cdot \beta)
$$

Here $P_{\text{peak}}$ is peak compute throughput (in FLOP/s) and $\beta$ is memory bandwidth (in bytes/s). The crossover where both ceilings meet is the **ridge point**:

$$
I^* = \frac{P_{\text{peak}}}{\beta}
$$

Any kernel with $I < I^*$ is memory-bound. Raising $I$ through fusion moves throughput linearly up the ramp.

## The worked example

Use an illustrative accelerator with $P_{\text{peak}} = 100$ TFLOP/s and $\beta = 1{,}000$ GB/s (1 TB/s). Its ridge point is $I^* = 100 / 1 = 100$ FLOP/byte.

Now run the three-step chain `A = X + bias`, `B = relu(A)`, `Y = B * alpha` on an fp16 (2 bytes per element) tensor `X` of shape `(4096, 4096)` and a 1D `bias` of length `4096`. Each tensor holds $N = 16{,}777{,}216$ elements, or $33{,}554{,}432$ bytes (33.554 MB decimal). The bias vector takes $8{,}192$ bytes. Treating each step as 1 FLOP per element gives $F = 3N = 50{,}331{,}648$ FLOPs.

| Mode | Global memory traffic | Bytes $B$ (MB) | Arithmetic intensity $I$ | Memory time (ms) |
|---|---|---|---|---|
| Unfused (3 kernels) | Read `X`, `bias`, write `A`; read `A`, write `B`; read `B`, write `Y` | 201.335 | 0.25 FLOP/byte | 0.201 |
| Fused (1 kernel) | Read `X`, `bias`, write `Y` | 67.117 | 0.75 FLOP/byte | 0.067 |

Because `0.25` and `0.75` are both far below the ridge point of `100`, the chain is strictly memory-bound. Fusing it removes four full-tensor passes (`A` write, `A` read, `B` write, `B` read), tripling arithmetic intensity from `0.25` to `0.75` FLOP/byte, raising roofline throughput from `0.25` to `0.75` TFLOP/s, and cutting memory time from `0.201` ms to `0.067` ms (a 3.0x speedup).

For comparison, check horizontal fusion of three Q, K, and V projections where `X` and each weight matrix have shape `(1024, 1024)` in fp16. Running three separate matmuls moves `18,874,368` bytes; fusing them so `X` is read once moves `14,680,064` bytes, saving `4,194,304` bytes (22.2%). Arithmetic intensity rises from `341.3` to `438.9` FLOP/byte. Because both values already exceed the illustrative ridge point of `100`, the savings help bandwidth pressure less than vertical fusion on elementwise chains.

## Code

This script verifies the roofline ridge point, the vertical fusion chain, and the horizontal Q/K/V projection example.

```python
P_peak = 100e12      # illustrative 100 TFLOP/s
beta = 1000e9        # illustrative 1,000 GB/s
ridge = P_peak / beta

shape = (4096, 4096)
N = shape[0] * shape[1]
elem_bytes = 2       # fp16
tensor_bytes = N * elem_bytes
bias_bytes = shape[1] * elem_bytes
flops_chain = 3 * N

bytes_unfused = 6 * tensor_bytes + bias_bytes
ai_unfused = flops_chain / bytes_unfused
time_unfused_ms = (bytes_unfused / beta) * 1e3

bytes_fused = 2 * tensor_bytes + bias_bytes
ai_fused = flops_chain / bytes_fused
time_fused_ms = (bytes_fused / beta) * 1e3

print("ridge point (FLOP/byte):", round(ridge, 1))
print("tensor bytes:", tensor_bytes, "MB:", round(tensor_bytes / 1e6, 3))
print("unfused MB:", round(bytes_unfused / 1e6, 3), "AI:", round(ai_unfused, 3), "ms:", round(time_unfused_ms, 3))
print("fused MB:", round(bytes_fused / 1e6, 3), "AI:", round(ai_fused, 3), "ms:", round(time_fused_ms, 3))
print("AI ratio:", round(ai_fused / ai_unfused, 3))
print("speedup:", round(bytes_unfused / bytes_fused, 3))

M = K = D = 1024
x_b = M * K * elem_bytes
w_b = K * D * elem_bytes
o_b = M * D * elem_bytes
qkv_unfused = 3 * (x_b + w_b + o_b)
qkv_fused = x_b + 3 * w_b + 3 * o_b
qkv_flops = 3 * (2 * M * K * D)
print("qkv unfused bytes:", qkv_unfused, "fused bytes:", qkv_fused)
print("qkv saved bytes:", qkv_unfused - qkv_fused, "pct:", round((qkv_unfused - qkv_fused) / qkv_unfused * 100, 1))
print("qkv unfused AI:", round(qkv_flops / qkv_unfused, 1), "fused AI:", round(qkv_flops / qkv_fused, 1))
```

## Where this shows up in LLMs

Transformer blocks alternate compute-heavy matrix multiplications with memory-bound glue operations such as layer normalisation, residual additions, rotary embeddings, and activations. Compilers and fused kernels (including fused attention kernels that keep score matrices in fast on-chip memory rather than writing them out) eliminate massive intermediate traffic. Inference engines also horizontally fuse Q, K, and V projections into one wider matrix multiplication to read activations once and launch fewer kernels.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does vertical fusion speed up an elementwise chain like add-bias, ReLU, and scale?",
      "options": [
        "It eliminates intermediate writes and reads to main memory",
        "It reduces the number of FLOPs executed inside each element",
        "It increases the hardware peak FLOP/s ceiling",
        "It converts matrix multiplications into scalar additions"
      ],
      "answer": 0,
      "explain": "The fused kernel still runs the same 3 FLOPs per element, but intermediate tensors stay in registers instead of making extra round-trips through global memory."
    },
    {
      "q": "On the illustrative GPU (100 TFLOP/s, 1,000 GB/s), what is the roofline speedup from fusing the 3-op chain in the worked example?",
      "options": [
        "1.5x",
        "3.0x",
        "6.0x",
        "100.0x"
      ],
      "answer": 1,
      "explain": "Total memory traffic drops from 201.335 MB to 67.117 MB, so memory-bound time drops from 0.201 ms to 0.067 ms, a 3.0x speedup."
    },
    {
      "q": "What does an arithmetic intensity below the ridge point tell you about a kernel?",
      "options": [
        "It has no floating-point operations",
        "It cannot be fused with any neighbour",
        "It is memory-bound and limited by memory bandwidth",
        "It is compute-bound and already near peak FLOP/s"
      ],
      "answer": 2,
      "explain": "Below the ridge point I*, the bandwidth ceiling I * beta sits below P_peak, so improving memory traffic rather than peak compute raises throughput."
    },
    {
      "q": "In the Q, K, V horizontal fusion example, why is the impact smaller than fusing the elementwise chain on the same illustrative GPU?",
      "options": [
        "Horizontal fusion cannot share the input tensor X",
        "Weights cannot be stored in fp16",
        "Saving 22.2% of bytes increases total FLOPs",
        "Both unfused and fused arithmetic intensities already exceed the 100 FLOP/byte ridge point"
      ],
      "answer": 3,
      "explain": "Reading X once saves 4,194,304 bytes (22.2%), yet even the unfused projections run at 341.3 FLOP/byte, well above the 100 FLOP/byte ridge point."
    }
  ]
}
```
