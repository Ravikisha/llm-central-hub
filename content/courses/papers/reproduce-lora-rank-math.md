---
title: "Reproduce LoRA rank arithmetic"
summary: "Verify LoRA's low-rank parameter counts for a 512x512 layer at rank 8, find the break-even rank, and check matrix rank and merging in NumPy."
---

Before wiring LoRA into a real transformer, verify the arithmetic on one linear layer. It takes twenty lines of NumPy to confirm the parameter savings, the exact break-even rank where LoRA stops saving memory, the actual rank of $\Delta W$, and the equivalence of merged and unmerged inference.

Drag left and right in the sketch below to sweep the rank $r$ from $1$ to $320$ for a $512 \times 512$ weight matrix. The blue bar shows LoRA's trainable parameters ($2 \cdot 512 \cdot r$) and the grey bar shows the full matrix ($262{,}144$). Watch where the two bars match at $r = 256$.

```p5
// @title LoRA parameters vs full 512 x 512 matrix
// @height 340
// @caption Drag left and right to change rank r. At r = 256, LoRA uses the same parameter count as the full matrix.
function sketch(p, size) {
  var r = 8;
  var d = 512;
  var full = d * d;
  var maxVal = 2 * d * 320;
  var PL = 64, PR = 28, PT = 36, PB = 52;
  function inside() { return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height; }
  function setRank(mx) {
    var raw = p.map(mx, PL, p.width - PR, 1, 320);
    r = Math.round(p.constrain(raw, 1, 320));
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { if (inside()) setRank(p.mouseX); };
  p.mouseDragged = function () { if (inside()) setRank(p.mouseX); };
  p.keyPressed = function () {
    if (!inside()) return;
    if (p.keyCode === p.LEFT_ARROW) { r = Math.max(1, r - 1); return false; }
    if (p.keyCode === p.RIGHT_ARROW) { r = Math.min(320, r + 1); return false; }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var W = p.width - PL - PR;
    var H = p.height - PT - PB;
    var lora = 2 * d * r;
    var pct = (lora / full) * 100;
    function barW(val) { return (val / maxVal) * W; }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    var beX = PL + barW(full);
    p.line(beX, PT, beX, PT + H - 10);

    // Full matrix bar
    p.noStroke();
    p.fill(110, 118, 129);
    p.rect(PL, PT + 34, barW(full), 46);
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("Full W_0 (512 x 512): 262,144 params (100%)", PL, PT + 28);

    // LoRA bar
    var isOver = lora > full;
    if (isOver) {
      p.fill(255, 79, 31);
    } else {
      p.fill(36, 70, 216);
    }
    p.rect(PL, PT + 126, Math.max(3, barW(lora)), 46);
    p.fill(20, 24, 31);
    p.text("LoRA A + B at r = " + r + ": " + lora.toLocaleString() + " params (" + pct.toFixed(2) + "%)", PL, PT + 120);

    // Break-even marker
    p.fill(14, 140, 122);
    p.textAlign(p.CENTER, p.TOP);
    p.text("break-even: r = 256", beX, PT + H - 4);

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    var savings = full - lora;
    var msg = savings >= 0
      ? "Saves " + savings.toLocaleString() + " trainable params (" + (full / lora).toFixed(1) + "x smaller)"
      : "Exceeds full matrix by " + (-savings).toLocaleString() + " params";
    p.text(msg, PL, PT + 194);
    p.fill(110, 118, 129);
    p.text("Drag horizontally or press left/right arrows to sweep rank r", PL, p.height - 20);
  };
}
```

## The rank and parameter equations

For a linear layer with weight matrix $W_0 \in \mathbb{R}^{d \times k}$, LoRA learns $B \in \mathbb{R}^{d \times r}$ and $A \in \mathbb{R}^{r \times k}$ to form the scaled update

$$
\Delta W = \frac{\alpha}{r}\, B A, \qquad h = W_0 x + \Delta W x
$$

Here $d$ is the output width, $k$ is the input width, $r$ is the rank bottleneck, and $\alpha$ is the constant scale factor. The trainable parameter counts are:

- Full fine-tuning: $d \cdot k$.
- LoRA: $r \cdot k + d \cdot r = r (d + k)$.
- Fraction of full: $\frac{r (d + k)}{d k}$.

Setting LoRA equal to full gives the break-even rank $r^* = \frac{d k}{d + k}$. For a square $d \times d$ matrix, $r^* = d / 2$. Any rank larger than $d / 2$ actually uses *more* parameters than updating $W_0$ directly.

## The worked example

Plug in $d = 512$, $k = 512$ and $r = 8$:

- **Full matrix $W_0$:** $512 \times 512 = 262{,}144$ parameters. In float32 (4 bytes each), that is $1{,}048{,}576$ bytes (1.0 MiB).
- **LoRA matrix $A$ ($8 \times 512$):** $4{,}096$ parameters.
- **LoRA matrix $B$ ($512 \times 8$):** $4{,}096$ parameters.
- **Total LoRA trainable parameters:** $4{,}096 + 4{,}096 = 8{,}192$ parameters. In float32, that is $32{,}768$ bytes (32 KiB).
- **Fraction of full:** $8{,}192 / 262{,}144 = 1 / 32 = 0.03125$, or **3.125%**.
- **Parameters saved:** $262{,}144 - 8{,}192 = 253{,}952$, a **96.875%** reduction (**32x** fewer trainable parameters).

Now sweep $r$ across common values for the same $512 \times 512$ layer:

| Rank $r$ | LoRA params $2 \cdot 512 \cdot r$ | Fraction of 262,144 | Reduction factor |
|---|---|---|---|
| 1 | 1,024 | 0.391% | 256x |
| 2 | 2,048 | 0.781% | 128x |
| 4 | 4,096 | 1.562% | 64x |
| 8 | 8,192 | 3.125% | 32x |
| 16 | 16,384 | 6.250% | 16x |
| 32 | 32,768 | 12.500% | 8x |
| 256 | 262,144 | 100.000% | 1x (break-even) |

Check the multiply-add count for one input vector $x \in \mathbb{R}^{512}$ at $r = 8$. Unmerged, computing $A x$ takes $8 \times 512 = 4{,}096$ multiplications and $B (A x)$ takes $512 \times 8 = 4{,}096$ more, for $8{,}192$ extra multiplications on top of $W_0 x$ ($262{,}144$). After merging $W = W_0 + \frac{\alpha}{r} B A$, inference runs only $W x$: **zero** extra multiplications.

## Try it in Python

This NumPy script checks the parameter table, memory in bytes, zero initialization, exact matrix rank of $\Delta W$, and merged versus unmerged outputs.

```python
import numpy as np

d, k = 512, 512
full = d * k
print("full 512x512 params:", full, "bytes (float32):", full * 4)

for r in [1, 2, 4, 8, 16, 32, 256]:
    lora = r * k + d * r
    print(f"r={r:>3d}: lora={lora:>7d}, pct={100 * lora / full:>7.3f}%, ratio={full / lora:>5.1f}x")

# Exact checks at r = 8
rng = np.random.default_rng(0)
r = 8
alpha = 16.0
scale = alpha / r

W0 = rng.standard_normal((d, k)).astype(np.float32)
A = rng.standard_normal((r, k)).astype(np.float32)
B_init = np.zeros((d, r), dtype=np.float32)
x = rng.standard_normal(k).astype(np.float32)

# 1. Zero initialization check
h0_unmerged = W0 @ x + scale * (B_init @ (A @ x))
print("zero-init matches W0 @ x:", np.allclose(h0_unmerged, W0 @ x))

# 2. Rank check after training updates both B and A
B = rng.standard_normal((d, r)).astype(np.float32)
delta = scale * (B @ A)
print("delta shape:", delta.shape, "matrix rank:", int(np.linalg.matrix_rank(delta)))

# 3. Merged vs unmerged equivalence check
unmerged = W0 @ x + scale * (B @ (A @ x))
merged = (W0 + delta) @ x
print("merged matches unmerged:", np.allclose(unmerged, merged, atol=1e-3))
print("float32 bytes saved (r=8):", (full - (r * k + d * r)) * 4)
```

## Checklist for a full reproduction

When applying LoRA across a real transformer model, run through these checks:

- [ ] **Freeze base weights:** verify `requires_grad` (or your framework's equivalent) is disabled on every $W_0$ so optimizer memory is never allocated for them.
- [ ] **Parameter count assertion:** print trainable parameters divided by total parameters and confirm it matches your hand calculation summed over every adapted projection ($W_Q, W_K, W_V, W_O$ or FFN matrices).
- [ ] **Initial output match:** before step 1, verify the LoRA-wrapped model produces the exact same logits as the untouched base model (because $B = 0$).
- [ ] **Scaling factor check:** confirm whether your code applies $\alpha / r$ and keep a record of both $\alpha$ and $r$ in your checkpoint metadata.
- [ ] **Merge-and-compare test:** after training, merge all adapters into $W_0$ and assert that validation logits match the unmerged model within floating-point precision.
- [ ] **Adapter serialization:** save only $A$, $B$ and config metadata, confirming the file is megabytes rather than gigabytes.

## Where this shows up in LLMs

Even for a multi-billion-parameter model where individual projections are $4096 \times 4096$ or larger, rank $r = 8$ or $r = 16$ cuts trainable parameters down to a fraction of a percent. Checking these exact counts first lets you estimate adapter disk size and optimizer memory before starting a fine-tuning job.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "For a 512 x 512 weight matrix, how many trainable parameters does a rank-8 LoRA adapter add?",
      "options": [
        "4,096",
        "8,192",
        "16,384",
        "262,144"
      ],
      "answer": 1,
      "explain": "A is 8 x 512 (4,096) and B is 512 x 8 (4,096). Together they hold 8,192 parameters, which is 3.125% of the full 262,144 matrix."
    },
    {
      "q": "At what rank r does LoRA on a square 512 x 512 layer reach break-even (the exact same parameter count as full fine-tuning)?",
      "options": [
        "r = 128",
        "r = 512",
        "r = 256",
        "r = 64"
      ],
      "answer": 2,
      "explain": "2 * d * r = d^2 simplifies to r = d / 2 = 256. Above rank 256, LoRA actually requires more parameters than full fine-tuning."
    },
    {
      "q": "If B (512 x 8) and A (8 x 512) are both filled with random numbers, what is the rank of the 512 x 512 product B A?",
      "options": [
        "At most 8",
        "512",
        "4,096",
        "0"
      ],
      "answer": 0,
      "explain": "A matrix product factors through its inner dimension r = 8, so the resulting 512 x 512 matrix has rank at most 8."
    },
    {
      "q": "How many extra multiplications does a LoRA adapter add at inference time after merging delta W into W_0?",
      "options": [
        "8,192 extra multiplications",
        "4,096 extra multiplications",
        "262,144 extra multiplications",
        "Zero extra multiplications"
      ],
      "answer": 3,
      "explain": "Once (alpha / r) B A is added into W_0 to produce a single 512 x 512 matrix W, inference executes only W x."
    }
  ]
}
```
