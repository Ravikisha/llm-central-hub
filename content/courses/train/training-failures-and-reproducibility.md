---
title: "Training failures and reproducibility"
summary: "Training runs fail through spikes, plateaus, NaNs and silent drift; gradient clipping, numerical checks and deterministic seeding make runs diagnosable and repeatable."
---

A long language-model training run rarely crashes with a clear error message. More often, the loss jumps sharply after hours of smooth progress, flattens out without learning, or turns into `NaN` from a single overflowing exponential. When you try to reproduce the problem the next morning, an unseeded data loader gives you a different batch order and the failure disappears.

Switch between the three scenarios in the sketch below, then drag the clip threshold slider while viewing the loss spike scenario. Watch how capping the step-8 gradient norm controls the loss jump without altering earlier healthy steps.

```p5
// @title Diagnosing loss curves and gradient clipping
// @height 340
// @caption Pick a scenario and drag the clip threshold slider to cap the step-8 spike.
function sketch(p, size) {
  var mode = 1; // 0 healthy, 1 spike, 2 plateau
  var clipC = 1.0;
  var labels = ["Healthy", "Loss spike", "Plateau"];
  var dragging = false;
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  function btnRect(i) {
    var gap = 8, bw = Math.min(130, (p.width - 40 - 2 * gap) / 3);
    var sx = (p.width - (bw * 3 + 2 * gap)) / 2;
    return { x: sx + i * (bw + gap), y: 18, w: bw, h: 30 };
  }
  function sliderRect() { return { x: 185, y: 64, w: Math.max(120, p.width - 205), h: 16 }; }
  function updateC() {
    var s = sliderRect();
    clipC = 0.5 + p.constrain((p.mouseX - s.x) / s.w, 0, 1) * 19.5;
  }
  p.mousePressed = function () {
    for (var i = 0; i < 3; i++) {
      var b = btnRect(i);
      if (p.mouseX >= b.x && p.mouseX <= b.x + b.w && p.mouseY >= b.y && p.mouseY <= b.y + b.h) { mode = i; }
    }
    var s = sliderRect();
    if (p.mouseX >= s.x - 8 && p.mouseX <= s.x + s.w + 8 && p.mouseY >= s.y - 10 && p.mouseY <= s.y + s.h + 10) {
      dragging = true; updateC();
    }
  };
  p.mouseDragged = function () { if (dragging) { updateC(); } };
  p.mouseReleased = function () { dragging = false; };
  p.draw = function () {
    p.background(250, 250, 251);
    p.textSize(13);
    for (var i = 0; i < 3; i++) {
      var b = btnRect(i);
      p.stroke(mode === i ? p.color(36, 70, 216) : p.color(20, 24, 31, 30));
      p.strokeWeight(1.5);
      p.fill(mode === i ? p.color(36, 70, 216) : p.color(250, 250, 251));
      p.rect(b.x, b.y, b.w, b.h, 6);
      p.noStroke();
      p.fill(mode === i ? p.color(250, 250, 251) : p.color(20, 24, 31));
      p.textAlign(p.CENTER, p.CENTER); p.text(labels[i], b.x + b.w / 2, b.y + b.h / 2);
    }
    var s = sliderRect();
    p.fill(20, 24, 31); p.textAlign(p.LEFT, p.CENTER); p.text("Clip threshold c = " + clipC.toFixed(1), 20, s.y + s.h / 2);
    p.stroke(20, 24, 31, 30); p.strokeWeight(4); p.line(s.x, s.y + s.h / 2, s.x + s.w, s.y + s.h / 2);
    p.noStroke(); p.fill(255, 79, 31); p.circle(s.x + ((clipC - 0.5) / 19.5) * s.w, s.y + s.h / 2, 14);
    var N = 16, losses = [], norms = [];
    for (var t = 0; t < N; t++) {
      var baseLoss = mode === 2 ? 2.8 - 0.015 * t : 2.8 * Math.exp(-0.14 * t) + 0.55;
      var rawN = mode === 2 ? 0.12 : 0.9 - 0.02 * t;
      if (mode === 1 && t === 8) {
        rawN = 20.0;
        var wNew = 1.0 - 0.2 * Math.min(rawN, clipC);
        baseLoss = 0.55 + Math.max(0, 0.5 * wNew * wNew - 0.5);
      } else if (mode === 1 && t > 8) {
        baseLoss += Math.max(0, Math.min(20.0, clipC) - 5.0) * 0.18 * Math.exp(-0.4 * (t - 8));
      }
      losses.push(baseLoss); norms.push(rawN);
    }
    var gx1 = 44, gw1 = (p.width - 108) * 0.56, gy = 104, gh = p.height - 156;
    var gx2 = gx1 + gw1 + 42, gw2 = p.width - gx2 - 20;
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(gx1, gy + gh, gx1 + gw1, gy + gh); p.line(gx1, gy, gx1, gy + gh); p.line(gx2, gy + gh, gx2 + gw2, gy + gh);
    p.stroke(36, 70, 216); p.strokeWeight(2.5);
    for (var k = 1; k < N; k++) {
      p.line(
        gx1 + ((k - 1) / (N - 1)) * gw1, gy + gh - p.constrain(losses[k - 1] / 5.0, 0, 1) * gh,
        gx1 + (k / (N - 1)) * gw1, gy + gh - p.constrain(losses[k] / 5.0, 0, 1) * gh
      );
    }
    var bw = gw2 / N - 2;
    for (var j = 0; j < N; j++) {
      var bx = gx2 + j * (gw2 / N);
      var rawH = p.constrain(norms[j] / 21.0, 0, 1) * gh;
      var capH = p.constrain(Math.min(norms[j], clipC) / 21.0, 0, 1) * gh;
      p.noStroke();
      if (norms[j] > clipC) {
        p.fill(20, 24, 31, 30); p.rect(bx, gy + gh - rawH, bw, rawH);
        p.fill(14, 140, 122); p.rect(bx, gy + gh - capH, bw, capH);
      } else {
        p.fill(255, 79, 31); p.rect(bx, gy + gh - rawH, bw, rawH);
      }
    }
    var cy = gy + gh - p.constrain(clipC / 21.0, 0, 1) * gh;
    p.stroke(14, 140, 122); p.strokeWeight(1.5); p.line(gx2, cy, gx2 + gw2, cy);
    p.noStroke(); p.fill(20, 24, 31); p.textAlign(p.LEFT, p.BOTTOM);
    p.text("Training loss (0 to 5)", gx1, gy - 6); p.text("Grad norm (0 to 21)", gx2, gy - 6);
    p.textAlign(p.LEFT, p.TOP); p.fill(110, 118, 129);
    var note = mode === 0 ? "Smooth decay, norms stay below 1." : (mode === 1 ? "Step 8 raw norm is 20.0; clipping caps the jump." : "Tiny gradients keep loss flat.");
    p.text(note, 20, p.height - 28);
  };
}
```

## Common failure modes

When a run behaves badly, the curve shape narrows down where to look first:

| Symptom | Typical causes | First check |
|---|---|---|
| Sudden loss spike | Corrupted or extreme batch, high learning rate, large gradient norm | Inspect the offending batch tokens and raw gradient norm |
| `NaN` or `Inf` loss | Division by zero, `log(0)`, `exp(x)` overflow in low precision | Check logits before softmax and loss scaling settings |
| Flat plateau | Learning rate far too low, frozen weights, all-masked `-100` labels | Verify non-zero parameter updates and active label count |
| Fast oscillation | Learning rate too high or missing warmup | Lower peak learning rate and extend linear warmup |
| Silent run-to-run drift | Unseeded shuffling, non-deterministic GPU kernels, changed data order | Pin seeds and compare step-1 input hashes and loss |

Two habits prevent most wasted compute. First, log the global gradient norm alongside the loss at every step, because gradient norms often climb before the loss explodes. Second, always keep a numerically stable softmax that subtracts the row maximum before taking exponentials, especially in 16-bit floating point (`float16`), where `exp(11) = 59872` still fits inside the format limit (`65504`) while `exp(12)` overflows to infinity.

## Global gradient norm clipping

Before the optimizer updates weights, global norm clipping measures the total length of the concatenated gradient vector $g$ across all parameters and scales it down only when it exceeds a threshold $c$:

$$
g_{\text{norm}} = \sqrt{\sum_i g_i^2}, \qquad \tilde{g} = g \cdot \min\!\left(1,\, \frac{c}{g_{\text{norm}}}\right)
$$

Here $g_i$ is the $i$-th scalar entry of the parameter gradient vector $g$, $g_{\text{norm}}$ is the Euclidean ($L_2$) norm of $g$, $c$ is the clip threshold, and $\tilde{g}$ is the clipped gradient passed to the optimizer.

Because every entry multiplies by the same scalar factor, global clipping preserves the exact direction of $g$ (cosine similarity `1.0`). Element-wise clipping, which clamps each entry separately to $[-c, c]$, alters relative magnitudes and rotates the update away from the steepest descent direction.

## Making runs reproducible

Reproducibility requires recording everything that shapes the floating-point trajectory of a run:

- **Fixed seeds.** Seed the language runtime, numerical library, training framework, and every data-loader worker separately.
- **Run manifest.** Save the code commit hash, dataset snapshot hash, tokenizer version, batch size, learning rate schedule, and clip threshold alongside each checkpoint.
- **Deterministic checks.** Note hardware and kernel choices, because parallel GPU reductions can add floats in different orders. Expect bit-identical outputs on the same stack with deterministic flags enabled, and small numerical tolerances across different hardware.

## The worked example

Take a three-parameter gradient $g = (3, 4, 12)$ with global clip threshold $c = 1.0$.

1. **Compute the norm.** $g_{\text{norm}} = \sqrt{3^2 + 4^2 + 12^2} = \sqrt{9 + 16 + 144} = \sqrt{169} = 13.0$.
2. **Scale factor.** $\min(1, 1.0 / 13.0) = 0.0769$.
3. **Global clipped gradient.** $\tilde{g} = (0.231, 0.308, 0.923)$. Its norm is `1.0`, and its cosine similarity with $g$ is `1.0`.
4. **Compare with element-wise clipping.** Clamping each entry to $[-1, 1]$ yields $(1, 1, 1)$, which has norm $\sqrt{3} \approx 1.732$ and cosine similarity `0.844` with $g$. It fails both to hit norm `1.0` and to keep the original direction.

Now plug a spike gradient into the toy quadratic $L(w) = \frac{1}{2} w^2$ starting at $w = 1.0$ (`L = 0.5`) with learning rate `0.2` and a bad batch gradient `20.0`:

- **Unclipped.** $w_{\text{new}} = 1.0 - 0.2 \times 20.0 = -3.0$, so the loss jumps to `0.5 * (-3)^2 = 4.5` (a `9.0x` spike).
- **Clipped (`c = 1.0`).** The gradient shrinks to `1.0`, giving $w_{\text{new}} = 1.0 - 0.2 \times 1.0 = 0.8$ and loss `0.32`.

Finally, test softmax overflow on logits `[10, 20, 1000]`. Naive `exp(1000)` overflows to infinity, turning `inf / inf` into `nan` (`[0., 0., nan]`). Subtracting `max(logits) = 1000` yields `[-990, -980, 0]`, giving clean probabilities `[0.0, 0.0, 1.0]`.

## Code

This script reproduces the clipping comparison, the toy spike, the softmax overflow, the `float16` threshold, and a seeded shuffle check.

```python
import numpy as np

# 1. Global norm clipping vs element-wise clipping
g = np.array([3.0, 4.0, 12.0])
c = 1.0
g_norm = float(np.linalg.norm(g))
scale = min(1.0, c / g_norm)
g_clip = g * scale
cos_clip = float(np.dot(g, g_clip) / (g_norm * np.linalg.norm(g_clip)))

g_elem = np.clip(g, -c, c)
cos_elem = float(np.dot(g, g_elem) / (g_norm * np.linalg.norm(g_elem)))
print(f"g_norm={round(g_norm, 3)}, scale={round(scale, 4)}")
print(f"global_clip={np.round(g_clip, 3).tolist()}, norm={round(float(np.linalg.norm(g_clip)), 3)}, cos={round(cos_clip, 3)}")
print(f"elem_clip={np.round(g_elem, 3).tolist()}, norm={round(float(np.linalg.norm(g_elem)), 3)}, cos={round(cos_elem, 3)}")

# 2. Toy quadratic spike: L(w) = 0.5 * w^2
w, lr, g_bad = 1.0, 0.2, 20.0
loss_before = 0.5 * w * w
w_un = w - lr * g_bad
loss_un = 0.5 * w_un * w_un
g_bad_c = g_bad * min(1.0, c / abs(g_bad))
w_c = w - lr * g_bad_c
loss_c = 0.5 * w_c * w_c
print(f"before={round(loss_before, 3)}, unclipped: w={round(w_un, 3)} L={round(loss_un, 3)} ({round(loss_un / loss_before, 1)}x)")
print(f"clipped: w={round(w_c, 3)} L={round(loss_c, 3)}")

# 3. Softmax overflow and float16 exponent limit
logits = np.array([10.0, 20.0, 1000.0])
with np.errstate(over="ignore", invalid="ignore"):
    naive_e = np.exp(logits)
    naive_sm = naive_e / np.sum(naive_e)
stable_e = np.exp(logits - np.max(logits))
stable_sm = stable_e / np.sum(stable_e)
print("naive softmax:", naive_sm)
print("stable softmax:", np.round(stable_sm, 3).tolist())
with np.errstate(over="ignore"):
    print("float16 exp(11):", float(np.exp(np.float16(11.0))), "exp(12):", float(np.exp(np.float16(12.0))))

# 4. Seeded batch ordering
items = ["ex0", "ex1", "ex2", "ex3", "ex4", "ex5"]
r1 = np.random.default_rng(42).permutation(items).tolist()
r2 = np.random.default_rng(42).permutation(items).tolist()
r3 = np.random.default_rng(7).permutation(items).tolist()
print("seed 42 run 1:", r1)
print("seed 42 identical:", r1 == r2, "seed 7 different:", r1 != r3)
```

## Where this shows up in LLMs

Large-scale pretraining and post-training jobs routinely monitor gradient norm, skipped low-precision steps, and activation maxima so operators can roll back to the last clean checkpoint and inspect the triggering shard. Teams also pin optimizer settings, data ordering, and evaluation prompts in versioned manifests so a jump or drop on a benchmark can be attributed to a real change rather than random shuffling.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, g = (3, 4, 12) is clipped with threshold c = 1.0. What is the difference between global norm clipping and element-wise clipping?",
      "options": [
        "Global clipping keeps cosine similarity 1.0 and norm 1.0; element-wise clipping rotates the direction (cos 0.844) and leaves norm 1.732",
        "Element-wise clipping keeps cosine similarity 1.0 while global clipping rotates the vector",
        "Both methods give identical clipped gradients",
        "Global clipping sets the largest coordinate to zero"
      ],
      "answer": 0,
      "explain": "Global clipping multiplies all coordinates by the same factor 1/13, preserving direction and hitting norm 1.0 exactly. Clamping each coordinate to [-1, 1] gives (1, 1, 1), which changes the angle and has norm sqrt(3)."
    },
    {
      "q": "In the toy quadratic L(w) = 0.5 * w^2 with w = 1.0, lr = 0.2, and noisy gradient 20.0, what happens without clipping?",
      "options": [
        "The loss falls smoothly to 0.32",
        "The loss stays flat at 0.50",
        "The weight jumps to -3.0 and the loss spikes 9.0x to 4.5",
        "The gradient automatically resets to 1.0"
      ],
      "answer": 2,
      "explain": "1.0 minus 0.2 * 20.0 equals -3.0, whose loss is 0.5 * 9 = 4.5, nine times the starting loss of 0.5. Reaching 0.32 requires clipping the gradient to 1.0."
    },
    {
      "q": "Why does subtracting max(logits) prevent NaNs in softmax?",
      "options": [
        "It deletes negative logits before normalization",
        "It shifts the largest exponent argument to 0, preventing exp overflow to inf and inf/inf NaNs",
        "It converts float16 tensors into integers",
        "It reduces the vocabulary size"
      ],
      "answer": 1,
      "explain": "Because softmax is shift-invariant, subtracting the maximum yields the exact same probabilities mathematically while keeping every exponent argument at most 0."
    },
    {
      "q": "Which practice most directly helps explain why two training runs gave different curves?",
      "options": [
        "Doubling the learning rate after a spike",
        "Disabling gradient norm logging",
        "Removing validation checkpoints",
        "Saving a run manifest with code commit, data hash, hyperparameters, and explicit random seeds"
      ],
      "answer": 3,
      "explain": "Recording seeds, data snapshots, code versions, and hyperparameters lets you replay the exact batch order and isolate which change altered the curve."
    }
  ]
}
```
