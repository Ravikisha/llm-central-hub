---
title: "RoFormer: Enhanced Transformer with Rotary Position Embedding"
summary: "Su et al. (2021) encoded token positions by rotating query and key vectors in 2D pairs, making attention scores depend only on relative offset."
---

Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu, "RoFormer: Enhanced Transformer with Rotary Position Embedding" (2021). Self-attention ignores token order unless you inject position information. Adding fixed sinusoidal vectors to token embeddings works, but does not directly express relative distance inside the dot product. RoPE replaces addition with rotation so that every query-key score depends only on how far apart the two tokens sit.

## The problem

Because self-attention treats its inputs as a set, permuting the tokens gives the same interactions unless position signals are added. Absolute positional encodings add a position vector $p_m$ to each token embedding $x_m$ before the query and key projections. When the model later multiplies $q_m^{\top} k_n$, cross terms appear between token content and absolute positions, mixing the two in a way that hides relative distance $m - n$.

Relative position bias methods fix this by adding learned or hand-crafted offsets directly to the attention score matrix. That works with standard softmax attention, yet it modifies the attention matrix itself and does not fit cleanly into linear-attention variants that factorize queries and keys.

## The contribution

Rotary Position Embedding (RoPE) encodes absolute position by rotating each query and key vector by an angle proportional to its token index, grouping coordinates into 2D pairs. Because rotating two vectors by $m\theta$ and $n\theta$ leaves the angle between them equal to $(m - n)\theta$, the dot product automatically becomes a function of relative offset alone.

RoPE adds zero trainable parameters, keeps vector norms unchanged, and works as a drop-in step between the $W_Q, W_K$ projections and attention. The authors also note that the oscillatory frequencies across dimension pairs cause long-range dot products to decay naturally on average as relative distance grows.

## The method

Drag left and right in the sketch below to shift both positions $n$ and $m = n + 2$ forward through the sequence. Watch the cobalt query vector $\mathbf{q}_m$ and the teal key vector $\mathbf{k}_n$ spin together around the circle (using the first 2D pair at $\theta_0 = 1.0$ rad/token, with $\mathbf{q} = [1, 0]$ and $\mathbf{k} = [0, 1]$). Their individual coordinates change at every step, yet the signal arc between them and their dot product stay constant.

```p5
// @title Rotating Q and K preserves relative angle
// @height 330
// @caption Drag left and right to shift base position n while keeping offset m - n = 2 fixed.
function sketch(p, size) {
  var nPos = 1.0;
  var gap = 2.0;
  var theta = 1.0;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    nPos = p.constrain(p.map(p.mouseX, 30, p.width - 30, 0, 8), 0, 8);
  };
  function rot(v, ang) {
    var c = Math.cos(ang), s = Math.sin(ang);
    return [v[0] * c - v[1] * s, v[0] * s + v[1] * c];
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var cx = p.width * 0.34;
    var cy = p.height * 0.52;
    var rad = Math.min(p.width * 0.22, p.height * 0.36);

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(cx - rad - 18, cy, cx + rad + 18, cy);
    p.line(cx, cy - rad - 18, cx, cy + rad + 18);
    p.noFill();
    p.circle(cx, cy, rad * 2);

    var mPos = nPos + gap;
    var qm = rot([1, 0], mPos * theta);
    var kn = rot([0, 1], nPos * theta);
    var qx = cx + qm[0] * rad, qy = cy - qm[1] * rad;
    var kx = cx + kn[0] * rad, ky = cy - kn[1] * rad;
    var dot = qm[0] * kn[0] + qm[1] * kn[1];

    // Signal arc showing constant relative gap between vectors
    var aK = Math.atan2(kn[1], kn[0]);
    var aQ = Math.atan2(qm[1], qm[0]);
    p.stroke(255, 79, 31);
    p.strokeWeight(2.5);
    p.noFill();
    var steps = 20;
    var diff = aQ - aK;
    while (diff > Math.PI) diff -= Math.PI * 2;
    while (diff < -Math.PI) diff += Math.PI * 2;
    p.beginShape();
    for (var i = 0; i <= steps; i++) {
      var a = aK + (diff * i) / steps;
      p.vertex(cx + Math.cos(a) * rad * 0.38, cy - Math.sin(a) * rad * 0.38);
    }
    p.endShape();

    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    p.line(cx, cy, qx, qy);
    p.stroke(14, 140, 122);
    p.line(cx, cy, kx, ky);

    p.noStroke();
    p.fill(36, 70, 216);
    p.circle(qx, qy, 10);
    p.fill(14, 140, 122);
    p.circle(kx, ky, 10);

    var rx = p.width * 0.62;
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("Base position n = " + nPos.toFixed(1), rx, 56);
    p.text("Query position m = " + mPos.toFixed(1), rx, 80);
    p.fill(255, 79, 31);
    p.text("Relative offset m - n = 2.0", rx, 112);
    p.text("Dot product q_m . k_n = " + dot.toFixed(4), rx, 138);
    p.fill(36, 70, 216);
    p.text("q_m = (" + qm[0].toFixed(2) + ", " + qm[1].toFixed(2) + ")", rx, 178);
    p.fill(14, 140, 122);
    p.text("k_n = (" + kn[0].toFixed(2) + ", " + kn[1].toFixed(2) + ")", rx, 202);
    p.fill(110, 118, 129);
    p.text("Both vectors rotate by the same", rx, 242);
    p.text("angle increment; score stays fixed.", rx, 260);
  };
}
```

For a 2D vector at position $m$ with rotation frequency $\theta$, RoPE multiplies by the standard rotation matrix:

$$
R_\theta(m) = \begin{bmatrix} \cos m\theta & -\sin m\theta \\ \sin m\theta & \cos m\theta \end{bmatrix}
$$

Here $m$ is the integer token position and $\theta$ is the angular speed in radians per token. For a head vector of even dimension $d$, RoPE splits the coordinates into $d / 2$ consecutive pairs $(x_{2j}, x_{2j+1})$ for $j = 0, \dots, d/2 - 1$ and rotates each pair independently with frequency:

$$
\theta_j = 10000^{-2j/d}
$$

Low-index pairs spin fast to distinguish nearby tokens, while high-index pairs spin slowly to track long-range order.

When we compute the attention score between query $\mathbf{q}$ at position $m$ and key $\mathbf{k}$ at position $n$, rotation matrices satisfy $R_\Theta(m)^{\top} R_\Theta(n) = R_\Theta(n - m)$:

$$
\left(R_\Theta(m)\mathbf{q}\right)^{\top} \left(R_\Theta(n)\mathbf{k}\right) = \mathbf{q}^{\top} R_\Theta(m)^{\top} R_\Theta(n)\mathbf{k} = \mathbf{q}^{\top} R_\Theta(n - m)\mathbf{k}
$$

Here $R_\Theta(m)$ is the block-diagonal matrix holding all $d/2$ pair rotations. In practice, implementations never build that dense matrix. They compute each rotated pair elementwise:

$$
\left(x_{2j}\cos m\theta_j - x_{2j+1}\sin m\theta_j,\;\; x_{2j}\sin m\theta_j + x_{2j+1}\cos m\theta_j\right)
$$

Notice that RoPE is applied only to queries and keys, never to values.

## The worked example

Take illustrative 4D vectors $\mathbf{q} = [1.0, 0.0, 1.0, 1.0]$ and $\mathbf{k} = [0.0, 1.0, 2.0, -1.0]$, with head dimension $d = 4$ and base $10000$.

1. **Frequencies.** For $j = 0$, $\theta_0 = 10000^{0} = 1.0$ rad/token. For $j = 1$, $\theta_1 = 10000^{-2/4} = 0.01$ rad/token.
2. **Rotate $\mathbf{q}$ to position $m = 2$.**
   - Pair 0 angle is $2 \cdot 1.0 = 2.0$ rad, where $\cos 2 = -0.4161$ and $\sin 2 = 0.9093$. Applying the formula to $(1, 0)$ gives $(-0.4161, 0.9093)$.
   - Pair 1 angle is $2 \cdot 0.01 = 0.02$ rad, where $\cos 0.02 = 0.9998$ and $\sin 0.02 = 0.0200$. Applying it to $(1, 1)$ gives $(0.9798, 1.0198)$.
   - Combined, $R_2 \mathbf{q} = [-0.4161, 0.9093, 0.9798, 1.0198]$. Its Euclidean norm is $1.7321$, identical to $\|\mathbf{q}\| = \sqrt{3}$.
3. **Keep $\mathbf{k}$ at position $n = 0$.** Rotation by $0$ leaves $\mathbf{k} = [0.0, 1.0, 2.0, -1.0]$ unchanged.
4. **Dot product.** Pair 0 contributes $(-0.4161)(0) + (0.9093)(1) = 0.9093$. Pair 1 contributes $(0.9798)(2) + (1.0198)(-1) = 0.9398$. The total score is $0.9093 + 0.9398 = 1.8491$.

Now shift both tokens forward to $(m = 5, n = 3)$ or $(m = 10, n = 8)$. Every rotated coordinate changes, yet the dot product equals $1.8491$ in every case because $m - n = +2$. Swapping the positions to $(m = 3, n = 5)$ gives offset $-2$ and score $0.1505$, confirming that RoPE distinguishes forward from backward order.

## Try it in Python

This script reproduces the frequencies, rotated coordinates, norm check, matrix equivalence, and shift invariance from the worked example.

```python
import math
import numpy as np

def rope_freqs(d, base=10000.0):
    j = np.arange(d // 2, dtype=np.float64)
    return base ** (-2.0 * j / d)

def apply_rope(x, pos, freqs):
    x_even = x[0::2]
    x_odd = x[1::2]
    angles = pos * freqs
    c = np.cos(angles)
    s = np.sin(angles)
    out = np.empty_like(x, dtype=np.float64)
    out[0::2] = x_even * c - x_odd * s
    out[1::2] = x_even * s + x_odd * c
    return out

def rope_matrix_4d(pos, freqs):
    c0, s0 = math.cos(pos * freqs[0]), math.sin(pos * freqs[0])
    c1, s1 = math.cos(pos * freqs[1]), math.sin(pos * freqs[1])
    return np.array([
        [c0, -s0, 0.0, 0.0],
        [s0,  c0, 0.0, 0.0],
        [0.0, 0.0, c1, -s1],
        [0.0, 0.0, s1,  c1],
    ])

q = np.array([1.0, 0.0, 1.0, 1.0])
k = np.array([0.0, 1.0, 2.0, -1.0])
freqs = rope_freqs(4, base=10000.0)
print("freqs:", np.round(freqs, 4))

qm = apply_rope(q, 2, freqs)
print("q at m=2:", np.round(qm, 4), "matches matrix:", np.allclose(qm, rope_matrix_4d(2, freqs) @ q))
k0 = apply_rope(k, 0, freqs)
print("pair 0 contrib:", round(float(np.dot(qm[:2], k0[:2])), 4))
print("pair 1 contrib:", round(float(np.dot(qm[2:], k0[2:])), 4))
print("||q||:", round(float(np.linalg.norm(q)), 4), "||R_2 q||:", round(float(np.linalg.norm(qm)), 4))

for m, n in [(2, 0), (5, 3), (10, 8), (3, 5)]:
    score = float(np.dot(apply_rope(q, m, freqs), apply_rope(k, n, freqs)))
    print(f"m={m:2d}, n={n:2d} (m-n={m-n:+d}): {score:.4f}")
```

## What to reproduce

To test RoPE in a small transformer experiment:

1. **Add pair rotation after projections.** Apply `apply_rope` to $Q$ and $K$ inside every attention head before computing scores, leaving $V$ untouched.
2. **Assert shift invariance.** Verify on random vectors that rotating by $(m + s, n + s)$ gives the same dot product as $(m, n)$ up to floating-point precision.
3. **Compare generalization.** Train two identical small decoders, one with additive sinusoidal embeddings and one with RoPE, then evaluate perplexity on sequences slightly longer than the training length.

## Where the paper stops

With a fixed base frequency of $10000$, models trained at one context length degrade when evaluated far beyond that length because high-index pairs encounter unseen rotation angles. Follow-up work addresses this by scaling frequencies or increasing the base during long-context training.

RoPE also rotates keys inside the KV cache at their original positions, which keeps decoding fast but ties cached keys to a fixed sequence offset if you later slide or compress the context window.

### Where this shows up in LLMs

Rotary Position Embedding became the default positional encoding in most open-weight decoder-only LLMs. Because it injects relative distance without extra parameters or changes to the attention kernel interface, it pairs cleanly with fused attention kernels and long-context extensions that adjust the base frequency.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which tensors inside self-attention does RoPE rotate?",
      "options": [
        "Queries and keys only",
        "Token embeddings before all projections",
        "Queries, keys, and values",
        "Values only"
      ],
      "answer": 0,
      "explain": "RoPE multiplies only Q and K so that their dot product depends on relative offset m - n. Values are not rotated."
    },
    {
      "q": "In the worked example (m=2, n=0 gives score 1.8491), what score do you get at m=10, n=8?",
      "options": [
        "0.1505",
        "1.0000",
        "1.8491",
        "9.2455"
      ],
      "answer": 2,
      "explain": "Both pairs have the same relative offset m - n = +2, so the rotation matrices cancel to R_Theta(-2) and yield the exact same dot product 1.8491. The value 0.1505 corresponds to offset -2."
    },
    {
      "q": "What happens to the Euclidean norm of a query vector after applying RoPE?",
      "options": [
        "It shrinks toward zero as position grows",
        "It stays exactly the same",
        "It grows linearly with position m",
        "It doubles for every 2D pair"
      ],
      "answer": 1,
      "explain": "A 2D rotation matrix is orthogonal, so rotating each pair preserves vector lengths identically (both ||q|| and ||R_2 q|| equal 1.7321 in the example)."
    },
    {
      "q": "Why does RoPE use different frequencies theta_j across coordinate pairs?",
      "options": [
        "To eliminate the need for softmax scaling",
        "To make every coordinate pair have the same rotation angle",
        "To shrink the memory size of the KV cache",
        "So fast pairs resolve nearby offsets while slow pairs capture long-range order"
      ],
      "answer": 3,
      "explain": "Geometric frequencies from 1.0 down toward 1/10000 let some pairs track token-by-token spacing while others rotate slowly across long contexts."
    }
  ]
}
```
