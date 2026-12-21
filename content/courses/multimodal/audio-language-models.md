---
title: "Audio language models"
summary: "Neural codecs compress audio frames into discrete tokens across residual codebooks, letting transformers understand and generate sound in one sequence."
---

Speech recognition turns sound into text, which discards tone, laughter, pauses and background events. An audio language model processes sound directly so it can answer questions about speech, transcribe it or generate new audio in the same sequence. The central engineering problem is representing a continuous waveform as compact tokens that fit inside a transformer's context window.

Drag left and right in the sketch below to step through 1, 2 or 3 stages of residual vector quantization (RVQ) for one illustrative 2D audio frame vector. Stage 1 picks a coarse centroid (cobalt), stage 2 quantizes the leftover error (teal), and stage 3 refines it further. Watch the orange dashed residual shrink toward zero while the token count per second climbs.

```p5
// @title Residual vector quantization across stages
// @height 340
// @caption Drag left and right to add RVQ stages (1, 2 or 3) and watch reconstruction error drop as token rate grows.
function sketch(p, size) {
  var stages = 2;
  var z = [1.34, -0.81];
  var cbs = [
    [[1.00, -1.00], [-1.00, 1.00], [1.00, 1.00], [-1.00, -1.00]],
    [[0.40, 0.20], [-0.40, 0.20], [0.40, -0.20], [-0.40, -0.20]],
    [[0.05, 0.02], [-0.05, 0.02], [0.05, -0.02], [-0.05, -0.02]]
  ];
  var ids = [0, 0, 3];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateStages() {
    var t = Math.max(0, Math.min(0.999, p.mouseX / p.width));
    stages = 1 + Math.floor(t * 3);
  }
  p.mousePressed = function () { updateStages(); };
  p.mouseDragged = function () { updateStages(); return false; };
  p.draw = function () {
    p.background(250, 250, 251);
    var W = p.width, H = p.height;
    var plotW = Math.min(W * 0.48, 300), plotH = H - 108;
    var left = Math.max(24, (W - (plotW + 30 + 140)) / 2), top = 46;
    function X(v) { return left + ((v + 0.2) / 1.8) * plotW; }
    function Y(v) { return top + ((0.2 - v) / 1.4) * plotH; }
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.rect(left, top, plotW, plotH);
    p.line(X(0), top, X(0), top + plotH);
    p.line(left, Y(0), left + plotW, Y(0));
    var rx = 0, ry = 0;
    for (var s = 0; s < stages; s++) {
      var vec = cbs[s][ids[s]];
      var nx = rx + vec[0], ny = ry + vec[1];
      if (s === 0) { p.stroke(36, 70, 216); }
      else if (s === 1) { p.stroke(14, 140, 122); }
      else { p.stroke(20, 24, 31); }
      p.strokeWeight(s === 0 ? 2.5 : 2.2);
      p.line(X(rx), Y(ry), X(nx), Y(ny));
      p.noStroke();
      if (s === 0) { p.fill(36, 70, 216); }
      else if (s === 1) { p.fill(14, 140, 122); }
      else { p.fill(20, 24, 31); }
      p.circle(X(nx), Y(ny), 8);
      rx = nx; ry = ny;
    }
    // Residual dashed line to target
    p.stroke(255, 79, 31); p.strokeWeight(2);
    var x1 = X(rx), y1 = Y(ry), x2 = X(z[0]), y2 = Y(z[1]);
    var steps = 6;
    for (var d = 0; d < steps; d += 2) {
      p.line(p.lerp(x1, x2, d / steps), p.lerp(y1, y2, d / steps),
             p.lerp(x1, x2, Math.min(1, (d + 1) / steps)), p.lerp(y1, y2, Math.min(1, (d + 1) / steps)));
    }
    p.noStroke(); p.fill(255, 79, 31);
    p.circle(X(z[0]), Y(z[1]), 10);
    p.fill(20, 24, 31); p.textSize(13);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("target z", X(z[0]) - 28, Y(z[1]) + 22);
    p.textAlign(p.LEFT, p.TOP);
    p.text("2D frame space (stages used: " + stages + " of 3)", left, 18);
    // Readout panel
    var px = left + plotW + 30;
    var err = Math.pow(z[0] - rx, 2) + Math.pow(z[1] - ry, 2);
    var tps = 50 * stages;
    p.fill(20, 24, 31);
    p.text("Reconstruction", px, top + 4);
    p.fill(110, 118, 129);
    p.text("(" + rx.toFixed(2) + ", " + ry.toFixed(2) + ")", px, top + 24);
    p.fill(255, 79, 31);
    p.text("Squared error", px, top + 58);
    p.fill(20, 24, 31);
    p.text(err.toFixed(4), px, top + 78);
    p.fill(36, 70, 216);
    p.text("Token IDs chosen", px, top + 112);
    p.fill(20, 24, 31);
    p.text("(" + ids.slice(0, stages).join(", ") + ")", px, top + 132);
    p.fill(14, 140, 122);
    p.text("At 50 Hz frame rate", px, top + 166);
    p.fill(20, 24, 31);
    p.text(tps + " tokens/sec", px, top + 186);
    // Stage selector bar
    var sy = H - 28, sL = 42, sR = W - 42;
    p.stroke(20, 24, 31, 30); p.strokeWeight(4);
    p.line(sL, sy, sR, sy);
    var kx = sL + ((stages - 1) / 2) * (sR - sL);
    p.noStroke(); p.fill(255, 79, 31);
    p.circle(kx, sy, 12);
    p.fill(110, 118, 129); p.textAlign(p.LEFT, p.BOTTOM);
    p.text("1 stage", sL, sy - 8);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("3 stages", sR, sy - 8);
  };
}
```

## The idea

There are two main designs for connecting audio to a language model.

The first design feeds **continuous encoder features** through a small projection adapter. A pretrained speech encoder such as wav2vec 2.0 (Baevski et al., "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations", 2020) converts audio into frame vectors. An adapter downsamples those frames in time and maps them into the language model's hidden dimension. This works well for understanding tasks such as transcription, translation and audio captioning, because the language model only has to read audio and output text.

The second design converts audio into **discrete acoustic tokens** using a neural audio codec. Once sound becomes integers from a fixed vocabulary, the same next-token cross-entropy objective can both read and generate speech or music.

One small codebook cannot capture rich audio detail, while one massive codebook is slow to search and train. Residual vector quantization (RVQ) solves this by stacking several smaller codebooks in sequence. The first codebook matches the encoder frame vector. The second matches the leftover error (the residual), and each later codebook refines what earlier stages missed.

## The formulas

For an encoder frame vector $\mathbf{z}$, set the starting residual $\mathbf{r}^{(0)} = \mathbf{z}$. For each codebook stage $q = 1, \dots, N_q$:

$$
c^{(q)} = \arg\min_{k} \left\|\mathbf{r}^{(q-1)} - \mathbf{e}^{(q)}_k\right\|_2^2, \qquad \mathbf{r}^{(q)} = \mathbf{r}^{(q-1)} - \mathbf{e}^{(q)}_{c^{(q)}}
$$

Here $\mathbf{e}^{(q)}_k$ is the $k$-th centroid vector in codebook $q$, $c^{(q)}$ is the chosen discrete token index, and $\mathbf{r}^{(q)}$ is the remaining error after stage $q$. The reconstructed frame is the sum of the selected vectors:

$$
\hat{\mathbf{z}} = \sum_{q=1}^{N_q} \mathbf{e}^{(q)}_{c^{(q)}}
$$

If the codec produces $f_r$ frames per second with $N_q$ codebooks of size $K$ entries each, an audio clip of duration $T$ seconds has flattened sequence length $L$ and bitrate $B$:

$$
L = T \cdot f_r \cdot N_q, \qquad B = f_r \cdot N_q \cdot \log_2(K)
$$

Here $L$ is the total number of discrete tokens, $T$ is duration in seconds, $f_r$ is the frame rate in Hz, $N_q$ is the number of RVQ stages, $K$ is the codebook size and $B$ is bits per second.

## The worked example

First, quantize one illustrative 2D latent frame vector $\mathbf{z} = (1.34, -0.81)$ using three tiny codebooks, each with $K = 4$ vectors:

- Stage 1 codebook: $(1, -1), (-1, 1), (1, 1), (-1, -1)$.
- Stage 2 codebook: $(0.4, 0.2), (-0.4, 0.2), (0.4, -0.2), (-0.4, -0.2)$.
- Stage 3 codebook: $(0.05, 0.02), (-0.05, 0.02), (0.05, -0.02), (-0.05, -0.02)$.

Walk through the three stages step by step:

| Stage | Input residual | Closest token | Chosen vector | Reconstruction $\hat{\mathbf{z}}$ | New residual | Squared error |
|---|---|---|---|---|---|---|
| 1 | (1.34, -0.81) | 0 | (1.00, -1.00) | (1.00, -1.00) | (0.34, 0.19) | 0.1517 |
| 2 | (0.34, 0.19) | 0 | (0.40, 0.20) | (1.40, -0.80) | (-0.06, -0.01) | 0.0037 |
| 3 | (-0.06, -0.01) | 3 | (-0.05, -0.02) | (1.35, -0.82) | (-0.01, 0.01) | 0.0002 |

That single frame becomes the three-token tuple `(0, 0, 3)`. Each stage slashes the remaining squared error, from 0.1517 down to 0.0037 and finally 0.0002.

Now compute the context-window budget for an illustrative 12-second clip at frame rate $f_r = 50$ Hz and codebook size $K = 1024$ ($\log_2 1024 = 10$ bits per token):

| Codebooks $N_q$ | Tokens per second | Total tokens $L$ (12 s) | Bitrate $B$ |
|---|---|---|---|
| 1 | 50 | 600 | 0.5 kbps |
| 2 | 100 | 1200 | 1.0 kbps |
| 8 | 400 | 4800 | 4.0 kbps |

Moving from 1 codebook to 8 improves audio fidelity, but multiplies the flattened token sequence by 8, reaching 4800 tokens for just 12 seconds of sound.

## Code

This script reproduces both the 3-stage RVQ calculation and the token-budget table.

```python
import numpy as np

z = np.array([1.34, -0.81])
codebooks = [
    np.array([[1.00, -1.00], [-1.00, 1.00], [1.00, 1.00], [-1.00, -1.00]]),
    np.array([[0.40, 0.20], [-0.40, 0.20], [0.40, -0.20], [-0.40, -0.20]]),
    np.array([[0.05, 0.02], [-0.05, 0.02], [0.05, -0.02], [-0.05, -0.02]]),
]

residual = z.copy()
recon = np.zeros_like(z)
tokens = []

for q, cb in enumerate(codebooks, start=1):
    dists_sq = np.sum((cb - residual) ** 2, axis=1)
    idx = int(np.argmin(dists_sq))
    chosen = cb[idx]
    recon = recon + chosen
    residual = residual - chosen
    tokens.append(idx)
    sq_err = float(np.sum((z - recon) ** 2))
    print(f"stage {q}: token={idx}, recon={np.round(recon, 3)}, "
          f"residual={np.round(residual, 3)}, sq_err={sq_err:.4f}")

print("token tuple:", tuple(tokens))

T, fr, K = 12, 50, 1024
bits = int(np.log2(K))
for Nq in (1, 2, 8):
    tps = fr * Nq
    L = T * tps
    kbps = tps * bits / 1000
    print(f"Nq={Nq}: tokens/s={tps}, total L={L}, bitrate={kbps:.1f} kbps")
```

## Where this shows up in LLMs

Audio-capable models that only need to listen often attach a continuous speech encoder to a text decoder through a downsampling adapter. Models that both listen and speak rely on discrete codec tokens built with residual quantization, sometimes predicting multiple codebooks with staggered delays so long spoken turns fit inside a bounded context window with lower latency.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What does stage 2 of residual vector quantization encode?",
      "options": [
        "The original raw waveform samples",
        "The difference (residual) left over after stage 1",
        "A second copy of stage 1 for error correction",
        "The text transcript of the spoken frame"
      ],
      "answer": 1,
      "explain": "RVQ works sequentially: stage 2 quantizes the leftover error between the target vector and the stage 1 centroid, shrinking reconstruction error without making one huge codebook."
    },
    {
      "q": "Why do continuous audio adapters struggle when a model must generate speech directly?",
      "options": [
        "Adapters cannot run on GPUs",
        "Continuous vectors always have zero variance",
        "Adapters cannot downsample below 1000 Hz",
        "Standard next-token cross-entropy predicts discrete token IDs, which an adapter alone does not define"
      ],
      "answer": 3,
      "explain": "Discrete codec tokens let a transformer sample sound with the same categorical softmax and cross-entropy loss used for text. Continuous encoder adapters work best for audio input only."
    },
    {
      "q": "In the worked example (T = 12 s, fr = 50 Hz, K = 1024), how many flattened tokens represent the clip with Nq = 8 codebooks?",
      "options": [
        "4800 tokens",
        "600 tokens",
        "1200 tokens",
        "1024 tokens"
      ],
      "answer": 0,
      "explain": "L = T * fr * Nq = 12 * 50 * 8 = 4800 tokens. The 600 and 1200 values correspond to Nq = 1 and Nq = 2, and 1024 is the codebook size K."
    },
    {
      "q": "In the 2D RVQ worked example, what is the squared error right after stage 2 selects vector (0.40, 0.20)?",
      "options": [
        "0.1517",
        "0.0002",
        "0.0037",
        "0.3400"
      ],
      "answer": 2,
      "explain": "After stage 2 the reconstruction is (1.40, -0.80), so the residual is (-0.06, -0.01) and squared error is 0.0036 + 0.0001 = 0.0037. The value 0.1517 is after stage 1 and 0.0002 is after stage 3."
    }
  ]
}
```
