---
title: "Speaker embeddings"
summary: "A speaker encoder pools frame features into one fixed-length vector, so cosine similarity verifies identity and measures errors with FAR, FRR, and EER."
---

Two people reading the exact same sentence produce very different sounds, while one person saying two different sentences over different lengths still sounds like the same voice. Speech recognition discards who is speaking to recover the words. Speaker recognition flips that goal: it compresses any variable-length clip into a single fixed-length vector, called a **speaker embedding**, that captures vocal identity and ignores the words.

Drag left and right across the chart below to move the orange decision threshold $\theta$. The upper row shows four illustrative cosine scores from same-speaker (genuine) pairs; the lower row shows four scores from different-speaker (impostor) pairs. Points that land on the wrong side of $\theta$ turn orange: impostors accepted on the right, and genuine speakers rejected on the left.

```p5
// @title Verification threshold, FAR, FRR, and EER
// @height 340
// @caption Drag left and right to move the orange threshold and find where FAR equals FRR.
function sketch(p, size) {
  var theta = 0.70;
  var genuine = [0.65, 0.72, 0.84, 0.91];
  var impostor = [0.22, 0.48, 0.61, 0.76];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateTheta() {
    var L = 96, R = p.width - 36;
    if (R > L) {
      theta = p.constrain(p.map(p.mouseX, L, R, 0.10, 0.95), 0.10, 0.95);
      theta = Math.round(theta * 100) / 100;
    }
  }
  p.mousePressed = function () { updateTheta(); };
  p.mouseDragged = function () { updateTheta(); return false; };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 96, R = p.width - 36, yG = 96, yI = 186, axisY = 236;
    function X(s) { return L + ((s - 0.10) / 0.90) * (R - L); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0.1; g <= 1.001; g += 0.1) {
      p.line(X(g), 44, X(g), axisY);
    }
    p.stroke(20, 24, 31);
    p.line(L, axisY, R, axisY);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.CENTER, p.TOP);
    for (var t = 0.1; t <= 1.001; t += 0.2) {
      p.text(t.toFixed(1), X(t), axisY + 8);
    }
    p.textAlign(p.RIGHT, p.CENTER);
    p.fill(20, 24, 31);
    p.text("Same", L - 12, yG);
    p.text("Different", L - 12, yI);
    p.stroke(20, 24, 31, 30);
    p.line(L, yG, R, yG);
    p.line(L, yI, R, yI);
    var tx = X(theta);
    p.stroke(255, 79, 31);
    p.strokeWeight(2.5);
    p.line(tx, 36, tx, axisY);
    var fa = 0, fr = 0;
    for (var i = 0; i < genuine.length; i++) {
      var sg = genuine[i], wrongG = sg < theta;
      if (wrongG) fr++;
      p.stroke(250, 250, 251);
      p.strokeWeight(2);
      p.fill(wrongG ? p.color(255, 79, 31) : p.color(36, 70, 216));
      p.circle(X(sg), yG, wrongG ? 16 : 13);
      p.noStroke();
      p.fill(20, 24, 31);
      p.textAlign(p.CENTER, p.BOTTOM);
      p.text(sg.toFixed(2), X(sg), yG - 12);
    }
    for (var j = 0; j < impostor.length; j++) {
      var si = impostor[j], wrongI = si >= theta;
      if (wrongI) fa++;
      p.stroke(250, 250, 251);
      p.strokeWeight(2);
      p.fill(wrongI ? p.color(255, 79, 31) : p.color(14, 140, 122));
      p.circle(X(si), yI, wrongI ? 16 : 13);
      p.noStroke();
      p.fill(20, 24, 31);
      p.textAlign(p.CENTER, p.TOP);
      p.text(si.toFixed(2), X(si), yI + 12);
    }
    var far = fa / impostor.length, frr = fr / genuine.length;
    var note = Math.abs(far - frr) < 1e-6 ? "  (equal error point)" : "";
    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Threshold = " + theta.toFixed(2) + "   |   FAR = " + fa + "/4 (" + far.toFixed(2) + ")   |   FRR = " + fr + "/4 (" + frr.toFixed(2) + ")" + note, 24, 274);
    p.fill(110, 118, 129);
    p.text("Cobalt = correct same-speaker, teal = correct different-speaker, orange = error.", 24, 296);
  };
}
```

## The idea

A speaker encoder works in three stages. First, a backbone network reads short acoustic frames (from a spectrogram or filterbank) and emits one feature vector per frame. Second, **statistics pooling** collapses any number of frames into a single fixed-length vector by computing each feature's mean and standard deviation across time. Third, a projection layer maps that pooled vector into an embedding trained so clips from the same speaker sit close together and clips from different speakers sit far apart.

Training losses often operate directly on cosine similarity between embeddings, as in *Generalized End-to-End Loss for Speaker Verification* (Wan et al., 2018). Strong modern encoders refine the frame backbone with channel attention and multi-layer aggregation, as in *ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification* (Desplanques, Thienpondt, and Demuynck, 2020).

At test time, **speaker verification** compares a saved **enrollment embedding** from a known person against a new **test embedding**. If their cosine similarity meets or exceeds a threshold $\theta$, the system accepts the match; otherwise it rejects it. **Speaker diarization** ("who spoke when") runs the same embeddings over short sliding windows of a recording and clusters them by similarity to assign speaker labels.

## The formulas

Given $T$ frame vectors $\mathbf{h}_1, \dots, \mathbf{h}_T$ of width $d$, statistics pooling concatenates the per-dimension mean $\boldsymbol{\mu}$ and population standard deviation $\boldsymbol{\sigma}$ into a fixed vector of length $2d$:

$$
\boldsymbol{\mu} = \frac{1}{T}\sum_{t=1}^{T} \mathbf{h}_t, \qquad \boldsymbol{\sigma} = \sqrt{\frac{1}{T}\sum_{t=1}^{T} (\mathbf{h}_t - \boldsymbol{\mu})^2}
$$

Here the square and square root are applied element by element. After projecting to an embedding $\mathbf{e}$, L2 normalization scales it to unit length, so cosine similarity reduces to a dot product:

$$
\hat{\mathbf{e}} = \frac{\mathbf{e}}{\lVert \mathbf{e} \rVert_2}, \qquad s(\mathbf{e}, \mathbf{u}) = \hat{\mathbf{e}}^{\top} \hat{\mathbf{u}}
$$

Here $\hat{\mathbf{e}}$ is the normalized enrollment vector, $\hat{\mathbf{u}}$ is the normalized test vector, and $s$ lies in $[-1, 1]$. For a threshold $\theta$:

$$
\text{FAR}(\theta) = \frac{\#\{\text{impostor scores} \ge \theta\}}{N_{\text{impostor}}}, \qquad \text{FRR}(\theta) = \frac{\#\{\text{genuine scores} < \theta\}}{N_{\text{genuine}}}
$$

Here **FAR** is the False Acceptance Rate (impostors wrongly let in) and **FRR** is the False Rejection Rate (genuine speakers wrongly turned away). Raising $\theta$ lowers FAR but raises FRR. The **Equal Error Rate (EER)** is the error value at the threshold where FAR equals FRR; lower EER means a better speaker encoder.

## The worked example

Start with a tiny 3-frame utterance where each frame has $d = 2$ features: `[1.0, 2.0]`, `[3.0, 4.0]`, and `[2.0, 0.0]`.

1. **Statistics pooling.** The mean of column 1 is $(1+3+2)/3 = 2.0$, and column 2 is $(2+4+0)/3 = 2.0$, giving $\boldsymbol{\mu} = (2.0, 2.0)$. The population variances are $((1-2)^2 + (3-2)^2 + (2-2)^2)/3 = 2/3$ and $((2-2)^2 + (4-2)^2 + (0-2)^2)/3 = 8/3$, so $\boldsymbol{\sigma} = (0.816, 1.633)$. Concatenating yields the 4-number pooled vector `(2.0, 2.0, 0.816, 1.633)`.
2. **Cosine similarity.** Suppose an enrollment embedding is $\mathbf{e}_A = (3, 4)$ (length 5), so $\hat{\mathbf{e}}_A = (0.6, 0.8)$. A same-speaker test $\mathbf{u}_1 = (4, 3)$ normalizes to $\hat{\mathbf{u}}_1 = (0.8, 0.6)$ and scores $0.6(0.8) + 0.8(0.6) = 0.96$. A different-speaker test $\mathbf{u}_2 = (1, 0)$ normalizes to $(1.0, 0.0)$ and scores $0.6$.
3. **FAR, FRR, and EER.** Take the four genuine scores `[0.65, 0.72, 0.84, 0.91]` and four impostor scores `[0.22, 0.48, 0.61, 0.76]` from the sketch:

| Threshold $\theta$ | False accepts (impostor $\ge \theta$) | FAR | False rejects (genuine $< \theta$) | FRR |
|---|---|---|---|---|
| 0.60 | 2 of 4 (0.61, 0.76) | 0.50 | 0 of 4 | 0.00 |
| 0.70 | 1 of 4 (0.76) | 0.25 | 1 of 4 (0.65) | 0.25 |
| 0.80 | 0 of 4 | 0.00 | 2 of 4 (0.65, 0.72) | 0.50 |

At $\theta = 0.70$ (and anywhere between 0.66 and 0.72 on these discrete points), FAR and FRR cross at 0.25, so the **EER is 0.25 (25%)**. Notice that a banking app picks a higher $\theta$ to keep FAR near zero, whereas a relaxed voice greeting may pick a lower $\theta$ to avoid annoying real users.

## Code

This NumPy block reproduces the pooling vector, cosine similarities, error table, and EER crossing point.

```python
import numpy as np

# 1. Statistics pooling on a 3-frame, 2-dim utterance
frames = np.array([
    [1.0, 2.0],
    [3.0, 4.0],
    [2.0, 0.0],
])
mu = frames.mean(axis=0)
sigma = frames.std(axis=0)
pooled = np.concatenate([mu, sigma])
print("mean:", np.round(mu, 3))
print("std:", np.round(sigma, 3))
print("pooled:", np.round(pooled, 3))

# 2. L2 normalization and cosine similarity
def l2_norm(v):
    return v / np.linalg.norm(v)

e_hat = l2_norm(np.array([3.0, 4.0]))
u1_hat = l2_norm(np.array([4.0, 3.0]))
u2_hat = l2_norm(np.array([1.0, 0.0]))
print("e_hat:", np.round(e_hat, 3))
print("cos(enroll_a, test_same):", round(float(e_hat @ u1_hat), 3))
print("cos(enroll_a, test_diff):", round(float(e_hat @ u2_hat), 3))

# 3. FAR, FRR, and EER
genuine = np.array([0.65, 0.72, 0.84, 0.91])
impostor = np.array([0.22, 0.48, 0.61, 0.76])
for theta in [0.60, 0.70, 0.80]:
    fa = int(np.sum(impostor >= theta))
    fr = int(np.sum(genuine < theta))
    print(f"theta={theta:.2f}: FA={fa}/4 (FAR={round(fa / 4, 3)}), FR={fr}/4 (FRR={round(fr / 4, 3)})")
```

## Where this shows up in LLMs

Meeting assistants combine speech recognition with speaker diarization so transcripts fed into an LLM read `Speaker 1:` and `Speaker 2:` instead of one anonymous wall of text. Voice-enabled TTS and audio language models also condition generation on a speaker embedding to preserve a chosen voice across turns without retraining. Because a speaker embedding encodes biometric identity, production systems treat stored voiceprints as sensitive data and guard against replayed or synthetic audio spoofing.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does a speaker encoder apply statistics pooling over time?",
      "options": [
        "To increase the sample rate of the waveform",
        "To collapse a variable number of frames into one fixed-length vector",
        "To transcribe each frame into a phoneme",
        "To make every clip have the same spoken words"
      ],
      "answer": 1,
      "explain": "Clips last anywhere from one second to minutes. Concatenating mean and standard deviation across time always outputs a vector of length 2d regardless of frame count."
    },
    {
      "q": "Using the worked example scores, what are FAR and FRR when the threshold is set to 0.80?",
      "options": [
        "FAR = 0.25, FRR = 0.25",
        "FAR = 0.50, FRR = 0.00",
        "FAR = 0.25, FRR = 0.50",
        "FAR = 0.00, FRR = 0.50"
      ],
      "answer": 3,
      "explain": "No impostor reaches 0.80 (max is 0.76), so FAR is 0/4 = 0.00. Two genuine scores (0.65 and 0.72) fall below 0.80, so FRR is 2/4 = 0.50."
    },
    {
      "q": "Once enrollment and test embeddings are L2-normalized, how is cosine similarity computed?",
      "options": [
        "Their dot product",
        "The difference between their lengths",
        "The mean of their standard deviations",
        "The edit distance between them"
      ],
      "answer": 0,
      "explain": "L2 normalization divides each vector by its length so both have norm 1. Cosine similarity then equals the dot product directly."
    },
    {
      "q": "What happens in general when you lower a verification system's decision threshold?",
      "options": [
        "Both FAR and FRR drop to zero",
        "FRR drops while FAR stays unchanged",
        "FRR drops (fewer genuine rejections) while FAR rises (more impostor acceptances)",
        "FAR drops while FRR rises"
      ],
      "answer": 2,
      "explain": "A lower threshold is more permissive, so fewer real users are turned away (lower FRR), but more impostors sneak past the threshold (higher FAR)."
    }
  ]
}
```
