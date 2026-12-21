---
title: "Multimodal embeddings and retrieval"
summary: "Shared embedding spaces let text retrieve images by cosine similarity, and modality-mean centering removes geometric offsets that distort cross-modal ranking."
---

Contrastive training places images and text in one shared vector space. Once both sit there, finding the right picture for a caption becomes nearest-neighbour search instead of matching tags by hand. In real systems, two details decide whether ranking works: how you adjust for the modality gap between encoders, and how you combine image and text signals inside a single query.

Drag left and right in the sketch below to blend from raw unit vectors ($\alpha = 0$) to mean-centered vectors ($\alpha = 1$). The orange arrow is the text query "ocean", and the cobalt dots are three image candidates. Notice how the raw cosine bars rank sunset ahead of ocean because the image and text clusters sit on opposite sides of the circle.

```p5
// @title Closing the modality gap by centering
// @height 340
// @caption Drag left and right to move from raw embeddings (0) to centered embeddings (1). Watch the ocean query flip to rank first.
function sketch(p, size) {
  var alpha = 0.0;
  var names = ["sunset", "bicycle", "ocean"];
  var imgRaw = [[0.67, 0.74], [0.22, 0.98], [-0.15, 0.99]];
  var txtRaw = [[0.62, -0.78], [0.20, -0.98], [-0.12, -0.99]];
  var qIdx = 2;
  function meanVec(arr) {
    var mx = 0, my = 0;
    for (var i = 0; i < arr.length; i++) { mx += arr[i][0]; my += arr[i][1]; }
    return [mx / arr.length, my / arr.length];
  }
  function norm(v) {
    var len = Math.sqrt(v[0] * v[0] + v[1] * v[1]) || 1;
    return [v[0] / len, v[1] / len];
  }
  var imgMean = meanVec(imgRaw);
  var txtMean = meanVec(txtRaw);
  function shift(v, m, a) { return norm([v[0] - a * m[0], v[1] - a * m[1]]); }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateAlpha() {
    alpha = Math.max(0, Math.min(1, p.mouseX / p.width));
  }
  p.mousePressed = function () { updateAlpha(); };
  p.mouseDragged = function () { updateAlpha(); return false; };
  p.draw = function () {
    p.background(250, 250, 251);
    var W = p.width, H = p.height;
    var cx = Math.min(W * 0.28, 175), cy = H * 0.50;
    var rad = Math.min(cx - 38, H * 0.34);
    p.noFill(); p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.circle(cx, cy, rad * 2);
    p.line(cx - rad - 10, cy, cx + rad + 10, cy);
    p.line(cx, cy - rad - 10, cx, cy + rad + 10);
    var q = shift(txtRaw[qIdx], txtMean, alpha);
    var imgs = [], sims = [];
    for (var i = 0; i < imgRaw.length; i++) {
      var v = shift(imgRaw[i], imgMean, alpha);
      imgs.push(v);
      sims.push(q[0] * v[0] + q[1] * v[1]);
    }
    var best = 0;
    for (i = 1; i < sims.length; i++) { if (sims[i] > sims[best]) best = i; }
    // Query arrow (signal)
    var qx = cx + q[0] * rad, qy = cy - q[1] * rad;
    p.stroke(255, 79, 31); p.strokeWeight(2.5);
    p.line(cx, cy, qx, qy);
    p.noStroke(); p.fill(255, 79, 31);
    p.circle(qx, qy, 10);
    p.textSize(13); p.textAlign(p.LEFT, p.CENTER);
    p.text("query: ocean", cx - rad, 22);
    // Candidate dots
    for (i = 0; i < imgs.length; i++) {
      var dx = cx + imgs[i][0] * rad, dy = cy - imgs[i][1] * rad;
      p.stroke(i === best ? 14 : 36, i === best ? 140 : 70, i === best ? 122 : 216);
      p.strokeWeight(1.5);
      p.line(cx, cy, dx, dy);
      p.noStroke();
      p.fill(i === best ? 14 : 36, i === best ? 140 : 70, i === best ? 122 : 216);
      p.circle(dx, dy, i === best ? 12 : 9);
      p.fill(20, 24, 31);
      p.textAlign(imgs[i][0] >= 0 ? p.LEFT : p.RIGHT, p.BOTTOM);
      p.text(names[i], dx + (imgs[i][0] >= 0 ? 7 : -7), dy - 6);
    }
    // Right side cosine similarity bars
    var bx0 = cx + rad + 52;
    var barMax = Math.max(80, (W - bx0 - 70) / 2);
    var zeroX = bx0 + barMax;
    p.fill(20, 24, 31); p.textAlign(p.LEFT, p.CENTER);
    p.text("Centering alpha = " + alpha.toFixed(2), bx0, 22);
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(zeroX, 58, zeroX, 240);
    for (i = 0; i < names.length; i++) {
      var y = 78 + i * 56;
      p.noStroke(); p.fill(110, 118, 129);
      p.textAlign(p.LEFT, p.BOTTOM);
      p.text(names[i] + (i === best ? " (top 1)" : ""), bx0, y - 4);
      p.fill(20, 24, 31, 30);
      p.rect(bx0, y, barMax * 2, 18);
      var w = sims[i] * barMax;
      p.fill(i === best ? 14 : 36, i === best ? 140 : 70, i === best ? 122 : 216);
      if (w >= 0) { p.rect(zeroX, y, w, 18); } else { p.rect(zeroX + w, y, -w, 18); }
      p.fill(20, 24, 31); p.textAlign(p.LEFT, p.CENTER);
      p.text(sims[i].toFixed(2), bx0 + barMax * 2 + 8, y + 9);
    }
    p.fill(110, 118, 129); p.textAlign(p.LEFT, p.CENTER);
    p.text("Cosine similarity (-1 to +1)", bx0, 260);
    // Slider bar
    var sy = H - 28;
    p.stroke(20, 24, 31, 30); p.strokeWeight(4);
    p.line(24, sy, W - 24, sy);
    var knob = 24 + alpha * (W - 48);
    p.noStroke(); p.fill(255, 79, 31);
    p.circle(knob, sy, 12);
    p.fill(110, 118, 129); p.textAlign(p.LEFT, p.BOTTOM);
    p.text("raw", 24, sy - 8);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("centered", W - 24, sy - 8);
  };
}
```

## The idea

A multimodal retriever uses separate encoders for each modality, such as a vision encoder for images and a text encoder for captions. This setup is a bi-encoder. You embed every image in the catalog once offline and store the vectors in an index. At query time, you embed the user's text once and compare it against every stored vector.

Because the encoders start from different initialisations and process very different inputs, their outputs rarely mix evenly across the unit sphere. Instead, image vectors cluster inside one cone and text vectors cluster inside another. That linear offset is the modality gap. Cross-modal dot products often look negative or tightly compressed even when a pair matches.

One simple post-processing fix needs no retraining: subtract each modality's average vector from its own embeddings, then scale every vector back to length 1. That removes the constant shift between the two cones so rankings reflect relative differences within each modality.

Search quality is commonly measured with Recall@K, the fraction of queries whose true matching item lands in the top $K$ results. Composed queries also work in the same space by averaging a reference image vector and a text modifier vector, then normalising the result.

## The formulas

Cosine similarity compares the direction of two vectors $\mathbf{q}$ and $\mathbf{d}$:

$$
s(\mathbf{q}, \mathbf{d}) = \frac{\mathbf{q}^{\top}\mathbf{d}}{\|\mathbf{q}\|_2 \|\mathbf{d}\|_2}
$$

Here $\mathbf{q}$ is the query vector, $\mathbf{d}$ is a candidate vector, and $\|\cdot\|_2$ is Euclidean length. When both vectors are already unit length, the denominator is 1 and cosine similarity reduces to a dot product.

Modality-mean centering transforms each embedding $\mathbf{x}_m$ from modality $m$ using the average vector $\boldsymbol{\mu}_m$ of that modality:

$$
\tilde{\mathbf{x}}_m = \frac{\mathbf{x}_m - \boldsymbol{\mu}_m}{\|\mathbf{x}_m - \boldsymbol{\mu}_m\|_2}
$$

Here $\tilde{\mathbf{x}}_m$ is the centered unit embedding.

Retrieval accuracy across $Q$ queries is summarised by Recall@K:

$$
\text{Recall@}K = \frac{1}{Q} \sum_{i=1}^{Q} \mathbb{I}\!\left[\text{rank}_i \le K\right]
$$

Here $\text{rank}_i$ is the 1-based position of query $i$'s true match in the sorted results, and $\mathbb{I}[\cdot]$ equals 1 if the condition holds and 0 otherwise.

## The worked example

Consider three illustrative paired items (sunset, bicycle, ocean) in 3D. Raw image vectors point toward $+z$ while raw text vectors point toward $-z$, creating an artificial modality gap:

| Item | Raw image vector | Raw text vector |
|---|---|---|
| sunset | (0.85, 0.25, 0.90) | (0.95, 0.20, -0.55) |
| bicycle | (0.10, 0.90, 0.95) | (0.20, 0.85, -0.60) |
| ocean | (0.25, 0.15, 1.15) | (0.20, 0.10, -0.95) |

First, normalise every vector to length 1. For example, the raw ocean image becomes $(0.211, 0.126, 0.969)$ and the ocean text becomes $(0.205, 0.102, -0.973)$. Computing text-to-image cosine similarities gives:

| Query \ Image | sunset | bicycle | ocean | True rank |
|---|---|---|---|---|
| sunset | 0.257 | -0.169 | -0.276 | 1 |
| bicycle | -0.118 | 0.155 | -0.408 | 1 |
| ocean | -0.535 | -0.619 | -0.887 | 3 |

The query "ocean" ranks the ocean image last (-0.887), behind sunset (-0.535) and bicycle (-0.619). Across all three queries, Recall@1 is 0.667 and Recall@2 is also 0.667.

Next, measure the gap using the modality means. The mean unit image vector is $(0.320, 0.337, 0.802)$ and the mean unit text vector is $(0.415, 0.361, -0.678)$. The cosine similarity between those two mean vectors is -0.357, confirming they point into opposing hemispheres.

Subtracting each modality's own mean and renormalising yields a new similarity matrix:

| Query \ Image | sunset | bicycle | ocean | True rank |
|---|---|---|---|---|
| sunset | 0.823 | -0.839 | 0.146 | 1 |
| bicycle | -0.763 | 0.911 | -0.335 | 1 |
| ocean | -0.068 | -0.083 | 0.215 | 1 |

Every query now ranks its matching image first. The ocean pair moves from -0.887 to 0.215, and both Recall@1 and Recall@2 rise to 1.000.

You can also fuse two modalities into one query. Taking half of the centered bicycle image vector $(-0.563, 0.806, -0.180)$ plus half of the centered ocean text vector $(-0.471, -0.581, -0.664)$, then renormalising, gives $(-0.764, 0.167, -0.623)$. Its similarities to sunset, bicycle and ocean are -0.609, 0.677 and -0.193, pulling ocean closer while keeping bicycle near the top.

## Code

This script reproduces every vector, similarity score, rank and Recall@K value above.

```python
import numpy as np

raw_img = np.array([
    [0.85, 0.25, 0.90],   # sunset
    [0.10, 0.90, 0.95],   # bicycle
    [0.25, 0.15, 1.15],   # ocean
])
raw_txt = np.array([
    [0.95, 0.20, -0.55],  # sunset
    [0.20, 0.85, -0.60],  # bicycle
    [0.20, 0.10, -0.95],  # ocean
])

def l2_norm(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)

def evaluate(img_emb, txt_emb, label):
    sims = txt_emb @ img_emb.T
    ranks = []
    for i in range(len(sims)):
        order = np.argsort(-sims[i])
        ranks.append(int(np.where(order == i)[0][0]) + 1)
    r1 = float(np.mean([r <= 1 for r in ranks]))
    r2 = float(np.mean([r <= 2 for r in ranks]))
    print(f"=== {label} ===")
    print(np.round(sims, 3))
    print("ranks:", ranks, f"Recall@1={r1:.3f}, Recall@2={r2:.3f}")

img_u = l2_norm(raw_img)
txt_u = l2_norm(raw_txt)
evaluate(img_u, txt_u, "Raw unit embeddings")

img_mean = img_u.mean(axis=0, keepdims=True)
txt_mean = txt_u.mean(axis=0, keepdims=True)
gap_cos = float(((img_mean / np.linalg.norm(img_mean)) @ (txt_mean / np.linalg.norm(txt_mean)).T).item())
print("mean(img_u):", np.round(img_mean[0], 3))
print("mean(txt_u):", np.round(txt_mean[0], 3))
print("cosine(mean_img, mean_txt):", round(gap_cos, 3))

img_c = l2_norm(img_u - img_mean)
txt_c = l2_norm(txt_u - txt_mean)
evaluate(img_c, txt_c, "Centered unit embeddings")

q_comp = 0.5 * img_c[1] + 0.5 * txt_c[2]
q_comp = q_comp / np.linalg.norm(q_comp)
print("composed query:", np.round(q_comp, 3))
print("composed sims [sunset, bicycle, ocean]:", np.round(img_c @ q_comp, 3))
```

## Where this shows up in LLMs

Contrastive encoders such as CLIP (Radford et al., "Learning Transferable Visual Models From Natural Language Supervision", 2021) made shared image-text spaces standard for zero-shot classification and cross-modal search. In multimodal retrieval-augmented generation, a retriever first pulls relevant slide images, charts or document pages using cosine similarity, then passes those top-$K$ images to a vision-language model to answer the user's question.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does a bi-encoder index scale well for cross-modal search?",
      "options": [
        "It replaces all images with captions during training",
        "It skips cosine similarity and compares raw pixels",
        "It embeds catalog items once offline and only embeds the query at search time",
        "It forces every vector to have exact integer entries"
      ],
      "answer": 2,
      "explain": "Precomputing and storing item embeddings turns search into fast vector comparisons against one new query embedding. Raw pixels cannot be compared directly across modalities."
    },
    {
      "q": "In the worked example, what happened to the 'ocean' query after modality-mean centering?",
      "options": [
        "Its true match moved from rank 3 (-0.887) to rank 1 (0.215)",
        "Its score stayed at -0.887 because centering only changes text length",
        "Its true match dropped from rank 1 to rank 3",
        "Recall@2 dropped from 1.000 to 0.667"
      ],
      "answer": 0,
      "explain": "Before centering, the opposing z-bias made the ocean pair score -0.887 (rank 3). Removing each modality's mean raised it to 0.215 and lifted Recall@1 to 1.000."
    },
    {
      "q": "What geometric issue causes raw cross-modal cosine similarities to look compressed or negative?",
      "options": [
        "Recall@K division by zero",
        "Sequence padding inside the text encoder",
        "Floating-point overflow in the dot product",
        "The modality gap, where each encoder occupies a separate cone on the unit sphere"
      ],
      "answer": 3,
      "explain": "Separate encoders tend to map images and text into distinct cones rather than mixing them uniformly. Centering subtracts each cone's average direction without retraining."
    },
    {
      "q": "A query combines 0.5 times a centered image vector and 0.5 times a centered text vector. What should happen before taking dot products with unit image vectors?",
      "options": [
        "Drop the negative coordinates",
        "Normalise the combined vector to unit length",
        "Multiply the image vector by the number of queries Q",
        "Add the raw modality means back in"
      ],
      "answer": 1,
      "explain": "Adding two unit vectors does not generally produce a unit vector. Normalising keeps dot products equal to cosine similarity and prevents composed queries from changing scale."
    }
  ]
}
```
