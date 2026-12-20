---
title: "An Image is Worth 16x16 Words (ViT)"
summary: "Dosovitskiy et al. (2020) showed that splitting an image into fixed patches lets a plain transformer encoder handle vision without convolutions."
---

Dosovitskiy, Beyer, Kolesnikov and colleagues, "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale" (2020). For years, computer vision relied on convolutional neural networks (CNNs), while transformers reshaped NLP. Attempts to mix attention with vision usually kept convolutional stems or custom local attention patterns. This paper asked what happens if you feed image patches straight into an almost unchanged transformer encoder.

## The problem

Running standard self-attention directly on raw pixels is impractical. A modest $224 \times 224$ image contains `50,176` pixels. A full attention score matrix over every pair of pixels would need $50{,}176^2$, over `2.5 billion` entries per head and per layer.

CNNs avoid that cost by sliding small local filters across the image. That gives them useful built-in assumptions (inductive biases) such as locality and translation equivariance, yet it also ties architectures closely to 2D grids instead of sharing the general transformer backbone used for text.

## The contribution

The authors introduced the **Vision Transformer (ViT)**, which treats an image as a short sequence of non-overlapping square patches:

- Slice the image into fixed $P \times P$ patches, flatten each patch into a vector, and project it linearly to width $D$.
- Prepend a learnable `[class]` embedding (borrowed from BERT) and add learnable 1D position embeddings.
- Pass the resulting token sequence through a standard transformer encoder, then apply a classification head to the final `[class]` token output.

The paper's key empirical finding is a data-scale tradeoff. When trained only on a mid-sized dataset such as ImageNet-1k, ViT lacks CNN inductive biases and trails comparably sized ResNets. When pretrained on much larger image datasets and then fine-tuned, ViT matches or surpasses strong CNN baselines at lower pretraining compute.

## The method

Drag left and right in the sketch below to switch the patch size $P$ for a $224 \times 224$ image among `8`, `16`, `32`, and `56`. Watch how the patch grid gets coarser while the sequence length and the quadratic attention matrix size shrink dramatically.

```p5
// @title How patch size trades detail for sequence length
// @height 340
// @caption Drag left and right (or press left/right arrows) to switch patch size P on a 224 x 224 image.
function sketch(p, size) {
  var choices = [8, 16, 32, 56];
  var idx = 1; // P = 16
  var H = 224;
  var C = 3;
  function inside() { return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height; }
  function setIdx(mx) {
    var t = p.constrain(p.map(mx, 24, p.width - 24, 0, choices.length - 0.01), 0, choices.length - 0.01);
    idx = Math.floor(t);
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { if (inside()) setIdx(p.mouseX); };
  p.mouseDragged = function () { if (inside()) setIdx(p.mouseX); };
  p.keyPressed = function () {
    if (!inside()) return;
    if (p.keyCode === p.LEFT_ARROW) { idx = Math.max(0, idx - 1); return false; }
    if (p.keyCode === p.RIGHT_ARROW) { idx = Math.min(choices.length - 1, idx + 1); return false; }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var P = choices[idx];
    var grid = H / P;
    var N = grid * grid;
    var seq = N + 1;
    var flat = P * P * C;
    var attn = seq * seq;

    // Draw image grid on the left
    var side = Math.min(224, p.width * 0.42);
    var gx = 28;
    var gy = 54;
    var cell = side / grid;

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.fill(250, 250, 251);
    p.rect(gx, gy, side, side);

    // Highlight one example patch in signal orange and a neighbour in teal
    for (var r = 0; r < grid; r++) {
      for (var c = 0; c < grid; c++) {
        var px = gx + c * cell;
        var py = gy + r * cell;
        if (r === Math.floor(grid / 3) && c === Math.floor(grid / 3)) {
          p.fill(255, 79, 31);
        } else if (r === Math.floor(grid / 2) && c === Math.floor(grid / 2)) {
          p.fill(14, 140, 122);
        } else {
          p.fill(250, 250, 251);
        }
        p.stroke(36, 70, 216);
        p.strokeWeight(grid > 16 ? 0.5 : 1);
        p.rect(px, py, cell, cell);
      }
    }

    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("224 x 224 image, P = " + P + " (" + grid + " x " + grid + " grid)", gx, gy - 10);

    // Readouts on the right
    var rx = gx + side + 32;
    var ry = gy + 12;
    p.textAlign(p.LEFT, p.TOP);
    p.fill(36, 70, 216);
    p.text("Patches N = " + N, rx, ry);
    p.fill(20, 24, 31);
    p.text("With [class] token: seq = " + seq, rx, ry + 28);
    p.text("Flattened patch dim (P*P*3): " + flat, rx, ry + 56);
    p.fill(255, 79, 31);
    p.text("Attention entries (seq^2): " + attn.toLocaleString(), rx, ry + 84);

    // Relative bar for attention entries (log scaled for visibility)
    var barMax = Math.max(80, p.width - rx - 28);
    var logFrac = Math.log(attn) / Math.log(785 * 785);
    p.fill(20, 24, 31, 30);
    p.rect(rx, ry + 116, barMax, 18, 4);
    p.fill(255, 79, 31);
    p.rect(rx, ry + 116, barMax * logFrac, 18, 4);

    p.fill(110, 118, 129);
    p.text("Relative cost bar (log scale)", rx, ry + 140);
    p.text("Orange = 1 patch token", rx, ry + 174);
    p.text("Drag horizontally or press arrow keys", gx, p.height - 26);
  };
}
```

Given an input image $\mathbf{x} \in \mathbb{R}^{H \times W \times C}$ and patch size $P$, split it into $N = HW / P^2$ flattened patches $\mathbf{x}_p^i \in \mathbb{R}^{P^2 C}$. The initial sequence entering the transformer encoder is:

$$
\mathbf{z}_0 = \left[\mathbf{x}_{\text{class}};\; \mathbf{x}_p^1 \mathbf{E};\; \mathbf{x}_p^2 \mathbf{E};\; \dots;\; \mathbf{x}_p^N \mathbf{E}\right] + \mathbf{E}_{\text{pos}}
$$

Here $\mathbf{E} \in \mathbb{R}^{(P^2 C) \times D}$ is the linear patch projection matrix, $\mathbf{x}_{\text{class}} \in \mathbb{R}^D$ is the learnable classification token, and $\mathbf{E}_{\text{pos}} \in \mathbb{R}^{(N+1) \times D}$ is the learnable 1D position embedding matrix.

## The worked example

Use the standard ViT-Base input settings: image size $224 \times 224 \times 3$ ($C = 3$ RGB channels), patch size $P = 16$, and model width $D = 768$.

1. **Number of patches.** Divide each spatial side by `16`: $224 / 16 = 14$. So the grid is `14 x 14`, giving $N = 196$ patches.
2. **Sequence length.** Prepend the `[class]` token: $196 + 1 = 197$ tokens.
3. **Flattened patch vector.** Each patch holds $16 \times 16 \times 3 = 768$ numbers.
4. **Patch projection parameters.** The linear layer maps `768` inputs to `768` outputs with a bias: $768 \times 768 + 768 = 590{,}592$ parameters.
5. **Position embedding parameters.** One vector of length `768` for each of the `197` positions: $197 \times 768 = 151{,}296$ parameters.
6. **Self-attention matrix entries per head.** $197^2 = 38{,}809$ scores.

Now compare across patch sizes for the exact same $224 \times 224 \times 3$ image and width $D = 768$:

| Patch size $P$ | Grid | Patches $N$ | Sequence $N + 1$ | Flattened dim | Projection params | Position params | Attention entries $(N+1)^2$ |
|---|---|---|---|---|---|---|---|
| 8 | 28x28 | 784 | 785 | 192 | 148,224 | 602,880 | 616,225 |
| 16 | 14x14 | 196 | 197 | 768 | 590,592 | 151,296 | 38,809 |
| 32 | 7x7 | 49 | 50 | 3,072 | 2,360,064 | 38,400 | 2,500 |
| 56 | 4x4 | 16 | 17 | 9,408 | 7,226,112 | 13,056 | 289 |

Halving the patch size from `16` to `8` multiplies the attention matrix size by `15.878x` (`616,225 / 38,809`). Doubling from `16` to `32` shrinks it by `15.524x` (`38,809 / 2,500`).

## Try it in Python

This NumPy script verifies the full parameter table and actually patchifies, projects, prepends `[class]`, and adds position embeddings to a dummy `(224, 224, 3)` image.

```python
import numpy as np

H, W, C = 224, 224, 3
D = 768

print(f"image shape: ({H}, {W}, {C})")
print(f"model width D: {D}")
for P in [8, 16, 32, 56]:
    grid = H // P
    N = grid * grid
    seq_len = N + 1
    flat_dim = P * P * C
    proj_params = flat_dim * D + D
    pos_params = seq_len * D
    attn_entries = seq_len * seq_len
    print(
        f"P={P:>2d}: grid={grid:>2d}x{grid:>2d}, N={N:>3d}, seq={seq_len:>3d}, "
        f"flat={flat_dim:>4d}, proj={proj_params:>7d}, pos={pos_params:>6d}, "
        f"attn={attn_entries:>6d}"
    )

rng = np.random.default_rng(0)
P = 16
img = rng.standard_normal((H, W, C)).astype(np.float32)
grid = H // P
patches = img.reshape(grid, P, grid, P, C).transpose(0, 2, 1, 3, 4).reshape(grid * grid, P * P * C)
E = rng.standard_normal((P * P * C, D)).astype(np.float32)
b = np.zeros(D, dtype=np.float32)
cls_token = rng.standard_normal((1, D)).astype(np.float32)
pos_embed = rng.standard_normal((grid * grid + 1, D)).astype(np.float32)

projected = patches @ E + b
tokens = np.concatenate([cls_token, projected], axis=0)
z0 = tokens + pos_embed

print("patches:", patches.shape)
print("projected:", projected.shape)
print("with [class] token:", tokens.shape)
print("z0 (ready for encoder):", z0.shape)
print("attn ratio P=8 / P=16:", round((785**2) / (197**2), 3))
print("attn ratio P=16 / P=32:", round((197**2) / (50**2), 3))
```

## What to reproduce

To build a miniature ViT experiment on a single GPU or CPU:

1. **Downsize the input.** Use small images (such as `32 x 32 x 3`) with patch size `P = 4`, giving `8 x 8 = 64` patches (`seq_len = 65`).
2. **Verify shapes first.** Confirm that reshaping into patches preserves every pixel by reversing the reshape and asserting equality with the original image array.
3. **Train a small encoder.** Use 4 to 6 transformer encoder layers with width `D = 128` or `256` and compare test accuracy with a small CNN on the same data budget.
4. **Visualize position embeddings.** Compute cosine similarity between each patch's learned position embedding and all others; after training, nearby patches should show higher similarity in a 2D grid pattern.

## Where the paper stops

Because ViT replaces convolutions with global patch attention, it is data-hungry when trained from scratch without strong regularization or augmentation. It also produces one fixed representation grid tailored to image-level classification; dense tasks such as object detection or pixel-level segmentation require extra decoders or hierarchical variants.

Finally, 1D learned position embeddings are tied to the training resolution. Moving from $224 \times 224$ to a higher resolution requires interpolating the learned 2D grid of position vectors before fine-tuning.

### Where this shows up in LLMs

Modern multimodal LLMs commonly use a ViT-style vision encoder to turn images into a sequence of patch embeddings. A small projector maps those patch vectors straight into the language model's token embedding space, so the LLM reads images the same way it reads words.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "For a 224 x 224 x 3 image with patch size P = 16, how many tokens enter the ViT encoder after prepending the [class] token?",
      "options": [
        "196 tokens",
        "197 tokens",
        "768 tokens",
        "225 tokens"
      ],
      "answer": 1,
      "explain": "224 / 16 is 14, giving 14 x 14 = 196 image patches. Adding the single learnable [class] token brings the sequence length to 197."
    },
    {
      "q": "Roughly how much larger is the self-attention score matrix when switching from P = 16 to P = 8 on a 224 x 224 image?",
      "options": [
        "About 2x larger",
        "About 4x larger",
        "About 8x larger",
        "About 16x larger"
      ],
      "answer": 3,
      "explain": "Halving P quadruples the number of patches from 196 to 784. Because self-attention scales quadratically with sequence length, (785 / 197)^2 is about 15.878x."
    },
    {
      "q": "What did Dosovitskiy et al. (2020) find when training ViT on a mid-sized dataset alone compared with large-scale pretraining?",
      "options": [
        "Without large-scale pretraining, ViT underperforms similarly sized CNNs because it lacks built-in locality and translation equivariance",
        "ViT always beats CNNs even with 100 images",
        "ViT stops working when pretrained on large datasets",
        "ViT can only process grayscale images"
      ],
      "answer": 0,
      "explain": "Transformers learn spatial structure from data rather than hard-coding it with convolutions, so they need more pretraining data to pull ahead."
    }
  ]
}
```
