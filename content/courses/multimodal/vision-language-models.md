---
title: "Vision-language models"
summary: "A vision encoder turns an image into patch vectors, projects them to text width, and feeds them into a language model."
---

A text-only language model can only read token embeddings from its vocabulary table. A photo has no words in it, only a grid of pixel intensities. The design question for a vision-language model is how to connect a vision encoder to a language model so that both text and image details live in the same sequence.

Read the diagram from left to right. The image is split into patches and passed through a vision encoder. An optional merge step reduces the number of visual vectors, and a projection layer maps them to the width the language model expects. Those visual tokens are then placed in the same sequence as the embedded prompt text.

```mermaid
flowchart LR
    IMG["Image (H x W)"] --> PATCH["Patch grid"]
    PATCH --> ENC["Vision encoder (d_v)"]
    ENC --> MERGE["Optional merge"]
    MERGE --> PROJ["Projector (d_v to d_text)"]
    TXT["Prompt text"] --> EMB["Text embeddings (d_text)"]
    PROJ --> CAT["Shared token sequence"]
    EMB --> CAT
    CAT --> LLM["Language model"]
    LLM --> OUT["Generated text"]
```

## The idea

Most modern vision-language models reuse two components that were trained separately. First, a vision encoder (often a vision transformer, as in the earlier lesson) turns an image into a list of patch vectors. Second, a decoder-only language model reads a sequence of vectors and predicts the next text token.

The two models usually have different widths. The vision encoder might output vectors of length $d_v$, while the language model expects vectors of length $d_{\text{text}}$. A **projection layer** bridges that gap. In its simplest form, it is a single learned matrix (a linear layer), as used in *Visual Instruction Tuning* (Liu et al., 2023). Other designs use a small two-layer network or a cross-attention resampler that compresses many patch vectors into a fixed, shorter list.

After projection, each visual vector sits directly inside the language model's input sequence alongside the text embeddings. These projected vectors are called **visual tokens**. Inside the transformer, the same self-attention layers relate words in the prompt to regions in the picture. During training, the projector learns to align visual features with the language model's embedding space, and the language model may be kept frozen at first or fine-tuned later.

Images take up far more context than short prompts. A single photograph produces hundreds of patches, whereas a question might be a dozen words. To lower memory and compute cost, many systems apply **spatial token merging**: they group each $r \times r$ block of neighbouring patch vectors and combine them into one visual token before projection. Merging shrinks the sequence length by a factor of $r^2$, at the price of coarser spatial detail for small text or fine objects.

## The formula

For an image resized to height $H$ and width $W$ with non-overlapping square patches of side $P$, and spatial merging factor $r$ (with $r = 1$ meaning no merging):

$$
N_{\text{raw}} = \frac{H}{P} \cdot \frac{W}{P}, \qquad N_{\text{vis}} = \frac{N_{\text{raw}}}{r^2}, \qquad L_{\text{total}} = N_{\text{vis}} + L_{\text{text}}
$$

Here $N_{\text{raw}}$ is the number of patches from the vision encoder, $N_{\text{vis}}$ is the number of visual tokens handed to the language model, and $L_{\text{text}}$ is the number of prompt tokens. For the projection itself:

$$
Z = V W
$$

Here $V$ holds the visual vectors as rows with shape $(N_{\text{vis}}, d_v)$, $W$ is the learned projection matrix with shape $(d_v, d_{\text{text}})$, and $Z$ holds the projected visual tokens with shape $(N_{\text{vis}}, d_{\text{text}})$. Without a bias term, $W$ has $d_v \cdot d_{\text{text}}$ parameters.

## The worked example

Use illustrative dimensions common in small vision-language setups. Suppose an image is resized to $H = 336$ by $W = 336$ pixels and cut into $P = 14$ by $14$ patches. The vision encoder has width $d_v = 1024$, the language model has width $d_{\text{text}} = 4096$, and the text prompt takes $L_{\text{text}} = 12$ tokens.

| Setting | Patch grid | Visual tokens $N_{\text{vis}}$ | Total tokens $L_{\text{total}}$ | Visual share | Attention entries $L_{\text{total}}^2$ |
|---|---|---|---|---|---|
| No merge ($r = 1$) | $24 \times 24$ | 576 | 588 | 0.98 | 345,744 |
| $2 \times 2$ merge ($r = 2$) | $24 \times 24$ | 144 | 156 | 0.923 | 24,336 |

Step by step:

- **Raw patches.** Along each side there are $336 / 14 = 24$ patches, giving $N_{\text{raw}} = 24 \times 24 = 576$ visual vectors.
- **Projector size.** A bias-free linear matrix $W$ of shape $(1024, 4096)$ has $1024 \times 4096 = 4{,}194{,}304$ parameters. Compared with a multi-billion-parameter language model, the connector is tiny.
- **Without merging ($r = 1$).** Adding the 12 prompt tokens gives $576 + 12 = 588$ tokens. Visual tokens make up $576 / 588 \approx 0.98$ of the input. The self-attention score matrix has $588^2 = 345{,}744$ entries.
- **With $2 \times 2$ merging ($r = 2$).** Four neighbouring patches merge into one token, so $N_{\text{vis}} = 576 / 4 = 144$. Total length drops to $144 + 12 = 156$ tokens, where visual tokens are $144 / 156 \approx 0.923$ of the sequence. The score matrix shrinks to $156^2 = 24{,}336$ entries, which is $345{,}744 / 24{,}336 \approx 14.21$ times smaller.
- **High-resolution tiling.** A larger image split into four $336 \times 336$ crops plus one overview thumbnail produces 5 tiles: $5 \times 576 = 2{,}880$ visual tokens unmerged, or $5 \times 144 = 720$ visual tokens after $2 \times 2$ merging.

To see the projection math directly on tiny illustrative numbers, take 2 visual vectors of width $d_v = 3$ and project them to width $d_{\text{text}} = 4$:

$$
V = \begin{bmatrix} 1.0 & 2.0 & -1.0 \\ 0.0 & 1.0 & 2.0 \end{bmatrix}, \quad
W = \begin{bmatrix} 0.5 & 0.0 & 1.0 & -0.5 \\ 1.0 & -1.0 & 0.0 & 0.5 \\ 0.0 & 0.5 & 1.0 & 1.0 \end{bmatrix}
$$

The first row of $V$ dotted with the four columns of $W$ gives $[2.5, -2.5, 0.0, -0.5]$. The second row gives $[1.0, 0.0, 2.0, 2.5]$. The output $Z$ has shape $(2, 4)$, matching the language model width.

## Code

This block reproduces every count, ratio, and the tiny matrix projection above.

```python
import numpy as np

H, W_img, P = 336, 336, 14
d_v, d_text = 1024, 4096
text_tokens = 12

grid = H // P
raw_tokens = grid * (W_img // P)
proj_params = d_v * d_text
print("grid side:", grid, "raw tokens:", raw_tokens)
print("projector params (no bias):", proj_params)

results = {}
for r in (1, 2):
    vis = raw_tokens // (r * r)
    total = vis + text_tokens
    share = round(vis / total, 3)
    attn = total * total
    results[r] = attn
    print(f"r={r}: vis={vis}, total={total}, share={share}, attn={attn}")

print("attention ratio (r=1 / r=2):", round(results[1] / results[2], 2))

tiles = 5
print("5 tiles unmerged:", tiles * raw_tokens)
print("5 tiles 2x2 merged:", tiles * (raw_tokens // 4))

# Tiny illustrative projection from d_v = 3 to d_text = 4
V = np.array([[1.0, 2.0, -1.0],
              [0.0, 1.0, 2.0]])
W = np.array([[0.5, 0.0, 1.0, -0.5],
              [1.0, -1.0, 0.0, 0.5],
              [0.0, 0.5, 1.0, 1.0]])
Z = V @ W
print("Z shape:", Z.shape)
print("Z:", Z.tolist())
```

The output prints `grid side: 24 raw tokens: 576`, `projector params (no bias): 4194304`, `r=1: vis=576, total=588, share=0.98, attn=345744`, `r=2: vis=144, total=156, share=0.923, attn=24336`, `attention ratio (r=1 / r=2): 14.21`, `5 tiles unmerged: 2880`, `5 tiles 2x2 merged: 720`, `Z shape: (2, 4)`, and `Z: [[2.5, -2.5, 0.0, -0.5], [1.0, 0.0, 2.0, 2.5]]`.

## Where this shows up in LLMs

Production multimodal assistants rely on this connector pattern (or native patch embedding directly inside the transformer) so one decoder handles documents, charts, screenshots, and conversation together. Token merging and tiling let models stay within fixed context budgets on low-detail photos while spending extra tokens when fine text matters.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does a vision-language model place a projection layer between the vision encoder and the language model?",
      "options": [
        "To compress RGB pixels into grayscale values",
        "To replace self-attention inside the language model",
        "To map vision encoder vectors to the language model's embedding width and space",
        "To count how many objects appear in the image"
      ],
      "answer": 2,
      "explain": "The vision encoder and language model usually have different vector widths and separate learned spaces. The projector maps visual vectors into the width and space the decoder expects."
    },
    {
      "q": "In the 336 by 336 worked example with 14 by 14 patches and no merging, how many visual tokens enter the language model?",
      "options": [
        "576",
        "144",
        "588",
        "24"
      ],
      "answer": 0,
      "explain": "There are 24 patches along each side, and 24 times 24 is 576 visual tokens. The number 588 includes the 12 prompt tokens, and 144 is the count after 2 by 2 merging."
    },
    {
      "q": "When 2 by 2 merging shrinks the sequence from 588 tokens to 156 tokens, how does the self-attention score matrix change?",
      "options": [
        "It stays the same size",
        "It shrinks by a factor of 2",
        "It shrinks by a factor of 4",
        "It shrinks by about 14.21 times"
      ],
      "answer": 3,
      "explain": "The score matrix grows with sequence length squared, so 588 squared (345,744) divided by 156 squared (24,336) is about 14.21. Dividing by 4 only counts the reduction in visual tokens, not the quadratic attention cost."
    },
    {
      "q": "A bias-free linear projector maps 1024-dimensional visual vectors to 4096-dimensional text vectors. How many parameters does it contain?",
      "options": [
        "5,120",
        "4,194,304",
        "16,777,216",
        "1,048,576"
      ],
      "answer": 1,
      "explain": "A linear matrix of shape (1024, 4096) has 1024 times 4096 entries, which equals 4,194,304 parameters. The option 5,120 adds the dimensions instead of multiplying them."
    }
  ]
}
```
