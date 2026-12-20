---
title: "Project: build a multimodal embedding search"
summary: "Project images and text into a shared unit-norm space, rank cross-modal matches by cosine similarity, and score alignment with symmetric InfoNCE loss."
---

Keyword search only sees words, and a text-only embedding model only sees text. To match a photo with a caption such as "bright ice ridge", both inputs must land in the same vector space where matching pairs point in similar directions. This project builds that dual-encoder search and alignment scorer from scratch with NumPy, then verifies every score against a hand-calculated table.

## What you will build

A compact dual-encoder multimodal search module with two separate linear projection heads, one for image features and one for text features. It normalizes every projected vector to unit length, builds a cosine similarity matrix across all image-caption pairs, runs top-$k$ text-to-image retrieval, and computes the symmetric InfoNCE contrastive loss used in CLIP (Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, 2021).

In modern multimodal LLMs and visual search systems, a pretrained dual encoder maps images, audio, and queries into one shared index. At query time, the system encodes only the user's text once and computes fast dot products against precomputed unit-norm image vectors. The same InfoNCE objective trains the encoders to pull matching pairs together and push mismatched pairs apart.

## The design

The image branch and the text branch start in different feature spaces, meet inside a shared embedding space after linear projection and L2 normalization, and feed both retrieval and contrastive loss scoring.

```mermaid
flowchart LR
    I["image features (N x d_i)"] --> WI["project via W_img"]
    T["text features (N x d_t)"] --> WT["project via W_txt"]
    WI --> NI["L2 normalize"]
    WT --> NT["L2 normalize"]
    NI --> S["cosine similarity (N x N)"]
    NT --> S
    S --> R["top-k retrieval"]
    S --> L["symmetric InfoNCE loss"]
```

Keeping `W_img` and `W_txt` separate matters because raw visual measurements and text features do not live on the same axes or scales. Only after projection and L2 normalization do dot products measure pure angular agreement between -1 and 1.

## Step by step

1. **L2-normalize safely.** Divide each row vector by its Euclidean norm so every embedding sits on the unit hypersphere. Guard against zero vectors by raising a `ValueError` instead of returning NaN values.
2. **Project both modalities.** Multiply raw image features by $W_{\text{img}}$ and raw text features by $W_{\text{txt}}$ to land both sets in the same $d$-dimensional shared space. Normalize each output row to produce $\hat{v}_i$ for image $i$ and $\hat{t}_j$ for caption $j$.
3. **Compute the similarity matrix.** Form $S = \hat{V}\hat{T}^{\top}$. Entry $S_{i,j} = \hat{v}_i^{\top}\hat{t}_j$ is the cosine similarity between image $i$ and text $j$, bounded between $-1$ and $1$.
4. **Score symmetric InfoNCE loss.** Scale similarities by a positive temperature $\tau$, take row-wise softmax to turn each row into image-to-text probabilities, and do the same on the transposed matrix for text-to-image probabilities:
   $$\mathcal{L} = \frac{1}{2}\left(\frac{1}{N}\sum_{i=1}^{N} -\ln \frac{\exp(S_{i,i}/\tau)}{\sum_{j=1}^{N}\exp(S_{i,j}/\tau)} + \frac{1}{N}\sum_{j=1}^{N} -\ln \frac{\exp(S_{j,j}/\tau)}{\sum_{i=1}^{N}\exp(S_{i,j}/\tau)}\right)$$
   Here $N$ is the batch size, $S_{i,j}$ is the cosine similarity between image $i$ and caption $j$, and $\tau$ is the temperature parameter. Smaller $\tau$ sharpens the softmax so hard negatives carry more penalty.
5. **Run cross-modal search.** Project and normalize an unseen query vector, take its dot product with every image embedding, and return the top-$k$ highest-scoring names.
6. **Verify invariants.** Test that all embeddings have unit norm, all similarities stay inside $[-1, 1]$, every caption retrieves its paired image at rank 1, and shuffling captions drives the InfoNCE loss sharply upward.

## The worked example

Use four illustrative image-caption pairs with 3-dimensional raw features: `[warmth, edge_density, brightness]` for images and `[warm_cue, urban_cue, cool_cue]` for captions. Two separate $3 \times 2$ projection matrices map them into one 2D shared space:

- `W_img` has rows `[1.0, 0.0]`, `[-0.5, 1.0]`, and `[0.0, -0.5]`.
- `W_txt` has rows `[1.5, 0.0]`, `[-0.5, 1.2]`, and `[0.0, -0.6]`.

Projecting and normalizing each item gives these illustrative vectors:

| Item | Projected image | Image norm | Unit image $\hat{v}$ | Projected text | Text norm | Unit text $\hat{t}$ |
| --- | --- | --- | --- | --- | --- | --- |
| sunset | (2.75, -0.5) | 2.795 | (0.984, -0.179) | (3.0, -0.3) | 3.015 | (0.995, -0.1) |
| city | (-1.0, 2.5) | 2.693 | (-0.371, 0.928) | (-1.25, 2.7) | 2.975 | (-0.42, 0.907) |
| forest | (0.5, 0.75) | 0.901 | (0.555, 0.832) | (1.25, 0.6) | 1.387 | (0.902, 0.433) |
| glacier | (-0.5, -0.5) | 0.707 | (-0.707, -0.707) | (-0.25, -0.9) | 0.934 | (-0.268, -0.964) |

Taking dot products across all pairs yields the $4 \times 4$ cosine similarity matrix (rows are images, columns are captions):

| Image \ Text | sunset | city | forest | glacier |
| --- | --- | --- | --- | --- |
| sunset | 0.997 | -0.576 | 0.81 | -0.091 |
| city | -0.462 | 0.999 | 0.067 | -0.795 |
| forest | 0.469 | 0.522 | 0.86 | -0.95 |
| glacier | -0.633 | -0.345 | -0.943 | 0.871 |

Every diagonal entry is the largest in both its row and its column, so top-1 accuracy is 4 out of 4 in both directions. Now divide row `sunset` by temperature $\tau = 0.5$ to get logits `[1.994, -1.152, 1.62, -0.182]`. Taking a softmax assigns probability `0.542` to the true caption `sunset` (`0.373` to `forest`, `0.062` to `glacier`, and `0.023` to `city`). Across all four pairs, the image-to-text diagonal probabilities are `[0.542, 0.809, 0.502, 0.859]`, and the text-to-image diagonal probabilities are `[0.694, 0.668, 0.468, 0.828]`. Averaging their negative logs gives a symmetric InfoNCE loss of `0.423`. Shuffling the captions breaks alignment and drives the loss up to `2.216`.

Finally, encode an unseen query `[1.5, 1.5, 0.0]` ("warm city park"). Multiplying by `W_txt` gives `[1.5, 1.8]` (norm `2.343`). Its top-2 cosine matches are `forest` (`0.994`) and `sunset` (`0.492`).

## The code

Run the block below to project the four pairs, print the unit vectors, similarity matrix, InfoNCE loss, and unseen query hits, and verify every invariant with assertions.

```python
import numpy as np


def l2_normalize(x):
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("cannot normalize a zero vector")
    return x / norms


def softmax(logits, axis=-1):
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def clip_loss(sim_matrix, temperature):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    logits = sim_matrix / temperature
    n = logits.shape[0]
    targets = np.arange(n)
    probs_i2t = softmax(logits, axis=1)
    probs_t2i = softmax(logits.T, axis=1)
    loss_i2t = -np.mean(np.log(probs_i2t[targets, targets]))
    loss_t2i = -np.mean(np.log(probs_t2i[targets, targets]))
    return 0.5 * (loss_i2t + loss_t2i), probs_i2t, probs_t2i


def search_top_k(query_vec, bank_vecs, names, k=2):
    q = l2_normalize(query_vec)
    scores = bank_vecs @ q
    order = np.argsort(-scores)[:k]
    return [(names[i], float(scores[i])) for i in order]


names = ["sunset", "city", "forest", "glacier"]

# Illustrative 3-dim image features: [warmth, edge_density, brightness]
raw_images = np.array([
    [3.0, 0.5, 2.0],   # sunset
    [0.5, 3.0, 1.0],   # city
    [1.0, 1.0, 0.5],   # forest
    [0.0, 1.0, 3.0],   # glacier
])

# Illustrative 3-dim caption features: [warm_cue, urban_cue, cool_cue]
raw_texts = np.array([
    [2.0, 0.0, 0.5],   # "orange sky over water"
    [0.0, 2.5, 0.5],   # "tall glass towers at night"
    [1.0, 0.5, 0.0],   # "green pines along a trail"
    [0.0, 0.5, 2.5],   # "bright ice ridge"
])

# Two separate projection heads mapping each modality into one shared 2D space
W_img = np.array([
    [1.0, 0.0],
    [-0.5, 1.0],
    [0.0, -0.5],
])
W_txt = np.array([
    [1.5, 0.0],
    [-0.5, 1.2],
    [0.0, -0.6],
])

img_emb = l2_normalize(raw_images @ W_img)
txt_emb = l2_normalize(raw_texts @ W_txt)
sim = img_emb @ txt_emb.T

print("image embeddings (unit norm):")
for name, vec in zip(names, img_emb):
    print(f"  {name:>7}: {np.round(vec, 3)}")

print("text embeddings (unit norm):")
for name, vec in zip(names, txt_emb):
    print(f"  {name:>7}: {np.round(vec, 3)}")

print("cosine similarity matrix (rows=image, cols=text):")
print(np.round(sim, 3))

tau = 0.5
loss, p_i2t, p_t2i = clip_loss(sim, temperature=tau)
print(f"symmetric InfoNCE loss (tau={tau}): {round(float(loss), 3)}")
print("image-to-text diagonal probs:", np.round(np.diag(p_i2t), 3))
print("text-to-image diagonal probs:", np.round(np.diag(p_t2i), 3))

# Top-1 retrieval accuracy in both directions
i2t_top1 = np.argmax(sim, axis=1)
t2i_top1 = np.argmax(sim, axis=0)
print("i2t top-1 matches:", [names[i] for i in i2t_top1])
print("t2i top-1 matches:", [names[i] for i in t2i_top1])

# Unseen query vector in text feature space: "warm city park"
query_raw = np.array([1.5, 1.5, 0.0])
query_emb = query_raw @ W_txt
hits = search_top_k(query_emb, img_emb, names, k=2)
print("query top-2:", [(n, round(s, 3)) for n, s in hits])

# Shuffled captions should produce a much higher loss
shuffled_sim = sim[:, [2, 3, 0, 1]]
bad_loss, _, _ = clip_loss(shuffled_sim, temperature=tau)
print(f"shuffled loss (tau={tau}): {round(float(bad_loss), 3)}")

# Tests
assert img_emb.shape == (4, 2) and txt_emb.shape == (4, 2)
assert np.allclose(np.linalg.norm(img_emb, axis=1), 1.0)
assert np.allclose(np.linalg.norm(txt_emb, axis=1), 1.0)
assert np.all((sim >= -1.0001) & (sim <= 1.0001))
assert np.array_equal(i2t_top1, np.arange(4))
assert np.array_equal(t2i_top1, np.arange(4))
assert bad_loss > loss
assert np.allclose(p_i2t.sum(axis=1), 1.0)
assert np.allclose(p_t2i.sum(axis=1), 1.0)
assert hits[0][0] == "forest"

try:
    l2_normalize(np.array([0.0, 0.0]))
    assert False, "expected ValueError for zero vector"
except ValueError:
    pass

try:
    clip_loss(sim, temperature=0.0)
    assert False, "expected ValueError for non-positive temperature"
except ValueError:
    pass

print("all tests passed")
```

Notice how `search_top_k` works identically if you swap the query and bank roles to perform image-to-text search.

## Extend it

1. Add a tiny training loop that perturbs `W_img` and `W_txt` and updates them by finite-difference or analytic gradients to reduce the symmetric InfoNCE loss.
2. Add a modality-gap check that compares the average cosine similarity between same-modality pairs and cross-modality pairs.
3. Combine text-to-image cosine scores with a keyword filter over image tags to build a hybrid multimodal retriever.

## Where this shows up in LLMs

Vision-language models and multimodal RAG pipelines align images and text in a shared embedding space using this same contrastive objective and cosine similarity lookup. Normalizing vectors and tuning the temperature govern how sharply retrieval separates matching pairs from near misses.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does the encoder L2-normalize projected image and text vectors before taking their dot product?",
      "options": [
        "To remove vector length so the dot product equals cosine similarity in [-1, 1]",
        "To ensure all coordinates become positive",
        "To make the two projection matrices identical",
        "To lower the embedding dimension to 2"
      ],
      "answer": 0,
      "explain": "Without normalization, a vector with a large norm would dominate dot products regardless of direction. Dividing by Euclidean norm ensures the dot product measures angle only."
    },
    {
      "q": "In the worked example, why is the image-to-text probability for sunset (0.542) much lower than its cosine similarity (0.997)?",
      "options": [
        "Softmax divides cosine similarity by the batch size",
        "Temperature 0.5 makes the softmax assign zero weight to negative scores",
        "The forest caption also has a high similarity (0.81), so it absorbs 0.373 of the probability mass",
        "Shuffling the captions lowered the diagonal score"
      ],
      "answer": 2,
      "explain": "InfoNCE compares the matching pair against every negative in the row. Even though sunset matches almost perfectly at 0.997, forest sits close at 0.81 and claims substantial softmax mass."
    },
    {
      "q": "What happens to the symmetric InfoNCE loss when the paired captions are shuffled out of alignment?",
      "options": [
        "It stays equal to 0.423 because the set of vectors did not change",
        "It drops toward zero because off-diagonal terms are smaller",
        "It becomes negative",
        "It jumps up sharply (to 2.216 in the example) because the diagonal no longer holds the highest similarities"
      ],
      "answer": 3,
      "explain": "InfoNCE treats the diagonal entries as the correct labels. Shuffling moves low or negative similarities onto the diagonal, driving up the negative log-probability loss."
    },
    {
      "q": "How does lowering the temperature tau affect the InfoNCE probabilities during scoring?",
      "options": [
        "It flattens all probabilities toward 1/N",
        "It sharpens the distribution so the highest cosine similarities dominate more strongly",
        "It makes the similarity matrix symmetric",
        "It prevents zero vectors from raising an error"
      ],
      "answer": 1,
      "explain": "Because logits equal S / tau, a smaller positive tau magnifies differences between similarities before the exponential, sharpening the softmax distribution."
    }
  ]
}
```
