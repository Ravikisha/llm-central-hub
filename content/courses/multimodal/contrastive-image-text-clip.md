---
title: "Contrastive image-text learning"
summary: "Two encoders place images and captions in one space, and a symmetric contrastive loss pulls matching pairs together."
---

A pixel grid does not say what is in the picture. A caption does, but a caption alone does not say where the object is. Contrastive image-text learning trains two encoders, one for images and one for text, so that a matching image and caption land close together while mismatched pairs land apart. Once that alignment exists, a label can be written as plain text and the model can classify images it was never trained to label.

Drag left and right to change the temperature, which controls how sharp the scores are. Move the pointer up and down to pick one of the three images. The bars show the probability the model gives each caption, and the loss for that image is printed at the bottom.

```p5
// @title Temperature and the softmax over one row
// @height 340
// @caption Drag left to lower the temperature and right to raise it. Move up and down to pick an image. Watch how the bars and the loss change.
function sketch(p, size) {
  var S = [[0.96, 0.80, 0.28], [0.80, 0.96, 0.936], [0.28, 0.60, 0.96]];
  var tau = 0.1, row = 0;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    var t = Math.max(0, Math.min(1, p.mouseX / p.width));
    tau = Math.pow(10, -1.5 + 1.5 * t);      // from about 0.03 to 1
    return false;
  };
  p.mouseMoved = function () {
    row = Math.max(0, Math.min(2, Math.floor(p.mouseY / p.height * 3)));
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var z = S[row].map(function (s) { return s / tau; });
    var m = Math.max.apply(null, z);
    var e = z.map(function (v) { return Math.exp(v - m); });
    var sum = e.reduce(function (a, b) { return a + b; }, 0);
    var prob = e.map(function (v) { return v / sum; });
    var loss = -Math.log(prob[row]);
    var x0 = 30, y0 = 60, barW = p.width - 200;
    p.noStroke(); p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("Image " + (row + 1) + " against three captions. Temperature " + tau.toFixed(3), x0, 24);
    for (var j = 0; j < 3; j++) {
      var y = y0 + j * 70;
      p.fill(110, 118, 129);
      p.text("caption " + (j + 1), x0, y + 9);
      p.fill(20, 24, 31, 30);
      p.rect(x0 + 100, y, barW, 34);
      if (j === row) { p.fill(255, 79, 31); } else { p.fill(36, 70, 216); }
      p.rect(x0 + 100, y, barW * prob[j], 34);
      p.fill(20, 24, 31);
      p.text(prob[j].toFixed(3), x0 + 110 + barW, y + 9);
    }
    p.fill(20, 24, 31);
    p.text("loss for image " + (row + 1) + " = " + loss.toFixed(3), x0, y0 + 220);
  };
}
```

## The idea

Training starts with a batch of $N$ pairs, each an image with its own caption. An image encoder turns each image into a vector, and a text encoder turns each caption into a vector. Both vectors are scaled to length 1, which is called normalising. For two unit vectors, the dot product is the cosine similarity, a number from $-1$ (opposite) to $1$ (same direction).

Put every image against every caption and the scores form an $N \times N$ grid. The diagonal holds the true pairs, where image $i$ meets its own caption $i$. Every off-diagonal entry is a negative, an image paired with a caption from a different example. Training raises the diagonal and lowers the rest.

The loss is a softmax over each row and over each column. A row asks: given this image, can the model pick its caption out of the batch? A column asks the reverse: given this caption, can it pick its image? The two losses are averaged, which is why the objective is called symmetric.

The temperature sets how sharp the softmax is. A small temperature magnifies the gaps between scores, so the hardest negatives dominate. A large temperature flattens the scores, so every item gets a similar share. Contrastive models learn the temperature during training.

## The formula

Let $u_i$ be the normalised image vector, $v_j$ the normalised caption vector, and $\tau$ the temperature. The score is $s_{ij} = u_i \cdot v_j / \tau$. The image-to-text loss is

$$
\mathcal{L}_{i \to t} = -\frac{1}{N}\sum_{i=1}^{N} \log \frac{\exp(s_{ii})}{\sum_{j=1}^{N} \exp(s_{ij})}
$$

Here $\exp$ is the exponential function, and the sum in the denominator runs over every caption in the batch. The text-to-image loss $\mathcal{L}_{t \to i}$ has the same form with the sum taken over each column. The final loss is their average, $\tfrac{1}{2}(\mathcal{L}_{i \to t} + \mathcal{L}_{t \to i})$.

Why do large batches help? Each pair is compared against the other $N - 1$ items. With more negatives, the denominator contains more competitors, so the encoders must separate more items to keep the diagonal on top. This is a general reason, and the exact effect depends on training details.

## The worked example

Take three image-caption pairs with 2-dimensional vectors chosen for easy arithmetic. These are illustrative, not learned:

- Images: $u_1 = (1, 0)$, $u_2 = (0.6, 0.8)$, $u_3 = (0, 1)$
- Captions: $v_1 = (0.96, 0.28)$, $v_2 = (0.8, 0.6)$, $v_3 = (0.28, 0.96)$

Each vector has length 1. Row 2 of the similarity matrix shows the arithmetic: $0.6(0.96) + 0.8(0.28) = 0.80$, $0.6(0.8) + 0.8(0.6) = 0.96$, and $0.6(0.28) + 0.8(0.96) = 0.936$. The full matrix is

| | caption 1 | caption 2 | caption 3 |
|---|---|---|---|
| image 1 | 0.96 | 0.80 | 0.28 |
| image 2 | 0.80 | 0.96 | 0.936 |
| image 3 | 0.28 | 0.60 | 0.96 |

Use temperature $\tau = 0.1$, so each score is multiplied by 10. Row 1 becomes $[9.6, 8.0, 2.8]$. Subtract the largest value, 9.6, to get $[0, -1.6, -6.8]$. The exponentials are $1$, $0.202$ and $0.001$, which sum to $1.203$. The correct caption gets probability $1 / 1.203 = 0.831$, and the row loss is $-\ln(0.831) = 0.185$.

Row 2 is $[8.0, 9.6, 9.36]$. The correct score is 9.6 in the middle, and the close caption 3 at 9.36 pulls the probability down to $0.503$, so the loss is $0.687$. Row 3 gives $0.028$. The mean of the three row losses is $0.300$.

For the columns, column 1 is the same as row 1, so its loss is $0.185$. Column 2 is $[8.0, 9.6, 6.0]$, giving $0.206$. Column 3 is $[2.8, 9.36, 9.6]$, where image 2 is a strong rival, giving $0.581$. Their mean is $0.324$. The symmetric loss is $(0.300 + 0.324) / 2 = 0.312$.

Zero-shot classification uses the same geometry. Suppose the labels are "a photo of a bicycle", "a photo of a beach" and "a photo of a cat". Each becomes a text vector, here reusing $v_1$, $v_2$ and $v_3$. A new image $(0.6, 0.8)$ scores $0.80$, $0.96$ and $0.936$ against them. The highest cosine wins, so the prediction is "beach", even though the image was never labelled that way in training.

The code below reproduces the matrix, both losses and the zero-shot choice.

```python
import numpy as np

def normalise(x):
    x = np.asarray(x, dtype=float)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

# Illustrative 2-d embeddings for 3 image-caption pairs (already unit length).
images = normalise([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]])
texts = normalise([[0.96, 0.28], [0.8, 0.6], [0.28, 0.96]])

S = images @ texts.T                       # cosine similarity matrix
print("similarity matrix:")
print(S.round(3))

tau = 0.1                                  # temperature
logits = S / tau

def cross_entropy_rows(z):
    z = z - z.max(axis=1, keepdims=True)   # subtract row max for stability
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return -np.diag(log_p)                 # target is the diagonal

loss_i2t = cross_entropy_rows(logits)      # image -> text, one loss per row
loss_t2i = cross_entropy_rows(logits.T)    # text -> image, one loss per column
print("row losses (image to text):", loss_i2t.round(3))
print("column losses (text to image):", loss_t2i.round(3))
loss = (loss_i2t.mean() + loss_t2i.mean()) / 2
print("symmetric loss:", round(loss, 3))

# Zero-shot classification: embed label prompts as text, pick the best match.
labels = ["a photo of a bicycle", "a photo of a beach", "a photo of a cat"]
label_emb = texts                          # stand-ins for the three prompt embeddings
new_image = normalise([0.6, 0.8])
scores = label_emb @ new_image
print("label scores:", scores.round(3))
print("predicted label:", labels[int(np.argmax(scores))])
```

The script prints `row losses (image to text): [0.185 0.687 0.028]` and `column losses (text to image): [0.185 0.206 0.581]`. The symmetric loss is `0.312`. For the zero-shot step it prints `label scores: [0.8 0.96 0.936]` and `predicted label: a photo of a beach`. The hand calculation and the code agree to three decimals.

## Where this shows up in LLMs

The contrastive recipe was used to train CLIP, introduced by Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (2021). Many multimodal language models rely on an image encoder trained this way, because its embedding already lines up with text. The same similarity score also powers text-to-image search, where the query is embedded and compared with a stored set of image vectors.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In a batch of image-caption pairs, which entries of the similarity matrix are the positive pairs?",
      "options": [
        "The off-diagonal entries",
        "The first row only",
        "The diagonal entries, where image i meets its own caption i",
        "All entries equal to 1"
      ],
      "answer": 2,
      "explain": "Only image i and caption i come from the same example, so only the diagonal is positive. Every off-diagonal entry is a negative, and the first row is just one image's scores."
    },
    {
      "q": "In the worked example with temperature 0.1, what is the image-to-text loss for row 1?",
      "options": [
        "0.185",
        "0.831",
        "0.687",
        "0.028"
      ],
      "answer": 0,
      "explain": "The correct caption gets probability 0.831, and the loss is minus its natural log, which is 0.185. The tempting 0.831 is the probability, not the loss."
    },
    {
      "q": "What does a much smaller temperature do to the softmax over one row?",
      "options": [
        "Every probability becomes 1 divided by N",
        "The loss becomes zero for every batch",
        "Negatives are ignored entirely",
        "The gaps between scores are magnified, so the softmax becomes sharper"
      ],
      "answer": 3,
      "explain": "Dividing by a small temperature multiplies the differences between scores, so the top score takes most of the probability. Equal probabilities come from a very large temperature, not a small one."
    },
    {
      "q": "A new image scores 0.80, 0.96 and 0.936 against the prompts for bicycle, beach and cat. Which label is predicted?",
      "options": [
        "bicycle",
        "beach",
        "cat",
        "none, because no score reaches 1"
      ],
      "answer": 1,
      "explain": "Zero-shot classification takes the highest cosine similarity. Beach scores 0.96, narrowly above cat at 0.936. Scores do not need to reach 1 for a label to win."
    }
  ]
}
```
