---
title: "Bag of words and TF-IDF"
summary: "Bag of words turns each document into term counts, and TF-IDF reweights those counts so rare, distinctive words stand out."
---

Models cannot read raw strings directly; they need numeric vectors. The simplest representation counts how many times each vocabulary word appears in a document, forming a **bag of words**. Raw counts treat every word equally, so common words drown out rare topic words. **TF-IDF** fixes that imbalance by multiplying each count by a rarity weight.

Drag left and right in the sketch below to change the document frequency (how many of $N = 10$ documents contain a word). Watch the orange dot move along the smoothed IDF curve, and compare the resulting TF-IDF bars for terms occurring once, twice or four times in a document.

```p5
// @title How document frequency shapes TF-IDF weight
// @height 340
// @caption Drag left and right to vary how many of 10 documents contain a term.
function sketch(p, size) {
  var df = 2;
  var N = 10;
  function idf(d) {
    return Math.log((1 + N) / (1 + d)) + 1;
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    var d = Math.round(p.map(p.mouseX, 56, p.width - 210, 1, N));
    df = p.constrain(d, 1, N);
  };
  p.mousePressed = function () {
    var d = Math.round(p.map(p.mouseX, 56, p.width - 210, 1, N));
    df = p.constrain(d, 1, N);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 210, T = 36, B = p.height - 52;
    var yMax = 3.0;
    function X(d) { return L + ((d - 1) / (N - 1)) * (R - L); }
    function Y(v) { return B - (v / yMax) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 3; g++) { p.line(L, Y(g), R, Y(g)); }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 3; g++) { p.text(g.toFixed(0), L - 8, Y(g)); }
    p.textAlign(p.CENTER, p.TOP);
    for (var t = 1; t <= N; t++) {
      if (t === 1 || t === 2 || t === 4 || t === 6 || t === 8 || t === 10) p.text(t, X(t), B + 8);
    }
    p.text("documents containing term (df, out of 10)", (L + R) / 2, B + 28);

    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    p.noFill();
    p.beginShape();
    for (var s = 1; s <= N; s += 0.1) { p.vertex(X(s), Y(idf(s))); }
    p.endShape();

    var curIdf = idf(df);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(X(df), Y(curIdf), 11);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("df=" + df + ", IDF=" + curIdf.toFixed(2), Math.min(X(df) + 8, R - 110), Y(curIdf) - 8);

    var bx = p.width - 175;
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.TOP);
    p.text("TF-IDF at df = " + df, bx, T);
    var tfs = [1, 2, 4];
    var maxBar = 130;
    for (var i = 0; i < tfs.length; i++) {
      var val = tfs[i] * curIdf;
      var by = T + 44 + i * 64;
      p.fill(20, 24, 31);
      p.textAlign(p.LEFT, p.BOTTOM);
      p.text("tf = " + tfs[i] + "  ->  " + val.toFixed(2), bx, by - 4);
      p.fill(20, 24, 31, 30);
      p.rect(bx, by, maxBar, 22, 4);
      if (i === 0) { p.fill(14, 140, 122); }
      else if (i === 1) { p.fill(36, 70, 216); }
      else { p.fill(255, 79, 31); }
      p.rect(bx, by, Math.min(1, val / 11.0) * maxBar, 22, 4);
    }
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Smoothed IDF curve", L + 10, T - 18);
  };
}
```

## The idea

Build a sorted vocabulary $V$ across a collection of $N$ documents. Every document becomes a vector of length $|V|$, where position $j$ stores the count of word $j$ in that document. Stacking those vectors forms a **document-term matrix**.

Two properties jump out immediately. First, the representation is **sparse**: a single document uses only a tiny slice of the full vocabulary, so most entries are zero. Second, word order is discarded completely. `"dog bites man"` and `"man bites dog"` produce the exact same bag-of-words vector.

To make rare words matter more than common ones, multiply term frequency (how often a word appears in one document) by **inverse document frequency** (how rare that word is across the whole collection). The idea traces back to Karen Spärck Jones, "A statistical interpretation of term specificity and its application in retrieval", 1972. Words appearing in every document shrink toward a floor, while words appearing in just one document keep a high weight.

## The formula

For a term $t$ in document $d$ from a collection of $N$ documents:

$$
\text{tfidf}(t, d) = \text{tf}(t, d) \cdot \text{idf}(t)
$$

$$
\text{idf}(t) = \ln\!\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1
$$

Here $\text{tf}(t, d)$ is the count of term $t$ in document $d$, $\text{df}(t)$ is the number of documents that contain $t$ at least once, and $N$ is the total number of documents. Adding 1 inside the fraction prevents division by zero, and adding 1 outside ensures even a word present in every document keeps a weight of 1 instead of dropping to 0. This is the smoothed IDF convention used by common libraries such as scikit-learn.

Finally, each document vector $\mathbf{v}$ is usually **L2-normalized** so long and short documents can be compared on the same scale:

$$
\hat{\mathbf{v}} = \frac{\mathbf{v}}{\|\mathbf{v}\|_2}
$$

Here $\|\mathbf{v}\|_2$ is the Euclidean length of $\mathbf{v}$. Once two vectors have length 1, their dot product equals their cosine similarity.

## The worked example

Take three tiny documents ($N = 3$):

- **D1:** `"cat sat mat"`
- **D2:** `"cat chased cat"`
- **D3:** `"dog chased bird"`

The sorted vocabulary has six terms: `[bird, cat, chased, dog, mat, sat]`.

**Raw bag-of-words matrix:**

| Doc | bird | cat | chased | dog | mat | sat |
|---|---:|---:|---:|---:|---:|---:|
| D1 | 0 | 1 | 0 | 0 | 1 | 1 |
| D2 | 0 | 2 | 1 | 0 | 0 | 0 |
| D3 | 1 | 0 | 1 | 1 | 0 | 0 |

**Document frequency and smoothed IDF:**

- Terms in 1 document (`bird`, `dog`, `mat`, `sat`): $\text{idf} = \ln(4/2) + 1 = \ln(2) + 1 \approx 1.693$.
- Terms in 2 documents (`cat`, `chased`): $\text{idf} = \ln(4/3) + 1 \approx 1.288$.

Multiply each count by its term's IDF to get the unnormalized vectors:

- **D1:** `[0, 1.288, 0, 0, 1.693, 1.693]`, L2 norm `2.719`
- **D2:** `[0, 2.575, 1.288, 0, 0, 0]`, L2 norm `2.879`
- **D3:** `[1.693, 0, 1.288, 1.693, 0, 0]`, L2 norm `2.719`

Divide each row by its norm to get the L2-normalized TF-IDF vectors:

| Doc | bird | cat | chased | dog | mat | sat |
|---|---:|---:|---:|---:|---:|---:|
| D1 | 0.000 | 0.474 | 0.000 | 0.000 | 0.623 | 0.623 |
| D2 | 0.000 | 0.894 | 0.447 | 0.000 | 0.000 | 0.000 |
| D3 | 0.623 | 0.000 | 0.474 | 0.623 | 0.000 | 0.000 |

Compare cosine similarity using raw BoW counts versus L2-normalized TF-IDF:

- **D1 and D2** (share `"cat"`): drops from `0.516` (raw BoW) to `0.424` (TF-IDF).
- **D2 and D3** (share `"chased"`): drops from `0.258` (raw BoW) to `0.212` (TF-IDF).
- **D1 and D3** (share no words): `0.000` under both.

Because `"cat"` and `"chased"` appear in two of the three documents, TF-IDF reduces their relative pull compared to the unique words `"sat"`, `"mat"`, `"dog"` and `"bird"`.

## Code

This Python block reproduces the BoW matrix, smoothed IDF weights, L2-normalized TF-IDF vectors and all pairwise cosine similarities.

```python
import numpy as np

docs = {
    "D1": "cat sat mat",
    "D2": "cat chased cat",
    "D3": "dog chased bird",
}

tokenized = {k: v.split() for k, v in docs.items()}
vocab = sorted({w for toks in tokenized.values() for w in toks})
N = len(docs)
print("vocab:", vocab)

bow = np.array([[tokenized[d].count(w) for w in vocab] for d in docs], dtype=float)
print("BoW matrix:\n", bow.astype(int))

df = (bow > 0).sum(axis=0)
idf = np.log((1 + N) / (1 + df)) + 1
for w, d_i, val in zip(vocab, df, idf):
    print(f"  {w:7s}: df={int(d_i)}, idf={round(float(val), 3)}")

tfidf = bow * idf
print("raw TF-IDF:")
for d, row in zip(docs, tfidf):
    print(f"  {d}: {[round(float(x), 3) for x in row]}")
norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
tfidf_norm = tfidf / norms
print("L2 norms:", [round(float(x), 3) for x in norms.ravel()])
print("L2 TF-IDF:")
for d, row in zip(docs, tfidf_norm):
    print(f"  {d}: {[round(float(x), 3) for x in row]}")

bow_norm = bow / np.linalg.norm(bow, axis=1, keepdims=True)
names = list(docs.keys())
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        c_bow = float(bow_norm[i] @ bow_norm[j])
        c_tfidf = float(tfidf_norm[i] @ tfidf_norm[j])
        print(f"cos({names[i]}, {names[j]}): BoW={round(c_bow, 3)}, TF-IDF={round(c_tfidf, 3)}")
```

## Where this shows up in LLMs

Large language models replaced sparse count vectors with dense, contextual token embeddings that capture order and grammar. Still, TF-IDF has not vanished from modern AI stacks. Teams still use it as a fast, zero-GPU baseline for topic routing, corpus filtering, exact-term retrieval in hybrid search (alongside its descendant BM25) and quick error analysis on datasets.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What information does a bag-of-words representation throw away?",
      "options": [
        "Word order and grammar",
        "The total number of words in the document",
        "Whether a word appears more than once",
        "The size of the vocabulary"
      ],
      "answer": 0,
      "explain": "Bag of words stores only per-word counts. 'dog bites man' and 'man bites dog' map to the exact same vector, even though their meanings differ."
    },
    {
      "q": "In the worked example, why is D1-D2 cosine similarity lower under TF-IDF (0.424) than under raw BoW (0.516)?",
      "options": [
        "D1 and D2 share no words after normalization",
        "The shared word 'cat' appears in two documents, so it gets a lower IDF than unique words like 'sat' and 'mat'",
        "L2 normalization always makes every similarity smaller",
        "The vocabulary shrinks from six terms to four"
      ],
      "answer": 1,
      "explain": "In D1, unique words 'sat' and 'mat' earn IDF 1.693 while 'cat' earns 1.288. That tilts D1 away from 'cat' relative to raw BoW, lowering its cosine similarity with D2."
    },
    {
      "q": "Under the smoothed formula ln((1 + N) / (1 + df)) + 1, what is the IDF of a term that appears in every document (df = N)?",
      "options": ["0", "ln(N)", "2", "1"],
      "answer": 3,
      "explain": "When df equals N, the fraction (1 + N) / (1 + N) equals 1, ln(1) is 0, and adding 1 leaves an IDF of 1 so the term keeps a nonzero weight."
    },
    {
      "q": "Why are TF-IDF vectors usually L2-normalized before computing similarity?",
      "options": [
        "To remove negative entries from the matrix",
        "To compress sparse vectors into dense embeddings",
        "So differences in document length do not dominate the comparison",
        "To make IDF strictly increasing with document frequency"
      ],
      "answer": 2,
      "explain": "Without length normalization, longer documents tend to have larger raw counts and vector magnitudes. Dividing by the L2 norm puts every document on the unit sphere."
    }
  ]
}
```
