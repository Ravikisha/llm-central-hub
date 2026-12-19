---
title: "Keyword search, BM25 and hybrid retrieval"
summary: "Keyword search finds exact words fast. BM25 scores documents by term frequency, rarity and length, and reciprocal rank fusion combines it with dense retrieval."
---

Embedding search matches meaning, which helps when a question paraphrases the document. It is weaker on exact tokens such as a product code, a function name or an error number. Keyword search is older, and it still wins there. BM25 is the keyword scoring rule that many search systems still use.

Drag left and right in the sketch below and watch the orange point. It marks the weight a term earns when it appears three times in a document of average length. The curve is the term-frequency part of BM25. Its bend is set by the parameter $k_1$. The grey dashed line shows what a plain count would give.

```p5
// @title How BM25 weights repeated words
// @height 340
// @caption Drag left and right to change k1. Small k1 flattens the curve early.
function sketch(p, size) {
  var k1 = 1.5;
  var maxTf = 10;
  var yMax = 4;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    k1 = p.constrain(p.map(p.mouseX, 0, p.width, 0.1, 3), 0.1, 3);
  };
  function weight(tf) {
    // Document length equal to the average, so the length term is 1.
    return tf * (k1 + 1) / (tf + k1);
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 20, T = 24, B = p.height - 44;
    function X(tf) { return L + (tf / maxTf) * (R - L); }
    function Y(w) { return B - (w / yMax) * (B - T); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= yMax; g++) { p.line(L, Y(g), R, Y(g)); }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= yMax; g++) { p.text(g, L - 8, Y(g)); }
    p.textAlign(p.CENTER, p.TOP);
    for (var t = 0; t <= maxTf; t += 2) { p.text(t, X(t), B + 6); }
    p.text("term frequency in the document", (L + R) / 2, B + 24);
    p.stroke(110, 118, 129);
    p.strokeWeight(1.5);
    for (var i = 1; i <= maxTf; i++) {
      p.line(X(i - 1), Y(Math.min(i - 1, yMax)), X(i), Y(Math.min(i, yMax)));
    }
    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    var px = X(0), py = Y(0);
    for (var s = 0.05; s <= maxTf; s += 0.05) {
      var nx = X(s), ny = Y(weight(s));
      p.line(px, py, nx, ny);
      px = nx;
      py = ny;
    }
    var mx = X(3), my = Y(weight(3));
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(mx, my, 10);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("tf 3 gives " + weight(3).toFixed(2), mx + 8, my - 6);
    p.fill(36, 70, 216);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("BM25 term weight, k1 = " + k1.toFixed(2), L + 10, T + 10);
    p.fill(110, 118, 129);
    p.text("plain count, no saturation", L + 10, T + 28);
  };
}
```

## The idea

Start with an inverted index. Instead of scanning every document for a word, the system stores a map from each word to the list of documents that contain it. A query only reads the lists for its own words, so search stays fast as the collection grows.

Once the candidates are found, they need scores. BM25 uses three signals.

**Term frequency with saturation.** A document that mentions "cat" five times is probably more about cats than one that mentions it once. But the tenth mention adds much less evidence than the second. BM25 lets the weight rise quickly and then flatten toward a ceiling, as the sketch shows. The parameter $k_1$ controls the bend. Small values flatten early and large values keep rising longer. Values between about 1.2 and 2.0 are common defaults.

**Inverse document frequency.** A word that appears in nearly every document says little about any one of them. A word that appears in one document out of a thousand says a lot. IDF turns document frequency into a weight that is large for rare words.

**Length normalisation.** A long document has more chances to contain any term, so raw counts favour long documents. BM25 adjusts for this by comparing each document's length with the average length. The parameter $b$, usually 0.75, sets how strongly length matters. At $b = 0$ length is ignored, and at $b = 1$ it is applied fully.

## The formula

For a query $Q$ made of terms $t$, and a document $D$:

$$
\text{score}(D, Q) = \sum_{t \in Q} \text{IDF}(t) \cdot \frac{f(t, D)\,(k_1 + 1)}{f(t, D) + k_1\left(1 - b + b\,\dfrac{|D|}{\text{avgdl}}\right)}
$$

$$
\text{IDF}(t) = \ln\left(1 + \frac{N - n(t) + 0.5}{n(t) + 0.5}\right)
$$

Here $f(t, D)$ is the number of times term $t$ appears in $D$, $|D|$ is the length of $D$ in words, $\text{avgdl}$ is the average document length in the collection, $N$ is the number of documents, and $n(t)$ is how many documents contain $t$. The IDF form above is the one most libraries use. The original form, $\ln((N - n + 0.5)/(n + 0.5))$, becomes negative for a term in more than half the documents, so the "$+1$" inside the logarithm keeps every weight positive.

## The worked example

Three documents, and the query "cat mat":

| Doc | Text | Length |
|---|---|---|
| D1 | cat sat on the mat | 5 |
| D2 | the cat chased the cat around the big yard | 9 |
| D3 | dogs chase birds in the park | 6 |

The collection has $N = 3$ documents and an average length of $\text{avgdl} = (5 + 9 + 6) / 3 = 6.667$. Use $k_1 = 1.5$ and $b = 0.75$.

- IDF for "cat": it is in 2 documents, so $\ln(1 + 1.5 / 2.5) = \ln(1.6) = 0.470$.
- IDF for "mat": it is in 1 document, so $\ln(1 + 2.5 / 1.5) = 0.981$.
- For D1 the length term is $K = 1.5 \times (0.25 + 0.75 \times 5 / 6.667) = 1.219$.
- D1, "cat" (f = 1): $0.470 \times 1 \times 2.5 / (1 + 1.219) = 0.530$.
- D1, "mat" (f = 1): $0.981 \times 1 \times 2.5 / (1 + 1.219) = 1.105$.
- D1 total: $1.635$.
- D2 has $K = 1.894$ because it is longer than average. "cat" (f = 2): $0.470 \times 2 \times 2.5 / (2 + 1.894) = 0.604$. "mat" is absent, so D2 totals $0.604$.
- D3 contains neither word, so it scores $0$.

The ranking is D1, then D2, then D3. D2 has two "cat"s, but it is long and it lacks the rare word "mat", so it loses. Raw TF-IDF, without saturation or length adjustment, gives D2 a score of $0.940$, which is much higher than the BM25 score of $0.604$.

## Hybrid retrieval

Dense retrieval can miss a rare identifier. A query for an error code such as `ERR_4031` may return passages about errors in general, because the embedding model does not treat the code as special. BM25 finds the exact token. Hybrid retrieval runs both and merges the two ranked lists.

Mixing raw scores is awkward because BM25 scores and cosine similarities live on different scales. Reciprocal rank fusion avoids this by using only ranks:

$$
\text{RRF}(d) = \sum_{r} \frac{1}{k + \text{rank}_r(d)}
$$

Here $r$ runs over the rankings, $\text{rank}_r(d)$ is the position of document $d$ in ranking $r$ (starting at 1), and $k$ is a constant. The value $k = 60$ is a common default.

Take the BM25 order D1, D2, D3 and an imagined dense order D2, D3, D1. Then D1 scores $1/61 + 1/63 = 0.0323$, D2 scores $1/62 + 1/61 = 0.0325$, and D3 scores $1/63 + 1/62 = 0.0320$. D2 wins the fused list because it ranks high in both lists, even though BM25 put it second.

## Code

The block reproduces every number above. The dense ranking is written by hand here, since this lesson does not compute embeddings.

```python
import math

docs = {
    "D1": "cat sat on the mat",
    "D2": "the cat chased the cat around the big yard",
    "D3": "dogs chase birds in the park",
}
query = ["cat", "mat"]
k1, b = 1.5, 0.75

tokens = {name: text.split() for name, text in docs.items()}
N = len(docs)
avgdl = sum(len(t) for t in tokens.values()) / N
print("avgdl", round(avgdl, 3))

def idf(term):
    df = sum(1 for t in tokens.values() if term in t)
    return math.log(1 + (N - df + 0.5) / (df + 0.5))

def bm25(name):
    doc = tokens[name]
    K = k1 * (1 - b + b * len(doc) / avgdl)
    score = 0.0
    for term in query:
        f = doc.count(term)
        score += idf(term) * f * (k1 + 1) / (f + K)
    return K, score

for term in query:
    print("idf", term, round(idf(term), 3))
for name in docs:
    K, score = bm25(name)
    print(name, "K", round(K, 3), "score", round(score, 3))

# Raw TF-IDF for comparison: no saturation, no length normalisation
for name in docs:
    raw = sum(tokens[name].count(t) * idf(t) for t in query)
    print(name, "tfidf", round(raw, 3))

# Reciprocal rank fusion with k = 60 over two rankings
bm25_rank = ["D1", "D2", "D3"]
dense_rank = ["D2", "D3", "D1"]
rrf = {}
for ranking in (bm25_rank, dense_rank):
    for rank, name in enumerate(ranking, start=1):
        rrf[name] = rrf.get(name, 0) + 1 / (60 + rank)
for name in sorted(rrf, key=rrf.get, reverse=True):
    print("rrf", name, round(rrf[name], 4))
```

Expected output: `avgdl 6.667`, IDF 0.47 for "cat" and 0.981 for "mat", D1 score 1.635, D2 score 0.604, D3 score 0.0, raw TF-IDF 1.451 for D1 and 0.94 for D2, and the fused order D2 (0.0325), D1 (0.0323), D3 (0.032).

## Where this shows up in LLMs

Retrieval-augmented systems often use BM25 as a baseline, or as one half of a hybrid. Technical documents are the usual case where it earns its place: product codes, function names and error strings are rare, exact tokens that embeddings can blur. A reranker is often placed after the fused list to reorder the top results, but the candidates still come from keyword and dense search together.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does BM25 use term frequency with saturation instead of a raw count?",
      "options": [
        "Raw counts cannot be stored in an inverted index",
        "The tenth occurrence of a word adds much less evidence than the first",
        "Saturation makes the search faster",
        "Raw counts are often negative"
      ],
      "answer": 1,
      "explain": "Repeated words give diminishing evidence about a document's topic, and $k_1$ controls how fast the weight flattens. A raw count keeps rewarding every extra mention."
    },
    {
      "q": "Using the worked example, which document ranks first for the query 'cat mat', and why?",
      "options": [
        "D2, because it contains two cats",
        "D3, because it is the newest",
        "All three documents tie",
        "D1, because 'mat' is rare and D1 contains both query terms"
      ],
      "answer": 3,
      "explain": "D1 gets the high IDF weight from the rare word 'mat' and matches both terms. D2's extra 'cat' is discounted by its length, and D2 has no 'mat'. D3 has neither word."
    },
    {
      "q": "Which parameter controls how strongly document length is normalised?",
      "options": [
        "b",
        "k1",
        "k",
        "avgdl"
      ],
      "answer": 0,
      "explain": "$b$ sets the length effect, from none at 0 to full at 1. $k_1$ controls saturation, and avgdl is a statistic measured from the collection rather than a value you tune."
    },
    {
      "q": "A query for an exact error code returns general passages about errors. Which change is the most direct fix?",
      "options": [
        "Raise the generator's temperature",
        "Increase the chunk size to 10,000 tokens",
        "Add BM25 and fuse its ranking with the dense ranking",
        "Remove the reranker"
      ],
      "answer": 2,
      "explain": "Dense search does not weight exact rare tokens, so the code never ranks high. BM25 matches the literal code, and fusion keeps the dense results as well. Temperature and chunk size do not address the missing exact match."
    }
  ]
}
```
