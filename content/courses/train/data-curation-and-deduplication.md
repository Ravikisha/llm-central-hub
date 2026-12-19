---
title: "Data curation and deduplication"
summary: "Training text is filtered and deduplicated before it reaches the model. Jaccard similarity and MinHash find near-copies cheaply, and overlap checks keep benchmarks out of training."
---

A web crawl contains the same page many times, with small edits, boilerplate headers and machine-generated spam mixed in with good prose. A model trained on that raw pile spends compute on repeats and can memorise text it sees often. Data curation is the work of deciding what goes into training. Deduplication is the part that removes copies, and it has to be fast because the corpus can hold billions of documents.

## The picture

The pipeline below shows the usual order of steps. Cheap steps run first so that expensive steps see less data.

```mermaid
flowchart LR
  A["Raw documents"] --> B["Normalise text"]
  B --> C["Quality filter"]
  C --> D["Exact dedup by hash"]
  D --> E["Near dedup with MinHash"]
  E --> F["Remove benchmark overlap"]
  F --> G["Training set"]
```

Exact dedup removes byte-identical copies. Near dedup removes documents that differ by a few words. The last step checks the survivors against test sets, so that scores on those tests still mean something.

## Quality filtering

Quality filtering keeps documents that look like useful text. Simple rules come first: drop pages that are too short, that are mostly symbols or numbers, or that a language identifier labels as another language. Teams often add a learned classifier trained on text they trust, and keep documents it scores highly. Every rule is a guess about quality, so filters are tested by reading the samples they keep and drop.

## Exact deduplication

Exact dedup is the simplest case. Normalise each document (lower case, collapse whitespace), compute a hash such as SHA-256, and keep only the first document for each hash. Two documents that differ only in spacing or capitalisation then collapse to one. The hash is a fixed-length fingerprint, so a set of hashes is small and lookups are fast. Exact dedup misses anything that changed by even one character, which is why a second method is needed.

## Near duplicates and Jaccard similarity

To compare two documents by content, split each into **shingles**, which are overlapping runs of $n$ consecutive words. The set of shingles is the document's fingerprint. The **Jaccard similarity** of two sets $A$ and $B$ is

$$
J(A, B) = \frac{|A \cap B|}{|A \cup B|}
$$

Here $|A \cap B|$ is the number of shingles the two sets share, and $|A \cup B|$ is the number of distinct shingles in either set. The value is 1 for identical sets and 0 for sets with nothing in common.

## The worked example

Take two short sentences and use 3-word shingles.

- Document A: "the cat sat on the mat". Shingles: {the cat sat, cat sat on, sat on the, on the mat}. That is 4 shingles.
- Document B: "the cat sat on the hat". Shingles: {the cat sat, cat sat on, sat on the, on the hat}. That is 4 shingles.

The shared shingles are the first three, so $|A \cap B| = 3$. The distinct shingles across both sets are five, so $|A \cup B| = 5$. Therefore $J(A, B) = 3 / 5 = 0.6$.

Comparing every pair of documents is too slow for billions of documents. MinHash avoids that. For each of $k$ hash functions, keep the smallest hash value over a document's shingles. Two documents have the same minimum under a random hash with probability exactly equal to their Jaccard similarity. So the fraction of the $k$ minimums that agree is an estimate of $J$. The standard deviation of that estimate is about $\sqrt{J(1-J)/k}$, so with $J = 0.6$ and $k = 256$ the error is about 0.03.

The code below uses $k = 256$ seeded hash functions on the same two documents, plus a third document, D, that adds two words to A and so has a Jaccard similarity of 0.8 with it. The estimate for $A$ and $B$ comes out near 0.61 against the exact 0.6, and it moves closer as $k$ grows.

## Why duplicates hurt

Duplicates cost compute, because the model learns the same sentence many times and that time could have gone to new text. They also raise memorisation. A model that has seen one passage thousands of times can reproduce it word for word when prompted. Removing duplicates usually makes the model less likely to regurgitate training text, and it makes the effective dataset larger for the same number of tokens.

## Benchmark contamination

A benchmark is a test set used to compare models. If its questions or answers appear in the training data, a model can score well by recall rather than skill. This is contamination. The standard defence is an overlap check: flag any training document that shares a long run of words with a test item, then remove it or report the overlap. Long n-grams are used because short ones match by accident. A contaminated score is not a measurement of ability, so overlap checks are part of reporting results, not an optional extra.

## Measure it

```python
import hashlib, random, re, zlib

def shingles(text, n=3):
    w = text.lower().split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}

def jaccard(a, b):
    return len(a & b) / len(a | b)

A = "the cat sat on the mat"
B = "the cat sat on the hat"
D = "the cat sat on the mat today"
sA, sB, sD = shingles(A), shingles(B), shingles(D)

print("shared shingles A,B:", len(sA & sB), "distinct:", len(sA | sB))
print("exact J(A,B):", round(jaccard(sA, sB), 3))
print("exact J(A,D):", round(jaccard(sA, sD), 3))

# MinHash with k seeded hash functions. crc32 is stable across runs,
# unlike Python's built-in hash() for strings.
P = 2**31 - 1
K = 256
rng = random.Random(0)
family = [(rng.randrange(1, P), rng.randrange(0, P)) for _ in range(K)]

def minhash(sh):
    ids = [zlib.crc32(s.encode("utf-8")) for s in sh]
    return [min((a * x + b) % P for x in ids) for a, b in family]

def estimate(sig1, sig2, k=K):
    return sum(x == y for x, y in zip(sig1[:k], sig2[:k])) / k

gA, gB, gD = minhash(sA), minhash(sB), minhash(sD)
print("minhash estimate J(A,B), k=256:", round(estimate(gA, gB), 3))
print("minhash estimate J(A,D), k=256:", round(estimate(gA, gD), 3))
print("minhash estimate J(A,B), k=16:", round(estimate(gA, gB, 16), 3))

# Exact dedup: normalise, then hash
def norm(t):
    return re.sub(r"\s+", " ", t.strip().lower())

docs = ["The cat  sat.", "the cat sat.", "A different doc."]
seen, kept = set(), []
for d in docs:
    h = hashlib.sha256(norm(d).encode()).hexdigest()
    if h not in seen:
        seen.add(h)
        kept.append(d)
print("exact dedup kept", len(kept), "of", len(docs))
```

Expect the MinHash estimates to differ a little from the exact values. That difference is the sampling error that the $\sqrt{J(1-J)/k}$ formula predicts.

## Where this shows up in LLMs

Modern pretraining corpora are filtered and deduplicated before training. The same ideas appear in data pipelines for code and for instruction data, where templates repeat heavily. Teams report decontamination steps against their evaluation sets, and reading those reports carefully tells you which scores to trust. Curation is one of the few levers that changes what a model knows without changing its architecture.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Document A has 4 shingles, document B has 4 shingles, and 3 are shared. What is their exact Jaccard similarity?",
      "options": [
        "0.75",
        "0.5",
        "0.6",
        "0.3"
      ],
      "answer": 2,
      "explain": "The union has 4 + 4 - 3 = 5 distinct shingles, so J = 3 / 5 = 0.6. Dividing by the size of set A alone (0.75) ignores the shingles that appear only in B."
    },
    {
      "q": "Why does MinHash use the minimum hash value over each document's shingles?",
      "options": [
        "The minimum is the same for every document, so it can be stored once",
        "For a random hash, two sets have the same minimum with probability equal to their Jaccard similarity",
        "The minimum makes the hash function reversible",
        "It guarantees that no collisions happen"
      ],
      "answer": 1,
      "explain": "For a random hash, the chance that two sets share their minimum equals their Jaccard similarity, so the rate of agreement across many hashes estimates J. The first option is false: minimums differ between documents."
    },
    {
      "q": "A training set contains a passage repeated 2,000 times. What is the most direct problem this causes?",
      "options": [
        "The tokenizer becomes slower to train",
        "The learning rate must be lowered for every other document",
        "The gradients become complex numbers",
        "The model wastes compute on repeats and is more likely to memorise that passage"
      ],
      "answer": 3,
      "explain": "Repeated text uses training steps that could have covered new text and raises the chance of verbatim recall. The other options are not effects of duplication."
    },
    {
      "q": "Why do overlap checks against benchmarks use long runs of words rather than single words?",
      "options": [
        "Short runs match by chance in ordinary text, so they flag too many innocent documents",
        "Short runs are too expensive to store",
        "Benchmarks only contain long sentences",
        "Long runs are required by the hash function"
      ],
      "answer": 0,
      "explain": "Common words and phrases appear in almost any corpus, so short matches carry little evidence. A long shared run is much less likely to be a coincidence, which is why it signals real contamination."
    }
  ]
}
```
