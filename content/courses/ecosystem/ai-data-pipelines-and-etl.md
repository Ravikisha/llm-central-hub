---
title: "AI data pipelines and ETL"
summary: "Raw files are messy, duplicated, and constantly changing. Pipelines filter, deduplicate, and hash content so models only process clean, changed records."
---

A language model or retrieval index is only as useful as the data fed into it. Real sources arrive as noisy exports, half-empty records, and near-identical copies of the same document. If you embed or train on everything blindly, you waste compute and crowd search results with duplicates. An AI data pipeline turns raw inputs into a clean, repeatable corpus.

Drag left and right across the sketch below to change the Jaccard similarity threshold. Each horizontal bar shows how closely two documents overlap in two-word phrases. Pairs at or above the orange line are flagged as near-duplicates, which reduces the number of documents you keep and embed.

```p5
// @title Near-duplicate threshold and corpus size
// @height 330
// @caption Drag left and right to move the similarity threshold from 0.20 to 0.95.
function sketch(p, size) {
  var tau = 0.50;
  var pairs = [
    { label: "d1 and d2", sim: 0.750 },
    { label: "d1 and d5", sim: 0.750 },
    { label: "d2 and d5", sim: 0.750 },
    { label: "d3 and d6", sim: 0.714 },
    { label: "d1 and d3", sim: 0.000 }
  ];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    tau = p.constrain(p.map(p.mouseX, 90, p.width - 30, 0.20, 0.95), 0.20, 0.95);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 110, R = p.width - 30, T = 44, B = p.height - 54;
    function X(v) { return L + v * (R - L); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) {
      var gx = X(g * 0.25);
      p.line(gx, T, gx, B);
    }
    var rowH = (B - T) / pairs.length;
    var kept = 2;
    if (tau > 0.714) { kept += 1; }
    if (tau > 0.750) { kept += 2; }
    for (var i = 0; i < pairs.length; i++) {
      var item = pairs[i];
      var y = T + i * rowH + rowH * 0.5;
      var dup = item.sim >= tau;
      p.noStroke();
      p.fill(20, 24, 31);
      p.textSize(13);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(item.label, L - 12, y);
      var bw = Math.max(2, X(item.sim) - L);
      p.fill(dup ? 255 : 36, dup ? 79 : 70, dup ? 31 : 216);
      p.rect(L, y - 10, bw, 20, 3);
      p.fill(110, 118, 129);
      p.textAlign(p.LEFT, p.CENTER);
      p.text(item.sim.toFixed(3) + (dup ? " duplicate" : " distinct"), X(item.sim) + 8, y);
    }
    var tx = X(tau);
    p.stroke(255, 79, 31);
    p.strokeWeight(2);
    p.line(tx, T - 8, tx, B + 4);
    p.noStroke();
    p.fill(255, 79, 31);
    p.textSize(13);
    p.textAlign(p.CENTER, p.BOTTOM);
    p.text("Threshold " + tau.toFixed(2), tx, T - 12);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (var k = 0; k <= 4; k++) {
      p.text((k * 0.25).toFixed(2), X(k * 0.25), B + 8);
    }
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Valid documents kept: " + kept + " of 5", L, p.height - 26);
    p.fill(14, 140, 122);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("Duplicate pairs flagged: " + (pairs.filter(function (q) { return q.sim >= tau; }).length), R, p.height - 26);
  };
}
```

## The idea

Traditional data engineering groups pipeline steps into extract, transform, and load (ETL). In extract, connectors pull documents from wikis, object stores, databases, or APIs. In transform, workers parse text, drop broken records, remove personal data, split long documents into chunks, and deduplicate copies. In load, the processed records enter a search index, a vector store, or a training dataset archive. Many modern systems also use extract, load, and transform (ELT), storing raw copies immutably first so you can re-run parsing logic later without fetching from the source again.

Three engineering habits keep an AI pipeline reliable as data grows.

**Quality filters and dead-letter queues.** Some records fail parsing, contain only noise, or fall below a minimum length. Rather than crashing the entire batch, the pipeline routes rejected items to a dead-letter queue (a separate store for failed records) so you can inspect them later without halting healthy data.

**Near-duplicate removal.** Exact duplicates are easy to catch with a cryptographic hash, yet real corpora are full of near-duplicates that differ by a footer, a timestamp, or one word. Splitting text into overlapping word sequences called shingles lets you measure overlap between two documents before keeping both.

**Idempotency and content hashing.** A pipeline is idempotent if running it twice on the same inputs produces the exact same output with no duplicate rows or wasted work. By storing a content hash (such as a short SHA-256 digest) for every kept document, the next run skips unchanged records and only re-embeds or re-chunks text that actually changed.

## The formula

To measure how close two documents $A$ and $B$ are, represent each document as its set of $k$-word shingles and compute the Jaccard similarity:

$$
J(A, B) = \frac{|A \cap B|}{|A \cup B|}
$$

Here $A \cap B$ is the set of shingles present in both documents, $A \cup B$ is the set of shingles present in either document, and vertical bars $| \cdot |$ denote set size (the count of elements). The score ranges from $0$ (no shared shingles) to $1$ (identical shingle sets). A pair is treated as a near-duplicate whenever $J(A, B) \ge \tau$, where $\tau$ is a chosen threshold. At large corpus scales, comparing every pair directly grows quadratically, so production pipelines typically approximate Jaccard similarity with MinHash and locality-sensitive hashing (LSH) to group likely duplicates first.

## The worked example

Consider an illustrative batch of six short incoming records. The pipeline applies three rules in order: route records with fewer than 3 words to the dead-letter queue, form 2-word shingles, and drop any document whose Jaccard similarity with an already-kept document is at least $\tau = 0.50$.

| ID | Text | Words | Status |
|---|---|---|---|
| d1 | reset password using company single sign on portal | 8 | kept |
| d2 | reset password using company single sign on help | 8 | duplicate of d1 |
| d3 | quarterly revenue grew twelve percent in europe | 7 | kept |
| d4 | ok | 1 | dead-letter |
| d5 | reset password using company single sign on page | 8 | duplicate of d1 |
| d6 | quarterly revenue grew twelve percent in asia | 7 | duplicate of d3 |

First, the quality filter catches `d4` because it has only 1 word, leaving 5 valid documents. Second, compute overlapping pairs:

- `d1` and `d2` each contain 7 two-word shingles. They share 6 shingles and have 8 in their union, so $J(\text{d1}, \text{d2}) = 6 / 8 = 0.75$.
- `d1` and `d5` also share 6 of 8 shingles ($0.75$), and so do `d2` and `d5` ($0.75$).
- `d3` and `d6` each contain 6 shingles, share 5, and have 7 in their union, so $J(\text{d3}, \text{d6}) = 5 / 7 \approx 0.714$.
- Every cross-topic pair (such as `d1` and `d3`) shares 0 shingles ($0.0$).

At threshold $\tau = 0.50$, the greedy pass keeps `d1` and `d3`, and drops `d2`, `d5`, and `d6`. Raw input volume was 39 words across 6 records, while kept volume is 15 words across 2 records, a reduction of $(39 - 15) / 39 \approx 61.5\%$.

Now suppose a second incremental batch arrives with four records totaling 29 words: `d1` (unchanged, 8 words), `d3` (unchanged, 7 words), `d6` (unseen in the kept hash table with updated text, 7 words), and `d7` (new, 7 words). Comparing SHA-256 digests skips 2 unchanged records (`d1` and `d3`) and reprocesses only 2 records (14 words), saving $15 / 29 \approx 51.7\%$ of downstream chunking and embedding work.

## Code

This Python script uses only the standard library and reproduces every number from the worked example.

```python
import hashlib
from itertools import combinations

raw_docs = [
    ("d1", "reset password using company single sign on portal"),
    ("d2", "reset password using company single sign on help"),
    ("d3", "quarterly revenue grew twelve percent in europe"),
    ("d4", "ok"),
    ("d5", "reset password using company single sign on page"),
    ("d6", "quarterly revenue grew twelve percent in asia"),
]
docs = [(doc_id, text, len(text.split())) for doc_id, text in raw_docs]

def shingles(text, k=2):
    words = text.lower().split()
    return {tuple(words[i:i + k]) for i in range(len(words) - k + 1)} if len(words) >= k else set(words)

def jaccard(a, b):
    return len(a & b) / len(a | b) if (a or b) else 1.0

valid, dead_letter = [], []
for doc_id, text, tokens in docs:
    if tokens < 3:
        dead_letter.append(doc_id)
    else:
        valid.append((doc_id, text, tokens, shingles(text, 2)))

print("valid_count:", len(valid), "dead_letter:", dead_letter)
for a, b in combinations(valid, 2):
    sim = jaccard(a[3], b[3])
    if sim > 0:
        print(f"  {a[0]}-{b[0]}: {len(a[3] & b[3])}/{len(a[3] | b[3])} = {round(sim, 3)}")

threshold = 0.50
kept, dropped = [], []
for doc in valid:
    if any(jaccard(doc[3], k[3]) >= threshold for k in kept):
        dropped.append(doc[0])
    else:
        kept.append(doc)

print("kept:", [d[0] for d in kept], "dropped:", dropped)
raw_tokens = sum(d[2] for d in docs)
kept_tokens = sum(d[2] for d in kept)
print("raw_tokens:", raw_tokens, "kept_tokens:", kept_tokens, "saved_pct:", round((raw_tokens - kept_tokens) / raw_tokens * 100, 1))

def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]

prev_hashes = {d[0]: digest(d[1]) for d in kept}
run2 = [
    ("d1", "reset password using company single sign on portal"),
    ("d3", "quarterly revenue grew twelve percent in europe"),
    ("d6", "quarterly revenue grew fifteen percent in asia"),
    ("d7", "annual security audit completed with zero findings"),
]
skipped = reprocessed = reprocessed_tokens = total_run2 = 0
for doc_id, text in run2:
    tokens = len(text.split())
    total_run2 += tokens
    if prev_hashes.get(doc_id) == digest(text):
        skipped += 1
    else:
        reprocessed += 1
        reprocessed_tokens += tokens

print("run2_skipped:", skipped, "run2_reprocessed:", reprocessed)
print("run2_total_tokens:", total_run2, "run2_reprocessed_tokens:", reprocessed_tokens)
print("run2_compute_saved_pct:", round((total_run2 - reprocessed_tokens) / total_run2 * 100, 1))
```

## Where this shows up in LLMs

Pre-training teams run large filtering and deduplication pipelines on web crawls so models do not memorize repeated boilerplate pages. Retrieval-augmented generation (RAG) systems run incremental connectors with content hashes so unchanged wiki pages and PDFs are not re-embedded on every sync. Fine-tuning pipelines also rely on dead-letter queues and lineage metadata to isolate corrupted prompt-response pairs before a costly training run begins.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does a pipeline route a malformed record to a dead-letter queue instead of raising an unhandled error?",
      "options": [
        "So failed records can be deleted automatically",
        "To lower the Jaccard similarity of other documents",
        "So healthy records keep flowing while failed items are preserved for inspection",
        "Because databases reject short text strings"
      ],
      "answer": 2,
      "explain": "A dead-letter queue isolates bad records without crashing the whole batch, letting engineers debug and replay them later."
    },
    {
      "q": "In the worked example, why is document d6 dropped at threshold 0.50 even though it discusses Asia rather than Europe?",
      "options": [
        "Its 2-word shingle Jaccard similarity with d3 is 5/7 (0.714), which exceeds 0.50",
        "Its word count is below the 3-word quality filter",
        "Its SHA-256 digest matches d3 identically",
        "It shares 6 of 8 shingles with d1"
      ],
      "answer": 0,
      "explain": "High overlap can collapse two records that differ in one key fact. Raising the threshold or using a stricter check prevents losing genuinely distinct facts like region names."
    },
    {
      "q": "In the worked example, what happens to the total number of valid documents kept if you raise the threshold from 0.50 to 0.72?",
      "options": [
        "It stays at 2",
        "It drops to 1",
        "It rises to 5",
        "It rises to 3, because d3 and d6 (0.714) are no longer merged"
      ],
      "answer": 3,
      "explain": "At 0.72, the d3-d6 pair (0.714) falls below the cutoff so d6 is kept, while d2 and d5 (0.750 with d1) are still dropped."
    },
    {
      "q": "What makes content-hash tracking valuable in a recurring RAG ingestion pipeline?",
      "options": [
        "It compresses PDF files to half their original size",
        "It skips re-chunking and re-embedding documents whose text has not changed",
        "It guarantees the LLM never hallucinates dates",
        "It replaces the need for vector similarity search"
      ],
      "answer": 1,
      "explain": "Matching content hashes lets the pipeline run idempotently and avoid paying embedding compute repeatedly for unchanged records."
    }
  ]
}
```
