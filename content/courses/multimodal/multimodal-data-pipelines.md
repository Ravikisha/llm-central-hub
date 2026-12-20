---
title: "Multimodal data pipelines"
summary: "Staged filtering, deduplication and sequence packing turn noisy web media into clean, dense training batches without wasting GPU compute."
---

Training a multimodal model on raw web pairs means confronting broken links, tiny icons, duplicate memes and captions that barely describe the picture. If noisy examples reach the model, expensive compute goes toward memorising bad pairings instead of learning alignment. A data pipeline fixes this by running cheap filters before expensive neural scorers, removing duplicates and packing short examples into full context windows.

Drag left and right in the sketch below to move the alignment similarity threshold $\tau$ across 10 illustrative image-text pairs. Teal dots are truly aligned pairs and orange dots are mismatched pairs. Watch how raising the threshold improves precision (fewer bad pairs sneak through) while lowering recall (more good pairs get discarded).

```p5
// @title Alignment filter threshold trade-off
// @height 340
// @caption Drag left and right to slide the similarity threshold. Watch precision rise and recall fall as fewer pairs survive.
function sketch(p, size) {
  var tau = 0.25;
  var items = [
    [0.39, 1], [0.36, 1], [0.33, 1], [0.30, 0], [0.28, 1],
    [0.26, 0], [0.23, 1], [0.21, 0], [0.18, 0], [0.12, 0]
  ];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateTau() {
    var L = 40, R = p.width - 40;
    var t = Math.max(0, Math.min(1, (p.mouseX - L) / (R - L)));
    tau = 0.10 + t * 0.30;
  }
  p.mousePressed = function () { updateTau(); };
  p.mouseDragged = function () { updateTau(); return false; };
  p.draw = function () {
    p.background(250, 250, 251);
    var W = p.width, H = p.height;
    var L = 40, R = W - 40, axisY = 175;
    function X(s) { return L + ((s - 0.10) / 0.30) * (R - L); }
    // Dropped shaded region
    p.noStroke(); p.fill(20, 24, 31, 30);
    p.rect(L, 76, Math.max(0, X(tau) - L), 110);
    // Axis
    p.stroke(20, 24, 31); p.strokeWeight(1.5);
    p.line(L, axisY, R, axisY);
    p.textSize(13); p.noStroke(); p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    var ticks = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40];
    for (var i = 0; i < ticks.length; i++) {
      p.text(ticks[i].toFixed(2), X(ticks[i]), axisY + 8);
    }
    p.text("image-text similarity score", (L + R) / 2, axisY + 28);
    // Points and counts
    var tp = 0, fp = 0, fn = 0;
    for (i = 0; i < items.length; i++) {
      var s = items[i][0], good = items[i][1];
      var kept = s >= tau;
      if (kept && good) tp++;
      if (kept && !good) fp++;
      if (!kept && good) fn++;
      var px = X(s), py = good ? 112 : 148;
      if (!kept) { p.fill(110, 118, 129); }
      else if (good) { p.fill(14, 140, 122); }
      else { p.fill(255, 79, 31); }
      p.noStroke();
      p.circle(px, py, kept ? 14 : 10);
    }
    // Threshold line
    p.stroke(36, 70, 216); p.strokeWeight(2.5);
    p.line(X(tau), 66, X(tau), axisY + 2);
    p.noStroke(); p.fill(36, 70, 216);
    p.textAlign(p.CENTER, p.BOTTOM);
    p.text("threshold " + tau.toFixed(2), X(tau), 60);
    // Labels for rows
    p.textAlign(p.LEFT, p.CENTER);
    p.fill(14, 140, 122); p.text("true match", L + 4, 92);
    p.fill(255, 79, 31); p.text("mismatched", L + 4, 166);
    // Stats strip
    var keptTotal = tp + fp;
    var prec = keptTotal > 0 ? tp / keptTotal : 0;
    var rec = (tp + fn) > 0 ? tp / (tp + fn) : 0;
    p.fill(20, 24, 31); p.textAlign(p.LEFT, p.TOP);
    p.text("Kept: " + keptTotal + " / 10   (TP " + tp + ", FP " + fp + ", FN " + fn + ")", L, 238);
    p.fill(36, 70, 216);
    p.text("Precision: " + prec.toFixed(3), L, 266);
    p.fill(14, 140, 122);
    p.text("Recall: " + rec.toFixed(3), L + 160, 266);
    // Slider hint
    var sy = H - 22;
    p.stroke(20, 24, 31, 30); p.strokeWeight(4);
    p.line(L, sy, R, sy);
    p.noStroke(); p.fill(255, 79, 31);
    p.circle(X(tau), sy, 12);
  };
}
```

## The idea

A practical multimodal pipeline arranges checks from cheapest to most expensive so heavy models only inspect promising candidates.

1. **Format and size checks.** Drop failed downloads, unreadable files, tiny thumbnails and extreme banners whose aspect ratio distorts visual content when resized. These checks read metadata and cost almost nothing.
2. **Deduplication.** Exact byte hashing (such as SHA-256) removes identical copies. Perceptual hashing shrinks an image to a tiny grayscale pattern so resized or recompressed copies still collide. Deduplication reduces memorisation and prevents leaked duplicates from inflating validation scores.
3. **Alignment filtering.** Only after cheap filters run do you encode image and caption with a pretrained contrastive model and discard pairs below a similarity threshold $\tau$. Setting $\tau$ too low admits bad captions; setting it too high throws away rare valid scenes.
4. **Sequence packing.** Multimodal examples vary widely in length. Putting one short sample into each fixed context window fills most slots with padding tokens. Packing concatenates several examples inside one window so attention spends its budget on real tokens (with attention masks preventing cross-example leakage).

## The formulas

Across $S$ sequential filtering stages, the cumulative yield $Y$ is the product of each stage's survival rate $r_s$:

$$
Y = \prod_{s=1}^{S} r_s = \frac{N_{\text{kept}}}{N_{\text{raw}}}
$$

Here $N_{\text{raw}}$ is the starting record count and $N_{\text{kept}}$ is the number left after the final stage.

On a labeled audit subset tested at threshold $\tau$, alignment filter quality uses precision and recall:

$$
\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}
$$

Here $\text{TP}$ counts good pairs kept, $\text{FP}$ counts bad pairs kept and $\text{FN}$ counts good pairs wrongly dropped.

When packing $m$ examples of lengths $\ell_1, \dots, \ell_m$ into fixed bins of capacity $C$ tokens (across $B$ total bins), packing efficiency $\eta$ is the fraction of slots holding real tokens:

$$
\eta = \frac{\sum_{i=1}^{m} \ell_i}{B \cdot C}
$$

## The worked example

**Staged yield.** Start with 1000 illustrative web records:

| Stage | Records kept | Stage rate $r_s$ | Cumulative yield $Y$ |
|---|---|---|---|
| Raw web records | 1000 | 1.000 | 1.000 |
| Download and format | 820 | 0.820 | 0.820 |
| Size and aspect ratio | 680 | 0.829 | 0.680 |
| Deduplication | 570 | 0.838 | 0.570 |
| Alignment filter | 380 | 0.667 | 0.380 |

Only 38.0% of raw records survive. Running the expensive alignment scorer after deduplication saved it from encoding 430 broken, tiny or duplicate items.

**Alignment threshold sweep.** Test three thresholds on the 10 illustrative audit pairs from the sketch (five good pairs with scores 0.39, 0.36, 0.33, 0.28 and 0.23; five bad pairs with scores 0.30, 0.26, 0.21, 0.18 and 0.12):

| Threshold $\tau$ | Kept | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|---|
| 0.20 | 8 | 5 | 3 | 0 | 0.625 | 1.000 |
| 0.25 | 6 | 4 | 2 | 1 | 0.667 | 0.800 |
| 0.32 | 3 | 3 | 0 | 2 | 1.000 | 0.600 |

At $\tau = 0.20$, every good pair survives (recall 1.000) but three bad pairs leak in. Raising $\tau$ to 0.32 removes every bad pair (precision 1.000) but discards two good pairs, dropping recall to 0.600.

**Sequence packing.** Six illustrative multimodal examples have token lengths 180, 240, 130, 95, 210 and 160 (total 1015 tokens). The model context capacity is $C = 512$ tokens.

- **Naive batching** puts one example per slot: $6 \times 512 = 3072$ total slots, with 2057 padding tokens and efficiency $\eta = 1015 / 3072 = 0.330$.
- **First-fit decreasing packing** sorts longest first and packs into the earliest bin that fits: `[240, 210]`, `[180, 160, 130]` and `[95]`. That needs only 3 bins ($3 \times 512 = 1536$ slots), cutting padding to 521 tokens and doubling efficiency to $\eta = 0.661$ (a 50.0% slot reduction).

## Code

This script reproduces the pipeline yield table, the threshold audit sweep and the packing comparison using the standard library.

```python
# 1. Staged pipeline yield
stages = [
    ("raw web records", 1000),
    ("download & format", 820),
    ("size & aspect ratio", 680),
    ("deduplication", 570),
    ("alignment filter", 380),
]
prev = stages[0][1]
for name, count in stages:
    print(f"{name:22s}: kept={count:4d}, rate={count/prev:.3f}, yield={count/1000:.3f}")
    prev = count

# 2. Alignment threshold sweep on 10 illustrative pairs: (score, is_good)
audit = [
    (0.39, 1), (0.36, 1), (0.33, 1), (0.30, 0), (0.28, 1),
    (0.26, 0), (0.23, 1), (0.21, 0), (0.18, 0), (0.12, 0),
]
for tau in (0.20, 0.25, 0.32):
    tp = sum(1 for s, y in audit if s >= tau and y == 1)
    fp = sum(1 for s, y in audit if s >= tau and y == 0)
    fn = sum(1 for s, y in audit if s < tau and y == 1)
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    print(f"tau={tau:.2f}: kept={tp+fp}, TP={tp}, FP={fp}, FN={fn}, "
          f"precision={prec:.3f}, recall={rec:.3f}")

# 3. First-fit decreasing packing into C = 512 token bins
lengths = [180, 240, 130, 95, 210, 160]
cap = 512
naive_slots = len(lengths) * cap
bins = []
for L in sorted(lengths, reverse=True):
    for b in bins:
        if sum(b) + L <= cap:
            b.append(L)
            break
    else:
        bins.append([L])
packed_slots = len(bins) * cap
print(f"naive:  {len(lengths)} bins, slots={naive_slots}, eff={sum(lengths)/naive_slots:.3f}, pad={naive_slots-sum(lengths)}")
print(f"packed: {len(bins)} bins {bins}, slots={packed_slots}, eff={sum(lengths)/packed_slots:.3f}, pad={packed_slots-sum(lengths)}")
print(f"slot reduction: {(1 - packed_slots / naive_slots) * 100:.1f}%")
```

## Where this shows up in LLMs

Large vision-language datasets routinely combine metadata filtering, perceptual deduplication and contrastive alignment scoring inspired by CLIP (Radford et al., "Learning Transferable Visual Models From Natural Language Supervision", 2021). During training, packing short image-text and document examples into fixed context windows with block-diagonal attention masks keeps GPU utilisation high instead of burning compute on padding tokens.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why should format checks and deduplication run before neural alignment scoring?",
      "options": [
        "Neural scorers require images to be shuffled alphabetically",
        "Alignment scores are always negative on raw downloads",
        "Deduplication cannot run after a neural encoder is loaded",
        "Cheap checks remove broken and duplicate files before paying GPU cost for encoding"
      ],
      "answer": 3,
      "explain": "Running metadata filters and hashing first saves the neural encoder from wasting compute on unreadable, tiny or repeated items."
    },
    {
      "q": "What kind of duplicate does perceptual hashing catch that SHA-256 byte hashing misses?",
      "options": [
        "Two exact byte-for-byte copies of the same PNG",
        "A resized or recompressed version of the same image",
        "A caption translated into another language",
        "Two different images with the same filename"
      ],
      "answer": 1,
      "explain": "Changing file size or JPEG compression changes the raw bytes completely, so SHA-256 will not match. Perceptual hashes compare coarse visual structure instead."
    },
    {
      "q": "In the worked example's 10-pair audit, what happens when the alignment threshold rises from 0.20 to 0.32?",
      "options": [
        "Both precision and recall increase to 1.000",
        "Precision drops from 1.000 to 0.625",
        "Precision rises from 0.625 to 1.000, while recall drops from 1.000 to 0.600",
        "The number of kept pairs stays at 8"
      ],
      "answer": 2,
      "explain": "Raising the threshold removes all 3 false positives (precision reaches 1.000), but also discards 2 true matches (scores 0.28 and 0.23), lowering recall from 1.000 to 0.600."
    },
    {
      "q": "With bin capacity C = 512 in the worked example, why does first-fit decreasing packing cut slot usage by 50.0%?",
      "options": [
        "It fits the six examples (total 1015 tokens) into 3 bins instead of 6",
        "It truncates every example to half its original length",
        "It discards the shortest example (95 tokens)",
        "It doubles the model's context capacity to 1024 tokens"
      ],
      "answer": 0,
      "explain": "Naive batching uses 6 bins (3072 slots), whereas packing places all six examples into 3 bins (1536 slots), doubling efficiency from 0.330 to 0.661 without dropping tokens."
    }
  ]
}
```
