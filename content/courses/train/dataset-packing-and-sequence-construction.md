---
title: "Dataset packing and sequence construction"
summary: "Packing merges short examples into fixed-length sequences to cut padding waste, while position resets and block masks keep separate documents isolated."
---

GPUs process batches as rectangular tensors, so every row in a batch has to share the same sequence length $L$. When short training examples are padded out to $L$, most compute goes to empty pad tokens that carry no loss. Packing concatenates several short examples into one row, saving that compute, but naive packing lets later examples attend to earlier unrelated ones.

Drag the slider below to change the context length $L$, and switch between padded, packed without a mask, and packed with a block-diagonal mask. Watch both the padding waste bar and the first row's attention grid update.

```p5
// @title Packing waste and cross-document attention leakage
// @height 340
// @caption Switch modes and drag the context length slider to compare waste and leaked pairs.
function sketch(p, size) {
  var lengths = [5, 8, 5, 7, 4, 3];
  var L = 12;
  var mode = 2; // 0 padded, 1 packed unmasked, 2 packed masked
  var labels = ["Padded", "Packed (no mask)", "Packed (masked)"];
  var dragging = false;
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  function btnRect(i) {
    var gap = 8, bw = Math.min(150, (p.width - 40 - 2 * gap) / 3);
    var sx = (p.width - (bw * 3 + 2 * gap)) / 2;
    return { x: sx + i * (bw + gap), y: 18, w: bw, h: 30 };
  }
  function sliderRect() { return { x: 170, y: 64, w: Math.max(120, p.width - 194), h: 16 }; }
  function updateL() {
    var s = sliderRect();
    L = Math.round(8 + p.constrain((p.mouseX - s.x) / s.w, 0, 1) * 8);
  }
  p.mousePressed = function () {
    for (var i = 0; i < 3; i++) {
      var b = btnRect(i);
      if (p.mouseX >= b.x && p.mouseX <= b.x + b.w && p.mouseY >= b.y && p.mouseY <= b.y + b.h) { mode = i; }
    }
    var s = sliderRect();
    if (p.mouseX >= s.x - 8 && p.mouseX <= s.x + s.w + 8 && p.mouseY >= s.y - 10 && p.mouseY <= s.y + s.h + 10) {
      dragging = true; updateL();
    }
  };
  p.mouseDragged = function () { if (dragging) { updateL(); } };
  p.mouseReleased = function () { dragging = false; };
  function packFFD(maxLen) {
    var sorted = lengths.slice().sort(function (a, b) { return b - a; }), bins = [];
    for (var i = 0; i < sorted.length; i++) {
      var v = sorted[i], placed = false;
      for (var j = 0; j < bins.length; j++) {
        var sum = bins[j].reduce(function (a, c) { return a + c; }, 0);
        if (sum + v <= maxLen) { bins[j].push(v); placed = true; break; }
      }
      if (!placed) { bins.push([v]); }
    }
    return bins;
  }
  p.draw = function () {
    p.background(250, 250, 251);
    p.textSize(13);
    for (var i = 0; i < 3; i++) {
      var b = btnRect(i);
      p.stroke(mode === i ? p.color(36, 70, 216) : p.color(20, 24, 31, 30));
      p.strokeWeight(1.5);
      p.fill(mode === i ? p.color(36, 70, 216) : p.color(250, 250, 251));
      p.rect(b.x, b.y, b.w, b.h, 6);
      p.noStroke();
      p.fill(mode === i ? p.color(250, 250, 251) : p.color(20, 24, 31));
      p.textAlign(p.CENTER, p.CENTER);
      p.text(labels[i], b.x + b.w / 2, b.y + b.h / 2);
    }
    var s = sliderRect();
    p.fill(20, 24, 31); p.textAlign(p.LEFT, p.CENTER); p.text("Context length L = " + L, 20, s.y + s.h / 2);
    p.stroke(20, 24, 31, 30); p.strokeWeight(4); p.line(s.x, s.y + s.h / 2, s.x + s.w, s.y + s.h / 2);
    p.noStroke(); p.fill(255, 79, 31); p.circle(s.x + ((L - 8) / 8) * s.w, s.y + s.h / 2, 14);
    var rows = mode === 0 ? lengths.map(function (v) { return [v]; }) : packFFD(L);
    var slots = rows.length * L, waste = (1 - 32 / slots) * 100;
    var gridSize = Math.min(168, p.width * 0.32), leftW = p.width - gridSize - 64, cellW = leftW / L;
    var rowY = 104, rowH = 22;
    for (var r = 0; r < rows.length; r++) {
      var y = rowY + r * (rowH + 6);
      p.stroke(20, 24, 31, 30); p.strokeWeight(1); p.fill(250, 250, 251);
      p.rect(20, y, leftW, rowH, 3);
      var cx = 20;
      for (var d = 0; d < rows[r].length; d++) {
        p.noStroke();
        if (d % 3 === 0) { p.fill(36, 70, 216); }
        else if (d % 3 === 1) { p.fill(14, 140, 122); }
        else { p.fill(255, 79, 31); }
        p.rect(cx, y + 1, rows[r][d] * cellW - 2, rowH - 2, 3);
        cx += rows[r][d] * cellW;
      }
    }
    var r0 = rows[0], docIds = [];
    for (var m = 0; m < r0.length; m++) { for (var n = 0; n < r0[m]; n++) { docIds.push(m); } }
    var gx = p.width - gridSize - 24, gy = 104, csz = gridSize / L, leaked = 0;
    for (var qi = 0; qi < docIds.length; qi++) {
      for (var ki = 0; ki <= qi; ki++) {
        var same = docIds[qi] === docIds[ki];
        if (!same && mode === 1) { leaked++; p.fill(255, 79, 31); }
        else if (same) { p.fill(14, 140, 122); }
        else { p.fill(20, 24, 31, 30); }
        p.noStroke(); p.rect(gx + ki * csz, gy + qi * csz, csz - 1, csz - 1);
      }
    }
    p.fill(20, 24, 31); p.textAlign(p.LEFT, p.BOTTOM); p.text("Row 1 mask", gx, gy - 6);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Rows: " + rows.length + "   Slots: " + slots + "   Padding waste: " + waste.toFixed(1) + "%   Row 1 leaked pairs: " + leaked, 20, p.height - 46);
    p.fill(14, 140, 122); p.text("Valid same-doc", 20, p.height - 24);
    p.textAlign(p.CENTER, p.TOP);
    p.fill(255, 79, 31); p.text("Cross-doc leak", p.width / 2, p.height - 24);
    p.textAlign(p.RIGHT, p.TOP);
    p.fill(110, 118, 129); p.text("Blocked / pad", p.width - 20, p.height - 24);
  };
}
```

## Packing strategies

Three common ways to turn variable-length examples into fixed-length rows of length $L$ behave very differently on waste:

- **Naive padding.** Place one example per row and pad the rest with pad tokens. Simple, but short examples waste most of each row.
- **Sequential (next-fit) packing.** Append examples to the current row in dataset order; when the next example does not fit, close the row and start a new one. Fast to stream, though a large example following a medium one leaves a big gap.
- **First-fit decreasing (FFD).** Sort a buffer of examples from longest to shortest, then place each into the first open row with enough remaining space. Sorting lets short examples plug gaps left by long ones.

For long documents that exceed $L$, pretraining pipelines usually **chunk** text into consecutive windows of length $L$ instead of discarding the tail. For instruction data, naive **truncation** is risky because the answer often sits at the end of the prompt.

## Padding waste and attention leakage

Across $N$ examples of lengths $\ell_1, \dots, \ell_N$ packed into $B$ rows of fixed length $L$, the padding waste fraction is:

$$
W = 1 - \frac{\sum_{i=1}^{N} \ell_i}{B \cdot L}
$$

Here $N$ is the number of examples, $\ell_i$ is the length in tokens of example $i$, $B$ is the number of fixed-length rows, and $L$ is the context length.

Once several documents share one row, a standard causal mask only prevents looking forward. It does not prevent document $s$ from attending back to an earlier document $r$. For a packed row holding documents of lengths $a_1, \dots, a_k$, the number of leaked cross-document causal pairs is:

$$
C_{\text{leak}} = \sum_{1 \le r < s \le k} a_r \, a_s
$$

Here $k$ is the number of documents in the row, and $a_r$ is the token length of document $r$. Every token in a later document attends to every token in each earlier document, giving $a_r a_s$ unwanted pairs between them.

## Isolating packed documents

Three safeguards make packed SFT behave like separate single-document examples:

- **Block-diagonal causal mask.** Build a document-ID vector for each row (`[0,0,...,1,1,...]`) and allow attention only when the key position is both earlier than or equal to the query and shares the same document ID.
- **Position ID reset.** Restart position indices at `0, 1, 2, ...` for every document inside the row. Otherwise a short question packed at offset 1,500 receives position embeddings as if it were the middle of a long essay.
- **Boundary loss masking.** Do not ask the final token of document A to predict the first token of document B. Mask that cross-document target (or keep `<|end|>` as the final active target of document A).

In pretraining on general web prose, teams often skip block masks and simply separate documents with an end-of-sequence token to maximize kernel throughput. For instruction tuning and preference data, cross-document leakage mixes unrelated prompts and answers, so isolation matters far more.

## The worked example

Take six short examples with lengths `[5, 8, 5, 7, 4, 3]` (total `32` tokens) and fixed context length `L = 12`.

| Strategy | Row layout | Rows ($B$) | Total slots ($B \cdot L$) | Pad tokens | Waste ($W$) |
|---|---|---|---|---|---|
| Naive padding | `[5], [8], [5], [7], [4], [3]` | 6 | 72 | 40 | 55.6% |
| Sequential (next-fit) | `[5], [8], [5, 7], [4, 3]` | 4 | 48 | 16 | 33.3% |
| First-fit decreasing | `[8, 4], [7, 5], [5, 3]` | 3 | 36 | 4 | 11.1% |

Naive padding uses `72 / 36 = 2.0x` as many sequence slots as FFD, and sequential packing uses `48 / 36 = 1.33x` as many.

Now measure cross-document leakage in the three FFD rows when no block mask is applied:

- Row 1 `[8, 4]`: total causal pairs $12 \times 13 / 2 = 78$, leaked pairs $8 \times 4 = 32$ (`41.0%`).
- Row 2 `[7, 5]`: total causal pairs `78`, leaked pairs $7 \times 5 = 35$ (`44.9%`).
- Row 3 `[5, 3]`: total causal pairs $8 \times 9 / 2 = 36$, leaked pairs $5 \times 3 = 15$ (`41.7%`).

Across all three rows, `82` out of `192` causal attention pairs (`42.7%`) leak across document boundaries. Adding the block-diagonal mask removes all 82 leaked pairs while keeping the 3-row speedup. For row 1 `[8, 4]`, document IDs are `[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]` and reset position IDs are `[0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3]`.

## Code

This script reproduces the packing layouts, waste percentages, leaked pair counts, and row 1 matrix verification.

```python
import numpy as np

lengths = [5, 8, 5, 7, 4, 3]
L = 12
total_tokens = sum(lengths)

def next_fit(seq, max_len):
    bins = [[]]
    for l in seq:
        if sum(bins[-1]) + l <= max_len:
            bins[-1].append(l)
        else:
            bins.append([l])
    return bins

def first_fit(seq, max_len):
    bins = []
    for l in seq:
        for b in bins:
            if sum(b) + l <= max_len:
                b.append(l)
                break
        else:
            bins.append([l])
    return bins

seq_bins = next_fit(lengths, L)
ffd_bins = first_fit(sorted(lengths, reverse=True), L)

for name, bins in [
    ("naive", [[l] for l in lengths]),
    ("sequential", seq_bins),
    ("ffd", ffd_bins),
]:
    slots = len(bins) * L
    waste = 1 - total_tokens / slots
    print(f"{name}: bins={bins}, rows={len(bins)}, slots={slots}, waste={round(waste * 100, 1)}%")

print("slot ratio naive/ffd:", round((len(lengths) * L) / (len(ffd_bins) * L), 2))
print("slot ratio seq/ffd:", round((len(seq_bins) * L) / (len(ffd_bins) * L), 2))

total_causal = 0
total_leaked = 0
for i, row in enumerate(ffd_bins, start=1):
    s = sum(row)
    cp = s * (s + 1) // 2
    lp = sum(row[a] * row[b] for a in range(len(row)) for b in range(a + 1, len(row)))
    total_causal += cp
    total_leaked += lp
    print(f"ffd row {i} {row}: causal={cp}, leaked={lp} ({round(lp / cp * 100, 1)}%)")
print(f"total: causal={total_causal}, leaked={total_leaked} ({round(total_leaked / total_causal * 100, 1)}%)")

# Verify row 1 [8, 4] using an explicit mask matrix
doc_ids = np.array([0] * 8 + [1] * 4)
pos_ids = np.array(list(range(8)) + list(range(4)))
causal = np.tril(np.ones((12, 12), dtype=bool))
same_doc = doc_ids[:, None] == doc_ids[None, :]
print("row 1 pos_ids:", pos_ids.tolist())
print("matrix check: causal=", int(causal.sum()), "valid=", int((causal & same_doc).sum()), "leaked=", int((causal & ~same_doc).sum()))
```

## Where this shows up in LLMs

Large pretraining and post-training pipelines pack sequences inside their data loaders because real token lengths span orders of magnitude, from one-line questions to multi-page documents. Modern fast attention kernels support variable-length document boundaries directly via cumulative sequence lengths, letting models keep block-diagonal isolation and reset positions without materializing a dense $L \times L$ mask matrix in memory.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example with L = 12, how many sequence slots does first-fit decreasing save compared with naive padding?",
      "options": ["36 slots (72 down to 36)", "12 slots (48 down to 36)", "24 slots (72 down to 48)", "4 slots (36 down to 32)"],
      "answer": 0,
      "explain": "Naive padding needs 6 rows of 12 (72 slots) while FFD packs all six examples into 3 rows of 12 (36 slots), saving 36 slots. The 12-slot saving compares sequential packing (48) with FFD (36)."
    },
    {
      "q": "Why should position IDs reset to 0 at the start of each packed document?",
      "options": [
        "To shorten the batch size",
        "To stop the tokenizer from adding special tokens",
        "So each packed document gets the same positional encoding it would see alone at inference",
        "To turn causal attention into bidirectional attention"
      ],
      "answer": 2,
      "explain": "At inference a short prompt starts at position 0. Without resets, packed documents see large offset positions they will not encounter on their own."
    },
    {
      "q": "A packed row holds two documents of lengths 6 and 4 with no block-diagonal mask. How many cross-document causal pairs leak?",
      "options": ["10", "24", "55", "31"],
      "answer": 1,
      "explain": "Every one of the 4 tokens in the second document can attend to all 6 tokens in the first, giving 6 * 4 = 24 leaked pairs. The value 55 is the total number of causal pairs in a length-10 row, and 31 is the valid same-document count."
    },
    {
      "q": "What is the main risk of using plain truncation on long instruction-tuning examples?",
      "options": [
        "It increases padding waste on short examples",
        "It resets position IDs incorrectly",
        "It doubles the memory needed for attention masks",
        "It can cut off the assistant's answer at the end of the sequence"
      ],
      "answer": 3,
      "explain": "In SFT data the response usually appears after the prompt. Truncating at fixed length L may drop the entire reply or its stop token while leaving only the prompt."
    }
  ]
}
```
