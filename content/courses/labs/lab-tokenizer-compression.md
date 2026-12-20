---
title: "Lab: tokenizer compression"
summary: "Run byte-pair encoding merges on a tiny corpus and measure how a growing vocabulary shortens token sequences."
---

Modern language models do not read raw characters or full words. They rely on subword tokenizers such as byte-pair encoding (BPE), a compression method adapted from Gage (1994) by Sennrich, Haddow, and Birch (2016). Every merge trades one extra vocabulary entry for shorter sequences across the corpus.

## Hypothesis

Each BPE merge should strictly increase the vocabulary size by 1 and reduce the total corpus token count by the frequency of the merged pair. Because the most frequent pairs disappear first, early merges should deliver larger compression gains per new token than later merges.

## Interactive experiment

Click anywhere on the slider at the bottom (or drag left and right) to step from 0 to 5 BPE merges on the toy corpus `low_ (5), lower_ (2), newer_ (4), wider_ (3)`. The underscore marks the end of a word. Watch the blue bars shrink as adjacent pairs merge into reusable subwords, and watch the compression ratio climb toward 2.0.

```p5
// @title Byte-pair encoding merges
// @height 360
// @caption Drag the slider to step through 0 to 5 BPE merges and watch sequence length drop.
function sketch(p, size) {
  var step = 0;
  var dragging = false;
  var stages = [
    { merge: "none (characters)", vocab: 9, counts: [20, 12, 24, 18], sample: "l o w _ | l o w e r _ | n e w e r _ | w i d e r _" },
    { merge: "e + r -> er (9)", vocab: 10, counts: [20, 10, 20, 15], sample: "l o w _ | l o w er _ | n e w er _ | w i d er _" },
    { merge: "er + _ -> er_ (9)", vocab: 11, counts: [20, 8, 16, 12], sample: "l o w _ | l o w er_ | n e w er_ | w i d er_" },
    { merge: "l + o -> lo (7)", vocab: 12, counts: [15, 6, 16, 12], sample: "lo w _ | lo w er_ | n e w er_ | w i d er_" },
    { merge: "lo + w -> low (7)", vocab: 13, counts: [10, 4, 16, 12], sample: "low _ | low er_ | n e w er_ | w i d er_" },
    { merge: "low + _ -> low_ (5)", vocab: 14, counts: [5, 4, 16, 12], sample: "low_ | low er_ | n e w er_ | w i d er_" }
  ];
  var labels = ["low_ (x5)", "lower_ (x2)", "newer_ (x4)", "wider_ (x3)"];

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function updateSlider() {
    var L = 56, R = p.width - 40;
    var ratio = p.constrain((p.mouseX - L) / (R - L), 0, 1);
    step = Math.round(ratio * 5);
  }

  p.mousePressed = function () {
    if (p.mouseY > p.height - 70 && p.mouseY < p.height - 10) {
      dragging = true;
      updateSlider();
    }
  };

  p.mouseDragged = function () {
    if (dragging) updateSlider();
  };

  p.mouseReleased = function () {
    dragging = false;
  };

  p.draw = function () {
    p.background(250, 250, 251);
    var s = stages[step];
    var total = 0;
    var i;
    for (i = 0; i < s.counts.length; i++) total += s.counts[i];
    var ratio = 74 / total;

    var L = 56, R = p.width - 40, T = 76, B = p.height - 96;
    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.textSize(13);
    p.text("Merge " + step + ": " + s.merge + "   Vocab: " + s.vocab + "   Tokens: " + total + "   Ratio: " + ratio.toFixed(3), L, 16);
    p.fill(14, 140, 122);
    p.text(s.sample, L, 38);

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 24; g += 6) {
      var gy = B - (g / 24) * (B - T);
      p.line(L, gy, R, gy);
      p.noStroke();
      p.fill(110, 118, 129);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(g, L - 8, gy);
      p.stroke(20, 24, 31, 30);
    }

    p.stroke(20, 24, 31);
    p.line(L, B, R, B);

    var slot = (R - L) / labels.length;
    var barW = slot * 0.52;
    for (i = 0; i < labels.length; i++) {
      var cx = L + slot * i + slot / 2;
      var bh = (s.counts[i] / 24) * (B - T);
      p.noStroke();
      p.fill(36, 70, 216);
      p.rect(cx - barW / 2, B - bh, barW, bh, 3);
      p.fill(20, 24, 31);
      p.textAlign(p.CENTER, p.BOTTOM);
      p.textSize(13);
      p.text(s.counts[i], cx, B - bh - 6);
      p.textAlign(p.CENTER, p.TOP);
      p.text(labels[i], cx, B + 8);
    }

    var sy = p.height - 42;
    var sx = L + (step / 5) * (R - L);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(4);
    p.line(L, sy, R, sy);
    p.stroke(14, 140, 122);
    p.line(L, sy, sx, sy);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(sx, sy, 16);
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.TOP);
    p.text("0 merges", L, sy + 14);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("5 merges", R, sy + 14);
  };
}
```

## The formula

We measure compression as the average number of initial characters (including the word-end marker) represented by each token:

$$
R_k = \frac{N_0}{N_k}, \qquad N_k = N_{k-1} - c_k
$$

Here $N_0$ is the character-level token count before any merges, $N_k$ is the corpus token count after $k$ merges, and $c_k$ is the frequency of the adjacent symbol pair merged at step $k$. Higher $R_k$ means shorter sequences for the transformer to process.

When two pairs tie for the highest count, a deterministic tie-breaker (such as picking the lexicographically smallest pair) makes the merge order reproducible.

## Worked example

Start with this illustrative corpus of 14 word occurrences: `"low_"` (5 times), `"lower_"` (2 times), `"newer_"` (4 times), and `"wider_"` (3 times). Before merging, every character plus `_` is its own token.

The initial vocabulary has 9 symbols: `_`, `d`, `e`, `i`, `l`, `n`, `o`, `r`, and `w`. The total token count is $N_0 = 5(4) + 2(6) + 4(6) + 3(6) = 20 + 12 + 24 + 18 = 74$, so $R_0 = 1.000$.

1. **Merge 1:** `('e', 'r')` and `('r', '_')` tie at count 9. Alphabetical order picks `e + r -> er`. The corpus drops by 9 to $N_1 = 65$ tokens (vocab 10, $R_1 = 74/65 = 1.138$).
2. **Merge 2:** `('er', '_')` wins cleanly with count 9, giving `er_`. The count drops to $N_2 = 56$ (vocab 11, $R_2 = 74/56 = 1.321$).
3. **Merge 3:** `('l', 'o')` and `('o', 'w')` tie at count 7. Alphabetical order picks `l + o -> lo`. The count drops to $N_3 = 49$ (vocab 12, $R_3 = 74/49 = 1.510$).
4. **Merge 4:** `('lo', 'w')` wins cleanly with count 7, forming `low`. The count drops to $N_4 = 42$ (vocab 13, $R_4 = 74/42 = 1.762$).
5. **Merge 5:** `('low', '_')` wins cleanly with count 5, forming `low_`. The count drops to $N_5 = 37$ (vocab 14, $R_5 = 74/37 = 2.000$).

Notice how the pairs saved 9, 9, 7, 7, and 5 tokens in order: non-increasing returns as the most frequent patterns are absorbed.

## Run the experiment in Python

This script runs the exact BPE merge loop and prints each step's pair, vocabulary size, token count, and compression ratio.

```python
from collections import Counter

corpus = {
    tuple("low_"): 5,
    tuple("lower_"): 2,
    tuple("newer_"): 4,
    tuple("wider_"): 3,
}

def count_tokens(corp):
    return sum(len(word) * freq for word, freq in corp.items())

def get_pairs(corp):
    pairs = Counter()
    for word, freq in corp.items():
        for i in range(len(word) - 1):
            pairs[(word[i], word[i + 1])] += freq
    return pairs

def merge_pair(corp, pair):
    a, b = pair
    updated = {}
    for word, freq in corp.items():
        out = []
        i = 0
        while i < len(word):
            if i + 1 < len(word) and word[i] == a and word[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(word[i])
                i += 1
        updated[tuple(out)] = freq
    return updated

n0 = count_tokens(corpus)
vocab = {ch for word in corpus for ch in word}
print(f"step=0 vocab={len(vocab)} tokens={n0} ratio=1.000")

for step in range(1, 6):
    pairs = get_pairs(corpus)
    best = min(pairs, key=lambda p: (-pairs[p], p))
    freq = pairs[best]
    corpus = merge_pair(corpus, best)
    vocab.add(best[0] + best[1])
    nk = count_tokens(corpus)
    print(f"step={step} merge={best[0]}+{best[1]} count={freq} vocab={len(vocab)} tokens={nk} ratio={round(n0 / nk, 3)}")
```

## Results table to fill in

Extend the Python loop to `range(1, 8)` to observe merges 6 and 7, then complete the blank rows below.

| Merge step $k$ | Merged pair | Frequency $c_k$ | Vocab size | Total tokens $N_k$ | Compression ratio $R_k$ |
|---|---|---|---|---|---|
| 0 | None | - | 9 | 74 | 1.000 |
| 1 | `e + r` | 9 | 10 | 65 | 1.138 |
| 2 | `er + _` | 9 | 11 | 56 | 1.321 |
| 3 | `l + o` | 7 | 12 | 49 | 1.510 |
| 4 | `lo + w` | 7 | 13 | 42 | 1.762 |
| 5 | `low + _` | 5 | 14 | 37 | 2.000 |
| 6 | Fill from Python | Fill in | Fill in | Fill in | Fill in |
| 7 | Fill from Python | Fill in | Fill in | Fill in | Fill in |

## What to observe and common mistakes

Look at the word bars as you drag from step 0 to step 5. Not every word shrinks at the same rate: `"low_"` collapses from 20 total tokens down to 5 because its frequent stem and ending merge early, while `"wider_"` shrinks far more modestly because its middle characters `"w i d"` never combine during the first five rounds.

A common mistake when evaluating a tokenizer is testing compression only on the training corpus. BPE learns its merge list greedily from the frequencies it sees during training. Once you run those same merges on unseen words, rare spellings fall back to single characters and lose their compression gain. Keeping the end-of-word marker `_` also matters: without a boundary marker, BPE could merge the final letter of one word with the start of the next and blur word edges.

As an extension, add a brand-new unseen word (such as `"slowest_"`) to the Python script after training the 5 merges and apply the learned merge list strictly in order. Compare how many tokens it takes before and after merging, and notice which characters remain unmerged because they never formed a winning training pair.

## Where this shows up in LLMs

Large vocabulary sizes let a model compress common words and code idioms into single tokens, stretching its effective context window and speeding up decoding. The trade-off is memory and compute in the embedding and output projection matrices, which scale directly with vocabulary size. Because languages with fewer training examples get merged less often, they often suffer worse compression ratios and slower inference than English.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "After merge 2 (er + _ -> er_) in the worked example, how many total tokens remain in the corpus?",
      "options": ["65", "56", "49", "37"],
      "answer": 1,
      "explain": "Starting from 74 tokens, merge 1 removes 9 (leaving 65) and merge 2 removes 9 more (leaving 56)."
    },
    {
      "q": "Why does the sequence of token savings (9, 9, 7, 7, 5) never increase across BPE steps?",
      "options": [
        "Because vocabulary size shrinks each step",
        "Because underscores are deleted after step 2",
        "Because BPE always merges the highest-frequency remaining pair",
        "Because every word has length 4"
      ],
      "answer": 2,
      "explain": "Greedy merging selects the single most frequent adjacent pair at each round, so later rounds pick pairs with equal or lower counts."
    },
    {
      "q": "What is the main cost of choosing a much larger BPE vocabulary in an LLM?",
      "options": [
        "Larger embedding and output projection tables",
        "Attention can no longer use a causal mask",
        "Every sequence becomes longer",
        "Floating-point precision drops to 8 bits"
      ],
      "answer": 0,
      "explain": "Every vocabulary entry needs its own embedding vector and output logit weight, increasing parameter count and softmax compute per step."
    }
  ]
}
```
