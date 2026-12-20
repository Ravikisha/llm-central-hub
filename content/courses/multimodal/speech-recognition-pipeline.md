---
title: "Speech recognition pipeline"
summary: "A speech model turns audio frames into character probabilities, and CTC decoding collapses repeats and removes blank symbols to produce text."
---

Spoken words stretch and shrink in time. One speaker says "bee" over 20 audio frames, another says it over 40, and the raw audio never marks where one letter ends and the next begins. A speech recognition pipeline must turn a sequence of acoustic frames into a shorter sequence of characters without knowing the alignment in advance.

Drag left and right across the chart below to step through 7 acoustic frames. Each bar shows the model's probability for one symbol in the vocabulary: the blank `_`, `b`, `e`, or `t`. The cobalt bar marks the most likely symbol in that frame. Watch the three lines at the bottom build the raw frame path, collapse consecutive repeats, and strip the blanks to read out the word.

```p5
// @title Greedy CTC decoding across 7 frames
// @height 370
// @caption Drag left and right to move the orange frame cursor and watch CTC collapse repeats and drop blanks.
function sketch(p, size) {
  var vocab = ["_", "b", "e", "t"];
  var probs = [
    [0.10, 0.70, 0.10, 0.10],
    [0.25, 0.55, 0.10, 0.10],
    [0.65, 0.15, 0.15, 0.05],
    [0.10, 0.05, 0.75, 0.10],
    [0.60, 0.05, 0.30, 0.05],
    [0.10, 0.05, 0.80, 0.05],
    [0.20, 0.05, 0.60, 0.15]
  ];
  var T = probs.length;
  var cursor = 6;
  var raw = [];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
    for (var t = 0; t < T; t++) {
      var best = 0;
      for (var s = 1; s < vocab.length; s++) {
        if (probs[t][s] > probs[t][best]) best = s;
      }
      raw.push(vocab[best]);
    }
  };
  function updateCursor() {
    var L = 44, R = p.width - 20;
    var i = Math.floor((p.mouseX - L) / (R - L) * T);
    cursor = Math.max(0, Math.min(T - 1, i));
  }
  p.mousePressed = function () { updateCursor(); };
  p.mouseDragged = function () { updateCursor(); return false; };
  function collapseList(arr) {
    var out = [];
    for (var i = 0; i < arr.length; i++) {
      if (out.length === 0 || arr[i] !== out[out.length - 1]) out.push(arr[i]);
    }
    return out;
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 44, R = p.width - 20, top = 26, gridH = 210;
    var cw = (R - L) / T, rh = gridH / vocab.length;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var r = 0; r <= vocab.length; r++) {
      p.line(L, top + r * rh, R, top + r * rh);
    }
    for (var t = 0; t <= T; t++) {
      p.line(L + t * cw, top, L + t * cw, top + gridH);
    }
    for (var s = 0; s < vocab.length; s++) {
      p.noStroke();
      p.fill(20, 24, 31);
      p.textSize(13);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(vocab[s], L - 12, top + s * rh + rh / 2);
    }
    for (t = 0; t < T; t++) {
      var best = 0;
      for (s = 1; s < vocab.length; s++) {
        if (probs[t][s] > probs[t][best]) best = s;
      }
      for (s = 0; s < vocab.length; s++) {
        var bx = L + t * cw + 8;
        var bw = cw - 16;
        var bh = probs[t][s] * (rh - 12);
        var by = top + (s + 1) * rh - 6 - bh;
        p.noStroke();
        if (s === best) { p.fill(36, 70, 216); } else { p.fill(110, 118, 129); }
        p.rect(bx, by, bw, Math.max(2, bh));
      }
      if (t <= cursor) { p.fill(20, 24, 31); } else { p.fill(110, 118, 129); }
      p.textSize(13);
      p.textAlign(p.CENTER, p.TOP);
      p.text("f" + (t + 1) + ": " + raw[t], L + t * cw + cw / 2, top + gridH + 8);
    }
    p.noFill();
    p.stroke(255, 79, 31);
    p.strokeWeight(2);
    p.rect(L + cursor * cw, top, cw, gridH);
    var prefix = raw.slice(0, cursor + 1);
    var collapsed = collapseList(prefix);
    var text = collapsed.filter(function (c) { return c !== "_"; }).join("");
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Raw path (f1 to f" + (cursor + 1) + "): " + prefix.join(" "), L, top + gridH + 40);
    p.fill(14, 140, 122);
    p.text("Collapse repeats: " + collapsed.join(" "), L, top + gridH + 64);
    p.fill(255, 79, 31);
    p.text("Remove blanks: \"" + text + "\"", L, top + gridH + 88);
  };
}
```

## The idea

A classic speech recognition pipeline moves through four stages. First, the waveform becomes a sequence of short acoustic frames (such as log-mel spectrogram vectors from the audio lesson). Second, an acoustic encoder reads those frames and outputs, for every frame, a probability distribution over a vocabulary of characters or subwords. Third, a decoder converts those frame-level probabilities into text. Fourth, an optional language model can re-score candidate transcripts so plausible phrasing wins over awkward spellings.

The tricky part is stage three. Because there are many more frames than letters, one spoken sound spans several consecutive frames. **Connectionist Temporal Classification (CTC)**, introduced by Graves et al. (*Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks*, 2006), solves this alignment problem by adding one special **blank** symbol (written `_` here) to the vocabulary.

To decode a sequence of frame predictions, CTC applies two rules in order:

1. **Collapse consecutive duplicates.** Any run of the same symbol becomes a single copy (`b b` becomes `b`, and `e e` becomes `e`).
2. **Remove blanks.** Every `_` is deleted.

The blank symbol plays two roles. It absorbs silence or uncertain transitions between sounds, and it separates repeated letters. Without a blank between two `e`s, the collapse rule would merge them into a single `e`. That is why the blank sits at frame 5 in the sketch above: it keeps the two `e`s of "bee" separate.

In **greedy decoding**, you simply pick the highest-probability symbol in each frame and apply the two rules. It is fast, though it ignores the fact that several different frame paths can collapse to the same word. During training, CTC sums the probabilities of all valid paths that collapse to the target transcript, so the model does not need hand-labelled frame boundaries.

## The formula

For a chosen frame path $\pi = (\pi_1, \dots, \pi_T)$ of length $T$, CTC treats the frame distributions as conditionally independent given the encoded audio, so the probability of one path is the product of its frame probabilities:

$$
P(\pi \mid x) = \prod_{t=1}^{T} p_t(\pi_t)
$$

Here $x$ is the input sequence of audio frames, $\pi_t$ is the symbol chosen at frame $t$, and $p_t(\pi_t)$ is the model's probability for that symbol at frame $t$. The probability of a decoded text $y$ is the sum over all paths that collapse to $y$ under the mapping $\mathcal{B}$:

$$
P(y \mid x) = \sum_{\pi : \mathcal{B}(\pi) = y} P(\pi \mid x)
$$

Here $\mathcal{B}$ applies the collapse-and-remove-blanks rule.

## The worked example

Consider this illustrative probability table over $T = 7$ frames and the 4-symbol vocabulary `{_, b, e, t}`. Each row sums to 1.00:

| Frame | `_` | `b` | `e` | `t` | Top symbol |
|---|---|---|---|---|---|
| F1 | 0.10 | **0.70** | 0.10 | 0.10 | `b` |
| F2 | 0.25 | **0.55** | 0.10 | 0.10 | `b` |
| F3 | **0.65** | 0.15 | 0.15 | 0.05 | `_` |
| F4 | 0.10 | 0.05 | **0.75** | 0.10 | `e` |
| F5 | **0.60** | 0.05 | 0.30 | 0.05 | `_` |
| F6 | 0.10 | 0.05 | **0.80** | 0.05 | `e` |
| F7 | 0.20 | 0.05 | **0.60** | 0.15 | `e` |

Follow greedy decoding step by step:

1. **Pick the top symbol per frame:** `b, b, _, e, _, e, e`.
2. **Collapse consecutive repeats:** `b, _, e, _, e`.
3. **Remove blanks:** `b, e, e`, which reads **"bee"**.

Now compute the probability of the greedy path:

$$
0.70 \times 0.55 \times 0.65 \times 0.75 \times 0.60 \times 0.80 \times 0.60 = 0.054054
$$

Another valid path also decodes to "bee": swap frame 2 from `b` (0.55) to `_` (0.25), giving `b, _, _, e, _, e, e`. That path collapses to `b, _, e, _, e` and then `"bee"`. Its probability is $0.054054 \times (0.25 / 0.55) = 0.02457$. Together, just those two paths give "bee" a combined probability of $0.054054 + 0.02457 = 0.078624$ (and all remaining valid paths add even more).

By contrast, if frame 5 flipped from `_` (0.60) to `e` (0.30), the path `b, b, _, e, e, e, e` would collapse to `b, _, e` and decode to **"be"** instead of "bee", with probability $0.054054 \times (0.30 / 0.60) = 0.027027$.

## Code

This script verifies the row sums, greedy decoding, and exact path probabilities.

```python
vocab = ["_", "b", "e", "t"]
probs = [
    [0.10, 0.70, 0.10, 0.10],
    [0.25, 0.55, 0.10, 0.10],
    [0.65, 0.15, 0.15, 0.05],
    [0.10, 0.05, 0.75, 0.10],
    [0.60, 0.05, 0.30, 0.05],
    [0.10, 0.05, 0.80, 0.05],
    [0.20, 0.05, 0.60, 0.15],
]

def ctc_collapse(path, blank="_"):
    collapsed = []
    for sym in path:
        if not collapsed or sym != collapsed[-1]:
            collapsed.append(sym)
    return "".join(sym for sym in collapsed if sym != blank)

def path_prob(path):
    total = 1.0
    for t, sym in enumerate(path):
        total *= probs[t][vocab.index(sym)]
    return total

print("row sums:", [round(sum(row), 2) for row in probs])

greedy = [vocab[row.index(max(row))] for row in probs]
print("greedy path:", " ".join(greedy))
print("greedy text:", ctc_collapse(greedy))
p_greedy = path_prob(greedy)
print("greedy prob:", round(p_greedy, 6))

alt_bee = ["b", "_", "_", "e", "_", "e", "e"]
p_alt = path_prob(alt_bee)
print("alt bee text:", ctc_collapse(alt_bee), "prob:", round(p_alt, 6))
print("sum of two bee paths:", round(p_greedy + p_alt, 6))

be_path = ["b", "b", "_", "e", "e", "e", "e"]
p_be = path_prob(be_path)
print("be path text:", ctc_collapse(be_path), "prob:", round(p_be, 6))
```

The script prints `row sums: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]`, `greedy path: b b _ e _ e e`, `greedy text: bee`, `greedy prob: 0.054054`, `alt bee text: bee prob: 0.02457`, `sum of two bee paths: 0.078624`, and `be path text: be prob: 0.027027`.

## Where this shows up in LLMs

CTC remains widely used in fast streaming transcription systems because every frame can be decoded in one pass without generating previous tokens first. Modern encoder-decoder speech models and audio-capable LLMs often replace or pair CTC with autoregressive text decoding (using cross-attention over audio frames) so the model can use broader linguistic context to fix ambiguous homophones and punctuation.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does CTC add a special blank symbol to its character vocabulary?",
      "options": [
        "To mark the end of a file",
        "To separate repeated identical letters and absorb silence between sounds",
        "To represent spaces between every pair of words",
        "To double the frame rate of the spectrogram"
      ],
      "answer": 1,
      "explain": "Because CTC collapses consecutive duplicates, two adjacent 'e' symbols would merge into one 'e' unless a blank sits between them. The blank also absorbs silent or transitional frames."
    },
    {
      "q": "Using the collapse-and-remove-blanks rule, what does the path b, b, _, e, e, e, e decode to?",
      "options": [
        "bbeeee",
        "b_e",
        "bee",
        "be"
      ],
      "answer": 3,
      "explain": "Collapsing consecutive duplicates turns the path into b, _, e. Removing the blank leaves 'be', not 'bee', because no blank separates the four 'e' frames."
    },
    {
      "q": "In the worked example, what is the probability of the greedy path b, b, _, e, _, e, e?",
      "options": [
        "0.054054",
        "0.027027",
        "0.078624",
        "0.60"
      ],
      "answer": 0,
      "explain": "Multiplying the seven frame argmax probabilities (0.70, 0.55, 0.65, 0.75, 0.60, 0.80, and 0.60) gives 0.054054. The value 0.078624 is the sum of two different 'bee' paths."
    },
    {
      "q": "Why can greedy decoding miss the highest-probability text under CTC?",
      "options": [
        "Greedy decoding always deletes the first letter",
        "CTC forbids consecutive blank symbols",
        "Several alignments can collapse to the same text, and their probabilities add together",
        "Row probabilities do not sum to 1"
      ],
      "answer": 2,
      "explain": "A word with many moderately likely alignments can beat a word with one slightly sharper peak once all matching paths are summed. Greedy decoding checks only the single top path."
    }
  ]
}
```
