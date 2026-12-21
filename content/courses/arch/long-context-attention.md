---
title: "Long-context attention"
summary: "Sliding-window attention lets each token look only at recent tokens, so compute and cache grow linearly instead of quadratically."
---

A model that reads a long report has to decide, for every word, which earlier words it may look at. Full attention lets each token look at every token before it. That is powerful, but the work grows fast as the text gets longer. Long-context attention is the family of designs that keep most of that power while cutting the cost.

Drag across the grid below and watch which cells light up as the window grows. Each row is a token that is reading, and each column is a token it may read.

```p5
// @title Band mask for a causal sliding window
// @height 380
// @caption Click or drag across the grid to change the window size w. Watch which cells are scored and how the count changes.
function sketch(p, size) {
  var N = 10;
  var w = 3;
  var setW = function () {
    var t = p.constrain(p.mouseX / p.width, 0, 0.999);
    w = 1 + Math.floor(t * N);
  };
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { setW(); };
  p.mouseDragged = function () { setW(); };
  p.draw = function () {
    p.background(250, 250, 251);
    var pad = 40;
    var cell = Math.min((p.height - 2 * pad) / N, (p.width * 0.5 - pad) / N);
    var gridW = N * cell;
    var gx = Math.max(pad, (p.width - (gridW + 30 + 200)) / 2);
    var gy = (p.height - gridW) / 2;
    var pairs = 0;
    p.textSize(13);
    p.textAlign(p.CENTER, p.CENTER);
    p.noStroke();
    p.fill(110, 118, 129);
    for (var k = 0; k < N; k++) {
      p.text(k, gx + k * cell + cell / 2, gy - 14);
      p.text(k, gx - 14, gy + k * cell + cell / 2);
    }
    for (var i = 0; i < N; i++) {
      for (var j = 0; j < N; j++) {
        var inBand = j <= i && j > i - w;
        var causal = j <= i;
        if (inBand) { p.fill(255, 79, 31); pairs++; }
        else if (causal) { p.fill(20, 24, 31, 30); }
        else { p.fill(250, 250, 251); }
        p.stroke(20, 24, 31, 30);
        p.strokeWeight(1);
        p.rect(gx + j * cell, gy + i * cell, cell, cell);
      }
    }
    var tx = gx + N * cell + 30;
    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.textSize(13);
    p.text("Window w = " + w, tx, gy);
    p.text("Scored pairs: " + pairs, tx, gy + 26);
    p.text("Full causal pairs: 55", tx, gy + 52);
    p.fill(110, 118, 129);
    p.text("Orange: scored", tx, gy + 90);
    p.text("Grey: causal, outside window", tx, gy + 110);
    p.text("White: future tokens, blocked", tx, gy + 130);
  };
}
```

## Why full attention gets expensive

In a left-to-right language model, token $i$ scores itself and every earlier token. For a sequence of $n$ tokens, the number of scored pairs is

$$
\text{pairs}_{\text{full}} = \frac{n(n+1)}{2}
$$

where $n$ is the number of tokens and the right-hand side counts the lower triangle of the score matrix. This grows with the square of $n$. Doubling the length roughly quadruples the scoring work.

The cache has a different cost. During generation, the keys and values of every past token are stored for every layer. That is one slice per token per layer, so the cache grows linearly with $n$. Linear growth is far better than quadratic, but a long context still fills memory, as the grouped-query lesson showed.

## Sliding-window attention

Sliding-window attention gives each token a fixed band. Token $i$ attends only to the last $w$ tokens, which are the tokens from position $i - w + 1$ up to $i$. The band includes the token itself. Because a future token is never allowed, everything above the diagonal stays blocked. This is a causal sliding-window mask.

Each row of the mask now holds at most $w$ ones. The number of scored pairs in a layer becomes

$$
\text{pairs}_{\text{window}} = \sum_{i=1}^{n} \min(i, w)
$$

where $i$ runs over token positions starting at 1, and $\min(i, w)$ is how many tokens token $i$ can see. Once $n$ is larger than $w$, each new token adds only $w$ pairs, so the total grows linearly with $n$ when $w$ is fixed.

The band does not stop information from travelling far. In one layer, token $i$ sees the $w$ tokens before it. In the next layer, each of those tokens has already gathered information from its own band, so the reach grows again. A token's reach after $L$ layers is $L \times (w - 1) + 1$ positions counting itself. When $w$ is large, this is close to $L \times w$. Reach grows with depth, not with the width of one layer.

## The worked example

Take a sequence of 10 tokens, numbered 0 to 9, with window $w = 3$. Each token reads itself and the two before it. The mask has a 1 where a query token (row) may score a key token (column).

| Row (query) | Scored columns |
|---|---|
| 0 | 0 |
| 1 | 0, 1 |
| 2 | 0, 1, 2 |
| 3 | 1, 2, 3 |
| 4 | 2, 3, 4 |
| 5 | 3, 4, 5 |
| 6 | 4, 5, 6 |
| 7 | 5, 6, 7 |
| 8 | 6, 7, 8 |
| 9 | 7, 8, 9 |

Count the scored pairs. Token 0 has one key, token 1 has two, and tokens 2 to 9 each have three. The total is $1 + 2 + 8 \times 3 = 27$. Full causal attention on 10 tokens scores $10 \times 11 / 2 = 55$ pairs. The window keeps $27 / 55 \approx 0.491$ of the work, and the gap widens as $n$ grows.

Now the receptive field. Token 9 is the last token. After one layer it has gathered from tokens 7, 8 and 9. After a second layer, each of those has gathered from its own band: token 7 from 5 to 7, token 8 from 6 to 8, and token 9 from 7 to 9. The union is tokens 5 to 9, which is 5 tokens. The formula $L \times (w - 1) + 1$ gives $2 \times 2 + 1 = 5$, which agrees. Full causal attention would let token 9 reach all 10 positions after two layers.

The code below builds the same mask, counts the pairs and follows the information flow through two layers.

```python
import numpy as np

n, w, layers = 10, 3, 2

i = np.arange(n)[:, None]   # query token index (row)
j = np.arange(n)[None, :]   # key token index (column)
mask = ((j <= i) & (j > i - w)).astype(int)   # causal band: last w tokens, itself included

for row in mask:
    print(" ".join(str(v) for v in row))

scored = int(mask.sum())
full = n * (n + 1) // 2
print("scored pairs, sliding window:", scored)
print("scored pairs, full causal:", full)
print("ratio window / full:", round(scored / full, 3))

# information flow: after L layers, token i depends on tokens reachable in L hops
reach = mask.copy()
for _ in range(layers - 1):
    reach = ((reach @ mask) > 0).astype(int)
last = np.nonzero(reach[n - 1])[0]
print("tokens feeding the last token after", layers, "layers:", last.tolist())
print("receptive field size:", len(last))
print("formula layers*(w-1)+1:", layers * (w - 1) + 1)
```

## Attention sinks

Trained models often put a large share of their attention on the first few tokens of a sequence, even when those tokens carry little meaning. The first tokens act as a stable place for attention to rest. When a sliding window moves forward and drops those early tokens, the model can lose this anchor, and its output can become unstable. The paper *Efficient Streaming Language Models with Attention Sinks* (2023) studied this effect and kept a few initial tokens in the cache so that generation stayed stable over very long streams.

## Chunked and ring attention

A window limits what each token reads, but some tasks need one token to read everything. Another route is to split one long sequence into chunks and place the chunks on different devices. Each device holds part of the keys and values, and the blocks are passed around in a ring, so that every query eventually meets every key it needs. Chunked attention follows the same idea on one device, computing the scores block by block so that no single device holds the whole score matrix. The real systems handle communication and numerical detail carefully, but the core idea is simple: divide the sequence, then move the pieces.

## How long context is trained and tested

A model cannot learn long-range use from short examples alone. Most pretraining uses shorter sequences. Teams then extend the context with further training on longer documents, often adjusting how positions are encoded. Good behaviour at a long length has to be checked, not assumed. A common test hides a fact deep inside a long document and asks the model to recall it, at several depths and lengths. Such tests show whether the model can use distant text, not just accept it. A model can take a long input and still ignore much of it, so the advertised window size and the working context are not always the same.

## Where this shows up in LLMs

Several recent open models use sliding-window attention in some or all layers, and Mistral 7B, released in 2023, is a well-known example. Many long-context systems mix local windows with occasional full attention layers, so that nearby text is read closely and distant text is still reachable. When you read about a model's context length, ask whether the number refers to the mask, to the cache or to a tested working length.

```quiz
{
  "questions": [
    {
      "q": "A causal model has 1,000 tokens, and full causal attention scores about 500,000 pairs. Which change best describes a sliding window of w = 64?",
      "options": [
        "Each token scores all 1,000 earlier tokens, so the cost stays the same",
        "Each token scores only its own key, so the cost drops to 1,000 pairs",
        "Each token scores at most 64 keys, so the work grows linearly with the length",
        "Each token scores 64 keys, and the total cost grows with the square of the length"
      ],
      "answer": 2,
      "explain": "A window caps each row at w ones, so the total grows with n times w rather than n squared. The one-key option ignores the window, and the square-law option describes full attention, not the window."
    },
    {
      "q": "In the worked example with 10 tokens and w = 3, how many pairs does the window score compared with full causal attention?",
      "options": [
        "27 pairs against 55",
        "30 pairs against 55",
        "27 pairs against 100",
        "24 pairs against 45"
      ],
      "answer": 0,
      "explain": "Token 0 scores 1 key, token 1 scores 2, and the other eight tokens score 3 each, for 27. Full causal attention on 10 tokens scores 55. The 30 option assumes every token scores 3 keys, which forgets the start of the sequence."
    },
    {
      "q": "Using the worked example's mask, which tokens can influence token 9 after two layers?",
      "options": [
        "Only tokens 7, 8 and 9",
        "Tokens 5 through 9",
        "Tokens 0 through 9",
        "Tokens 4 through 9"
      ],
      "answer": 1,
      "explain": "One layer reaches tokens 7 to 9, and the second layer reaches back two more positions from token 7, to token 5. The 0 to 9 answer describes full attention, and 4 to 9 would need a window of four tokens."
    },
    {
      "q": "Why do models with sliding windows sometimes keep the first few tokens in the cache?",
      "options": [
        "Those tokens hold the vocabulary embeddings",
        "The window size must be a multiple of the first tokens",
        "Early tokens are needed to compute the causal mask",
        "Early tokens often act as attention sinks, and dropping them can destabilise the output"
      ],
      "answer": 3,
      "explain": "Attention often concentrates on the first tokens, which serve as a stable resting place. Dropping them can make outputs unstable, so keeping them helps. The mask is built from positions alone, so it does not need stored tokens."
    }
  ]
}
```
