---
title: "Coding theory, compression and MDL"
summary: "Prefix codes, Huffman trees, arithmetic coding and Minimum Description Length turn probabilities into short bit strings and explain how compression guides model choice."
---

Every digital message is a string of zeros and ones, and some symbols occur far more often than others. Giving frequent symbols short bit strings and rare symbols long ones saves space. This lesson connects probability distributions to optimal binary codes and shows how shortest descriptions guide model selection. It builds on [Information and entropy](/courses/math/information-and-entropy).

## Kraft's budget picture

Click `-` or `+` on any row to change that symbol's length from 1 to 4 bits. Each length claims width $2^{-\ell_i}$ from a unit budget bar. The bars start at the Huffman lengths $(1, 2, 3, 3)$, filling the budget exactly just above entropy.

```p5
// @title Kraft budget and average codeword length
// @height 340
// @caption Click - or + beside any symbol to change its code length. A prefix code exists only when the Kraft sum stays at or below 1.
function sketch(p, size) {
  var syms = ["A", "B", "C", "D"];
  var probs = [0.45, 0.25, 0.20, 0.10];
  var lens = [1, 2, 3, 3];
  var cols = [[36, 70, 216], [14, 140, 122], [110, 118, 129], [20, 24, 31]];
  var H = 0;
  for (var k = 0; k < probs.length; k++) H -= probs[k] * Math.log(probs[k]) / Math.LN2;
  function layout() {
    var L = Math.max(20, p.width * 0.05);
    return { L: L, R: p.width - L, top: 64, rowH: 36, bw: 26, bh: 22, mx: L + 132, px: L + 194 };
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () {
    var lo = layout();
    for (var i = 0; i < syms.length; i++) {
      var cy = lo.top + i * lo.rowH;
      if (p.mouseY >= cy - 11 && p.mouseY <= cy + 11) {
        if (p.mouseX >= lo.mx && p.mouseX <= lo.mx + lo.bw) lens[i] = Math.max(1, lens[i] - 1);
        else if (p.mouseX >= lo.px && p.mouseX <= lo.px + lo.bw) lens[i] = Math.min(4, lens[i] + 1);
      }
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var lo = layout(), kraft = 0, avgLen = 0;
    for (var i = 0; i < syms.length; i++) {
      kraft += Math.pow(2, -lens[i]);
      avgLen += probs[i] * lens[i];
    }
    var ok = kraft <= 1.00001;
    var sr = ok ? 14 : 255, sg = ok ? 140 : 79, sb = ok ? 122 : 31;
    p.noStroke(); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("Avg length L = " + avgLen.toFixed(3) + " bits  |  Entropy H = " + H.toFixed(3) + " bits", lo.L, 14);
    p.fill(sr, sg, sb);
    p.text(ok ? "Valid prefix code exists (Kraft sum <= 1)" : "Over budget: no prefix code exists", lo.L, 34);
    for (i = 0; i < syms.length; i++) {
      var cy = lo.top + i * lo.rowH, share = Math.pow(2, -lens[i]);
      p.fill(cols[i][0], cols[i][1], cols[i][2]); p.noStroke();
      p.rect(lo.L, cy - 6, 10, 12, 2);
      p.fill(20, 24, 31); p.textAlign(p.LEFT, p.CENTER);
      p.text(syms[i] + " (p = " + probs[i].toFixed(2) + ")", lo.L + 18, cy);
      p.stroke(20, 24, 31, 30); p.strokeWeight(1); p.fill(250, 250, 251);
      p.rect(lo.mx, cy - 11, lo.bw, lo.bh, 4);
      p.rect(lo.px, cy - 11, lo.bw, lo.bh, 4);
      p.noStroke(); p.fill(20, 24, 31); p.textAlign(p.CENTER, p.CENTER);
      p.text("-", lo.mx + lo.bw / 2, cy); p.text("+", lo.px + lo.bw / 2, cy);
      p.text(lens[i], (lo.mx + lo.bw + lo.px) / 2, cy);
      if (lo.R - (lo.px + 40) > 100) {
        p.textAlign(p.LEFT, p.CENTER); p.fill(110, 118, 129);
        p.text("2^-" + lens[i] + " = " + share.toFixed(3), lo.px + 40, cy);
      }
    }
    var barY = p.height - 84, barH = 34, maxS = Math.max(1.25, kraft + 0.08);
    var barW = lo.R - lo.L, unitX = lo.L + (1.0 / maxS) * barW, curX = lo.L;
    p.stroke(20, 24, 31, 30); p.strokeWeight(1); p.noFill();
    p.rect(lo.L, barY, barW, barH, 4);
    for (i = 0; i < syms.length; i++) {
      var segW = (Math.pow(2, -lens[i]) / maxS) * barW;
      p.noStroke(); p.fill(cols[i][0], cols[i][1], cols[i][2]);
      p.rect(curX, barY, segW, barH);
      if (segW > 22) {
        p.fill(250, 250, 251); p.textAlign(p.CENTER, p.CENTER);
        p.text(syms[i], curX + segW / 2, barY + barH / 2);
      }
      curX += segW;
    }
    p.stroke(sr, sg, sb); p.strokeWeight(2);
    p.line(unitX, barY - 8, unitX, barY + barH + 8);
    p.noStroke(); p.fill(20, 24, 31); p.textAlign(p.CENTER, p.TOP);
    p.text("Budget = 1.0", unitX, barY + barH + 12);
    p.fill(sr, sg, sb); p.textAlign(p.LEFT, p.TOP);
    p.text("Kraft sum = " + kraft.toFixed(3), lo.L, barY + barH + 12);
  };
}
```

## Prefix codes

A **code** assigns each symbol $x$ from a discrete alphabet $\mathcal{X}$ a finite binary codeword $c(x)$. When codewords are concatenated without separators, the decoder must still split the bitstream unambiguously.

A **prefix code** (instantaneous code) requires that no codeword starts any other codeword. For example, `{0, 10, 11}` decodes `10011` immediately as `10`, `0`, `11`. By contrast, `{0, 1, 01}` fails because `0` prefixes `01`, leaving the decoder unsure whether `01` means two symbols or one.

Every binary prefix code corresponds to a rooted binary tree: left edges are `0`, right edges are `1`, and symbols sit only at leaves. No leaf is an ancestor of another leaf, so no codeword prefixes another.

## Kraft inequality

You cannot make every codeword short at once. **Kraft's inequality** states the exact length budget.

**Theorem (Kraft inequality).** For a finite or countably infinite alphabet $\mathcal{X}$ and code alphabet size $D$ ($D = 2$ for binary), a $D$-ary prefix code with lengths $\{\ell_i\}_{i \in \mathcal{X}}$ exists if and only if:

$$
\sum_{i \in \mathcal{X}} D^{-\ell_i} \le 1
$$

Here $\ell_i$ is the integer length of symbol $i$, and $D^{-\ell_i}$ is the fraction of maximum-depth leaves claimed by placing symbol $i$ at depth $\ell_i$. Once a node becomes a leaf, its entire subtree is blocked.

**McMillan's theorem** extends the necessary direction to all *uniquely decodable* codes, even non-prefix ones. Therefore, dropping the prefix property never yields shorter expected lengths.

## Huffman coding

Given known probabilities $p_1, \dots, p_m$ on a finite alphabet, **Huffman coding** (David A. Huffman, 1952) finds a symbol-by-symbol binary prefix code minimizing expected length $L = \sum_i p_i \ell_i$.

The greedy procedure works bottom up:

1. Start with one leaf node per symbol, weighted by its probability.
2. Merge the two smallest-weight nodes into a parent node whose weight is their sum, labelling the edges `0` and `1`.
3. Repeat until one root remains.

Reading labels from root to each leaf produces the codewords. The two rarest symbols always sit deepest and share a parent, so ties can change bit patterns without changing minimum expected length.

## Source coding theorem

**Shannon's source coding theorem** (Claude E. Shannon, 1948) bounds how close any code can get to entropy for an i.i.d. discrete source $X_1, \dots, X_n$ with finite entropy $H(X)$ bits.

Any uniquely decodable binary code satisfies $H(X) \le L$. An optimal single-symbol prefix code satisfies:

$$
H(X) \le L < H(X) + 1
$$

Here $L = \sum_i p_i \ell_i$ is the expected bits per symbol and $H(X) = -\sum_i p_i \log_2 p_i$. The gap $L - H(X)$ is the **redundancy** caused by integer codeword lengths.

Encoding blocks of $n$ symbols together as one super-symbol $X^n = (X_1, \dots, X_n)$ improves the bound on expected bits per symbol $L_n / n$:

$$
H(X) \le \frac{L_n}{n} < H(X) + \frac{1}{n}
$$

As $n$ grows, rounding overhead per symbol vanishes and $L_n / n$ approaches $H(X)$, which no uniquely decodable code can beat.

## Worked example

Consider four symbols with $p(A) = 0.45$, $p(B) = 0.25$, $p(C) = 0.20$, and $p(D) = 0.10$.

Entropy is $H(X) = 1.815$ bits/symbol (fixed-length coding takes $2$ bits). To build the Huffman tree, merge $D$ ($0.10$) and $C$ ($0.20$) into $DC$ ($0.30$), merge $B$ ($0.25$) and $DC$ ($0.30$) into $BDC$ ($0.55$), then merge $A$ ($0.45$) and $BDC$ ($0.55$) into the root ($1.00$).

| Symbol | $p_i$ | Codeword | $\ell_i$ | $-\log_2 p_i$ | $2^{-\ell_i}$ |
|---|---|---|---|---|---|
| A | 0.45 | `0` | 1 | 1.152 | 0.500 |
| B | 0.25 | `10` | 2 | 2.000 | 0.250 |
| D | 0.10 | `110` | 3 | 3.322 | 0.125 |
| C | 0.20 | `111` | 3 | 2.322 | 0.125 |

The Kraft sum is $0.500 + 0.250 + 0.125 + 0.125 = 1.0$. Expected length is $L_1 = 0.45(1) + 0.25(2) + 0.20(3) + 0.10(3) = 1.85$ bits/symbol, giving redundancy $0.035$ bits/symbol. Encoding all 16 pairs $(X_1, X_2)$ with Huffman yields $L_2 = 3.675$ bits/pair, or $1.8375$ bits/symbol, cutting redundancy to $0.0225$.

## Arithmetic coding

Symbol-by-symbol codes cannot assign less than $1$ bit to a symbol, even when its probability is close to $1$. **Arithmetic coding** avoids this floor by encoding an entire message $x_1, \dots, x_n$ as one nested subinterval of $[0, 1)$.

Start at $[l_0, h_0) = [0, 1)$. For each symbol $x_t$, subdivide the current interval proportionally to the probabilities and keep only the slice for $x_t$. The final interval has width:

$$
w = h_n - l_n = \prod_{t=1}^{n} p(x_t)
$$

Choosing $m = \lceil -\log_2 w \rceil + 1$ bits guarantees a dyadic subinterval $[k 2^{-m}, (k+1)2^{-m}) \subseteq [l_n, h_n)$, uniquely identifying the message (given known length or an end symbol) within $2$ bits of $-\log_2 w = \sum_t -\log_2 p(x_t)$.

With order `(A, B, C, D)`, `C` owns `[0.70, 0.90)`. Encoding `"CCC"` narrows: `[0.7, 0.9)` (width $0.2$), `[0.84, 0.88)` (width $0.04$), and `[0.868, 0.876)` (width $0.008$). Here $-\log_2(0.008) = 6.9658$ bits, so $m = 8$ bits suffices: `11011111` ($223/256$) spans $[0.87109375, 0.875) \subseteq [0.868, 0.876)$. Huffman spends $9$ bits on `"CCC"`.

## Minimum Description Length

**Minimum Description Length (MDL)** (Jorma Rissanen, 1978) frames model selection as shortest description. A two-part code sends the model $M$ first, then the data $D$ coded under $M$:

$$
L_{\mathrm{total}}(M, D) = L(M) + L(D \mid M)
$$

Here $L(M)$ counts bits to specify parameters, and $L(D \mid M) = -\log_2 p(D \mid M)$ is the negative log-likelihood from [KL divergence and maximum likelihood](/courses/math/kl-divergence-and-mle). Simple models pay high $L(D \mid M)$; memorising models pay high $L(M)$.

For $n = 100$ coin flips with $k = 75$ ones (ignoring the shared constant to name the model class):

- **$M_0$ (fair coin, $p = 0.5$).** $L(M_0) = 0$, $L(D \mid M_0) = 100.0$, total $100.0$ bits.
- **$M_1$ (biased coin, $\hat{p} = k/n$).** Encoding $k \in \{0, \dots, 100\}$ takes $\log_2(101) = 6.658$ bits; $L(D \mid M_1) = 81.128$; total $87.786$ bits.
- **$M_2$ (memorise every bit).** $L(M_2) = 100.0$, $L(D \mid M_2) = 0$, total $100.0$ bits.

$M_1$ wins on skewed data. On balanced data ($k = 50$), $M_0$ wins at $100.0$ bits while $M_1$ pays the complexity penalty and reaches $106.658$ bits.

## Try it in Python

```python
import heapq
import math
from itertools import product

probs = {"A": 0.45, "B": 0.25, "C": 0.20, "D": 0.10}

def entropy_bits(dist):
    return -sum(p * math.log2(p) for p in dist if p > 0)

def huffman_codes(prob_map):
    heap = []
    uid = 0
    for sym, p in prob_map.items():
        heapq.heappush(heap, (p, uid, sym))
        uid += 1
    while len(heap) > 1:
        p1, _, n1 = heapq.heappop(heap)
        p2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (p1 + p2, uid, (n1, n2)))
        uid += 1
    codes = {}
    def walk(node, prefix):
        if isinstance(node, tuple):
            walk(node[0], prefix + "0")
            walk(node[1], prefix + "1")
        else:
            codes[node] = prefix or "0"
    walk(heap[0][2], "")
    return codes

H = entropy_bits(probs.values())
codes = huffman_codes(probs)
kraft = sum(2 ** (-len(c)) for c in codes.values())
L1 = sum(probs[s] * len(codes[s]) for s in probs)
print("H(X) bits:", round(H, 4))
print("Huffman codes:", codes)
print("Kraft sum:", round(kraft, 4))
print("Huffman L1:", round(L1, 4), "redundancy:", round(L1 - H, 4))

pair_probs = {a + b: probs[a] * probs[b] for a, b in product(probs, repeat=2)}
pair_codes = huffman_codes(pair_probs)
L2 = sum(pair_probs[k] * len(pair_codes[k]) for k in pair_probs)
print("Block-2 L2:", round(L2, 4), "per symbol:", round(L2 / 2, 4), "redundancy:", round(L2 / 2 - H, 4))

# Arithmetic coding for "CCC"
order = ["A", "B", "C", "D"]
low, high = 0.0, 1.0
print("Arithmetic coding for CCC:")
for ch in "CCC":
    width = high - low
    cdf = 0.0
    for s in order:
        if s == ch:
            low, high = low + width * cdf, low + width * (cdf + probs[s])
            break
        cdf += probs[s]
    print("  interval:", [round(low, 6), round(high, 6)], "width:", round(high - low, 6))
w = high - low
m = math.ceil(-math.log2(w)) + 1
k_dyadic = math.ceil(low * (2 ** m))
print("Exact -log2(w):", round(-math.log2(w), 4), "m:", m, "bits:", format(k_dyadic, "0" + str(m) + "b"))
print("Dyadic interval:", [k_dyadic / (2 ** m), (k_dyadic + 1) / (2 ** m)])
print("Huffman length of CCC:", sum(len(codes[ch]) for ch in "CCC"))

# Two-part MDL on n=100 binary outcomes
n, k = 100, 75
p_hat = k / n
L_M1 = math.log2(n + 1)
L_D1 = -(k * math.log2(p_hat) + (n - k) * math.log2(1 - p_hat))
print("MDL (n=100, k=75): M0=", 100.0, "M1=", round(L_M1 + L_D1, 3), "M2=", 100.0)
print("  M1 parts: L(M)=", round(L_M1, 3), "L(D|M)=", round(L_D1, 3))
print("MDL (n=100, k=50): M0=", 100.0, "M1=", round(L_M1 + 100.0, 3), "M2=", 100.0)
```

## Where this shows up in LLMs

Cross-entropy training minimizes the exact ideal code length $-\log_2 p(\text{data})$ that an arithmetic coder pays. Combining an autoregressive LLM with arithmetic coding turns next-token probabilities directly into a lossless compressor. Subword tokenizers mirror MDL by trading vocabulary size ($L(M)$) against sequence length ($L(D \mid M)$), and shorter parameter descriptions motivate regularisation, pruning, and low-rank adaptation.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "For a four-symbol binary code, which set of codeword lengths violates Kraft's inequality?",
      "options": ["(1, 2, 3, 3)", "(2, 2, 2, 2)", "(1, 2, 2, 3)", "(1, 3, 3, 3)"],
      "answer": 2,
      "explain": "Lengths (1, 2, 2, 3) give 0.5 + 0.25 + 0.25 + 0.125 = 1.125, exceeding 1, so no binary prefix code (or uniquely decodable code) exists. The others sum to 1.0, 1.0, and 0.875."
    },
    {
      "q": "With p = (0.45, 0.25, 0.20, 0.10), why does block-2 Huffman lower bits per symbol from 1.85 to 1.8375?",
      "options": [
        "Grouping spreads integer-rounding overhead across two symbols instead of one",
        "It drops the rarest pair to save space",
        "It ignores the Kraft inequality for pairs",
        "Entropy of two independent symbols is less than twice H(X)"
      ],
      "answer": 0,
      "explain": "The source coding theorem bounds block-n redundancy by 1/n bits per symbol because rounding occurs once per block. Entropy is additive for independent symbols."
    },
    {
      "q": "For 'CCC' in the worked example, the final interval is [0.868, 0.876) of width 0.008. How many bits guarantee a dyadic subinterval inside it?",
      "options": ["3 bits", "6 bits", "7 bits", "8 bits"],
      "answer": 3,
      "explain": "ceil(-log2(0.008)) + 1 = ceil(6.9658) + 1 = 8 bits guarantees a dyadic subinterval inside [0.868, 0.876). With 7 bits, the interval [112/128, 113/128) spills past 0.876."
    },
    {
      "q": "When n = 100 flips give k = 50 ones, why does M0 (fair coin) beat M1 (biased coin) under two-part MDL?",
      "options": [
        "M0 achieves a lower data code length L(D|M)",
        "Both give L(D|M) = 100 bits, and M1 pays 6.658 extra bits to state its parameter",
        "M1 cannot represent p = 0.5",
        "MDL always selects zero-parameter models"
      ],
      "answer": 1,
      "explain": "At k = 50, M1 fits p = 0.5 and ties M0 at 100 data bits while paying log2(101) = 6.658 parameter bits. On skewed data (k = 75), M1 easily overcomes that penalty."
    }
  ]
}
```
