---
title: "Dynamic programming, search and hashing"
summary: "Algorithms trade time and memory using asymptotics, search, sorting, hashing, dynamic programming and sketches that power tokenisers, beam search and retrieval."
---

Every AI system runs on finite compute and memory. Searching a large token vocabulary, ranking documents, or aligning strings can take milliseconds or hours depending on the algorithm. Six tools turn slow brute force into practical code: big O notation, binary search, sorting, hashing, dynamic programming and probabilistic sketches.

Drag left and right below to change input size $n$. The vertical axis uses a base-10 log scale (each grid line is a tenfold jump). Watch the orange $n^2$ curve pull away from $n \log_2 n$, $n$ and $\log_2 n$.

```p5
// @title Operation counts on a log scale
// @height 350
// @caption Drag left and right to change input size n and compare growth rates on a log scale.
function sketch(p, size) {
  var nSel = 500;
  var nMin = 2, nMax = 1000;
  function log10(v) { return Math.log(v) / Math.LN10; }
  function log2(v) { return Math.log(v) / Math.LN2; }
  function setN() {
    var L = Math.max(54, p.width * 0.09);
    var R = p.width - 24;
    var frac = (p.mouseX - L) / Math.max(1, R - L);
    nSel = Math.round(p.constrain(nMin + frac * (nMax - nMin), nMin, nMax));
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = setN;
  p.mouseDragged = setN;
  p.draw = function () {
    p.background(250, 250, 251);
    var L = Math.max(54, p.width * 0.09);
    var R = p.width - 24;
    var T = 44;
    var B = p.height - 46;
    function X(n) { return L + ((n - nMin) / (nMax - nMin)) * (R - L); }
    function Y(ops) { return B - (log10(Math.max(1, ops)) / 6) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var e = 0; e <= 6; e++) {
      var gy = Y(Math.pow(10, e));
      p.line(L, gy, R, gy);
    }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    var labels = ["1", "10", "100", "1k", "10k", "100k", "1M"];
    for (e = 0; e <= 6; e++) { p.text(labels[e], L - 8, Y(Math.pow(10, e))); }
    p.textAlign(p.CENTER, p.TOP);
    var ticks = [2, 250, 500, 750, 1000];
    for (var t = 0; t < ticks.length; t++) { p.text(ticks[t], X(ticks[t]), B + 6); }
    p.text("Input size n", (L + R) / 2, B + 24);

    function drawCurve(fn, r, g, b, w) {
      p.noFill();
      p.stroke(r, g, b);
      p.strokeWeight(w);
      p.beginShape();
      for (var s = 0; s <= 100; s++) {
        var nv = nMin + (s / 100) * (nMax - nMin);
        p.vertex(X(nv), Y(fn(nv)));
      }
      p.endShape();
    }
    drawCurve(function (n) { return n * n; }, 255, 79, 31, 2.5);
    drawCurve(function (n) { return n * log2(n); }, 36, 70, 216, 2.5);
    drawCurve(function (n) { return n; }, 14, 140, 122, 2.5);
    drawCurve(function (n) { return log2(n); }, 20, 24, 31, 2);

    var cx = X(nSel);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1.5);
    p.line(cx, T, cx, B);

    var pts = [
      { v: nSel * nSel, c: [255, 79, 31] },
      { v: nSel * log2(nSel), c: [36, 70, 216] },
      { v: nSel, c: [14, 140, 122] },
      { v: log2(nSel), c: [20, 24, 31] }
    ];
    p.noStroke();
    for (var i = 0; i < pts.length; i++) {
      p.fill(pts[i].c[0], pts[i].c[1], pts[i].c[2]);
      p.circle(cx, Y(pts[i].v), 8);
    }

    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    var topText = "n = " + nSel + "   log2 n = " + Math.ceil(log2(nSel)) + "   n = " + nSel + "   n log2 n = " + Math.round(nSel * log2(nSel)) + "   n^2 = " + (nSel * nSel);
    p.text(topText, L, 12);
    p.fill(255, 79, 31);
    p.text("n^2", L + 10, T + 4);
    p.fill(36, 70, 216);
    p.text("n log n", L + 48, T + 4);
    p.fill(14, 140, 122);
    p.text("n", L + 104, T + 4);
    p.fill(20, 24, 31);
    p.text("log n", L + 124, T + 4);
  };
}
```

## Big O notation

Counting exact machine instructions depends on the CPU and compiler. **Big O notation** drops constant factors and smaller terms to capture how runtime or memory grows as input size $n$ becomes large.

Formally, for non-negative functions $T(n)$ and $g(n)$, we write $T(n) = O(g(n))$ if there exist constants $c > 0$ and $n_0 \ge 0$ such that:

$$
0 \le T(n) \le c\,g(n) \quad \text{for all } n \ge n_0
$$

Here $T(n)$ is the algorithm's cost on input size $n$, $g(n)$ is a simple growth function, $c$ is a positive multiplier, and $n_0$ is the threshold beyond which the bound holds. Big O gives an asymptotic upper bound.

At $n = 1{,}000$, the gap between common classes is already wide: $O(1)$ is $1$ operation, $\lceil \log_2 1{,}000 \rceil = 10$, linear $n$ is $1{,}000$, $n \log_2 n$ is $9{,}965.8$, and $n^2$ is $1{,}000{,}000$. Standard self-attention scales as $O(n^2)$ in sequence length $n$ because every token scores every other token.

## Binary search

Scanning an unsorted list of length $n$ for a target takes $O(n)$ comparisons. **Binary search** requires a precondition: the array $A[0 \dots n-1]$ must already be sorted in non-decreasing order.

Maintain a search window $[\text{lo}, \text{hi}]$ and inspect the midpoint $\text{mid} = \lfloor(\text{lo} + \text{hi})/2\rfloor$. If $A[\text{mid}]$ equals the target, stop. If it is smaller, discard the left half by setting $\text{lo} = \text{mid} + 1$; otherwise discard the right half by setting $\text{hi} = \text{mid} - 1$. Because each comparison halves the window, binary search finishes in $O(\log n)$ time and $O(1)$ extra space (iteratively).

Take the sorted array `[2, 5, 8, 12, 16, 23, 38, 56, 72, 91]` and target `23`:

| Step | `lo` | `hi` | `mid` | `arr[mid]` | Action |
|---|---|---|---|---|---|
| 1 | 0 | 9 | 4 | 16 | $16 < 23$, move `lo` to 5 |
| 2 | 5 | 9 | 7 | 56 | $56 > 23$, move `hi` to 6 |
| 3 | 5 | 6 | 5 | 23 | Match at index 5 |

Three comparisons find `23`, even though it sits at index 5.

## Sorting

Sorting enables binary search, fast deduplication and top-$k$ selection. **Merge sort** uses divide and conquer: split the array in half, sort each half recursively, and merge two sorted halves in linear time.

For any length $n$, merge sort guarantees $O(n \log n)$ worst-case time and $O(n)$ auxiliary memory, and it is stable (equal elements keep their original order). **Theorem (comparison lower bound):** any deterministic comparison-based sort needs at least $\lceil \log_2(n!) \rceil = \Omega(n \log n)$ comparisons in the worst case, because $n!$ input permutations must map to distinct leaves of a binary decision tree.

On `[38, 12, 56, 5, 23, 91, 2, 16]`, merge sort splits down to single items, merges pairs, then groups of four, and finally merges `[5, 12, 38, 56]` with `[2, 16, 23, 91]` to produce `[2, 5, 12, 16, 23, 38, 56, 91]` using 16 element comparisons.

## Hashing

A **hash table** maps a key $k$ to an array slot using a hash function $h(k) \in \{0, \dots, m - 1\}$, where $m$ is the number of buckets. When two keys land in the same slot (a **collision**), **chaining** stores them together in a list inside that bucket.

Define the **load factor** as $\alpha = n / m$, where $n$ is the number of stored keys and $m$ is the table size. Under the **simple uniform hashing** assumption (each key is equally likely to hash to any bucket independently), an unsuccessful lookup checks $\alpha$ keys on average and a successful lookup takes $O(1 + \alpha)$ expected time. Resizing to double $m$ when $\alpha$ exceeds a constant keeps lookups $O(1)$ amortized.

Take $m = 7$, $h(k) = k \bmod 7$, and keys `[10, 17, 23, 8, 15]`: `10` and `17` collide in bucket 3, `23` goes to bucket 2, and `8` and `15` collide in bucket 1. Load factor is $\alpha = 5/7 \approx 0.714$, with 2 collisions.

## Dynamic programming and edit distance

**Dynamic programming (DP)** requires **optimal substructure** (best solutions build from optimal sub-solutions) and **overlapping subproblems** (subproblems repeat). Caching results in a table avoids exponential recomputation.

**Levenshtein edit distance** counts the fewest insertions, deletions or substitutions turning string $a$ (length $r$) into string $b$ (length $c$). Let $D(i, j)$ be the distance between prefixes $a[0 \dots i-1]$ and $b[0 \dots j-1]$, with $D(i, 0) = i$ and $D(0, j) = j$. For $i, j \ge 1$:

$$
D(i, j) = \min\Bigl(
  D(i-1, j) + 1,\;
  D(i, j-1) + 1,\;
  D(i-1, j-1) + \mathbf{1}[a_{i-1} \neq b_{j-1}]
\Bigr)
$$

Here $D(i-1, j) + 1$ deletes $a_{i-1}$, $D(i, j-1) + 1$ inserts $b_{j-1}$, and $D(i-1, j-1) + \mathbf{1}[a_{i-1} \neq b_{j-1}]$ adds $0$ for a match or $1$ for a substitution. Filling the table takes $O(rc)$ time and $O(rc)$ space (or $O(\min(r, c))$ space if you keep only two rows).

For $a =$ `"chat"` and $b =$ `"cart"`:

| | `#` | `c` | `a` | `r` | `t` |
|---|---|---|---|---|---|
| `#` | 0 | 1 | 2 | 3 | 4 |
| `c` | 1 | 0 | 1 | 2 | 3 |
| `h` | 2 | 1 | 1 | 2 | 3 |
| `a` | 3 | 2 | 1 | 2 | 3 |
| `t` | 4 | 3 | 2 | 2 | **2** |

Distance is `2` (delete `h`, insert `r`). `"kitten"` to `"sitting"` gives `3`.

## Probabilistic algorithms

When exact sets or indexes exceed memory, randomized sketches trade tiny, bounded error for compact storage.

A **Bloom filter** (Burton H. Bloom, "Space/time trade-offs in hash coding with allowable errors", 1970) stores a set using an $m$-bit array and $k$ hash functions. Inserting an item sets $k$ bits to 1. Querying returns "definitely absent" if any bit is 0, or "possibly present" if all $k$ bits are 1. It never produces false negatives.

Assuming independent uniform hash positions and $n$ distinct inserted items, the approximate false-positive probability is:

$$
p_{\text{fp}} \approx \left(1 - e^{-kn/m}\right)^{k}
$$

Here $m$ is bit count, $k$ is hash count, and $n$ is inserted items. Setting $k^* = (m/n)\ln 2$ minimizes this bound. For an illustrative filter ($m = 16$, $k = 2$, $n = 4$): independent-bit formula $(1 - (15/16)^8)^2 \approx 0.163$, exponential approximation $(1 - e^{-8/16})^2 \approx 0.155$, and $k^* \approx 2.773$ (at $k = 3$, approx drops to $0.147$).

**MinHash** estimates **Jaccard similarity** $J(A, B) = |A \cap B| / |A \cup B|$: for a uniformly random permutation $h$, $\Pr[\min h(A) = \min h(B)] = J(A, B)$. On `{"token", "graph", "hash", "sort"}` and `{"graph", "hash", "search", "tree"}`, $|A \cap B| = 2$, $|A \cup B| = 6$, so $J = 0.333$.

## Try it in Python

This script reproduces every number above.

```python
import math

n = 1000
print("Big O counts at n =", n)
print("  O(1):", 1, "ceil(log2 n):", math.ceil(math.log2(n)), "n:", n,
      "n log2 n:", round(n * math.log2(n), 1), "n^2:", n * n)

arr = [2, 5, 8, 12, 16, 23, 38, 56, 72, 91]
lo, hi, steps = 0, len(arr) - 1, 0
while lo <= hi:
    mid = (lo + hi) // 2
    steps += 1
    print(f"binsearch step {steps}: lo={lo} hi={hi} mid={mid} val={arr[mid]}")
    if arr[mid] == 23:
        break
    elif arr[mid] < 23:
        lo = mid + 1
    else:
        hi = mid - 1

comps = 0
def merge_sort(xs):
    global comps
    if len(xs) <= 1:
        return xs
    m = len(xs) // 2
    left, right = merge_sort(xs[:m]), merge_sort(xs[m:])
    out, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        comps += 1
        if left[i] <= right[j]:
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1
    return out + left[i:] + right[j:]

print("merge_sort:", merge_sort([38, 12, 56, 5, 23, 91, 2, 16]), "comparisons:", comps)

m, keys = 7, [10, 17, 23, 8, 15]
buckets = [[] for _ in range(m)]
for k in keys:
    buckets[k % m].append(k)
print("buckets:", buckets, "alpha:", round(len(keys) / m, 3),
      "collisions:", sum(max(0, len(b) - 1) for b in buckets))

def edit_distance(a, b):
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1): dp[i][0] = i
    for j in range(len(b) + 1): dp[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp

dp = edit_distance("chat", "cart")
print("DP 'chat' -> 'cart':")
for row in dp:
    print(" ", row)
print("kitten -> sitting:", edit_distance("kitten", "sitting")[-1][-1])

bf_m, bf_k, bf_n = 16, 2, 4
fp_approx = (1.0 - math.exp(-bf_k * bf_n / bf_m)) ** bf_k
fp_indep = (1.0 - (1.0 - 1.0 / bf_m) ** (bf_k * bf_n)) ** bf_k
print("bloom fp approx:", round(fp_approx, 3), "indep-bit:", round(fp_indep, 3),
      "k_opt:", round((bf_m / bf_n) * math.log(2), 3),
      "fp(k=3):", round((1.0 - math.exp(-3 * bf_n / bf_m)) ** 3, 3))

A = {"token", "graph", "hash", "sort"}
B = {"graph", "hash", "search", "tree"}
print("Jaccard:", round(len(A & B) / len(A | B), 3))
```

## Where this shows up in LLMs

Subword **tokenisers** (such as BPE) use hash tables for vocabulary pieces and pair counts, while DP-based segmenters (such as unigram tokenisation) reuse subproblem scores in linear time. **Beam search** keeps only the top-$B$ partial sequences per step via sorting or bounded heaps. **Retrieval** combines inverted-index hashing and BM25 (see [Keyword search, BM25 and hybrid retrieval](/courses/eng/bm25-and-hybrid-search)) with Bloom filters and MinHash for deduplicating pretraining data.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked binary search on [2, 5, 8, 12, 16, 23, 38, 56, 72, 91], how many comparisons find 23?",
      "options": ["2", "3", "5", "6"],
      "answer": 1,
      "explain": "Step 1 checks index 4 (16), step 2 checks index 7 (56), and step 3 checks index 5 (23). Six is the linear-scan count, not binary search."
    },
    {
      "q": "Which precondition must hold before binary search is guaranteed to work?",
      "options": [
        "All keys must be unique integers",
        "The array must have length equal to a power of 2",
        "The array must be sorted in non-decreasing order",
        "The load factor must be below 0.5"
      ],
      "answer": 2,
      "explain": "Discarding half the array relies on order. Load factor applies to hash tables, and binary search works on any length or duplicate values as long as the array is sorted."
    },
    {
      "q": "What is the Levenshtein edit distance between 'chat' and 'cart'?",
      "options": ["2", "1", "3", "4"],
      "answer": 0,
      "explain": "Deleting 'h' and inserting 'r' turns 'chat' into 'cart' in two edits, matching the bottom-right DP entry 2. One edit cannot both drop 'h' and add 'r'."
    },
    {
      "q": "What can a Bloom filter return with zero chance of error?",
      "options": [
        "That an item is definitely in the set",
        "The exact insertion count of an item",
        "The sorted order of stored items",
        "That an item is definitely not in the set"
      ],
      "answer": 3,
      "explain": "If any of the k hashed bit positions is 0, the item was never inserted. All-1 bits can happen by collision, which causes false positives rather than false negatives."
    }
  ]
}
```
