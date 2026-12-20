---
title: "Databases, indexing and caching"
summary: "Indexes trade extra write work and memory for logarithmic reads, while caches absorb hot keys and cut latency until staleness forces invalidation."
---

Scanning every row of a table to find one record works when a table fits in memory, and collapses when it grows to millions of rows on disk. Databases stay fast with two ideas: **indexes** shrink the number of pages a lookup touches, and **caches** keep frequently requested answers close to the caller so the database is never asked at all.

Drag left and right in the sketch below to vary the cache hit rate from 0% to 99%. Watch the orange marker slide down the average latency curve, where a cache hit costs 1 ms and a cache miss costs 41 ms (1 ms cache check plus 40 ms database query). Most of the gain arrives only when the hit rate approaches 100%, because even a small miss rate drags the average upward.

```p5
// @title Cache hit rate and effective read latency
// @height 330
// @caption Drag left and right to change the cache hit rate (0% to 99%).
function sketch(p, size) {
  var hitRate = 0.90;
  var lHit = 1.0;
  var lMiss = 41.0;
  var yMax = 45.0;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateHit() {
    hitRate = p.constrain(p.map(p.mouseX, 58, p.width - 24, 0.0, 0.99), 0.0, 0.99);
  }
  p.mouseDragged = updateHit;
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateHit();
    }
  };
  function effLatency(h) { return h * lHit + (1 - h) * lMiss; }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 58, R = p.width - 24, T = 52, B = p.height - 52;
    function X(h) { return L + h * (R - L); }
    function Y(ms) { return B - (ms / yMax) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 40; g += 10) { p.line(L, Y(g), R, Y(g)); }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 40; g += 10) { p.text(g + " ms", L - 8, Y(g)); }
    p.textAlign(p.CENTER, p.TOP);
    for (var k = 0; k <= 100; k += 20) { p.text(k + "%", X(k / 100), B + 8); }
    p.text("Cache hit rate", (L + R) / 2, B + 28);

    // Line: L_eff(h)
    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    p.line(X(0), Y(effLatency(0)), X(1), Y(effLatency(1)));

    // Hit vs miss contribution bar at current h
    var lEff = effLatency(hitRate);
    var mx = X(hitRate), my = Y(lEff);
    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    p.line(mx, B, mx, my);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(mx, my, 11);

    var dbPct = Math.round((1 - hitRate) * 100);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Hit rate: " + (hitRate * 100).toFixed(0) + "%   |   Average read: " + lEff.toFixed(1) + " ms   |   DB load: " + dbPct + "% of requests", L, 18);

    var lx = hitRate > 0.65 ? mx - 12 : mx + 12;
    p.textAlign(hitRate > 0.65 ? p.RIGHT : p.LEFT, p.BOTTOM);
    p.fill(20, 24, 31);
    p.text(lEff.toFixed(1) + " ms", lx, my - 8);

    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("Hit = 1 ms, Miss = 41 ms", R, T + 4);
  };
}
```

## The idea

Relational databases store table rows in fixed-size **pages** (commonly 8 KiB or 16 KiB). Without an index, answering a filter forces a **full table scan**, reading every page from start to finish.

A **B-tree index** stores keys in sorted order inside a balanced tree where each node fills a page and holds hundreds of child pointers (the **fan-out** $B$). Because keys stay sorted, the lookup follows one pointer per tree level and supports both exact matches and range queries (such as timestamps between Monday and Friday). A **hash index** maps each key directly to a bucket for constant-time equality lookups, though it cannot answer range queries.

Indexes are never free. Every insert, update or delete must modify the table and every index attached to it, a cost called **write amplification**. Adding unnecessary indexes also consumes memory and cache space.

Transactional databases pair indexes with **ACID guarantees**: atomicity (all steps succeed or none do), consistency (constraints hold), isolation (concurrent writes do not corrupt each other) and durability (committed data survives crashes).

A **cache** sits in front of the database to absorb repeated reads of hot keys. The most common pattern is **cache-aside**: the application checks the cache first; on a miss, it queries the database, stores the result with a **time-to-live (TTL)** and returns it. When memory fills up, an eviction policy such as **least recently used (LRU)** discards the entry untouched for the longest time. Caching introduces **staleness** when underlying rows change before TTL expires, and a **cache stampede** when a hot key expires and hundreds of callers miss and hit the database at once.

## The formula

For a table with $N$ rows and a B-tree index of fan-out $B$, the tree height (in page reads) is approximately:

$$
h_{\text{tree}} \approx \lceil \log_B N \rceil
$$

Here $\lceil \cdot \rceil$ rounds up to the next integer, since partial levels still occupy a page. For a cache with hit rate $h$ ($0 \le h \le 1$), hit latency $L_{\text{hit}}$ and miss latency $L_{\text{miss}}$, the effective average read latency is:

$$
L_{\text{eff}} = h \cdot L_{\text{hit}} + (1 - h) \cdot L_{\text{miss}}
$$

In cache-aside reads, $L_{\text{miss}}$ equals the cache lookup time plus the database query time ($L_{\text{hit}} + L_{\text{db}}$).

## The worked example

Consider an illustrative table holding $N = 10{,}000{,}000$ rows at 1,000 bytes each inside 16 KiB (16,384-byte) pages. Each page fits $\lfloor 16{,}384 / 1{,}000 \rfloor = 16$ rows, so a full table scan reads:

$$\lceil 10{,}000{,}000 / 16 \rceil = 625{,}000\text{ pages}$$

Now add a B-tree index with fan-out $B = 200$. Three levels cover $200^3 = 8{,}000{,}000$ keys (just short of 10 million), while four levels cover $200^4 = 1{,}600{,}000{,}000$ keys. So $\lceil \log_{200}(10{,}000{,}000) \rceil = 4$ index page reads plus 1 table heap page read, totalling **5 page reads**: a factor of $625{,}000 / 5 = 125{,}000$ fewer pages touched.

Next, place a cache-aside layer in front of a database receiving $1{,}000$ requests per second, with $L_{\text{hit}} = 1.0$ ms and $L_{\text{db}} = 40.0$ ms (so $L_{\text{miss}} = 41.0$ ms):

| Hit rate $h$ | Effective latency $L_{\text{eff}}$ (ms) | Database queries/s |
|---|---|---|
| 0.00 | 41.0 | 1,000.0 |
| 0.50 | 21.0 | 500.0 |
| 0.80 | 9.0 | 200.0 |
| 0.90 | 5.0 | 100.0 |
| 0.95 | 3.0 | 50.0 |
| 0.99 | 1.4 | 10.0 |

Notice the tail effect. Moving from 0% to 90% cuts average latency from 41.0 ms to 5.0 ms and drops database load 10-fold (to 100 req/s). Moving the last 9 percentage points from 90% to 99% cuts database load another 10-fold (from 100 req/s down to 10 req/s).

To see LRU eviction directly, run a 3-slot cache over the 10-key trace `A, B, C, A, D, A, B, C, A, A`. After the first three misses fill `[A, B, C]`, `A` hits and moves to the newest end (`[B, C, A]`), so `D` evicts `B`. The trace yields 4 hits (hit rate `0.4`) and ends with `['B', 'C', 'A']` from oldest to newest.

## Code

This script reproduces the page counts, B-tree height, effective latencies, database load and LRU trace.

```python
import math
from collections import OrderedDict

N = 10_000_000
rows_per_page = (16 * 1024) // 1000
scan_pages = math.ceil(N / rows_per_page)
fanout = 200
levels = math.ceil(math.log(N, fanout))
print("rows_per_page:", rows_per_page, "scan_pages:", scan_pages)
print("btree_levels:", levels, "plus_heap:", levels + 1, "factor:", scan_pages / (levels + 1))

l_hit, l_miss, qps = 1.0, 41.0, 1000
for h in (0.0, 0.5, 0.8, 0.9, 0.95, 0.99):
    l_eff = h * l_hit + (1 - h) * l_miss
    print(f"h={h:.2f}: L_eff={round(l_eff, 3)} ms, db_qps={round(qps * (1 - h), 1)}")

cap = 3
trace = ["A", "B", "C", "A", "D", "A", "B", "C", "A", "A"]
cache, hits = OrderedDict(), 0
for key in trace:
    if key in cache:
        hits += 1
        cache.move_to_end(key)
    else:
        if len(cache) >= cap:
            cache.popitem(last=False)
        cache[key] = True
print("lru_hits:", hits, "hit_rate:", round(hits / len(trace), 3), "order:", list(cache.keys()))
```

## Where this shows up in LLMs

In retrieval-augmented generation (RAG), metadata stores rely on B-tree and inverted indexes to filter passages by tenant, permission or date before or alongside vector search. Model serving stacks use prefix caching (reusing KV-cache entries for shared system prompts) and exact or semantic response caches to skip redundant inference on repeated queries. Cache invalidation matters just as much as hit rate: a stale cache entry can keep returning outdated policy text long after the source database was updated.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the 10-million-row worked example, how many page reads does a B-tree lookup with fan-out 200 need (including the heap page)?",
      "options": [
        "5 page reads",
        "200 page reads",
        "625,000 page reads",
        "16 page reads"
      ],
      "answer": 0,
      "explain": "Because 200^3 = 8 million is below 10 million and 200^4 = 1.6 billion covers it, the B-tree takes 4 index levels plus 1 table page read, totalling 5 reads."
    },
    {
      "q": "What is the main trade-off of adding extra indexes to a heavily written table?",
      "options": [
        "Queries stop using ACID transactions",
        "Every read turns into a full table scan",
        "Writes slow down and use more space because each index must be updated (write amplification)",
        "Range queries become impossible with B-trees"
      ],
      "answer": 2,
      "explain": "Indexes accelerate reads at the cost of write amplification: inserts, updates and deletes must keep every index structure consistent on disk and in memory."
    },
    {
      "q": "With hit latency 1 ms and miss latency 41 ms, what happens to database query load when cache hit rate climbs from 90% to 99%?",
      "options": [
        "Database load drops by 9%",
        "Database load drops 10-fold, from 10% of requests to 1%",
        "Database load stays constant",
        "Database load increases because of TTL checks"
      ],
      "answer": 1,
      "explain": "The miss rate (1 - h) falls from 0.10 to 0.01, cutting database traffic by a factor of 10 (from 100 req/s down to 10 req/s at 1,000 req/s total)."
    },
    {
      "q": "Which cache failure occurs when a popular key expires and many callers hit the database simultaneously to recompute it?",
      "options": [
        "Head-of-line blocking",
        "Write amplification",
        "Page-table fault",
        "Cache stampede"
      ],
      "answer": 3,
      "explain": "When a hot key expires under high concurrency, every waiting request misses together and rushes the database at once, risking overload."
    }
  ]
}
```
