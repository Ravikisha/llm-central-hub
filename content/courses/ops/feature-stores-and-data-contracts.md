---
title: "Feature stores and data contracts"
summary: "Shared feature definitions stop training-serving skew, while data contracts catch broken schemas and missing values before bad rows reach models."
---

A model can score well in evaluation and still fail quietly in production because the inputs it sees live do not match the inputs it trained on. Two common causes are training-serving skew (computing the same feature slightly differently offline and online) and broken upstream data (renamed columns, unexpected nulls, or out-of-range values). Feature stores and data contracts solve those two problems directly.

Drag left and right in the sketch below to change the missing-value rate in a batch of 1,000 incoming rows. Each square in the grid represents 10 rows. When the observed null rate stays at or below the teal 2.0% contract limit, the batch passes; cross above it and the contract flags a violation and quarantines the batch.

```p5
// @title Data contract null-rate gate
// @height 310
// @caption Drag left and right to change the missing-value rate from 0% to 6%.
function sketch(p, size) {
  var nullRate = 0.028;
  var limit = 0.02;
  var maxRate = 0.06;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function updateRate() {
    var L = 48, R = p.width - 36;
    nullRate = p.constrain(p.map(p.mouseX, L, R, 0, maxRate), 0, maxRate);
  }

  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) { updateRate(); }
  };
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) { updateRate(); }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 48, R = p.width - 36;
    var barY = 92, barH = 22;
    function X(r) { return L + (r / maxRate) * (R - L); }

    var pass = nullRate <= limit;
    var nullRows = Math.round(nullRate * 1000);
    var badCells = Math.round(nullRate * 100);

    // Header readout
    p.noStroke();
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("Observed null rate: " + (nullRate * 100).toFixed(1) + "% (" + nullRows + " of 1,000 rows)", L, 24);
    p.textAlign(p.RIGHT, p.TOP);
    if (pass) {
      p.fill(14, 140, 122);
      p.text("Contract pass", R, 24);
    } else {
      p.fill(255, 79, 31);
      p.text("Contract fail: quarantine batch", R, 24);
    }

    // Track
    p.fill(20, 24, 31, 30);
    p.rect(L, barY, R - L, barH, 4);
    p.fill(pass ? 14 : 255, pass ? 140 : 79, pass ? 122 : 31);
    p.rect(L, barY, X(nullRate) - L, barH, 4);

    // Limit marker
    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    p.line(X(limit), barY - 14, X(limit), barY + barH + 10);
    p.noStroke();
    p.fill(14, 140, 122);
    p.textAlign(p.CENTER, p.BOTTOM);
    p.text("Limit 2.0%", X(limit), barY - 18);

    // Axis ticks
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (var t = 0; t <= 6; t += 1) {
      p.text(t + "%", X(t / 100), barY + barH + 12);
    }

    // 25 x 4 sample grid (100 cells, 10 rows each)
    var cols = 25, rows = 4, gap = 4;
    var gridW = R - L;
    var cellW = (gridW - gap * (cols - 1)) / cols;
    var cellH = 18;
    var gridTop = 182;
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("Sample batch (each square = 10 rows; orange = missing)", L, gridTop - 10);

    for (var i = 0; i < 100; i++) {
      var c = i % cols;
      var r = Math.floor(i / cols);
      var gx = L + c * (cellW + gap);
      var gy = gridTop + r * (cellH + gap);
      p.fill(i < badCells ? 255 : 36, i < badCells ? 79 : 70, i < badCells ? 31 : 216);
      p.rect(gx, gy, cellW, cellH, 3);
    }
  };
}
```

## Two jobs, one boundary

A **feature store** keeps a single definition for each model input and serves it from two places. The **offline store** holds historical tables for training, supporting **point-in-time joins** so each training row only sees feature values that existed when the event occurred. The **online store** keeps the latest value per entity in a fast key-value lookup for live predictions.

Without a shared definition, teams often compute a feature in SQL for training and rewrite it in Python or Go for serving. Small differences creep in: a UTC day boundary versus local time, a missing cache key defaulting to zero instead of null, or a rolling window off by one hour. That drift is **training-serving skew**.

A **data contract** sits at the boundary between a data producer and a model consumer. It is a machine-checked agreement listing required column names, types, allowed ranges, maximum null rate, and maximum staleness (freshness lag). If a producer breaks the contract, the pipeline halts or quarantines the batch before corrupted values poison the model.

## Measuring skew and contract checks

Suppose you log both the offline training value $x_i^{\text{train}}$ and the online serving value $x_i^{\text{serve}}$ for the same $n$ entities. **Mean absolute skew** measures the average gap between them:

$$
\text{MAS} = \frac{1}{n} \sum_{i=1}^{n} \left| x_i^{\text{train}} - x_i^{\text{serve}} \right|
$$

Here $n$ is the number of matched entities, $x_i^{\text{train}}$ is the offline value, and $x_i^{\text{serve}}$ is the online value. A zero value means both paths agree exactly on every logged entity.

For a data contract over a batch of $N$ incoming rows, the **null rate** is:

$$
r_{\text{null}} = \frac{c_{\text{null}}}{N}
$$

Here $c_{\text{null}}$ is the count of rows missing the required feature and $N$ is the total row count. A contract passes only when every check holds at once: $r_{\text{null}} \le \tau_{\text{null}}$ (null limit), out-of-range count equals zero, and maximum staleness is at most $\tau_{\text{fresh}}$.

## The worked example

Take an illustrative feature `days_since_last_order` logged across $n = 8$ orders, comparing offline batch values against online cache lookups:

| Order | Offline | Online | Absolute gap | Likely cause |
|---|---|---|---|---|
| 1 | 3 | 3 | 0 | Match |
| 2 | 7 | 8 | 1 | Timezone boundary |
| 3 | 12 | 12 | 0 | Match |
| 4 | 0 | 0 | 0 | Match |
| 5 | 5 | 4 | 1 | Timezone boundary |
| 6 | 14 | 0 | 14 | Cache miss defaulted to 0 |
| 7 | 9 | 9 | 0 | Match |
| 8 | 2 | 2 | 0 | Match |

Sum the gaps: $0 + 1 + 0 + 0 + 1 + 14 + 0 + 0 = 16$. Divide by $n = 8$ to get $\text{MAS} = 2.0$ days. Three of the eight entities disagree, giving a mismatch rate of $3 / 8 = 0.375$. Notice how one cache-miss fallback dominates the average gap.

Now apply a data contract to an incoming batch of $N = 1{,}000$ rows with three rules: null rate at most $0.020$, values inside $[0, 365]$, and freshness lag at most $15$ minutes. Suppose $28$ rows are null, $3$ rows contain negative values, and the oldest row lag is $11$ minutes.

- Null rate: $28 / 1{,}000 = 0.028 > 0.020$ (fail).
- Range check: $3$ out-of-range rows (fail).
- Freshness check: $11 \le 15$ minutes (pass).

Two of three rules fail, so the batch is quarantined before it enters the online store.

Finally, picture a point-in-time join for an order placed on day 10. Two feature snapshots exist: day 8 (value `5`) and day 12 (value `9`). A naive join that grabs the latest row leaks day 12 (`9`) from the future into training; a point-in-time join filters to snapshots with day $\le 10$ and picks `(8, 5)`.

## Code

This script reproduces the skew calculation, the contract gate, and the point-in-time lookup.

```python
offline = [3, 7, 12, 0, 5, 14, 9, 2]
online = [3, 8, 12, 0, 4, 0, 9, 2]

diffs = [abs(a - b) for a, b in zip(offline, online)]
mas = sum(diffs) / len(diffs)
mismatch_rate = sum(1 for d in diffs if d > 0) / len(diffs)
print("abs diffs:", diffs)
print("sum abs diffs:", sum(diffs))
print("mean absolute skew:", round(mas, 3))
print("mismatch rate:", round(mismatch_rate, 3))

n_rows = 1000
null_count = 28
out_of_range = 3
max_lag_min = 11

null_threshold = 0.02
freshness_threshold_min = 15

null_rate = null_count / n_rows
checks = {
    "null_rate": null_rate <= null_threshold,
    "range_0_365": out_of_range == 0,
    "freshness_15m": max_lag_min <= freshness_threshold_min,
}
print("null_rate:", round(null_rate, 3), "limit:", null_threshold)
print("checks:", checks)
print("contract_pass:", all(checks.values()))

order_day = 10
snapshots = [(8, 5), (12, 9)]
valid = [s for s in snapshots if s[0] <= order_day]
print("valid point-in-time snapshot:", valid[-1])
print("leaked latest snapshot:", snapshots[-1])
```

## Where this shows up in LLMs

Even when an LLM takes raw text instead of tabular columns, retrieval-augmented generation (RAG) depends on structured metadata. Fields like tenant ID, publish timestamp, access role, and embedding model version behave just like online features. A data contract stops an ingestion bug from indexing empty chunks or dropping a tenant tag, which would otherwise silently degrade retrieval quality or leak documents across users.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is training-serving skew?",
      "options": [
        "Having fewer training rows than test rows",
        "Computing the same feature differently during training and live serving",
        "Running inference on a CPU instead of a GPU",
        "Sorting database records by descending timestamp"
      ],
      "answer": 1,
      "explain": "Skew happens when offline and online code paths produce different values for the same entity, such as mismatched timezone rules or cache fallbacks. Shared feature definitions in a feature store reduce it."
    },
    {
      "q": "In the worked example, what is the mean absolute skew across the eight orders?",
      "options": [
        "0.375 days",
        "14.0 days",
        "1.0 days",
        "2.0 days"
      ],
      "answer": 3,
      "explain": "The absolute gaps sum to 1 + 1 + 14 = 16 across 8 orders, so MAS is 16 / 8 = 2.0 days. Notice that 0.375 is the mismatch rate (3 of 8), and 14 is the single largest gap."
    },
    {
      "q": "Why does a feature store use a point-in-time join when building training tables?",
      "options": [
        "To stop future feature snapshots from leaking into historical training rows",
        "To compress floating-point vectors into integers",
        "To speed up online key-value lookups",
        "To replace the need for data contracts"
      ],
      "answer": 0,
      "explain": "A naive join grabs the latest snapshot even if it was recorded after the event occurred. A point-in-time join restricts each row to snapshots available at or before the event time."
    },
    {
      "q": "In the 1,000-row contract check, freshness passed at 11 minutes, but null rate was 0.028 and 3 rows were negative. What should happen?",
      "options": [
        "Approve the batch because one check passed",
        "Raise the null limit automatically to 0.030",
        "Quarantine the batch because every rule in the contract must pass",
        "Delete the freshness check"
      ],
      "answer": 2,
      "explain": "A data contract is a conjunction: failing either the null threshold (0.020) or the range rule [0, 365] fails the entire batch. Raising limits automatically defeats the protection."
    }
  ]
}
```
