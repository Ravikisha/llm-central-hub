---
title: "SQL basics for ML data with sqlite3"
summary: "Query tables with SELECT, WHERE, JOIN and GROUP BY using Python's built-in sqlite3 module, keeping missing evaluations visible and queries safe."
---

Before you train a model or compare two prompt templates, your examples, labels and evaluation logs usually live in tables. SQL lets you filter, join and summarize those tables in a few clear lines instead of nested Python loops. Python's standard library includes `sqlite3`, so you can run real SQL right inside memory or against a single local file.

Toggle the join type and score filter in the sketch to see how the `prompts` and `runs` tables combine. Notice what happens to prompt 4 (which has no evaluation run yet) under `INNER JOIN` versus `LEFT JOIN`.

```p5
// @title How INNER JOIN and LEFT JOIN treat unmatched rows
// @height 340
// @caption Toggle the join type and score filter to inspect surviving rows.
function sketch(p, size) {
  var joinType = "left";
  var filterHigh = false;
  var rows = [
    { pid: 1, cat: "rag", model: "small", score: 0.8 },
    { pid: 1, cat: "rag", model: "large", score: 0.9 },
    { pid: 2, cat: "rag", model: "small", score: 0.6 },
    { pid: 3, cat: "code", model: "small", score: 0.4 },
    { pid: 3, cat: "code", model: "large", score: 0.7 },
    { pid: 4, cat: "code", model: null, score: null }
  ];
  var btns = [];

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function layoutButtons() {
    var w = Math.min(180, (p.width - 56) / 3);
    var gap = 10;
    var sx = (p.width - (w * 3 + gap * 2)) / 2;
    var y = p.height - 46;
    btns = [
      { id: "inner", x: sx, y: y, w: w, h: 30, label: "INNER JOIN" },
      { id: "left", x: sx + w + gap, y: y, w: w, h: 30, label: "LEFT JOIN" },
      { id: "flt", x: sx + (w + gap) * 2, y: y, w: w, h: 30, label: filterHigh ? "score >= 0.5: on" : "score >= 0.5: off" }
    ];
  }

  p.mousePressed = function () {
    layoutButtons();
    for (var i = 0; i < btns.length; i++) {
      var b = btns[i];
      if (p.mouseX >= b.x && p.mouseX <= b.x + b.w && p.mouseY >= b.y && p.mouseY <= b.y + b.h) {
        if (b.id === "inner") joinType = "inner";
        if (b.id === "left") joinType = "left";
        if (b.id === "flt") filterHigh = !filterHigh;
      }
    }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    layoutButtons();
    var L = 36, R = p.width - 36, TW = R - L;
    var cols = [L + TW * 0.03, L + TW * 0.22, L + TW * 0.43, L + TW * 0.64];
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("prompt", cols[0], 32);
    p.text("category", cols[1], 32);
    p.text("model", cols[2], 32);
    p.text("score", cols[3], 32);
    p.stroke(20, 24, 31, 30);
    p.line(L, 44, R, 44);

    var kept = 0, scoreSum = 0, scoreN = 0;
    for (var i = 0; i < rows.length; i++) {
      var r = rows[i];
      var isNull = r.model === null;
      var inJoin = !(joinType === "inner" && isNull);
      var passFilter = !filterHigh || (!isNull && r.score >= 0.5);
      var active = inJoin && passFilter;
      var y = 66 + i * 32;
      if (active) {
        kept++;
        if (!isNull) { scoreSum += r.score; scoreN++; }
        p.noStroke();
        p.fill(isNull ? 255 : 14, isNull ? 79 : 140, isNull ? 31 : 122, 24);
        p.rect(L, y - 13, R - L, 26, 4);
      }
      p.noStroke();
      p.fill(active ? (isNull ? 255 : 20) : 110, active ? (isNull ? 79 : 24) : 118, active ? (isNull ? 31 : 31) : 129);
      p.text(String(r.pid), cols[0], y);
      p.text(r.cat, cols[1], y);
      p.text(isNull ? "NULL" : r.model, cols[2], y);
      p.text(isNull ? "NULL" : r.score.toFixed(2), cols[3], y);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(active ? "kept" : "dropped", R - 10, y);
      p.textAlign(p.LEFT, p.CENTER);
    }

    var avgTxt = scoreN > 0 ? (scoreSum / scoreN).toFixed(3) : "n/a";
    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.CENTER, p.CENTER);
    p.text("Kept rows: " + kept + "   |   Non-null scores: " + scoreN + "   |   Mean score: " + avgTxt, p.width / 2, p.height - 76);

    for (i = 0; i < btns.length; i++) {
      var b = btns[i];
      var sel = (b.id === joinType) || (b.id === "flt" && filterHigh);
      p.stroke(sel ? 36 : 20, sel ? 70 : 24, sel ? 216 : 31, sel ? 255 : 30);
      p.strokeWeight(sel ? 2 : 1);
      p.fill(250, 250, 251);
      p.rect(b.x, b.y, b.w, b.h, 6);
      p.noStroke();
      p.fill(sel ? 36 : 20, sel ? 70 : 24, sel ? 216 : 31);
      p.textAlign(p.CENTER, p.CENTER);
      p.text(b.label, b.x + b.w / 2, b.y + b.h / 2);
    }
  };
}
```

## Core SQL ideas

A relational table holds rows (records) and typed columns. A **primary key** uniquely identifies each row in its table, and a **foreign key** links rows in one table to primary keys in another.

SQL reads top-to-bottom as `SELECT ... FROM ... JOIN ... WHERE ... GROUP BY ... ORDER BY ...`, though the database executes those steps in a specific logical order: pick tables and `JOIN` them, filter rows with `WHERE`, aggregate with `GROUP BY`, compute `SELECT` expressions, and sort with `ORDER BY`.

Two join choices matter constantly in data work:

- **`INNER JOIN`** returns only rows that match in both tables. Unmatched rows disappear quietly.
- **`LEFT JOIN`** keeps every row from the left table and fills missing matches from the right table with `NULL`, making gaps visible.

Notice what happens when you add `WHERE score >= 0.5` after a `LEFT JOIN`: because `NULL >= 0.5` is not true, the unmatched row disappears too.

When summarizing a group $G_m$ (for example, all evaluation runs of model $m$), SQL's `AVG` skips `NULL` values and computes:

$$
\bar{s}_m = \frac{1}{n_m} \sum_{i \in G_m} s_i
$$

Here $\bar{s}_m$ is the mean score for group $m$, $G_m$ holds the rows in that group, $n_m$ is the count of non-null scores, and $s_i$ is the score on row $i$. That is why `COUNT(*)` (every row) and `COUNT(r.run_id)` (matched runs only) can disagree after a `LEFT JOIN`.

Always pass dynamic values with `?` placeholders (`conn.execute(sql, (val1, val2))`) instead of string formatting. **Parameterized queries** stop malformed quotes and SQL injection when text comes from prompts or users.

## Worked example

Use two small tables (illustrative numbers): `prompts` has 4 rows and `runs` has 5 rows. Prompt 4 (`"Parse JSON safely"`, category `code`) has not been evaluated yet.

| `run_id` | `prompt_id` | `model` | `score` | `latency_ms` |
|---|---|---|---|---|
| 10 | 1 (`rag`) | `small` | 0.80 | 120 |
| 11 | 2 (`rag`) | `small` | 0.60 | 140 |
| 12 | 3 (`code`) | `small` | 0.40 | 110 |
| 13 | 1 (`rag`) | `large` | 0.90 | 260 |
| 14 | 3 (`code`) | `large` | 0.70 | 240 |

Step through five queries:

1. **`INNER JOIN` vs `LEFT JOIN`.** `INNER JOIN` matches `prompts` to `runs` and returns `5` rows. `LEFT JOIN` returns `6` rows because prompt 4 appears with `NULL` (`None` in Python) for `model` and `score`.
2. **`WHERE score >= 0.5`.** Drops run 12 (`0.40`), leaving `4` rows ordered from `0.90` down to `0.60`.
3. **`GROUP BY model`.** `large` has `2` runs with mean score $(0.90 + 0.70) / 2 = 0.800$ and mean latency `250.0` ms. `small` has `3` runs with mean score $(0.80 + 0.60 + 0.40) / 3 = 0.600$ and mean latency $(120 + 140 + 110) / 3 = 123.333$ ms.
4. **`GROUP BY category` with `LEFT JOIN`.** Category `rag` has `3` total rows, `3` runs and mean score $(0.80 + 0.60 + 0.90) / 3 = 0.767$. Category `code` has `3` total rows (`COUNT(*) = 3`) because of prompt 4, only `2` actual runs (`COUNT(r.run_id) = 2`), and mean score $(0.40 + 0.70) / 2 = 0.550$.
5. **Parameterized filter.** Passing `("rag", 0.7)` to `WHERE p.category = ? AND r.score >= ?` returns 2 rows: `(1, 'large', 0.9)` and `(1, 'small', 0.8)`.

## Code

This builds both tables in memory with `sqlite3`, loads them with `executemany`, and reproduces every query above.

```python
import sqlite3

conn = sqlite3.connect(":memory:")
with conn:
    conn.execute(
        """
        CREATE TABLE prompts (
            prompt_id INTEGER PRIMARY KEY,
            category TEXT NOT NULL,
            text TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE runs (
            run_id INTEGER PRIMARY KEY,
            prompt_id INTEGER NOT NULL,
            model TEXT NOT NULL,
            score REAL NOT NULL,
            latency_ms INTEGER NOT NULL,
            FOREIGN KEY (prompt_id) REFERENCES prompts (prompt_id)
        )
        """
    )
    conn.executemany(
        "INSERT INTO prompts VALUES (?, ?, ?)",
        [
            (1, "rag", "What is BM25?"),
            (2, "rag", "Define TF-IDF"),
            (3, "code", "Reverse a list"),
            (4, "code", "Parse JSON safely"),
        ],
    )
    conn.executemany(
        "INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
        [
            (10, 1, "small", 0.80, 120),
            (11, 2, "small", 0.60, 140),
            (12, 3, "small", 0.40, 110),
            (13, 1, "large", 0.90, 260),
            (14, 3, "large", 0.70, 240),
        ],
    )

# 1. INNER JOIN vs LEFT JOIN row counts
inner_count = conn.execute(
    "SELECT COUNT(*) FROM prompts p INNER JOIN runs r ON p.prompt_id = r.prompt_id"
).fetchone()[0]
left_rows = conn.execute(
    """
    SELECT p.prompt_id, p.category, r.model, r.score
    FROM prompts p
    LEFT JOIN runs r ON p.prompt_id = r.prompt_id
    ORDER BY p.prompt_id, r.run_id
    """
).fetchall()
print("inner join rows:", inner_count)
print("left join rows:", len(left_rows))
print("unmatched rows:", [row for row in left_rows if row[2] is None])

# 2. Filter with WHERE
filtered = conn.execute(
    "SELECT run_id, model, score FROM runs WHERE score >= 0.5 ORDER BY score DESC"
).fetchall()
print("score >= 0.5 rows:", len(filtered), filtered)

# 3. Group by model
by_model = conn.execute(
    """
    SELECT model, COUNT(*) AS n_runs, AVG(score) AS avg_score, AVG(latency_ms) AS avg_lat
    FROM runs
    GROUP BY model
    ORDER BY avg_score DESC
    """
).fetchall()
for model, n_runs, avg_score, avg_lat in by_model:
    print(f"model {model}: n={n_runs} avg_score={round(avg_score, 3)} avg_lat={round(avg_lat, 3)}")

# 4. Group by category with LEFT JOIN: COUNT(*) vs COUNT(r.run_id)
by_cat = conn.execute(
    """
    SELECT p.category, COUNT(*) AS total_rows, COUNT(r.run_id) AS n_runs, AVG(r.score) AS avg_score
    FROM prompts p
    LEFT JOIN runs r ON p.prompt_id = r.prompt_id
    GROUP BY p.category
    ORDER BY p.category
    """
).fetchall()
for cat, total_rows, n_runs, avg_score in by_cat:
    print(f"category {cat}: total_rows={total_rows} n_runs={n_runs} avg_score={round(avg_score, 3)}")

# 5. Parameterized query (safe against injection)
param_rows = conn.execute(
    """
    SELECT p.prompt_id, r.model, r.score
    FROM prompts p
    INNER JOIN runs r ON p.prompt_id = r.prompt_id
    WHERE p.category = ? AND r.score >= ?
    ORDER BY r.score DESC
    """,
    ("rag", 0.7),
).fetchall()
print("param query (rag, >=0.7):", param_rows)

conn.close()
```

Using `with conn:` commits the transaction automatically on success and rolls it back if an error occurs.

## Where this shows up in LLMs

Evaluation harnesses store prompt metadata, model labels, latency and judge scores in relational tables so engineers can slice regressions by category or dataset split. Data curation pipelines join raw documents with deduplication flags and quality scores before exporting training batches.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why does LEFT JOIN from prompts to runs return 6 rows while INNER JOIN returns 5?",
      "options": [
        "LEFT JOIN duplicates the highest-scoring run",
        "Prompt 4 has no matching row in runs, so LEFT JOIN keeps it with NULL values",
        "INNER JOIN drops all runs from the code category",
        "sqlite3 ignores primary keys during INNER JOIN"
      ],
      "answer": 1,
      "explain": "INNER JOIN keeps only matched pairs (5 runs). LEFT JOIN preserves every prompt row, so unmatched prompt 4 adds a sixth row filled with NULL for run columns."
    },
    {
      "q": "After LEFT JOIN and GROUP BY p.category on the worked example, what do COUNT(*) and COUNT(r.run_id) return for 'code'?",
      "options": [
        "COUNT(*) is 3 and COUNT(r.run_id) is 2",
        "Both return 2",
        "Both return 3",
        "COUNT(*) is 2 and COUNT(r.run_id) is 3"
      ],
      "answer": 0,
      "explain": "Prompt 4 produces a row with NULL for r.run_id. COUNT(*) counts every row in the group (3), while COUNT(r.run_id) counts only non-null run IDs (2)."
    },
    {
      "q": "What happens to an unmatched LEFT JOIN row (where r.score is NULL) if you add WHERE r.score >= 0.5?",
      "options": [
        "It stays with a score of 0.0",
        "It is promoted to the top of the result list",
        "SQLite automatically converts NULL to 0.5",
        "It is filtered out because NULL >= 0.5 does not evaluate to true"
      ],
      "answer": 3,
      "explain": "A WHERE filter removes rows that do not satisfy the condition, including NULL comparisons, so an unmatched LEFT JOIN row disappears unless you explicitly allow r.score IS NULL."
    },
    {
      "q": "Why should you use ? placeholders in sqlite3 instead of Python f-strings?",
      "options": [
        "f-strings are not allowed inside functions",
        "Placeholders run queries without creating a table",
        "Parameterized queries prevent SQL injection and quoting bugs from untrusted text",
        "Placeholders turn INNER JOIN into LEFT JOIN"
      ],
      "answer": 2,
      "explain": "Passing values separately keeps user text from being parsed as SQL code, which prevents both injection attacks and accidental syntax errors on quotes."
    }
  ]
}
```
