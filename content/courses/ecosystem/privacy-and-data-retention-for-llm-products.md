---
title: "Privacy and data retention for LLM products"
summary: "Data retention policies decide where prompts live, how long they persist, and how fast total stored exposure shrinks when logs expire automatically."
---

Every prompt an LLM product saves becomes both a storage cost and a privacy liability. Even when a team agrees to delete old logs, copies often linger inside backup snapshots, analytics tables, retrieval caches, and saved evaluation traces. Good retention engineering tracks every copy from creation to expiry so total exposure stays small by design.

Drag left and right in the sketch below to change the live log retention window $T$ (from 1 to 90 days) while backup snapshots stay fixed at 14 days. Click anywhere inside the canvas to toggle 90% pre-storage redaction on or off. Watch how shortening $T$ shrinks the live bar immediately, while backups create a persistent floor until they roll off too.

```p5
// @title Stored sensitive records by retention window
// @height 340
// @caption Drag left and right to change live retention days. Click to toggle 90% redaction.
function sketch(p, size) {
  var liveDays = 30;
  var backupDays = 14;
  var dailyPii = 800;
  var redacted = false;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      liveDays = Math.round(p.constrain(p.map(p.mouseX, 56, p.width - 32, 1, 90), 1, 90));
    }
  };

  p.mouseClicked = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      redacted = !redacted;
    }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    var rate = redacted ? dailyPii * 0.1 : dailyPii;
    var activeRecs = rate * liveDays;
    var backupRecs = rate * backupDays;
    var totalRecs = activeRecs + backupRecs;
    var maxRecs = 800 * (90 + 14);

    var L = 56, R = p.width - 32, T = 52, B = p.height - 64;
    var barAreaW = R - L;
    var barY = T + 46;
    var barH = 44;

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var i = 0; i <= 4; i++) {
      var gx = L + (i / 4) * barAreaW;
      p.line(gx, barY - 12, gx, barY + barH + 14);
    }

    var activeW = (activeRecs / maxRecs) * barAreaW;
    var backupW = (backupRecs / maxRecs) * barAreaW;

    p.noStroke();
    p.fill(36, 70, 216);
    p.rect(L, barY, activeW, barH);
    p.fill(14, 140, 122);
    p.rect(L + activeW, barY, backupW, barH);

    // Total marker dot
    p.fill(255, 79, 31);
    p.circle(L + activeW + backupW, barY + barH / 2, 10);

    // Legend and status
    p.textSize(13);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    var modeText = redacted ? "Redaction on (90% caught)" : "Redaction off (0% caught)";
    p.text("Live retention: " + liveDays + " d  |  Backups: " + backupDays + " d  |  " + modeText, L, 16);

    p.textAlign(p.LEFT, p.TOP);
    p.fill(36, 70, 216);
    p.text("Live store: " + Math.round(activeRecs).toLocaleString() + " records", L, barY + barH + 24);
    p.fill(14, 140, 122);
    p.text("Backup tail: " + Math.round(backupRecs).toLocaleString() + " records", L + 210, barY + barH + 24);

    p.fill(255, 79, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Total exposed sensitive records: " + Math.round(totalRecs).toLocaleString(), L, barY + barH + 52);

    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    p.text("0", L, barY + barH + 92);
    p.text(Math.round(maxRecs / 2).toLocaleString(), L + barAreaW / 2, barY + barH + 92);
    p.text(maxRecs.toLocaleString() + " max scale", R - 20, barY + barH + 92);
    p.stroke(20, 24, 31);
    p.line(L, barY + barH + 84, R, barY + barH + 84);
  };
}
```

## The idea

Retention engineering treats every storage tier as a separate queue with its own expiry rule. Most LLM products write user data into several places:

- **In-flight memory:** request payloads held while streaming an answer, discarded when the connection closes.
- **Hot operational logs:** prompts, tool outputs, and latency metadata stored for debugging and monitoring.
- **Backups and snapshots:** immutable daily archives created for disaster recovery.
- **Derived stores:** retrieval indexes, response caches, and saved evaluation datasets.

Teams often shorten the TTL (time to live) on hot logs while forgetting immutable backups or exported evaluation files. Under a **zero-data-retention** (ZDR) agreement with an external inference provider, the provider skips storing prompt text after returning the response, yet the application's own database and tracing pipeline can still retain sensitive records for months.

Two levers work together to cut exposure: **shorter effective retention** (deleting data sooner from both live stores and backups) and **pre-storage redaction** (stripping names, emails, and account numbers before writing a record to disk). Separating product telemetry (latency, token counts, status codes) from raw prompt text lets engineers debug outages without storing customer content at all.

## The formula

Suppose an application receives $r$ prompts per day, a fraction $p$ contains personal identifiers (PII), and a pre-storage redaction step removes a fraction $q$ before logging. If live logs expire after $T$ days and immutable rolling backups expire after $B$ days, the effective retention horizon is $T_{\text{eff}} = T + B$. In steady state, total stored volume and total sensitive records are:

$$
V_{\text{total}} = r \cdot s \cdot (T + B), \qquad N_{\text{pii}} = r \cdot p \cdot (1 - q) \cdot (T + B)
$$

Here $s$ is the average size of one stored record in megabytes. For a user-requested deletion, if an asynchronous erasure job finishes within $D$ days, the record disappears from live and vector stores by day $D$, and from the final rolling backup by day $D + B$.

## The worked example

All numbers below are illustrative and use decimal MB ($1\text{ MB} = 1{,}000\text{ KB}$). A support product processes $r = 10{,}000$ prompts per day, each averaging $s = 0.004\text{ MB}$ ($4\text{ KB}$) with metadata. A fraction $p = 0.08$ ($8\%$, or $800$ prompts/day) accidentally contains personal data.

| Policy | Live $T$ (d) | Backup $B$ (d) | $T_{\text{eff}}$ (d) | Total logs (MB) | Active PII records | Total PII incl. backups | Reduction vs baseline |
|---|---|---|---|---|---|---|---|
| Baseline | $365$ | $30$ | $395$ | $15{,}800.0$ | $292{,}000$ | $316{,}000$ | $0.0\%$ |
| Short TTL | $30$ | $14$ | $44$ | $1{,}760.0$ | $24{,}000$ | $35{,}200$ | $88.9\%$ |
| Minimal TTL + redaction ($q=0.90$) | $7$ | $7$ | $14$ | $560.0$ | $560$ | $1{,}120$ | $99.6\%$ |

Dropping live retention from $365$ to $30$ days and backups from $30$ to $14$ days cuts stored sensitive records from $316{,}000$ to $35{,}200$, an $88.9\%$ reduction. Adding $90\%$ pre-storage redaction and tightening both windows to $7$ days brings total sensitive records down to $1{,}120$, removing $99.6\%$ of the baseline exposure.

For an individual erasure request under the Short TTL policy, suppose the deletion job runs with delay $D = 2$ days alongside $B = 14$-day backups. Live and vector copies vanish by day $2$, while the last backup copy expires on day $16$.

## Code

This Python block reproduces every number in the table and verifies the erasure propagation timeline.

```python
prompts_per_day = 10000
pii_fraction = 0.08
record_mb = 0.004  # 4 KB per stored prompt record (decimal MB)

policies = [
    ("Baseline", 365, 30, 0.0),
    ("Short TTL", 30, 14, 0.0),
    ("Minimal TTL + redaction", 7, 7, 0.90),
]

baseline_sensitive = None
print("Retention policies (illustrative, decimal MB):")
for name, T_live, B_backup, redact_rate in policies:
    T_eff = T_live + B_backup
    total_logs_mb = prompts_per_day * record_mb * T_eff
    sensitive_per_day = prompts_per_day * pii_fraction * (1.0 - redact_rate)
    active_sensitive = sensitive_per_day * T_live
    total_sensitive = sensitive_per_day * T_eff
    if baseline_sensitive is None:
        baseline_sensitive = total_sensitive
    reduction_pct = (1.0 - total_sensitive / baseline_sensitive) * 100.0
    print(
        f"{name}: T_eff={T_eff}d, total_logs={total_logs_mb:.1f} MB, "
        f"active_pii={round(active_sensitive)}, total_pii={round(total_sensitive)}, "
        f"reduction={reduction_pct:.1f}%"
    )

# Erasure propagation timeline (Short TTL policy)
delete_job_days = 2
backup_days = 14
print(f"\nErasure complete (live/vector): day {delete_job_days}")
print(f"Erasure complete (backups): day {delete_job_days + backup_days}")
```

## Where this shows up in LLMs

Production LLM platforms pair retention policies directly with automated lifecycle rules on object storage, database TTL indexes, and scheduled redaction sweeps. When customers ask how long prompts stay on disk, engineers can answer with measured numbers across every tier, including backups and evaluation snapshots.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does a zero-data-retention (ZDR) agreement with an external model provider not automatically guarantee zero stored prompts?",
      "options": [
        "Because ZDR only applies to image generation endpoints",
        "Because the application's own logs, traces, caches, and backups can still store prompt copies",
        "Because model weights always save every user prompt permanently",
        "Because HTTP responses cannot be streamed without database storage"
      ],
      "answer": 1,
      "explain": "ZDR stops the provider from retaining prompts after inference, but it does not govern what your own backend, observability tools, or snapshots write to disk."
    },
    {
      "q": "In the worked example, how many total sensitive records remain under the Short TTL policy (T=30, B=14, q=0.0)?",
      "options": [
        "316,000",
        "24,000",
        "1,120",
        "35,200"
      ],
      "answer": 3,
      "explain": "At 800 sensitive prompts per day over T_eff = 30 + 14 = 44 days, total stored sensitive records equal 800 x 44 = 35,200. The value 24,000 counts only live logs and misses backups."
    },
    {
      "q": "If a deletion job takes D = 2 days and immutable backups roll off after B = 14 days, when is the last copy of a deleted user's prompt gone?",
      "options": [
        "Day 16",
        "Day 2",
        "Day 12",
        "Day 14"
      ],
      "answer": 0,
      "explain": "The last backup taken just before the live record is erased on day 2 stays intact until day 2 + 14 = 16."
    },
    {
      "q": "Which change keeps debugging outages easy while shrinking sensitive log storage?",
      "options": [
        "Raising live retention from 30 to 365 days",
        "Disabling backup expiration completely",
        "Logging numeric telemetry separately and redacting raw prompts before storage",
        "Copying every raw prompt into an unindexed evaluation snapshot"
      ],
      "answer": 2,
      "explain": "Latency, status codes, and token counts solve most reliability debugging without exposing personal data. Pre-storage redaction limits exposure when prompt text is needed."
    }
  ]
}
```
