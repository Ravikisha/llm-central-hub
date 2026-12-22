---
title: "Capstone: document intelligence pipeline"
summary: "Build an ingestion, layout-aware parsing, schema extraction, validation, and human-review routing pipeline with field-level F1 and selective abstention metrics."
---

Turning messy invoices, forms, or reports into reliable database records takes more than one prompt to a language model. OCR mistakes scramble columns, models invent plausible missing dates, and silent schema errors slip straight into downstream tables. In this capstone, you build an end-to-end document intelligence pipeline that parses text with layout cues, extracts typed schema fields, validates business rules, and routes low-confidence or missing fields to human review.

Drag left and right in the sketch below to move the confidence threshold $\tau$. Each bar shows one of the 11 emitted fields from the worked example, sorted by confidence. Teal bars are exact matches, orange bars are extraction errors, and fading marks fields routed to human review instead of auto-accepted.

```p5
// @title Selective abstention across 11 emitted fields
// @height 340
// @caption Drag left and right to change the confidence threshold tau.
function sketch(p, size) {
  var tau = 0.75;
  var fields = [
    { label: "D3 amt", conf: 0.54, ok: 0 },
    { label: "D2 date", conf: 0.62, ok: 0 },
    { label: "D4 amt", conf: 0.82, ok: 0 },
    { label: "D2 amt", conf: 0.86, ok: 1 },
    { label: "D4 date", conf: 0.88, ok: 1 },
    { label: "D3 id", conf: 0.90, ok: 1 },
    { label: "D1 date", conf: 0.91, ok: 1 },
    { label: "D2 id", conf: 0.94, ok: 1 },
    { label: "D1 amt", conf: 0.95, ok: 1 },
    { label: "D4 id", conf: 0.96, ok: 1 },
    { label: "D1 id", conf: 0.98, ok: 1 }
  ];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateTau() {
    var L = 56, R = p.width - 24;
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      tau = p.constrain(p.map(p.mouseX, L, R, 0.50, 0.95), 0.50, 0.95);
    }
  }
  p.mouseDragged = updateTau;
  p.mousePressed = updateTau;
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 24, T = 62, B = p.height - 52;
    var plotW = R - L;
    var plotH = B - T;
    function X(c) { return L + ((c - 0.50) / 0.50) * plotW; }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0.5; g <= 1.001; g += 0.1) {
      p.line(X(g), T, X(g), B);
    }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    var accepted = 0, correct = 0;
    var barH = Math.floor(plotH / fields.length) - 4;
    for (var i = 0; i < fields.length; i++) {
      var f = fields[i];
      var y = T + i * (barH + 4);
      var keep = f.conf >= tau;
      if (keep) { accepted++; correct += f.ok; }
      p.noStroke();
      if (keep) {
        if (f.ok) { p.fill(14, 140, 122); } else { p.fill(255, 79, 31); }
      } else {
        p.fill(110, 118, 129);
      }
      p.rect(L, y, X(f.conf) - L, barH, 3);
      p.fill(20, 24, 31);
      p.textSize(13);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(f.label, L - 8, y + barH / 2);
    }
    var tx = X(tau);
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.line(tx, T - 8, tx, B + 4);
    var cov = accepted / fields.length;
    var selAcc = accepted > 0 ? correct / accepted : 1.0;
    var reviewCount = (fields.length - accepted) + 1;
    p.noStroke();
    p.fill(36, 70, 216);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Threshold tau = " + tau.toFixed(2), L, 14);
    p.fill(20, 24, 31);
    p.text("Auto: " + accepted + "/11 (" + (cov * 100).toFixed(1) + "%)", L + 165, 14);
    p.fill(14, 140, 122);
    p.text("Selective acc: " + (selAcc * 100).toFixed(1) + "%", L, 34);
    p.fill(255, 79, 31);
    p.text("Review (+1 miss): " + reviewCount, L + 165, 34);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (g = 0.5; g <= 1.001; g += 0.1) {
      p.text(g.toFixed(1), X(g), B + 8);
    }
    p.text("Extractor confidence score", (L + R) / 2, B + 28);
  };
}
```

## Project scope

Build a local Python document pipeline over a small synthetic corpus of at least 12 structured documents (such as invoices, receipts, or purchase orders) with exact ground-truth JSON records. Synthetic templates keep the project free of personal data while letting you inject realistic noise such as line-break splits, missing dates, and swapped columns.

Your pipeline must:

- Preserve basic layout cues (page number, line order, or column boundaries) when turning raw text or OCR-like output into structured blocks.
- Extract a strict typed schema (for example: `invoice_id`, `due_date`, `total_amount`) with a normalized format (ISO dates, numeric currency strings) and a per-field confidence score.
- Run deterministic validators after extraction, checking regex formats, required-field presence, and cross-field rules (such as line items summing to the total).
- Route any field that is missing, fails a validator, or falls below threshold $\tau$ into a human-review queue with a clear reason code (`missing_field`, `validation_error`, or `low_confidence`).

Out of scope for this capstone: training custom OCR neural networks, handling handwritten forms, and integrating third-party cloud document APIs.

## Milestones

Complete these steps in order and freeze your labeled evaluation documents before tuning prompts or thresholds.

1. **Synthetic corpus and gold labels.** Generate at least 12 documents with clean and noisy variants (shuffled whitespace, missing fields, and formatting drift). Save each document's ground-truth JSON under a unique document ID.
2. **Layout-aware parser and normalizer.** Convert raw input lines into ordered text blocks that keep page and row markers. Write pure normalization functions for dates and numbers so formatting differences do not create fake mismatches.
3. **Schema extractor and validators.** Extract each required field with a confidence score, then run deterministic type and rule checks. Reject or flag invalid values immediately rather than trusting model confidence alone.
4. **Abstention sweep and release gate.** Measure raw field-level precision, recall, and F1 first. Then sweep $\tau$ to chart auto-accepted coverage against selective accuracy and total human-review volume before locking one operating point.

## Formulas and worked example

Score overall extraction with strict exact-match micro counts over all required gold fields and predicted fields:

$$
P = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad R = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad F_1 = \frac{2 P R}{P + R}
$$

Here $\text{TP}$ is the number of emitted fields that exactly match the ground truth, $\text{FP}$ is the number of emitted fields that are wrong or unexpected, and $\text{FN}$ is the number of gold fields not matched (either wrong or missing).

To evaluate selective abstention over the $N_{\text{pred}}$ emitted fields at threshold $\tau$, let $A(\tau) = \{i : s_i \ge \tau\}$ be the auto-accepted set, where $s_i$ is the confidence of emitted field $i$, $\hat{y}_i$ is its predicted value, and $y_i$ is its gold value:

$$
\text{coverage}(\tau) = \frac{|A(\tau)|}{N_{\text{pred}}}, \qquad \text{acc}_{\text{sel}}(\tau) = \frac{1}{|A(\tau)|} \sum_{i \in A(\tau)} \mathbb{I}[\hat{y}_i = y_i]
$$

Here $\mathbb{I}[\hat{y}_i = y_i]$ equals 1 for an exact match and 0 otherwise. Missing required fields always go straight to human review on top of the abstained predictions.

Consider an illustrative 4-document invoice run with 3 required fields per document (`12` gold fields total). The extractor emits `11` fields and misses `D3.due_date` (`1` missing field). Three emitted fields are wrong: `D2.due_date` (confidence `0.62`), `D3.total_amount` (`0.54`), and `D4.total_amount` (`0.82`). The remaining `8` emitted fields match exactly.

- **Raw extraction metrics:** $\text{TP} = 8$, $\text{FP} = 3$, and $\text{FN} = 12 - 8 = 4$. That gives $P = 8 / 11 = 0.727$, $R = 8 / 12 = 0.667$, and $F_1 = 0.696$.
- **Threshold sweep:** Testing five thresholds on the 11 emitted fields (plus `D3.due_date`, always routed to review) produces:

| Threshold `tau` | Accepted | Coverage | Selective accuracy | Total review fields | Errors caught | Errors escaped |
|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 11 / 11 | 1.000 | 0.727 | 1 | 0 | 3 |
| 0.70 | 9 / 11 | 0.818 | 0.889 | 3 | 2 | 1 |
| 0.75 | 9 / 11 | 0.818 | 0.889 | 3 | 2 | 1 |
| 0.85 | 8 / 11 | 0.727 | 1.000 | 4 | 3 | 0 |
| 0.90 | 6 / 11 | 0.545 | 1.000 | 6 | 3 | 0 |

At `tau = 0.75`, the pipeline catches both low-confidence mistakes (`D2.due_date` and `D3.total_amount`) and raises accuracy on auto-accepted fields from `0.727` to `0.889`, sending 3 fields total to review. However, the overconfident mistake `D4.total_amount` (`0.82`) still slips through. Under a release gate requiring raw `F1 >= 0.70`, `sel_acc >= 0.85`, and `coverage >= 0.75`, the run fails (`False`) because raw `F1` (`0.696`) falls just short of `0.70`. Raising `tau` to `0.85` achieves `1.000` selective accuracy, but drops coverage to `0.727`, below the `0.75` floor.

## Evaluation rubric

| Criterion | Meets expectations | Strong submission |
|---|---|---|
| Layout and schema | Ordered text parsing plus normalized typed JSON output | Handles multi-line entries and noisy whitespace cleanly |
| Validation layer | Required-field checks and regex/type validation in code | Cross-field arithmetic checks plus reason-coded review queue |
| Eval depth | Micro P/R/F1 plus abstention sweep table | Separates missing fields from wrong values in error analysis |
| Calibration awareness | Threshold chosen on validation documents | Flags overconfident errors like `D4.total_amount` for rule-based catches |

## What to hand in

Submit a repository containing:

- The synthetic corpus, noisy variants, and frozen ground-truth JSON labels.
- The layout parser, normalizer, extractor, validator, and review-queue router.
- Evaluation script, validation unit tests, and a short threshold-sweep report.

## Common pitfalls and stretch goals

Grading only emitted fields hides recall failures like `D3.due_date`. Relying on uncalibrated confidence misses errors like `D4.total_amount` (`0.82`); a deterministic rule checking `subtotal + tax == total_amount` catches them without cutting coverage. Tuning $\tau$ on your final test set overstates selective accuracy.

Once the starter assertions pass, try one stretch goal:

- Add an arithmetic cross-field validator (`subtotal + tax == total_amount`) and re-run the abstention sweep to measure how many escaped errors disappear.
- Compare normalization errors versus true extraction errors to see how much F1 comes purely from date or currency formatting.
- Track expected review time per document alongside coverage so threshold choices tie directly to staffing cost.

## Python starter with assertions

This standard-library starter computes micro precision, recall, F1, the abstention threshold sweep, and the release gate check, reproducing every number from the sketch and worked example.

```python
# Illustrative 4-document invoice extraction run (12 gold fields total)
gold_count = 12

# Emitted fields: (doc, field, confidence, is_exact_match)
predictions = [
    ("D1", "invoice_id",   0.98, 1),
    ("D1", "due_date",     0.91, 1),
    ("D1", "total_amount", 0.95, 1),
    ("D2", "invoice_id",   0.94, 1),
    ("D2", "due_date",     0.62, 0),  # wrong date, low confidence
    ("D2", "total_amount", 0.86, 1),
    ("D3", "invoice_id",   0.90, 1),
    ("D3", "total_amount", 0.54, 0),  # wrong amount, low confidence
    ("D4", "invoice_id",   0.96, 1),
    ("D4", "due_date",     0.88, 1),
    ("D4", "total_amount", 0.82, 0),  # overconfident wrong amount
]
missing_fields = [("D3", "due_date")]

tp = sum(ok for _, _, _, ok in predictions)
fp = sum(1 - ok for _, _, _, ok in predictions)
fn = gold_count - tp

precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)

print(f"gold={gold_count}, emitted={len(predictions)}, missing={len(missing_fields)}")
print(f"TP={tp}, FP={fp}, FN={fn}")
print(f"precision={precision:.3f}, recall={recall:.3f}, F1={f1:.3f}")

def selective_metrics(preds, total_gold, tau):
    accepted = [p for p in preds if p[2] >= tau]
    abstained = [p for p in preds if p[2] < tau]
    n_pred = len(preds)
    coverage = len(accepted) / n_pred
    sel_acc = sum(p[3] for p in accepted) / len(accepted) if accepted else 1.0
    review_fields = len(abstained) + (total_gold - n_pred)
    caught_errors = sum(1 - p[3] for p in abstained)
    escaped_errors = sum(1 - p[3] for p in accepted)
    return {
        "tau": tau,
        "accepted": len(accepted),
        "coverage": coverage,
        "sel_acc": sel_acc,
        "review_fields": review_fields,
        "caught_errors": caught_errors,
        "escaped_errors": escaped_errors,
    }

for tau in [0.50, 0.70, 0.75, 0.85, 0.90]:
    m = selective_metrics(predictions, gold_count, tau)
    print(
        f"tau={m['tau']:.2f} | accepted={m['accepted']:2d}/11 ({m['coverage']:.3f}) | "
        f"sel_acc={m['sel_acc']:.3f} | review_total={m['review_fields']} | "
        f"caught_err={m['caught_errors']} | escaped_err={m['escaped_errors']}"
    )

m75 = selective_metrics(predictions, gold_count, 0.75)
gate_75 = (f1 >= 0.70) and (m75["sel_acc"] >= 0.85) and (m75["coverage"] >= 0.75)
print(f"Release gate at tau=0.75: {gate_75}")

assert tp == 8 and fp == 3 and fn == 4
assert round(precision, 3) == 0.727
assert round(recall, 3) == 0.667
assert round(f1, 3) == 0.696
assert round(m75["coverage"], 3) == 0.818
assert round(m75["sel_acc"], 3) == 0.889
assert m75["caught_errors"] == 2
assert m75["escaped_errors"] == 1
assert gate_75 is False
print("All assertions passed.")
```

## Where this shows up in LLMs

Production document processing in finance, healthcare, and legal operations pairs layout-aware parsing and structured-output language models with deterministic validators and human-in-the-loop queues. Tracking field-level F1 alongside selective accuracy and review volume turns raw extraction into a measurable workflow instead of guesswork.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, raising the confidence threshold tau from 0.75 to 0.85 achieves what trade-off?",
      "options": [
        "Higher coverage and lower selective accuracy",
        "Selective accuracy rises from 0.889 to 1.000 while coverage drops from 0.818 to 0.727",
        "Raw recall increases from 0.667 to 1.000",
        "Total fields sent to review drops from 3 to 1"
      ],
      "answer": 1,
      "explain": "At tau = 0.85, the overconfident error D4.total_amount (0.82) is routed to review, so all 8 remaining accepted fields are correct. The cost is lower coverage (8/11 = 0.727) and one extra field in the review queue."
    },
    {
      "q": "In strict exact-match scoring with 12 gold fields, 8 exact matches, and 3 wrong emitted fields, why is FN equal to 4 instead of 1?",
      "options": [
        "Because recall always equals 1 minus precision",
        "Because every emitted field is counted twice",
        "Because FN counts every gold field that was not matched, including both the 3 wrong values and the 1 missing field",
        "Because confidence scores below 0.75 are removed from gold"
      ],
      "answer": 2,
      "explain": "With 12 gold fields and 8 exact matches (TP = 8), 4 gold fields went unmatched: the 3 fields where a wrong value was emitted plus the 1 missing field (D3.due_date)."
    },
    {
      "q": "Which addition is most effective at catching an overconfident wrong total like D4.total_amount (confidence 0.82) without sacrificing coverage on other documents?",
      "options": [
        "A deterministic cross-field rule checking that line items and tax sum to total_amount",
        "Setting tau to 0.99 for every field",
        "Dropping the review queue to save time",
        "Removing normalization so raw strings are compared"
      ],
      "answer": 0,
      "explain": "Deterministic arithmetic rules catch impossible totals regardless of model confidence, avoiding the sharp drop in auto-processed coverage caused by raising tau globally."
    },
    {
      "q": "Why should missing required fields be sent directly to human review regardless of the confidence threshold tau?",
      "options": [
        "Because missing fields have a confidence score of 1.0",
        "Because raising tau makes missing fields disappear automatically",
        "Because validators only run on exact matches",
        "Because no value was emitted to threshold, so silent omission would hide recall errors"
      ],
      "answer": 3,
      "explain": "Thresholding confidence only filters emitted predictions. A missing required field like D3.due_date must bypass the threshold and trigger a missing_field review event."
    }
  ]
}
```
