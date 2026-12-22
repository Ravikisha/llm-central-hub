---
title: "Structured output validation walkthrough"
summary: "Trace LLM outputs through parse, schema and business-rule gates to separate retryable formatting errors from mistakes needing human review."
---

A single schema check catches missing fields and wrong types, yet still lets broken records enter your database. An extracted invoice can be valid JSON with every key present and the right numeric types, while its line items fail to add up to the subtotal. A real validation pipeline runs three gates in sequence and routes each failure according to what actually went wrong.

Follow the flow below from the model response on the left. Each gate filters a different class of mistake, and the exit route depends on whether a retry can safely fix the problem.

```mermaid
flowchart LR
    Raw["Raw model text"] --> G1["Gate 1: strip fences and parse JSON"]
    G1 -->|invalid JSON| R["Retry with exact error"]
    G1 -->|parsed object| G2["Gate 2: schema, types and enums"]
    G2 -->|shape error| R
    G2 -->|valid shape| G3["Gate 3: cross-field business rules"]
    G3 -->|math mismatch| E["Escalate to human review"]
    G3 -->|all rules pass| OK["Accept record"]
    R -->|attempts left| Raw
```

## Three validation gates

Think of validation as a funnel where each check assumes the previous check passed. Splitting the checks keeps error messages short and lets you measure where the model actually slips.

**Gate 1: parse.** Models sometimes wrap valid JSON inside Markdown code fences even when asked not to. Stripping a leading and trailing fence before calling `json.loads` rescues harmless formatting noise, while still logging that it happened so you can track prompt drift. Truncated output or missing commas fail here and stop immediately.

**Gate 2: schema.** Once you have a top-level dictionary, check the exact key set so both missing fields and unexpected extra keys are rejected. Confirm value types, allowed enums, identifier patterns, and every nested item in lists. In Python, `bool` is a subclass of `int`, so explicitly reject `True` and `False` wherever a number is expected.

**Gate 3: business rules.** Schema checks inspect each field on its own, which cannot verify relationships across fields. Cross-field invariants catch extraction and arithmetic errors: the line items must sum to the subtotal, subtotal plus tax must match the total, and tax should stay within a sane cap for the region.

## Routing failures instead of retrying blindly

Not every failure deserves an automatic retry. Parse errors and schema errors are formatting mistakes where the right answer usually exists in the model's context. Sending back the exact error message, such as `unexpected ['notes']` or `total must be a non-negative number`, fixes most of them in one retry.

Business-rule failures are different. When line items sum to 95.0 but the subtotal says 100.0, asking the model to "make the numbers match" creates a subtle hazard: the model may invent a discount or quietly change a line item just to pass the check. Routing cross-field contradictions to human review (or flagging the source document for inspection) protects downstream billing from silent fabrication.

## The worked example

Take an illustrative batch of eight invoice extraction outputs (`M1` through `M8`). Each record requires seven exact keys (`invoice_id`, `currency`, `status`, `subtotal`, `tax`, `total`, `items`), valid currency and status enums, an identifier matching `INV-` followed by four digits, non-empty line items with positive amounts, matching sums within 0.01, and tax at most 30% of the subtotal.

| ID | Issue in raw model output | First failing gate | Route |
|---|---|---|---|
| M1 | None | Pass | Accept |
| M2 | Wrapped in Markdown code fences, valid inside | Pass (fence stripped) | Accept |
| M3 | Truncated JSON object | Parse | Retry repair |
| M4 | `total` returned as string `"66.00"` | Schema | Retry repair |
| M5 | Invalid status `"open"` and extra key `"notes"` | Schema | Retry repair |
| M6 | Line items sum to 95.0, subtotal is 100.0 | Business rule | Escalate review |
| M7 | Subtotal 200.0 + tax 20.0 = 220.0, total is 250.0 | Business rule | Escalate review |
| M8 | None | Pass | Accept |

Across the eight outputs, the funnel narrows step by step:

- After Gate 1 (parse): 7 of 8 remain (87.5%), with 1 fence stripped.
- After Gate 2 (schema): 5 of 8 remain (62.5%).
- After Gate 3 (business rules): 3 of 8 remain (37.5%).

Final routing sends 3 records (37.5%) straight to acceptance, 3 (37.5%) to targeted retry repair, and 2 (25.0%) to human review. Look at the gap between a schema-only check and the full pipeline: a schema-only validator accepts 5 records, letting `M6` and `M7` through. That means 2 of 5 accepted records (40.0%) carry broken arithmetic into billing without raising an error.

Notice one more detail in `M5`. It actually has two schema bugs (an invalid status and an unexpected key), yet our early-return validator reports only the first check that trips (`unexpected ['notes']`). Returning all schema errors together saves a second retry turn when you build a production loop.

## Code

This script runs the three gates over all eight illustrative outputs and prints every route and funnel statistic above.

```python
import json
import re

REQUIRED_KEYS = {"invoice_id", "currency", "status", "subtotal", "tax", "total", "items"}
VALID_CURRENCIES = {"USD", "EUR", "GBP"}
VALID_STATUSES = {"paid", "pending", "overdue"}
ID_PATTERN = re.compile(r"^INV-\d{4}$")

RAW_OUTPUTS = [
    (
        "M1",
        '{"invoice_id": "INV-1001", "currency": "USD", "status": "paid", '
        '"subtotal": 120.0, "tax": 9.6, "total": 129.6, '
        '"items": [{"name": "Hosting", "amount": 100.0}, {"name": "Storage", "amount": 20.0}]}',
    ),
    (
        "M2",
        '```json\n'
        '{"invoice_id": "INV-1002", "currency": "EUR", "status": "pending", '
        '"subtotal": 80.0, "tax": 16.0, "total": 96.0, '
        '"items": [{"name": "API plan", "amount": 80.0}]}\n'
        '```',
    ),
    (
        "M3",
        '{"invoice_id": "INV-1003", "currency": "GBP", "status": "paid", "subtotal": 50.0',
    ),
    (
        "M4",
        '{"invoice_id": "INV-1004", "currency": "USD", "status": "paid", '
        '"subtotal": 60.0, "tax": 6.0, "total": "66.00", '
        '"items": [{"name": "Support", "amount": 60.0}]}',
    ),
    (
        "M5",
        '{"invoice_id": "INV-1005", "currency": "USD", "status": "open", "notes": "rush", '
        '"subtotal": 40.0, "tax": 4.0, "total": 44.0, '
        '"items": [{"name": "Seats", "amount": 40.0}]}',
    ),
    (
        "M6",
        '{"invoice_id": "INV-1006", "currency": "USD", "status": "overdue", '
        '"subtotal": 100.0, "tax": 10.0, "total": 110.0, '
        '"items": [{"name": "License", "amount": 60.0}, {"name": "Addon", "amount": 35.0}]}',
    ),
    (
        "M7",
        '{"invoice_id": "INV-1007", "currency": "EUR", "status": "pending", '
        '"subtotal": 200.0, "tax": 20.0, "total": 250.0, '
        '"items": [{"name": "Consulting", "amount": 200.0}]}',
    ),
    (
        "M8",
        '{"invoice_id": "INV-1008", "currency": "USD", "status": "paid", '
        '"subtotal": 100.0, "tax": 8.0, "total": 108.0, '
        '"items": [{"name": "Compute", "amount": 75.0}, {"name": "Backup", "amount": 25.0}]}',
    ),
]


def is_number(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def strip_fences(text):
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        return "\n".join(lines[1:-1]).strip(), True
    return stripped, False


def validate_record(raw_text):
    cleaned, had_fence = strip_fences(raw_text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as err:
        return "parse_fail", "retry_repair", f"invalid JSON: {err.msg}", had_fence
    if not isinstance(data, dict):
        return "parse_fail", "retry_repair", "top level must be an object", had_fence

    keys = set(data.keys())
    missing = sorted(REQUIRED_KEYS - keys)
    extra = sorted(keys - REQUIRED_KEYS)
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing {missing}")
        if extra:
            parts.append(f"unexpected {extra}")
        return "schema_fail", "retry_repair", "; ".join(parts), had_fence
    if not isinstance(data["invoice_id"], str) or not ID_PATTERN.match(data["invoice_id"]):
        return "schema_fail", "retry_repair", "invoice_id must match INV-0000", had_fence
    if data["currency"] not in VALID_CURRENCIES:
        return "schema_fail", "retry_repair", "invalid currency", had_fence
    if data["status"] not in VALID_STATUSES:
        return "schema_fail", "retry_repair", "invalid status", had_fence
    for field in ("subtotal", "tax", "total"):
        if not is_number(data[field]) or data[field] < 0:
            return "schema_fail", "retry_repair", f"{field} must be a non-negative number", had_fence
    items = data["items"]
    if not isinstance(items, list) or len(items) == 0:
        return "schema_fail", "retry_repair", "items must be a non-empty list", had_fence
    for item in items:
        if (
            not isinstance(item, dict)
            or set(item.keys()) != {"name", "amount"}
            or not isinstance(item["name"], str)
            or not item["name"].strip()
            or not is_number(item["amount"])
            or item["amount"] <= 0
        ):
            return "schema_fail", "retry_repair", "invalid item entry", had_fence

    item_sum = sum(item["amount"] for item in items)
    if abs(item_sum - data["subtotal"]) > 0.01:
        return (
            "rule_fail",
            "escalate_review",
            f"items sum {round(item_sum, 2)} != subtotal {data['subtotal']}",
            had_fence,
        )
    if abs((data["subtotal"] + data["tax"]) - data["total"]) > 0.01:
        return (
            "rule_fail",
            "escalate_review",
            f"subtotal + tax {round(data['subtotal'] + data['tax'], 2)} != total {data['total']}",
            had_fence,
        )
    if data["tax"] > 0.30 * data["subtotal"]:
        return "rule_fail", "escalate_review", "tax exceeds 30% cap", had_fence

    return "pass", "accept", "ok", had_fence


counts = {"parse_fail": 0, "schema_fail": 0, "rule_fail": 0, "pass": 0}
routes = {"accept": 0, "retry_repair": 0, "escalate_review": 0}
fences_stripped = 0

for msg_id, raw in RAW_OUTPUTS:
    stage, route, detail, had_fence = validate_record(raw)
    counts[stage] += 1
    routes[route] += 1
    if had_fence:
        fences_stripped += 1
    fence_note = " (fence stripped)" if had_fence else ""
    print(f"{msg_id}: {stage} -> {route} | {detail}{fence_note}")

total = len(RAW_OUTPUTS)
passed_parse = total - counts["parse_fail"]
passed_schema = passed_parse - counts["schema_fail"]
passed_rules = counts["pass"]
print("---")
print(f"total: {total}, fences_stripped: {fences_stripped}")
print(f"after parse: {passed_parse}/{total} ({round(passed_parse / total * 100, 1)}%)")
print(f"after schema: {passed_schema}/{total} ({round(passed_schema / total * 100, 1)}%)")
print(f"after rules: {passed_rules}/{total} ({round(passed_rules / total * 100, 1)}%)")
print(
    f"routes -> accept: {routes['accept']} ({round(routes['accept'] / total * 100, 1)}%), "
    f"retry_repair: {routes['retry_repair']} ({round(routes['retry_repair'] / total * 100, 1)}%), "
    f"escalate_review: {routes['escalate_review']} ({round(routes['escalate_review'] / total * 100, 1)}%)"
)
print(
    f"schema-only silent error rate: {counts['rule_fail']}/{passed_schema} "
    f"({round(counts['rule_fail'] / passed_schema * 100, 1)}%)"
)
```

## Where this shows up in LLMs

Constrained decoding and tool-calling APIs enforce JSON syntax and key schemas during generation, which drives Gate 1 and Gate 2 failures down sharply. They still cannot verify cross-field arithmetic, policy caps, or external ID lookups. Production extraction workflows keep Gate 3 in application code and log failure counts per gate so prompt or model regressions surface quickly.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, what share of records accepted by a schema-only validator still contain broken arithmetic?",
      "options": [
        "12.5% (1 of 8)",
        "25.0% (2 of 8)",
        "40.0% (2 of 5)",
        "0.0% (0 of 5)"
      ],
      "answer": 2,
      "explain": "Five records pass parse and schema checks, and two of those five (M6 and M7) fail the arithmetic rules, giving a 40.0% silent error rate among accepted records."
    },
    {
      "q": "Why does Gate 3 route math mismatches to human review instead of retrying automatically?",
      "options": [
        "Asking the model to make totals balance can cause it to alter or invent numbers just to satisfy the rule",
        "Python cannot build a retry prompt for arithmetic errors",
        "Schema validators cannot run twice on the same request",
        "Retries only work when the original output contains Markdown fences"
      ],
      "answer": 0,
      "explain": "Formatting errors usually have a clear fix from the source text, whereas conflicting totals signal an extraction or reading error that a blind retry may paper over with invented figures."
    },
    {
      "q": "Why should a Python number check explicitly reject bool values?",
      "options": [
        "JSON turns all numbers into booleans during parsing",
        "Booleans crash json.loads when nested inside lists",
        "Floating-point comparisons fail on negative integers",
        "In Python, bool is a subclass of int, so True passes isinstance(val, (int, float))"
      ],
      "answer": 3,
      "explain": "Without excluding bool, a model returning true for a subtotal or tax amount would silently slip past an isinstance check against (int, float)."
    },
    {
      "q": "If a model uses schema-constrained decoding, which validation gate still must live in application code?",
      "options": [
        "Gate 1 only, because constrained decoding ignores closing braces",
        "Gate 3, because grammar constraints cannot verify cross-field business rules",
        "None of them, because constrained decoding guarantees factual accuracy",
        "Gate 2 only, because constrained decoding checks totals but not types"
      ],
      "answer": 1,
      "explain": "Constrained decoding enforces syntax and field shapes, but it cannot compare summed line items against a subtotal or enforce external policy rules."
    }
  ]
}
```
