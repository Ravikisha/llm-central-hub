---
title: "Prompting and structured output"
summary: "A prompt is the instruction set a model reads on each call. Clear instructions, examples and a fixed output shape, checked by code, turn free text into data an application can trust."
---

A chat model answers in free text. A product usually needs a value it can store, sort or display: a price, a list of tags, a yes or no. Prompting is how you ask for that shape. Validation is how you confirm the model actually gave it to you.

Follow the flow below. The prompt goes in, and a loop around the model runs until the output passes the check or the attempts run out.

```mermaid
flowchart LR
    P["Prompt: instructions, context, examples"] --> M["Model"]
    M --> J["Parse as JSON"]
    J -->|valid JSON| C["Check required keys and types"]
    J -->|not JSON| R["Build retry message with the error"]
    C -->|all keys present| OK["Accept output"]
    C -->|missing or wrong type| R
    R -->|attempts left| M
    R -->|no attempts left| F["Fall back or report failure"]
```

## Three parts of a prompt

A prompt usually holds three kinds of text:

- **Instructions** say what to do and what to leave out. "Return only a JSON object" is an instruction.
- **Context** is the facts the model needs for this one call. Retrieval, from the previous lesson, fills this part.
- **Examples** show the pattern by example. A few worked input and output pairs in the prompt are called **few-shot** examples. The model adapts to the pattern without any change to its weights. This is called in-context learning.

Examples are often the strongest part. Two good examples usually say more than a paragraph of rules.

## Structured output

A structured output is a value with a fixed shape, most often a JSON object. To get one, name every key, state its type, and show one example of the exact shape. Some APIs can also constrain output to a schema. The principle does not change: the model is a text generator, so the application must still check what came back.

Typical failures are a missing key, a number written as a string, extra prose before the brace, or a key spelled differently from the schema. None of these is rare enough to ignore.

## Validation and retries

Validation runs three checks in order: the text parses as JSON, the top level is an object, and each required key is present with the right type. When a check fails, the application sends the model its previous output and the exact error, then asks again. Limit the attempts. Three is a common cap, because each retry costs time and tokens.

Validation checks the shape of the answer, not whether the answer is true. A correctly shaped wrong price passes. That gap is the job of evaluation, covered in the next lesson.

## The worked example

Take a product-tagging task. The required keys are `name` (a string), `price_usd` (a number) and `in_stock` (a boolean). The prompt contains two example products.

| Attempt | What came back | Problem | Action |
|---|---|---|---|
| 1 | `"price_usd": "24.50"` | The price is the string `"24.50"`, not a number | Retry with the error |
| 2 | `{"name": "Steel kettle", "price_usd": 24.5}` | The key `in_stock` is missing | Retry with the error |
| 3 | `{"name": "Steel kettle", "price_usd": 24.5, "in_stock": true}` | None | Accept |

Three attempts were used, and the third passed. The retry message for attempt 2 was short: "in_stock is required and must be true or false. Return the full object again." Short, specific error messages fix far more outputs than long instructions.

## Code

This block checks outputs the way the loop above does. It does not call a model. It runs the three attempts from the table.

```python
import json

REQUIRED = {"name": str, "price_usd": (int, float), "in_stock": bool}

def check(text):
    """Return (ok, problem) for a model output that should be a JSON object."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as err:
        return False, f"not valid JSON: {err.msg}"
    if not isinstance(data, dict):
        return False, "top level must be a JSON object"
    for key, kind in REQUIRED.items():
        if key not in data:
            return False, f"missing key: {key}"
        value = data[key]
        # bool is a subclass of int in Python, so reject True/False as numbers
        if isinstance(value, bool) and kind is not bool:
            return False, f"wrong type for {key}"
        if not isinstance(value, kind):
            return False, f"wrong type for {key}"
    return True, "ok"

outputs = [
    '{"name": "Steel kettle", "price_usd": "24.50", "in_stock": true}',
    '{"name": "Steel kettle", "price_usd": 24.5}',
    '{"name": "Steel kettle", "price_usd": 24.5, "in_stock": true}',
]

for attempt, text in enumerate(outputs, start=1):
    ok, problem = check(text)
    print(f"attempt {attempt}: {problem}")
    if ok:
        break
```

The output is three lines: a wrong type, a missing key, then `ok`.

## Where this shows up in LLMs

Modern model APIs offer JSON modes and schema-constrained output, and tool calling is built on the same idea: the model writes arguments that must match a declared schema. Few-shot examples are the default way to teach classification and extraction without training a new model. In every case, the application keeps a validator, because the model's output is text until the code proves otherwise.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does the application check the model's JSON in code instead of trusting it?",
      "options": [
        "Models cannot write JSON at all",
        "Python runs faster than the model, so it should do the work",
        "Output can have missing keys or wrong types, and only a check confirms the shape",
        "JSON cannot store numbers"
      ],
      "answer": 2,
      "explain": "The model writes text that usually has the right shape, but not always. The check is the only guarantee the application has."
    },
    {
      "q": "In the worked example, why does attempt 2 fail?",
      "options": [
        "The price is a string",
        "The JSON is not valid",
        "The name is too long",
        "The key in_stock is missing"
      ],
      "answer": 3,
      "explain": "The price 24.5 is a valid number. Only in_stock is absent, so the check reports a missing key."
    },
    {
      "q": "What do few-shot examples do inside a prompt?",
      "options": [
        "They show the pattern, and the model adapts to it on this call without any change to its weights",
        "They permanently update the model's weights for later sessions",
        "They replace the need for validation",
        "They only help with numeric outputs"
      ],
      "answer": 0,
      "explain": "Examples change the input the model conditions on. Nothing is trained. The model's weights stay the same."
    },
    {
      "q": "Attempt 3 passes the check and the price is 24.5. Does that prove the kettle costs 24.5 dollars?",
      "options": [
        "Yes, a passing check proves the value is true",
        "No, the check confirms shape and types, not whether the content is correct",
        "Yes, because the retry message was specific",
        "No, because the output used the examples"
      ],
      "answer": 1,
      "explain": "A validator checks structure. Whether 24.5 is the real price needs a separate test against known answers, which is the subject of the next lesson."
    }
  ]
}
```
