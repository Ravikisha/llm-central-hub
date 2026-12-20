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

## The token budget

Every call pays for the whole prompt, so the size of the prompt is the first number to know. A tokenizer splits text into tokens, which are often a whole word or part of one. The exact count depends on the model's tokenizer. The counts here use a rough rule of about four characters per token. They are illustrative, not the output of a real tokenizer, but the arithmetic is the same one you would do by hand.

The prompt for the product-tagging task has five sections: the instructions, a catalogue extract, two examples and the new product. Counting each one gives:

| Section | Tokens |
|---|---|
| Instructions | 35 |
| Catalogue context | 35 |
| Example 1 | 34 |
| Example 2 | 34 |
| New product | 18 |
| Total | 156 |

The total is the sum of the five sections:

$$T_{\text{prompt}} = \sum_{i=1}^{n} t_i$$

Here $T_{\text{prompt}}$ is the total prompt tokens, $t_i$ is the token count of section $i$, and $n$ is the number of sections, five in this case.

Retries cost more, because each retry resends the prompt plus every earlier bad output and its error message. Attempt 1 sends 156 tokens. Attempt 2 sends 191, because the first bad output and its error add 35 tokens. Attempt 3 sends 223, because the second pair adds 32 more. Across the three attempts the application sends 570 tokens for one product, against 156 for a clean first call. In general:

$$T_k = T_{\text{prompt}} + \sum_{j=1}^{k-1} (o_j + e_j)$$

Here $T_k$ is the input token count of attempt $k$, $o_j$ is the token count of the bad output from attempt $j$, and $e_j$ is the token count of the error message sent after it. The sum is empty for attempt 1. The budget you set for retries should come from this growth, not from the first call alone.

```python
import math

# Illustrative: about 4 characters per token. Not the output of a real tokenizer.
def tokens(text):
    return math.ceil(len(text) / 4)

SECTIONS = [
    ("instructions", "Return only a JSON object with the keys name, price_usd and in_stock. "
                     "price_usd is a number. in_stock is true or false. Add no other text."),
    ("context", "Catalogue extract: Steel kettle, 1.2 litre, stainless steel. List price 24.50 US dollars. "
                "Ships from the London warehouse. 14 units on hand."),
    ("example 1", 'Input: Glass teapot, 0.8 litre, list price 18 dollars, 3 in stock. '
                  'Output: {"name": "Glass teapot", "price_usd": 18, "in_stock": true}'),
    ("example 2", 'Input: Cast iron pan, 28 cm, list price 39.90 dollars, sold out. '
                  'Output: {"name": "Cast iron pan", "price_usd": 39.9, "in_stock": false}'),
    ("new product", "Input: Bamboo spoon set, list price 9.75 dollars, 40 in stock. Output:"),
]

total = 0
for name, text in SECTIONS:
    t = tokens(text)
    total += t
    print(f"{name}: {t} tokens")
print(f"prompt total: {total} tokens")

# Retry cost: each retry resends the prompt plus every earlier output and error.
history = [
    ('{"name": "Bamboo spoon set", "price_usd": "9.75", "in_stock": true}',
     "price_usd must be a number, not a string. Return the full object again."),
    ('{"name": "Bamboo spoon set", "price_usd": 9.75}',
     "in_stock is required and must be true or false. Return the full object again."),
]
total_sent = 0
extra = 0
for attempt in range(1, 4):
    sent_now = total + extra
    total_sent += sent_now
    print(f"attempt {attempt} input: {sent_now} tokens")
    if attempt <= len(history):
        out, err = history[attempt - 1]
        extra += tokens(out) + tokens(err)
print(f"three attempts sent in total: {total_sent} tokens")
print(f"each retry adds: {tokens(history[0][0]) + tokens(history[0][1])} and {tokens(history[1][0]) + tokens(history[1][1])} tokens")
```

The output lists each section, then the three attempts (156, 191 and 223 tokens), the total of 570 and the two retry increments of 35 and 32 tokens.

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
      "q": "Attempt 2 of the budget example sends 191 tokens, not 156. What causes the extra 35?",
      "options": [
        "The model writes longer outputs when it is asked to retry",
        "The tokenizer changes its count after a failed check",
        "Few-shot examples are removed from the prompt on a retry",
        "The first bad output and its error message are sent again with the prompt"
      ],
      "answer": 3,
      "explain": "A retry resends the prompt plus the earlier output and error, so the input grows by those tokens. The tempting wrong answer is that the model writes more, but the extra tokens are input, not output."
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
