---
title: "Function calling and tool schemas"
summary: "A tool is a name, a description and a schema for its arguments, and the harness checks every call against that schema before running it."
---

An agent is only as useful as the things it can do. A model cannot look up a weather report or send an email by itself, so the developer offers it a set of tools. The model has to say which tool it wants and with what inputs, in a form that code can read without guessing. Function calling is the name for that handshake. Getting it right matters, because a call that is malformed or half-understood can break the whole loop.

## The picture

Follow one call from the model to the tool and back. The validator sits between the proposal and the function, and its job is to reject a bad call before anything runs.

```mermaid
sequenceDiagram
    participant M as Model
    participant H as Harness
    participant V as Validator
    participant T as Tool function
    M->>H: call get_weather with arguments
    H->>V: check arguments against schema
    alt arguments match schema
        V-->>H: no errors
        H->>T: run with checked arguments
        T-->>H: result
        H-->>M: observation with result
    else arguments do not match
        V-->>H: list of errors
        H-->>M: observation with error message
    end
```

The model never runs the function. It writes a structured request. The harness is the only part that touches real code, and it returns either a result or an error, both as observations the model reads on its next turn.

## The idea

A tool has three parts:

- **A name**, such as `get_weather`. The model uses it to pick the tool.
- **A description**, a sentence or two in plain language saying what the tool does and when to use it.
- **A schema**, a machine-readable description of the arguments. It says which arguments exist, which are required, what type each one has, and which values are allowed.

The schema is written in JSON Schema style. The code below shows one for a weather tool:

```json
{
  "name": "get_weather",
  "description": "Get the current temperature for a city.",
  "parameters": {
    "type": "object",
    "properties": {
      "city": {"type": "string"},
      "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
    },
    "required": ["city", "unit"]
  }
}
```

Read it as a contract. `city` must be a string. `unit` must be a string, and only the two listed values are allowed. Both are required. Anything else is an error.

The harness checks each call in four steps: it confirms the arguments form an object, that every required argument is present, that every given argument is known, and that each value has the right type and an allowed value. Only a call that passes all four reaches the function.

Write the checks as a function $E(c)$ that returns the list of errors for a call $c$. The call is valid when that list is empty:

$$
\text{valid}(c) \iff E(c) = \varnothing
$$

Here $E(c)$ is the list of error strings, $\varnothing$ is the empty list, and $\iff$ means "if and only if". Only when $\text{valid}(c)$ holds does the harness call the function.

The description matters as much as the schema. The model chooses between tools by reading their descriptions. A vague description such as "does weather stuff" makes it pick the wrong tool or invent arguments, while "Get the current temperature for a city" tells it exactly when to use the tool.

## The worked example

Take the `get_weather(city, unit)` schema above. Three calls arrive from the model.

**A valid call.** The model proposes `{"city": "Lyon", "unit": "celsius"}`. Both required arguments are present, `city` is a string, and `"celsius"` is in the allowed list. The validator returns no errors, and the function returns `{"city": "Lyon", "temp": 14.0, "unit": "celsius"}`.

**An invalid call, wrong type.** The model proposes `{"city": 75, "unit": "celsius"}`. The number 75 is not a string, so the validator returns this error:

```text
error: city: expected string, got int
```

The function never runs. The harness sends that error back as the observation, and a well-behaved model fixes the argument on its next turn.

**A second invalid call, bad value.** The model proposes `{"city": "Lyon", "unit": "kelvin"}`. The type is right, but `"kelvin"` is not in the allowed list, so the validator reports `unit: must be one of ['celsius', 'fahrenheit'], got 'kelvin'`. Schemas catch values as well as types, and an enum is a cheap way to stop a model from inventing options.

In all three cases the answer is the same kind of thing: either a result or a readable error, never a crash and never a silent guess. The harness does not try to repair the call, because a silent repair can hide a real mistake from the model and from the developer.

## Try it in Python

The validator below uses only the standard library. It checks required arguments, unknown arguments, types and enum values, and it runs the four calls from the example.

```python
# Validate tool calls against a small hand-written schema. No libraries.
import json

WEATHER_TOOL = {
    "name": "get_weather",
    "description": "Get the current temperature for a city.",
    "parameters": {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        },
        "required": ["city", "unit"],
    },
}

PY_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool}

def validate(args, schema):
    """Return a list of error strings. An empty list means the call is valid."""
    errors = []
    if not isinstance(args, dict):
        return ["arguments: expected object"]
    props = schema["properties"]
    for name in schema.get("required", []):
        if name not in args:
            errors.append(f"{name}: required argument is missing")
    for name, value in args.items():
        if name not in props:
            errors.append(f"{name}: unknown argument")
            continue
        spec = props[name]
        expected = PY_TYPES[spec["type"]]
        # bool is a subclass of int in Python, so reject it for numbers.
        if isinstance(value, bool) and spec["type"] != "boolean":
            errors.append(f"{name}: expected {spec['type']}, got boolean")
        elif not isinstance(value, expected):
            errors.append(f"{name}: expected {spec['type']}, got {type(value).__name__}")
        elif "enum" in spec and value not in spec["enum"]:
            errors.append(f"{name}: must be one of {spec['enum']}, got {value!r}")
    return errors

def get_weather(city, unit):
    fake = {"Lyon": 14.0}
    temp = fake.get(city, 20.0)
    if unit == "fahrenheit":
        temp = temp * 9 / 5 + 32
    return {"city": city, "temp": round(temp, 1), "unit": unit}

def handle_call(raw):
    call = json.loads(raw)
    errors = validate(call["arguments"], WEATHER_TOOL["parameters"])
    if errors:
        return "error: " + "; ".join(errors)
    return json.dumps(get_weather(**call["arguments"]))

valid = '{"name": "get_weather", "arguments": {"city": "Lyon", "unit": "celsius"}}'
invalid = '{"name": "get_weather", "arguments": {"city": 75, "unit": "celsius"}}'
bad_enum = '{"name": "get_weather", "arguments": {"city": "Lyon", "unit": "kelvin"}}'
missing = '{"name": "get_weather", "arguments": {"city": "Lyon"}}'

for label, raw in [("valid", valid), ("wrong type", invalid),
                   ("bad enum", bad_enum), ("missing", missing)]:
    print(label + ":", handle_call(raw))

print("schema check on valid args:", validate({"city": "Lyon", "unit": "celsius"}, WEATHER_TOOL["parameters"]))
print("error list for wrong type:", validate({"city": 75, "unit": "celsius"}, WEATHER_TOOL["parameters"]))
```

Expected output:

```text
valid: {"city": "Lyon", "temp": 14.0, "unit": "celsius"}
wrong type: error: city: expected string, got int
bad enum: error: unit: must be one of ['celsius', 'fahrenheit'], got 'kelvin'
missing: error: unit: required argument is missing
schema check on valid args: []
error list for wrong type: ['city: expected string, got int']
```

The `missing` case shows that the harness reports every problem it finds, not only the first. A model that receives all the errors at once can fix them in one retry.

## Why the description is part of the interface

The schema tells the harness what is legal. The description tells the model what is useful. Good descriptions name the purpose, the units, and the cases where the tool should not be used. If `unit` had no description, the model might pass `"C"` and get a type-valid but enum-invalid call. Writing the allowed values in both places makes that mistake less likely.

## Where this shows up in LLMs

Modern chat APIs accept a list of tool definitions in this form, and the model returns structured tool calls that the application parses. Many providers also support strict schema modes, where the model's output is constrained to match the schema. Even then, the harness should still validate, because the tool function may have rules that a schema cannot express, such as a city that does not exist.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A model proposes get_weather with unit set to \"kelvin\". What happens next?",
      "options": [
        "The function runs and converts the result to kelvin",
        "The model is retrained on the failed call",
        "The harness returns an error observation and the function does not run",
        "The harness silently changes the unit to celsius"
      ],
      "answer": 2,
      "explain": "The enum in the schema rejects \"kelvin\", so the call fails validation before the function runs. Silent repair is avoided because it can hide the mistake from the model."
    },
    {
      "q": "Why does the validator in the worked example check types before enum values?",
      "options": [
        "Enum values are not allowed to be strings",
        "A value of the wrong type cannot be compared sensibly with the allowed list, so the check stops at the type error",
        "Python does not allow membership tests on dictionaries",
        "The schema has no required arguments"
      ],
      "answer": 1,
      "explain": "The code uses if, elif, so a type error is reported first and the enum test is skipped for that argument. Comparing a number to a string list would not tell the model anything useful."
    },
    {
      "q": "The model keeps passing the wrong argument names to a tool. Which change is most likely to help?",
      "options": [
        "Remove the required list so the validator is more lenient",
        "Make the tool description name each argument and say what it means",
        "Increase the step budget of the agent loop",
        "Rename the tool to a random string"
      ],
      "answer": 3,
      "explain": "The model chooses arguments from the schema and the description. Clearer descriptions reduce guessing. Loosening validation hides errors, and a bigger budget only gives the model more failed tries."
    },
    {
      "q": "The validator reports 'city: expected string, got int' for city set to 75. What is the correct reading of this error?",
      "options": [
        "The city 75 does not exist in the toy table",
        "The argument city is present but its value has the wrong type, so the function was never called",
        "The model should try again with a larger number",
        "The unit argument is missing"
      ],
      "answer": 0,
      "explain": "This is a type error. The validator checks shape, not whether a place exists. The function never runs, and the unit argument is not mentioned in the error at all."
    }
  ]
}
```
