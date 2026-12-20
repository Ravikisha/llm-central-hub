---
title: "Project: a minimal agent harness"
summary: "Build the loop around a model in plain Python: validated tools, a step budget, an observation log and a permission gate."
---

An agent is a model inside a loop, and the loop is ordinary code. The model proposes an action, the code checks it, runs it, and feeds the result back. Most of the reliability of an agent lives in that code, not in the model. In this project you build a small harness with a scripted fake model, so every run is repeatable and you can see exactly which part did what.

## What you will build

A harness with five parts, all in one Python file with no libraries:

- **A scripted model.** It is a fixed policy, a function that looks at the task and the log so far and returns the next action. No neural network is involved, so the behaviour is known in advance.
- **A tool registry.** Each tool has a name, a function and a schema. The schema lists the arguments, their types and which ones are required.
- **Argument validation.** Before a tool runs, its arguments are checked against the schema. A bad call becomes an error observation, not a crash.
- **A loop with a step budget.** The loop stops after a fixed number of steps, whatever the model does.
- **A permission gate.** Tools marked as dangerous are refused unless someone has approved them by name.

The loop obeys one rule, written $n \le B$: the number of tool attempts $n$ never exceeds the budget $B$. The tests check three things: a task completes within the budget, an invalid argument produces an error observation and the loop recovers, and a dangerous tool is refused without approval.

## The design

```mermaid
flowchart TB
    T["Task"] --> M["Scripted model: policy(task, log)"]
    M --> A{"finish?"}
    A -- yes --> R["Return answer"]
    A -- no --> V["Validate arguments against schema"]
    V -- errors --> O["Error observation"]
    V -- ok --> G{"Dangerous and not approved?"}
    G -- yes --> F["Refusal observation"]
    G -- no --> X["Run tool and record result"]
    O --> L["Append to log"]
    F --> L
    X --> L
    L --> B{"Steps left?"}
    B -- yes --> M
    B -- no --> S["Stop: budget exhausted"]
```

Every path that leaves the tool step writes one observation to the log. The model sees the whole log on its next turn, so an error is information it can act on rather than a dead end.

## Step by step

1. Write `validate(args, schema)`. It returns a list of error strings and an empty list when the call is valid. Check for missing required arguments, unknown arguments, and the type of each value. Reject `True` and `False` when an integer is expected, because Python treats booleans as integers.
2. Write the registry. A dictionary maps tool names to `Tool` objects. A call to an unknown name returns an error observation rather than raising an exception.
3. Write `call_tool`. It runs the checks in a fixed order: the tool exists, the arguments validate, the gate allows it, and then the function runs. Each failure returns an observation with `ok` set to `False`.
4. Write `run_agent`. It loops at most `budget` times. Each pass asks the model for an action. A `finish` action ends the loop with the answer. Any other action goes through `call_tool`, and the result is appended to the log.
5. Write the policies and the tests. The happy-path policy calls one tool and then finishes. The recovery policy sends a wrong argument first. The dangerous policy tries to delete a file. A looping policy never finishes, which tests the budget.

## The worked example

Take the task "What is 2 + 3?" and the happy-path policy. The loop runs like this:

| Step | Model proposes | Harness checks | Observation |
|---|---|---|---|
| 1 | `add(a=2, b=3)` | Tool exists, both arguments are integers, not dangerous | `add True 5` |
| 2 | `finish("5")` | Not a tool call | none |

The run ends with status `done`, answer `"5"`, and one entry in the log. The model was called twice, once for each action, and the budget of 5 was never touched.

Now the recovery policy. Its first proposal is `add(a="two", b=3)`. The validator finds that `a` is a string where an integer is expected, so the tool never runs and the log gets this entry:

```text
add False error: invalid arguments: a: expected integer, got str
```

The policy reads that `ok` is `False` and proposes `add(a=2, b=3)` instead. That call passes, the log gets `add True 5`, and the policy finishes. The run took 2 tool attempts out of a budget of 5. The bad argument cost one step, and the harness never crashed.

Finally, the dangerous policy proposes `delete_file(path="notes.txt")`. Without approval the gate returns `refused: delete_file is dangerous and not approved`, and the file stays in the store. Once `gate.approve("delete_file")` is called, the same proposal runs and the file is removed. The model did not change between the two runs. Only the permission changed, which is the point of the gate.

## The code

The code below is the complete project. It defines the harness, the scripted policies and the four tests. Running it prints a short trace and then `all tests passed`.

```python
# A minimal agent harness: scripted model, validated tools, step budget,
# observation log, and a permission gate for dangerous tools.

def obs(tool, ok, text):
    return {"tool": tool, "ok": ok, "text": text}

def validate(args, schema):
    """Return a list of error strings. An empty list means the arguments are valid."""
    if not isinstance(args, dict):
        return ["arguments: expected object"]
    errors = []
    props = schema["properties"]
    for name in schema.get("required", []):
        if name not in args:
            errors.append(f"{name}: required argument is missing")
    for name, value in args.items():
        if name not in props:
            errors.append(f"{name}: unknown argument")
            continue
        spec = props[name]
        kind = spec["type"]
        if kind == "integer":
            ok = isinstance(value, int) and not isinstance(value, bool)
        else:  # "string"
            ok = isinstance(value, str)
        if not ok:
            errors.append(f"{name}: expected {kind}, got {type(value).__name__}")
        elif "enum" in spec and value not in spec["enum"]:
            errors.append(f"{name}: must be one of {spec['enum']}, got {value!r}")
    return errors


class Tool:
    def __init__(self, name, fn, schema, dangerous=False):
        self.name, self.fn, self.schema, self.dangerous = name, fn, schema, dangerous


class Registry:
    def __init__(self):
        self.tools = {}

    def register(self, tool):
        self.tools[tool.name] = tool


class PermissionGate:
    """Refuses dangerous tools unless a human (or test) has approved them by name."""
    def __init__(self):
        self.approved = set()

    def approve(self, name):
        self.approved.add(name)

    def check(self, tool):
        if tool.dangerous and tool.name not in self.approved:
            return f"refused: {tool.name} is dangerous and not approved"
        return None


def call_tool(registry, gate, name, args):
    tool = registry.tools.get(name)
    if tool is None:
        return obs(name, False, f"error: unknown tool {name!r}")
    errors = validate(args, tool.schema)
    if errors:
        return obs(name, False, "error: invalid arguments: " + "; ".join(errors))
    refusal = gate.check(tool)
    if refusal:
        return obs(name, False, refusal)
    try:
        return obs(name, True, str(tool.fn(**args)))
    except Exception as err:
        return obs(name, False, f"error: {err}")


class ScriptedModel:
    """A fake model: a fixed policy maps (task, log) to the next action."""
    def __init__(self, policy):
        self.policy = policy
        self.calls = 0

    def next_action(self, task, log):
        self.calls += 1
        return self.policy(task, log)


def run_agent(task, model, registry, gate, budget=5):
    log = []
    for _ in range(budget):
        action = model.next_action(task, log)
        if action["type"] == "finish":
            return {"status": "done", "answer": action["answer"], "log": log}
        log.append(call_tool(registry, gate, action["tool"], action["args"]))
    return {"status": "budget_exhausted", "answer": None, "log": log}


def call(tool, args):
    return {"type": "call", "tool": tool, "args": args}

def finish(answer):
    return {"type": "finish", "answer": answer}


ADD_SCHEMA = {"type": "object",
              "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
              "required": ["a", "b"]}
DELETE_SCHEMA = {"type": "object",
                 "properties": {"path": {"type": "string"}},
                 "required": ["path"]}

def make_registry(files):
    reg = Registry()
    reg.register(Tool("add", lambda a, b: a + b, ADD_SCHEMA))
    def delete_file(path):
        if path not in files:
            raise KeyError(f"no such file {path}")
        del files[path]
        return f"deleted {path}"
    reg.register(Tool("delete_file", delete_file, DELETE_SCHEMA, dangerous=True))
    return reg

def happy_policy(task, log):
    if not log:
        return call("add", {"a": 2, "b": 3})
    return finish(log[-1]["text"])

def recovery_policy(task, log):
    if not log:
        return call("add", {"a": "two", "b": 3})      # wrong type on purpose
    if not log[-1]["ok"]:
        return call("add", {"a": 2, "b": 3})          # fix it after the error
    return finish(log[-1]["text"])

def dangerous_policy(task, log):
    if not log:
        return call("delete_file", {"path": "notes.txt"})
    return finish("could not delete" if not log[-1]["ok"] else log[-1]["text"])

def looping_policy(task, log):
    return call("add", {"a": 1, "b": 1})


TASK = "What is 2 + 3?"

# Test 1: a task completes within budget.
files = {"notes.txt": "draft"}
model = ScriptedModel(happy_policy)
result = run_agent(TASK, model, make_registry(files), PermissionGate(), budget=5)
print("happy path:", result["status"], result["answer"], "steps:", len(result["log"]))
assert result["status"] == "done"
assert result["answer"] == "5"
assert len(result["log"]) == 1 and model.calls == 2
assert len(result["log"]) <= 5

# Test 2: an invalid argument gives an error observation, and the loop recovers.
model = ScriptedModel(recovery_policy)
result = run_agent(TASK, model, make_registry({}), PermissionGate(), budget=5)
for entry in result["log"]:
    print("  observation:", entry["tool"], entry["ok"], entry["text"])
assert result["status"] == "done"
assert result["answer"] == "5"
assert result["log"][0]["ok"] is False
assert "expected integer, got str" in result["log"][0]["text"]
assert result["log"][1]["ok"] is True

# Test 3: a dangerous tool is refused without approval, and the file survives.
files = {"notes.txt": "draft"}
result = run_agent(TASK, ScriptedModel(dangerous_policy), make_registry(files),
                   PermissionGate(), budget=5)
print("without approval:", result["log"][0]["text"])
assert result["log"][0]["ok"] is False
assert result["log"][0]["text"].startswith("refused")
assert files == {"notes.txt": "draft"}
assert result["answer"] == "could not delete"

# With approval, the same call runs and the file is removed.
gate = PermissionGate()
gate.approve("delete_file")
files = {"notes.txt": "draft"}
result = run_agent(TASK, ScriptedModel(dangerous_policy), make_registry(files),
                   gate, budget=5)
print("with approval:", result["log"][0]["text"])
assert result["log"][0]["ok"] is True
assert files == {}

# Test 4 (budget): a looping policy stops at the step budget.
result = run_agent(TASK, ScriptedModel(looping_policy), make_registry({}),
                   PermissionGate(), budget=4)
assert result["status"] == "budget_exhausted"
assert len(result["log"]) == 4

print("all tests passed")
```

The printed output is:

```text
happy path: done 5 steps: 1
  observation: add False error: invalid arguments: a: expected integer, got str
  observation: add True 5
without approval: refused: delete_file is dangerous and not approved
with approval: deleted notes.txt
all tests passed
```

## Extend it

1. Add a `max_repeats` check to the loop that refuses the same tool call with the same arguments more than twice in a row, and report that as an observation.
2. Give the gate a per-tool allowlist read from a file, so approvals can be changed without editing the code.
3. Log each step as a JSON line with the step number, the action and the observation, so a failed run can be replayed later.

## Where this shows up in LLMs

Tool-calling LLM agents wrap a language model in this same harness loop: parse structured tool calls, validate arguments against a schema, enforce approval checks on risky actions, and feed observations back under a fixed step budget. Treating the harness as untrusted-output control flow keeps mistakes bounded and debuggable.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the recovery test, why does the run still finish with the answer 5 after the first call fails?",
      "options": [
        "The validator fixes the wrong argument type automatically",
        "The failed call is recorded as an error observation, and the policy reads it and proposes a corrected call",
        "The budget is reset after every error",
        "The tool function accepts strings and converts them"
      ],
      "answer": 1,
      "explain": "The validator does not repair anything. It writes an error observation to the log, and the policy checks the last entry's ok flag and sends a corrected call. The tempting answer about automatic conversion is wrong, because the validator rejects the string outright."
    },
    {
      "q": "The dangerous policy's call is refused and then the same policy runs with approval. What changes between the two runs?",
      "options": [
        "The model's policy function is rewritten",
        "The file store is copied before the run",
        "The gate's approved set now contains the tool name, so the gate allows the call",
        "The schema for delete_file gains an enum"
      ],
      "answer": 2,
      "explain": "The model is identical in both runs. Only the gate's permission changes, which is why the harness, not the model, decides whether a dangerous tool runs."
    },
    {
      "q": "A policy calls add with the right arguments forever. Which part of the harness stops the run, and what status does it return?",
      "options": [
        "The step budget in run_agent, with status budget_exhausted",
        "The validator, with status error",
        "The permission gate, with status refused",
        "The registry, with status unknown_tool"
      ],
      "answer": 0,
      "explain": "The for loop in run_agent runs at most budget times. Each correct call succeeds, so no error stops it earlier. The budget is the only limit, and it returns budget_exhausted with answer None."
    },
    {
      "q": "Why does validate reject True when an integer argument is expected?",
      "options": [
        "Because True is stored as the string 'true' in JSON",
        "Because the schema forbids all optional arguments",
        "Because add cannot handle zero",
        "Because Python treats booleans as a subclass of int, so isinstance alone would accept them"
      ],
      "answer": 3,
      "explain": "In Python, isinstance(True, int) is True. Without the extra check, a model could pass a boolean where a number is meant and the tool would run on it quietly."
    }
  ]
}
```

