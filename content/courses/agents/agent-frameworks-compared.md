---
title: "Agent frameworks compared"
summary: "Agent frameworks share one core loop but differ in control flow, tools, memory and state, so compare those four design choices."
---

Every tool-using agent runs the same basic cycle: read the state, ask the model what to do next, run a tool, and record the result. Frameworks do not invent a new algorithm. They wrap that cycle in different defaults for control flow, tool wiring, memory and state. When you compare frameworks, it helps to ignore brand checklists and look at the underlying design axes instead.

Read the state diagram before looking at the table or the code. It maps a small three-step task, checking an order status, as explicit states and transitions. Each arrow names the event that moves the run forward.

```mermaid
stateDiagram-v2
    [*] --> parse
    parse --> lookup: valid request
    parse --> failed: missing field
    lookup --> draft: record found
    lookup --> lookup: retry
    lookup --> failed: retries exhausted
    draft --> done: reply ready
    done --> [*]
    failed --> [*]
```

## Four design axes

Two broad styles show up across most frameworks. An implicit, prompt-led style lets the model choose the next action from a flat list of tools on every turn. An explicit, graph-led style puts the allowed transitions into code, so the model operates inside a state machine. Many systems mix the two, keeping fixed transitions around risky steps and open-ended loops inside narrow sub-tasks.

| Design axis | Implicit (prompt-led) | Explicit (graph-led) | Trade-off |
|---|---|---|---|
| Loop control | Model picks next step until it stops | Code defines states and allowed edges | Flexibility versus predictability |
| Tool binding | Flat catalog passed on every call | Subset of tools attached to each state | Simplicity versus smaller error surface |
| Memory model | Growing message transcript | Typed state object plus optional store | Easy setup versus strict context control |
| State persistence | Re-send full transcript on restart | Checkpoint state dictionary at each edge | Low overhead versus resumable runs |
| Error handling | Feed error text back to the model | Route failures to retry or fallback edges | Recovery from surprise versus bounded cost |
| Multi-agent routing | Hand-off via special tool calls | Supervisor node or conditional edge | Loose coupling versus auditable flow |

### Loop control and tool binding

In a prompt-led loop, adding a new capability is fast: write one tool description and append it to the prompt. The cost appears as the tool list grows. The model has to pick from every tool on every step, even when only one or two make sense. A graph-led design narrows the choice per state. During `parse`, the agent does not need the billing tool at all.

### Memory and state

A flat message transcript is the simplest memory structure. Every user message, model output and tool response is appended in order. That works for short runs, but later steps must re-read raw JSON and failed attempts from earlier turns. A typed state object separates working facts from conversation history. The `draft` step only needs the order status string, not the full HTTP payload that produced it.

### Persistence and failure recovery

When a run lives only inside a `while` loop, a crash loses progress. Frameworks that model transitions as explicit edges have a natural boundary for saving a checkpoint, pausing for human review, or capping retries. That clarity is worth the extra boilerplate whenever a workflow runs for more than a few turns or touches external systems.

### When to pick each style

Choose an implicit loop when the task is open-ended and low-risk, such as drafting notes or answering a question with read-only search tools. The model decides when it has gathered enough information and stops on its own. Choose an explicit graph when the sequence of stages matters, when some steps write to external systems, or when you need predictable unit tests for each transition. Most production systems combine both styles: a rigid outer graph enforces stages, budgets and approval pauses, while a single node inside that graph may run a short tool-calling loop to solve its narrow sub-task.

### Testing and observability

Explicit state machines also simplify debugging. Because every step reads and updates named fields in a small dictionary, you can test `handle_lookup` or `handle_draft` in isolation with no model calls at all. Replaying a failed run becomes a matter of loading the saved state snapshot right before the bad edge. In an implicit loop, reproducing a mistake often requires re-running the entire transcript from the start.

## The worked example

Take a three-step task: check an order status. It has three working states (`parse`, `lookup`, `draft`) and two terminal states (`done`, `failed`).

1. `parse` checks that the incoming request contains a non-empty `order_id`. If missing, the machine moves straight to `failed`.
2. `lookup` queries an illustrative orders dictionary. Each order allows at most `max_attempts = 2` (one initial try and one retry). On `ORD-102`, the first attempt simulates a transient error and triggers a retry.
3. `draft` formats a short reply using the status stored in state, then moves to `done`.

Trace three illustrative requests by hand.

- **ORD-101** passes `parse`, succeeds at `lookup` on attempt 1 (`shipped`), and finishes `draft`. It executes 3 handlers (`parse`, `lookup`, `draft`) and ends in `done`.
- **ORD-102** passes `parse`, fails `lookup` on attempt 1, retries `lookup` and gets `delayed` on attempt 2, then finishes `draft`. It executes 4 handlers (`parse`, `lookup`, `lookup`, `draft`) and ends in `done`.
- **Missing ID** stops at `parse`. It executes 1 handler (`parse`) and ends in `failed`.

Notice the small `max_steps = 10` guard in the runner. Even in an explicit state machine, a bug in an edge rule can create a cycle. A hard step cap turns an infinite loop into a predictable failure.

## Code

The script expresses the three-step task as a small, dependency-free state machine and runs all three illustrative requests.

```python
ORDERS = {
    "ORD-101": "shipped",
    "ORD-102": "delayed",
}

def handle_parse(state):
    order_id = state["request"].get("order_id", "").strip()
    if not order_id:
        state["error"] = "missing order_id"
        return "failed"
    state["order_id"] = order_id
    return "lookup"

def handle_lookup(state):
    state["attempts"] += 1
    order_id = state["order_id"]
    # Illustrative transient error on the first try for ORD-102
    if order_id == "ORD-102" and state["attempts"] == 1:
        if state["attempts"] < state["max_attempts"]:
            return "lookup"
        state["error"] = "lookup timed out"
        return "failed"
    if order_id not in ORDERS:
        state["error"] = "order not found"
        return "failed"
    state["status"] = ORDERS[order_id]
    return "draft"

def handle_draft(state):
    state["reply"] = f"Order {state['order_id']} is {state['status']}."
    return "done"

HANDLERS = {
    "parse": handle_parse,
    "lookup": handle_lookup,
    "draft": handle_draft,
}

def run_machine(request, max_attempts=2, max_steps=10):
    state = {
        "request": request,
        "order_id": None,
        "status": None,
        "reply": None,
        "error": None,
        "attempts": 0,
        "max_attempts": max_attempts,
    }
    current = "parse"
    trace = []
    while current not in ("done", "failed"):
        if len(trace) >= max_steps:
            state["error"] = "step limit exceeded"
            current = "failed"
            break
        trace.append(current)
        current = HANDLERS[current](state)
    return current, trace, state

requests = [
    {"text": "Where is ORD-101?", "order_id": "ORD-101"},
    {"text": "Status for ORD-102?", "order_id": "ORD-102"},
    {"text": "Where is my parcel?"},
]

for req in requests:
    final, trace, state = run_machine(req)
    detail = state["reply"] if final == "done" else state["error"]
    print(final, "steps:", len(trace), "trace:", trace, "|", detail)
```

Expected output:

```text
done steps: 3 trace: ['parse', 'lookup', 'draft'] | Order ORD-101 is shipped.
done steps: 4 trace: ['parse', 'lookup', 'lookup', 'draft'] | Order ORD-102 is delayed.
failed steps: 1 trace: ['parse'] | missing order_id
```

## Where this shows up in LLMs

Modern agent stacks rarely stay pure. Teams often prototype in an implicit loop because prompts are quick to change, then move fragile workflows into an explicit state machine once they need repeatable tests, bounded retries and clear audit logs. Knowing the four design axes lets you pick or build the smallest layer that fits your task.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which weakness appears most often in a prompt-led agent as the tool list grows?",
      "options": [
        "State checkpoints become impossible to write",
        "The model cannot run more than one step",
        "Every step must choose from tools that are irrelevant to the current stage",
        "The system can no longer read user messages"
      ],
      "answer": 2,
      "explain": "A flat tool catalog stays in view on every turn, which increases the chance of picking the wrong tool. Narrowing tools per state avoids that distraction."
    },
    {
      "q": "In the worked example, why does the request for ORD-102 execute 4 handler steps instead of 3?",
      "options": [
        "The lookup handler fails on attempt 1 and transitions back to lookup for attempt 2",
        "The parse handler runs twice to verify the order number",
        "The draft handler retries after a formatting check",
        "The machine runs an extra archive step before finishing"
      ],
      "answer": 0,
      "explain": "ORD-102 triggers a transient failure on the first lookup attempt, so the trace is parse, lookup, lookup, draft (4 steps). Parse and draft run once each."
    },
    {
      "q": "Why keep a typed state object instead of relying only on a growing message transcript?",
      "options": [
        "Message transcripts cannot store tool outputs",
        "Typed state removes the need for any model calls",
        "Typed state automatically fixes invalid tool arguments",
        "Later steps can read clean extracted facts without re-reading raw earlier payloads"
      ],
      "answer": 3,
      "explain": "Separating structured facts from raw history keeps prompts compact and makes each state's inputs explicit. Message transcripts can store tool outputs, though they grow quickly."
    },
    {
      "q": "What is the role of max_steps in the state machine runner?",
      "options": [
        "It speeds up successful lookups",
        "It turns a runaway transition cycle into a bounded failure",
        "It increases the retry limit for slow orders",
        "It guarantees every request ends in done"
      ],
      "answer": 1,
      "explain": "A transition bug can loop between states forever. Capping the number of executed handlers forces the run to stop in failed instead of hanging."
    }
  ]
}
```
