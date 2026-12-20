---
title: "Durable agent workflows"
summary: "Long agent runs fail midway, so model the work as a state graph, save progress after each step, and make every tool call safe to repeat."
---

A short agent run finishes in seconds. A long one can run for an hour, make dozens of tool calls, and touch real systems along the way. Somewhere in that hour the network drops, a service times out, or the process is restarted for an update. If the run has no memory of what it already did, the only option is to start again from the beginning. Durable workflows are the habits that let a run survive those failures and pick up where it stopped.

## The picture

Read the diagram as a map of states. Each box is a step, and each arrow is a rule for moving to the next one. The diamond is a decision point where a person must approve the work before it continues. The dashed arrow from the paused state shows that a run can wait there for hours without holding any memory of the process that started it.

```mermaid
flowchart LR
    A["Fetch data"] --> B["Clean data"]
    B --> C["Summarise"]
    C --> D{"Approved by a person?"}
    D -- "no, wait" --> P["Paused: state saved"]
    P -.->|"reviewer returns"| D
    D -- yes --> E["Send report"]
    E --> F["Archive"]
    F --> G["Done"]
```

## Why long runs fail midway

Three kinds of failure hit long runs most often. The first is infrastructure: a request times out, a server restarts, or a laptop goes to sleep. The second is the model itself, which can produce output that a parser rejects, or a plan that goes nowhere. The third is a rule from outside, such as a rate limit that stops calls for ten minutes.

The naive design keeps all progress in memory, inside the loop from the earlier lesson on the agent loop. When the process dies, the memory dies with it. Nothing records that the data was fetched or that the summary was written, so the next attempt cannot tell what is already finished. It has to do the work again, and doing work again costs time, money and tool calls.

## Modelling the work as a state graph

A workflow becomes easier to make durable once you describe it as a graph of states. A state is a snapshot of what the run knows: which steps have finished, what each one produced, and what comes next. An edge is a rule that moves the run from one state to another. Some edges are fixed, such as "after cleaning comes summarising". Others depend on a result, such as "if the reviewer rejects, go back to summarising".

The graph view has two practical benefits. It makes the order explicit, and it gives you a clear place to save progress: the boundary between two states.

## Checkpointing after each step

A checkpoint is a saved copy of the state, written to storage that outlives the process. The rule is simple: after a step succeeds, write its output and the index of the next step. When a run starts, it first reads the latest checkpoint. If one exists, it skips the finished steps and resumes at the next one.

Checkpoints are only useful if they are written after a step finishes, not before. A checkpoint written before a step can claim progress that never happened. The cost of saving is small compared with the cost of repeating a slow or paid step, so most long workflows checkpoint after every step, not only at the end.

## Idempotent tool calls

Checkpointing has a gap. Suppose a step sends a payment, the payment succeeds, and the process crashes before the checkpoint is written. On the retry the checkpoint still says the step is not done, so the step runs again and charges the card a second time. The effect happened, but the record did not.

An idempotent operation is one that gives the same result when it is run more than once. The usual way to get this is an idempotency key: a unique identifier for the intended action, such as the run id plus the step name, sent with the request. The receiving system remembers which keys it has already processed and returns the earlier result instead of acting twice. Retries are safe only when every side-effecting tool has this property. A read such as "fetch a page" is safe to repeat. A write such as "send an email" is not, unless it carries a key.

## Human-in-the-loop pauses

Some steps should not run without a person. Sending a report to customers, deleting records and spending money are common examples. A durable workflow handles this by reaching the decision point, saving its state as paused, and stopping. Nothing is running while it waits. When the reviewer approves or rejects, a new process loads the saved state and continues along the matching edge.

## The worked example

Take a five-step workflow: fetch, clean, summarise, send the report, and archive. The send step has a side effect, so it must be idempotent. Suppose the send step crashes on the first three attempts and succeeds on the fourth. That means the run needs three retries.

Count the tool calls. A crash on a step still counts as a call, because the call was made.

- **No checkpointing.** Each attempt starts at fetch. Attempts 1, 2 and 3 each make 4 calls: three successes and one crash at send. Attempt 4 makes all 5 calls. The total is $4 + 4 + 4 + 5 = 17$.
- **Checkpointing.** Attempt 1 makes 4 calls, then the checkpoint holds the state "ready to send". Attempts 2 and 3 each make 1 call, the send, which crashes again. Attempt 4 resumes at send and makes 2 calls, send and archive. The total is $4 + 1 + 1 + 2 = 8$.

Checkpointing saves 9 of the 17 calls, which is more than half. The gap grows with the length of the run and the cost of each step. The script below simulates both cases and also shows the payment problem from the previous section. It prints the counts and checks them.

## The code

The script is a simulation, so it runs in a few milliseconds and needs no network. The first two functions count calls with and without checkpoints. The third shows how an idempotency key stops a repeated charge.

```python
# Simulate a 5-step agent workflow that crashes at step 4 on the first 3 attempts.
# Compare total tool calls with no checkpointing and with checkpointing.

STEPS = ["fetch", "clean", "summarise", "send_report", "archive"]
CRASH_STEP = 3          # zero-based index of step 4
FAILING_ATTEMPTS = 3    # step 4 crashes on attempts 1, 2 and 3
MAX_ATTEMPTS = 4        # the first run plus 3 retries

def run_workflow(checkpointing):
    checkpoint = 0      # index of the next step to run, kept outside the run
    total_calls = 0
    for attempt in range(1, MAX_ATTEMPTS + 1):
        start = checkpoint if checkpointing else 0
        for i in range(start, len(STEPS)):
            total_calls += 1                      # every tool call counts
            if i == CRASH_STEP and attempt <= FAILING_ATTEMPTS:
                break                             # the process dies here
            if checkpointing:
                checkpoint = i + 1                # save progress after the step
        else:
            return attempt, total_calls, checkpoint
    return None, total_calls, checkpoint

def run_payment(with_key):
    # Step 4 charges a card, then the process crashes before the checkpoint is saved.
    # On the retry the step runs again. The idempotency key lets the payment
    # service recognise the repeat and skip the second charge.
    ledger, seen = [], set()
    key = "run-42:send_report"
    for attempt in (1, 2):
        if not with_key or key not in seen:
            ledger.append("charge")
            seen.add(key)
    return len(ledger)

no_ckpt = run_workflow(checkpointing=False)
ckpt = run_workflow(checkpointing=True)
print("no checkpointing: finished on attempt", no_ckpt[0], "with", no_ckpt[1], "tool calls")
print("checkpointing:    finished on attempt", ckpt[0], "with", ckpt[1], "tool calls")
print("steps saved by checkpointing:", no_ckpt[1] - ckpt[1])
print("charges without idempotency key:", run_payment(with_key=False))
print("charges with idempotency key:   ", run_payment(with_key=True))

assert no_ckpt[:2] == (4, 17)
assert ckpt == (4, 8, 5)
assert run_payment(with_key=False) == 2
assert run_payment(with_key=True) == 1
print("all tests passed")
```

Expected output:

```text
no checkpointing: finished on attempt 4 with 17 tool calls
checkpointing:    finished on attempt 4 with 8 tool calls
steps saved by checkpointing: 9
charges without idempotency key: 2
charges with idempotency key:    1
all tests passed
```

## Where this shows up in LLMs

Agent frameworks use the same ideas under different names. Some save the message history and tool results after each turn so that a run can resume. Some expose an approval step that pauses the run until a person responds. Whatever the framework, the design questions stay the same: what is the state, when is it saved, and which tool calls are safe to repeat?

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why does checkpointing save 9 calls instead of only 3 or 4?",
      "options": [
        "Because the send step is skipped on every retry",
        "Because without checkpointing each of the three failed attempts repeats the first three successful steps, and those repeats are avoided",
        "Because the archive step is never run",
        "Because checkpointing makes each step faster"
      ],
      "answer": 1,
      "explain": "Without checkpoints, every attempt restarts at fetch, so the three successful steps run again on each of the three failed attempts. The send step still runs on each retry, so skipping it is not the reason for the saving."
    },
    {
      "q": "A step charges a card, then the process crashes before its checkpoint is saved. What does an idempotency key prevent?",
      "options": [
        "The crash itself",
        "The checkpoint from being written at all",
        "A second charge when the step runs again on retry",
        "The reviewer from approving the report"
      ],
      "answer": 2,
      "explain": "The key lets the receiving system recognise the repeated request and return the earlier result. It does not stop the crash or the checkpoint, and it has nothing to do with approval."
    },
    {
      "q": "Why is a checkpoint written after a successful step rather than before it?",
      "options": [
        "Because a checkpoint written before a step can record progress that never happened if the step then fails",
        "Because storage is only available between steps",
        "Because the model can only read checkpoints that are written after its output",
        "Because checkpoints must be shorter than the step output"
      ],
      "answer": 0,
      "explain": "A checkpoint is a claim that a step is finished. Writing it first makes that claim before the work exists, so a crash would leave the run believing a result it never produced."
    },
    {
      "q": "Which step in the workflow should pause for a person rather than run straight through?",
      "options": [
        "Fetch, because it reads data",
        "Clean, because it changes the data",
        "Summarise, because the model writes text",
        "Send, because it reaches an outside system and cannot be undone"
      ],
      "answer": 3,
      "explain": "Sending affects people outside the run. Fetch and clean are safe to repeat, and summarising only produces text that can be checked later. The pause belongs on the edge before the irreversible step."
    }
  ]
}
```
