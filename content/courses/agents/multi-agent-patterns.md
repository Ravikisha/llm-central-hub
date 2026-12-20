---
title: "Multi-agent patterns"
summary: "Several model calls with different roles can beat one agent on hard tasks, but each extra agent multiplies cost and adds new ways to fail."
---

A single model call handles a surprising amount. Give it a clear prompt and some tools, and it can often plan, search and write in one loop. Sometimes that is not enough. The task may be too long for one context window, it may need roles that conflict, or it may need a second opinion before anything is shipped. A multi-agent system splits the work across several model calls, each with its own role, prompt and sometimes its own tools.

## Start with one agent

Use one agent until you have evidence that it fails. Every added agent is another place for bugs, another prompt to maintain and another bill. Good reasons to split are: the subtasks need different tools or permissions, the work can run in parallel, or a separate reviewer catches mistakes the author cannot see. A weak reason is that a bigger system sounds more capable.

## Four patterns

Drag your eye along the arrows in the diagram below. Each box is an agent call, and each arrow carries text or state from one to the next. It shows the orchestrator-worker shape, and the other patterns use the same boxes and arrows in different orders.

```mermaid
flowchart TB
    subgraph OW["Orchestrator-worker"]
        O["Orchestrator"] --> W1["Worker A"]
        O --> W2["Worker B"]
        W1 --> O
        W2 --> O
    end
```

- **Orchestrator-worker.** One agent breaks the task into parts, sends each part to a worker, and combines the results. The orchestrator owns the plan.
- **Sequential pipeline.** Agents run in a fixed order, and each one's output becomes the next one's input. A planner feeds a researcher, and the researcher feeds a writer.
- **Debate or critic.** A drafter writes an answer and a critic lists its faults. The drafter revises until the critic accepts or a round limit is hit.
- **Shared blackboard.** Agents read and write a common store of notes and partial results. A controller decides which agent acts next based on what is on the board.

Pick the simplest pattern that fits. A pipeline is easy to test because each stage has a clear input and output. A blackboard is flexible but harder to debug, because any agent can change shared state.

## A simple router

Often the first step is not a team but a router. A cheap call, or even a rule, reads the request and sends it to one specialist. A question about a refund goes to the billing agent, and a password reset goes to the account agent. Routing keeps each prompt short and avoids paying for agents that have nothing to do. The risk is misrouting, so log which route each request took and check the misses.

## Cost and latency multiply

Each agent call consumes input tokens (the text it reads) and output tokens (the text it writes). A pipeline with five calls pays for five prompts, and each later stage often re-reads the earlier output. Latency adds up too. If the stages run one after another, the user waits for the sum of their times. Parallel workers cut the wall-clock time, but not the token bill.

## Coordination failure modes

Splitting work creates new failures:

- **Lost context.** A handoff summary drops a constraint that the writer needed.
- **Duplicated work.** Two researchers search the same sources because nobody assigned them separately.
- **Conflicting outputs.** Two agents return different facts and the combiner picks one without checking.
- **Error propagation.** A wrong plan from the first stage shapes every later stage, and the final answer looks fluent.
- **Endless loops.** A critic and a drafter keep disagreeing. Always set a maximum number of rounds.

## Worked example: a three-agent pipeline

Consider a research-and-write task with three agents: a planner, a researcher and a writer. All numbers below are invented for illustration. The planner reads the request and writes a short plan, once. The researcher answers three sub-questions, so it is called three times. The writer runs once on the collected notes. Each call has an input size and an output size, so the cost per call is their sum. The total for the whole system is:

$$
T = \sum_{i} c_i \, (\mathit{in}_i + \mathit{out}_i)
$$

Here $T$ is the total tokens, $i$ indexes the agents, $c_i$ is the number of calls agent $i$ makes, and $\mathit{in}_i$ and $\mathit{out}_i$ are the input and output tokens of one of its calls.

| Agent | Tokens per call | Calls | Total tokens |
|---|---|---|---|
| Planner | 1,500 | 1 | 1,500 |
| Researcher | 2,500 | 3 | 7,500 |
| Writer | 4,800 | 1 | 4,800 |
| All agents | | 5 | 13,800 |

For comparison, one agent that does everything in a single call with 3,000 input tokens and 1,200 output tokens uses 4,200 tokens. The pipeline uses 13,800 tokens, about 3.286 times as much. It may produce a better result, and it may not. The table tells you what the better result costs, so you can decide whether it is worth it.

The Python block below computes the table from the per-call sizes and prints it.

```python
# Illustrative token budget for a 3-agent pipeline (numbers are invented for the example)
agents = [
    # name, input tokens per call, output tokens per call, calls
    ("Planner", 1200, 300, 1),
    ("Researcher", 2000, 500, 3),
    ("Writer", 4000, 800, 1),
]

print(f"{'Agent':<12}{'Tokens/call':>12}{'Calls':>7}{'Total':>9}")
grand = 0
calls_total = 0
for name, tin, tout, calls in agents:
    per_call = tin + tout
    total = per_call * calls
    grand += total
    calls_total += calls
    print(f"{name:<12}{per_call:>12}{calls:>7}{total:>9}")
print(f"{'All agents':<12}{'':>12}{calls_total:>7}{grand:>9}")

single = 3000 + 1200
print("single agent, one call:", single)
print("pipeline / single ratio:", round(grand / single, 3))
```

Running it prints the table above, the single-agent baseline of 4200 and the ratio 3.286. Change one number, such as the researcher's call count, and the totals update. That is the point of the exercise: the cost of a design can be read off before anything is run.

## Where this shows up in LLMs

Coding assistants that plan, edit and test in separate steps, and research tools that search several sources before writing, use these patterns. Many of them cap the number of agent calls and keep the orchestrator in charge, because each extra call changes both the bill and the chance of a coordination error.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A single agent answers most requests well. A team of three agents is proposed for all of them. What is the strongest reason to reject the proposal?",
      "options": [
        "Multi-agent systems cannot use tools",
        "Each extra agent adds cost, latency and new failure points, so the split must earn its keep",
        "Pipelines always produce wrong answers",
        "Models refuse to talk to each other"
      ],
      "answer": 1,
      "explain": "Splitting work is justified only when it solves a real problem, such as different tools or a needed reviewer. Multi-agent systems can use tools, pipelines are not always wrong, and models can pass text between each other."
    },
    {
      "q": "In the worked example, the planner runs once, the researcher runs three times and the writer runs once. Using the table, how many total tokens does the researcher account for?",
      "options": [
        "2,500",
        "4,800",
        "7,500",
        "13,800"
      ],
      "answer": 2,
      "explain": "Each researcher call uses 2,500 tokens, and three calls give 7,500. The 2,500 figure is the cost of one call, and 13,800 is the total for all five calls."
    },
    {
      "q": "A critic agent sends a draft back to the drafter again and again, and the run never ends. Which design rule prevents this?",
      "options": [
        "Give the critic a larger context window",
        "Use a faster model for the drafter",
        "Set a maximum number of revision rounds",
        "Remove the critic and keep only the drafter"
      ],
      "answer": 2,
      "explain": "A round limit stops the loop even when the critic never accepts. A bigger window or faster model does not stop a disagreement, and removing the critic gives up the review step the pattern exists for."
    },
    {
      "q": "Why does a router often save money in a multi-agent system?",
      "options": [
        "It sends each request to the one specialist it needs, so the other agents are never called",
        "It removes the need for any model calls",
        "It doubles the output length of every agent",
        "It stores all agent outputs in the blackboard"
      ],
      "answer": 0,
      "explain": "A router reads the request, then calls only the matching specialist. It still needs a model or rule to decide, and it does not lengthen outputs or store results in a blackboard, which is a different pattern."
    }
  ]
}
```
