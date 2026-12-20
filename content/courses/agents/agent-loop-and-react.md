---
title: "The agent loop and ReAct"
summary: "An agent is a model inside a loop: it proposes an action, the harness runs it, and the result becomes the next input."
---

A plain language model reads text and writes text, once. Ask it a question that needs a fresh fact or an exact sum, and it can only guess from what it learned in training. An agent solves this by letting the model act. It asks for a tool, such as a search or a calculator, sees what the tool returned, and then decides what to do next. The model does not run the tool itself. Ordinary code around it does that work, and that code is called the harness.

## The picture

Follow the loop from the top. Each pass starts with everything seen so far, and each pass ends either with an answer or with one more observation added to the history.

```mermaid
flowchart LR
    A["Observe: question and past observations"] --> B["Model proposes an action"]
    B --> C{"Is it finish?"}
    C -- yes --> D["Return the answer"]
    C -- no --> E["Harness runs the named tool"]
    E --> F["Observation added to history"]
    F --> G{"Steps left in budget?"}
    G -- yes --> A
    G -- no --> H["Stop with no answer"]
```

Three roles share the work. The **model** reads the history and writes a proposal, such as "call `search` with `population of Lyon`". The **harness** checks the proposal, runs the tool, and captures the result. The **observation** is the text the tool returned, which the harness appends to the history so the model can see it on the next pass.

## The idea

The model never touches the outside world. It only writes a structured proposal. That separation matters. The harness can refuse a bad call, time out a slow one, or stop the loop when a limit is reached. The model stays in charge of choosing, and the code stays in charge of acting.

The loop needs a way to end. There are three common stopping conditions:

- The model proposes a finish action, which carries the final answer.
- The step budget runs out. A budget is a fixed maximum number of tool calls, set by the developer.
- The harness hits an error it cannot recover from, such as a tool that keeps failing.

The budget is the one most people forget. Without it, a confused model can repeat the same call forever and spend money on every pass.

The harness can track the budget with one line of arithmetic:

$$
r = B - n
$$

Here $B$ is the step budget, $n$ is the number of tool calls made so far, and $r$ is the number of steps still available. The loop keeps going while $r > 0$.

## ReAct

ReAct is a prompting pattern from the 2022 paper *ReAct: Synergizing Reasoning and Acting in Language Models*. Its key idea is to interleave two kinds of output. The model writes a short reasoning note ("I need the population first, then divide"), then writes an action, then reads the observation, then reasons again. Before ReAct, models were often asked either to reason in a single block or to act without explanation. Interleaving lets each step use the evidence from the previous one.

In practice a ReAct trace looks like a log: thought, action, observation, thought, action, and so on, until a final answer appears. The reasoning notes are optional in modern systems, because many models now output structured tool calls directly. The loop itself is the same either way.

## The worked example

Question: "How many thousands of people live in Lyon?" The harness has two tools, `search` and `calculator`, and a step budget of 4. The search tool reads a small toy table in which the population of Lyon is 520000. Here is the trace.

| Step | Model proposes | Harness does | Observation |
|---|---|---|---|
| 1 | `search("population of lyon")` | Runs search | `Lyon population: 520000 (toy record)` |
| 2 | `calculator(520000, "/", 1000)` | Runs the division | `520.0` |
| 3 | `finish("520.0")` | Returns the answer, no tool run | none |

The model used 2 tool calls out of a budget of 4, so 2 steps are left unused. Step 3 is not a tool call. It is the finish action, which ends the loop. Notice that the answer came from observations, not from the model's memory. If the search had returned "no result", a good model would stop and say so instead of inventing a number.

## Try it in Python

The "model" below is a scripted policy, so every run prints the same trace. It also includes a broken policy that loops, to show the budget at work.

```python
# A tiny deterministic agent loop with fake tools.
# The "model" is a scripted policy, so every run prints the same trace.

TOY_KB = {"population of lyon": "Lyon population: 520000 (toy record)"}

def search(query):
    return TOY_KB.get(query, "no result for " + repr(query))

def calculator(a, op, b):
    ops = {"+": a + b, "-": a - b, "*": a * b, "/": a / b}
    return str(ops[op])

TOOLS = {"search": search, "calculator": calculator}

def scripted_model(question, observations):
    # Turn 1: nothing observed yet, so search.
    if not observations:
        return "search", {"query": "population of lyon"}
    # Turn 2: read the number out of the search observation, then divide.
    if len(observations) == 1:
        number = int(observations[0].split(":")[1].split("(")[0])
        return "calculator", {"a": number, "op": "/", "b": 1000}
    # Turn 3: enough evidence, so stop with an answer.
    return "finish", {"answer": observations[-1]}

def looping_model(question, observations):
    # A broken policy that keeps searching the same thing.
    return "search", {"query": "population of lyon"}

def run_agent(question, model, budget=4):
    observations = []
    for step in range(1, budget + 1):
        action, args = model(question, observations)
        if action == "finish":
            print(f"step {step}: finish {args['answer']!r}")
            return args["answer"]
        print(f"step {step}: call {action}{args}")
        tool = TOOLS.get(action)
        if tool is None:
            obs = f"error: unknown tool {action!r}"
        else:
            try:
                obs = tool(**args)
            except Exception as err:
                obs = f"error: {err}"
        observations.append(obs)
        print(f"        observation: {obs}")
    print(f"stopped: step budget of {budget} used up")
    return None

print("Run 1: scripted model")
run_agent("How many thousands of people live in Lyon?", scripted_model)
print()
print("Run 2: looping model")
run_agent("How many thousands of people live in Lyon?", looping_model)
```

Expected output:

```text
Run 1: scripted model
step 1: call search{'query': 'population of lyon'}
        observation: Lyon population: 520000 (toy record)
step 2: call calculator{'a': 520000, 'op': '/', 'b': 1000}
        observation: 520.0
step 3: finish '520.0'

Run 2: looping model
step 1: call search{'query': 'population of lyon'}
        observation: Lyon population: 520000 (toy record)
step 2: call search{'query': 'population of lyon'}
        observation: Lyon population: 520000 (toy record)
step 3: call search{'query': 'population of lyon'}
        observation: Lyon population: 520000 (toy record)
step 4: call search{'query': 'population of lyon'}
        observation: Lyon population: 520000 (toy record)
stopped: step budget of 4 used up
```

Read the second run closely. The harness did its job: it kept running the same search and then stopped at the limit. The policy was the problem, and only the budget stopped the damage.

## Failure modes

Three failures appear again and again in agent systems:

- **Loops.** The model repeats an action that already gave it the answer it needed, or keeps retrying one that fails. Budgets and checks for repeated calls limit the cost.
- **Wrong tool.** The model calls a tool that does not fit, or invents a name. The harness should return an error observation, such as the `unknown tool` message in the code, so the model can correct itself.
- **Premature stop.** The model finishes before it has evidence, and states a guess as fact. Requiring the answer to cite an observation helps.

## Where this shows up in LLMs

Coding assistants, research agents and chat products with web search all run this loop. Each tool result is appended to the context, so long tasks grow the prompt on every pass. That growth is why step budgets and token budgets are set together.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, which component actually ran the search tool?",
      "options": [
        "The model, because it wrote the query",
        "The observation, because it contained the number",
        "The harness, which executes the named tool and returns the result",
        "The budget, which counts the steps"
      ],
      "answer": 2,
      "explain": "The model only proposes an action. The harness runs the tool and turns its output into an observation. The model is the one that proposed the query, but it did not execute it."
    },
    {
      "q": "The agent in the worked example uses 2 tool calls and a budget of 4. What happens on the third pass?",
      "options": [
        "The loop stops with an error because the budget is not used up",
        "The model proposes finish, which ends the loop with the answer 520.0",
        "The search is run again to confirm the figure",
        "The harness reruns the calculator with a new divisor"
      ],
      "answer": 1,
      "explain": "The scripted model finishes once it has two observations. Finishing is not a tool call, so it does not need budget left, and the budget is not exceeded at all. The tempting answer about an error is wrong, because the loop only stops with an error when the budget runs out."
    },
    {
      "q": "Why does the looping policy in the code stop after 4 steps instead of running forever?",
      "options": [
        "The search tool returns an error after four calls",
        "The model learns from the observations and gives up",
        "The Python interpreter kills any loop longer than 4 iterations",
        "The step budget of 4 is enforced by the harness, whatever the model proposes"
      ],
      "answer": 3,
      "explain": "The budget lives in the harness, not in the model. A broken policy cannot talk its way past a limit that the harness enforces."
    },
    {
      "q": "Which change most directly reduces the premature-stop failure mode?",
      "options": [
        "Raising the step budget to 100",
        "Removing the calculator from the tool list",
        "Requiring the final answer to cite an observation, so a guess without evidence is visible",
        "Shortening the question"
      ],
      "answer": 2,
      "explain": "A premature stop happens when the model finishes without evidence. A bigger budget gives it more room, but it does not make it wait for evidence. Requiring citations is what makes unsupported answers visible."
    }
  ]
}
```
