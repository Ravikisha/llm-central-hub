---
title: "Planning and agent memory"
summary: "A planner breaks a goal into ordered sub-tasks and replans when a step fails. Memory holds what the agent must keep, in three places with different lifetimes, and retrieval finds the notes that matter."
---

A useful agent often has a goal that is too big for one prompt, such as writing a sourced report. It needs an order of work, a way to recover when a step fails, and some way to remember what it learned after the earlier steps have scrolled out of view. This lesson covers the planning side first, then the memory the agent uses to carry facts across steps.

The diagram shows a small plan for a report. Each arrow means "must finish before". Read it before the formulas that follow.

```mermaid
flowchart LR
    A["A: search sources"] --> B["B: extract facts"]
    B --> D["D: draft"]
    C["C: outline"] --> D
    D --> E["E: check citations"]
```

## Planning as a task graph

A plan is a set of sub-tasks and the dependencies between them. A dependency says that one task needs the output of another. The result is a directed graph, and it must have no cycles, because a cycle would mean two tasks wait for each other forever.

Planning has two parts. The first is decomposition: splitting the goal into tasks small enough that one model call, or one tool call, can finish each. The second is ordering: finding a sequence that respects every dependency. The ordering step is a classic algorithm called a topological sort. Several valid orders often exist, and any of them is a correct plan.

Plans fail. A search returns nothing, a source is paywalled, or a fact cannot be verified. Replanning means reacting to that failure: marking the task as failed, deciding whether a different route can reach the same goal, and editing the graph. A good agent replans only the part of the graph that depends on the failure, and keeps the finished work.

## Three kinds of memory

Memory in an agent is best understood as three places with different lifetimes.

**Short-term context** is what the model sees on this call: the prompt, the recent messages and the tool results. It is fast and complete, but it is limited in size, and it is lost when the call ends or the window fills.

**A scratchpad** is a working notes area the agent writes to during a task, such as the current plan, the status of each sub-task and the facts found so far. It is cheap to read and update. It lasts for one task, and it is usually placed back into the context at each step.

**Long-term memory** is a store that survives across tasks and sessions. It holds facts about the user, the project and past results. Because the store can be much larger than the context window, the agent must retrieve only the few notes it needs for the current step.

## Writing and retrieving

Memory is only useful if the write and read rules are sensible. A write rule decides what is worth keeping. Store stable facts the user stated or confirmed, such as a preference or a deadline. Do not store every turn, and do not store guesses as facts.

A read rule decides what to fetch. The common approach is retrieval by similarity. Each note is stored with an embedding, a vector of numbers that places its meaning in a space. The query is embedded the same way, and the notes whose vectors point in nearly the same direction are returned. Similarity is measured with cosine similarity, which is the cosine of the angle between two vectors. It is 1 when the vectors point the same way and near 0 when they are unrelated.

Forgetting is part of memory too. A store that never deletes grows noisy, and old notes can override new ones. Simple rules help: expire notes that have not been used for a long time, replace a note when a newer fact on the same topic arrives, and let the user delete anything.

## The worked example

Five sub-tasks make up the report. The table lists the dependencies.

| Task | Name | Needs |
|---|---|---|
| A | search sources | nothing |
| B | extract facts | A |
| C | outline | nothing |
| D | draft | B and C |
| E | check citations | D |

A task is ready when all its dependencies are done. At the start, A and C are ready. Run A, and B becomes ready. Now B and C are both ready. Run B, which leaves C as the only ready task, and run C. Now D is ready, so run D, then E. One valid order is A, B, C, D, E. Another is A, C, B, D, E. Both respect every arrow, so both are correct.

The memory example uses four notes and three-number vectors. These vectors are illustrative, not from a real embedding model. The query is "When is the deadline?", embedded as $q = (0.15, 0.85, 0.10)$. For a note with vector $v$, cosine similarity is

$$\cos(q, v) = \frac{q \cdot v}{\lVert q \rVert \, \lVert v \rVert}$$

Here $q \cdot v$ is the dot product, the sum of the products of matching entries, and $\lVert \cdot \rVert$ is the length of a vector. For the note "Project deadline is 14 March", with $v = (0.1, 0.9, 0.2)$, the dot product is $0.015 + 0.765 + 0.020 = 0.800$. The lengths are $0.869$ and $0.927$, so the score is $0.800 / (0.869 \times 0.927) = 0.993$.

The other three notes score 0.832 for the budget cap, 0.419 for the staging database and 0.280 for the metric-units preference. Top two retrieval keeps the deadline and the budget cap. The budget note ranks second because it sits near the deadline in this toy space. It is a weak match, and a good agent would still check that it answers the question.

## Code

This block computes the topological order two ways, then runs the memory retrieval and a forgetting rule. It reproduces the worked example.

```python
import math
from graphlib import TopologicalSorter

# Task graph: each task maps to the tasks it depends on
tasks = {
    "A": {"name": "search sources", "needs": []},
    "B": {"name": "extract facts", "needs": ["A"]},
    "C": {"name": "outline", "needs": []},
    "D": {"name": "draft", "needs": ["B", "C"]},
    "E": {"name": "check citations", "needs": ["D"]},
}

def topo_order(tasks):
    # Kahn's algorithm: run any task whose dependencies are all done
    remaining = {t: set(info["needs"]) for t, info in tasks.items()}
    order = []
    while remaining:
        ready = sorted(t for t, needs in remaining.items() if not needs)
        if not ready:
            raise ValueError("cycle in plan")
        t = ready[0]
        order.append(t)
        del remaining[t]
        for needs in remaining.values():
            needs.discard(t)
    return order

order = topo_order(tasks)
print("order:", " -> ".join(order))
print("names:", [tasks[t]["name"] for t in order])
ts = TopologicalSorter({t: set(info["needs"]) for t, info in tasks.items()})
print("graphlib check:", list(ts.static_order()))

# Memory store with illustrative 3-number embeddings
store = [
    {"text": "User prefers metric units", "vec": [0.9, 0.1, 0.0], "last_used": 10},
    {"text": "Project deadline is 14 March", "vec": [0.1, 0.9, 0.2], "last_used": 12},
    {"text": "Use the staging database for tests", "vec": [0.0, 0.3, 0.9], "last_used": 3},
    {"text": "Budget cap is 500 dollars", "vec": [0.3, 0.6, 0.5], "last_used": 11},
]

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))

def retrieve(query_vec, store, k=2):
    scored = [(cosine(query_vec, n["vec"]), n) for n in store]
    scored.sort(key=lambda s: s[0], reverse=True)
    return scored[:k]

query = [0.15, 0.85, 0.1]   # illustrative embedding of "When is the deadline?"
for score, note in retrieve(query, store):
    print(round(score, 3), note["text"])
print("all scores:", [round(cosine(query, n["vec"]), 3) for n in store])

def forget(store, now, max_age):
    # Drop notes not used for more than max_age steps
    return [n for n in store if now - n["last_used"] <= max_age]

kept = forget(store, now=14, max_age=5)
print("kept after forgetting:", [n["text"] for n in kept])
```

Expected output: the order is A to E, with the names printed in that order. The graphlib check gives a different valid order, `['A', 'C', 'B', 'D', 'E']`. Retrieval prints 0.993 for "Project deadline is 14 March", then 0.832 for "Budget cap is 500 dollars". The all-scores line is `[0.28, 0.993, 0.419, 0.832]`. The forgetting rule keeps three notes and drops "Use the staging database for tests", which was last used at step 3.

## Where this shows up in LLMs

Many agent frameworks follow this pattern. They keep a plan or a task list, put it into the context on each step, and store user facts in a separate store that is searched by embedding. Retrieval by similarity is common because it scales, but it is only as good as the embeddings and the write rules. Stale or wrong notes are a real failure, so a careful system records when each fact was learned and lets the user correct it.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which change makes a plan invalid?",
      "options": [
        "Running tasks in a different order that still respects every dependency",
        "Adding a dependency that makes two tasks wait for each other",
        "Splitting one task into two smaller tasks",
        "Retrying a failed search with a different query"
      ],
      "answer": 1,
      "explain": "A cycle in the dependency graph means no task can start first, so no valid order exists. Different valid orders are fine, and splitting or retrying a task is ordinary replanning."
    },
    {
      "q": "The agent needs a fact from last month's project, but the current prompt is nearly full. Which kind of memory should hold that fact?",
      "options": [
        "Short-term context, because the model reads everything in it",
        "A scratchpad, which is cleared after each step",
        "Long-term memory, retrieved by similarity when needed",
        "The tool schema, because it describes the tools"
      ],
      "answer": 2,
      "explain": "Long-term memory survives across tasks and can be far larger than the prompt. The agent fetches only the relevant notes, so the prompt stays within its limit."
    },
    {
      "q": "In the worked example, the query scores 0.993 against the deadline note and 0.419 against the staging note. Why does the deadline note rank higher?",
      "options": [
        "It has more words in its text",
        "Its vector points in nearly the same direction as the query vector",
        "It was written more recently",
        "The forgetting rule kept it"
      ],
      "answer": 1,
      "explain": "Cosine similarity measures the angle between vectors, and the deadline vector is nearly parallel to the query. Word count and recency play no part in this score."
    },
    {
      "q": "Using the forgetting rule in the code with now = 14 and max age 5, which note is dropped, and why?",
      "options": [
        "The deadline note, because its similarity is highest",
        "The metric-units note, because it has the lowest score",
        "The budget note, because its vector has three numbers",
        "The staging database note, because it was last used at step 3, which is 11 steps ago"
      ],
      "answer": 3,
      "explain": "The staging note was last used at step 3. At step 14 that is 11 steps ago, more than the limit of 5, so it is dropped. Its low query score is not the reason, since the rule uses age alone."
    }
  ]
}
```
