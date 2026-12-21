---
title: "State-graph agent walkthrough"
summary: "Build a four-node state graph in pure Python with conditional edges, a bounded retry loop, and per-step traces."
---

An open-ended agent loop lets a model pick any next action on every turn. That freedom makes simple demos fast to write, yet hard to test or cap when a search comes back incomplete. A state graph splits the work into named nodes that share one dictionary of state, connected by explicit edges.

## Picture the four-node graph

Follow the arrows from `triage` on the left to `END` on the right. Every ticket enters `triage`, passes through `retrieve` and `verify`, and then hits a conditional edge. If facts are still missing and retries remain, the graph loops back to `retrieve` with a new query; otherwise it moves to `respond` and stops.

```mermaid
flowchart LR
    T["triage"] --> R["retrieve"]
    R --> V["verify"]
    V -- "missing terms and retries < cap" --> R
    V -- "complete or cap hit" --> P["respond"]
    P --> E["END"]
```

## How the graph works

A state graph has three parts: a state object, node functions, and a router.

The **state** is a plain Python dictionary that travels from node to node. It holds the original ticket, queued search queries, required terms, collected documents, missing terms, retry count, retry cap, final status, final answer, and a trace list of visited node names. Every node reads what it needs from `state`, updates specific keys, and returns `state`.

Each **node** has one narrow job. In this walkthrough there are four nodes:

- **triage** inspects the request text, chooses which terms must be covered, and queues an initial search query.
- **retrieve** pops the next query, searches a five-document in-memory corpus, and appends unseen matches to `state["docs"]`.
- **verify** checks which required terms appear in the collected documents and writes any uncovered terms to `state["missing"]`.
- **respond** builds the final message and sets `status` to `"answered"` when nothing is missing, or `"escalated"` when the retry cap runs out.

The **router** (`next_edge`) runs after `verify`. Fixed edges need no logic: `triage` always goes to `retrieve`, and `retrieve` always goes to `verify`. Only `verify` branches. It either queues a synonym query and increments `retries`, or exits to `respond`.

Keeping nodes small lets you unit-test each step without running the full loop. In a real system, a language model might replace the keyword rules inside `triage`, `verify`, or `respond`, while graph-based agent runtimes keep the exact same node and edge plumbing around those calls.

## Bounding the loop

Because the graph contains a cycle between `retrieve` and `verify`, you need a hard stop. Without a retry cap, a ticket that asks about an undocumented feature loops forever.

$$
V = 4 + 2r \le 4 + 2R
$$

Here $V$ is the total number of node visits in one run, $r$ is the number of retries actually taken, and $R$ is the retry cap (`max_retries`). The constant $4$ counts the base path (`triage`, `retrieve`, `verify`, `respond`). The factor $2$ counts the two nodes repeated on every retry (`retrieve` and `verify`). With $R = 2$, no run can exceed $8$ node visits.

## The worked example

The tickets, five-document corpus, and synonym map below are illustrative. All three tickets run with retry cap $R = 2$.

| Ticket | Missing after first verify | Retries ($r$) | Visits ($V$) | Docs collected | Final status |
|---|---|---:|---:|---|---|
| T1: "How do I reset MFA?" | none | 0 | 4 | D1 | answered |
| T2: "Can I get an invoice refund after canceling?" | canceling | 1 | 6 | D2, D3 | answered |
| T3: "Do you support hardware key escrow for SSO?" | escrow | 2 | 8 | D4 | escalated |

Trace each case step by step:

- **T1** searches `"reset mfa"`, finds document D1 covering both `"mfa"` and `"reset"`, and moves straight to `respond`. Path: `triage -> retrieve -> verify -> respond` ($4 + 2 \times 0 = 4$ visits).
- **T2** searches `"invoice refund"` and finds D2, which covers `"refund"` but not `"canceling"`. The router strips `"ing"` to match `"cancel"` in the synonym table, queues `"subscription"`, and increments `retries` to 1. The second `retrieve` finds D3, `verify` clears `missing`, and `respond` cites D2 and D3 ($4 + 2 \times 1 = 6$ visits).
- **T3** finds D4 for `"sso"`, misses `"escrow"`, and tries two synonyms: `"backup"` and `"recovery"`. Neither matches a document. After the second retry, `retries == max_retries`, so the router stops looping and sends the ticket to `respond` with status `"escalated"` ($4 + 2 \times 2 = 8$ visits).

Across the three tickets, the graph makes $4 + 6 + 8 = 18$ total node visits, or $6.0$ visits on average, and never exceeds the bound of $8$.

## Code

This script uses only the Python standard library. It executes the four-node graph on all three tickets, checks the visit bound with assertions, and prints each trace.

```python
# Illustrative 4-node state-graph agent walkthrough (no external libraries)
CORPUS = [
    {"id": "D1", "text": "To reset MFA, open Security settings and scan a new QR code."},
    {"id": "D2", "text": "An invoice refund is issued within five business days of approval."},
    {"id": "D3", "text": "Canceling a subscription stops future billing at period end."},
    {"id": "D4", "text": "SSO supports SAML 2.0 and OIDC identity providers."},
    {"id": "D5", "text": "Billing receipts are stored as PDF files under Account history."},
]

SYNONYMS = {
    "cancel": "subscription",
    "escrow": ["backup", "recovery"],
}

def triage(state):
    text = state["ticket"].lower()
    if "mfa" in text:
        state["required_terms"] = ["mfa", "reset"]
        state["queries"] = ["reset mfa"]
    elif "refund" in text:
        state["required_terms"] = ["refund", "canceling"]
        state["queries"] = ["invoice refund"]
    elif "escrow" in text:
        state["required_terms"] = ["sso", "escrow"]
        state["queries"] = ["sso escrow"]
    else:
        state["required_terms"] = ["billing"]
        state["queries"] = ["billing"]
    state["trace"].append("triage")
    return state

def retrieve(state):
    query = state["queries"].pop(0) if state["queries"] else ""
    words = query.lower().split()
    seen = {d["id"] for d in state["docs"]}
    for doc in CORPUS:
        body = doc["text"].lower()
        if any(w in body for w in words) and doc["id"] not in seen:
            state["docs"].append(doc)
            seen.add(doc["id"])
    state["trace"].append("retrieve")
    return state

def verify(state):
    combined = " ".join(d["text"].lower() for d in state["docs"])
    state["missing"] = [t for t in state["required_terms"] if t not in combined]
    state["trace"].append("verify")
    return state

def respond(state):
    ids = [d["id"] for d in state["docs"]]
    if not state["missing"]:
        state["status"] = "answered"
        state["answer"] = f"Cited {', '.join(ids)}"
    else:
        state["status"] = "escalated"
        state["answer"] = f"Missing {', '.join(state['missing'])}; cited {', '.join(ids)}"
    state["trace"].append("respond")
    return state

def next_edge(state):
    if not state["missing"]:
        return "respond"
    if state["retries"] >= state["max_retries"]:
        return "respond"
    missing_term = state["missing"][0]
    options = SYNONYMS.get(missing_term, SYNONYMS.get(missing_term.rstrip("ing"), []))
    if isinstance(options, str):
        options = [options]
    if state["retries"] < len(options):
        state["queries"].append(options[state["retries"]])
    else:
        state["queries"].append(missing_term)
    state["retries"] += 1
    return "retrieve"

NODES = {
    "triage": triage,
    "retrieve": retrieve,
    "verify": verify,
    "respond": respond,
}

def run_graph(ticket, max_retries=2):
    state = {
        "ticket": ticket,
        "queries": [],
        "required_terms": [],
        "docs": [],
        "missing": [],
        "retries": 0,
        "max_retries": max_retries,
        "status": "open",
        "answer": "",
        "trace": [],
    }
    node = "triage"
    while node != "END":
        state = NODES[node](state)
        if node == "triage":
            node = "retrieve"
        elif node == "retrieve":
            node = "verify"
        elif node == "verify":
            node = next_edge(state)
        else:
            node = "END"
    return state

tickets = [
    "How do I reset MFA?",
    "Can I get an invoice refund after canceling?",
    "Do you support hardware key escrow for SSO?",
]

visits_list = []
for i, t in enumerate(tickets, start=1):
    out = run_graph(t, max_retries=2)
    visits = len(out["trace"])
    visits_list.append(visits)
    bound = 4 + 2 * 2
    assert visits == 4 + 2 * out["retries"]
    assert visits <= bound
    print(f"T{i}: status={out['status']} retries={out['retries']} visits={visits} docs={[d['id'] for d in out['docs']]}")
    print(f"    trace={' -> '.join(out['trace'])}")
    print(f"    answer={out['answer']}")

print("total visits:", sum(visits_list))
print("mean visits:", round(sum(visits_list) / len(visits_list), 3))
print("max allowed visits (R=2):", 4 + 2 * 2)
```

Notice how `run_graph` owns the control flow while each node only transforms `state`. Changing the retry cap from 2 to 1 affects one parameter without editing any node function.

## Where this shows up in LLMs

Production support assistants, research pipelines, and coding agents often use graph-based orchestration runtimes to keep tool calls predictable. Storing the entire workflow state in one serialisable dictionary also makes checkpointing, tracing, and human review straightforward, because every node boundary produces a clean snapshot you can save or replay.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the four-node graph, which node is followed by a conditional edge?",
      "options": ["triage", "retrieve", "verify", "respond"],
      "answer": 2,
      "explain": "Only verify chooses between looping back to retrieve or continuing to respond. triage always moves to retrieve, retrieve always moves to verify, and respond always ends the run."
    },
    {
      "q": "If the retry cap R is raised from 2 to 4, what is the maximum number of node visits in one run?",
      "options": ["8", "10", "12", "6"],
      "answer": 2,
      "explain": "The bound is V = 4 + 2R. With R = 4, that gives 4 + 8 = 12 visits. The value 8 is the cap for R = 2, and 10 adds only 1 per retry instead of 2."
    },
    {
      "q": "In the worked example, why does T3 end with status 'escalated' while citing D4?",
      "options": [
        "The retrieve node threw a runtime exception",
        "Neither synonym matched a document before the retry cap of 2 was reached, so the router routed to respond",
        "D4 was deleted by the deduplication check",
        "The triage node skipped T3"
      ],
      "answer": 1,
      "explain": "D4 matched 'sso', but 'escrow' was still missing after trying 'backup' and 'recovery'. Once retries hit max_retries, the router exited to respond and reported the missing term alongside D4."
    },
    {
      "q": "Why should the graph pass a single state dictionary between nodes instead of letting nodes call each other directly?",
      "options": [
        "Direct calls are forbidden in Python",
        "A dictionary makes the corpus larger automatically",
        "It prevents any retry loop from ever running",
        "It keeps routing explicit in one place and gives a clean snapshot at every step boundary"
      ],
      "answer": 3,
      "explain": "Centralising edges makes retries and exit caps easy to see and test, and each node boundary holds the full state for logging or saving. Python allows direct calls, and loops still run through the router."
    }
  ]
}
```
