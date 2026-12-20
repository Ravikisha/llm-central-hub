---
title: "Agent memory stores"
summary: "Agents split memory across short-term context, rolling summaries and vector stores, using eviction rules like least recently used under token budgets."
---

An agent cannot keep every message, tool response and document inside the prompt forever. Context windows have hard limits, latency grows with prompt length, and old noise crowds out current facts. Memory stores solve this by splitting information into tiers with different lifetimes and by using an explicit eviction rule when the active budget fills up.

Read the diagram from top to bottom. Incoming items enter the short-term context first. When an addition would exceed the token budget, an eviction policy removes the least recently used entry so it can be compressed into a summary or indexed in long-term storage instead of vanishing silently.

```mermaid
flowchart TB
    U["New message or tool output"] --> ST["Short-term context (2000 tokens)"]
    ST --> CHK{"Fits in budget?"}
    CHK -- yes --> M["Model prompt"]
    CHK -- no --> EV["Evict LRU entry"]
    EV --> SUM["Rolling summary"]
    EV --> VEC["Long-term vector store"]
    SUM --> M
    VEC --> RET["Retrieve top matches"]
    RET --> M
```

## Three storage tiers

**Short-term context.** This is the exact set of entries sent to the model on the current call. It keeps full wording, numbers and code intact, with no compression loss. Because every token competes for the same budget, it must stay small and selective.

**Rolling summaries.** When older turns leave the short-term window, a shorter summary can preserve the gist: decisions made, open questions and key conclusions. Summaries save tokens at the cost of detail. Exact identifiers, error codes and raw figures can get dropped unless they are stored verbatim elsewhere.

**Long-term vector memory.** Entries that may matter later, even in a future session, are embedded and written to a searchable store. On each new step, the agent retrieves only the few entries that best match the current query. That lets memory grow far beyond the prompt limit without paying to send everything on every call.

## Eviction policies

When short-term context exceeds its token budget, something has to leave. Three simple policies cover most designs.

- **FIFO (first in, first out)** drops the oldest inserted entry. It is trivial to build, but it can evict an entry that the agent is still actively reading.
- **LRU (least recently used)** tracks when each entry was last read or written, and drops the entry that has gone untouched the longest. Frequently referenced entries stay warm in the context.
- **Pinned plus LRU** marks critical items (such as safety instructions or the user's goal) as non-evictable, and applies LRU only to the remaining entries.

Choosing an eviction policy also means deciding what happens to evicted items. Dropping them outright is safe only for disposable scratch text. Important facts should be summarized or written to the vector store before they leave the buffer.

### Measuring token budgets accurately

Word counts are only a rough stand-in for tokens, and punctuation, JSON braces and code identifiers inflate token usage faster than plain prose. Measure each entry with the same tokenizer the model uses before adding it to the buffer, and keep headroom for the model's reply. A hard budget that ignores the output reserve causes sudden truncation right when the agent tries to answer. In practice, leaving 15% to 25% of the window free for reasoning and tool arguments prevents most overflow errors.

## The worked example

Give the short-term context a strict budget of **2000 tokens** and apply a plain **LRU eviction policy** (no pinning yet, so we can see its blind spot). All entry sizes below are illustrative.

Order entries from least recently used (left) to most recently used (right). Reading an entry moves it to the right. Inserting a new entry evicts from the left until the total fits within 2000 tokens.

| Step | Event | Evicted | Tokens used / 2000 | Order (LRU to MRU) |
|---|---|---|---|---|
| 1 | insert `sys_rules` (400) | none | 400 | `sys_rules` |
| 2 | insert `user_goal` (350) | none | 750 | `sys_rules`, `user_goal` |
| 3 | insert `tool_docs` (600) | none | 1350 | `sys_rules`, `user_goal`, `tool_docs` |
| 4 | insert `search_a` (500) | none | 1850 | `sys_rules`, `user_goal`, `tool_docs`, `search_a` |
| 5 | read `sys_rules` | none | 1850 | `user_goal`, `tool_docs`, `search_a`, `sys_rules` |
| 6 | insert `search_b` (450) | `user_goal` (350) | 1950 | `tool_docs`, `search_a`, `sys_rules`, `search_b` |
| 7 | insert `draft_v1` (700) | `tool_docs` (600), `search_a` (500) | 1550 | `sys_rules`, `search_b`, `draft_v1` |
| 8 | read `search_b` | none | 1550 | `sys_rules`, `draft_v1`, `search_b` |

Step 6 shows how LRU differs from FIFO. Because `sys_rules` was re-read at step 5, it moved to the most recently used end. When `search_b` (450 tokens) pushed the total from 1850 to 2300, LRU evicted `user_goal` (350 tokens) instead of `sys_rules`, dropping the total to $1850 - 350 + 450 = 1950$.

Step 7 shows multi-entry eviction. Inserting `draft_v1` (700 tokens) would require $1950 + 700 = 2650$ tokens. Removing `tool_docs` (600) leaves $1350 + 700 = 2050$, which is still 50 tokens over budget. A second eviction removes `search_a` (500), landing at $850 + 700 = 1550$ tokens.

Notice the flaw in unpinned LRU: `user_goal` was evicted at step 6 simply because it had not been re-read recently. Real systems fix that by pinning the system prompt and goal, or by writing evicted entries into the rolling summary and vector store.

Across the whole trace, 3000 tokens were inserted and $350 + 600 + 500 = 1450$ tokens were evicted, leaving $3000 - 1450 = 1550$ tokens in the active context.

## Code

Python's `OrderedDict` implements an exact LRU cache in a few lines: `move_to_end` refreshes an entry on read, and `popitem(last=False)` evicts the least recently used entry.

```python
from collections import OrderedDict

class LRUMemory:
    def __init__(self, budget):
        self.budget = budget
        self.used = 0
        self.entries = OrderedDict()  # front = LRU, back = MRU
        self.archived = []

    def read(self, key):
        if key not in self.entries:
            raise KeyError(key)
        self.entries.move_to_end(key)
        return []

    def insert(self, key, tokens):
        if tokens > self.budget:
            raise ValueError(f"{key} exceeds budget of {self.budget}")
        evicted = []
        if key in self.entries:
            self.used -= self.entries.pop(key)
        while self.used + tokens > self.budget:
            old_key, old_tokens = self.entries.popitem(last=False)
            self.used -= old_tokens
            evicted.append((old_key, old_tokens))
            self.archived.append((old_key, old_tokens))
        self.entries[key] = tokens
        self.used += tokens
        return evicted

mem = LRUMemory(budget=2000)
events = [
    ("insert", "sys_rules", 400),
    ("insert", "user_goal", 350),
    ("insert", "tool_docs", 600),
    ("insert", "search_a", 500),
    ("read", "sys_rules", 0),
    ("insert", "search_b", 450),
    ("insert", "draft_v1", 700),
    ("read", "search_b", 0),
]

total_inserted = 0
for step, (op, key, tokens) in enumerate(events, start=1):
    if op == "insert":
        evicted = mem.insert(key, tokens)
        total_inserted += tokens
    else:
        evicted = mem.read(key)
    order = list(mem.entries.keys())
    print(f"step {step} {op} {key}: evicted={evicted} used={mem.used} order={order}")

total_evicted = sum(t for _, t in mem.archived)
print("total_inserted:", total_inserted)
print("total_evicted:", total_evicted)
print("remaining:", mem.used)
```

Expected output:

```text
step 1 insert sys_rules: evicted=[] used=400 order=['sys_rules']
step 2 insert user_goal: evicted=[] used=750 order=['sys_rules', 'user_goal']
step 3 insert tool_docs: evicted=[] used=1350 order=['sys_rules', 'user_goal', 'tool_docs']
step 4 insert search_a: evicted=[] used=1850 order=['sys_rules', 'user_goal', 'tool_docs', 'search_a']
step 5 read sys_rules: evicted=[] used=1850 order=['user_goal', 'tool_docs', 'search_a', 'sys_rules']
step 6 insert search_b: evicted=[('user_goal', 350)] used=1950 order=['tool_docs', 'search_a', 'sys_rules', 'search_b']
step 7 insert draft_v1: evicted=[('tool_docs', 600), ('search_a', 500)] used=1550 order=['sys_rules', 'search_b', 'draft_v1']
step 8 read search_b: evicted=[] used=1550 order=['sys_rules', 'draft_v1', 'search_b']
total_inserted: 3000
total_evicted: 1450
remaining: 1550
```

## Where this shows up in LLMs

Long-running coding and research agents combine all three tiers. They pin core instructions inside the short-term buffer, roll older tool traces into concise summaries, and write durable facts to a vector store for later retrieval. Treating the context window as a budgeted cache turns token management from ad-hoc truncation into a clear policy you can inspect and test.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why are rolling summaries paired with a vector store instead of replacing long-term memory completely?",
      "options": [
        "Vector stores cannot store text shorter than 500 tokens",
        "Rolling summaries stay inside the prompt without needing any token budget",
        "Summaries drop exact details like codes and raw figures, while a vector store can retrieve the original entries later",
        "Summaries run slower than re-reading the entire transcript"
      ],
      "answer": 2,
      "explain": "Compression saves space at the cost of precision. Indexing evicted items in a vector store lets the agent pull back exact passages when a later step needs them."
    },
    {
      "q": "In the worked example, why is user_goal evicted at step 6 instead of sys_rules?",
      "options": [
        "Because sys_rules is smaller than user_goal",
        "Because step 5 read sys_rules, making user_goal the least recently used entry",
        "Because LRU always drops the second entry in the buffer",
        "Because sys_rules is marked as pinned in LRUMemory"
      ],
      "answer": 1,
      "explain": "LRUMemory has no pinning. Step 5 calls move_to_end on sys_rules, moving it to the MRU position and leaving user_goal at the LRU front."
    },
    {
      "q": "Why does inserting draft_v1 at step 7 evict two entries instead of one?",
      "options": [
        "Evicting only tool_docs leaves 2050 tokens, which is still 50 tokens over the 2000-token budget",
        "LRU always evicts pairs of entries whenever an insert overflows",
        "search_a expired because it was inserted at step 4",
        "draft_v1 requires double its token count during insertion"
      ],
      "answer": 0,
      "explain": "Before step 7, 1950 tokens are used. Adding 700 reaches 2650. Dropping tool_docs (600) gives 2050, still over 2000, so search_a (500) must also leave, yielding 1550."
    },
    {
      "q": "Which change best fixes the blind spot shown at step 6, where the user's goal gets evicted?",
      "options": [
        "Switch from LRU to FIFO",
        "Remove the token budget entirely",
        "Clear the context whenever it passes half the budget",
        "Pin critical entries such as system rules and the user goal so eviction skips them"
      ],
      "answer": 3,
      "explain": "FIFO would have evicted sys_rules even earlier. Pinning keeps essential instructions in view while LRU manages disposable working entries."
    }
  ]
}
```
