---
title: "Project: build a chat token budget manager"
summary: "Pack, truncate and summarise chat history to fit a strict token budget, then verify the budget invariant and role rules with assertions."
---

Every language model works inside a fixed context window. A chat request has to fit the system prompt, the conversation history, and a reserved allowance for the model's reply all inside that ceiling. Letting prompts grow unchecked either triggers hard API errors or forces naive truncation that deletes the system instructions or the user's latest question.

In this project you build a deterministic chat token budget manager in plain Python. It preserves the system prompt, keeps the newest turns, compresses dropped older turns into a short summary, and enforces the hard token limit across edge cases.

## What you will build

A self-contained token budget manager with zero external dependencies. It provides `count_tokens`, `message_tokens`, `total_tokens`, `truncate_text`, `summarise_turns`, and `fit_to_budget`. The core invariant is simple: for every valid budget, the packed messages plus the reserved reply allowance never exceed `max_tokens`.

Production LLM chat apps run a version of this logic before every model call. Real deployments swap the whitespace token counter here for the model's actual subword tokenizer and often replace the keyword summary with a short LLM-generated recap, yet the accounting, reservation, and invariant tests remain identical.

## The design

The manager computes the input budget first, keeps the system message fixed, checks whether the full conversation already fits, and only drops and summarises older turns when it must.

```mermaid
flowchart LR
    M["full chat messages"] --> S["separate system message"]
    S --> CHK{"fits in input budget?"}
    CHK -->|yes| OUT["return unchanged"]
    CHK -->|no| RES["reserve summary_budget"]
    RES --> TAIL["walk turns newest-first"]
    TAIL --> DROP["dropped older turns"]
    TAIL --> KEEP["kept recent turns"]
    DROP --> SUM["deterministic keyword summary"]
    SUM --> PACK["system + summary + kept"]
    KEEP --> PACK
    PACK --> INV["assert total <= input budget"]
```

Reserving `summary_budget` before scanning from the newest turn lets the packer run in a single backward pass. Separating the input budget from the reply reserve stops a long prompt from starving the assistant of room to answer.

## Step by step

1. **Compute the input budget.** Subtract the reply reserve from the context limit:
   $$B_{\text{in}} = B_{\text{max}} - B_{\text{reply}}$$
   Here $B_{\text{max}}$ is the model context window, $B_{\text{reply}}$ is the allowance reserved for the reply, and $B_{\text{in}}$ is the ceiling for packed prompt messages. Raise a `ValueError` if $B_{\text{in}} \le 0$.
2. **Count tokens with framing overhead.** Real chat formats add delimiter and role tokens around every message. Model each message's cost as:
   $$\text{cost}(m) = \text{words}(m) + O$$
   with fixed overhead $O = 4$ tokens per message.
3. **Protect the system message.** Extract a leading message with `role == "system"` if present. If the system message alone exceeds $B_{\text{in}}$, raise a `ValueError` rather than silently deleting instructions.
4. **Fast path.** If the system message plus all conversation turns already fit inside $B_{\text{in}}$, return them unchanged with no summary added.
5. **Keep the newest turns.** When trimming is needed, reserve `summary_budget` (only if enough room remains for both the summary and at least one tiny turn). Walk the turns backwards and keep each turn while its cost fits in the remaining allowance. If even the single latest turn is too long, truncate its words from the end so it fits.
6. **Summarise dropped turns.** Extract unique non-stop-word tokens from the dropped turns in order, prefix with `"Earlier:"`, and cap the summary so its total cost (including overhead) stays inside the remaining room.
7. **Assert the invariant.** Before returning `[system, summary] + kept`, check that `total_tokens(packed) <= B_in`.

## The worked example

Take an illustrative six-message chat with `max_tokens = 60`, `reply_reserve = 10`, `summary_budget = 14`, and per-message overhead $O = 4$. The input budget is $B_{\text{in}} = 60 - 10 = 50$ tokens.

| Index | Role | Content | Words | Cost (+4) |
| --- | --- | --- | --- | --- |
| 0 | system | You are concise. | 3 | 7 |
| 1 | user | My name is Maya and I use Linux. | 8 | 12 |
| 2 | assistant | Got it, Maya. Linux noted. | 5 | 9 |
| 3 | user | My project uses Python and SQLite. | 6 | 10 |
| 4 | assistant | SQLite works well for local Python tools. | 7 | 11 |
| 5 | user | How do I index a table? | 6 | 10 |

The full conversation costs $7 + 12 + 9 + 10 + 11 + 10 = 59$ tokens, which is 9 tokens over the input budget of 50.

1. **System message.** Index 0 takes 7 tokens, leaving $50 - 7 = 43$.
2. **Reserve summary space.** Since $43 \ge 14 + 4 + 1$, reserve 14 tokens for the summary, leaving $43 - 14 = 29$ tokens for recent turns.
3. **Walk backwards.** Turn 5 costs 10 (total 10, fits). Turn 4 costs 11 (total 21, fits). Turn 3 costs 10 (total 31, exceeds 29, stop). So turns 4 and 5 are kept (21 tokens) and turns 1, 2, and 3 are dropped (31 tokens).
4. **Build summary.** The cap is $\min(14,\ 50 - 7 - 21) = 14$ tokens, allowing up to 10 content words. Stripping stop words and duplicates from turns 1, 2, and 3 yields `name`, `Maya`, `Linux`, `project`, `Python`, and `SQLite`. Prefixing with `Earlier:` produces a 7-word summary costing $7 + 4 = 11$ tokens.
5. **Final total.** System (7) + summary (11) + turn 4 (11) + turn 5 (10) = **39 tokens**. With a full 10-token reply, the request uses 49 tokens, safely inside `max_tokens = 60` while keeping all four key facts (`Maya`, `Linux`, `Python`, `SQLite`).

## The code

Run the block below. It packs the worked example, prints every count, checks already-fitting chats, tests single-message truncation and invalid budgets, and verifies the budget invariant across a 20-turn conversation at multiple limits.

```python
OVERHEAD = 4
STOP_WORDS = {
    "my", "is", "and", "i", "use", "uses", "it", "the", "a", "an",
    "to", "for", "of", "in", "on", "are", "got", "noted",
}

def count_tokens(text):
    return len(text.split())

def message_tokens(msg):
    return count_tokens(msg["content"]) + OVERHEAD

def total_tokens(messages):
    return sum(message_tokens(m) for m in messages)

def truncate_text(text, max_words):
    if max_words <= 0:
        return ""
    return " ".join(text.split()[:max_words])

def summarise_turns(dropped, max_content_tokens):
    if max_content_tokens <= 0:
        return ""
    if max_content_tokens == 1:
        return "Earlier:"
    seen = set()
    keywords = []
    for msg in dropped:
        for raw in msg["content"].split():
            cleaned = raw.strip(".,?!:;\"'()")
            key = cleaned.lower()
            if cleaned and key not in STOP_WORDS and key not in seen:
                seen.add(key)
                keywords.append(cleaned)
    chosen = keywords[: max_content_tokens - 1]
    return " ".join(["Earlier:"] + chosen) if chosen else ""

def fit_to_budget(messages, max_tokens, reply_reserve, summary_budget=14):
    input_budget = max_tokens - reply_reserve
    if input_budget <= 0:
        raise ValueError("reply_reserve must be smaller than max_tokens")

    if messages and messages[0]["role"] == "system":
        system_msgs = [dict(messages[0])]
        turns = [dict(m) for m in messages[1:]]
    else:
        system_msgs = []
        turns = [dict(m) for m in messages]

    system_used = total_tokens(system_msgs)
    if system_used > input_budget:
        raise ValueError("system message exceeds input budget")

    if system_used + total_tokens(turns) <= input_budget:
        return system_msgs + turns

    room = input_budget - system_used
    reserve = summary_budget if room >= summary_budget + OVERHEAD + 1 else 0
    available = room - reserve

    kept = []
    used = 0
    split_idx = len(turns)
    for i in range(len(turns) - 1, -1, -1):
        cost = message_tokens(turns[i])
        if used + cost <= available:
            kept.append(turns[i])
            used += cost
            split_idx = i
        else:
            break
    kept.reverse()
    dropped = turns[:split_idx]

    if not kept and turns:
        newest = dict(turns[-1])
        if available >= OVERHEAD:
            newest["content"] = truncate_text(newest["content"], available - OVERHEAD)
            kept = [newest]
            dropped = turns[:-1]

    remaining = input_budget - system_used - total_tokens(kept)
    summary_cap = min(summary_budget, remaining)
    packed = list(system_msgs)
    if dropped and summary_cap > OVERHEAD:
        summary_text = summarise_turns(dropped, summary_cap - OVERHEAD)
        if summary_text:
            packed.append({"role": "system", "content": summary_text})
    packed.extend(kept)

    assert total_tokens(packed) <= input_budget
    return packed

# 1. Worked example
chat = [
    {"role": "system", "content": "You are concise."},
    {"role": "user", "content": "My name is Maya and I use Linux."},
    {"role": "assistant", "content": "Got it, Maya. Linux noted."},
    {"role": "user", "content": "My project uses Python and SQLite."},
    {"role": "assistant", "content": "SQLite works well for local Python tools."},
    {"role": "user", "content": "How do I index a table?"},
]

orig_cost = total_tokens(chat)
packed = fit_to_budget(chat, max_tokens=60, reply_reserve=10, summary_budget=14)
packed_cost = total_tokens(packed)
print("original tokens:", orig_cost)
print("packed tokens:  ", packed_cost, "of input budget", 60 - 10)
for m in packed:
    print(f"  [{m['role']}] ({message_tokens(m)}): {m['content']}")

# Tests on worked example
assert orig_cost == 59
assert packed_cost == 39
assert packed_cost <= 50
assert packed[0] == chat[0]
assert packed[-1] == chat[-1]
summary_content = packed[1]["content"]
for fact in ("Maya", "Linux", "Python", "SQLite"):
    assert fact in summary_content

# Fast path: generous budget leaves messages unchanged
unchanged = fit_to_budget(chat, max_tokens=100, reply_reserve=10)
assert unchanged == chat

# Oversized single user message is truncated to fit
big_chat = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": " ".join(["word"] * 40)},
]
big_packed = fit_to_budget(big_chat, max_tokens=25, reply_reserve=5, summary_budget=14)
assert total_tokens(big_packed) == 20
assert big_packed[0] == big_chat[0]

# Long 20-turn conversation across tight and roomy budgets
long_chat = [{"role": "system", "content": "Helpful assistant."}]
for turn in range(1, 21):
    role = "user" if turn % 2 == 1 else "assistant"
    long_chat.append({"role": role, "content": f"Turn {turn} discusses topic{turn} and detail{turn}."})
for max_tok, reserve in ((40, 10), (60, 12), (120, 20)):
    res = fit_to_budget(long_chat, max_tokens=max_tok, reply_reserve=reserve)
    assert total_tokens(res) <= max_tok - reserve
    assert res[0] == long_chat[0]

# Error handling tests
for bad_args in (
    (chat, 10, 10),   # zero input budget
    (chat, 15, 10),   # system message (7) > input budget (5)
):
    try:
        fit_to_budget(*bad_args)
        assert False, "expected ValueError"
    except ValueError:
        pass

print("all tests passed")
```

Notice the invariant inside `fit_to_budget` itself. Checking `total_tokens(packed) <= input_budget` right before returning catches accounting bugs immediately during development rather than in production requests.

## Extend it

1. Swap `count_tokens` for a real subword or BPE tokenizer and measure how much the exact token count diverges from whitespace word counts on code-heavy prompts.
2. Add support for pinned messages (for example, tool definitions or user-selected facts) that stay protected alongside the system prompt during eviction.
3. Replace `summarise_turns` with a rolling summary that preserves the previous summary message when new turns age out instead of recomputing from raw dropped turns.

## Where this shows up in LLMs

Chat applications and agent backends enforce strict token budgets before every model call so system prompts, tool outputs, and recent turns fit inside the context window without silent truncation. Counting tokens accurately and trimming lower-priority history also controls latency and per-request serving cost.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does fit_to_budget subtract reply_reserve from max_tokens before packing the prompt?",
      "options": [
        "To reserve space inside the context window so the assistant still has room to generate its answer",
        "To reduce the per-message overhead from 4 to 0",
        "To allow the system prompt to exceed max_tokens",
        "To make summaries longer than the original chat"
      ],
      "answer": 0,
      "explain": "Context limits cover both input tokens and generated output tokens. Subtracting reply_reserve guarantees the packed prompt leaves room for the reply."
    },
    {
      "q": "In the worked example (max_tokens = 60, reply_reserve = 10, summary_budget = 14), why was turn 3 dropped even though the final packed total was only 39 tokens?",
      "options": [
        "Turn 3 was an assistant message, and assistant messages are always dropped",
        "The manager reserved the full 14-token summary_budget upfront before scanning backwards, leaving 29 tokens for recent turns",
        "Turn 3 exceeded max_tokens by itself",
        "Turn 3 contained a stop word"
      ],
      "answer": 1,
      "explain": "Reserving 14 tokens upfront left 50 - 7 - 14 = 29 tokens for recent turns. Turns 5 and 4 used 21, and adding turn 3 (10) would have reached 31 > 29, so the single-pass scan stopped."
    },
    {
      "q": "What should happen when the system message alone costs more than max_tokens - reply_reserve?",
      "options": [
        "Delete the system message silently and send the user turns",
        "Ignore reply_reserve and send a negative budget",
        "Return an empty list of messages",
        "Raise a ValueError so the caller can fix the instructions or raise the budget"
      ],
      "answer": 3,
      "explain": "Silently dropping system instructions breaks application behavior. Raising a ValueError surfaces the configuration mistake immediately."
    },
    {
      "q": "Why does message_tokens add a fixed overhead of 4 tokens to every message?",
      "options": [
        "Python strings always take 4 extra bytes",
        "Stop words always cost 4 tokens",
        "Chat templates wrap each message with role and delimiter tokens that count toward the context window",
        "It forces the summary to be at least 4 words long"
      ],
      "answer": 2,
      "explain": "Chat APIs serialize each message with special framing tokens for role boundaries. Counting only content words would underestimate the real prompt length, especially across many short turns."
    }
  ]
}
```
