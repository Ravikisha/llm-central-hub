---
title: "ReAct: Synergizing Reasoning and Acting in Language Models"
summary: "Yao et al. (2022) interleaved natural-language thoughts with external tool actions so language models can ground plans in live observations."
---

Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models" (2022), introduced a prompting pattern that lets a language model alternate between internal reasoning and external actions. Instead of answering from memory alone or acting blindly without a plan, the model thinks, calls a tool, reads the observation and updates its next step.

## The problem

Prior prompting methods treated reasoning and acting separately. Chain-of-thought prompting (Wei et al., 2022) lets a model write intermediate reasoning steps, yet it stays closed off from the outside world. If it misses a fact, it can hallucinate a plausible statement and keep building on the error.

Action-only prompting sends commands straight to an external API or environment. That grounds outputs in real observations, yet without explicit reasoning steps the agent struggles to decompose multi-hop goals, track progress or recover when a query returns no match.

## The contribution

ReAct merges both behaviors inside a single interleaved loop. The paper expands the agent's action space to include free-form language thoughts:

- **Thoughts** update the model's working context without changing the outside world. They help decompose questions, track subgoals and synthesize observations.
- **Actions** query an external tool or act in an environment (for example, `Search`, `Lookup` or `Finish` over an encyclopedia API, or movement commands in a text environment).
- **Observations** return real feedback from the environment into the prompt so the next thought stays grounded.

The paper evaluates ReAct across knowledge-intensive tasks (multi-hop question answering and fact verification) and interactive decision-making benchmarks, and also tests combining ReAct with chain-of-thought fallback.

## The method

Read the loop from left to right. The model generates a thought and an action, an external environment executes the action and returns an observation, and the observation appends to the context before the next cycle begins.

```mermaid
flowchart LR
    Q["Question and prompt"] --> T["Thought t (internal plan)"]
    T --> A["Action t (tool call)"]
    A --> E{"Finish?"}
    E -- "Yes" --> F["Final answer"]
    E -- "No" --> ENV["External environment or tool"]
    ENV --> O["Observation t"]
    O --> T
```

Formally, suppose an environment offers discrete external actions $\mathcal{A}$ and natural language spans the space of thoughts $\mathcal{L}$. ReAct defines an augmented action space:

$$
\hat{\mathcal{A}} = \mathcal{A} \cup \mathcal{L}
$$

Here $\hat{\mathcal{A}}$ is the combined set of choices available to the policy at step $t$. The context $c_t$ stores the task description plus all previous actions, thoughts and observations:

$$
c_t = (o_1, \hat{a}_1, o_2, \hat{a}_2, \dots, o_{t-1}, \hat{a}_{t-1}, o_t)
$$

When $\hat{a}_t \in \mathcal{L}$ is a thought, the external environment does not change; the thought simply enriches $c_{t+1}$ for the model itself. When $\hat{a}_t \in \mathcal{A}$ is a real action, the environment executes it and produces a new observation $o_{t+1}$.

## The worked example

Trace an **illustrative** three-step ReAct loop over a tiny fictional encyclopedia. The question is: *"Which city hosts the library that holds the Amber Atlas?"*

- **Thought 1:** "I need to find which city holds the Amber Atlas. First, search for Amber Atlas."
- **Action 1:** `Search[Amber Atlas]`
- **Observation 1:** "The Amber Atlas is a rare nautical map preserved at Northgate Library."
- **Thought 2:** "The Amber Atlas is at Northgate Library. Next, search for Northgate Library."
- **Action 2:** `Search[Northgate Library]`
- **Observation 2:** "Northgate Library stands on the eastern pier of Alder Bay."
- **Thought 3:** "Northgate Library is in Alder Bay. I have the city, so I can finish."
- **Action 3:** `Finish[Alder Bay]`

Every entity hop is verified by a returned observation instead of guessed from parametric weights.

Now measure the token cost using **illustrative** fixed lengths: `240` base prompt tokens (instructions plus few-shot examples), `18` tokens per thought, `8` per action (`26` output tokens per turn) and `22` tokens per observation.

| Turn | Input tokens | Output tokens | Cumulative input (no cache) |
|---|---|---|---|
| 1 | 240 | 26 | 240 |
| 2 | 288 | 26 | 528 |
| 3 | 336 | 26 | 864 |

Because each turn re-sends the growing trace when prefix caching is absent, total input tokens reach `864` (`3.6x` a single 240-token chain-of-thought call). Total generated output is `78` tokens (`1.773x` an illustrative 44-token single-pass CoT reply). The final context holds `362` tokens, including `44` tokens of external observations (`2 * 22`).

## Try it in Python

This script runs the deterministic three-step loop against the fictional knowledge base and prints the exact token accounting table.

```python
KB = {
    "Amber Atlas": "The Amber Atlas is a rare nautical map preserved at Northgate Library.",
    "Northgate Library": "Northgate Library stands on the eastern pier of Alder Bay.",
    "Alder Bay": "Alder Bay is a coastal port city known for its foghorn tower.",
}

def search(entity):
    return KB.get(entity, "No matching entry found.")

steps = [
    ("I need to find which city holds the Amber Atlas. First, search for Amber Atlas.", ("Search", "Amber Atlas")),
    ("The Amber Atlas is at Northgate Library. Next, search for Northgate Library.", ("Search", "Northgate Library")),
    ("Northgate Library is in Alder Bay. I have the city, so I can finish.", ("Finish", "Alder Bay")),
]

print("Question: Which city hosts the library that holds the Amber Atlas?")
for t, (thought, (action, arg)) in enumerate(steps, start=1):
    print(f"Thought {t}: {thought}")
    print(f"Action {t}: {action}[{arg}]")
    if action == "Finish":
        print(f"Done -> Answer: {arg}")
        break
    print(f"Observation {t}: {search(arg)}")

base_prompt_tokens = 240
thought_tokens, action_tokens, obs_tokens = 18, 8, 22
uncached_input_total = 0
output_total = 0
history = 0
print("\nTurn | Input | Output | Cumulative input (no cache)")
for t in range(1, 4):
    inp = base_prompt_tokens + history
    out = thought_tokens + action_tokens
    uncached_input_total += inp
    output_total += out
    print(f"  {t}  | {inp:5d} | {out:6d} | {uncached_input_total:27d}")
    history += out + (obs_tokens if t < 3 else 0)

print("\ntotal uncached input:", uncached_input_total)
print("total output:", output_total)
print("final context size:", base_prompt_tokens + history)
print("ReAct / CoT input ratio:", round(uncached_input_total / 240, 3))
print("ReAct / CoT output ratio:", round(output_total / 44, 3))
print("observation tokens in history:", 2 * obs_tokens)
```

## What to reproduce

To test ReAct against reasoning-only and action-only baselines:

1. **Wrap a tiny tool.** Build a dictionary or local search index exposing `Search[query]` and `Finish[answer]`.
2. **Write three matched prompts.** Use the same few-shot questions for standard CoT (thoughts only), Act-only (actions and observations only) and ReAct (thoughts, actions and observations).
3. **Run the loop with a step cap.** Stop generation after each action string, execute the tool in Python, append the observation and cap total turns (for example, 6 steps).
4. **Audit failure modes.** Count hallucinations in CoT, stuck loops in Act-only and bad search queries in ReAct.

## Where the paper stops

ReAct depends heavily on the quality of the external tool and its returned observations. If a search query returns irrelevant text or fails to match an exact entity name, the model can stall in repetitive search loops.

The pattern also multiplies latency and token usage: every step requires a separate model call plus tool execution, and without prefix caching the input context grows across turns. Finally, prompting with fixed few-shot examples does not train the model to recover gracefully from long, noisy tool outputs.

### Where this shows up in LLMs

The Thought-Action-Observation cycle became the core architecture behind modern tool-using LLM agents. Many deployed systems now combine explicit tool-calling APIs, prefix caching to cut repeated prompt cost, and structured reasoning traces so models can query search engines, databases or code sandboxes reliably.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In ReAct's augmented action space A_hat = A union L, what happens when the model emits a thought from L?",
      "options": [
        "It executes a live API call against the environment",
        "It resets the conversation history to zero tokens",
        "It updates the model's context without changing the external environment",
        "It forces the loop to terminate immediately"
      ],
      "answer": 2,
      "explain": "Thoughts are internal reasoning traces in natural language. They stay inside the prompt context to guide later actions and do not alter external state."
    },
    {
      "q": "What main failure mode of pure chain-of-thought prompting does ReAct address?",
      "options": [
        "Hallucinating unverified facts because there is no access to external observations",
        "Running out of rotary embedding angles after ten tokens",
        "Being unable to multiply two matrices",
        "Generating outputs that are too short to read"
      ],
      "answer": 0,
      "explain": "Chain-of-thought reasons strictly inside the model's weights, so fabricated facts can cascade. ReAct pulls external observations into the context at each step."
    },
    {
      "q": "In the worked example (no prefix caching), why does Turn 3 send 336 input tokens when Turn 1 sent 240?",
      "options": [
        "Turn 3 switches to a larger vocabulary",
        "Every previous turn added 26 output tokens plus a 22-token observation (48 tokens per completed step)",
        "The base prompt doubles at every step",
        "The search tool deletes earlier thoughts"
      ],
      "answer": 1,
      "explain": "After two completed steps, the history adds 2 * (18 + 8 + 22) = 96 tokens to the 240-token base prompt, totaling 336 input tokens on Turn 3."
    },
    {
      "q": "What happens if an agent uses Act-only prompting (no thoughts) inside a multi-step tool loop?",
      "options": [
        "It automatically gains higher reasoning accuracy",
        "It eliminates all token cost",
        "It prevents observations from entering the prompt",
        "It struggles to plan subgoals, track state and recover from failed queries"
      ],
      "answer": 3,
      "explain": "Without explicit reasoning traces, the model has less scratchpad space to organize multi-hop plans or react intelligently when an observation surprises it."
    }
  ]
}
```
