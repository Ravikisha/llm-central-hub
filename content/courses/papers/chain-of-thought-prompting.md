---
title: "Chain-of-Thought Prompting"
summary: "Wei et al. (2022) showed that adding short intermediate reasoning steps to few-shot prompts unlocks multi-step reasoning in sufficiently large language models."
---

Wei, Wang, Schuurmans, Bosma, Ichter, Xia, Chi, Le and Zhou, "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models" (2022). Standard few-shot prompting works well on classification and simple lookup, yet even huge language models stumble on multi-step arithmetic and logic word problems when asked for an answer immediately. This paper showed that simply demonstrating the reasoning steps inside the prompt unlocks much stronger performance at scale.

## The problem

An autoregressive transformer spends roughly the same amount of compute generating each token. When a prompt asks a math word problem and immediately expects the final number, the model has to perform every intermediate calculation in a single forward pass before emitting the very first answer token.

Fine-tuning on annotated rationales helps, but writing thousands of step-by-step explanations is expensive. The authors asked whether a few hand-written examples with short reasoning traces could guide a frozen model to break problems down on its own.

## The contribution

The paper introduced **chain-of-thought prompting**: instead of formatting each few-shot exemplar as `(question, answer)`, format it as `(question, chain of thought, answer)`. The chain of thought is a sequence of natural-language intermediate steps that lead from the question to the final result.

The paper reports two notable patterns across arithmetic, commonsense and symbolic reasoning tasks:

- No gradient updates or extra training datasets are needed; a handful of well-chosen exemplars suffice.
- The gain is strongly scale-dependent (emergent with model size): large models show big improvements, while small models often generate fluent yet wrong chains and perform no better than direct prompting.

## The method

Compare the two prompting paths from left to right. Both use a frozen language model and the same number of few-shot exemplars. The only difference is the intermediate text written between the question and the final answer.

```mermaid
flowchart LR
    Q["New question"] --> S["Standard few-shot prompt"]
    S --> DA["Direct answer (single forward pass)"]
    Q --> C["Chain-of-thought few-shot prompt"]
    C --> R1["Step 1: intermediate result"]
    R1 --> R2["Step 2: next result"]
    R2 --> CA["Final answer"]
```

When the model writes out intermediate steps $r_1, r_2, \dots, r_m$ before answering $a$, it changes the distribution it must predict. Instead of learning $P(a \mid q)$ in one jump, it factors generation sequentially:

$$
P(r_1, \dots, r_m, a \mid q) = P(r_1 \mid q) \cdot \left(\prod_{i=2}^{m} P(r_i \mid q, r_{<i})\right) \cdot P(a \mid q, r_1, \dots, r_m)
$$

Here $q$ is the question, $r_i$ is the $i$-th intermediate reasoning step, $r_{<i}$ means all earlier steps, and $a$ is the final answer. Each step lets the model allocate another forward pass of compute and attend back to concrete numbers it already wrote down.

## The worked example

Consider a simple illustrative word problem: *"Maya has 6 notebooks. She buys 3 packs of 4 notebooks each, then gives 5 away. How many does she have?"*

Under standard prompting, the model must jump directly to `13`. Under chain-of-thought prompting, it writes three short steps:

1. `3 * 4 = 12` notebooks bought.
2. `6 + 12 = 18` notebooks in total.
3. `18 - 5 = 13` notebooks left.

Now test the probability tradeoff with **illustrative** accuracy numbers. Suppose a large model gets the direct single-step jump right with probability `0.42`. Suppose that after decomposing the problem, its three per-step accuracies are `0.90`, `0.85` and `0.88`. The joint probability of completing all three steps without error is:

$$
0.90 \times 0.85 \times 0.88 = 0.673
$$

That is a `1.603x` higher probability of reaching the right answer (`0.673` versus `0.42`).

When does a 3-step chain break even with direct accuracy `0.42`? Solve $p^3 = 0.42$, which gives $p = 0.42^{1/3} = 0.749$. This explains why smaller models can actually get worse with chain-of-thought: if a small model only gets `0.65` per step, its 3-step joint accuracy drops to $0.65^3 = 0.275$, below the direct guess of `0.42`.

Finally, check the prompt token overhead with illustrative lengths (`25` tokens per question, `5` per direct answer, `45` per reasoning chain plus answer) across `8` few-shot exemplars plus one test question:

| Prompt format | Tokens per shot | Total prompt tokens (8 shots + query) | Ratio |
|---|---|---|---|
| Standard direct | 30 | 265 | 1.000x |
| Chain-of-thought | 70 | 585 | 2.208x |

That is `320` extra input tokens before the model even begins generating the test-time reasoning trace.

## Try it in Python

This script reproduces the joint probability comparison, the break-even threshold, the small-model failure case and the prompt token budget.

```python
import numpy as np

p_direct = 0.42
step_probs = np.array([0.90, 0.85, 0.88])
p_cot = float(np.prod(step_probs))
break_even_3 = p_direct ** (1.0 / 3.0)

print("direct answer prob:", round(p_direct, 3))
print("step probs:", step_probs.tolist())
print("CoT joint prob (product):", round(p_cot, 3))
print("gain ratio (CoT / direct):", round(p_cot / p_direct, 3))
print("3-step break-even per-step prob:", round(break_even_3, 3))

small_steps = np.array([0.65, 0.65, 0.65])
print("small model 3-step CoT prob (0.65 each):", round(float(np.prod(small_steps)), 3))

n_shots = 8
question_tokens = 25
direct_answer_tokens = 5
cot_reasoning_tokens = 45
direct_total = n_shots * (question_tokens + direct_answer_tokens) + question_tokens
cot_total = n_shots * (question_tokens + cot_reasoning_tokens) + question_tokens

print("8-shot direct prompt tokens:", direct_total)
print("8-shot CoT prompt tokens:", cot_total)
print("extra tokens for CoT:", cot_total - direct_total)
print("prompt length ratio:", round(cot_total / direct_total, 3))
```

## What to reproduce

To test the effect across model sizes without large compute:

1. **Pick a small benchmark.** Take 50 to 100 multi-step arithmetic word problems and hold out 8 exemplars for prompting.
2. **Write matched prompts.** Use the exact same 8 questions in both the standard prompt (answer only) and the chain-of-thought prompt (short step-by-step arithmetic plus final answer).
3. **Evaluate across scales.** Run greedy decoding on at least two sizes of an open pretrained model family.
4. **Audit error types.** Categorize wrong outputs into arithmetic mistakes, skipped steps, or formatting errors so you can see where the chain breaks.

## Where the paper stops

A fluent chain of thought does not guarantee correct reasoning. Models can write plausible-looking steps that contain a subtle arithmetic slip or hallucinate an irrelevant equation, yet still arrive at the right answer by luck or the wrong answer with confidence.

The method also adds real inference cost. Both the few-shot prompt and the generated output are longer, which increases latency and token cost on every query. And as noted above, plain chain-of-thought prompting helps only once the base model is strong enough for individual step accuracy to stay above the break-even point.

### Where this shows up in LLMs

Writing intermediate steps before committing to an answer became a core building block of modern LLM reasoning. Follow-up methods sample multiple chains and take a majority vote, verify steps automatically, or train models explicitly with reinforcement learning to produce useful reasoning traces before replying.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why can chain-of-thought prompting help a large model solve a multi-step math problem?",
      "options": [
        "It adds extra parameters to the transformer at test time",
        "It lets the model spend extra forward passes writing intermediate values it can attend to before committing to the final answer",
        "It converts the transformer into a symbolic calculator",
        "It skips the attention layers during arithmetic"
      ],
      "answer": 1,
      "explain": "Each generated reasoning token triggers a new forward pass and puts an intermediate number into the context, reducing the work required inside one single prediction step."
    },
    {
      "q": "In the worked example where direct accuracy is 0.42, roughly what uniform per-step accuracy must a 3-step chain exceed to beat direct prompting?",
      "options": [
        "0.420",
        "0.500",
        "0.650",
        "0.749"
      ],
      "answer": 3,
      "explain": "Because errors compound multiplicatively, three independent steps must satisfy p^3 > 0.42. The cube root of 0.42 is about 0.749."
    },
    {
      "q": "What did Wei et al. (2022) observe when testing chain-of-thought prompting on smaller language models?",
      "options": [
        "It matched the accuracy of the largest models immediately",
        "It used fewer tokens than direct prompting",
        "It often produced fluent but faulty reasoning and gave little or negative gain",
        "It worked only on image tasks"
      ],
      "answer": 2,
      "explain": "Chain-of-thought gains emerged with scale. Smaller models frequently slipped on intermediate steps, hurting final accuracy."
    },
    {
      "q": "What is one direct operational cost of chain-of-thought prompting compared with direct prompting?",
      "options": [
        "Longer prompts and longer generated outputs increase token usage and latency",
        "It requires retraining the tokenizer for each question",
        "It disables greedy decoding",
        "It prevents batching queries"
      ],
      "answer": 0,
      "explain": "Including intermediate reasoning steps in both few-shot exemplars and model outputs uses significantly more tokens per request."
    }
  ]
}
```
