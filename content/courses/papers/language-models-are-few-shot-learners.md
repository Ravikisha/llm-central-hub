---
title: "Language Models are Few-Shot Learners (GPT-3)"
summary: "Brown et al. (2020) showed that a sufficiently large autoregressive model can adapt to new tasks from prompt examples alone, with no gradient updates."
---

Brown, Mann, Ryder and colleagues, "Language Models are Few-Shot Learners" (2020). Until this paper, the standard way to solve a new NLP task was to pretrain a model on text and then fine-tune its weights on thousands of labeled examples for that task. This paper asked whether scaling a plain next-token predictor far enough lets you skip fine-tuning and specify the task directly inside the prompt.

## The problem

Fine-tuning works well when you have thousands of clean task examples, yet it carries real costs. Every new task requires its own labeled dataset, its own training run, and its own set of saved weights. Worse, models fine-tuned on a narrow dataset can exploit dataset artifacts and fail to generalize when the wording shifts.

In contrast, a human can often perform a new language task after reading one sentence of instructions or two examples. Traditional fine-tuning gave pretrained models no way to learn new tasks quickly without changing their parameters.

## The contribution

The authors trained GPT-3, a family of eight autoregressive decoder-only transformers ranging from 125 million to 175 billion parameters, with the largest model trained on 300 billion tokens and using a 2,048-token context window. Rather than updating weights on downstream tasks, they evaluated all tasks strictly through the text prompt:

- **Zero-shot:** a task description only, followed by the test input.
- **One-shot:** a task description, one example demonstration, and the test input.
- **Few-shot:** a task description, a small handful of examples that fit in the context window, and the test input.

The core empirical finding is that in-context learning performance rises sharply with model scale, often closing much of the gap with fine-tuned models on tasks that fit cleanly into text completion.

## The method

Read the diagram from left to right. All three evaluation modes feed text into the exact same frozen model weights. Nothing runs a backward pass. Only the prompt contents change.

```mermaid
flowchart LR
    Z["Zero-shot: instruction + query"] --> M["Frozen GPT-3 (no gradient updates)"]
    O["One-shot: instruction + 1 example + query"] --> M
    F["Few-shot: instruction + K examples + query"] --> M
    M --> P["Next-token probabilities"]
    P --> A["Generated or scored answer"]
```

Formally, for a task with description $T$, $K$ demonstrations $(x_1, y_1), \dots, (x_K, y_K)$, and test input $x$, the model predicts the answer $y$ by maximizing the conditional probability inside one forward pass:

$$
\hat{y} = \arg\max_{y \in \mathcal{Y}} \frac{1}{|y|} \sum_{t=1}^{|y|} \log P_{\theta}\!\left(y_t \mid T, x_1, y_1, \dots, x_K, y_K, x, y_{<t}\right)
$$

Here $\theta$ denotes the fixed pretrained parameters, $y_t$ is the $t$-th token of a candidate completion $y$, $|y|$ is its token length, and $\mathcal{Y}$ is the set of candidate answers (for multiple-choice or classification tasks). Dividing by $|y|$ compares average log-probability per token instead of raw sum, so longer valid answers are not unfairly penalized simply for containing more tokens.

## The worked example

Two calculations show how few-shot prompting behaves in practice. Both use illustrative numbers.

First, check how many demonstrations fit inside GPT-3's 2,048-token context window. Suppose a task instruction uses `20` tokens, each demonstration `(input, output)` uses `35` tokens, the test query uses `30` tokens, and you reserve `15` tokens for the answer. The fixed overhead is $20 + 30 + 15 = 65$ tokens, leaving $2048 - 65 = 1983$ tokens for demonstrations. Integer division gives $\lfloor 1983 / 35 \rfloor = 56$ full shots maximum.

| Shots $K$ | Total tokens (prompt + output) | Share of 2,048 |
|---|---|---|
| 0 | 65 | 3.2% |
| 1 | 100 | 4.9% |
| 5 | 240 | 11.7% |
| 16 | 625 | 30.5% |
| 32 | 1,185 | 57.9% |
| 56 | 2,025 | 98.9% |

Second, check why length normalization changes multiple-choice winners. Suppose a model scores two illustrative candidate completions:

- **Candidate A** (1 token): token log-probability `[-1.20]`. Its raw sum is `-1.2` (probability `0.301`) and its average per token is `-1.2`.
- **Candidate B** (3 tokens): token log-probabilities `[-0.55, -0.50, -0.45]`. Every single token of B is more likely than A's lone token, yet multiplying three probabilities yields a raw sum of `-1.5` (probability `0.223`).

Under raw sum scoring, **A** wins. Under length-normalized average log-probability, **B** wins (`-0.5` versus `-1.2`). In the paper, the authors also sometimes normalized by the unconditional probability of the completion string given an empty or neutral context to reduce bias toward common answers.

## Try it in Python

This script verifies the context-window budget table and the length-normalization reversal.

```python
import numpy as np

context_limit = 2048
instruction_tokens = 20
shot_tokens = 35
query_tokens = 30
answer_budget = 15

fixed_overhead = instruction_tokens + query_tokens + answer_budget
max_shots = (context_limit - fixed_overhead) // shot_tokens

print("fixed overhead (tokens):", fixed_overhead)
print("remaining for shots:", context_limit - fixed_overhead)
print("max full shots:", max_shots)

for k in [0, 1, 5, 16, 32, max_shots]:
    used = fixed_overhead + k * shot_tokens
    print(f"k={k:>2d} shots -> prompt+output={used:>4d} tokens ({100 * used / context_limit:>5.1f}% of 2048)")

logp_A = np.array([-1.20])
logp_B = np.array([-0.55, -0.50, -0.45])

raw_A, raw_B = float(logp_A.sum()), float(logp_B.sum())
norm_A, norm_B = float(logp_A.mean()), float(logp_B.mean())

print("Candidate A raw log-prob:", round(raw_A, 3), "prob:", round(float(np.exp(raw_A)), 3))
print("Candidate B raw log-prob:", round(raw_B, 3), "prob:", round(float(np.exp(raw_B)), 3))
print("Candidate A avg log-prob:", round(norm_A, 3))
print("Candidate B avg log-prob:", round(norm_B, 3))
print("winner (raw):", "A" if raw_A > raw_B else "B")
print("winner (length-normalized):", "A" if norm_A > norm_B else "B")
```

## What to reproduce

You do not need a 175-billion-parameter model to reproduce the paper's evaluation protocol:

1. **Freeze one pretrained decoder.** Pick two or three model sizes from the same open model family so you can measure the effect of scale.
2. **Hold prompts identical.** Format one task with $K = 0$, $1$, $4$, and $8$ demonstrations drawn randomly from a training split, and test on a fixed validation set.
3. **Compare scoring rules.** Report accuracy using both raw sum log-probability and length-normalized average log-probability over candidate labels.
4. **Measure prompt variance.** Repeat few-shot evaluation with three different demonstration orderings to quantify how sensitive the scores are to prompt order.

## Where the paper stops

In-context learning still struggles with tasks that require comparing two sentences closely or reasoning over tricky bidirectional relations, where small bidirectional models fine-tuned on large labeled datasets can still be competitive. The paper also notes that prompt wording and example ordering matter a great deal, and that web-scale pretraining corpora can accidentally overlap with public test benchmarks (data contamination).

Most important, putting examples in the prompt gives the model no persistent memory. Once the context window closes, the model forgets the task and you must pay to re-encode those demonstrations on every request.

### Where this shows up in LLMs

Prompting, few-shot templates and in-context evaluation became the default interface for interacting with modern LLMs. Even when teams add instruction tuning or preference alignment afterward, the ability to steer a frozen model by placing instructions and examples inside its context window comes directly from this scaling paradigm.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What changes when moving from zero-shot to few-shot evaluation in Brown et al. (2020)?",
      "options": [
        "The model weights are updated with Adam on the examples",
        "A few task demonstrations are placed directly in the prompt while weights remain frozen",
        "The context window is deleted and replaced with an RNN",
        "Only the embedding layer is retrained"
      ],
      "answer": 1,
      "explain": "Few-shot learning in GPT-3 happens strictly inside the forward pass via in-context examples. No gradient updates or parameter changes occur."
    },
    {
      "q": "In the worked example with 65 fixed tokens and 35 tokens per shot inside a 2,048-token window, how many full shots fit?",
      "options": [
        "32 shots",
        "58 shots",
        "56 shots",
        "64 shots"
      ],
      "answer": 2,
      "explain": "2,048 minus 65 leaves 1,983 tokens. Dividing 1,983 by 35 gives 56.66, so at most 56 complete shots fit without cutting off an example."
    },
    {
      "q": "Why does raw summed log-probability tend to penalize longer candidate answers?",
      "options": [
        "Each extra token adds another negative (or zero) log-probability to the sum",
        "Longer answers cannot be tokenized",
        "Autoregressive models ignore tokens after position 10",
        "Raw log-probabilities are always positive"
      ],
      "answer": 0,
      "explain": "Because every token probability is at most 1, its log is at most 0. Summing more terms usually lowers the total score even when every individual token is plausible."
    },
    {
      "q": "Which weakness did the authors highlight as a concern when pretraining on large web datasets?",
      "options": [
        "Inability to output English text",
        "Overlap between web pretraining text and public evaluation benchmarks",
        "Zero sensitivity to prompt wording",
        "Context windows that grow infinitely"
      ],
      "answer": 1,
      "explain": "Data contamination makes it harder to tell whether a model generalized or memorized a test item seen during pretraining. Prompt sensitivity is actually a weakness, not zero sensitivity."
    }
  ]
}
```
