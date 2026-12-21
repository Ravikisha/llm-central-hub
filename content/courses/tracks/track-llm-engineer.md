---
title: "LLM engineer track"
summary: "A 12-week plan for engineers who want to train, adapt, evaluate and prepare language models for real workloads."
---

An LLM engineer works directly on the model itself rather than only calling an external API. That means understanding how text turns into tokens, how transformer blocks learn from data, how post-training shapes behaviour, and how training memory limits what fits on your hardware. Without a clear sequence, it is easy to jump straight to fine-tuning scripts without knowing why loss stalls or memory overflows.

Read the diagram from left to right. It shows the four stages of this track, moving from core maths and neural networks to language modelling, transformer internals, and training or evaluation practice.

```mermaid
flowchart LR
    A["Foundations (python, math, dl)"] --> B["Language models (nlp, arch)"]
    B --> C["Training loop (train, papers)"]
    C --> D["Build and eval (projects, ops, capstones)"]
    B --> E["Hands-on labs (labs)"]
    E --> C
    D --> F["Model ready for serving"]
```

## The role

LLM engineers bridge research papers and working model checkpoints. On a typical team, they prepare and filter training corpora, choose or debug tokenizer settings, run pretraining or fine-tuning jobs, align outputs with preference data, and measure regressions before handing a checkpoint to serving engineers. They write Python daily, read model code closely, and check every claim against held-out measurements rather than anecdotal prompts.

This track suits someone who already writes basic scripts and wants to move beneath the API layer. You do not need a GPU cluster to start. Every concept here can be practised on small models in NumPy or a single modest accelerator, then scaled up once the mechanics are clear.

## What it covers in this site

The track draws on thirteen existing course folders (listed here by folder name in plain text): `python` and `math` build array fluency, dot products, gradients and probability. `dl` covers feedforward layers and backpropagation. `nlp` explains tokenization and next-token prediction. `arch` unpacks attention, positional methods, transformer blocks and mixture-of-experts designs. `train` covers pretraining objectives, scaling laws, optimisers and post-training. `papers` turns landmark ideas into readable walkthroughs, while `labs` and `projects` let you inspect attention patterns and build small components yourself. Finally, `eng`, `ops`, `research` and `capstones` connect trained weights to evaluation harnesses, experiment tracking and production readiness.

## Twelve-week study plan

This plan assumes an illustrative pace of 10 hours per week, totalling 120 hours across 12 weeks. Each week allocates roughly 40% to reading lessons, 35% to reproducing code and exercises, and 25% to capstone progress and evaluation notes.

| Week | Hours | Course folders | Main output |
|---|---|---|---|
| 1 | 10 | `python`, `math` | NumPy vector and matrix drills |
| 2 | 10 | `math`, `dl` | Backprop pass on a tiny network |
| 3 | 10 | `dl`, `nlp` | Character or subword tokenizer notes |
| 4 | 10 | `arch` | Single-head self-attention script |
| 5 | 10 | `arch`, `labs` | Attention-pattern and temperature lab notes |
| 6 | 10 | `train` | Training objective and optimiser summary |
| 7 | 10 | `train`, `papers` | One paper reproduction outline |
| 8 | 10 | `projects` | Tiny decoder forward pass with caching |
| 9 | 10 | `eng` | Baseline prompt and evaluation checklist |
| 10 | 10 | `ops`, `research` | Experiment log and ablation template |
| 11 | 10 | `capstones` | Small LLM pretraining and fine-tuning run |
| 12 | 10 | `capstones` | Held-out evaluation report and write-up |

## The formula

Before launching a training job, estimate the static memory needed to hold weights, gradients and optimiser states:

$$
M = P \cdot b_{\text{state}}
$$

Here $M$ is the static memory in bytes, $P$ is the total parameter count, and $b_{\text{state}}$ is the bytes stored per parameter. Under a common mixed-precision AdamW layout, each parameter uses 2 bytes for half-precision weights, 2 bytes for half-precision gradients, 4 bytes for full-precision master weights, and 4 bytes each for two full-precision moment buffers, giving $b_{\text{state}} = 16$ bytes. Activations and attention caches require extra memory on top of this floor.

## The worked example

First check the illustrative 12-week time budget. At 10 hours per week, total study time is 120 hours: 48.0 hours of reading (40%), 42.0 hours of coding (35%), and 30.0 hours of capstone work (25%).

Next check the static training memory for three illustrative model sizes using $b_{\text{state}} = 16$ bytes per parameter (dividing by $1024^2$ for MiB and $1024^3$ for GiB):

- **1M parameters:** weights alone take 1.91 MiB, while full training state takes 15.26 MiB (0.015 GiB).
- **100M parameters:** weights alone take 190.73 MiB, while full training state takes 1525.88 MiB (1.49 GiB).
- **1B parameters:** weights alone take 1907.35 MiB, while full training state takes 15258.79 MiB (14.901 GiB).

Notice that even before storing a single batch of activations, a 1B-parameter mixed-precision AdamW run occupies nearly 15 GiB of memory. That gap explains why LLM engineers pay close attention to gradient checkpointing, parameter-efficient fine-tuning and distributed sharding.

## Code

This script verifies the 120-hour split and reproduces every memory number above.

```python
weekly_hours = [
    (1, 10, "python, math"),
    (2, 10, "math, dl"),
    (3, 10, "dl, nlp"),
    (4, 10, "arch"),
    (5, 10, "arch, labs"),
    (6, 10, "train"),
    (7, 10, "train, papers"),
    (8, 10, "projects"),
    (9, 10, "eng"),
    (10, 10, "ops, research"),
    (11, 10, "capstones"),
    (12, 10, "capstones"),
]

total_hours = sum(h for _, h, _ in weekly_hours)
reading_h = round(total_hours * 0.40, 1)
coding_h = round(total_hours * 0.35, 1)
capstone_h = round(total_hours * 0.25, 1)
print("LLM track total hours:", total_hours)
print("Split (reading / coding / capstone):", reading_h, "/", coding_h, "/", capstone_h)

bytes_per_param = 2 + 2 + 4 + 4 + 4
for label, params in [("1M", 1_000_000), ("100M", 100_000_000), ("1B", 1_000_000_000)]:
    weights_mb = params * 2 / (1024 ** 2)
    total_mb = params * bytes_per_param / (1024 ** 2)
    total_gb = total_mb / 1024
    print(f"{label}: weights={round(weights_mb, 2)} MiB, state_total={round(total_mb, 2)} MiB ({round(total_gb, 3)} GiB)")
```

## Capstone to build

Build a small decoder-only language model trained on a clean, narrow text corpus, then instruction-tune it on a compact set of curated prompt-response pairs. Keep the model small enough to train reproducibly and track loss curves, memory usage and sample outputs across checkpoints. Finish with an evaluation script comparing base and fine-tuned checkpoints on a fixed held-out prompt set, noting where responses still fail. The `capstones` and `projects` folders outline the building blocks.

## Where this shows up in LLMs

Production foundation-model and post-training teams rely on these exact habits. Pretraining engineers watch static memory budgets and token loss stability across long runs, while post-training engineers run controlled ablations over data mixtures and evaluation suites before approving any release candidate.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which course folder sequence moves cleanly from transformer internals into training mechanics?",
      "options": [
        "ops, then ecosystem, then computer-science",
        "capstones, then python, then math",
        "arch, then train, then papers",
        "agents, then eng, then labs"
      ],
      "answer": 2,
      "explain": "Understanding attention and transformer blocks in arch prepares you for objectives, scaling laws and optimisers in train, and papers deepens specific methods. Jumping straight to capstones skips foundations, and ops or agents focus on deployment and applications."
    },
    {
      "q": "Using the worked example's 16 bytes per parameter rule, about how much static training state does a 1B-parameter model require?",
      "options": [
        "14.901 GiB",
        "1.907 GiB",
        "1.49 GiB",
        "32.0 GiB"
      ],
      "answer": 0,
      "explain": "One billion parameters times 16 bytes divided by 1024^3 equals 14.901 GiB. The 1.907 number is close to weights alone in MiB divided by 1000, and 1.49 GiB is the state for a 100M-parameter model."
    },
    {
      "q": "Why does the memory formula M = P * b_state represent only a lower bound on training VRAM?",
      "options": [
        "It omits the weight matrices themselves",
        "It counts every token twice during validation",
        "It ignores the learning rate schedule",
        "It excludes activations and attention caches created during the forward pass"
      ],
      "answer": 3,
      "explain": "Static state covers weights, gradients, master weights and AdamW moments, but forward activations and buffers grow with batch size and sequence length. Weights are already included in b_state."
    },
    {
      "q": "What should the LLM engineer capstone compare to prove that instruction tuning helped?",
      "options": [
        "Training loss on the first step against the last step",
        "Base and fine-tuned checkpoints on a fixed held-out prompt set",
        "Two different tokenizers with no evaluation prompts",
        "Only three cherry-picked replies written by hand"
      ],
      "answer": 1,
      "explain": "Comparing base and fine-tuned checkpoints on the same held-out prompts isolates the effect of post-training. Training loss alone cannot show generalisation, and cherry-picked replies hide regressions."
    }
  ]
}
```
