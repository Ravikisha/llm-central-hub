---
title: "Writing a research note"
summary: "A short research note records one question, a clean method, a verified results table, and honest limits so others can act on it."
---

Not every finding deserves a twelve-page paper. Teams often run focused experiments that take a day or a week and need a clear written record so a colleague can review the decision, reproduce the run, or skip a dead end later. A **research note** fills that role. It is one to two pages of direct, verifiable prose built around five parts.

Read the diagram from top to bottom. Every section feeds the next, and the limitations close the loop by telling the reader where the claims stop.

```mermaid
flowchart TB
  P["Problem statement: one clear question"] --> C["Claims: scoped statements of outcome"]
  C --> M["Method: exact setup and controls"]
  M --> R["Results table: baseline, mean, spread, delta"]
  R --> L["Limitations: what was not tested"]
  L --> D["Next step: adopt, revise, or drop"]
```

## The five parts of a research note

**Problem statement.** Open with two or three sentences defining the question, the constraint, and why the decision matters. Skip broad field history. A reader should know in ten seconds whether the note affects their work.

**Claims.** List one to three short, checkable claims right after the problem statement. Each claim names the task, the baseline, and the metric direction. Keep every claim narrow enough that your results table can verify it on its own.

**Method.** Record just enough detail for someone else to repeat the experiment: dataset split and size, baseline definition, what single change you tested, how many runs or seeds you used, and any tuning budget. Link or record the exact script or configuration file so the setup does not live only in memory.

**Results table.** Put all key metrics in one compact table. Always show the baseline row beside the candidate row, list the number of runs and the spread, and include both absolute and relative changes. Never paste rounded numbers by hand without checking them against the code output.

**Limitations.** Name what your test did not cover: single language, small split, one model family, or an omitted failure mode. Honest limitations save the next engineer from assuming the finding holds everywhere.

Keep a note brief on purpose. Unlike a full conference paper, a research note omits long literature surveys and focuses on the single decision facing your team. Once the note is circulated, add a one-line outcome tag at the top (adopt, revise, or drop) so later readers know what happened after the review.

## Absolute and relative change

Two metrics call for two ways of reading a gap. Report both when it helps clarity:

$$
\Delta_{\text{abs}} = m_{\text{new}} - m_{\text{base}}, \qquad \Delta_{\text{rel}} = \frac{m_{\text{new}} - m_{\text{base}}}{m_{\text{base}}} \times 100\%
$$

Here $m_{\text{base}}$ is the baseline mean, $m_{\text{new}}$ is the candidate mean, $\Delta_{\text{abs}}$ is the change in the metric's own units (such as percentage points or milliseconds), and $\Delta_{\text{rel}}$ is the percentage change relative to the baseline.

## The worked example: an outline with verified numbers

Below is an illustrative research note comparing a verbose baseline prompt against a shorter structured prompt on an internal ticket-classification task (400 held-out examples, 3 runs with seeds 0, 1, and 2). All figures are fictional and produced by the Python block below.

- **Problem statement:** Our current classification prompt averages 120 output tokens and 200.0 ms latency per ticket. Can a shorter structured prompt reduce latency and output length without hurting accuracy on our 400-example validation split?
- **Claims:** (1) The structured prompt cuts mean latency by 25.0% and mean output length by 40.0% relative to the baseline prompt. (2) Mean accuracy moves from 80.0% to 81.5% (+1.5 points), showing no loss on this split.
- **Method:** Hold the model, temperature, dataset split (400 examples), and evaluator fixed across both prompts. Only the prompt template changes. Run three repeated evaluations (seeds 0, 1, 2) and report sample mean and sample standard deviation ($ddof=1$).
- **Results table:**

| Metric | Baseline (mean $\pm$ std) | Structured (mean $\pm$ std) | $\Delta_{\text{abs}}$ | $\Delta_{\text{rel}}$ |
|---|---|---|---|---|
| Accuracy (%) | $80.0 \pm 1.0$ | $81.5 \pm 0.5$ | $+1.5$ | $+1.875\%$ |
| Latency (ms) | $200.0 \pm 4.0$ | $150.0 \pm 2.0$ | $-50.0$ | $-25.0\%$ |
| Output tokens | $120.0 \pm 2.0$ | $72.0 \pm 2.0$ | $-48.0$ | $-40.0\%$ |

- **Limitations:** Tested on one English support-ticket split of 400 examples and one model configuration. Hard edge cases outside the support categories and long multi-turn tickets were not included. Before a full rollout, verify accuracy on a separate sealed test split and inspect errors where output truncation occurs.

Notice how the accuracy change ($+1.5$ points) is modest compared with the baseline spread ($\pm 1.0$), so the note frames accuracy carefully as "no loss on this split" rather than a breakthrough, while the latency ($-50.0$ ms) and token ($-48.0$ tokens) drops are many times larger than their spreads.

## Code: generate the note's results table

This script computes every mean, standard deviation, absolute delta, and relative delta from the three illustrative runs and prints the Markdown table rows directly.

```python
import numpy as np

metrics = [
    ("Accuracy (%)", np.array([80.0, 81.0, 79.0]), np.array([81.5, 82.0, 81.0])),
    ("Latency (ms)", np.array([200.0, 204.0, 196.0]), np.array([150.0, 152.0, 148.0])),
    ("Output tokens", np.array([120.0, 122.0, 118.0]), np.array([72.0, 74.0, 70.0])),
]

print("| Metric | Baseline | Structured | Abs delta | Rel delta |")
print("|---|---|---|---|---|")
for name, base, new in metrics:
    b_mean, b_std = base.mean(), base.std(ddof=1)
    n_mean, n_std = new.mean(), new.std(ddof=1)
    d_abs = n_mean - b_mean
    d_rel = (d_abs / b_mean) * 100.0
    print(
        f"| {name} | {b_mean:.1f} +/- {b_std:.1f} | {n_mean:.1f} +/- {n_std:.1f} "
        f"| {d_abs:+.1f} | {d_rel:+.3f}% |"
    )
```

Generating the table straight from code removes copy-paste mistakes. When someone re-runs the experiment with new seeds or a second dataset, the numbers and claims stay synchronized.

## Where this shows up in LLMs

LLM engineering and research teams move fast across prompt changes, retrieval tweaks, quantization settings, and small fine-tuning runs. Short research notes let teams keep institutional memory: why a change shipped, why another experiment was dropped, and which exact metric spread justified the choice. When combined with scripted tables, a note becomes a trustworthy snapshot that outlives chat threads and slide decks.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the main purpose of the limitations section in a research note?",
      "options": [
        "To fill empty space at the bottom of the page",
        "To replace the results table when numbers are noisy",
        "To hide mistakes in the method section",
        "To state where the evidence stops so readers do not over-apply the finding"
      ],
      "answer": 3,
      "explain": "Limitations define the boundary of the claims, such as dataset scope or untested edge cases. They keep future readers from assuming the note applies beyond what was measured."
    },
    {
      "q": "In the worked example, why is the accuracy claim phrased as 'no loss on this split' instead of a major accuracy breakthrough?",
      "options": [
        "Accuracy went down by 1.5 points",
        "The +1.5 point shift is modest compared with the baseline spread of 1.0 point across 3 runs",
        "Accuracy cannot be measured on 400 examples",
        "Relative change cannot be computed for percentages"
      ],
      "answer": 1,
      "explain": "With only 3 runs and baseline std 1.0, a +1.5 point change is small relative to noise. By contrast, latency dropped 50.0 ms (25.0%) against a spread of 4.0 ms, so the efficiency claim is far stronger."
    },
    {
      "q": "Which practice best prevents transcription errors in a results table?",
      "options": [
        "Rounding every metric to the nearest ten",
        "Deleting the baseline row after checking it once",
        "Generating the table rows directly from the analysis script output",
        "Writing numbers from memory after inspecting plots"
      ],
      "answer": 2,
      "explain": "Printing the table straight from code guarantees that every mean, spread, and delta matches the raw runs and updates cleanly if the experiment is re-run."
    },
    {
      "q": "In the worked example, what is the relative change in output tokens from baseline (120.0) to structured (72.0)?",
      "options": [
        "-40.0%",
        "-48.0%",
        "+66.7%",
        "-25.0%"
      ],
      "answer": 0,
      "explain": "The absolute drop is 72.0 minus 120.0, which is -48.0 tokens. Dividing by the baseline of 120.0 gives -0.40, or -40.0%. Option -48.0% confuses absolute and relative change."
    }
  ]
}
```
