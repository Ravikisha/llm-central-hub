---
title: "Evaluating an LLM system"
summary: "A demo that works on two examples is not a measurement. Golden sets, rubrics, judge models and regression tests turn quality into numbers you can compare before you ship."
---

You change a prompt. The answers look better on the two examples you tried, so you ship it. A week later, a case that used to work is failing, and nobody knows when it broke. Evaluation means measuring quality on a fixed set of cases, the same way every time, so that a change either helps the numbers or it does not.

The loop below is the habit. Every change goes through it before release.

```mermaid
flowchart TB
    G["Golden set: inputs with reference answers or rubrics"] --> R["Run the candidate system"]
    R --> S["Score each output"]
    S --> D["Compare pass rate with the last release"]
    D -->|no drop| OK["Ship"]
    D -->|drop or new failures| F["Read failing cases, fix, rerun"]
    F --> R
```

## The golden set

A golden set is a fixed list of inputs, each with a reference answer or a rubric that says what good looks like. Build it from real user questions, then add the hard cases: ambiguous wording, empty input, questions the sources do not answer. Version it like code. If you change the set, you can no longer compare old scores with new ones.

Its size matters for how far you can trust the result. A set of 60 cases gives a wide interval, as the worked example shows.

## Rubric grading

A single overall score such as "7 out of 10" is hard to agree on and hard to act on. A rubric splits quality into criteria, each with a written definition and a pass or fail. For a question-answering system, the criteria might be: the answer states only facts found in the sources, it cites a source, it follows the requested format, and it says so when the sources do not answer.

When a case fails, the criterion tells you what to fix.

## LLM as judge

A second model can grade outputs against the rubric. This scales better than asking people to read every answer, but the judge has its own biases:

- **Position bias.** In a side-by-side comparison, the judge often prefers the first answer it reads. Swap the order and grade again.
- **Verbosity bias.** Longer answers tend to score higher, even when they add nothing.
- **Self-preference.** A judge may favour text that resembles its own style.
- **Wording sensitivity.** A small change in the judge prompt can move many scores.

The mitigations are concrete: use pass or fail criteria rather than open scales, keep the judge prompt fixed, swap positions, and check the judge against human labels on a sample. If the judge and a person disagree often on that sample, do not trust the judge on the rest.

## Regression tests

A regression test runs the golden set on every change and compares the result with the last accepted run. Track the cases that flipped, not only the total. A total can stay the same while one case breaks and another, unrelated, gets fixed. The flips show you what changed.

## The worked example

A candidate system passes 46 of 60 golden cases. The observed pass rate is $\hat p = 46/60 = 0.767$, or 76.7 percent.

Sixty cases is a sample, so the real pass rate could be somewhat different. A 95 percent confidence interval gives the range the true rate plausibly lies in. The Wilson score interval is a good choice for small samples and rates near the ends of the scale. With $n$ cases, the observed rate $\hat p$, and $z = 1.96$ for 95 percent confidence:

$$\text{centre} = \frac{\hat p + \frac{z^2}{2n}}{1 + \frac{z^2}{n}}, \qquad \text{half width} = \frac{z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$

Here $n$ is the number of cases, $z$ is the critical value for the confidence level, and the interval runs from centre minus half width to centre plus half width.

Step by step for candidate A, with $n = 60$:

- $z^2 = 3.8416$, so $z^2/n = 0.0640$ and $z^2/(2n) = 0.0320$.
- Centre: $(0.7667 + 0.0320) / 1.0640 = 0.7506$.
- Half width: $\sqrt{0.7667 \times 0.2333 / 60 + 3.8416 / 14400} = 0.0570$, then $1.96 \times 0.0570 / 1.0640 = 0.1050$.
- Interval: $0.7506 \pm 0.1050$, which is 0.646 to 0.856.

So candidate A's true pass rate is plausibly between about 65 and 86 percent. That is a wide range.

Candidate B passes 52 of 60, which is 86.7 percent. Its interval is 0.758 to 0.931. The two intervals overlap, so this test set cannot yet tell the candidates apart. The honest next step is more cases, or a paired comparison that scores both systems on the same inputs and looks only at the flips.

The regression check on flips looks like this for five cases. The old system passes three, the new one passes four, and the total went up. But case 1 broke.

## Code

This block computes both intervals and the flip check. The numbers match the worked example.

```python
import math

def wilson(passes, n, z=1.96):
    p = passes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half

for name, passes, n in [("candidate A", 46, 60), ("candidate B", 52, 60)]:
    lo, hi = wilson(passes, n)
    print(name, "pass rate", round(passes / n, 3), "95% CI", round(lo, 3), round(hi, 3))

# Regression check on five cases: True means the case passed
old = [True, True, False, True, False]
new = [True, False, True, True, True]
regressions = [i for i, (a, b) in enumerate(zip(old, new)) if a and not b]
fixes = [i for i, (a, b) in enumerate(zip(old, new)) if not a and b]
print("old passes", sum(old), "new passes", sum(new))
print("regressions", regressions)
print("fixes", fixes)
```

Expected output: candidate A at 0.767 with 0.646 to 0.856, candidate B at 0.867 with 0.758 to 0.931, then three old passes, four new passes, regressions `[1]` and fixes `[2, 4]`.

## Where this shows up in LLMs

Model developers run large evaluation suites before releasing a model, and application teams use the same ideas on a smaller scale. LLM judges are common because human grading is slow, and their biases are a known research topic. Regression tests catch the quiet failures that come from editing a prompt for one case and breaking three others.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why keep the golden set fixed between runs?",
      "options": [
        "Fixed sets are always larger",
        "So that scores from different runs measure the same thing and can be compared",
        "Models cannot read new cases",
        "It removes the need for a rubric"
      ],
      "answer": 1,
      "explain": "A score only means something if the inputs stayed the same. A changed set makes old and new numbers incomparable."
    },
    {
      "q": "A judge model gives longer answers higher scores even when the extra text adds nothing. Which bias is this?",
      "options": [
        "Position bias",
        "Self-preference",
        "Verbosity bias",
        "Wording sensitivity"
      ],
      "answer": 2,
      "explain": "Verbosity bias is a preference for length. Position bias is about order, and self-preference is about the judge's own style."
    },
    {
      "q": "Candidate B passes 52 of 60 and candidate A passes 46 of 60. Can you conclude that B is better?",
      "options": [
        "Yes, 52 is greater than 46",
        "No, the intervals overlap, so these 60 cases cannot separate the two",
        "Yes, because the pass rates differ by 20 percent",
        "No, because pass rates cannot be compared at all"
      ],
      "answer": 1,
      "explain": "Overlapping 95 percent intervals mean this test set does not yet show a clear difference. More cases or a paired comparison would help."
    },
    {
      "q": "The total pass count stays the same after a change, but one case that used to pass now fails. Why does the regression check still matter?",
      "options": [
        "It does not, because the total is unchanged",
        "A flat total can hide a case that broke and another case that got fixed",
        "Regression checks only measure speed",
        "Only the judge can detect failures"
      ],
      "answer": 1,
      "explain": "Counting totals hides which cases moved. Listing the flips shows exactly what the change broke and what it fixed."
    }
  ]
}
```
