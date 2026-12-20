---
title: "Peer review and rebuttals"
summary: "Write evidence-based peer reviews, weigh reviewer scores carefully, and draft calm rebuttals that address real flaws."
---

Good research improves when outside readers try to break it. Peer review catches missing baselines, overstated claims, and unclear methods before a paper enters the record, while a strong rebuttal answers real concerns with evidence instead of frustration. Both tasks benefit from clear structure and honest score reading.

Drag left and right in the sketch below to move Reviewer 2's post-rebuttal score (from 4 to 9) while Reviewers 1, 3, and 4 sit at 7, 6, and 6. Watch both average markers shift relative to the illustrative 6.0 threshold. Because Reviewer 2 has the highest confidence (5 out of 5), the confidence-weighted mean moves faster than the plain mean.

```p5
// @title How reviewer confidence moves the decision score
// @height 340
// @caption Drag left and right to change R2's score after rebuttal (confidence 5). Watch the weighted mean cross 6.0.
function sketch(p, size) {
  var r2 = 7;
  var threshold = 6.0;
  var rows = [
    { label: "R1 (conf 3)", score: 7, conf: 3, dynamic: false },
    { label: "R2 (conf 5)", score: 7, conf: 5, dynamic: true },
    { label: "R3 (conf 4)", score: 6, conf: 4, dynamic: false },
    { label: "R4 (conf 2)", score: 6, conf: 2, dynamic: false }
  ];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    r2 = p.constrain(p.map(p.mouseX, 110, p.width - 36, 4, 9), 4, 9);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 112, R = p.width - 32, T = 58, B = p.height - 64;
    function X(val) { return L + (val / 10) * (R - L); }

    rows[1].score = r2;
    var sum = 0, wSum = 0, cSum = 0;
    for (var i = 0; i < rows.length; i++) {
      sum += rows[i].score;
      wSum += rows[i].score * rows[i].conf;
      cSum += rows[i].conf;
    }
    var mean = sum / rows.length;
    var wMean = wSum / cSum;

    // Grid and axis
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 10; g += 2) {
      p.line(X(g), T - 8, X(g), B);
    }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);

    // Threshold line
    p.stroke(20, 24, 31);
    p.strokeWeight(1.5);
    p.line(X(threshold), T - 12, X(threshold), B + 4);

    // Bars
    var step = (B - T) / rows.length;
    for (i = 0; i < rows.length; i++) {
      var y = T + i * step + 10;
      var h = step - 22;
      p.noStroke();
      if (rows[i].dynamic) {
        p.fill(255, 79, 31);
      } else {
        p.fill(36, 70, 216);
      }
      p.rect(L, y, X(rows[i].score) - L, h, 3);
      p.fill(20, 24, 31);
      p.textSize(13);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(rows[i].label, L - 10, y + h / 2);
      p.textAlign(p.LEFT, p.CENTER);
      p.text(rows[i].score.toFixed(1), X(rows[i].score) + 6, y + h / 2);
    }

    // Mean markers on axis
    p.noStroke();
    p.fill(110, 118, 129);
    p.circle(X(mean), B, 9);
    p.fill(14, 140, 122);
    p.circle(X(wMean), B, 11);

    // Axis ticks
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.CENTER, p.TOP);
    for (g = 0; g <= 10; g += 2) { p.text(g, X(g), B + 10); }
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("threshold 6.0", X(threshold) + 4, T - 16);

    // Readout
    p.textAlign(p.LEFT, p.TOP);
    p.fill(110, 118, 129);
    p.text("plain mean: " + mean.toFixed(2), L, 12);
    p.fill(14, 140, 122);
    p.text("weighted mean: " + wMean.toFixed(2), L + 145, 12);
    p.fill(20, 24, 31);
    var status = wMean >= threshold ? "above 6.0" : "below 6.0";
    p.text("status: " + status, L + 325, 12);
  };
}
```

## The idea

A useful **peer review** has five parts:

- **Summary.** Restate the paper's core claim and method in two or three sentences using your own words. This confirms you read the paper fairly.
- **Strengths.** Point to concrete contributions: a clean ablation, a clear problem statement, or reproducible code.
- **Weaknesses.** Tie every critique to a specific claim, table, or assumption. Explain why the issue weakens the evidence rather than listing vague dislikes.
- **Questions.** Turn ambiguities into checkable questions an author can answer inside a short rebuttal window.
- **Score and confidence.** Separate how strongly you support the paper from how familiar you are with the specific topic.

A good **rebuttal** follows a simple triage rule. Sort every reviewer comment into one of four buckets before drafting prose:

1. **Missing experiment.** A central claim lacks a control or ablation. Run the cheapest decisive test that answers it.
2. **Clarification.** The result already exists, but a metric, split, or definition was unclear. Point directly to the table or write the exact formula.
3. **Editorial fix.** A typo, missing label, or awkward figure. Acknowledge it in one line and commit to fixing it.
4. **Out of scope.** A request for a completely separate study. Explain politely why the current claim does not depend on it, and note it as future work.

Lead each response with the answer, cite exact numbers, and concede genuine limitations calmly. Never argue with a reviewer's intent.

## Reading scores fairly

A raw mean hides who is most expert on the topic and how much reviewers disagree. Compare the unweighted mean, the confidence-weighted mean, and the population standard deviation:

$$
\bar{s} = \frac{1}{k}\sum_{i=1}^{k} s_i, \qquad \bar{s}_w = \frac{\sum_{i=1}^{k} c_i s_i}{\sum_{i=1}^{k} c_i}, \qquad \sigma = \sqrt{\frac{1}{k}\sum_{i=1}^{k}(s_i - \bar{s})^2}
$$

Here $k$ is the number of reviewers, $s_i$ is reviewer $i$'s score, and $c_i$ is reviewer $i$'s confidence weight. A large spread $\sigma$ signals disagreement worth reading in prose rather than collapsing into a single number.

## The worked example

Consider an illustrative submission scored by four reviewers on a 1 to 10 scale with confidence weights from 1 to 5. Assume an illustrative decision threshold of 6.0.

| Reviewer | Confidence $c_i$ | Before | After | Shift | Main comment and bucket |
|---|---:|---:|---:|---:|---|
| R1 | 3 | 7 | 7 | +0 | Minor typo in table caption (editorial) |
| R2 | 5 | 4 | 7 | +3 | Missing ablation on context window (experiment) |
| R3 | 4 | 5 | 6 | +1 | Unclear metric definition (clarification) |
| R4 | 2 | 6 | 6 | +0 | Requested unrelated scaling study (out of scope) |

The confidence weights sum to $3 + 5 + 4 + 2 = 14$.

- **Before rebuttal.** Unweighted mean is $(7 + 4 + 5 + 6)/4 = 5.500$. Confidence-weighted mean is $(3\cdot 7 + 5\cdot 4 + 4\cdot 5 + 2\cdot 6)/14 = 73/14 = 5.214$. Spread $\sigma$ is $1.118$. The weighted mean sits below 6.0 because the highest-confidence reviewer (R2) spotted a real gap.
- **Rebuttal triage.** There is 1 experiment, 1 clarification, 1 editorial fix, and 1 out-of-scope request. The authors spend most of their time running R2's context-window ablation, add a two-line metric definition for R3, acknowledge R1's typo, and politely mark R4's extra scaling study out of scope.
- **After rebuttal.** R2 raises their score from 4 to 7, and R3 moves from 5 to 6. Unweighted mean becomes $6.500$ ($+1.000$). Confidence-weighted mean rises to $92/14 = 6.571$ ($+1.357$), crossing 6.0. Spread drops sharply from $1.118$ to $0.500$, showing stronger consensus.

Notice how addressing the single high-confidence experimental flaw mattered far more than spending pages debating R4's out-of-scope request.

## Code

This script reproduces every mean, weighted mean, spread, threshold check, and triage count from the worked example.

```python
import math

reviewers = [
    {"id": "R1", "before": 7, "after": 7, "conf": 3, "note": "Minor typo in table caption"},
    {"id": "R2", "before": 4, "after": 7, "conf": 5, "note": "Missing ablation on context window"},
    {"id": "R3", "before": 5, "after": 6, "conf": 4, "note": "Unclear metric definition"},
    {"id": "R4", "before": 6, "after": 6, "conf": 2, "note": "Requested unrelated scaling study"},
]

def summarize(scores, confs):
    mean = sum(scores) / len(scores)
    weighted = sum(s * c for s, c in zip(scores, confs)) / sum(confs)
    var = sum((s - mean) ** 2 for s in scores) / len(scores)
    std = math.sqrt(var)
    return mean, weighted, std

confs = [r["conf"] for r in reviewers]
before = [r["before"] for r in reviewers]
after = [r["after"] for r in reviewers]
threshold = 6.0

b_mean, b_wt, b_std = summarize(before, confs)
a_mean, a_wt, a_std = summarize(after, confs)

print("total confidence:", sum(confs))
print(f"before: mean={b_mean:.3f}, weighted={b_wt:.3f}, std={b_std:.3f}")
print(f"after:  mean={a_mean:.3f}, weighted={a_wt:.3f}, std={a_std:.3f}")
print(f"delta mean={a_mean - b_mean:+.3f}, delta weighted={a_wt - b_wt:+.3f}")
print(f"passes threshold {threshold}: before={b_wt >= threshold}, after={a_wt >= threshold}")

for r in reviewers:
    delta = r["after"] - r["before"]
    print(f"  {r['id']}: conf={r['conf']} {r['before']} -> {r['after']} ({delta:+d})")

issues = [
    ("experiment", "Missing ablation on context window"),
    ("clarification", "Unclear metric definition"),
    ("editorial", "Minor typo in table caption"),
    ("out_of_scope", "Requested unrelated scaling study"),
]
counts = {}
for kind, _ in issues:
    counts[kind] = counts.get(kind, 0) + 1
print("triage counts:", counts)
```

## Where this shows up in LLMs

Structured peer review is the same discipline behind internal model-release reviews, multi-annotator preference labeling, and LLM-as-a-judge rubrics. Separating confidence from raw score, grounding critiques in concrete tables or failure cases, and resolving disagreements with targeted experiments prevent noisy consensus from guiding shipping decisions.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why is the pre-rebuttal weighted mean (5.214) lower than the unweighted mean (5.500)?",
      "options": [
        "Because the threshold was set to 6.0",
        "Because the lowest score (4) came from the reviewer with the highest confidence (5)",
        "Because R1 and R4 had negative scores",
        "Because standard deviation was subtracted from the average"
      ],
      "answer": 1,
      "explain": "Confidence weighting multiplies R2's score of 4 by 5, pulling the weighted mean below the plain average. After R2 moves to 7, the weighted mean flips above the plain mean (6.571 vs 6.500)."
    },
    {
      "q": "Which rebuttal response is strongest when a high-confidence reviewer flags a missing ablation for a central claim?",
      "options": [
        "Ignore the comment and restate the abstract",
        "Argue that the reviewer misunderstood the field",
        "Repeat the headline metric in bold font",
        "Run the targeted ablation and report the exact numbers up front"
      ],
      "answer": 3,
      "explain": "Evidence closes experimental gaps directly. Running the smallest decisive ablation turns a disputed claim into a checkable table."
    },
    {
      "q": "Why should a review include a summary of the paper in the reviewer's own words?",
      "options": [
        "To verify that the reviewer understood the claims and method before critiquing them",
        "To replace the need for a strengths section",
        "To lengthen the review so it looks more thorough",
        "To hide the reviewer's confidence weight"
      ],
      "answer": 0,
      "explain": "A brief summary catches misunderstandings early and lets authors distinguish a genuine flaw from a misread paragraph."
    },
    {
      "q": "In the worked example, how much did the score spread (population standard deviation) change from before to after the rebuttal?",
      "options": [
        "It rose from 0.500 to 1.118",
        "It stayed constant at 1.000",
        "It dropped from 1.118 to 0.500",
        "It dropped to 0.000"
      ],
      "answer": 2,
      "explain": "Before the rebuttal, scores [7, 4, 5, 6] had std 1.118. Afterward, scores [7, 7, 6, 6] tightened to std 0.500."
    }
  ]
}
```
