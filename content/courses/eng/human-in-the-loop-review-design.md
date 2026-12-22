---
title: "Human-in-the-loop review design"
summary: "Set a confidence threshold that balances auto-approved volume against escaped errors and reviewer hours, while accounting for imperfect human catch rates."
---

Not every LLM decision carries the same risk, and not every team has enough reviewers to read every output. Human-in-the-loop design decides which items ship automatically and which ones pause in a review queue. The core lever is a routing threshold: send confident cases straight through, and route uncertain ones to people.

Drag left and right across the chart below to move the confidence threshold $\tau$ on an illustrative queue of 1,000 daily ticket decisions. The top panel tracks the share auto-approved; the bottom panel tracks the escaped error rate (errors in auto-approved items divided by all 1,000 tickets).

```p5
// @title Auto-approval vs escaped errors across thresholds
// @height 360
// @caption Drag left and right to move the confidence threshold from 0.50 to 0.95.
function sketch(p, size) {
  var idx = 6;
  var taus = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95];
  var autoPct = [93.1, 88.9, 83.3, 77.4, 69.4, 57.8, 45.5, 32.7, 18.9, 7.5];
  var escPct = [17.6, 16.4, 14.3, 12.3, 9.8, 7.1, 4.8, 2.8, 1.4, 0.2];
  var revHrs = [2.3, 3.7, 5.6, 7.5, 10.2, 14.1, 18.2, 22.4, 27.0, 30.8];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateIdx() {
    var L = 58, R = p.width - 24;
    var t = p.constrain((p.mouseX - L) / (R - L), 0, 1);
    idx = Math.round(t * (taus.length - 1));
  }
  p.mousePressed = updateIdx;
  p.mouseDragged = updateIdx;
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 58, R = p.width - 24;
    var T1 = 44, B1 = 178;
    var T2 = 212, B2 = p.height - 44;
    function X(i) { return L + (i / (taus.length - 1)) * (R - L); }
    function Y1(v) { return B1 - (v / 100) * (B1 - T1); }
    function Y2(v) { return B2 - (v / 20) * (B2 - T2); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(L, Y1(50), R, Y1(50));
    p.line(L, Y1(100), R, Y1(100));
    p.line(L, Y2(10), R, Y2(10));
    p.line(L, Y2(20), R, Y2(20));
    p.stroke(20, 24, 31);
    p.line(L, B1, R, B1);
    p.line(L, T1, L, B1);
    p.line(L, B2, R, B2);
    p.line(L, T2, L, B2);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text("100%", L - 8, Y1(100));
    p.text("50%", L - 8, Y1(50));
    p.text("0%", L - 8, Y1(0));
    p.text("20%", L - 8, Y2(20));
    p.text("10%", L - 8, Y2(10));
    p.text("0%", L - 8, Y2(0));
    p.textAlign(p.CENTER, p.TOP);
    for (var k = 0; k < taus.length; k += 2) {
      p.text(taus[k].toFixed(2), X(k), B2 + 6);
    }
    p.text("0.95", X(taus.length - 1), B2 + 6);
    p.text("confidence threshold", (L + R) / 2, B2 + 24);
    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    for (var i = 1; i < taus.length; i++) {
      p.line(X(i - 1), Y1(autoPct[i - 1]), X(i), Y1(autoPct[i]));
    }
    p.stroke(14, 140, 122);
    p.strokeWeight(3);
    for (var j = 1; j < taus.length; j++) {
      p.line(X(j - 1), Y2(escPct[j - 1]), X(j), Y2(escPct[j]));
    }
    var sx = X(idx);
    p.stroke(255, 79, 31);
    p.strokeWeight(1.5);
    p.line(sx, T1, sx, B2);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(sx, Y1(autoPct[idx]), 9);
    p.circle(sx, Y2(escPct[idx]), 9);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text(
      "threshold " + taus[idx].toFixed(2) + " | auto " + autoPct[idx].toFixed(1) +
      "% | escaped " + escPct[idx].toFixed(1) + "% | review " + revHrs[idx].toFixed(1) + " hrs",
      L,
      12
    );
    p.fill(36, 70, 216);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("auto-approved share", R, T1 - 2);
    p.fill(14, 140, 122);
    p.text("escaped error rate", R, T2 - 2);
  };
}
```

## Routing by confidence

Every item in a review workflow produces a score $s \in [0, 1]$ (for example, a calibrated probability, a classifier score, or an agreement rate across samples). Given a threshold $\tau$, items with $s \ge \tau$ ship automatically, while items with $s < \tau$ enter a human queue.

Designers track three numbers together:

- **Auto-approval rate:** the fraction of all items with $s \ge \tau$. This measures automation value.
- **Reviewer workload:** the count of items below $\tau$ multiplied by average handling time. If the queue exceeds daily staff capacity, backlogs turn into silent timeouts or rushed approvals.
- **Escaped error rate:** errors in the auto-approved slice divided by all $N$ items. Distinguish this from the *auto-approved precision error* (errors divided only by the auto-approved count).

## Two formulas to separate

Assuming reviewers inspect every queued item and catch fraction $c$ of the errors sent to them, total residual error across all $N$ items is:

$$
E_{\text{total}}(\tau) = E_{\text{auto}}(\tau) + (1 - c)\,E_{\text{rev}}(\tau)
$$

Here $E_{\text{auto}}(\tau)$ is the number of errors that pass the threshold automatically, $E_{\text{rev}}(\tau)$ is the number of errors routed to humans, and $c$ is the human catch rate (between 0 and 1).

Setting $c = 1$ gives the optimistic floor that teams often quote in slide decks. Real reviewers lose focus on repetitive queues, especially when most items are easy or when the interface fails to show source evidence. Even a 95% catch rate leaves 5% of queued errors behind. When error costs are high, track both the model's threshold curve and the measured catch rate of your review team, because adding more items to an already tired queue can lower $c$ and cancel out the extra safety.

Calibration matters too. A confidence score $s$ is useful for ranking only when higher scores genuinely correspond to higher accuracy. If a model assigns high scores to wrong answers, raising $\tau$ sends fewer bad items to review than the curve promises. Check calibration on held-out labeled examples before trusting any threshold in production.

## The worked example

All numbers below are **illustrative**. A seeded simulation creates $N = 1{,}000$ daily ticket decisions where overall model accuracy is 79.3% (207 total errors with no human review). Each human review takes 2.0 minutes.

| Threshold $\tau$ | Auto-approved | Review queue | Reviewer hours | Auto errors | Auto error % | Escaped % (of 1,000) |
|---|---|---|---|---|---|---|
| 0.50 | 93.1% | 69 | 2.3 | 176 | 18.90% | 17.60% |
| 0.60 | 83.3% | 167 | 5.6 | 143 | 17.17% | 14.30% |
| 0.70 | 69.4% | 306 | 10.2 | 98 | 14.12% | 9.80% |
| 0.80 | 45.5% | 545 | 18.2 | 48 | 10.55% | 4.80% |
| 0.85 | 32.7% | 673 | 22.4 | 28 | 8.56% | 2.80% |
| 0.90 | 18.9% | 811 | 27.0 | 14 | 7.41% | 1.40% |
| 0.95 | 7.5% | 925 | 30.8 | 2 | 2.67% | 0.20% |

Moving $\tau$ from 0.50 to 0.80 cuts escaped errors from 176 (17.60%) down to 48 (4.80%), eliminating 128 bad auto-approvals. The price is steep: reviewer workload jumps nearly eightfold, from 2.3 hours to 18.2 hours per day. Pushing all the way to 0.95 drops escaped errors to 2 (0.20%), but automates only 7.5% of tickets and demands 30.8 reviewer hours.

Now drop the perfect-reviewer assumption at $\tau = 0.80$. There are 455 auto-approved items (48 errors) and 545 reviewed items (159 errors). If reviewers catch 95% of those 159 errors, they miss $159 \times 0.05 = 7.95$ errors on average. Total residual errors rise from 48 (4.80%) to 55.95 (5.59%).

## Designing the review screen

Thresholds alone cannot carry the design. Three habits keep human review effective over time:

- **Show evidence, not just the answer.** Display the exact source passage or policy rule beside the proposed decision so reviewers verify facts instead of rubber-stamping fluent prose.
- **Audit a random sample of auto-approvals.** Without periodic spot checks above $\tau$, you cannot detect drift or silent overconfidence.
- **Capture edits as evaluation data.** Every human correction becomes a labeled example for calibrating thresholds and testing the next prompt or model change.
- **Separate reversible from irreversible actions.** Use a looser threshold for drafts or internal tags that users can undo, and a stricter threshold (or mandatory sign-off) for refunds, external messages, or database writes.

## Code

This script generates the seeded queue, prints the full threshold sweep from 0.50 to 0.95, and computes the imperfect-reviewer residual error at $\tau = 0.80$.

```python
import numpy as np

rng = np.random.default_rng(0)
N = 1000
scores = np.clip(rng.beta(a=5.0, b=1.6, size=N), 0.35, 0.995)
p_correct = np.clip(0.45 + 0.53 * ((scores - 0.35) / (0.995 - 0.35)) ** 0.75, 0.40, 0.985)
is_correct = rng.random(N) < p_correct

print(f"overall model accuracy: {round(float(is_correct.mean()) * 100, 1)}%")
print(f"total errors without review: {int((~is_correct).sum())} / {N}")

MIN_PER_REVIEW = 2.0

print("tau  | auto_% | review_n | rev_hrs | auto_err_n | auto_err_% | escaped_%")
for tau in np.round(np.arange(0.50, 0.96, 0.05), 2):
    auto = scores >= tau
    n_auto = int(auto.sum())
    n_rev = N - n_auto
    rev_hrs = n_rev * MIN_PER_REVIEW / 60.0
    auto_err = int((auto & (~is_correct)).sum())
    auto_err_pct = (auto_err / n_auto * 100.0) if n_auto > 0 else 0.0
    escaped_pct = auto_err / N * 100.0
    print(
        f"{tau:.2f} | {n_auto/N*100:>6.1f} | {n_rev:>8} | {rev_hrs:>7.1f} | "
        f"{auto_err:>10} | {auto_err_pct:>10.2f} | {escaped_pct:>9.2f}"
    )

tau_pick = 0.80
auto = scores >= tau_pick
rev = ~auto
auto_err = int((auto & (~is_correct)).sum())
rev_err = int((rev & (~is_correct)).sum())
missed_by_human = round(rev_err * 0.05, 2)
print("---")
print(
    f"at tau={tau_pick}: auto={int(auto.sum())}, review={int(rev.sum())}, "
    f"auto_err={auto_err}, rev_err={rev_err}, "
    f"if human catches 95%: missed_in_review={missed_by_human}, "
    f"total_residual_err={round(auto_err + missed_by_human, 2)} ({round((auto_err + missed_by_human)/N*100, 2)}%)"
)
```

## Where this shows up in LLMs

High-stakes workflows such as refund approvals, medical drafting, legal triage, and automated code merges pair LLMs with tiered review queues. Because raw language-model text often sounds confident even when wrong, routing works best on measured signals (calibrated classifier scores, citation grounding checks, or schema rule failures) rather than asking the model to rate its own confidence in prose.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "At threshold 0.80 in the worked example, why is the auto-approved error rate (10.55%) higher than the escaped error rate (4.80%)?",
      "options": [
        "Escaped error rate counts only human mistakes",
        "Auto-approved error rate divides the 48 errors by 455 auto-approved items, whereas escaped error rate divides by all 1,000 items",
        "The two metrics use different random seeds",
        "Reviewers added 5.75% extra errors"
      ],
      "answer": 1,
      "explain": "Both metrics count the same 48 auto-approved errors, but 48 / 455 = 10.55% measures accuracy inside the automated slice while 48 / 1,000 = 4.80% measures impact across the whole queue."
    },
    {
      "q": "What happens when reviewers catch 95% instead of 100% of errors at threshold 0.80?",
      "options": [
        "Total residual errors stay at 48 (4.80%)",
        "Auto-approval rate drops to zero",
        "Total residual errors drop to 40.05 (4.01%)",
        "Total residual errors rise to 55.95 (5.59%) because 7.95 errors slip past review"
      ],
      "answer": 3,
      "explain": "The reviewed slice holds 159 errors. Missing 5% of them adds 7.95 errors to the 48 auto-approved errors, bringing total residual errors to 55.95."
    },
    {
      "q": "Why should a team audit a random sample of auto-approved items above the threshold?",
      "options": [
        "To measure real-world accuracy above the cutoff and catch silent drift or overconfidence",
        "To make every item wait for a human before shipping",
        "To replace the need for a threshold completely",
        "To lower the handling time per queued item"
      ],
      "answer": 0,
      "explain": "Only checking items below the threshold blinds you to mistakes happening in the auto-approved slice. Random spot checks reveal drift early."
    },
    {
      "q": "In the worked example, how many daily reviewer hours does setting the threshold to 0.90 require?",
      "options": [
        "10.2 hours",
        "18.2 hours",
        "27.0 hours",
        "30.8 hours"
      ],
      "answer": 2,
      "explain": "At 0.90, 811 items go to review. At 2.0 minutes each, that takes 1,622 minutes, or 27.0 hours per day."
    }
  ]
}
```
