---
title: "Data labelling and synthetic pipelines"
summary: "Human labelling and synthetic generation both need quality gates. Agreement scores, filtering yields, and cost math turn noisy raw text into reliable training sets."
---

Supervised fine-tuning and preference tuning depend on clean labelled examples. Pure human labelling is slow and expensive, while model-generated (synthetic) data is fast and cheap yet prone to silent errors, repetitive phrasing, and formatting drift. Production teams usually pair both: small sets of human labels anchor quality, and automated filtering turns large synthetic batches into usable training sets.

Drag left and right in the sketch below to change observed agreement $p_o$ (from `0.70` to `1.00`) between two labellers. The blue line tracks Cohen's kappa ($\kappa$) for a balanced 50/50 dataset, and the teal line tracks an imbalanced 85/15 dataset. Watch the orange dot on the imbalanced line drop sharply even when raw agreement stays above 75%.

```p5
// @title Cohen's kappa under balanced vs imbalanced classes
// @height 340
// @caption Drag left and right to change observed agreement between two labellers.
function sketch(p, size) {
  var po = 0.90;
  var xMin = 0.70, xMax = 1.00;
  var yMin = -0.20, yMax = 1.05;
  var peBal = 0.50;
  var peImb = 0.745;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  p.mouseDragged = function () {
    po = p.constrain(p.map(p.mouseX, 56, p.width - 28, xMin, xMax), xMin, xMax);
  };

  function kappa(obs, chance) {
    return (obs - chance) / (1 - chance);
  }

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 28, T = 44, B = p.height - 52;
    function X(v) { return L + ((v - xMin) / (xMax - xMin)) * (R - L); }
    function Y(v) { return B - ((v - yMin) / (yMax - yMin)) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    var yTicks = [0.0, 0.25, 0.5, 0.75, 1.0];
    for (var i = 0; i < yTicks.length; i++) {
      p.line(L, Y(yTicks[i]), R, Y(yTicks[i]));
    }

    // Zero baseline and left axis
    p.stroke(20, 24, 31);
    p.line(L, Y(0), R, Y(0));
    p.line(L, T, L, B);

    // Balanced curve (cobalt)
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.line(X(xMin), Y(kappa(xMin, peBal)), X(xMax), Y(kappa(xMax, peBal)));

    // Imbalanced curve (teal)
    p.stroke(14, 140, 122);
    p.strokeWeight(2.5);
    p.line(X(xMin), Y(kappa(xMin, peImb)), X(xMax), Y(kappa(xMax, peImb)));

    // Current vertical guide
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1.5);
    p.line(X(po), T, X(po), B);

    var kBal = kappa(po, peBal);
    var kImb = kappa(po, peImb);

    p.noStroke();
    p.fill(36, 70, 216);
    p.circle(X(po), Y(kBal), 9);
    p.fill(255, 79, 31);
    p.circle(X(po), Y(kImb), 10);

    // Axis ticks and labels
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (i = 0; i < yTicks.length; i++) {
      p.text(yTicks[i].toFixed(2), L - 8, Y(yTicks[i]));
    }
    p.textAlign(p.CENTER, p.TOP);
    for (var tx = 0.70; tx <= 1.001; tx += 0.05) {
      p.text(tx.toFixed(2), X(tx), B + 8);
    }
    p.text("Observed agreement between two labellers", (L + R) / 2, B + 28);

    // Readout bar
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Raw: " + (po * 100).toFixed(1) + "%", L, 12);
    p.fill(36, 70, 216);
    p.textAlign(p.CENTER, p.TOP);
    p.text("Balanced (50/50): " + kBal.toFixed(3), (L + R) / 2, 12);
    p.fill(14, 140, 122);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("Imbalanced (85/15): " + kImb.toFixed(3), R, 12);
  };
}
```

## The idea

A data pipeline turns ambiguous human instructions into checked, versioned training examples. Before collecting labels at scale, write a short rubric that defines each class, gives boundary examples, and states what to do when an input is unclear.

**Calibrate human labellers first.** Have two annotators independently label the same small batch inside a labelling tool, without seeing each other's choices. Raw percentage agreement hides a common trap: if most items belong to a single class, two careless labellers can agree almost by accident. Measuring chance-corrected agreement tells you whether the rubric is actually clear. Once annotators agree reliably, store the adjudicated items as a gold evaluation set that stays frozen.

**Generate synthetic data in stages.** A synthetic pipeline feeds seed prompts or task descriptions into a strong teacher model to draft candidate pairs. Because raw model output often repeats patterns, violates JSON schemas, or drifts in accuracy, it passes through sequential filters:

- A **schema and length check** drops truncated replies, blank fields, or malformed formatting.
- A **deduplication step** removes exact and near-duplicate drafts so the dataset keeps variety.
- A **rubric judge** (a separate scoring model or deterministic test suite) rejects incorrect or off-policy outputs.
- A **human spot-check** audits a small random sample of accepted rows to verify the automated judge has not drifted.

**Track provenance for every row.** Save the seed ID, generator settings, filter version, and human review status alongside each example in an object store. When a model later picks up a bad habit, lineage metadata lets you quarantine one faulty batch instead of discarding the whole corpus.

## The formula

To measure whether two annotators agree beyond chance, compute **Cohen's kappa**:

$$
\kappa = \frac{p_o - p_e}{1 - p_e}
$$

Here $p_o$ is the observed fraction of items where both annotators assigned the same label. $p_e = \sum_c p_{A,c}\, p_{B,c}$ is the expected agreement by chance, where $p_{A,c}$ and $p_{B,c}$ are the fractions of items annotator A and annotator B assigned to class $c$. A value of $\kappa = 1$ means perfect agreement, $\kappa = 0$ means agreement no better than chance, and negative values mean worse than chance.

For a synthetic pipeline with $m$ sequential filter stages, each passing a fraction $y_j$ of its input (its stage yield), the accepted count and unit cost are:

$$
N_{\text{accepted}} = N_{\text{raw}} \prod_{j=1}^{m} y_j, \qquad C_{\text{accepted}} = \frac{C_{\text{gen}} + C_{\text{filter}} + C_{\text{review}}}{N_{\text{accepted}}}
$$

Here $N_{\text{raw}}$ is the number of generated drafts, $C_{\text{gen}}$ is the generation cost, $C_{\text{filter}}$ is the automated filtering and judge cost, and $C_{\text{review}}$ is the human spot-check cost.

## The worked example

All numbers below are illustrative.

### Part A: human agreement on safety flagging

Two annotators label $200$ prompts as `safe` or `unsafe`. They agree that $160$ are `safe` and $20$ are `unsafe`, and they disagree on $20$ items ($10$ in each off-diagonal cell):

| Annotator A \ Annotator B | Safe | Unsafe | Row total |
|---|---|---|---|
| Safe | 160 | 10 | 170 (0.85) |
| Unsafe | 10 | 20 | 30 (0.15) |
| Column total | 170 (0.85) | 30 (0.15) | 200 |

Raw agreement is $p_o = (160 + 20) / 200 = 0.90$. Because both annotators mark `safe` $85\%$ of the time and `unsafe` $15\%$ of the time, chance agreement is $p_e = 0.85^2 + 0.15^2 = 0.745$. That gives:

$$
\kappa = \frac{0.90 - 0.745}{1 - 0.745} = 0.608
$$

On a balanced 50/50 split ($p_e = 0.50$), the same $90\%$ raw agreement yields $\kappa = 0.80$. The lower imbalanced score signals that the team should clarify the `unsafe` rubric before scaling up annotation.

### Part B: synthetic yield and unit cost

Suppose a team generates $N_{\text{raw}} = 10{,}000$ synthetic instruction-response pairs with three filter stages:

| Stage | Pass rate $y_j$ | Remaining rows |
|---|---|---|
| Schema and length check | 0.85 | 8,500 |
| Deduplication | 0.80 | 6,800 |
| Rubric judge | 0.75 | 5,100 |

The overall yield is $0.85 \times 0.80 \times 0.75 = 0.51$, leaving $5{,}100$ accepted rows. Assume illustrative costs of \$12.00 for generation, \$8.00 for automated filtering and judging, and human spot-checking on $5\%$ of accepted rows ($255$ items at \$0.40 each, or \$102.00). Total cost is \$122.00, so the effective cost per accepted example is $\$122.00 / 5{,}100 = \$0.0239$. Fully human-labelling those $5{,}100$ items at an illustrative \$0.80 each would cost \$4,080.00, which is $33.4$ times more expensive.

## Code

This script reproduces both parts of the worked example using NumPy and prints the exact values quoted above.

```python
import numpy as np

# Part A: Cohen's kappa on 200 dual-labelled safety items
# Rows = annotator A, Cols = annotator B; order = [safe, unsafe]
cm = np.array([[160, 10],
               [10, 20]], dtype=float)
total = cm.sum()
p_o = np.trace(cm) / total
p_a = cm.sum(axis=1) / total
p_b = cm.sum(axis=0) / total
p_e = float(np.sum(p_a * p_b))
kappa = (p_o - p_e) / (1.0 - p_e)

print("total_items:", int(total))
print("p_o:", round(float(p_o), 3))
print("annotator_a_marginals:", [round(float(x), 3) for x in p_a])
print("annotator_b_marginals:", [round(float(x), 3) for x in p_b])
print("p_e:", round(p_e, 3))
print("kappa:", round(float(kappa), 3))

# Comparison: balanced split with the same raw agreement p_o = 0.90
p_e_bal = 0.5 * 0.5 + 0.5 * 0.5
kappa_bal = (p_o - p_e_bal) / (1.0 - p_e_bal)
print("balanced_p_e:", round(p_e_bal, 3), "balanced_kappa:", round(float(kappa_bal), 3))

# Part B: Synthetic data pipeline yield and cost (illustrative)
n_raw = 10000
yields = [("schema_and_length", 0.85), ("deduplication", 0.80), ("rubric_judge", 0.75)]
count = n_raw
overall_yield = 1.0
for name, y in yields:
    count = int(round(count * y))
    overall_yield *= y
    print(f"after_{name}:", count)

print("overall_yield:", round(overall_yield, 3))

cost_gen = 12.00
cost_filter = 8.00
spot_check_frac = 0.05
spot_check_items = int(round(count * spot_check_frac))
spot_check_unit = 0.40
cost_review = spot_check_items * spot_check_unit
total_synth_cost = cost_gen + cost_filter + cost_review
cost_per_accepted = total_synth_cost / count

human_unit = 0.80
total_human_cost = count * human_unit
cost_ratio = total_human_cost / total_synth_cost

print("spot_check_items:", spot_check_items)
print("cost_review:", round(cost_review, 2))
print("total_synth_cost:", round(total_synth_cost, 2))
print("cost_per_accepted:", round(cost_per_accepted, 4))
print("total_human_cost:", round(total_human_cost, 2))
print("human_to_synth_ratio:", round(cost_ratio, 1))
```

## Where this shows up in LLMs

Modern post-training mixes human-curated evaluation and preference sets with large synthetic corpora filtered by automated judges and executable checks (such as unit tests for code or exact verifiers for math). Without agreement scores and human spot-checks, errors from a teacher model or judge silently compound across training runs.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why can two annotators reach 90% raw agreement on an imbalanced safety task while still having a moderate Cohen's kappa?",
      "options": [
        "Because Cohen's kappa ignores all items labelled as unsafe",
        "Because the majority class inflates the agreement expected by pure chance",
        "Because raw agreement is always divided by the number of classes",
        "Because kappa only works on datasets with at least 10,000 rows"
      ],
      "answer": 1,
      "explain": "When 85% of items are labelled safe, two independent annotators agree on safe items very often by chance alone. Subtracting chance agreement reveals the true disagreement on the rare unsafe class."
    },
    {
      "q": "In the worked example's synthetic pipeline, which single line item makes up the largest share of the $122.00 total cost?",
      "options": [
        "Teacher model generation ($12.00)",
        "Automated filtering and judging ($8.00)",
        "Human spot-checking on 5% of accepted rows ($102.00)",
        "Deduplication storage fees"
      ],
      "answer": 2,
      "explain": "Even at a 5% sample rate, reviewing 255 accepted items at $0.40 each costs $102.00, far more than generation ($12.00) or automated filtering ($8.00). Human time is usually the bottleneck you budget carefully."
    },
    {
      "q": "If a pipeline multiplies the yields of three stages (0.85, 0.80, and 0.75) starting from 10,000 raw drafts, how many accepted rows remain?",
      "options": [
        "5,100",
        "8,000",
        "2,400",
        "7,500"
      ],
      "answer": 0,
      "explain": "Sequential pass rates multiply: 10,000 x 0.85 x 0.80 x 0.75 = 5,100 rows (an overall yield of 0.51). Adding or averaging the pass rates gives the wrong count."
    },
    {
      "q": "What is the main risk of skipping human spot-checks in a synthetic data pipeline?",
      "options": [
        "The training script can no longer read JSON files",
        "Model weights become strictly read-only",
        "Deduplication deletes every row in the dataset",
        "Bias or mistakes shared by the teacher model and automated judge slip into training undetected"
      ],
      "answer": 3,
      "explain": "Automated judges often share blind spots with the model that generated the drafts. A small random human audit catches silent quality drift before you spend compute training on bad data."
    }
  ]
}
```
