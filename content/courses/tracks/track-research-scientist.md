---
title: "Track: research scientist"
summary: "A twelve-week track for posing original ML questions, designing controlled experiments, testing claims statistically and writing clear research notes."
---

A research scientist turns vague curiosity into falsifiable claims and solid evidence. You read papers sceptically, isolate variables with strong baselines, measure uncertainty, and write up both positive and negative results clearly. This track arranges twelve weeks at ten hours per week across the courses on this site.

Drag left and right in the sketch below to change the number of evaluation examples $n$. Watch the 95% confidence intervals around a 70.0% baseline and a 74.0% candidate shrink until they stop overlapping and the difference interval separates from zero.

```p5
// @title Evaluation sample size and confidence intervals
// @height 340
// @caption Drag left and right or press arrow keys over the canvas to change sample size n.
function sketch(p, size) {
  var n = 200;
  var p1 = 0.70;
  var p2 = 0.74;
  var z = 1.96;
  function updateN(mx) {
    var L = 56, R = p.width - 28;
    n = Math.round(p.constrain(p.map(mx, L, R, 100, 2200), 100, 2200));
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) updateN(p.mouseX);
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) updateN(p.mouseX);
  };
  p.keyPressed = function () {
    if (p.mouseX < 0 || p.mouseX > p.width || p.mouseY < 0 || p.mouseY > p.height) return;
    if (p.keyCode === p.RIGHT_ARROW) { n = Math.min(2200, n + 50); return false; }
    if (p.keyCode === p.LEFT_ARROW) { n = Math.max(100, n - 50); return false; }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 66, R = p.width - 28, T = 52, B = p.height - 104;
    var xMin = 0.60, xMax = 0.84;
    function X(val) { return L + ((val - xMin) / (xMax - xMin)) * (R - L); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var v = 0.60; v <= 0.841; v += 0.04) {
      var gx = X(v);
      p.line(gx, T, gx, B);
    }
    p.noStroke();
    p.textSize(13);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (v = 0.60; v <= 0.841; v += 0.04) {
      p.text(Math.round(v * 100) + "%", X(v), B + 6);
    }
    var hw1 = z * Math.sqrt(p1 * (1 - p1) / n);
    var hw2 = z * Math.sqrt(p2 * (1 - p2) / n);
    var seDiff = Math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n);
    var diffLo = (p2 - p1) - z * seDiff;
    var diffHi = (p2 - p1) + z * seDiff;
    var sig = diffLo > 0;
    var y1 = T + (B - T) * 0.34;
    var y2 = T + (B - T) * 0.68;
    p.stroke(36, 70, 216);
    p.strokeWeight(4);
    p.line(X(p1 - hw1), y1, X(p1 + hw1), y1);
    p.fill(36, 70, 216);
    p.noStroke();
    p.circle(X(p1), y1, 10);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("Baseline 70.0% (+/- " + (hw1 * 100).toFixed(1) + "%)", L + 4, y1 - 12);
    p.stroke(sig ? 14 : 255, sig ? 140 : 79, sig ? 122 : 31);
    p.strokeWeight(4);
    p.line(X(p2 - hw2), y2, X(p2 + hw2), y2);
    p.fill(sig ? 14 : 255, sig ? 140 : 79, sig ? 122 : 31);
    p.noStroke();
    p.circle(X(p2), y2, 10);
    p.fill(20, 24, 31);
    p.text("Candidate 74.0% (+/- " + (hw2 * 100).toFixed(1) + "%)", L + 4, y2 - 12);
    p.fill(sig ? 14 : 255, sig ? 140 : 79, sig ? 122 : 31);
    p.textAlign(p.LEFT, p.CENTER);
    p.text(sig ? "Difference CI excludes zero" : "Difference CI crosses zero", L + 4, 22);
    p.stroke(20, 24, 31, 30);
    p.line(20, p.height - 62, p.width - 20, p.height - 62);
    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("n = " + n + " items per model  |  SE(diff) = " + seDiff.toFixed(4), 24, p.height - 50);
    p.fill(110, 118, 129);
    p.text("95% CI for difference: [" + (diffLo >= 0 ? "+" : "") + (diffLo * 100).toFixed(1) + "%, " + (diffHi >= 0 ? "+" : "") + (diffHi * 100).toFixed(1) + "%]", 24, p.height - 28);
  };
}
```

## The role

Research scientists ask why a method works, when it breaks and what simpler idea could replace it. You derive small models on paper, check assumptions with diagnostic plots, run multi-seed comparisons against tuned baselines, and share findings through technical notes, papers and peer review.

This differs from a research engineer, who spends a larger fraction of time on kernel speed, distributed stability and production codebases. It also differs from an infrastructure engineer, who optimises serving latency, cost and uptime. Scientists still write code every day, mostly to test hypotheses cleanly and inspect failure modes.

## Courses on this site

Start with `python` if you need comfort with arrays and scripts. The track builds upward through these folders:

- Mathematical core: `math`, `ml`, `dl` (probability, KL divergence, concentration inequalities, causal inference, calibration, double descent).
- Modern models: `nlp`, `arch`, `train`, `multimodal` (perplexity, attention variants, state-space models, scaling laws, alignment objectives, reward hacking, vision and audio).
- Critical reading and practice: `papers`, `labs`, `research`, `projects` (landmark walkthroughs, reproducing fits, statistical testing, probing, sparse autoencoder probe, peer review).

## The formulas

Evaluating whether a candidate beats a baseline requires measuring sampling noise. For an independent binary accuracy estimate $\hat{p}$ over $n$ examples, the standard error is:

$$
\text{SE}(\hat{p}) = \sqrt{\frac{\hat{p}(1-\hat{p})}{n}}
$$

To plan a two-sided comparison at significance $\alpha = 0.05$ ($z_{\alpha/2} = 1.96$) and 80% statistical power ($z_{\beta} = 0.84$) for detecting a difference $\Delta$ around pooled accuracy $\bar{p}$, the equal-sample rule is:

$$
n \approx \left\lceil \frac{(z_{\alpha/2} + z_{\beta})^2 \cdot 2\bar{p}(1-\bar{p})}{\Delta^2} \right\rceil
$$

Here $n$ is items per model, $\bar{p} = (p_1 + p_2) / 2$ is pooled accuracy, and $\Delta = p_2 - p_1$ is the target effect size. Note that when both models are scored on the same prompts, paired tests often require fewer items because prompt difficulty cancels out.

## Worked example

Consider an illustrative comparison between a baseline at $\hat{p}_1 = 0.70$ and a candidate at $\hat{p}_2 = 0.74$, a gain of $\Delta = 0.04$ (4 percentage points) with pooled accuracy $\bar{p} = 0.72$.

At $n = 200$ items per model, the baseline standard error is $\sqrt{0.70 \times 0.30 / 200} = 0.0324$ (a 95% half-width of 0.0635). The standard error of the difference is $0.0449$, giving a 95% interval of $[-0.048, +0.128]$. It crosses zero, so the apparent 4-point gain is inconclusive.

Raising the benchmark to $n = 1{,}000$ items cuts the difference standard error to $0.0201$. The 95% interval becomes $[+0.001, +0.079]$, just above zero (the zero-crossing threshold is $n = 969$). To reach 80% power reliably before running the experiment, plug $(1.96 + 0.84)^2 \cdot 2(0.72)(0.28) / 0.04^2$, which rounds up to $n = 1{,}976$ items per model.

## Twelve-week plan

Each week assumes 10 hours of reading, derivation and controlled experimentation (120 hours total: 34 h math/ML/DL, 28 h models/training, 30 h papers/labs, 28 h research/writing).

| Week | Focus | Folders | Weekly deliverable | Hours |
|---|---|---|---|---|
| 1 | Matrix calculus, KL, MLE and Bayes | `math` | Short derivation note on cross-entropy | 10 |
| 2 | Concentration bounds, Monte Carlo, causality | `math` | Variance reduction comparison script | 10 |
| 3 | Generalisation, calibration and uncertainty | `ml` | Calibration curve analysis | 10 |
| 4 | Backprop, residual nets and double descent | `dl`, `ml` | Notes on bias-variance and scaling | 10 |
| 5 | Tokenisation, perplexity and decoding | `nlp` | Perplexity comparison on toy corpora | 10 |
| 6 | Attention, MoE and state-space models | `arch` | Architectural trade-off matrix | 10 |
| 7 | Scaling laws, post-training and reward hacking | `train` | Failure-mode catalogue for alignment | 10 |
| 8 | Vision, audio and multimodal evaluation | `multimodal` | Evaluation rubric across modalities | 10 |
| 9 | Landmark papers and power-law fits | `papers`, `labs` | Reproduce Chinchilla fit and LoRA math | 10 |
| 10 | Interactive attention, MoE and diffusion labs | `labs`, `papers` | Critical summary of two papers | 10 |
| 11 | Experimental design, probing and stats | `research`, `projects` | Sparse autoencoder probe experiment | 10 |
| 12 | Research note, ethics and mock rebuttal | `research`, `papers` | Four-page note with CIs and rebuttal | 10 |

## Capstone

Execute a focused mini-paper using `research`, `papers` and `projects`. Pick one testable claim, such as a scaling exponent from Hoffmann et al., "Training Compute-Optimal Large Language Models" (2022), an attention-scaling curve inspired by Vaswani et al., "Attention Is All You Need" (2017), or a probing finding from the sparse autoencoder project. State a falsifiable hypothesis before running code, compare against a strong baseline across multiple seeds, report confidence intervals and failure cases, and write a four-page research note plus a short rebuttal addressing two likely reviewer objections.

## Try it in Python

This script reproduces the standard errors, confidence intervals, sample sizes and twelve-week hour split.

```python
import math

p1, p2 = 0.70, 0.74
delta = p2 - p1
p_bar = (p1 + p2) / 2
z_alpha, z_beta = 1.96, 0.84

for n in (200, 1000):
    se1 = math.sqrt(p1 * (1 - p1) / n)
    se_diff = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
    lo = delta - z_alpha * se_diff
    hi = delta + z_alpha * se_diff
    print(f"n={n}: se1={se1:.4f}, hw1={z_alpha * se1:.4f}, se_diff={se_diff:.4f}, ci=[{lo:+.3f}, {hi:+.3f}]")

n_zero = math.ceil((z_alpha ** 2 * 2 * p_bar * (1 - p_bar)) / (delta ** 2))
n_pow = math.ceil(((z_alpha + z_beta) ** 2 * 2 * p_bar * (1 - p_bar)) / (delta ** 2))
se_pow = math.sqrt(p1 * (1 - p1) / n_pow + p2 * (1 - p2) / n_pow)
print("n_ci_zero:", n_zero, "n_power_80:", n_pow)
print(f"ci_at_power: [{delta - z_alpha * se_pow:+.3f}, {delta + z_alpha * se_pow:+.3f}]")

weeks = [
    (8, 0, 1, 1), (8, 0, 1, 1), (7, 1, 1, 1), (7, 1, 1, 1),
    (1, 6, 2, 1), (1, 6, 2, 1), (1, 6, 2, 1), (1, 6, 2, 1),
    (0, 1, 7, 2), (0, 1, 7, 2), (0, 0, 2, 8), (0, 0, 2, 8),
]
totals = [sum(w[i] for w in weeks) for i in range(4)]
print("total_hours:", sum(totals), "pillar_hours:", totals)
```

## Where this shows up in LLMs

Small benchmark differences regularly drive expensive pretraining and post-training decisions in modern LLM labs. Without sample-size checks, contamination audits and multi-seed intervals, teams risk promoting random noise over a simpler baseline. Clear hypotheses and honest negative results save months of wasted compute.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "With 200 items per model in the worked example, why is a 4-point accuracy gain (74% vs 70%) inconclusive?",
      "options": [
        "The 95% confidence interval for the difference spans -4.8% to +12.8%, crossing zero",
        "Binary accuracy cannot be compared above 50%",
        "A 4-point gain is never practically useful",
        "The pooled accuracy p_bar must equal 0.50"
      ],
      "answer": 0,
      "explain": "At n = 200, sampling noise creates a difference standard error of 0.0449, so the 95% interval comfortably includes zero and even negative differences."
    },
    {
      "q": "Why does the 80%-power sample size formula require roughly 1,976 items instead of 969 items?",
      "options": [
        "It replaces the binomial variance with a uniform variance",
        "It accounts for data contamination automatically",
        "It adds the beta term (z_beta = 0.84) so a true 4-point effect is detected 80% of the time rather than 50%",
        "It doubles the confidence level from 95% to 99%"
      ],
      "answer": 2,
      "explain": "Setting only the CI half-width equal to delta leaves a coin-flip chance of missing a true effect of size delta. Adding z_beta pushes detection power to 80%."
    },
    {
      "q": "When comparing two models on the exact same set of evaluation prompts, what is typically true about a paired test compared with the independent formula?",
      "options": [
        "It always forbids computing confidence intervals",
        "It often needs fewer items because shared prompt difficulty cancels out",
        "It guarantees zero benchmark contamination",
        "It makes the standard error grow linearly with n"
      ],
      "answer": 1,
      "explain": "Pairing removes variance caused by easy versus hard questions appearing unequally between two samples, narrowing the interval for the difference."
    },
    {
      "q": "Which habit belongs most centrally to the research scientist capstone?",
      "options": [
        "Tuning HTTP keep-alive timeouts for a streaming API",
        "Migrating container images between registries",
        "Benchmarking only the winning seed without mentioning failures",
        "Stating a falsifiable hypothesis upfront, comparing across seeds and reporting CIs and failure modes"
      ],
      "answer": 3,
      "explain": "Scientific credibility depends on pre-stated questions, honest baselines, uncertainty estimates and transparent reporting of failures."
    }
  ]
}
```
