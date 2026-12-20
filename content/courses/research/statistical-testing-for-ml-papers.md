---
title: "Statistical testing for ML papers"
summary: "Choose the right significance test for paired predictions, compute exact p-values and effect sizes, and control false discoveries across comparisons."
---

Suppose model A scores 0.750 and model B scores 0.690 on the same 200 test questions. The earlier lesson on benchmarks introduced confidence intervals, test-set guards, and simple Bonferroni correction. Here we turn those ideas into concrete hypothesis tests you can actually run and report in a paper: McNemar's test, the paired bootstrap test, and Holm-Bonferroni correction.

Drag left and right in the sketch below to change $b$ (questions where A is right and B is wrong) while total disagreements stay fixed at $b + c = 20$. Watch the exact two-sided McNemar p-value drop below the 0.05 threshold once the split becomes uneven enough (at $b = 15, c = 5$, or the mirror image $b = 5, c = 15$).

```p5
// @title Exact McNemar test for 20 disagreements
// @height 340
// @caption Drag left and right to change b (A right, B wrong) with b + c = 20 fixed. Watch p cross 0.05.
function sketch(p, size) {
  var b = 15;
  var n = 20;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    b = Math.round(p.constrain(p.map(p.mouseX, 90, p.width - 50, 0, n), 0, n));
  };
  function binomComb(nn, k) {
    var r = 1;
    for (var i = 1; i <= k; i++) {
      r = r * (nn - i + 1) / i;
    }
    return r;
  }
  function exactP(bb, nn) {
    var kmin = Math.min(bb, nn - bb);
    var sum = 0;
    for (var k = 0; k <= kmin; k++) {
      sum += binomComb(nn, k);
    }
    return Math.min(1, 2 * sum / Math.pow(2, nn));
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var c = n - b;
    var pv = exactP(b, n);
    var sig = pv < 0.05;

    var L = 120, R = p.width - 42, T = 66, B = p.height - 86;
    function X(val) { return L + (val / n) * (R - L); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= n; g += 5) {
      p.line(X(g), T, X(g), B);
    }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);

    // Midpoint marker (10 vs 10)
    p.stroke(110, 118, 129);
    p.strokeWeight(1.5);
    p.line(X(10), T - 6, X(10), B + 4);

    // Bars for b and c
    var bh = 42;
    var y1 = T + 26;
    var y2 = y1 + bh + 28;
    p.noStroke();
    p.fill(sig ? 14 : 36, sig ? 140 : 70, sig ? 122 : 216);
    p.rect(L, y1, Math.max(2, X(b) - L), bh, 3);
    p.fill(255, 79, 31);
    p.rect(L, y2, Math.max(2, X(c) - L), bh, 3);

    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text("A only (b)", L - 10, y1 + bh / 2);
    p.text("B only (c)", L - 10, y2 + bh / 2);
    p.textAlign(p.LEFT, p.CENTER);
    p.text(b, X(b) + 6, y1 + bh / 2);
    p.text(c, X(c) + 6, y2 + bh / 2);

    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (g = 0; g <= n; g += 5) { p.text(g, X(g), B + 8); }
    p.text("count out of 20 discordant pairs", (L + R) / 2, B + 28);

    // Top status readout
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("b = " + b + ", c = " + c + "   exact two-sided p = " + pv.toFixed(4), L, 16);
    p.fill(sig ? 14 : 110, sig ? 140 : 118, sig ? 122 : 129);
    p.text(sig ? "below alpha = 0.05 (reject equal error rates)" : "at or above alpha = 0.05 (do not reject)", L, 36);
  };
}
```

## The idea

When two models predict labels on the *same* test set, every example produces a pair of outcomes. Most items are easy or hard for both models, so both get them right or both get them wrong. Those shared outcomes tell you nothing about which model wins. Only the **discordant pairs** (where exactly one model is right) decide the comparison.

Choosing the right test depends on the metric, as summarized in Dror et al. (2018), "The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing":

- **Binary correctness (accuracy).** Use **McNemar's test** (McNemar, 1947, "Note on the sampling error of the difference between correlated proportions or percentages"). It focuses solely on the discordant counts $b$ and $c$. When $b + c$ is small (often under 25), use the exact two-sided binomial p-value instead of the chi-square approximation.
- **Corpus-level metrics (F1, BLEU, log loss).** Use a **paired bootstrap test**. Resample the test indices with replacement, recompute the paired difference each time, and inspect both the 95 percent interval and the centered p-value.
- **Effect size and p-value together.** A p-value asks whether a difference could arise under the null hypothesis of equal performance. On a massive dataset, a tiny gain of 0.1 percentage points can produce a small p-value without mattering in practice. Always report the raw difference $\Delta$ and its confidence interval next to the p-value.

## The formulas

Arrange the $n$ paired binary outcomes into four counts: $a$ (both correct), $b$ (A right, B wrong), $c$ (A wrong, B right), and $d$ (both wrong). The accuracy gain is $\Delta = (b - c) / n$.

The continuity-corrected McNemar statistic is:

$$
\chi^2 = \frac{(|b - c| - 1)^2}{b + c}
$$

Here $b$ and $c$ are the discordant counts, and subtracting 1 adjusts a discrete count to a continuous chi-square distribution with 1 degree of freedom (cutoff 3.841 at $\alpha = 0.05$). Under the null hypothesis that both models have equal error rates, $b$ follows a binomial distribution with $b + c$ trials and probability $0.5$. The exact two-sided p-value sums both tails:

$$
p_{\text{exact}} = \min\!\left(1,\; 2 \sum_{k=0}^{\min(b, c)} \binom{b + c}{k} 0.5^{b + c}\right)
$$

When running $m$ comparisons at once, the **Holm-Bonferroni** step-down rule (Holm, 1979, "A simple sequentially rejective multiple test procedure") controls the family-wise error rate while keeping more power than plain Bonferroni. Sort the p-values from smallest to largest as $p_{(1)} \le \dots \le p_{(m)}$, and compare each against $\alpha / (m - r + 1)$ for rank $r = 1, \dots, m$. Stop rejecting at the first rank that fails.

## The worked example

Consider two models tested on the same $n = 200$ illustrative questions:

| Outcome | Count | Meaning |
|---|---:|---|
| $a$ | 132 | Both A and B correct |
| $b$ | 18 | A correct, B wrong |
| $c$ | 6 | A wrong, B correct |
| $d$ | 44 | Both A and B wrong |

Model A achieves accuracy $(132 + 18) / 200 = 0.750$, and model B achieves $(132 + 6) / 200 = 0.690$. The paired gain is $\Delta = +0.060$ (6.0 percentage points).

- **McNemar's test.** There are $b + c = 24$ discordant pairs. The continuity-corrected statistic is $(|18 - 6| - 1)^2 / 24 = 121 / 24 = 5.042$, giving $p = 0.0247$. The exact two-sided binomial p-value is $0.0227$. Both sit below $\alpha = 0.05$.
- **Why pairing matters.** If you ignored pairing and ran an unpaired two-proportion z-test on the same totals, the standard error would jump to $0.0449$, giving $z = 1.336$ and $p = 0.1814$. You would miss the difference completely.
- **Paired bootstrap.** Resampling the 200 signed differences 10,000 times yields a 95 percent confidence interval of $+0.015$ to $+0.110$ and a centered two-sided p-value of $0.0177$.
- **Holm-Bonferroni check.** Suppose this study ran $m = 3$ model pairs at $\alpha = 0.05$: A vs C ($p = 0.0120$, illustrative), A vs B ($p = 0.0227$), and B vs C ($p = 0.0410$, illustrative). Plain Bonferroni uses a flat cutoff of $0.05 / 3 = 0.0167$ and rejects only A vs C. Holm-Bonferroni tests rank 1 ($0.0120 \le 0.0167$), rank 2 ($0.0227 \le 0.0250$), and rank 3 ($0.0410 \le 0.0500$), rejecting all three.

## Code

This script reproduces every statistic, p-value, bootstrap interval, and Holm-Bonferroni step above.

```python
import math
import numpy as np

a, b, c, d = 132, 18, 6, 44
n = a + b + c + d
acc_a = (a + b) / n
acc_b = (a + c) / n
delta = acc_a - acc_b
print(f"n={n}, acc_a={acc_a:.3f}, acc_b={acc_b:.3f}, delta={delta:+.3f}")

# McNemar's test (continuity-corrected and exact binomial)
n_disc = b + c
chi2_cc = (abs(b - c) - 1) ** 2 / n_disc
p_chi2_cc = math.erfc(math.sqrt(chi2_cc / 2.0))
k_min = min(b, c)
tail = sum(math.comb(n_disc, k) for k in range(k_min + 1)) / (2 ** n_disc)
p_exact = min(1.0, 2.0 * tail)
print(f"discordant={n_disc}, chi2_cc={chi2_cc:.3f}, p_chi2_cc={p_chi2_cc:.4f}")
print(f"exact two-sided binomial p={p_exact:.4f}")

# Unpaired two-proportion z-test for contrast
p_pool = ((a + b) + (a + c)) / (2 * n)
se_unpaired = math.sqrt(2 * p_pool * (1 - p_pool) / n)
z_unpaired = delta / se_unpaired
p_unpaired = math.erfc(abs(z_unpaired) / math.sqrt(2.0))
print(f"unpaired se={se_unpaired:.4f}, z={z_unpaired:.3f}, p={p_unpaired:.4f}")

# Paired bootstrap 95% CI and centered two-sided p-value
diffs = np.array([0] * a + [1] * b + [-1] * c + [0] * d, dtype=float)
rng = np.random.default_rng(0)
idx = rng.integers(0, n, size=(10000, n))
boot_deltas = diffs[idx].mean(axis=1)
low, high = np.percentile(boot_deltas, [2.5, 97.5])
centered = boot_deltas - delta
p_boot = float(np.mean(np.abs(centered) >= abs(delta) - 1e-12))
print(f"paired bootstrap 95% CI: {low:+.3f} to {high:+.3f}")
print(f"paired bootstrap p={p_boot:.4f}")

# Holm-Bonferroni across m = 3 comparisons at alpha = 0.05
alpha = 0.05
tests = sorted([("A vs C", 0.012), ("A vs B", round(p_exact, 4)), ("B vs C", 0.041)], key=lambda x: x[1])
m = len(tests)
rejected = True
for rank, (label, pv) in enumerate(tests, start=1):
    cutoff = alpha / (m - rank + 1)
    if rejected and pv <= cutoff:
        decision = "reject null"
    else:
        rejected = False
        decision = "do not reject"
    print(f"rank {rank}: {label} p={pv:.4f} vs cutoff={cutoff:.4f} -> {decision}")
```

## Where this shows up in LLMs

Evaluation harnesses run multiple prompts, checkpoints, or decoding settings over the same benchmark questions. Paired tests like McNemar's test and the paired bootstrap catch real improvements without being swamped by easy or hard items, while effect sizes prevent chasing tiny gains that vanish across prompt templates. When a paper ablates four techniques against a baseline, Holm-Bonferroni keeps false discoveries in check without discarding genuine wins.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In McNemar's test, which counts from the 2x2 table determine the p-value?",
      "options": [
        "Only the discordant counts b and c where the two models disagree",
        "Only the concordant counts a and d where both models agree",
        "The total number of training tokens",
        "The average model confidence on wrong answers"
      ],
      "answer": 0,
      "explain": "Items where both models agree (a and d) cancel out when comparing their accuracy. Only disagreements (b and c) distinguish which model performs better."
    },
    {
      "q": "In the worked example, why did the unpaired z-test give p = 0.1814 while exact McNemar gave p = 0.0227 on the exact same 200 items?",
      "options": [
        "McNemar's test assumes 2,000 items instead of 200",
        "The unpaired test ignores that both models answered the same items, so item difficulty inflates the standard error",
        "The unpaired test uses a different definition of accuracy",
        "McNemar's test always multiplies p-values by ten"
      ],
      "answer": 1,
      "explain": "Pairing removes variance from shared easy and hard items. Ignoring that pairing inflated the standard error to 0.0449, masking the 6.0-point gain."
    },
    {
      "q": "In the worked example's Holm-Bonferroni check (alpha = 0.05, m = 3), which comparison would plain Bonferroni fail to reject that Holm-Bonferroni does reject?",
      "options": [
        "None of them",
        "A vs C only",
        "All three comparisons",
        "Both A vs B and B vs C"
      ],
      "answer": 3,
      "explain": "Plain Bonferroni applies a flat cutoff of 0.0167 to every comparison, so A vs B (0.0227) and B vs C (0.0410) both fail. Holm-Bonferroni steps the cutoff up to 0.0250 and 0.0500, rejecting all three."
    },
    {
      "q": "When is the paired bootstrap test preferred over McNemar's test?",
      "options": [
        "When you have no test set",
        "When the metric is always 0 or 1 per item",
        "When the evaluation metric is a non-binary or corpus-level score such as F1 or BLEU",
        "When you want to avoid computing a confidence interval"
      ],
      "answer": 2,
      "explain": "McNemar's test requires binary correct/incorrect outcomes per item. The paired bootstrap works directly on general metrics and gives a confidence interval at the same time."
    }
  ]
}
```
