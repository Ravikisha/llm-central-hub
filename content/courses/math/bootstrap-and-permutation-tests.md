---
title: "Bootstrap and permutation tests"
summary: "Resampling methods estimate confidence intervals and p-values directly from your data without assuming bell-shaped errors or tidy textbook formulas."
---

Classical tests like the $z$-test lean on clean distributions, usually normal averages or simple binary proportions. Real LLM evaluations are messier: judge rubric scores skew sharply, F1 is a ratio, and sample sizes can be small. Bootstrap and permutation tests replace closed-form assumptions with fast computer resampling.

Drag left and right in the sketch below to change the number of bootstrap resamples $B$ drawn from the eight illustrative rubric scores of Prompt B. Watch the cobalt histogram settle into a smooth bell as $B$ grows, and notice how the orange 95% interval markers stop jumping around.

```p5
// @title Bootstrap distribution of a sample mean
// @height 340
// @caption Drag left and right to change the number of bootstrap resamples B and watch the 95% interval stabilise.
function sketch(p, size) {
  var B = 400;
  var scores = [7.0, 8.0, 6.5, 7.5, 8.5, 6.0, 7.5, 9.0];
  var maxB = 2000;
  var allMeans = [];
  var seed = 42;
  function rand() {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
    for (var b = 0; b < maxB; b++) {
      var sum = 0;
      for (var i = 0; i < scores.length; i++) {
        sum += scores[Math.floor(rand() * scores.length)];
      }
      allMeans.push(sum / scores.length);
    }
  };
  p.mouseDragged = function () {
    B = Math.round(p.constrain(p.map(p.mouseX, 40, p.width - 40, 30, maxB), 30, maxB));
  };
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      B = Math.round(p.constrain(p.map(p.mouseX, 40, p.width - 40, 30, maxB), 30, maxB));
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 44, R = p.width - 24, T = 44, B_y = p.height - 46;
    var xMin = 6.2, xMax = 8.8;
    var numBins = 22;
    var counts = [];
    for (var k = 0; k < numBins; k++) counts.push(0);

    var subset = allMeans.slice(0, B);
    for (var i = 0; i < subset.length; i++) {
      var idx = Math.floor(((subset[i] - xMin) / (xMax - xMin)) * numBins);
      if (idx >= 0 && idx < numBins) counts[idx]++;
    }
    var maxC = 1;
    for (k = 0; k < numBins; k++) if (counts[k] > maxC) maxC = counts[k];

    var sorted = subset.slice().sort(function (a, b) { return a - b; });
    var lo = sorted[Math.floor(0.025 * (sorted.length - 1))];
    var hi = sorted[Math.floor(0.975 * (sorted.length - 1))];

    function X(v) { return L + ((v - xMin) / (xMax - xMin)) * (R - L); }
    var barW = (R - L) / numBins;

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(L, B_y, R, B_y);

    p.noStroke();
    p.fill(36, 70, 216);
    for (k = 0; k < numBins; k++) {
      var h = (counts[k] / maxC) * (B_y - T - 14);
      p.rect(L + k * barW + 1, B_y - h, Math.max(barW - 2, 1), h);
    }

    p.stroke(255, 79, 31);
    p.strokeWeight(2.5);
    p.line(X(lo), T + 8, X(lo), B_y);
    p.line(X(hi), T + 8, X(hi), B_y);

    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    p.line(X(7.5), T + 8, X(7.5), B_y);

    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("B = " + B + " resamples   95% CI: [" + lo.toFixed(2) + ", " + hi.toFixed(2) + "]   sample mean = 7.50", L, 20);

    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (var tick = 6.5; tick <= 8.51; tick += 0.5) {
      p.text(tick.toFixed(1), X(tick), B_y + 7);
    }
    p.text("resampled mean score of Prompt B", (L + R) / 2, B_y + 26);

    p.fill(255, 79, 31);
    p.textAlign(p.CENTER, p.BOTTOM);
    p.text("2.5%", X(lo), T + 6);
    p.text("97.5%", X(hi), T + 6);
  };
}
```

## The idea

The **bootstrap** (introduced by Bradley Efron in "Bootstrap Methods: Another Look at the Jackknife", 1979) treats your observed sample as a miniature stand-in for the unknown population. To build one bootstrap sample of size $n$, you draw $n$ items from your sample *with replacement*. Some original items appear twice or three times, and others are left out. You compute your statistic $\theta^*$ (a mean, median, F1 score, or difference between two prompts) on that resample. Repeat $B$ times to get an empirical distribution of plausible values.

The **permutation test** answers a slightly different question: could the gap between two groups happen if the group labels meant nothing? Under that null hypothesis, the two groups are exchangeable. So you pool both groups together, randomly shuffle the labels many times, split them back into sizes $n_A$ and $n_B$, and recompute the difference each time.

Keep the difference straight:

- **Bootstrap** samples *with replacement* inside each group to measure uncertainty (standard error and confidence intervals).
- **Permutation** shuffles *without replacement* across pooled groups to test a null hypothesis (exact or Monte Carlo $p$-value).

## The formula

Given $B$ bootstrap statistics $\theta^*_1, \dots, \theta^*_B$ with average $\bar{\theta}^*$, the bootstrap standard error is:

$$
\widehat{\text{SE}}_{\text{boot}} = \sqrt{\frac{1}{B - 1}\sum_{b=1}^{B}(\theta^*_b - \bar{\theta}^*)^2}
$$

Here $B$ is the number of resamples, $\theta^*_b$ is the statistic computed on resample $b$, and $\bar{\theta}^*$ is the mean across all $B$ resamples. The 95% **percentile interval** simply takes the 2.5th and 97.5th percentiles of the sorted bootstrap values.

For a two-sided permutation test with observed statistic $T_{\text{obs}}$ and $B$ random shuffles producing $T_1, \dots, T_B$, the Monte Carlo $p$-value is:

$$
p = \frac{1 + \sum_{b=1}^{B} \mathbf{1}\bigl(|T_b| \ge |T_{\text{obs}}|\bigr)}{B + 1}
$$

Here $\mathbf{1}(\cdot)$ equals 1 when the shuffled gap is at least as extreme as the observed gap and 0 otherwise. Adding 1 to both numerator and denominator counts the observed labeling itself and guarantees $p$ is never zero.

## The worked example

Compare two illustrative sets of rubric scores (0 to 10) across 8 prompts each:

| Group | Scores | Mean |
|---|---|---|
| Prompt A | 5.5, 6.0, 6.5, 5.0, 7.0, 6.0, 5.5, 6.5 | 6.0 |
| Prompt B | 7.0, 8.0, 6.5, 7.5, 8.5, 6.0, 7.5, 9.0 | 7.5 |

The observed mean difference is $\bar{x}_B - \bar{x}_A = 1.5$. Using `np.random.default_rng(0)` and $B = 5{,}000$ draws:

- **Bootstrap (difference in means):** average bootstrap difference is $1.501$, standard error is $0.399$, and the 95% percentile interval is $[0.688, 2.25]$. Because the entire interval sits above zero, the gain looks solid rather than noisy.
- **Permutation test (two-sided):** pooling all 16 scores and shuffling 5,000 times yields only 32 shuffles with $|\text{diff}| \ge 1.5$. That gives $p = (1 + 32) / 5001 = 0.0066$.

Neither step assumed the rubric scores were normally distributed. We also vectorized both loops in NumPy so 5,000 resamples finish in a fraction of a second.

## Code

This script reproduces every number above using NumPy with a fixed seed.

```python
import numpy as np

rng = np.random.default_rng(0)

prompt_a = np.array([5.5, 6.0, 6.5, 5.0, 7.0, 6.0, 5.5, 6.5])
prompt_b = np.array([7.0, 8.0, 6.5, 7.5, 8.5, 6.0, 7.5, 9.0])

mean_a, mean_b = prompt_a.mean(), prompt_b.mean()
obs_diff = mean_b - mean_a
print("mean_a:", round(float(mean_a), 3))
print("mean_b:", round(float(mean_b), 3))
print("obs_diff:", round(float(obs_diff), 3))

B = 5000
idx_a = rng.integers(0, len(prompt_a), size=(B, len(prompt_a)))
idx_b = rng.integers(0, len(prompt_b), size=(B, len(prompt_b)))
boot_diffs = prompt_b[idx_b].mean(axis=1) - prompt_a[idx_a].mean(axis=1)

boot_mean = boot_diffs.mean()
boot_se = boot_diffs.std(ddof=1)
ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])
print("boot_mean:", round(float(boot_mean), 3))
print("boot_se:", round(float(boot_se), 3))
print("boot_ci_95:", [round(float(ci_low), 3), round(float(ci_high), 3)])

pooled = np.concatenate([prompt_a, prompt_b])
n_a = len(prompt_a)
perms = np.argsort(rng.random((B, len(pooled))), axis=1)
shuffled = pooled[perms]
perm_diffs = shuffled[:, n_a:].mean(axis=1) - shuffled[:, :n_a].mean(axis=1)
extreme = int(np.sum(np.abs(perm_diffs) >= abs(obs_diff) - 1e-12))
perm_p = (1 + extreme) / (B + 1)
print("extreme_count:", extreme)
print("perm_p:", round(float(perm_p), 4))
```

## Where this shows up in LLMs

LLM evaluations lean on nonlinear metrics such as F1, exact match, win rate, and judge rubric averages, where textbook formulas break down. When two models run on the same evaluation items, teams use the **paired bootstrap** (resampling the item indices once and applying them to both models) to preserve question difficulty correlation and produce tight confidence intervals. Permutation tests are standard for checking whether two models genuinely differ in preference ratings before promoting a candidate.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the key sampling difference between a bootstrap resample and a permutation shuffle?",
      "options": [
        "Bootstrap always uses B = 100 while permutation uses B = 10,000",
        "Bootstrap draws with replacement, while permutation shuffles existing labels without replacement",
        "Bootstrap requires Gaussian data, while permutation does not",
        "Permutation estimates standard error, while bootstrap only produces p-values"
      ],
      "answer": 1,
      "explain": "Bootstrapping mimics drawing a fresh dataset by sampling with replacement from each observed sample. Permutation keeps the exact observed values and reassigns group labels without replacement."
    },
    {
      "q": "In the worked example, why is the permutation p-value written as (1 + 32) / (5000 + 1) instead of 32 / 5000?",
      "options": [
        "To double the p-value for a two-sided test",
        "To account for sampling with replacement",
        "To adjust for an unequal sample size between Prompt A and Prompt B",
        "To include the observed labeling itself and avoid returning a literal p = 0"
      ],
      "answer": 3,
      "explain": "Under the null hypothesis, the observed label assignment is one valid permutation alongside the B random ones. Adding 1 to numerator and denominator prevents invalid zero p-values."
    },
    {
      "q": "Which conclusion best fits the worked example's 95% bootstrap interval [0.688, 2.25] for Prompt B minus Prompt A?",
      "options": [
        "The interval excludes zero, supporting a positive mean gain for Prompt B",
        "Prompt B beats Prompt A on every single individual prompt",
        "Prompt A and Prompt B are statistically indistinguishable",
        "The sample mean difference must equal 0.688"
      ],
      "answer": 0,
      "explain": "The bootstrap interval describes plausible values for the difference in population means, not individual prompts. Because the whole interval lies above zero, the observed 1.5 gain is unlikely to be pure noise."
    },
    {
      "q": "Why do teams often resample items in pairs when comparing two LLMs on the same benchmark?",
      "options": [
        "Because single-model scores cannot be averaged",
        "To shrink the benchmark size by half",
        "To preserve item-level difficulty correlation across the two models",
        "To guarantee the resulting p-value is always below 0.05"
      ],
      "answer": 2,
      "explain": "Some benchmark items are easy for both models and others are hard for both. Paired resampling compares both models on the exact same resampled items, removing item-difficulty noise."
    }
  ]
}
```
