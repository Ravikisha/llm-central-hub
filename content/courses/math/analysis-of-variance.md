---
title: "Analysis of variance"
summary: "One-way ANOVA splits total spread into between-group and within-group variance, forms the F statistic, tests significance by permutation, and guards against multiple comparisons."
---

Suppose you evaluate three prompt templates on the same benchmark rubric: zero-shot, few-shot, and chain-of-thought. Running a separate pairwise test for every pair raises your chance of a false alarm, and that error rate grows fast as you add more candidates. One-way **analysis of variance (ANOVA)** tests all group means together in a single number by comparing how far the group averages sit apart against how noisy scores are inside each group.

Drag left and right in the sketch below to scale the separation between the three prompt groups from our illustrative dataset. When the groups pull apart, the orange **between-group** bar grows much larger than the cobalt **within-group** bar, pushing the $F$ statistic and $\eta^2$ higher. When you squeeze the groups together, $F$ drops near zero because the spread between averages shrinks below the noise inside each group.

```p5
// @title One-way ANOVA variance split and F statistic
// @height 360
// @caption Drag left and right to change the separation between group means and watch SS_between, SS_within, and F update.
function sketch(p, size) {
  var sep = 1.0;
  var baseOffsets = [-2, 0, 2];
  var residuals = [
    [-1, 0, 1, 2, -2],
    [-1, 1, 0, -2, 2],
    [-1, 0, 1, -1, 1]
  ];
  var labels = ["Zero-shot", "Few-shot", "Chain-of-thought"];
  var grandMean = 7.0;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateSep() {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      sep = p.constrain(p.map(p.mouseX, 40, p.width - 40, 0.0, 1.8), 0.0, 1.8);
    }
  }
  p.mouseDragged = updateSep;
  p.mousePressed = updateSep;
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 128, R = p.width - 28, T = 52, B = p.height - 96;
    var xMin = 1.0, xMax = 13.0;
    function X(v) { return L + ((v - xMin) / (xMax - xMin)) * (R - L); }

    var ssBet = 0, ssWit = 0;
    var groupMeans = [];
    for (var g = 0; g < 3; g++) {
      var gm = grandMean + baseOffsets[g] * sep;
      groupMeans.push(gm);
      ssBet += 5 * (gm - grandMean) * (gm - grandMean);
      for (var i = 0; i < 5; i++) ssWit += residuals[g][i] * residuals[g][i];
    }
    var msBet = ssBet / 2;
    var msWit = ssWit / 12;
    var fStat = msBet / msWit;
    var etaSq = ssBet / (ssBet + ssWit);

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var tick = 2; tick <= 12; tick += 2) p.line(X(tick), T, X(tick), B);
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);

    // Grand mean dashed line
    p.stroke(110, 118, 129);
    p.strokeWeight(1.5);
    for (var dy = T; dy < B; dy += 8) p.line(X(grandMean), dy, X(grandMean), Math.min(dy + 4, B));

    for (g = 0; g < 3; g++) {
      var yRow = T + (g + 0.5) * ((B - T) / 3);
      p.stroke(20, 24, 31, 30);
      p.line(L, yRow, R, yRow);
      // Deviation from grand mean
      p.stroke(255, 79, 31);
      p.strokeWeight(3);
      p.line(X(grandMean), yRow, X(groupMeans[g]), yRow);
      // Points
      for (i = 0; i < 5; i++) {
        var val = p.constrain(groupMeans[g] + residuals[g][i], xMin + 0.1, xMax - 0.1);
        var jitter = (i - 2) * 5;
        p.noStroke();
        p.fill(36, 70, 216);
        p.circle(X(val), yRow + jitter, 9);
      }
      p.stroke(255, 79, 31);
      p.strokeWeight(2.5);
      p.line(X(groupMeans[g]), yRow - 14, X(groupMeans[g]), yRow + 14);
      p.noStroke();
      p.fill(20, 24, 31);
      p.textSize(13);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(labels[g], L - 10, yRow);
    }

    // Stacked SS bar
    var barY = B + 44, barH = 18, barW = R - L;
    var betW = (ssBet / (ssBet + ssWit)) * barW;
    p.noStroke();
    p.fill(255, 79, 31);
    p.rect(L, barY, betW, barH);
    p.fill(36, 70, 216);
    p.rect(L + betW, barY, barW - betW, barH);
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.CENTER, p.TOP);
    for (tick = 2; tick <= 12; tick += 2) p.text(tick, X(tick), B + 6);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(255, 79, 31);
    p.text("SS_between = " + ssBet.toFixed(1), L, barY + 23);
    p.fill(36, 70, 216);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("SS_within = " + ssWit.toFixed(1), R, barY + 23);

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("sep = " + sep.toFixed(2) + "x   F = " + fStat.toFixed(2) + "   eta^2 = " + etaSq.toFixed(3), L, 22);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.BOTTOM);
    p.text("grand mean 7.0", X(grandMean), T - 4);
  };
}
```

## One-way ANOVA

One-way ANOVA compares the means $\mu_1, \dots, \mu_k$ of $k \ge 3$ independent groups across a single factor (such as prompt template). The **null hypothesis** and **alternative hypothesis** are:

$$
H_0: \mu_1 = \mu_2 = \dots = \mu_k, \qquad H_1: \text{at least one } \mu_j \text{ differs}
$$

Notice that rejecting $H_0$ tells you the groups are not all equal, not *which* pair differs. You check that afterward with multiple-comparison adjustments. For the core logic of null hypotheses and $p$-values, see [Hypothesis testing and p-values](/courses/math/hypothesis-testing-and-p-values).

## Sums of squares

Write $y_{ij}$ for observation $i$ in group $j$ (with $n_j$ observations in group $j$, and $N = \sum_{j=1}^{k} n_j$ total), $\bar{y}_j$ for group $j$'s mean, and $\bar{y}$ for the overall grand mean. Adding and subtracting $\bar{y}_j$ inside $(y_{ij} - \bar{y})$ splits every deviation into two pieces:

$$
y_{ij} - \bar{y} = (\bar{y}_j - \bar{y}) + (y_{ij} - \bar{y}_j)
$$

When you square and sum over all observations, the cross term cancels because $\sum_i (y_{ij} - \bar{y}_j) = 0$ inside every group. That yields an exact algebraic identity for any partition into groups:

$$
\underbrace{\sum_{j=1}^{k}\sum_{i=1}^{n_j}(y_{ij} - \bar{y})^2}_{SS_{\text{tot}}}
=
\underbrace{\sum_{j=1}^{k} n_j (\bar{y}_j - \bar{y})^2}_{SS_{\text{between}}}
+
\underbrace{\sum_{j=1}^{k}\sum_{i=1}^{n_j}(y_{ij} - \bar{y}_j)^2}_{SS_{\text{within}}}
$$

Each sum of squares has **degrees of freedom**: $df_{\text{tot}} = N - 1$, $df_{\text{between}} = k - 1$, and $df_{\text{within}} = N - k$. Dividing each sum of squares by its degrees of freedom gives the **mean squares**:

$$
MS_{\text{between}} = \frac{SS_{\text{between}}}{k - 1}, \qquad MS_{\text{within}} = \frac{SS_{\text{within}}}{N - k}
$$

## The F statistic

The **$F$ statistic** is the ratio of between-group variance to within-group variance:

$$
F = \frac{MS_{\text{between}}}{MS_{\text{within}}}
$$

When $H_0$ is true, both numerator and denominator estimate the same underlying noise variance $\sigma^2$, so $F$ hovers near $1$. When group means differ genuinely, $MS_{\text{between}}$ grows larger than $MS_{\text{within}}$ and $F$ climbs far above $1$. Only large values of $F$ count as evidence against $H_0$, so the ANOVA $p$-value is one-sided (upper tail).

To report **effect size** alongside $F$, compute $\eta^2 = SS_{\text{between}} / SS_{\text{tot}}$, the share of total variance explained by group membership.

## Assumptions

The classical parametric $F$-test relies on three conditions under $H_0$:

- **Independence:** observations within and across groups are independent (if the same prompt items are graded across all three templates, use a repeated-measures design rather than standard one-way ANOVA).
- **Normality:** residuals $y_{ij} - \bar{y}_j$ inside each group follow a normal distribution.
- **Equal variances (homoscedasticity):** all $k$ groups share a common variance $\sigma^2$.

Theorem: under $H_0$ and these three assumptions, $F$ follows an exact $F(k - 1, N - k)$ distribution. When group sizes are unequal and variances differ strongly, false-positive rates distort. When normality is doubtful, a permutation test removes the bell-curve assumption.

## Computing the p-value by permutation

A permutation test requires **exchangeability** under $H_0$: if group labels do not matter, all group distributions are identical, so shuffling the labels across the $N$ pooled scores is equally likely. Using the resampling framework from [Bootstrap and permutation tests](/courses/math/bootstrap-and-permutation-tests), shuffle all $N$ values $B$ times, recompute $F_b$ for each shuffle, and take the upper-tail share:

$$
p = \frac{1 + \sum_{b=1}^{B} \mathbf{1}(F_b \ge F_{\text{obs}})}{B + 1}
$$

Adding $1$ to numerator and denominator includes the observed assignment and prevents reporting $p = 0$. Notice you do not need SciPy or lookup tables: NumPy computes 10,000 shuffled $F$ values in milliseconds.

## Multiple comparisons

If you run $m$ independent tests at significance level $\alpha = 0.05$ when every null is true, the **family-wise error rate (FWER)**, the chance of at least one false positive, climbs rapidly:

$$
\text{FWER} = 1 - (1 - \alpha)^m
$$

For $m = 3$ pairs it is $0.1426$; for $m = 10$ it is $0.4013$; for $m = 20$ it is $0.6415$.

Three standard guards keep false positives in check:

- **Bonferroni correction:** test each comparison at $\alpha / m$ (or multiply each $p$-value by $m$, capped at $1$). By the union bound, this controls FWER at $\alpha$ under *any* dependence structure, though it can be conservative.
- **Holm step-down:** sort raw $p$-values from smallest to largest and compare $p_{(i)}$ against $\alpha / (m - i + 1)$, stopping at the first non-rejection. It also works under arbitrary dependence and is always at least as powerful as Bonferroni.
- **Tukey's HSD:** designed specifically for all pairwise comparisons after ANOVA under the parametric normality and equal-variance assumptions. For large screening experiments where a small share of false discoveries is acceptable, methods controlling the false discovery rate (FDR) replace FWER.

## The worked example

Take **illustrative** rubric scores (0 to 10) for $k = 3$ prompt templates with $n = 5$ independent evaluations each ($N = 15$):

| Group | Scores | Mean $\bar{y}_j$ | Sample variance |
|---|---|---|---|
| Zero-shot | 4, 5, 6, 7, 3 | 5.0 | 2.5 |
| Few-shot | 6, 8, 7, 5, 9 | 7.0 | 2.5 |
| Chain-of-thought | 8, 9, 10, 8, 10 | 9.0 | 1.0 |

- **Grand mean:** $\bar{y} = (5.0 + 7.0 + 9.0) / 3 = 7.0$.
- **Sums of squares:** $SS_{\text{between}} = 5 \times [(5-7)^2 + (7-7)^2 + (9-7)^2] = 40.0$, $SS_{\text{within}} = 10.0 + 10.0 + 4.0 = 24.0$, and $SS_{\text{tot}} = 64.0$.
- **Mean squares and $F$:** $df_{\text{between}} = 2$ and $df_{\text{within}} = 12$, so $MS_{\text{between}} = 20.0$, $MS_{\text{within}} = 2.0$, $F_{\text{obs}} = 20.0 / 2.0 = 10.0$, and $\eta^2 = 40 / 64 = 0.625$.
- **Permutation test ($B = 10{,}000$, seed 0):** only $52$ shuffles yield $F_b \ge 10.0$, giving $p = 53 / 10001 = 0.0053$. The permutation median is $0.809$ and the 95th percentile is $3.897$.
- **Pairwise follow-ups ($m = 3$, Bonferroni):** Chain-of-thought vs Zero-shot ($+4.0$) gives $p_{\text{raw}} = 0.0090$ and $p_{\text{bonf}} = 0.0270$ (significant at $0.05$). Chain-of-thought vs Few-shot ($+2.0$) gives $p_{\text{bonf}} = 0.2376$, and Few-shot vs Zero-shot ($+2.0$) gives $p_{\text{bonf}} = 0.3732$.

## Code

This script uses only NumPy (no SciPy) to reproduce every number above.

```python
import numpy as np

groups = {
    "Zero-shot": np.array([4.0, 5.0, 6.0, 7.0, 3.0]),
    "Few-shot": np.array([6.0, 8.0, 7.0, 5.0, 9.0]),
    "Chain-of-thought": np.array([8.0, 9.0, 10.0, 8.0, 10.0]),
}
names = list(groups.keys())
arrays = [groups[name] for name in names]
k = len(arrays)
all_vals = np.concatenate(arrays)
N = len(all_vals)
gm = float(all_vals.mean())

for name, g in groups.items():
    print(f"{name}: mean={g.mean():.3f}, var={g.var(ddof=1):.3f}")

ss_tot = float(np.sum((all_vals - gm) ** 2))
ss_bet = float(sum(len(g) * (g.mean() - gm) ** 2 for g in arrays))
ss_wit = float(sum(np.sum((g - g.mean()) ** 2) for g in arrays))
df_bet, df_wit = k - 1, N - k
ms_bet, ms_wit = ss_bet / df_bet, ss_wit / df_wit
f_obs = ms_bet / ms_wit
print("SS_tot =", round(ss_tot, 3), "SS_between =", round(ss_bet, 3), "SS_within =", round(ss_wit, 3))
print("df =", (df_bet, df_wit), "MS_between =", round(ms_bet, 3), "MS_within =", round(ms_wit, 3))
print("F_obs =", round(f_obs, 4), "eta_sq =", round(ss_bet / ss_tot, 4))

rng = np.random.default_rng(0)
B = 10000
perms = np.argsort(rng.random((B, N)), axis=1)
sh = all_vals[perms]
m1, m2, m3 = sh[:, 0:5].mean(axis=1), sh[:, 5:10].mean(axis=1), sh[:, 10:15].mean(axis=1)
ss_bet_p = 5.0 * ((m1 - gm) ** 2 + (m2 - gm) ** 2 + (m3 - gm) ** 2)
f_perm = (ss_bet_p / df_bet) / ((ss_tot - ss_bet_p) / df_wit)
extreme = int(np.sum(f_perm >= f_obs - 1e-12))
print("extreme =", extreme, "perm_p =", round((1 + extreme) / (B + 1), 4))
print("perm_F_median =", round(float(np.median(f_perm)), 3), "perm_F_95 =", round(float(np.percentile(f_perm, 95)), 3))

for m in [1, 3, 10, 15, 20]:
    print(f"m={m:2d}: FWER={1.0 - (0.95 ** m):.4f}, bonf_alpha={0.05 / m:.4f}")

for i in range(k):
    for j in range(i + 1, k):
        a, b = arrays[i], arrays[j]
        obs_diff = float(b.mean() - a.mean())
        pooled = np.concatenate([a, b])
        idx = np.argsort(rng.random((B, len(pooled))), axis=1)
        s = pooled[idx]
        diffs = s[:, len(a):].mean(axis=1) - s[:, :len(a)].mean(axis=1)
        ext = int(np.sum(np.abs(diffs) >= abs(obs_diff) - 1e-12))
        p_raw = (1 + ext) / (B + 1)
        print(f"{names[j]} - {names[i]}: diff={obs_diff:.3f}, p_raw={p_raw:.4f}, p_bonf={min(1.0, p_raw * 3):.4f}")
```

## Where this shows up in AI and ML

Model evaluation routinely sweeps across multiple checkpoints, hyperparameters, or prompting strategies at once. ANOVA gives a single omnibus check before cherry-picking a winner, and multiple-comparison corrections guard against reporting whichever variant got lucky on a noisy benchmark. When comparing variants on the exact same prompts, combine these ideas with paired designs from [A/B testing and experimental power](/courses/math/ab-testing-and-experimental-power) to reduce within-group variance.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, what does F = 10.0 directly measure?",
      "options": [
        "The difference between the highest and lowest group mean",
        "The percentage of prompts won by Chain-of-thought",
        "The ratio of MS_between (20.0) to MS_within (2.0)",
        "The probability that all three prompt templates are identical"
      ],
      "answer": 2,
      "explain": "The F statistic divides mean square between groups by mean square within groups. Here 20.0 / 2.0 = 10.0, showing the group means spread much more than noise alone predicts."
    },
    {
      "q": "You run 20 separate pairwise comparisons at alpha = 0.05 when all true group means are equal. What is the probability of at least one false positive if the tests are independent?",
      "options": [
        "0.6415",
        "0.0500",
        "0.1426",
        "0.4013"
      ],
      "answer": 0,
      "explain": "Using FWER = 1 - (1 - 0.05)^20 gives 0.6415, so false alarms are more likely than not. The value 0.1426 is for m = 3 and 0.4013 is for m = 10."
    },
    {
      "q": "Which assumption matters specifically for the permutation F-test (rather than only the classical parametric F-test)?",
      "options": [
        "Sample size must exceed 100 per group",
        "Group scores must follow an exact normal distribution",
        "The sample variance must equal exactly 1.0",
        "Group labels are exchangeable under the null hypothesis"
      ],
      "answer": 3,
      "explain": "Shuffling labels is valid under H0 when group distributions are identical so observations are exchangeable. Normality is needed for the exact parametric F distribution, not the permutation test."
    },
    {
      "q": "One-way ANOVA rejects H0 with p = 0.0053 across three prompts. What can you conclude immediately?",
      "options": [
        "Every pair of prompts differs significantly",
        "At least one group mean differs from the others, so follow up with adjusted pairwise tests",
        "Chain-of-thought beats Few-shot with certainty",
        "Within-group variance equals zero"
      ],
      "answer": 1,
      "explain": "ANOVA is an omnibus test that detects whether all means are equal. In our worked example, only Chain-of-thought vs Zero-shot stayed significant after Bonferroni adjustment."
    }
  ]
}
```
