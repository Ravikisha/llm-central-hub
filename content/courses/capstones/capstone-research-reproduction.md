---
title: "Capstone: research reproduction"
summary: "Reproduce a focused ML or NLP paper claim with pinned configs, multi-seed confidence intervals, paired ablations, and a transparent delta report."
---

Reading a paper gives you the headline claim; reproducing it teaches you where the fragility hides. A single lucky random seed can appear to match a published score while the true mean sits well below it, and an unlogged hyperparameter change can turn a fair ablation into noise. In this capstone, you take one narrow claim from a published model or method, lock down a hashed configuration manifest, run multiple matched seeds for both the full setup and an ablation, and classify the outcome transparently with confidence intervals.

## Interactive seed-variance explorer

Drag left and right to change the run-to-run standard deviation (noise) across five seeds, from 0.2 to 2.0 points. The vertical blue line marks an illustrative target claim of 82.0, the orange dots show five seeded runs centered on 81.5, and the teal bracket marks the 95% confidence interval around the mean. Watch how wider noise lets a single lucky seed cross the target while expanding the uncertainty interval.

```p5
// @title How seed noise affects reproduction verdicts
// @height 290
// @caption Drag left and right to vary seed noise and see when a 95% interval spans the target.
function sketch(p, size) {
  var sigma = 0.46;
  var offsets = [-0.21, 1.29, -1.29, 0.65, -0.43];
  var target = 82.0;
  var mean = 81.5;
  var xMin = 77.0, xMax = 86.0;
  var tCrit = 2.776;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      sigma = p.constrain(p.map(p.mouseX, 40, p.width - 40, 0.2, 2.0), 0.2, 2.0);
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 44, R = p.width - 36, lineY = 148;
    function X(v) { return L + ((v - xMin) / (xMax - xMin)) * (R - L); }
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Seed spread (sd): " + sigma.toFixed(2) + " points (n = 5 seeds, mean = 81.50)", L, 18);
    // Axis
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(L, lineY, R, lineY);
    for (var v = 78; v <= 86; v += 1) {
      var tx = X(v);
      p.line(tx, lineY - 8, tx, lineY + 8);
      p.noStroke();
      p.fill(110, 118, 129);
      p.textAlign(p.CENTER, p.TOP);
      p.text(v, tx, lineY + 14);
      p.stroke(20, 24, 31, 30);
    }
    // Target line
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.line(X(target), 64, X(target), lineY + 10);
    p.noStroke();
    p.fill(36, 70, 216);
    p.textAlign(p.CENTER, p.BOTTOM);
    p.text("target 82.0", X(target), 60);
    // 95% CI bar
    var se = sigma / Math.sqrt(5);
    var halfCi = tCrit * se;
    var lo = Math.max(xMin, mean - halfCi);
    var hi = Math.min(xMax, mean + halfCi);
    p.stroke(14, 140, 122);
    p.strokeWeight(4);
    p.line(X(lo), lineY - 34, X(hi), lineY - 34);
    p.line(X(lo), lineY - 42, X(lo), lineY - 26);
    p.line(X(hi), lineY - 42, X(hi), lineY - 26);
    // Mean diamond / dot
    p.noStroke();
    p.fill(14, 140, 122);
    p.circle(X(mean), lineY - 34, 10);
    // Seed dots
    var aboveTarget = 0;
    for (var i = 0; i < offsets.length; i++) {
      var val = mean + offsets[i] * sigma;
      if (val >= target) aboveTarget++;
      p.fill(255, 79, 31);
      p.circle(X(p.constrain(val, xMin, xMax)), lineY, 11);
    }
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("95% CI: [" + (mean - halfCi).toFixed(2) + ", " + (mean + halfCi).toFixed(2) + "]", L, 198);
    p.fill(110, 118, 129);
    p.text("Seeds at or above target: " + aboveTarget + " of 5  |  Gap (mean - target): -0.50", L, 222);
    var covers = target >= mean - halfCi && target <= mean + halfCi;
    p.fill(covers ? 14 : 255, covers ? 140 : 79, covers ? 122 : 31);
    p.text(covers ? "CI overlaps target (consistent with target score)" : "CI excludes target (detectable shortfall)", L, 246);
  };
}
```

## Project scope

Design a clean reproduction harness around one narrow experimental claim you can run on modest hardware (a small model, reduced dataset, or verified proxy task). Every assumption, deviation from the original setup, and compute limit must be declared before running the final seeds.

Your harness must:

- Serialize experiment hyperparameters and seed lists into a canonical sorted-JSON manifest and compute a deterministic SHA-256 hash for every run.
- Report sample mean, sample standard deviation, standard error, and a 95% $t$-interval across at least 5 random seeds for both the full model and one ablation.
- Compute paired seed-by-seed differences between the full and ablated models rather than comparing unpaired averages.
- Emit an automated verdict (`reproduced`, `partially_reproduced`, or `not_reproduced`) based on pre-registered tolerance and ablation thresholds.

Out of scope for this capstone: reproducing large-scale pretraining runs, claiming parity without running the same evaluation script on the baseline, and sweeping test hyperparameters after inspecting final scores.

## Milestones

Complete these four stages in order and freeze your config manifest before evaluating the final seed batch.

1. **Claim and deviation sheet.** Write down the exact claim you are testing, the metric definition, the acceptance tolerance, and every difference between your setup and the original protocol.
2. **Manifest and environment lock.** Build a canonical JSON serializer that hashes model settings, learning rate, batch size, step count, and seed list. Verify that changing key order leaves the hash unchanged, while changing any value alters the hash.
3. **Matched-seed full and ablation runs.** Execute the baseline (full) and single-variable ablation across the exact same seed list. Log per-seed metrics to a CSV or JSONL table with the manifest hash attached.
4. **Statistical verdict and delta report.** Compute absolute and relative gaps, 95% $t$-intervals, and paired ablation differences. Publish the delta table alongside one negative or surprising observation from the runs.

## Formulas and worked example

For $n$ seeded runs $x_1, \dots, x_n$, compute the sample mean $\bar{x}$, Bessel-corrected sample standard deviation $s$, and standard error $\text{SE}$:

$$
\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i, \qquad s = \sqrt{\frac{1}{n-1}\sum_{i=1}^{n}(x_i - \bar{x})^2}, \qquad \text{SE} = \frac{s}{\sqrt{n}}
$$

The two-sided 95% confidence interval uses the $t$-critical value $t_{\text{crit}}$ with $n - 1$ degrees of freedom (for $n = 5$, $df = 4$ and $t_{\text{crit}} = 2.776$):

$$
\text{CI}_{95\%} = \bar{x} \pm t_{\text{crit}} \cdot \text{SE}, \qquad \Delta = \bar{x} - x_{\text{paper}}
$$

Here $x_{\text{paper}}$ is the target claim and $\Delta$ is the reproduction gap. For paired ablations, compute $d_i = x_i^{\text{full}} - x_i^{\text{ablated}}$ on each matching seed $i$, then apply the same mean and interval formulas to $d_i$.

Consider an illustrative claim (not from a specific published paper) that a small sequence baseline reaches $x_{\text{paper}} = 82.0$ validation accuracy, within a pre-registered tolerance of $\pm 1.0$ point, and that removing one component drops accuracy by more than 2.0 points. Five matched seeds yield:

- Full runs: `[81.4, 82.1, 80.9, 81.8, 81.3]`
- Ablated runs: `[78.6, 79.0, 78.2, 78.8, 78.3]`

| Series | Mean | Sample sd | SE | 95% CI |
|---|---:|---:|---:|---|
| Full model | 81.500 | 0.464 | 0.207 | [80.924, 82.076] |
| Ablated model | 78.580 | 0.335 | 0.150 | [78.165, 78.995] |
| Paired diff (`full - ablated`) | 2.920 | 0.164 | 0.073 | [2.716, 3.124] |

The reproduction gap is $\Delta = -0.500$ points (relative gap $-0.61\%$), which sits inside the $\pm 1.0$ tolerance band. Notice that only one individual full seed (`82.1`) met the target on its own, yet the 95% interval `[80.924, 82.076]` covers `82.0`. Meanwhile, the paired ablation drop averages `2.920` points with a tight lower bound of `2.716` (well above `2.0`), confirming the component helps. Both checks pass, giving the verdict `reproduced`, tied to manifest hash `0cf00d83be4e`.

## Evaluation rubric

| Criterion | Meets expectations | Strong submission |
|---|---|---|
| Reproducibility manifest | Canonical hashed config logged with every run | Records code commit, data split checksum, and environment details |
| Multi-seed statistics | Reports mean, sd, SE, and 95% $t$-interval over 5+ seeds | Uses paired seed differences for ablations and justifies sample size |
| Pre-registered verdict | Applies stated tolerance and emits an explicit verdict string | Documents deviations cleanly without moving goalposts after runs |
| Honesty and insight | Reports negative or partial results without cherry-picking | Explains the most likely source of any residual gap |

## What to hand in

Submit a self-contained repository containing:

- The claim sheet, config manifest generator, and multi-seed runner script.
- Raw per-seed result logs stamped with the manifest hash (`0cf00d83be4e` format).
- A concise reproduction report with the summary table, delta verdict, deviation list, and one paragraph on what failed or differed unexpectedly.

## Common pitfalls and stretch goals

Research reproductions go wrong in predictable ways. The first trap is cherry-picking the best seed: in the example above, reporting only `82.1` would hide the true mean of `81.500`. The second trap is changing the ablation tolerance after seeing a borderline confidence interval; tolerances must be frozen before final runs. The third trap is changing two components at once during an ablation, making it impossible to attribute the drop to a single idea.

Once the starter assertions pass, try one stretch goal:

- Run a second ablation removing a different component and check whether the effects add linearly or interact.
- Compare a paired $t$-interval against a non-parametric bootstrap interval when the seed count is small or skewed.
- Track runtime and peak memory alongside accuracy to verify efficiency claims, not just headline quality.

## Python starter with assertions

This standard-library starter reproduces the worked example statistics, canonical JSON manifest hash, paired ablation interval, and automated verdict check.

```python
import hashlib
import json
import math

# Illustrative research reproduction statistics (not a published paper score)
paper_target = 82.0
tolerance = 1.0  # absolute accuracy points
t_crit_df4 = 2.776  # two-sided 95% t-critical value for df = n - 1 = 4

full_seeds = [81.4, 82.1, 80.9, 81.8, 81.3]
ablated_seeds = [78.6, 79.0, 78.2, 78.8, 78.3]

def summary_stats(vals, t_crit=t_crit_df4):
    n = len(vals)
    mean = sum(vals) / n
    var = sum((x - mean) ** 2 for x in vals) / (n - 1)
    sd = math.sqrt(var)
    se = sd / math.sqrt(n)
    half_ci = t_crit * se
    return mean, sd, se, (mean - half_ci, mean + half_ci)

f_mean, f_sd, f_se, f_ci = summary_stats(full_seeds)
a_mean, a_sd, a_se, a_ci = summary_stats(ablated_seeds)
gap = f_mean - paper_target
rel_gap = gap / paper_target

diffs = [f - a for f, a in zip(full_seeds, ablated_seeds)]
d_mean, d_sd, d_se, d_ci = summary_stats(diffs)

print(f"full:    mean={f_mean:.3f} sd={f_sd:.3f} se={f_se:.3f} 95%CI=[{f_ci[0]:.3f}, {f_ci[1]:.3f}]")
print(f"ablated: mean={a_mean:.3f} sd={a_sd:.3f} se={a_se:.3f} 95%CI=[{a_ci[0]:.3f}, {a_ci[1]:.3f}]")
print(f"gap={gap:.3f} rel_gap={rel_gap*100:.2f}%")
print(f"paired_diff: mean={d_mean:.3f} sd={d_sd:.3f} se={d_se:.3f} 95%CI=[{d_ci[0]:.3f}, {d_ci[1]:.3f}]")

# Reproducible config manifest hash
config = {
    "batch_size": 32,
    "lr": 0.001,
    "model": "tiny_seq_baseline",
    "seeds": [0, 1, 2, 3, 4],
    "steps": 500,
}
canonical = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
manifest_hash = hashlib.sha256(canonical).hexdigest()[:12]
print(f"manifest_hash={manifest_hash}")

# Decision rule for reproduction verdict
within_tol = abs(gap) <= tolerance
ablation_confirmed = d_ci[0] > 2.0
verdict = "reproduced" if (within_tol and ablation_confirmed) else "partially_reproduced"
print(f"within_tol={within_tol} ablation_confirmed={ablation_confirmed} verdict={verdict}")

assert round(f_mean, 3) == 81.500
assert round(a_mean, 3) == 78.580
assert round(gap, 3) == -0.500
assert round(d_mean, 3) == 2.920
assert within_tol and ablation_confirmed
assert verdict == "reproduced"
print("Research reproduction starter assertions passed.")
```

## Where this shows up in LLMs

Serious LLM research teams run matched-seed ablations and hashed config manifests before trusting gains from a new attention variant, optimizer setting, or data mixture. Separating true improvements from seed noise prevents teams from shipping changes that only looked better by chance.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why is the standard error of the paired difference (0.073) smaller than the standard error of either model alone (0.207 and 0.150)?",
      "options": [
        "Because the ablated model used fewer seeds",
        "Because pairing cancels out shared seed-to-seed variation that affects both models in the same direction",
        "Because Bessel correction is skipped for differences",
        "Because the target score 82.0 is subtracted twice"
      ],
      "answer": 1,
      "explain": "On easy seeds both models score slightly higher, and on hard seeds both score lower. Subtracting within each seed removes that shared noise and sharpens the ablation estimate."
    },
    {
      "q": "Why does the config manifest sort JSON keys before computing the SHA-256 hash?",
      "options": [
        "To encrypt the learning rate",
        "To shrink the file size by half",
        "To guarantee identical configs produce the exact same hash regardless of dictionary insertion order",
        "Because SHA-256 only accepts alphabetical strings"
      ],
      "answer": 2,
      "explain": "Canonical serialization prevents harmless key reordering from looking like a different experiment configuration."
    },
    {
      "q": "In the worked example, what is the full model's reproduction gap relative to the target score of 82.0?",
      "options": [
        "-0.500 points (-0.61%)",
        "+0.100 points (+0.12%)",
        "-2.920 points (-3.56%)",
        "+2.920 points (+3.56%)"
      ],
      "answer": 0,
      "explain": "The full model mean is 81.500, so gap = 81.500 - 82.0 = -0.500 points, which is -0.61% relative to 82.0. The value 2.920 is the paired difference over the ablated model."
    },
    {
      "q": "Why should a reproduction report include the 95% confidence interval instead of only the best single seed?",
      "options": [
        "Because single seeds cannot be saved to disk",
        "Because confidence intervals always equal the paper score",
        "Because best-seed reporting automatically lowers training cost",
        "Because a single lucky seed can match the target even when the mean falls short"
      ],
      "answer": 3,
      "explain": "Cherry-picking hides run-to-run variance and overstates reproducibility. Reporting all seeds and their interval shows the true reliability of the result."
    }
  ]
}
```
