---
title: "Data drift detection methods"
summary: "Compare reference and live data using PSI, the KS test and chi-square so drift alerts catch real shifts instead of noise."
---

A single average hides most distribution changes. A prompt length mean can stay flat while short questions disappear and long logs double. To catch shifts reliably, production monitors compare full distributions between a stable **reference window** and a recent **current window**. Three standard methods cover most numeric and categorical features: the Population Stability Index (PSI), the two-sample Kolmogorov-Smirnov (KS) test, and the chi-square ($\chi^2$) test.

Drag left and right in the sketch below to shift the current prompt-length window relative to the reference window. Watch the cobalt and orange cumulative curves pull apart and the teal vertical segment track the maximum gap, which is the KS statistic $D$.

```p5
// @title Two-sample KS gap between cumulative curves
// @height 340
// @caption Drag left and right to shift the current window by -40 to +120 tokens.
function sketch(p, size) {
  var ref = [42, 55, 61, 68, 74, 80, 85, 92, 98, 105, 112, 118, 124, 130, 138, 145, 155, 168, 185, 210];
  var baseCur = [42, 55, 61, 68, 74, 80, 85, 92, 98, 105, 112, 118, 124, 130, 138, 145, 155, 168, 185, 210];
  var shift = 65;
  var xMin = 0, xMax = 340;
  var crit = 1.358 * Math.sqrt(40 / 400);

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function updateShift() {
    var L = 56, R = p.width - 24;
    shift = p.constrain(p.map(p.mouseX, L, R, -40, 120), -40, 120);
  }

  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateShift();
    }
  };
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateShift();
    }
  };

  function ecdf(arr, x) {
    var c = 0;
    for (var i = 0; i < arr.length; i++) {
      if (arr[i] <= x) { c++; }
    }
    return c / arr.length;
  }

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 24, T = 54, B = p.height - 46;
    function X(v) { return L + ((v - xMin) / (xMax - xMin)) * (R - L); }
    function Y(f) { return B - f * (B - T); }

    var cur = [];
    for (var i = 0; i < baseCur.length; i++) { cur.push(baseCur[i] + shift); }

    // Grid
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) { p.line(L, Y(g * 0.25), R, Y(g * 0.25)); }

    // Axes
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text("0.0", L - 8, Y(0));
    p.text("0.5", L - 8, Y(0.5));
    p.text("1.0", L - 8, Y(1));
    p.textAlign(p.CENTER, p.TOP);
    for (var tk = 0; tk <= 300; tk += 100) { p.text(tk, X(tk), B + 6); }
    p.text("prompt length (tokens)", (L + R) / 2, B + 24);

    // Draw step CDF helper
    function drawStep(arr, isRef) {
      if (isRef) { p.stroke(36, 70, 216); } else { p.stroke(255, 79, 31); }
      p.strokeWeight(2.5);
      p.noFill();
      var prevX = L, prevY = Y(0);
      for (var j = 0; j < arr.length; j++) {
        var vx = p.constrain(X(arr[j]), L, R);
        var vy = Y((j + 1) / arr.length);
        p.line(prevX, prevY, vx, prevY);
        p.line(vx, prevY, vx, vy);
        prevX = vx;
        prevY = vy;
      }
      p.line(prevX, prevY, R, prevY);
    }

    drawStep(ref, true);
    drawStep(cur, false);

    // Find max gap D
    var maxD = 0, bestX = 0, bestF1 = 0, bestF2 = 0;
    for (var x = xMin; x <= xMax; x += 1) {
      var f1 = ecdf(ref, x);
      var f2 = ecdf(cur, x);
      var d = Math.abs(f1 - f2);
      if (d > maxD) { maxD = d; bestX = x; bestF1 = f1; bestF2 = f2; }
    }

    // Gap marker
    var gx = X(bestX);
    p.stroke(14, 140, 122);
    p.strokeWeight(3);
    p.line(gx, Y(bestF1), gx, Y(bestF2));
    p.noStroke();
    p.fill(14, 140, 122);
    p.circle(gx, Y(bestF1), 7);
    p.circle(gx, Y(bestF2), 7);

    // Summary labels
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("Shift: " + (shift >= 0 ? "+" : "") + Math.round(shift) + " tokens", L, 12);
    p.fill(14, 140, 122);
    p.text("D = " + maxD.toFixed(2) + (maxD > crit ? " (above 0.43 gate)" : " (below 0.43 gate)"), L, 32);
    p.textAlign(p.RIGHT, p.TOP);
    p.fill(36, 70, 216);
    p.text("reference", R - 72, 12);
    p.fill(255, 79, 31);
    p.text("current", R, 12);
  };
}
```

## Choosing the right detector

Each detector answers a slightly different question. Pick the one that matches the feature type and whether you care about a test decision or an effect size.

- **PSI** groups values into bins and scores how far the bin shares moved. It works on both numeric features (after binning) and categories. Unlike a hypothesis test, PSI measures shift magnitude directly, so it does not automatically blow up on huge traffic. Common rules of thumb treat values under 0.10 as minor, 0.10 to 0.25 as moderate, and above 0.25 as large. Those cutoffs are conventions, not strict statistical laws.
- **Two-sample KS test** skips bins entirely. It builds the empirical cumulative distribution function (ECDF) for each sample and measures the tallest vertical gap between them. It handles continuous numbers cleanly, though it is more sensitive to shifts near the middle of the distribution than at the far tails.
- **Chi-square ($\chi^2$) test** targets categorical features such as request route, language code, or tool name. It compares observed counts in the current window against the expected counts implied by the reference shares.

## The three formulas

For **PSI** across $B$ bins, let $p_i$ be the reference share and $q_i$ be the current share in bin $i$:

$$
\mathrm{PSI} = \sum_{i=1}^{B} (q_i - p_i) \ln\!\left(\frac{q_i}{p_i}\right)
$$

Because division by zero or $\ln(0)$ breaks the formula, implementations clamp empty bins to a tiny floor such as $\varepsilon = 0.0001$. Every term is zero or positive, and the sum is zero only when every bin share matches exactly.

For the **two-sample KS statistic**, let $F_{\text{ref}}(x)$ and $F_{\text{cur}}(x)$ be the fraction of reference and current values less than or equal to $x$:

$$
D = \max_{x} \left| F_{\text{ref}}(x) - F_{\text{cur}}(x) \right|
$$

For large samples of sizes $n_1$ and $n_2$, the approximate threshold at significance level $\alpha = 0.05$ is $1.358 \sqrt{(n_1 + n_2) / (n_1 n_2)}$.

For the **chi-square statistic** across $B$ categories, let $O_i$ be the observed current count and $E_i$ be the expected count based on reference proportions:

$$
\chi^2 = \sum_{i=1}^{B} \frac{(O_i - E_i)^2}{E_i}
$$

When comparing $B$ fixed categories against reference shares, degrees of freedom equal $B - 1$.

## The worked example

Take two illustrative windows of 20 prompt lengths (in tokens). The reference mean is 112.25 tokens and the current mean is 179.00 tokens.

- Reference: 42, 55, 61, 68, 74, 80, 85, 92, 98, 105, 112, 118, 124, 130, 138, 145, 155, 168, 185, 210
- Current: 70, 88, 102, 115, 128, 136, 144, 152, 160, 168, 176, 184, 195, 204, 218, 232, 248, 265, 285, 310

Group both windows into four bins to compute PSI:

| Bin (tokens) | Ref count ($p_i$) | Cur count ($q_i$) | $(q_i - p_i)\ln(q_i / p_i)$ |
|---|---|---|---|
| 0 to 99 | 9 (0.45) | 2 (0.10) | 0.5264 |
| 100 to 149 | 7 (0.35) | 5 (0.25) | 0.0336 |
| 150 to 199 | 3 (0.15) | 6 (0.30) | 0.1040 |
| 200 and up | 1 (0.05) | 7 (0.35) | 0.5838 |

Summing the four terms gives $\mathrm{PSI} = 1.2478$, well above the 0.25 rule-of-thumb mark. Most of the score comes from the two extreme bins where short prompts dropped and long prompts surged.

Next run the bin-free KS test on the same 20-token-window arrays. At $x = 145$ tokens, $F_{\text{ref}}(145) = 0.80$ (16 of 20 requests are 145 or shorter) while $F_{\text{cur}}(145) = 0.35$ (only 7 of 20). The vertical gap is $D = |0.80 - 0.35| = 0.450$. With $n_1 = n_2 = 20$, the approximate $\alpha = 0.05$ cutoff is $1.358 \sqrt{40/400} = 0.429$, so the KS test flags a significant shift.

Now consider sample size sensitivity. A tiny +5-token shift across the reference window gives $D = 0.050$. That easily passes when $n = 20$ (cutoff 0.429). Yet if both windows hold 10,000 requests, the $\alpha = 0.05$ cutoff shrinks to $1.358 \sqrt{20{,}000 / 10^8} = 0.019$, so the p-value test would fire on a shift that barely affects latency or cost. Always pair hypothesis tests with an effect size such as PSI or $D$ itself.

Finally, check a categorical feature: request type across 100 reference requests and 100 current requests (illustrative counts). Reference shares are 50% `faq`, 30% `code`, and 20% `billing`, giving expected counts $E = (50, 30, 20)$. Current observed counts are $O = (35, 45, 20)$.

- `faq`: $(35 - 50)^2 / 50 = 4.500$
- `code`: $(45 - 30)^2 / 30 = 7.500$
- `billing`: $(20 - 20)^2 / 20 = 0.000$

The total is $\chi^2 = 12.000$. With $B - 1 = 2$ degrees of freedom, the $\alpha = 0.05$ critical value is $5.991$ and the exact p-value is $e^{-12/2} = 0.0025$. Traffic clearly rotated from `faq` toward `code`.

## Code

This script reproduces every number above using standard Python and `numpy`.

```python
import math
import numpy as np

ref = np.array([
    42, 55, 61, 68, 74, 80, 85, 92, 98, 105,
    112, 118, 124, 130, 138, 145, 155, 168, 185, 210,
], dtype=float)

cur = np.array([
    70, 88, 102, 115, 128, 136, 144, 152, 160, 168,
    176, 184, 195, 204, 218, 232, 248, 265, 285, 310,
], dtype=float)

# Population Stability Index (PSI)
edges = [0, 100, 150, 200, float("inf")]
labels = ["0-99", "100-149", "150-199", "200+"]
eps = 1e-4

p = np.histogram(ref, bins=edges)[0] / len(ref)
q = np.histogram(cur, bins=edges)[0] / len(cur)
psi_total = 0.0
for label, pi, qi in zip(labels, p, q):
    pi_s, qi_s = max(pi, eps), max(qi, eps)
    term = (qi_s - pi_s) * math.log(qi_s / pi_s)
    psi_total += term
    print(f"bin {label:>7}: p={pi:.2f} q={qi:.2f} term={term:.4f}")
print("PSI total:", round(psi_total, 4))

# Two-sample KS statistic
grid = np.sort(np.unique(np.concatenate([ref, cur])))
f_ref = np.searchsorted(np.sort(ref), grid, side="right") / len(ref)
f_cur = np.searchsorted(np.sort(cur), grid, side="right") / len(cur)
idx = int(np.argmax(np.abs(f_ref - f_cur)))
print("KS max gap at x =", int(grid[idx]), "F_ref =", round(f_ref[idx], 2), "F_cur =", round(f_cur[idx], 2))
print("KS D:", round(float(abs(f_ref[idx] - f_cur[idx])), 3))
crit_20 = 1.358 * math.sqrt((len(ref) + len(cur)) / (len(ref) * len(cur)))
crit_10k = 1.358 * math.sqrt((10000 + 10000) / (10000 * 10000))
print("KS alpha=0.05 threshold (n=20):", round(crit_20, 3), "(n=10000):", round(crit_10k, 3))
print("means:", round(float(ref.mean()), 2), round(float(cur.mean()), 2))

# Small +5 shift comparison
cur_small = ref + 5.0
gs = np.sort(np.unique(np.concatenate([ref, cur_small])))
ds = float(np.max(np.abs(
    np.searchsorted(np.sort(ref), gs, side="right") / len(ref)
    - np.searchsorted(np.sort(cur_small), gs, side="right") / len(cur_small)
)))
print("small +5 shift D:", round(ds, 3))

# Chi-square test on request types (df = 2)
ref_cat = np.array([50, 30, 20], dtype=float)
cur_cat = np.array([35, 45, 20], dtype=float)
expected = ref_cat * (cur_cat.sum() / ref_cat.sum())
terms = (cur_cat - expected) ** 2 / expected
chi2 = float(terms.sum())
print("chi2 terms:", [round(float(t), 3) for t in terms])
print("chi2:", round(chi2, 3), "exact p (df=2):", round(math.exp(-chi2 / 2.0), 4))
```

## Where this shows up in LLMs

LLM teams apply these exact tests to scalar proxies because raw text has no simple one-dimensional distribution. Common monitors run PSI or KS on prompt token counts, output lengths, and top-k retrieval cosine similarities, and run chi-square on predicted intent labels, refusal tags, and tool-call names. Because these checks watch inputs and metadata rather than ground-truth correctness, they flag shifts quickly and prompt a human or offline evaluation review.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which detector is the most direct fit for tracking whether the mix of tool calls ('search', 'calculator', 'sql') has shifted?",
      "options": [
        "Two-sample KS test on raw strings",
        "Linear regression on the mean",
        "Chi-square test comparing observed category counts to expected reference counts",
        "Computing only the p99 latency"
      ],
      "answer": 2,
      "explain": "Tool names are unordered categories, so a cumulative distribution function (CDF) does not apply. Chi-square compares observed counts directly against expected reference counts."
    },
    {
      "q": "In the worked example, why is a tiny 0.0001 floor often applied before computing PSI?",
      "options": [
        "To avoid dividing by zero or taking the logarithm of zero when a bin is empty",
        "To guarantee PSI always stays below 0.25",
        "To turn categorical counts into continuous numbers",
        "To double the contribution of rare bins"
      ],
      "answer": 0,
      "explain": "PSI computes ln(q / p). If either p or q is zero for a bin, the ratio or logarithm is undefined, so clamping empty bins to a small floor keeps the formula finite."
    },
    {
      "q": "A KS test on 10,000 reference and 10,000 current prompts reports D = 0.050 and triggers a p < 0.05 alert. What is the best interpretation?",
      "options": [
        "The model is guaranteed to be failing on 5% of users",
        "The reference window must be corrupted",
        "The distribution is certainly identical",
        "The shift is statistically detectable because n is large, so check effect size before paging"
      ],
      "answer": 3,
      "explain": "At n = 10,000 per window, the approximate alpha = 0.05 threshold drops to 0.019. Even a tiny 5-token shift gives D = 0.050 and crosses it, so judge practical impact with effect size and downstream metrics."
    },
    {
      "q": "In the worked example's four-bin PSI table, which bin contributed the largest share to PSI = 1.2478?",
      "options": [
        "100 to 149 tokens (0.0336)",
        "200 and up tokens (0.5838)",
        "0 to 99 tokens (0.5264)",
        "150 to 199 tokens (0.1040)"
      ],
      "answer": 1,
      "explain": "The 200+ bin jumped from 0.05 to 0.35, producing a term of 0.5838, slightly larger than the 0 to 99 bin term of 0.5264. The middle bins shifted less."
    }
  ]
}
```
