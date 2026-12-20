---
title: "Hypothesis testing and p-values"
summary: "Hypothesis tests measure whether an observed gap exceeds random sampling noise under a baseline assumption, summarised by a test statistic and a p-value."
---

Suppose a new prompt scores 80 out of 100 on a benchmark while the current model sits at 70%. That ten-point gain looks encouraging, yet a finite test set carries luck: even a model whose true accuracy is still 70% will sometimes score higher on a hundred questions. Hypothesis testing turns that intuition into a sharp calculation.

Drag left and right across the sketch below to move the observed test statistic $z$. The cobalt curve shows where $z$ would land by chance if the baseline model were unchanged. The vertical dashed lines mark the usual 5% cutoff at $\pm 1.96$, and the orange bars shade the two-sided tail area, which is the $p$-value.

```p5
// @title Two-sided p-value under a standard normal curve
// @height 340
// @caption Drag left and right to move the observed z-score and watch the orange tail area shrink or grow.
function sketch(p, size) {
  var zObs = 2.18;
  var zMax = 3.8;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    zObs = p.constrain(p.map(p.mouseX, 40, p.width - 40, -3.5, 3.5), -3.5, 3.5);
  };
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      zObs = p.constrain(p.map(p.mouseX, 40, p.width - 40, -3.5, 3.5), -3.5, 3.5);
    }
  };
  function normPdf(z) {
    return Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
  }
  function normCdf(z) {
    var t = 1 / (1 + 0.2316419 * Math.abs(z));
    var d = 0.3989423 * Math.exp(-z * z / 2);
    var prob = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
    return z >= 0 ? 1 - prob : prob;
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 44, R = p.width - 28, T = 44, B = p.height - 46;
    function X(z) { return L + ((z + zMax) / (2 * zMax)) * (R - L); }
    function Y(y) { return B - (y / 0.44) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(L, B, R, B);
    for (var tick = -3; tick <= 3; tick++) {
      p.line(X(tick), B, X(tick), B + 5);
    }

    var az = Math.abs(zObs);
    var pVal = 2 * (1 - normCdf(az));

    p.stroke(255, 79, 31);
    p.strokeWeight(2);
    for (var s = az; s <= zMax; s += 0.08) {
      p.line(X(s), B, X(s), Y(normPdf(s)));
      p.line(X(-s), B, X(-s), Y(normPdf(-s)));
    }

    p.stroke(110, 118, 129);
    p.strokeWeight(1.5);
    for (var dy = T + 18; dy < B; dy += 8) {
      p.line(X(-1.96), dy, X(-1.96), Math.min(dy + 4, B));
      p.line(X(1.96), dy, X(1.96), Math.min(dy + 4, B));
    }

    p.noFill();
    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    p.beginShape();
    for (var z = -zMax; z <= zMax + 0.01; z += 0.06) {
      p.vertex(X(z), Y(normPdf(z)));
    }
    p.endShape();

    p.fill(255, 79, 31);
    p.noStroke();
    p.circle(X(zObs), Y(normPdf(zObs)), 10);

    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.CENTER);
    var verdict = pVal < 0.05 ? "reject null at 0.05" : "do not reject null at 0.05";
    p.text("z = " + zObs.toFixed(2) + "   two-sided p = " + pVal.toFixed(3) + "   (" + verdict + ")", L, 20);

    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (tick = -3; tick <= 3; tick++) {
      p.text(tick, X(tick), B + 8);
    }
    p.text("test statistic z under the null hypothesis", (L + R) / 2, B + 26);

    p.textAlign(p.CENTER, p.BOTTOM);
    p.text("-1.96", X(-1.96), T + 14);
    p.text("+1.96", X(1.96), T + 14);
  };
}
```

## The idea

A hypothesis test starts by naming a skeptical default called the **null hypothesis**, written $H_0$. Here, $H_0$ says the candidate's true accuracy equals the baseline rate and the observed gap is just luck. You compare it against an **alternative hypothesis**, $H_1$, which says the true accuracy is different.

Next, you compress the data into a single **test statistic** that measures how far the observation sits from what $H_0$ expects, measured in units of standard error. The **standard error** is the typical spread of your sample estimate if you repeated the test on fresh sets of the same size.

The **$p$-value** is the probability, assuming $H_0$ is true, of seeing a test statistic at least as extreme as the one you got. A tiny $p$-value means the data would be surprising under pure chance. If it falls below a chosen **significance level** $\alpha$ (often $0.05$), you reject $H_0$.

One trap catches almost everyone at first. The $p$-value is *not* the probability that $H_0$ is true. It conditions on $H_0$ being true and asks how strange the data look. A small $p$-value tells you the observation is unlikely under the null, not that the alternative has probability $1 - p$.

## The formula

For testing whether a model's true accuracy $p$ differs from a baseline accuracy $p_0$ using $k$ correct answers out of $n$ questions, define the observed accuracy $\hat{p} = k / n$. The one-proportion $z$-statistic is:

$$
z = \frac{\hat{p} - p_0}{\sqrt{p_0 (1 - p_0) / n}}
$$

Here $\hat{p}$ is the sample proportion, $p_0$ is the baseline proportion under $H_0$, $n$ is the number of test questions, and $\sqrt{p_0(1 - p_0)/n}$ is the standard error of $\hat{p}$ when $H_0$ holds. For large $n$, the statistic $z$ follows a standard normal distribution approximately. The two-sided $p$-value is:

$$
p\text{-value} = 2\bigl(1 - \Phi(|z|)\bigr)
$$

Here $\Phi$ is the standard normal cumulative distribution function, so $1 - \Phi(|z|)$ is the area in the right tail beyond $|z|$. Doubling it covers both tails, since you count deviations either above or below $p_0$.

## The worked example

Take illustrative evaluation numbers against a baseline accuracy $p_0 = 0.70$ on $n = 100$ questions, using a two-sided test at $\alpha = 0.05$:

- **Standard error under $H_0$:** $\sqrt{0.70 \times 0.30 / 100} = 0.0458$.
- **Candidate A ($k = 80$, $\hat{p} = 0.80$):** $z = (0.80 - 0.70) / 0.0458 = 2.182$. The normal two-sided $p$-value is $0.029$. Because $0.029 < 0.05$, we reject $H_0$. The exact binomial test also gives $0.029$.
- **Candidate B ($k = 76$, $\hat{p} = 0.76$):** $z = (0.76 - 0.70) / 0.0458 = 1.309$. The normal two-sided $p$-value is $0.190$ (exact binomial: $0.230$). We cannot reject $H_0$ here because a six-point swing happens fairly often by chance on 100 questions.

Now keep Candidate B's exact same 76% accuracy, but scale the benchmark to $n = 400$ questions ($k = 304$). The standard error halves to $0.0229$, $z$ doubles to $2.619$, and the normal $p$-value drops to $0.009$. Statistical significance depends on both effect size and sample size. A non-significant result on a tiny test set can mean you lacked data, not that two models are equal.

## Code

This script uses only the Python standard library to reproduce every number in the worked example, including the exact binomial $p$-value for comparison.

```python
import math

def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

def binom_two_sided_p(k, n, p0):
    def pmf(i):
        return math.comb(n, i) * (p0 ** i) * ((1.0 - p0) ** (n - i))
    p_obs = pmf(k)
    return min(1.0, sum(pmf(i) for i in range(n + 1) if pmf(i) <= p_obs + 1e-12))

p0 = 0.70
n = 100
se = math.sqrt(p0 * (1.0 - p0) / n)
print("se:", round(se, 4))

for label, k in [("candidate_A", 80), ("candidate_B", 76)]:
    p_hat = k / n
    z = (p_hat - p0) / se
    p_val_z = 2.0 * (1.0 - norm_cdf(abs(z)))
    p_val_exact = binom_two_sided_p(k, n, p0)
    print(f"{label}: k={k}, p_hat={p_hat:.2f}, z={z:.3f}, p_z={p_val_z:.3f}, p_exact={p_val_exact:.3f}")

n_big, k_big = 400, 304
se_big = math.sqrt(p0 * (1.0 - p0) / n_big)
z_big = (k_big / n_big - p0) / se_big
p_big = 2.0 * (1.0 - norm_cdf(abs(z_big)))
print(f"n_400: k={k_big}, p_hat={k_big/n_big:.2f}, se={se_big:.4f}, z={z_big:.3f}, p_z={p_big:.3f}")
```

## Where this shows up in LLMs

When teams compare two checkpoints, prompts, or quantization settings on an evaluation benchmark, small score differences frequently vanish under a hypothesis test. Evaluating 20 prompt variants and reporting only the lowest $p$-value also inflates false positives, a pitfall known as multiple testing. Always check sample size and report uncertainty alongside the headline score, and prefer paired tests when both models answer the exact same questions.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A hypothesis test comparing a new prompt to a baseline returns p = 0.03. What does that number mean?",
      "options": [
        "There is a 3% chance the new prompt is actually worse",
        "There is a 97% chance the new prompt is strictly better",
        "If the true difference were zero, data at least this extreme would appear about 3% of the time",
        "The new prompt improves accuracy by 3 percentage points"
      ],
      "answer": 2,
      "explain": "A p-value assumes the null hypothesis is true and measures how surprising the data are. It does not give the probability that either hypothesis is true or measure effect size."
    },
    {
      "q": "In the worked example, why did 76% accuracy reject the 70% null at n = 400 but not at n = 100?",
      "options": [
        "Quadrupling n halved the standard error, doubling z from 1.309 to 2.619",
        "The baseline accuracy p0 changed automatically when n grew",
        "The significance threshold alpha grew larger with n",
        "The two-sided test switched to a one-sided test"
      ],
      "answer": 0,
      "explain": "The standard error shrinks as 1 over the square root of n. Going from 100 to 400 cuts the standard error in half, making the same six-point gap stand out clearly against sampling noise."
    },
    {
      "q": "Why do we double the single-tail area when running a two-sided z-test?",
      "options": [
        "To correct for rounding errors in the normal approximation",
        "To convert accuracy into a percentage",
        "Because the normal distribution is skewed",
        "To count equally extreme outcomes both above and below the null value"
      ],
      "answer": 3,
      "explain": "A two-sided test checks whether the model differs from the baseline in either direction, so both the upper and lower tails count as extreme."
    },
    {
      "q": "You run 20 separate prompt comparisons at alpha = 0.05 even though none of the prompts really beat the baseline. What should you expect?",
      "options": [
        "Zero false positives because each test uses alpha = 0.05",
        "Roughly one false positive on average because each test carries a 5% chance of rejecting by luck",
        "All 20 tests will reject the null hypothesis",
        "Every p-value will equal exactly 0.50"
      ],
      "answer": 1,
      "explain": "Running many tests multiplies your chance of seeing an extreme draw by luck alone. With 20 true nulls at alpha = 0.05, you expect 20 times 0.05, or 1 false positive on average."
    }
  ]
}
```
