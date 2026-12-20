---
title: "Statistical learning theory"
summary: "Generalization bounds link a model's error on unseen data to its training error, sample size, and hypothesis-class capacity, explaining why searching too many candidates overfits."
---

Every ML practitioner has seen a model shine on the data it was picked on and stumble on fresh examples. Training error (or validation error after trying dozens of prompts) always looks slightly optimistic compared with true error on unseen data. Statistical learning theory measures how large that gap can be.

Drag left and right in the sketch below to change the dataset size $n$ from 50 to 2,000 examples. As $n$ grows, the muted dashed generalization bound drops, the cobalt expected test error curve shifts lower, and the orange dot marking the best capacity moves rightward toward richer models.

```p5
// @title Capacity, sample size, and generalization gap
// @height 340
// @caption Drag left and right to change sample size n and watch the generalization gap shrink.
function sketch(p, size) {
  var n = 250;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateN() {
    n = Math.round(p.constrain(p.map(p.mouseX, 44, p.width - 28, 50, 2000), 50, 2000));
  }
  p.mouseDragged = updateN;
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateN();
    }
  };
  function trainErr(c) {
    return 0.04 + 0.36 * Math.exp(-0.45 * c);
  }
  function gapBound(c, nVal) {
    return Math.sqrt((c * 1.15 + Math.log(20)) / (2 * nVal));
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 48, R = p.width - 28, T = 46, B = p.height - 46;
    var cMin = 0, cMax = 12;
    var yMax = 0.65;
    function X(c) { return L + ((c - cMin) / (cMax - cMin)) * (R - L); }
    function Y(e) { return B - (Math.min(e, yMax) / yMax) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 0.6; g += 0.15) {
      p.line(L, Y(g), R, Y(g));
    }
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    var bestC = 0, bestE = 999;
    p.noFill();
    p.stroke(14, 140, 122);
    p.strokeWeight(2.5);
    p.beginShape();
    for (var c = cMin; c <= cMax; c += 0.2) {
      p.vertex(X(c), Y(trainErr(c)));
    }
    p.endShape();

    p.stroke(110, 118, 129);
    p.strokeWeight(2);
    for (c = cMin; c < cMax; c += 0.4) {
      var g1 = gapBound(c, n), g2 = gapBound(c + 0.2, n);
      p.line(X(c), Y(g1), X(c + 0.2), Y(g2));
    }

    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    p.beginShape();
    for (c = cMin; c <= cMax; c += 0.2) {
      var te = trainErr(c) + gapBound(c, n);
      if (te < bestE) { bestE = te; bestC = c; }
      p.vertex(X(c), Y(te));
    }
    p.endShape();

    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(X(bestC), Y(bestE), 10);

    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("n = " + n + " examples   best complexity = " + bestC.toFixed(1) + "   upper bound = " + bestE.toFixed(3), L, 20);

    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 0.61; g += 0.15) {
      p.text(g.toFixed(2), L - 8, Y(g));
    }
    p.textAlign(p.CENTER, p.TOP);
    for (var tick = 0; tick <= cMax; tick += 3) {
      p.text(tick, X(tick), B + 7);
    }
    p.text("hypothesis class complexity (illustrative ln |H| scale)", (L + R) / 2, B + 26);

    p.textAlign(p.RIGHT, p.CENTER);
    p.fill(36, 70, 216);
    p.text("risk bound", R - 8, T + 12);
    p.fill(14, 140, 122);
    p.text("empirical error", R - 8, T + 30);
    p.fill(110, 118, 129);
    p.text("complexity penalty", R - 8, T + 48);
  };
}
```

## The idea

Let $\mathcal{D}$ be the unknown data distribution and $\ell(h(x), y)$ be a loss function (for example, 0 for a right answer and 1 for a wrong one). Statistical learning theory distinguishes two quantities:

- **True risk $R(h)$:** the expected loss of hypothesis $h$ on a fresh draw from $\mathcal{D}$.
- **Empirical risk $\hat{R}_n(h)$:** the average loss of $h$ on your finite sample of $n$ examples.

If you test *one* fixed model on $n$ fresh examples, $\hat{R}_n(h)$ concentrates tightly around $R(h)$. The trouble begins when you pick the best hypothesis from a whole class $\mathcal{H}$ of candidates. By luck alone, at least one candidate is likely to look unusually good on the finite sample. A **uniform convergence bound** uses a union bound across all $|\mathcal{H}|$ candidates so the guarantee holds for *whichever* hypothesis you end up selecting.

## The formula

For a bounded loss $\ell \in [0, 1]$ and a finite hypothesis class $\mathcal{H}$ evaluated on $n$ independent examples drawn from $\mathcal{D}$, Hoeffding's inequality (Wassily Hoeffding, "Probability Inequalities for Sums of Bounded Random Variables", 1963) combined with a union bound states that with probability at least $1 - \delta$, every $h \in \mathcal{H}$ satisfies:

$$
R(h) \le \hat{R}_n(h) + \sqrt{\frac{\ln |\mathcal{H}| + \ln(1/\delta)}{2n}}
$$

Here $R(h)$ is the true risk, $\hat{R}_n(h)$ is the empirical error on the sample, $|\mathcal{H}|$ is the number of candidate hypotheses considered, $\delta$ is the allowed failure probability (such as $0.05$ for 95% confidence), and $n$ is the sample size.

Notice two hopeful facts about this formula. First, the class size enters inside a **logarithm** ($\ln |\mathcal{H}|$), so doubling the number of candidates adds very little penalty. Second, the gap shrinks as $1/\sqrt{n}$. To cut the penalty in half, you need four times as much data.

## The worked example

Compute the one-sided Hoeffding penalty at 95% confidence ($\delta = 0.05$):

| Case | $|\mathcal{H}|$ | $n$ | Bound $\epsilon$ |
|---|---|---|---|
| Single fixed model | 1 | 200 | 0.087 |
| 100 candidate prompts | 100 | 200 | 0.138 |
| 100 candidate prompts, 10x data | 100 | 2,000 | 0.044 |
| 10,000 candidate prompts | 10,000 | 200 | 0.175 |

Even though $|\mathcal{H}|$ grows a hundredfold from $100$ to $10{,}000$, the bound only climbs from $0.138$ to $0.175$ because of the logarithm. Raising $n$ from $200$ to $2{,}000$ cuts the penalty sharply from $0.138$ to $0.044$.

To see selection bias in action, simulate 2,000 repeats where **all 100 candidates are pure coin flips** with true error $0.50$ on $n = 200$ examples (illustrative simulation). Picking the winner on the sample yields an average empirical error of just $0.412$ (a false appearance of a 9-point gain, gap $0.088$). The worst gap reaches $0.115$ at the 95th percentile and $0.165$ at the max. Almost half the runs ($46.7\%$) exceed the naive single-model bound ($0.087$), while only $0.35\%$ exceed the union-bound guarantee ($0.138$), comfortably below $\delta = 0.05$.

## Code

This NumPy script computes the exact bounds table and runs the coin-flip selection-bias simulation.

```python
import math
import numpy as np

def hoeffding_gap(num_h, n, delta=0.05):
    return math.sqrt((math.log(num_h) + math.log(1.0 / delta)) / (2.0 * n))

for label, H, n in [
    ("single_h_n200", 1, 200),
    ("H100_n200", 100, 200),
    ("H100_n2000", 100, 2000),
    ("H10000_n200", 10000, 200),
]:
    gap = hoeffding_gap(H, n, delta=0.05)
    print(f"{label}: |H|={H}, n={n}, bound={gap:.3f}")

rng = np.random.default_rng(0)
n_sim, num_h_sim, repeats = 200, 100, 2000
emp_errors = rng.binomial(n_sim, 0.5, size=(repeats, num_h_sim)) / n_sim
best_emp = emp_errors.min(axis=1)
worst_gap = 0.5 - best_emp
bound_100 = hoeffding_gap(num_h_sim, n_sim, delta=0.05)
bound_1 = hoeffding_gap(1, n_sim, delta=0.05)

print("avg_best_emp_error:", round(float(best_emp.mean()), 3))
print("avg_worst_gap:", round(float(worst_gap.mean()), 3))
print("p95_worst_gap:", round(float(np.percentile(worst_gap, 95)), 3))
print("max_worst_gap:", round(float(worst_gap.max()), 3))
print("frac_exceeding_H100_bound:", round(float(np.mean(worst_gap > bound_100)), 4))
print("frac_exceeding_H1_bound:", round(float(np.mean(worst_gap > bound_1)), 4))
```

## Where this shows up in LLMs

The coin-flip simulation is a direct warning about prompt tuning and checkpoint selection: if you test 100 prompts on a 200-item validation set and pick the winner, the winning score is biased optimistic by several points. That is why evaluation pipelines keep a strict held-out test set that is touched once. Meanwhile, large neural networks often generalize far better than simple counting bounds predict, because optimization, weight decay, and smooth data structure favor a much smaller effective set of hypotheses than raw parameter count suggests.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the finite-class Hoeffding bound, how does increasing the candidate count |H| from 100 to 10,000 affect the penalty at fixed n = 200?",
      "options": [
        "It multiplies the penalty by 100",
        "It cuts the penalty in half",
        "It raises the penalty modestly (from 0.138 to 0.175) because |H| appears inside a logarithm",
        "It has no effect at all"
      ],
      "answer": 2,
      "explain": "Because of the natural log in the numerator, even a 100x increase in hypothesis count adds only ln(100) = 4.605 inside the square root, giving a modest increase from 0.138 to 0.175."
    },
    {
      "q": "In the worked simulation, all 100 candidates had true error 0.50. Why did the best candidate average 0.412 on the sample?",
      "options": [
        "Half of the candidates accidentally learned the true label",
        "Picking the minimum among 100 random fluctuations systematically selects lucky low-error draws",
        "The binomial generator is biased below 0.50",
        "Sample size n = 200 always lowers true error by 0.088"
      ],
      "answer": 1,
      "explain": "This is selection bias (overfitting to the validation set). Even when every candidate is equally bad, taking the minimum across 100 noisy scores picks whichever draw got luckiest."
    },
    {
      "q": "You want to cut the Hoeffding generalization penalty in half while keeping |H| and delta fixed. How must n change?",
      "options": [
        "Multiply n by 4",
        "Double n",
        "Multiply n by 10",
        "Hold n constant and decrease delta"
      ],
      "answer": 0,
      "explain": "The bound shrinks proportionally to 1 over the square root of n, so halving the penalty requires four times as many examples."
    },
    {
      "q": "Why did 46.7% of runs exceed the single-model bound (0.087) while only 0.35% exceeded the union bound (0.138)?",
      "options": [
        "The single-model bound is only valid for n = 2,000",
        "The union bound ignores delta",
        "The coin flips violated independence",
        "The single-model bound ignores the cost of choosing the best among 100 candidates"
      ],
      "answer": 3,
      "explain": "A bound for one pre-chosen model fails frequently once you search over 100 models. The union bound accounts for all 100 candidates and keeps violations well below delta = 0.05."
    }
  ]
}
```
