---
title: "A/B testing and experimental power"
summary: "Power analysis sizes an A/B test before launch so you can detect a meaningful lift without wasting traffic or fooling yourself with premature peeking."
---

Before shipping a new RAG prompt, teams usually split live traffic 50/50 between the current version (control, A) and the candidate (treatment, B). Launching without sizing the experiment first leads to two common mistakes: stopping too early on a noisy spike, or running too small a test and missing a real improvement.

Drag left and right across the sketch below to change the sample size $n$ per arm for comparing $p_0 = 0.40$ against $p_1 = 0.44$. Watch both sampling curves narrow as $n$ rises: the cobalt curve sits at zero lift ($H_0$), the teal curve sits at $+0.04$ ($H_1$), the grey dashed line is the one-sided cutoff matching two-sided $\alpha = 0.05$, and the orange bars shade statistical power ($1 - \beta$).

```p5
// @title Statistical power versus sample size per arm
// @height 340
// @caption Drag left and right to change n per arm and watch the orange power region grow.
function sketch(p, size) {
  var nArm = 1600;
  var p0 = 0.40;
  var p1 = 0.44;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateN() {
    nArm = Math.round(p.constrain(p.map(p.mouseX, 44, p.width - 28, 300, 4200), 300, 4200));
  }
  p.mouseDragged = updateN;
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateN();
    }
  };
  function normPdf(x, mu, sd) {
    var z = (x - mu) / sd;
    return Math.exp(-0.5 * z * z) / (sd * Math.sqrt(2 * Math.PI));
  }
  function normCdf(z) {
    var t = 1 / (1 + 0.2316419 * Math.abs(z));
    var d = 0.3989423 * Math.exp(-z * z / 2);
    var prob = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
    return z >= 0 ? 1 - prob : prob;
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 44, R = p.width - 28, T = 46, B = p.height - 46;
    var xMin = -0.06, xMax = 0.11;
    function X(v) { return L + ((v - xMin) / (xMax - xMin)) * (R - L); }

    var pBar = 0.5 * (p0 + p1);
    var se0 = Math.sqrt(2 * pBar * (1 - pBar) / nArm);
    var se1 = Math.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / nArm);
    var crit = 1.96 * se0;
    var power = 1 - normCdf((crit - (p1 - p0)) / se1);
    var yMax = Math.max(normPdf(0, 0, se0), normPdf(p1 - p0, p1 - p0, se1)) * 1.15;
    function Y(y) { return B - (y / yMax) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(L, B, R, B);

    p.stroke(255, 79, 31);
    p.strokeWeight(2);
    for (var s = Math.max(crit, xMin); s <= xMax; s += 0.003) {
      p.line(X(s), B, X(s), Y(normPdf(s, p1 - p0, se1)));
    }

    p.stroke(110, 118, 129);
    p.strokeWeight(1.5);
    for (var dy = T + 12; dy < B; dy += 8) {
      if (crit >= xMin && crit <= xMax) p.line(X(crit), dy, X(crit), Math.min(dy + 4, B));
    }

    p.noFill();
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.beginShape();
    for (var v = xMin; v <= xMax; v += 0.002) {
      p.vertex(X(v), Y(normPdf(v, 0, se0)));
    }
    p.endShape();

    p.stroke(14, 140, 122);
    p.strokeWeight(2.5);
    p.beginShape();
    for (v = xMin; v <= xMax; v += 0.002) {
      p.vertex(X(v), Y(normPdf(v, p1 - p0, se1)));
    }
    p.endShape();

    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("n = " + nArm + " per arm   lift = +0.04   power = " + (power * 100).toFixed(1) + "%", L, 20);

    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (var t = -0.04; t <= 0.101; t += 0.02) {
      p.text(t.toFixed(2), X(t), B + 7);
    }
    p.text("observed difference in thumbs-up rate (B - A)", (L + R) / 2, B + 26);

    p.textAlign(p.LEFT, p.CENTER);
    p.fill(36, 70, 216);
    p.text("null (lift = 0)", L + 8, T + 10);
    p.fill(14, 140, 122);
    p.text("alternative (lift = 0.04)", L + 8, T + 28);
    p.fill(255, 79, 31);
    p.text("power region", L + 8, T + 46);
  };
}
```

## The idea

An A/B test balances two distinct errors:

- **Type I error ($\alpha$):** shipping a change that actually has zero lift (a false positive). Teams commonly set $\alpha = 0.05$.
- **Type II error ($\beta$):** failing to detect a real lift of size $\delta$ (a false negative). **Statistical power** is $1 - \beta$, commonly set to $0.80$ (an 80% chance of detecting a true lift of at least $\delta$).

To design an experiment before collecting data, you pick four things: the baseline rate $p_0$, the **minimum detectable effect** $\delta = p_1 - p_0$ worth caring about, $\alpha$, and your target power $1 - \beta$. Those four numbers fix the required sample size per arm.

Wait until the planned sample size finishes before deciding. If you check the dashboard repeatedly and stop the moment $p < 0.05$, every extra look gives random noise another shot at crossing the cutoff, inflating your real false-positive rate well above 5%.

## The formula

For a balanced two-sided two-proportion $z$-test comparing baseline rate $p_0$ to target rate $p_1$, the approximate sample size required *per arm* is:

$$
n \approx \frac{\left(z_{1-\alpha/2}\sqrt{2\bar{p}(1-\bar{p})} + z_{1-\beta}\sqrt{p_0(1-p_0) + p_1(1-p_1)}\right)^2}{(p_1 - p_0)^2}
$$

Here $\bar{p} = (p_0 + p_1)/2$ is the pooled average rate, $z_{1-\alpha/2}$ is the normal critical value (about $1.960$ for two-sided $\alpha = 0.05$), and $z_{1-\beta}$ is the normal quantile for desired power (about $0.842$ for 80% power).

Notice the denominator $(p_1 - p_0)^2$. Cutting the minimum detectable effect in half does not double the traffic needed; it roughly *quadruples* it.

## The worked example

Suppose an assistant team wants to detect whether a new RAG prompt raises the user thumbs-up rate from $p_0 = 0.40$ to $p_1 = 0.44$ ($\delta = 0.04$), with two-sided $\alpha = 0.05$ and 80% power. These figures are illustrative:

- **Target $\delta = 0.04$ ($p_1 = 0.44$):** the formula gives $n = 2{,}389$ sessions per arm, or $4{,}778$ total.
- **Target $\delta = 0.02$ ($p_1 = 0.42$):** halving the lift jumps the requirement to $n = 9{,}493$ per arm, or $18{,}986$ total (nearly four times as large).

Running 10,000 simulated experiments in NumPy with `np.random.default_rng(0)` at $n = 2{,}389$ per arm confirms two key behaviors:

1. **Achieved power under $H_1$ ($0.40$ vs $0.44$):** the test rejects in $80.1\%$ of simulations, matching the 80% design target.
2. **Peeking inflation under $H_0$ ($0.40$ vs $0.40$):** checking only once at $n = 2{,}389$ gives a false-positive rate of $0.05$ (5%). Peeking five times evenly across the run (at $477, 955, 1433, 1911,$ and $2389$ sessions per arm) and stopping if any check hits $|z| > 1.96$ pushes the false-positive rate up to $0.143$ (14.3%).

## Code

This script computes both sample sizes and runs the 10,000-trial power and peeking simulations in NumPy.

```python
import math
import numpy as np

def sample_size_per_arm(p0, p1, z_alpha=1.959964, z_beta=0.841621):
    p_bar = 0.5 * (p0 + p1)
    num = z_alpha * math.sqrt(2.0 * p_bar * (1.0 - p_bar)) + z_beta * math.sqrt(p0 * (1.0 - p0) + p1 * (1.0 - p1))
    return math.ceil((num / (p1 - p0)) ** 2)

p0 = 0.40
for p1 in [0.44, 0.42]:
    n = sample_size_per_arm(p0, p1)
    print(f"p0={p0:.2f}, p1={p1:.2f}, delta={p1-p0:.2f}: n_per_arm={n}, total={2*n}")

rng = np.random.default_rng(0)
n_arm = sample_size_per_arm(0.40, 0.44)
trials = 10000

def two_prop_z(k0, n0, k1, n1):
    p_pool = (k0 + k1) / (n0 + n1)
    se = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n0 + 1.0 / n1))
    return (k1 / n1 - k0 / n0) / se

k0_h1 = rng.binomial(n_arm, 0.40, size=trials)
k1_h1 = rng.binomial(n_arm, 0.44, size=trials)
power_sim = np.mean(np.abs(two_prop_z(k0_h1, n_arm, k1_h1, n_arm)) > 1.959964)
print("simulated_power:", round(float(power_sim), 3))

looks = np.linspace(n_arm // 5, n_arm, 5, dtype=int)
increments = np.diff(np.concatenate([[0], looks]))
c0 = np.zeros(trials, dtype=int)
c1 = np.zeros(trials, dtype=int)
ever_rejected = np.zeros(trials, dtype=bool)
for inc, n_now in zip(increments, looks):
    c0 += rng.binomial(inc, 0.40, size=trials)
    c1 += rng.binomial(inc, 0.40, size=trials)
    ever_rejected |= (np.abs(two_prop_z(c0, n_now, c1, n_now)) > 1.959964)

fp_single = np.mean(np.abs(two_prop_z(c0, looks[-1], c1, looks[-1])) > 1.959964)
print("fp_single_look:", round(float(fp_single), 3))
print("fp_five_looks:", round(float(np.mean(ever_rejected)), 3))
print("looks:", looks.tolist())
```

## Where this shows up in LLMs

AI product teams run A/B tests whenever they change system prompts, retrieval pipelines, rerankers, or serving models and measure thumbs-up rate, task completion, or retention. The same power math also tells you how big an *offline* evaluation set must be: trying to spot a 2% accuracy lift with only 200 questions leaves most real wins buried in sampling noise. Always pre-commit to your sample size and stopping rule, or use a sequential testing method designed for repeated looks.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In an A/B test, what is statistical power?",
      "options": [
        "The probability of rejecting the null when a real lift of the target size exists",
        "The probability of seeing a false positive when no lift exists",
        "The total traffic divided equally between control and treatment",
        "The difference in conversion rate between the two arms"
      ],
      "answer": 0,
      "explain": "Power is 1 minus the Type II error rate beta. It measures how reliably your test catches a real effect of size delta."
    },
    {
      "q": "In the worked example, changing the minimum detectable lift from 0.04 to 0.02 raised required traffic per arm from 2,389 to 9,493. Why?",
      "options": [
        "The baseline rate p0 doubled",
        "The normal critical value z increased by four",
        "Required sample size scales inversely with the square of the effect size",
        "The target power jumped from 80% to 99%"
      ],
      "answer": 2,
      "explain": "Because (p1 - p0) is squared in the denominator of the sample-size formula, halving the detectable lift roughly quadruples the required sample size."
    },
    {
      "q": "What happened in the simulation when the team peeked five times under the null hypothesis and stopped on any |z| > 1.96?",
      "options": [
        "The false-positive rate stayed at 0.05",
        "The false-positive rate jumped from 0.05 to 0.143",
        "Statistical power fell to zero",
        "The test required fewer total sessions to reach the truth"
      ],
      "answer": 1,
      "explain": "Each extra interim check creates another chance for random fluctuations to cross 1.96, nearly tripling the real false-positive rate from 5% to 14.3%."
    },
    {
      "q": "Which change increases statistical power without changing the minimum detectable lift?",
      "options": [
        "Cutting the sample size in half",
        "Checking the dashboard every hour and stopping early",
        "Lowering alpha from 0.05 to 0.001",
        "Increasing the sample size per arm"
      ],
      "answer": 3,
      "explain": "More samples narrow both sampling distributions, pushing more of the alternative curve past the rejection threshold. Lowering alpha actually shrinks power, and peeking inflates false positives."
    }
  ]
}
```
