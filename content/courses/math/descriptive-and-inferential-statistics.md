---
title: "Descriptive and inferential statistics"
summary: "Summary statistics describe observed data, while estimators, bias analysis, sampling distributions, and confidence intervals quantify uncertainty about the population."
---

Suppose you time eight requests to a language model API and get one slow outlier at 420 milliseconds. Your average latency jumps, yet most users waited far less. Turning those eight numbers into honest engineering decisions takes two steps: describing the sample you actually observed, and inferring what those numbers say about the wider population of requests you did not measure.

Drag the orange outlier dot left and right in the sketch below. Seven latency measurements stay fixed between 110 and 180 milliseconds, while the eighth starts at 420 ms. Watch the cobalt sample mean, the shaded 95% $t$-interval, and the sample standard deviation swing sharply, while the teal median and the interquartile box barely move.

```p5
// @title Outliers and sample confidence intervals
// @height 340
// @caption Drag the orange outlier dot left or right to watch the mean, median, SD, IQR, and 95% t-interval respond.
function sketch(p, size) {
  var base = [110, 125, 130, 140, 150, 165, 180];
  var outlier = 420;
  var xMin = 60, xMax = 680;
  var tCrit = 2.3646;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateOutlier() {
    var L = 36, R = p.width - 28;
    outlier = p.constrain(p.map(p.mouseX, L, R, xMin, xMax), 100, 650);
  }
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) updateOutlier();
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) updateOutlier();
  };
  function quant(sorted, q) {
    var pos = q * (sorted.length - 1);
    var lo = Math.floor(pos);
    var hi = Math.ceil(pos);
    return sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo]);
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 36, R = p.width - 28;
    var yDots = 128, yBox = 212, yAxis = 278;
    function X(v) { return L + ((v - xMin) / (xMax - xMin)) * (R - L); }

    var vals = base.concat([outlier]).sort(function (a, b) { return a - b; });
    var n = vals.length;
    var sum = 0;
    for (var i = 0; i < n; i++) sum += vals[i];
    var mean = sum / n;
    var ss = 0;
    for (i = 0; i < n; i++) ss += (vals[i] - mean) * (vals[i] - mean);
    var sd = Math.sqrt(ss / (n - 1));
    var se = sd / Math.sqrt(n);
    var lo = Math.max(xMin, mean - tCrit * se);
    var hi = Math.min(xMax, mean + tCrit * se);
    var q1 = quant(vals, 0.25);
    var med = quant(vals, 0.5);
    var q3 = quant(vals, 0.75);
    var iqr = q3 - q1;

    // 95% t-interval band around mean
    p.noStroke();
    p.fill(36, 70, 216, 40);
    p.rect(X(lo), yDots - 32, Math.max(X(hi) - X(lo), 2), 64, 4);

    // Axis and grid
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(L, yAxis, R, yAxis);
    p.line(L, yDots, R, yDots);

    // Mean and median vertical guides
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.line(X(mean), yDots - 36, X(mean), yDots + 36);
    p.stroke(14, 140, 122);
    p.strokeWeight(2.5);
    p.line(X(med), yDots - 36, X(med), yBox + 22);

    // Data dots
    p.noStroke();
    for (i = 0; i < base.length; i++) {
      p.fill(36, 70, 216);
      p.circle(X(base[i]), yDots, 11);
    }
    p.fill(255, 79, 31);
    p.circle(X(outlier), yDots, 14);

    // IQR box plot underneath
    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    p.line(X(vals[0]), yBox, X(q1), yBox);
    p.line(X(q3), yBox, X(vals[n - 1]), yBox);
    p.fill(14, 140, 122, 45);
    p.rect(X(q1), yBox - 16, Math.max(X(q3) - X(q1), 2), 32, 3);
    p.line(X(med), yBox - 16, X(med), yBox + 16);

    // Readouts
    p.noStroke();
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(36, 70, 216);
    p.text("mean: " + mean.toFixed(1) + " ms   SD: " + sd.toFixed(1) + "   95% t-CI: [" + lo.toFixed(1) + ", " + hi.toFixed(1) + "]", L, 16);
    p.fill(14, 140, 122);
    p.text("median: " + med.toFixed(1) + " ms   IQR: " + iqr.toFixed(1) + " ms   (Q1 " + q1.toFixed(1) + ", Q3 " + q3.toFixed(1) + ")", L, 38);
    p.fill(255, 79, 31);
    p.text("dragged point: " + outlier.toFixed(0) + " ms", L, 60);

    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (var tick = 100; tick <= 650; tick += 100) {
      p.text(tick, X(tick), yAxis + 6);
    }
    p.text("latency (ms)", (L + R) / 2, yAxis + 26);
  };
}
```

## Mean, median, variance, and quantiles

Descriptive statistics summarize center and spread in a sample $x_1, \dots, x_n$.

- **Mean:** $\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i$. It is the balance point, so extreme outliers pull it sharply.
- **Median:** sort the sample as $x_{(1)} \le \dots \le x_{(n)}$; take the middle value (odd $n$) or the average of the middle two (even $n$). Moving the largest point leaves it unchanged.
- **Variance and standard deviation:** using $n - 1$ (justified below),

$$
s^2 = \frac{1}{n - 1}\sum_{i=1}^n (x_i - \bar{x})^2, \qquad s = \sqrt{s^2}
$$

Here $n$ is sample size, $x_i$ is observation $i$, $\bar{x}$ is the sample mean, $s^2$ is sample variance, and $s$ is sample standard deviation in the data's units. Squaring magnifies outliers.

- **Quantiles and IQR:** the $q$-quantile ($q \in [0, 1]$) splits the data with roughly fraction $q$ below it (linear interpolation between adjacent ranks is standard). Quartiles $Q_1, Q_2, Q_3$ mark 25%, 50%, and 75%. The **interquartile range** $\operatorname{IQR} = Q_3 - Q_1$ measures the middle 50% and resists outliers.

## Population and sample

A **population** is the full distribution, described by fixed unknown **parameters** ($\mu, \sigma^2, q_p$). A **sample** is $n$ collected draws $X_1, \dots, X_n$, summarized by **statistics** ($\bar{x}, s^2, \hat{q}_p$). Inference assumes representative, typically i.i.d. sampling; if slow timed-out requests are dropped from logs, no formula corrects that selection bias.

## Estimators

An **estimator** $\hat{\theta} = g(X_1, \dots, X_n)$ is a random variable mapping a sample to a guess for parameter $\theta$; its observed value is an **estimate**. When $\mathbb{E}[\hat{\theta}^2] < \infty$, **mean squared error (MSE)** decomposes as:

$$
\operatorname{MSE}(\hat{\theta}) = \mathbb{E}\bigl[(\hat{\theta} - \theta)^2\bigr] = \operatorname{Bias}(\hat{\theta})^2 + \operatorname{Var}(\hat{\theta})
$$

Here $\theta$ is the true parameter, $\hat{\theta}$ is the estimator, $\mathbb{E}$ is expectation, and $\operatorname{Var}$ is variance. An estimator is **consistent** if $\hat{\theta}_n \xrightarrow{P} \theta$ as $n \to \infty$ (see the law of large numbers and central limit theorem lesson).

## Bias and Bessel's correction

**Bias** measures systematic error on average:

$$
\operatorname{Bias}(\hat{\theta}) = \mathbb{E}[\hat{\theta}] - \theta
$$

An estimator is **unbiased** when $\mathbb{E}[\hat{\theta}] = \theta$. For any finite-mean distribution, $\bar{X}$ is unbiased for $\mu$.

Naive variance $\hat{\sigma}_n^2 = \frac{1}{n}\sum_{i=1}^n (X_i - \bar{X})^2$ is biased because $\bar{X}$ hugs the sample closer than $\mu$ does: $\sum (X_i - \bar{X})^2 = \sum (X_i - \mu)^2 - n(\bar{X} - \mu)^2$. For i.i.d. draws with variance $\sigma^2$, taking expectations yields:

$$
\mathbb{E}[\hat{\sigma}_n^2] = \frac{n\sigma^2 - n(\sigma^2 / n)}{n} = \frac{n - 1}{n}\,\sigma^2
$$

Here $n$ is sample size and $\sigma^2$ is population variance. Multiplying by $\frac{n}{n-1}$ gives **Bessel's correction** ($s^2$, `ddof=1`), unbiased for $n \ge 2$. Yet unbiasedness does not always minimize MSE: for normal data, $\hat{\sigma}_n^2$ has lower MSE than $s^2$. Also, $s = \sqrt{s^2}$ stays slightly downward-biased for $\sigma$ by Jensen's inequality ($\mathbb{E}[\sqrt{s^2}] < \sqrt{\mathbb{E}[s^2]} = \sigma$ whenever $\sigma > 0$).

## Sampling distributions

Repeating data collection across fresh samples of size $n$ produces the **sampling distribution** of a statistic. Distinguish the **data distribution** (width $\sigma$) from the **sampling distribution of $\bar{X}$** (width $\sigma / \sqrt{n}$, the standard error). For normal data, $\bar{X}$ is exactly normal; for non-normal finite-variance data, the CLT approximates it as normal for large $n$.

## Confidence intervals

For i.i.d. normal draws with **unknown** $\sigma$ and $n \ge 2$, estimating $\sigma$ with $s$ makes $(\bar{X} - \mu)/(s/\sqrt{n})$ follow Student's $t$-distribution with $n - 1$ degrees of freedom. The 95% $t$-interval is:

$$
\bar{x} \pm t_{0.975,\,n-1}\,\frac{s}{\sqrt{n}}
$$

Here $\bar{x}$ is sample mean, $s$ is sample SD, $n$ is sample size, and $t_{0.975,\,n-1}$ is the 97.5th percentile of $t_{n-1}$ (approaching $1.96$ as $n$ grows). Under repeated sampling, 95% of intervals built this way contain the fixed true $\mu$. A single computed interval does *not* assign 95% probability to $\mu$. For skewed or nonlinear metrics, use the bootstrap and permutation tests lesson.

## Worked example

Take eight illustrative API latencies (ms): `110, 125, 130, 140, 150, 165, 180, 420`.

1. **Center:** $\bar{x} = 1420 / 8 = 177.5$ ms; median $= (140 + 150)/2 = 145.0$ ms.
2. **Quantiles:** `np.percentile` gives $Q_1 = 128.75$ ms, $Q_3 = 168.75$ ms, and $\operatorname{IQR} = 40.0$ ms.
3. **Spread:** squared deviations from $177.5$ sum to $70700.0$. Naive variance is $8837.5$ (SD $94.008$ ms); unbiased $s^2 = 10100.0$ ($s = 100.499$ ms).
4. **Intervals:** $\widehat{\operatorname{SE}} = 100.499 / \sqrt{8} = 35.532$ ms. With $t_{0.975,\,7} = 2.3646$, the 95% $t$-interval is $[93.481, 261.519]$ ms, wider than the naive $z$-interval $[107.859, 247.141]$ ms.

Replacing `420` with `190` cuts mean and $s$ sharply while leaving median and IQR unchanged:

| Metric | With 420 ms outlier | With 190 ms instead |
|---|---|---|
| Mean (ms) | 177.5 | 148.75 |
| Median (ms) | 145.0 | 145.0 |
| Sample SD $s$ (ms) | 100.499 | 27.871 |
| IQR (ms) | 40.0 | 40.0 |

Across 20,000 samples of size $n = 8$ from $\mathcal{N}(100, 20^2)$ (true variance $400$): average naive variance is $351.841$ (theory $350.0$), average $s^2$ is $402.103$, MSE is lower for naive variance ($37815.2$ vs $46366.4$), average $s$ is $19.347$ (Jensen's bias), and 95% coverage is $95.05\%$ for $t$ versus $91.07\%$ for naive $z$.

## Code

This script reproduces every number in the worked example and simulation.

```python
import math
import numpy as np
from scipy import stats

lat = np.array([110.0, 125.0, 130.0, 140.0, 150.0, 165.0, 180.0, 420.0])
n = len(lat)

mean = float(np.mean(lat))
median = float(np.median(lat))
q25, q75 = np.percentile(lat, [25, 75])
iqr = float(q75 - q25)
ssd = float(np.sum((lat - mean) ** 2))
var_naive = float(np.var(lat, ddof=0))
var_sample = float(np.var(lat, ddof=1))
sd_naive = math.sqrt(var_naive)
sd_sample = math.sqrt(var_sample)
se = sd_sample / math.sqrt(n)

t_crit = float(stats.t.ppf(0.975, df=n - 1))
z_crit = float(stats.norm.ppf(0.975))

print("mean:", round(mean, 3), "median:", round(median, 3))
print("q25:", round(float(q25), 3), "q75:", round(float(q75), 3), "iqr:", round(iqr, 3))
print("sum_sq_dev:", round(ssd, 3))
print("var_naive:", round(var_naive, 3), "sd_naive:", round(sd_naive, 3))
print("var_sample:", round(var_sample, 3), "sd_sample:", round(sd_sample, 3))
print("se:", round(se, 3))
print("t_crit:", round(t_crit, 4), "z_crit:", round(z_crit, 4))
print("t_95_ci:", round(mean - t_crit * se, 3), "to", round(mean + t_crit * se, 3))
print("z_95_ci:", round(mean - z_crit * se, 3), "to", round(mean + z_crit * se, 3))

clean = np.array([110.0, 125.0, 130.0, 140.0, 150.0, 165.0, 180.0, 190.0])
cq25, cq75 = np.percentile(clean, [25, 75])
print(
    "clean mean:", round(float(np.mean(clean)), 3),
    "median:", round(float(np.median(clean)), 3),
    "iqr:", round(float(cq75 - cq25), 3),
    "sd_sample:", round(float(np.std(clean, ddof=1)), 3),
)

rng = np.random.default_rng(0)
pop_mu, pop_sd = 100.0, 20.0
pop_var = pop_sd ** 2
samples = rng.normal(pop_mu, pop_sd, size=(20000, n))
s_means = samples.mean(axis=1)
s_var_naive = samples.var(axis=1, ddof=0)
s_var_unb = samples.var(axis=1, ddof=1)
s_sd_unb = np.sqrt(s_var_unb)
s_se = s_sd_unb / math.sqrt(n)

t_cov = float(np.mean((s_means - t_crit * s_se <= pop_mu) & (pop_mu <= s_means + t_crit * s_se)))
z_cov = float(np.mean((s_means - z_crit * s_se <= pop_mu) & (pop_mu <= s_means + z_crit * s_se)))
print("avg_mean:", round(float(s_means.mean()), 3), "emp_se:", round(float(s_means.std(ddof=1)), 3))
print("avg_var_naive:", round(float(s_var_naive.mean()), 3), "avg_var_unb:", round(float(s_var_unb.mean()), 3))
print("avg_sd_sample:", round(float(s_sd_unb.mean()), 3))
print("mse_naive:", round(float(np.mean((s_var_naive - pop_var) ** 2)), 1), "mse_unb:", round(float(np.mean((s_var_unb - pop_var) ** 2)), 1))
print("t_95_coverage:", round(t_cov, 4), "z_95_coverage:", round(z_cov, 4))
```

## Where this shows up in LLMs

Production LLM monitoring tracks latency quantiles (p50, p95, p99) instead of raw means alone because rare long generations skew averages. When evaluating checkpoints, teams report confidence intervals alongside benchmark scores to separate real improvements from sampling noise (and feed those estimates into tests from the hypothesis testing and p-values lesson). Inside training, gradient estimators and reward estimators trade bias against variance constantly: smaller batches add variance, while stale or approximate targets introduce bias.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does Bessel's correction divide the sum of squared deviations by n - 1 instead of n?",
      "options": [
        "To guarantee the sample standard deviation is always smaller",
        "Because deviations around the sample mean are smaller on average than around the true mean, creating a -sigma^2 / n bias",
        "To turn the variance into a quantile",
        "Because the sample mean is biased for the population mean"
      ],
      "answer": 1,
      "explain": "Using the sample mean absorbs one degree of freedom and shrinks the expected sum of squares to (n - 1) sigma^2. Dividing by n - 1 removes that bias for the variance, though s = sqrt(s^2) still has slight downward bias."
    },
    {
      "q": "In the worked example, what happened when the 420 ms outlier was replaced with 190 ms?",
      "options": [
        "Both mean and median dropped by nearly 30 ms",
        "IQR dropped sharply while sample SD stayed near 100 ms",
        "The median changed from 145 ms to 177.5 ms",
        "Mean dropped from 177.5 to 148.75 ms and SD plunged from 100.499 to 27.871 ms, while median (145.0) and IQR (40.0) stayed unchanged"
      ],
      "answer": 3,
      "explain": "Mean and variance depend on exact distances, so an outlier moves them heavily. Median and IQR depend only on ranks and the middle half of the data, so replacing the maximum above 180 left them untouched."
    },
    {
      "q": "In the N(100, 20^2) simulation with n = 8, why did the 95% t-interval achieve 95.05% coverage while the naive z-interval achieved only 91.07%?",
      "options": [
        "Because estimating the unknown sigma with s adds uncertainty, requiring heavier tails from the t-distribution",
        "Because the z-interval always produces wider intervals than the t-interval",
        "Because the sample mean is biased when n = 8",
        "Because 20,000 trials is too few for the z-interval"
      ],
      "answer": 0,
      "explain": "With small n and unknown sigma, using s in place of sigma inflates the spread of the standardized statistic. Student's t-distribution accounts for that with a larger critical value (2.3646 versus 1.96 at df = 7)."
    },
    {
      "q": "Which statement correctly interprets a 95% confidence interval [93.48, 261.52] ms computed from a single sample?",
      "options": [
        "95% of future individual API requests will finish between 93.48 and 261.52 ms",
        "There is a 95% chance the true mean will drift outside that range tomorrow",
        "Under repeated sampling from the same population, 95% of intervals built by this procedure contain the true fixed mean",
        "The sample median lies inside this interval with probability 1"
      ],
      "answer": 2,
      "explain": "The 95% rate describes the long-run reliability of the interval procedure across repeated samples, not a probability distribution over individual requests or a random true mean."
    }
  ]
}
```
