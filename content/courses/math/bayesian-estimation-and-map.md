---
title: "Bayesian estimation and MAP"
summary: "Combining a prior belief with observed likelihood yields a posterior distribution over parameters, with MAP picking the mode and weight decay acting as a Gaussian prior."
---

Imagine testing a new JSON validator on just ten examples and watching it pass nine of them. Maximum likelihood estimation (MLE) takes the raw fraction at face value and predicts 90% accuracy. On a sample that small, a sensible engineer stays skeptical and pulls the estimate toward something less extreme. Bayesian estimation formalises that pull.

Drag left and right in the sketch below to change the number of successes $k$ out of $n = 10$ trials, and drag up and down to change the symmetric Beta prior strength $\alpha_0 = \beta_0$. Watch the teal posterior curve sit between the muted prior and the cobalt likelihood peak, with the orange dot marking the MAP estimate.

```p5
// @title Beta-Binomial posterior update
// @height 340
// @caption Drag left/right for observed successes k (out of 10), and up/down for prior strength alpha0.
function sketch(p, size) {
  var k = 9;
  var n = 10;
  var alpha0 = 2;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateFromMouse() {
    k = Math.round(p.constrain(p.map(p.mouseX, 44, p.width - 28, 0, n), 0, n));
    alpha0 = Math.round(p.constrain(p.map(p.mouseY, p.height - 48, 48, 1, 10), 1, 10));
  }
  p.mouseDragged = updateFromMouse;
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateFromMouse();
    }
  };
  function unnormBeta(x, a, b) {
    if (x <= 0 || x >= 1) return (a === 1 && x === 0) || (b === 1 && x === 1) ? 1 : 0;
    return Math.exp((a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x));
  }
  function drawCurve(a, b, L, R, T, B, col, sw) {
    var steps = 120;
    var vals = [];
    var mx = 0.0001;
    for (var i = 0; i <= steps; i++) {
      var x = i / steps;
      var v = unnormBeta(x, a, b);
      vals.push(v);
      if (v > mx) mx = v;
    }
    p.noFill();
    p.stroke(col[0], col[1], col[2]);
    p.strokeWeight(sw);
    p.beginShape();
    for (i = 0; i <= steps; i++) {
      var px = L + (i / steps) * (R - L);
      var py = B - (vals[i] / mx) * (B - T - 14);
      p.vertex(px, py);
    }
    p.endShape();
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 44, R = p.width - 28, T = 44, B = p.height - 46;
    function X(t) { return L + t * (R - L); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(L, B, R, B);

    var aPost = alpha0 + k;
    var bPost = alpha0 + (n - k);
    var mle = k / n;
    var postMean = aPost / (aPost + bPost);
    var mapEst = (aPost > 1 && bPost > 1) ? (aPost - 1) / (aPost + bPost - 2) : mle;

    drawCurve(alpha0, alpha0, L, R, T, B, [110, 118, 129], 2);
    drawCurve(k + 1, n - k + 1, L, R, T, B, [36, 70, 216], 2);
    drawCurve(aPost, bPost, L, R, T, B, [14, 140, 122], 3);

    p.stroke(36, 70, 216);
    p.strokeWeight(1.5);
    p.line(X(mle), T + 18, X(mle), B);

    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(X(mapEst), T + 14, 11);

    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("k=" + k + "/" + n + "  prior Beta(" + alpha0 + "," + alpha0 + ")  MLE=" + mle.toFixed(2) + "  MAP=" + mapEst.toFixed(2) + "  mean=" + postMean.toFixed(2), L, 20);

    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (var t = 0; t <= 1.01; t += 0.2) {
      p.text(t.toFixed(1), X(t), B + 7);
    }
    p.text("parameter theta (curves scaled to same peak height)", (L + R) / 2, B + 26);

    p.textAlign(p.LEFT, p.CENTER);
    p.fill(110, 118, 129);
    p.text("prior", L + 8, T + 26);
    p.fill(36, 70, 216);
    p.text("likelihood", L + 8, T + 44);
    p.fill(14, 140, 122);
    p.text("posterior", L + 8, T + 62);
    p.fill(255, 79, 31);
    p.text("MAP peak", L + 8, T + 80);
  };
}
```

## The idea

In **Bayesian estimation**, an unknown parameter $\theta$ is treated as a random variable with a distribution of plausible values. Before seeing data $D$, you encode initial beliefs in a **prior** $p(\theta)$. After observing $D$, you multiply the prior by the **likelihood** $p(D \mid \theta)$ and renormalise to obtain the **posterior** $p(\theta \mid D)$.

With the full posterior in hand, you have two common point summaries:

- The **posterior mean** averages $\theta$ over the whole posterior distribution.
- The **maximum a posteriori (MAP)** estimate picks the single highest peak (mode) of the posterior.

A flat prior makes MAP match MLE. A stronger prior pulls the estimate toward your initial belief, acting like extra pseudo-observations. As real data pile up, the likelihood overwhelms the prior, so Bayesian mean, MAP, and MLE all converge.

## The formula

Bayes' rule for parameters drops the normalising constant $p(D)$ when comparing values of $\theta$:

$$
p(\theta \mid D) \propto p(D \mid \theta)\,p(\theta)
$$

Here $p(\theta \mid D)$ is the posterior, $p(D \mid \theta)$ is the likelihood, and $p(\theta)$ is the prior. Taking logs turns the product into a sum, giving the **MAP objective**:

$$
\hat{\theta}_{\text{MAP}} = \arg\max_{\theta}\bigl[\log p(D \mid \theta) + \log p(\theta)\bigr]
$$

For binary trials with $k$ successes in $n$ attempts and a conjugate **Beta prior** $\text{Beta}(\alpha_0, \beta_0)$, the posterior is also a Beta distribution: $\text{Beta}(\alpha_0 + k, \beta_0 + n - k)$. Writing $\alpha' = \alpha_0 + k$ and $\beta' = \beta_0 + n - k$, the posterior mean and mode (when $\alpha' > 1$ and $\beta' > 1$) are:

$$
\text{mean} = \frac{\alpha'}{\alpha' + \beta'}, \qquad \hat{\theta}_{\text{MAP}} = \frac{\alpha' - 1}{\alpha' + \beta' - 2}
$$

Here $\alpha_0$ and $\beta_0$ act like prior pseudo-counts of successes and failures.

The same math explains **L2 regularization**. Placing a zero-mean Gaussian prior $w \sim \mathcal{N}(0, \tau^2)$ on a model weight adds $\log p(w) = -\frac{w^2}{2\tau^2} + C$. Maximising the log posterior with noise variance $\sigma^2$ is identical to minimising squared error plus $\lambda w^2$, where $\lambda = \sigma^2 / \tau^2$. Tighter prior variance $\tau^2$ means stronger weight decay $\lambda$.

## The worked example

Suppose you evaluate an LLM validator on a new domain with a weakly informative prior $\text{Beta}(2, 2)$, centered at $0.50$. These numbers are illustrative:

| Setting | Posterior | MLE | Posterior mean | MAP | 95% credible interval |
|---|---|---|---|---|---|
| $k = 9, n = 10$, $\text{Beta}(2, 2)$ | $\text{Beta}(11, 3)$ | 0.900 | 0.786 | 0.833 | $[0.545, 0.950]$ |
| $k = 90, n = 100$, $\text{Beta}(2, 2)$ | $\text{Beta}(92, 12)$ | 0.900 | 0.885 | 0.892 | $[0.817, 0.938]$ |
| $k = 9, n = 10$, flat $\text{Beta}(1, 1)$ | $\text{Beta}(10, 2)$ | 0.900 | 0.833 | 0.900 | $[0.587, 0.977]$ |

With only 10 trials, the $\text{Beta}(2, 2)$ prior pulls the raw 0.900 MLE down to a posterior mean of 0.786 and a MAP of 0.833, with a wide 95% credible interval of $[0.545, 0.950]$. At 100 trials with the exact same 90% pass rate, the posterior narrows dramatically (standard deviation drops from $0.106$ to $0.031$), and both mean ($0.885$) and MAP ($0.892$) nearly match MLE. With a flat $\text{Beta}(1, 1)$ prior at $n = 10$, MAP equals MLE ($0.900$) exactly.

For the Gaussian-L2 check, take a single noisy observation $y = 4.0$ with likelihood noise $\sigma = 1.0$. Changing the prior standard deviation $\tau$ shrinks the MAP weight estimate toward zero:

- $\tau = 1.0 \implies \lambda = 1.000 \implies w_{\text{MAP}} = 2.000$
- $\tau = 2.0 \implies \lambda = 0.250 \implies w_{\text{MAP}} = 3.200$
- $\tau = 10.0 \implies \lambda = 0.010 \implies w_{\text{MAP}} = 3.960$

## Code

This NumPy script reproduces every posterior summary, credible interval (via a dense grid CDF), and Gaussian MAP shrinkage check.

```python
import numpy as np

alpha0, beta0 = 2, 2

def summarize_beta_binomial(label, k, n, a0=alpha0, b0=beta0):
    a_post = a0 + k
    b_post = b0 + (n - k)
    mle = k / n
    post_mean = a_post / (a_post + b_post)
    post_map = (a_post - 1) / (a_post + b_post - 2)
    post_var = (a_post * b_post) / (((a_post + b_post) ** 2) * (a_post + b_post + 1))
    post_std = np.sqrt(post_var)
    grid = np.linspace(0.0, 1.0, 10001)
    g = np.clip(grid, 1e-15, 1.0 - 1e-15)
    log_unnorm = (a_post - 1) * np.log(g) + (b_post - 1) * np.log(1.0 - g)
    log_unnorm -= log_unnorm.max()
    pdf = np.exp(log_unnorm)
    pdf[0], pdf[-1] = 0.0, 0.0
    cdf = np.cumsum(pdf)
    cdf /= cdf[-1]
    lo = float(grid[np.searchsorted(cdf, 0.025)])
    hi = float(grid[np.searchsorted(cdf, 0.975)])
    print(f"{label}: Beta({a_post}, {b_post}) | MLE={mle:.3f} | mean={post_mean:.3f} | MAP={post_map:.3f} | std={post_std:.3f} | CI95=[{lo:.3f}, {hi:.3f}]")

summarize_beta_binomial("small_n10", k=9, n=10)
summarize_beta_binomial("large_n100", k=90, n=100)
summarize_beta_binomial("flat_n10", k=9, n=10, a0=1, b0=1)

y, sigma = 4.0, 1.0
for tau in [1.0, 2.0, 10.0]:
    lam = (sigma ** 2) / (tau ** 2)
    w_map = y / (1.0 + lam)
    print(f"tau={tau}: lambda={lam:.3f}, w_MLE={y:.3f}, w_MAP={w_map:.3f}")
```

## Where this shows up in LLMs

Every time you train a neural network with L2 regularization (weight decay), you are doing approximate MAP estimation under a zero-mean Gaussian prior on the weights. Bayesian smoothing also prevents n-gram counts, reward rates, and small evaluation slices from collapsing to literal 0 or 1 estimates. Unlike frequentist confidence intervals, a 95% Bayesian credible interval directly tells you the range that holds 95% of posterior probability mass given your prior and data.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "When does MAP estimation produce the exact same point estimate as MLE for a Beta-Binomial model?",
      "options": [
        "Whenever k equals zero",
        "Whenever the sample size n is larger than 10",
        "Whenever the prior is strongly peaked at 0.5",
        "Whenever the prior is flat, Beta(1, 1)"
      ],
      "answer": 3,
      "explain": "With Beta(1, 1), log p(theta) is constant across (0, 1), so maximising log likelihood plus log prior reduces to maximising the log likelihood alone. In the worked example, flat Beta(1, 1) gave MAP = MLE = 0.900."
    },
    {
      "q": "In the worked example with Beta(2, 2), what happens when you observe 90/100 instead of 9/10?",
      "options": [
        "The posterior shifts further away from 0.900",
        "Both posterior mean and MAP move much closer to 0.900 and the credible interval narrows",
        "The standard deviation increases by a factor of three",
        "The prior completely overrides the data"
      ],
      "answer": 1,
      "explain": "As data accumulate, the 4 pseudo-counts of Beta(2, 2) matter much less relative to n = 100. The posterior std shrinks from 0.106 to 0.031 and MAP rises from 0.833 to 0.892."
    },
    {
      "q": "In the Gaussian prior connection to L2 regularization, what happens when you shrink the prior standard deviation tau?",
      "options": [
        "Weight decay lambda becomes smaller",
        "MAP becomes identical to MLE",
        "Weight decay lambda grows stronger, pulling weights closer to zero",
        "The likelihood noise sigma must become negative"
      ],
      "answer": 2,
      "explain": "Because lambda equals sigma squared divided by tau squared, a tighter prior (smaller tau) increases the penalty on large weights and shrinks w_MAP toward zero."
    },
    {
      "q": "How does a 95% Bayesian credible interval differ from a frequentist 95% confidence interval?",
      "options": [
        "Under the chosen prior and model, the credible interval directly holds 95% of posterior probability for the parameter",
        "Credible intervals never shrink when you add more data",
        "Credible intervals assume the prior is always Beta(2, 2)",
        "Confidence intervals always equal the MAP estimate"
      ],
      "answer": 0,
      "explain": "A Bayesian posterior gives a probability distribution over the parameter itself, so the interval [0.545, 0.950] reflects 95% posterior probability given the prior and data."
    }
  ]
}
```
