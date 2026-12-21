---
title: "AI privacy and compliance"
summary: "Deploying language models responsibly requires data minimization, access and retention controls, regulatory awareness, and formal privacy bounds when publishing aggregates."
---

Every prompt sent to a language model can carry sensitive facts: names, account numbers, medical notes, or internal contracts. Once that text enters an AI system, it rarely stays in one place. It can spill into debug logs, evaluation snapshots, vector indexes, third-party API retention stores, or even fine-tuned model weights.

Drag left and right in the sketch below to change the privacy budget $\varepsilon$ (from `0.1` to `2.0`) for the Laplace mechanism applied to an aggregate count (sensitivity $\Delta f = 1$). Watch how a smaller $\varepsilon$ flattens and widens the noise curve (stronger privacy, larger error), while a larger $\varepsilon$ sharpens it around zero (closer to the true count, weaker privacy).

```p5
// @title Laplace noise distribution vs privacy budget
// @height 340
// @caption Drag left and right to change epsilon and see how noise scale b = 1 / epsilon shifts.
function sketch(p, size) {
  var eps = 0.5;
  var xRange = 20;
  var yMax = 0.55;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    eps = p.constrain(p.map(p.mouseX, 56, p.width - 28, 0.1, 2.0), 0.1, 2.0);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var b = 1.0 / eps;
    var L = 56, R = p.width - 28, T = 38, B = p.height - 52;
    function X(v) { return L + ((v + xRange) / (2 * xRange)) * (R - L); }
    function Y(d) { return B - (Math.min(d, yMax) / yMax) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 0.5; g += 0.1) { p.line(L, Y(g), R, Y(g)); }
    p.line(X(0), T, X(0), B);
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);

    // 95% interval shading bars
    var hw95 = b * Math.log(20);
    var cl = X(Math.max(-xRange, -hw95));
    var cr = X(Math.min(xRange, hw95));
    p.noStroke();
    p.fill(14, 140, 122);
    p.rect(cl, B - 6, cr - cl, 6);

    // Laplace density curve
    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    var px = X(-xRange);
    var py = Y(Math.exp(-Math.abs(-xRange) / b) / (2 * b));
    for (var x = -xRange + 0.25; x <= xRange + 0.01; x += 0.25) {
      var dens = Math.exp(-Math.abs(x) / b) / (2 * b);
      var nx = X(x), ny = Y(dens);
      p.line(px, py, nx, ny);
      px = nx;
      py = ny;
    }

    // Peak dot
    var peakY = Y(1 / (2 * b));
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(X(0), peakY, 10);

    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.CENTER, p.TOP);
    for (var tx = -20; tx <= 20; tx += 10) { p.text(tx, X(tx), B + 8); }
    p.text("Noise added to true count (users)", (L + R) / 2, B + 28);

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("epsilon = " + eps.toFixed(2) + "  |  scale b = " + b.toFixed(2) + "  |  expected |noise| = " + b.toFixed(2), L, 12);
    p.fill(14, 140, 122);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("95% bar: +/-" + hw95.toFixed(2), R, 12);
  };
}
```

## The idea

Privacy engineering treats personal and confidential data as a liability to minimize, isolate, and delete cleanly. Compliance frameworks such as the GDPR emphasize core principles that map directly onto AI architecture: **data minimization** (collect only what the task needs), **purpose limitation** (do not silently repurpose chat logs for unrelated training), **storage limitation** (expire raw logs on a schedule), and individual rights such as access and erasure.

In an LLM application, four practical controls carry most of the weight:

**Redaction and pseudonymization.** Strip or mask emails, phone numbers, and identifiers before prompts reach application logs, analytics stores, or external inference APIs.

**Retention and residency boundaries.** Configure inference providers with contractual zero-data-retention terms when handling regulated records, verify that prompts are not used to train third-party models, and route data to approved geographic regions.

**Erasure propagation.** When a user asks to delete their data, deleting one row in the primary database is not enough. Retrieval systems must remove matching chunks from the vector index, purge cached answers, and scrub expired logs. By contrast, information baked into fine-tuned model weights is difficult and expensive to remove cleanly, which favors keeping mutable personal facts in retrieval stores rather than weights.

**Audit trails and human oversight.** High-stakes automated decisions (such as credit, hiring, or healthcare triage) require traceable inputs, versioned model identifiers, and a clear path for human review. Note that engineering guidance is not legal advice; compliance interpretations depend on jurisdiction and use case.

## The formula

When teams publish aggregate statistics from sensitive AI logs (for example, how many users triggered a policy topic), **differential privacy** adds calibrated random noise so the published result barely changes whether any single user is included. For a numeric query $f(D)$ with global sensitivity $\Delta f$ (the maximum change caused by adding or removing one user's record), the Laplace mechanism outputs:

$$
M(D) = f(D) + \operatorname{Lap}(b), \qquad b = \frac{\Delta f}{\varepsilon}
$$

Here $\varepsilon > 0$ is the privacy budget (smaller means stronger privacy), $b$ is the scale of the zero-mean Laplace distribution, and the expected absolute noise is $\mathbb{E}[|\operatorname{Lap}(b)|] = b$. Because $\Pr(|\operatorname{Lap}(b)| > t) = e^{-t/b}$, 95% of noisy outputs fall within $\pm b \ln(20)$.

When you release $k$ independent queries on the same dataset with budgets $\varepsilon_1, \dots, \varepsilon_k$, **sequential composition** adds the budgets:

$$
\varepsilon_{\text{total}} = \sum_{i=1}^{k} \varepsilon_i
$$

## The worked example

An enterprise AI assistant logs $N = 10{,}000$ user conversations. You want to publish the count of users who hit a sensitive billing-dispute category, where the true count is $f(D) = 200$. Each user adds at most $1$ to the count, so $\Delta f = 1$.

| Privacy budget $\varepsilon$ | Scale $b = 1/\varepsilon$ | Relative error ($b / 200$) | 95% half-width ($b \ln 20$) | Simulated MAE (5,000 draws) |
|---|---|---|---|---|
| 0.1 | 10.0 | 5.0% | +/-29.96 | 10.11 |
| 0.5 | 2.0 | 1.0% | +/-5.99 | 1.99 |
| 2.0 | 0.5 | 0.25% | +/-1.50 | 0.50 |

At $\varepsilon = 0.5$, the published count fluctuates by about $2.0$ users on average ($1.0\%$ of $200$), and 95% of releases land within $\pm 5.99$ users. Repeated releases accumulate risk: publishing $k = 12$ weekly reports at $\varepsilon_i = 0.5$ each consumes a combined budget of $\varepsilon_{\text{total}} = 12 \times 0.5 = 6.0$.

For individual erasure, suppose one user owns $3$ documents inside an illustrative $50{,}000$-chunk retrieval index ($0.006\%$ of the index). Deleting those $3$ records from the primary store and vector index removes them completely from future answers, without retraining the underlying model.

## Code

This Python block computes the theoretical Laplace bounds, checks sequential composition, and verifies the empirical mean absolute error over 5,000 seeded draws.

```python
import math
import numpy as np

true_count = 200
sensitivity = 1.0
rng = np.random.default_rng(0)
trials = 5000

for eps in [0.1, 0.5, 2.0]:
    b = sensitivity / eps
    rel_err_pct = (b / true_count) * 100
    hw_95 = b * math.log(20)
    noise = rng.laplace(loc=0.0, scale=b, size=trials)
    emp_mae = float(np.mean(np.abs(noise)))
    emp_in_95 = float(np.mean(np.abs(noise) <= hw_95) * 100)
    print(f"eps={eps:.1f}: b={b:.1f}, rel_err={rel_err_pct:.2f}%, ci95=+/-{round(hw_95, 2)}, emp_mae={round(emp_mae, 2)}, in_95={round(emp_in_95, 1)}%")

weeks, eps_per_week = 12, 0.5
print(f"sequential_composition: {weeks} x {eps_per_week} = {weeks * eps_per_week:.1f}")
print(f"erasure_fraction: {3 / 50000 * 100:.4f}%")
```

## Where this shows up in LLMs

Most commercial LLM deployments achieve baseline compliance through operational controls: PII redaction filters, role-based access to retrieval indexes, zero-data-retention API agreements, and complete deletion pipelines across logs and vector stores. Differential privacy is useful for publishing aggregate usage analytics and in specialized private training setups, though applying formal per-token differential privacy to open-ended RAG answers remains impractical without heavily degrading text utility.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why do privacy-conscious teams usually keep mutable user data in a retrieval index rather than fine-tuning it into model weights?",
      "options": [
        "Because retrieval indexes never require authentication",
        "Because fine-tuned models cannot read text prompts",
        "Because encryption prevents GPUs from running matrix multiplications",
        "Because deleting specific records from a retrieval index is exact and fast, whereas erasing memorized facts from weights is hard"
      ],
      "answer": 3,
      "explain": "Erasure requests require removing user data reliably across every copy. Removing 3 chunks from a vector store is straightforward; scrubbing them from trained weights requires retraining or fragile unlearning."
    },
    {
      "q": "In the worked example (true count = 200, sensitivity = 1), what happens when you tighten epsilon from 0.5 to 0.1?",
      "options": [
        "The noise scale b drops from 2.0 to 0.5",
        "The noise scale b rises from 2.0 to 10.0, giving stronger privacy but 5x larger expected error",
        "The noise scale stays at 2.0",
        "The privacy budget consumed per query becomes zero"
      ],
      "answer": 1,
      "explain": "Scale b = sensitivity / epsilon. Reducing epsilon by 5x multiplies b by 5x, widening the 95% interval from +/-5.99 to +/-29.96 users."
    },
    {
      "q": "If a team publishes 12 weekly reports on the same user population using epsilon = 0.5 per report, what is the total privacy budget under sequential composition?",
      "options": [
        "6.0",
        "0.5",
        "24.0",
        "0.042"
      ],
      "answer": 0,
      "explain": "Sequential composition adds the budgets across releases: 12 x 0.5 = 6.0. Repeatedly querying the same dataset gradually weakens the overall guarantee."
    },
    {
      "q": "Which operational leak is most commonly overlooked when an LLM app promises not to store personal data?",
      "options": [
        "Tokenizer vocabulary size",
        "GPU fan speed metrics",
        "Raw prompts captured inside application debug logs, trace tools, or evaluation snapshots",
        "The floating-point precision of attention weights"
      ],
      "answer": 2,
      "explain": "Even with zero-retention inference APIs, observability pipelines, crash dumps, and saved eval sets frequently capture raw prompts unless redacted or disabled."
    }
  ]
}
```
