---
title: "Research direction: dynamic model selection"
summary: "Dynamic model selection routes each query to a cheap or strong model, balancing cost, latency and quality under uncertain confidence."
---

Sending every user request to a frontier language model wastes compute on simple lookups, formatting tasks, and short summaries. Yet relying only on a small model fails on hard reasoning and ambiguous instructions. **Dynamic model selection** chooses, per query, whether a cheap model suffices or a stronger model is worth its extra cost and latency.

Drag left and right across the chart below to move the escalation threshold $\tau$ across the six evaluated settings from our illustrative 1,000-query experiment ($c_s = 1.0$, $c_\ell = 10.0$). The left panel tracks average per-query cost in cobalt; the right panel tracks accuracy in teal, with the dashed horizontal line marking the always-large ceiling ($0.813$). Signal orange marks the active threshold.

```p5
// @title Cascade cost and accuracy versus threshold tau
// @height 340
// @caption Drag left and right to step tau from 0.40 to 0.90. Watch escalation cost and accuracy move together.
function sketch(p, size) {
  var pts = [
    { tau: 0.40, esc: 37.7, cost: 4.77, acc: 0.729 },
    { tau: 0.50, esc: 44.2, cost: 5.42, acc: 0.747 },
    { tau: 0.60, esc: 50.3, cost: 6.03, acc: 0.765 },
    { tau: 0.70, esc: 57.0, cost: 6.70, acc: 0.774 },
    { tau: 0.80, esc: 66.1, cost: 7.61, acc: 0.790 },
    { tau: 0.90, esc: 79.1, cost: 8.91, acc: 0.800 }
  ];
  var idx = 3;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width) {
      idx = Math.round(p.constrain(p.map(p.mouseX, 36, p.width - 36, 0, pts.length - 1), 0, pts.length - 1));
    }
  };
  function drawPanel(x0, x1, top, bottom, yMin, yMax, key, refVal, refLabel, label) {
    function px(i) { return x0 + (i / (pts.length - 1)) * (x1 - x0); }
    function py(v) { return bottom - ((v - yMin) / (yMax - yMin)) * (bottom - top); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    var s;
    for (s = 0; s <= 4; s++) {
      var y = top + (s / 4) * (bottom - top);
      p.line(x0, y, x1, y);
    }
    if (refVal !== null) {
      p.stroke(110, 118, 129);
      p.strokeWeight(1.5);
      var rx;
      for (rx = x0; rx < x1; rx += 10) {
        p.line(rx, py(refVal), Math.min(rx + 6, x1), py(refVal));
      }
      p.noStroke();
      p.fill(110, 118, 129);
      p.textSize(13);
      p.textAlign(p.LEFT, p.BOTTOM);
      p.text(refLabel, x0 + 4, py(refVal) - 4);
    }
    if (key === "cost") {
      p.stroke(36, 70, 216);
    } else {
      p.stroke(14, 140, 122);
    }
    p.strokeWeight(3);
    var i;
    for (i = 0; i < pts.length - 1; i++) {
      p.line(px(i), py(pts[i][key]), px(i + 1), py(pts[i + 1][key]));
    }
    var cx = px(idx), cy = py(pts[idx][key]);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(cx, cy, 10);
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.CENTER, p.BOTTOM);
    var valTxt = key === "cost" ? pts[idx][key].toFixed(2) : pts[idx][key].toFixed(3);
    p.text(valTxt, cx, cy - 8);
    p.stroke(20, 24, 31);
    p.strokeWeight(1);
    p.line(x0, bottom, x1, bottom);
    p.line(x0, top, x0, bottom);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text(yMax.toFixed(key === "cost" ? 0 : 2), x0 - 6, top);
    p.text(yMin.toFixed(key === "cost" ? 0 : 2), x0 - 6, bottom);
    p.textAlign(p.CENTER, p.TOP);
    for (i = 0; i < pts.length; i += 2) {
      p.text(pts[i].tau.toFixed(1), px(i), bottom + 6);
    }
    p.fill(20, 24, 31);
    p.text(label, (x0 + x1) / 2, bottom + 26);
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var top = 54, bottom = p.height - 54, mid = p.width / 2;
    drawPanel(52, mid - 26, top, bottom, 0, 10, "cost", 10, "always large = 10", "Relative cost vs tau");
    drawPanel(mid + 48, p.width - 24, top, bottom, 0.55, 0.85, "acc", 0.813, "large = 0.813", "Accuracy vs tau");
    var cur = pts[idx];
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("tau = " + cur.tau.toFixed(2) + "   escalated = " + cur.esc.toFixed(1) + "%", 52, 16);
    p.fill(255, 79, 31);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("cost = " + cur.cost.toFixed(2) + "   acc = " + cur.acc.toFixed(3), p.width - 24, 16);
  };
}
```

## Existing work and established algorithms

This section separates **published results** from **proposed ideas** and **unverified hypotheses**.

**Published results.** Chen, Zaharia, and Zou, "FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance" (2023), formalized LLM cascades and showed that sending easy queries to cheaper models before escalating hard ones cuts serving cost sharply without sacrificing aggregate benchmark accuracy. A cascade pairs two parts: a small model that generates a candidate response, and a scoring function that decides whether to accept the response or escalate to a larger model.

Two core architectures divide the design space:

- **Sequential cascades.** The small model always runs first. If its confidence score clears $\tau$, return its answer immediately; otherwise escalate to the large model. Cascades see the candidate answer before deciding, yet pay for *both* models and add sequential delay whenever they escalate.
- **Direct prompt routers.** A lightweight classifier or embedding probe scores the prompt *before* generation and dispatches it straight to one model. Routers avoid double billing on escalated queries, but must judge difficulty without seeing the small model's output.

## Open problems and hypotheses

Routing looks simple on static accuracy plots, yet real deployments face shifting traffic and poorly calibrated scores.

- **Proposed idea (unverified hypothesis):** Combining a cheap direct router for obviously hard prompts with a confidence-based cascade for borderline prompts could eliminate most double billing while keeping output-level verification where uncertainty is highest.
- **Proposed idea (unverified hypothesis):** Updating the escalation threshold $\tau$ online with periodic human or verifier audits could guard against silent quality drops when user topics drift away from the calibration set.
- **Open problem:** Calibration fails silently on out-of-distribution queries. An overconfident small model assigns high scores to wrong answers, starving the large model of exactly the hard prompts that need escalation.

## The formula

Let $c_s$ and $c_\ell$ be the per-query costs of the small and large models ($c_s < c_\ell$), let $c_r$ be the tiny cost of running a prompt router, and let $r(\tau) \in [0, 1]$ be the fraction of queries escalated at threshold $\tau$. Expected per-query costs for a cascade and a direct router are:

$$
C_{\text{cascade}}(\tau) = c_s + r(\tau)\,c_\ell, \qquad C_{\text{router}}(\tau) = c_r + (1 - r(\tau))\,c_s + r(\tau)\,c_\ell
$$

With $p_s^{\text{keep}}(\tau)$ denoting the small model's accuracy on retained queries and $p_\ell^{\text{esc}}(\tau)$ denoting the large model's accuracy on escalated queries, overall accuracy is:

$$
Q(\tau) = (1 - r(\tau))\,p_s^{\text{keep}}(\tau) + r(\tau)\,p_\ell^{\text{esc}}(\tau)
$$

Notice the structural crossover: a cascade adds $r(\tau) c_s$ in extra small-model spend on escalated queries, whereas a direct router pays $c_r$ on every query to skip that waste.

## The worked example

The numbers below are illustrative. Generate $1{,}000$ synthetic queries (seed `0`) with latent difficulty $d \in [0, 1]$, relative costs $c_s = 1.0$, $c_\ell = 10.0$, and $c_r = 0.05$. Always running the small model costs $1.00$ with accuracy $0.572$; always running the large model costs $10.00$ with accuracy $0.813$. Compare three policies at $\tau = 0.70$:

| Policy ($\tau = 0.70$) | Escalation rate | Mean cost | Accuracy | Savings vs large | Gap vs large |
|---|---|---|---|---|---|
| Calibrated cascade | 57.0% | 6.70 | 0.774 | 33.0% | 3.9 pp |
| Overconfident cascade (+0.18 shift) | 45.7% | 5.57 | 0.750 | 44.3% | 6.3 pp |
| Direct prompt router (noisier score) | 59.7% | 6.42 | 0.782 | 35.8% | 3.1 pp |

Two lessons stand out. First, a $+0.18$ overconfidence shift makes the cascade look *cheaper* ($5.57$ versus $6.70$) because it escalates fewer queries, yet accuracy drops from $0.774$ to $0.750$ (a $6.3$ percentage point gap below the large model). Second, the direct router beats the calibrated cascade on both cost ($6.42$ versus $6.70$) and accuracy ($0.782$ versus $0.774$) at $\tau = 0.70$, even though its difficulty score carries twice the noise standard deviation ($0.16$ versus $0.08$), because it avoids paying $c_s = 1.0$ on the nearly 60% of queries routed to the large model.

## Code

This script reproduces the baselines, the six-point threshold sweep, and the policy comparison at $\tau = 0.70$.

```python
import numpy as np

rng = np.random.default_rng(0)
n = 1000
c_s, c_l, c_r = 1.0, 10.0, 0.05

difficulty = rng.uniform(0.0, 1.0, n)
p_small = 1.0 / (1.0 + np.exp(7.0 * (difficulty - 0.58)))
p_large = 1.0 / (1.0 + np.exp(5.0 * (difficulty - 0.92)))
small_ok = rng.random(n) < p_small
large_ok = rng.random(n) < p_large

conf_cal = np.clip(p_small + rng.normal(0.0, 0.08, n), 0.01, 0.99)
conf_over = np.clip(conf_cal + 0.18, 0.01, 0.99)
router_score = np.clip(p_small + rng.normal(0.0, 0.16, n), 0.01, 0.99)

print(f"Always small: cost={c_s:.2f}, acc={small_ok.mean():.3f}")
print(f"Always large: cost={c_l:.2f}, acc={large_ok.mean():.3f}")

def eval_cascade(conf, tau):
    esc = conf < tau
    ok = np.where(esc, large_ok, small_ok)
    return float(esc.mean()), float(c_s + esc.mean() * c_l), float(ok.mean())

def eval_router(score, tau):
    esc = score < tau
    ok = np.where(esc, large_ok, small_ok)
    return float(esc.mean()), float(c_r + (1.0 - esc.mean()) * c_s + esc.mean() * c_l), float(ok.mean())

print("Calibrated cascade sweep:")
for tau in [0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:
    r, cost, acc = eval_cascade(conf_cal, tau)
    print(f"  tau={tau:.2f}: esc={r*100:5.1f}%, cost={cost:.2f}, acc={acc:.3f}")

print("Comparison at tau=0.70:")
for name, fn, arr in [
    ("Calibrated cascade", eval_cascade, conf_cal),
    ("Overconfident cascade", eval_cascade, conf_over),
    ("Direct prompt router", eval_router, router_score),
]:
    r, cost, acc = fn(arr, 0.70)
    print(f"  {name:22s}: esc={r*100:5.1f}%, cost={cost:.2f}, acc={acc:.3f}")
```

## Implementation, benchmarks, and reproducibility

Evaluate routing policies by plotting full **cost-accuracy curves** rather than a single threshold, and compare against a random-routing baseline matching the same escalation rate. Report **mean and p99 latency**, **calibration error** of the router score, and **performance under domain shift** using held-out query types. Include small-model retries and router inference overhead in total serving cost.

## Where this shows up in LLMs

Multi-tier serving stacks combine fast small models with slower frontier models across chat assistants, coding tools, and extraction pipelines. Choosing between a cascade and a direct router depends on the escalation rate and latency budget: when most queries escalate, skipping the small model avoids wasted compute and cuts time to first token.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why can a direct prompt router spend less than a cascade at the same escalation rate?",
      "options": [
        "It does not pay the small model cost c_s on queries escalated to the large model",
        "It makes the large model weights smaller",
        "It always returns an empty string on hard queries",
        "It removes the need for a threshold tau"
      ],
      "answer": 0,
      "explain": "A cascade always pays c_s before deciding to escalate, adding r(tau) * c_s in wasted spend. A direct router pays only a tiny classification cost c_r and sends escalated prompts straight to the large model."
    },
    {
      "q": "In the worked example at tau = 0.70, what happened when the small model's confidence shifted upward by +0.18?",
      "options": [
        "Accuracy jumped above the always-large baseline",
        "Cost rose to 10.00 because every query escalated",
        "Escalation dropped from 57.0% to 45.7% and accuracy fell from 0.774 to 0.750",
        "Nothing changed because tau stayed at 0.70"
      ],
      "answer": 2,
      "explain": "Overconfidence caused the cascade to retain more hard queries on the small model. It looked cheaper (5.57 vs 6.70), yet widened the accuracy gap against the large model from 3.9 pp to 6.3 pp."
    },
    {
      "q": "Why should routing papers report full cost-accuracy curves plus a random-routing baseline?",
      "options": [
        "To prove the small model has zero parameters",
        "To separate genuine difficulty discrimination from simply shifting the escalation rate",
        "Because random routing always achieves 100% accuracy",
        "To hide latency overhead from the cascade"
      ],
      "answer": 1,
      "explain": "Even a random router trades cost for accuracy as you vary its escalation rate. Plotting the full curve against random routing shows whether the scorer truly identifies easy versus hard queries."
    },
    {
      "q": "Which scenario most clearly favors a sequential cascade over a direct prompt router?",
      "options": [
        "When 90% of queries need the large model anyway",
        "When latency strictly forbids running two models back to back",
        "When the router overhead c_r exceeds c_s",
        "When the escalation rate is low and inspecting the small model's generated answer gives a much sharper confidence signal"
      ],
      "answer": 3,
      "explain": "When most queries stay on the small model, the wasted double-billing on escalations is tiny, and access to the small model's actual draft output helps catch tricky failures."
    }
  ]
}
```
