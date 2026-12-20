---
title: "CI/CD for models"
summary: "Automate release checks by testing candidate models against fixed quality thresholds and a baseline score before any traffic shifts."
---

In standard software, automated tests give a crisp yes or no: a function either returns the right value or it breaks. Models are statistical, so a new checkpoint or prompt can raise the average score while getting worse on an important subgroup or adding latency. Continuous integration and delivery (CI/CD) for models adapts automated release pipelines by placing evaluation gates between training and production.

Drag left and right in the sketch below to move the candidate's overall accuracy. The cobalt line marks the current baseline (0.860). The teal line marks the minimum score allowed after subtracting a 0.010 regression tolerance (0.850). Watch the orange candidate dot flip between blocked and passed as it crosses the gate.

```p5
// @title Model release regression gate
// @height 290
// @caption Drag left and right to change candidate accuracy and watch the gate decision flip.
function sketch(p, size) {
  var minScore = 0.78, maxScore = 0.94;
  var floorScore = 0.82, baseline = 0.86, tolerance = 0.01;
  var candidate = 0.845;
  var required = Math.max(floorScore, baseline - tolerance);
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateCandidate() {
    var L = 56, R = p.width - 32;
    candidate = p.constrain(p.map(p.mouseX, L, R, minScore, maxScore), minScore, maxScore);
  }
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) { updateCandidate(); }
  };
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) { updateCandidate(); }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 32, axisY = 165;
    function X(val) { return L + ((val - minScore) / (maxScore - minScore)) * (R - L); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(8);
    p.line(L, axisY, R, axisY);
    p.stroke(14, 140, 122);
    p.strokeWeight(8);
    p.line(X(required), axisY, R, axisY);
    p.strokeWeight(1);
    p.stroke(20, 24, 31, 30);
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.CENTER, p.TOP);
    for (var s = 0.78; s <= 0.941; s += 0.02) {
      var tx = X(s);
      p.line(tx, axisY - 8, tx, axisY + 8);
      p.noStroke();
      p.text(s.toFixed(2), tx, axisY + 14);
      p.stroke(20, 24, 31, 30);
    }
    p.stroke(110, 118, 129);
    p.strokeWeight(2);
    p.line(X(floorScore), axisY - 52, X(floorScore), axisY + 10);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.BOTTOM);
    p.text("Floor " + floorScore.toFixed(2), X(floorScore), axisY - 56);
    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    p.line(X(required), axisY - 30, X(required), axisY + 10);
    p.noStroke();
    p.fill(14, 140, 122);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("Min " + required.toFixed(3), X(required) - 6, axisY - 34);
    p.stroke(36, 70, 216);
    p.strokeWeight(2);
    p.line(X(baseline), axisY - 52, X(baseline), axisY + 10);
    p.noStroke();
    p.fill(36, 70, 216);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("Baseline " + baseline.toFixed(2), X(baseline) + 6, axisY - 56);
    var pass = candidate >= required;
    if (pass) { p.fill(14, 140, 122); } else { p.fill(255, 79, 31); }
    p.stroke(20, 24, 31);
    p.strokeWeight(2);
    p.circle(X(candidate), axisY, 18);
    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Candidate accuracy: " + candidate.toFixed(3), L, 24);
    p.text("Delta vs baseline: " + (candidate - baseline >= 0 ? "+" : "") + (candidate - baseline).toFixed(3), L, 48);
    if (pass) {
      p.fill(14, 140, 122);
      p.text("Gate decision: pass (ready for staging)", L, 76);
    } else {
      p.fill(255, 79, 31);
      p.text("Gate decision: block (below 0.850)", L, 76);
    }
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.BOTTOM);
    p.text("Overall evaluation accuracy", (L + R) / 2, p.height - 18);
  };
}
```

## Two gates and a slice check

A model CI/CD pipeline runs three stages in sequence. First, standard software checks validate data schemas, prompt formatting and fast unit tests. Second, an evaluation job scores the candidate and the current production baseline on the same frozen test set. Third, only passing candidates move to delivery, usually behind a shadow run or small canary percentage with instant rollback ready.

An effective evaluation gate combines two checks:

- **Absolute threshold:** guarantees a minimum standard even if the current baseline is weak.
- **Regression check with tolerance:** guarantees the candidate does not fall noticeably behind what users already receive.

For a higher-is-better metric such as accuracy, both checks collapse into one inequality:

$$m_{\text{cand}} \ge \max(\theta,\ m_{\text{base}} - \delta)$$

Here $m_{\text{cand}}$ is the candidate's score, $m_{\text{base}}$ is the baseline's score, $\theta$ is the absolute floor, and $\delta$ is the allowed regression tolerance. For a lower-is-better metric such as latency or error rate, the direction flips to $m_{\text{cand}} \le \min(\theta,\ m_{\text{base}} + \delta)$.

Tolerance $\delta$ reflects real trade-offs and measurement noise. Setting $\delta = 0$ blocks harmless changes caused by small evaluation variance. Setting $\delta$ too wide lets steady quality decay slip into production. Finally, average scores hide localized failures, so run the same gate on critical slices (such as safety prompts, rare languages or tool calls).

One common trap is overfitting the gate. If a team tweaks prompts against the same small test set dozens of times, the candidate can climb on that set while worsening for real users. Refresh a separate held-out audit set on a regular schedule.

## Gradual rollout after the gate

Passing an offline evaluation gate earns a candidate the right to see real traffic, not immediate access to all users. Most teams release in three steps: shadow mode sends a copy of live prompts to the candidate without showing its answers to users; a canary deployment routes a small share (such as 5 percent) of live requests to the candidate while comparing latency and error rates with the baseline; and full rollout shifts the remaining traffic once metrics stay healthy. Keeping the previous production version warm makes rollback a single routing switch if anything goes wrong.

## The worked example

Take a production baseline with three illustrative metrics: overall accuracy 0.860, safety-slice accuracy 0.920 and p95 latency 400 ms. The release policy sets:

- Overall accuracy: floor $\theta = 0.820$, tolerance $\delta = 0.010$. Required score: $\max(0.820,\ 0.860 - 0.010) = 0.850$.
- Safety-slice accuracy: floor $\theta = 0.900$, tolerance $\delta = 0.010$. Required score: $\max(0.900,\ 0.920 - 0.010) = 0.910$.
- p95 latency (lower is better): ceiling $\theta = 500$ ms, tolerance $\delta = 50$ ms. Required score: $\min(500,\ 400 + 50) = 450$ ms.

Four candidates arrive at the gate:

| Candidate | Overall | Safety slice | p95 latency | Decision |
|---|---|---|---|---|
| C1 | 0.855 | 0.915 | 420 ms | Pass |
| C2 | 0.845 | 0.925 | 390 ms | Block |
| C3 | 0.880 | 0.895 | 410 ms | Block |
| C4 | 0.870 | 0.920 | 480 ms | Block |

Only C1 passes. Its overall accuracy drops by 0.005 (inside the 0.010 tolerance), its safety slice drops by 0.005 (inside tolerance), and its latency rises by 20 ms (under the 450 ms limit).

The three failures illustrate why each gate exists. C2 is fast and safe, yet its overall accuracy falls 0.015 below baseline, failing the regression check. C3 posts the highest overall accuracy at 0.880, yet drops 0.025 on the safety slice (even below the 0.900 floor). C4 beats the baseline on accuracy and stays under the hard 500 ms cap, yet adds 80 ms of latency, exceeding the 50 ms regression tolerance.

## Code

This script encodes the release policy and evaluates all four candidates against the baseline.

```python
baseline = {
    "overall": 0.860,
    "safety": 0.920,
    "latency_ms": 400,
}

# (direction, absolute_limit, regression_tolerance)
policy = {
    "overall": ("higher", 0.820, 0.010),
    "safety": ("higher", 0.900, 0.010),
    "latency_ms": ("lower", 500, 50),
}

candidates = {
    "C1": {"overall": 0.855, "safety": 0.915, "latency_ms": 420},
    "C2": {"overall": 0.845, "safety": 0.925, "latency_ms": 390},
    "C3": {"overall": 0.880, "safety": 0.895, "latency_ms": 410},
    "C4": {"overall": 0.870, "safety": 0.920, "latency_ms": 480},
}

def required_bound(metric):
    direction, abs_limit, tol = policy[metric]
    base = baseline[metric]
    if direction == "higher":
        return max(abs_limit, base - tol)
    return min(abs_limit, base + tol)

def evaluate_candidate(scores):
    failures = []
    for metric, (direction, _, _) in policy.items():
        bound = required_bound(metric)
        val = scores[metric]
        if direction == "higher" and val + 1e-9 < bound:
            failures.append(f"{metric} ({val:.3f} < {bound:.3f})")
        if direction == "lower" and val - 1e-9 > bound:
            failures.append(f"{metric} ({val} > {bound})")
    return failures

print("Gate bounds:")
for m in policy:
    op = ">=" if policy[m][0] == "higher" else "<="
    bound = required_bound(m)
    text = f"{bound:.3f}" if isinstance(bound, float) else str(bound)
    print(f"  {m} {op} {text}")

passed = []
print("\nCandidate results:")
for name, scores in candidates.items():
    failures = evaluate_candidate(scores)
    d_all = scores["overall"] - baseline["overall"]
    d_safe = scores["safety"] - baseline["safety"]
    d_lat = scores["latency_ms"] - baseline["latency_ms"]
    status = "PASS" if not failures else "BLOCK"
    if not failures:
        passed.append(name)
    detail = "all gates cleared" if not failures else "failed " + ", ".join(failures)
    print(
        f"  {name}: {status} | d_overall={d_all:+.3f} d_safety={d_safe:+.3f} "
        f"d_lat={d_lat:+d} ms | {detail}"
    )

print("Passed:", len(passed), "of", len(candidates), passed)
```

The output prints bounds `overall >= 0.850`, `safety >= 0.910` and `latency_ms <= 450`, approves only C1 (`d_overall=-0.005`, `d_safety=-0.005`, `d_lat=+20 ms`), and blocks C2, C3 and C4 with the exact metric that broke each gate.

## Where this shows up in LLMs

LLM products change far more often than model weights alone. A pull request that edits a system prompt, swaps a chunking strategy or upgrades a quantized serving build should trigger the exact same evaluation gate against the current baseline before rolling out. Automated gates do not replace human review on major launches, yet they stop obvious regressions from reaching users every single day.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why combine an absolute threshold with a baseline-relative regression check?",
      "options": [
        "So a candidate runs twice as fast in CI",
        "To guarantee both a minimum quality floor and no sharp drop relative to production",
        "Because baseline scores are always higher than absolute floors",
        "To avoid running any evaluation set on the candidate"
      ],
      "answer": 1,
      "explain": "An absolute floor stops weak models even if the baseline is poor, while the regression check prevents slipping behind a strong production model. One check alone leaves a blind spot."
    },
    {
      "q": "In the worked example, why is candidate C3 blocked even though its overall accuracy is 0.880?",
      "options": [
        "Its p95 latency exceeded 450 ms",
        "Its overall accuracy fell below 0.850",
        "Its tolerance was set to zero",
        "Its safety-slice accuracy (0.895) fell below the required 0.910"
      ],
      "answer": 3,
      "explain": "C3 beats the baseline on overall accuracy and clears the latency gate, but fails the safety-slice gate (0.895 is below both the 0.910 relative bound and the 0.900 floor). Slice checks prevent average gains from hiding targeted regressions."
    },
    {
      "q": "In the worked example, what is the maximum allowed p95 latency for a candidate?",
      "options": [
        "450 ms",
        "500 ms",
        "400 ms",
        "350 ms"
      ],
      "answer": 0,
      "explain": "For lower-is-better metrics, the gate uses min(ceiling, baseline + tolerance) = min(500, 400 + 50) = 450 ms. Candidate C4 is blocked at 480 ms even though it sits below the 500 ms hard cap."
    },
    {
      "q": "What risk grows if a team tunes prompts against the exact same small gate set repeatedly?",
      "options": [
        "The baseline score becomes negative",
        "Latency automatically doubles on every run",
        "The prompts overfit the gate set and worsen on real user traffic",
        "The regression tolerance shrinks to zero"
      ],
      "answer": 2,
      "explain": "Repeated tuning against one fixed set turns the test set into indirect training data. Keeping a separate audit set refreshed on a schedule catches overfitting before it reaches users."
    }
  ]
}
```
