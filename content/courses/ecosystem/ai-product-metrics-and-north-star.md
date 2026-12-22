---
title: "AI product metrics and north star"
summary: "Separate vanity metrics from real value by pairing a verified North Star outcome with input drivers and cost or quality guardrails."
---

An AI assistant can look wildly popular on a dashboard while quietly wasting user time. Message counts, generated tokens, and click rates often rise when outputs are vague, overly confident, or require repeated retries. Choosing a **North Star metric** tied to verified outcomes, backed by explicit guardrails, keeps teams optimizing for real user value instead of activity.

Drag left and right in the sketch below to raise the prompt's aggressiveness from cautious to overconfident (illustrative curve). Watch the grey raw-send metric keep climbing while the cobalt North Star (verified completions) peaks and drops, and the orange revert rate surges.

```p5
// @title Vanity metric vs North Star under aggressiveness
// @height 340
// @caption Drag left and right to change aggressiveness and watch reverts erase raw gains.
function sketch(p, size) {
  var agg = 0.35;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    agg = p.constrain(p.map(p.mouseX, 60, p.width - 28, 0.0, 1.0), 0.0, 1.0);
  };
  function rawSend(x) { return 0.45 + 0.40 * x; }
  function revertRate(x) { return 0.05 + 0.55 * x * x; }
  function verified(x) { return rawSend(x) * (1.0 - revertRate(x)); }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 28, T = 36, B = p.height - 52;
    function X(v) { return L + v * (R - L); }
    function Y(v) { return B - v * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 10; g += 2) {
      p.line(L, Y(g / 10), R, Y(g / 10));
    }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 10; g += 2) {
      p.text((g * 10) + "%", L - 8, Y(g / 10));
    }
    p.textAlign(p.CENTER, p.TOP);
    p.text("cautious", X(0.08), B + 8);
    p.text("balanced", X(0.5), B + 8);
    p.text("aggressive", X(0.92), B + 8);
    p.text("Prompt / UX aggressiveness (illustrative)", (L + R) / 2, B + 28);

    // Draw three curves
    var curves = [
      { fn: rawSend, col: [110, 118, 129], w: 2 },
      { fn: revertRate, col: [255, 79, 31], w: 2.5 },
      { fn: verified, col: [36, 70, 216], w: 3 }
    ];
    for (var c = 0; c < curves.length; c++) {
      p.stroke(curves[c].col[0], curves[c].col[1], curves[c].col[2]);
      p.strokeWeight(curves[c].w);
      var px = X(0), py = Y(curves[c].fn(0));
      for (var s = 0.02; s <= 1.001; s += 0.02) {
        var nx = X(s), ny = Y(curves[c].fn(s));
        p.line(px, py, nx, ny);
        px = nx;
        py = ny;
      }
    }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(X(agg), T, X(agg), B);

    var rV = rawSend(agg), revV = revertRate(agg), verV = verified(agg);
    p.noStroke();
    p.fill(110, 118, 129);
    p.circle(X(agg), Y(rV), 9);
    p.fill(255, 79, 31);
    p.circle(X(agg), Y(revV), 9);
    p.fill(36, 70, 216);
    p.circle(X(agg), Y(verV), 10);

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Raw send: " + Math.round(rV * 100) + "%", L + 8, 12);
    p.fill(36, 70, 216);
    p.text("Verified: " + Math.round(verV * 100) + "%", L + 145, 12);
    p.fill(255, 79, 31);
    p.text("Revert: " + Math.round(revV * 100) + "%", L + 275, 12);
  };
}
```

## The idea

A useful AI measurement system organizes metrics into three layers rather than one long dashboard.

The **North Star metric** captures the core value the product delivers in one repeatable count, such as weekly verified task completions. It must filter out failed or undone work; otherwise, retries and quick clicks inflate it.

**Input metrics** break the North Star into levers teams can act on: how many active users return, how many tasks each user attempts, and what share finishes without rework or rollback. Splitting the top number shows *why* a release moved it.

**Guardrail metrics** protect business and safety boundaries that must not degrade while chasing growth. For LLM features, common guardrails are cost per verified task, p95 latency, policy violations, and escalation rate to human reviewers.

By contrast, **vanity metrics** such as total prompts sent, raw token volume, or one-click acceptance rate look impressive without proving the task succeeded. Under Goodhart's law, once a team targets a vanity metric, prompts drift toward confident wording and longer outputs that trigger more clicks while pushing silent rework higher.

A reliable North Star also depends on **how you define verification** and the **time window** around it. Counting a draft as verified one second after the send button misses edits made an hour later, whereas waiting a month slows down product experiments. Most teams pick a practical window, such as 24 or 72 hours, and count a task as verified only if the user neither undoes the action, files a correction, nor restarts the same query. That window trades a little measurement delay for much higher signal quality.

Finally, separate **leading indicators** from **lagging outcomes**. Offline evaluation scores on a curated test set run in minutes before launch, so they catch obvious regressions cheaply. They cannot tell you whether users actually trust the feature or keep coming back. Online metrics fill that gap after release, while segmenting by task type prevents a surge in easy requests from masking a drop on hard workflows.

## The formula

Decompose weekly verified task completions (the North Star, $\text{NS}$) into three input metrics:

$$
\text{NS} = U \cdot f \cdot r
$$

Here $U$ is weekly active users, $f$ is average tasks attempted per active user, and $r$ is the verified completion rate (sent outcomes that are *not* reverted or reworked, divided by total attempts).

To tie model spend to real value rather than raw calls, compute the cost-per-verified-task guardrail:

$$
C_{\text{verified}} = \frac{C_{\text{total}}}{\text{NS}} = \frac{C_{\text{attempt}}}{r}
$$

Here $C_{\text{total}}$ is total weekly inference spend and $C_{\text{attempt}}$ is mean spend per attempt. Even if a cheaper prompt lowers $C_{\text{attempt}}$, a sharper drop in $r$ makes every successful outcome more expensive.

## The worked example

Consider an illustrative AI ticket-drafting assistant across $U = 4{,}000$ weekly active agents comparing two prompt versions. Version A writes shorter, grounded replies. Version B uses a more assertive style that encourages quick sending and runs slightly cheaper per call.

| Metric | Version A | Version B | Change (B vs A) |
|---|---|---|---|
| Weekly attempts ($U \cdot f$) | 20,000 | 24,000 | +20.0% |
| Raw drafts sent | 12,000 (60.0%) | 15,600 (65.0%) | +30.0% |
| Reverted / reworked later | 1,200 (10.0%) | 5,460 (35.0%) | +355.0% |
| Verified completions ($\text{NS}$) | 10,800 | 10,140 | -6.1% |
| Verified completion rate ($r$) | 54.0% | 42.25% | -11.75 pp |
| Cost per attempt | $0.040 | $0.036 | -10.0% |
| Total weekly cost | $800.00 | $864.00 | +8.0% |
| Cost per verified task | $0.074 | $0.085 | +15.0% |
| p95 latency (guardrail) | 2.4 s | 3.8 s | +1.4 s |

If the team tracked only attempts, raw sends, and cost per attempt, Version B would look like a clear win: attempts rose $20.0\%$, raw sends jumped $30.0\%$, and cost per call dropped from $\$0.040$ to $\$0.036$. The North Star and guardrails tell the opposite story. Reverted drafts surged $355.0\%$, pushing verified completions down $6.1\%$ (from $10{,}800$ to $10{,}140$) and raising cost per verified task by $15.0\%$ (from $\$0.074$ to $\$0.085$), while p95 latency slowed to $3.8$ seconds. To tie Version A on the North Star at its higher send volume, Version B would need to keep reverts at or below $30.8\%$.

## Code

This script reproduces every row of the comparison table and computes the break-even revert rate.

```python
def evaluate(name, users, f, raw_rate, revert_rate, cost_attempt, p95_s):
    attempts = users * f
    raw_sent = attempts * raw_rate
    reverted = raw_sent * revert_rate
    verified = raw_sent - reverted
    r = verified / attempts
    total_cost = attempts * cost_attempt
    cost_verified = cost_attempt / r
    print(f"{name}: attempts={round(attempts)}, raw={round(raw_sent)}, reverted={round(reverted)}, NS={round(verified)}")
    print(f"  r={round(r * 100, 2)}%, total=${total_cost:.2f}, cost/verified=${round(cost_verified, 3):.3f}, p95={p95_s}s")
    return attempts, raw_sent, reverted, verified, r, total_cost, cost_verified

A = evaluate("A", 4000, 5.0, 0.60, 0.10, 0.040, 2.4)
B = evaluate("B", 4000, 6.0, 0.65, 0.35, 0.036, 3.8)

labels = ["attempts", "raw_sent", "reverted", "NS", "r_pp", "total_cost", "cost_verified"]
for lbl, va, vb in zip(labels, A, B):
    if lbl == "r_pp":
        print(f"delta {lbl}: {(vb - va) * 100:+.2f} pp")
    else:
        print(f"delta {lbl}: {(vb - va) / va * 100:+.1f}%")

rev_star = 1 - (A[3] / (4000 * 6.0 * 0.65))
print("break_even_revert_rate:", round(rev_star * 100, 1), "%")
```

## Where this shows up in LLMs

Conversational and coding assistants are especially prone to misleading usage metrics: long multi-turn chats often mean the model misunderstood the user, and high suggestion-acceptance rates can mask immediate deletions. Mature AI product teams pair offline evaluation scores with an online verified North Star and a cost-per-outcome guardrail before rolling out any new prompt or model checkpoint.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why can raw message count or total tokens generated be a misleading metric for an AI assistant?",
      "options": [
        "Higher counts can come from retry loops and unclear answers rather than solved tasks",
        "Token counts are always inversely proportional to revenue",
        "LLM APIs do not report token usage accurately",
        "Active users never read more than one message per session"
      ],
      "answer": 0,
      "explain": "Activity measures effort, not success. When users must rephrase prompts or ask follow-ups to fix mistakes, raw message and token counts climb even as product quality falls."
    },
    {
      "q": "In the worked example, why did cost per verified task rise under Version B even though cost per attempt fell from $0.040 to $0.036?",
      "options": [
        "Because weekly active users doubled",
        "Because p95 latency adds a cloud billing surcharge",
        "Because verified completion rate dropped from 54.0% to 42.25%, outweighing the 10% cheaper call",
        "Because Version B used zero-shot prompting"
      ],
      "answer": 2,
      "explain": "Cost per verified task equals cost per attempt divided by r. Dividing $0.036 by 0.4225 gives $0.085, which is 15.0% higher than Version A's $0.074 ($0.040 / 0.540)."
    },
    {
      "q": "Which of the following is best classified as a guardrail metric alongside a North Star of weekly verified task completions?",
      "options": [
        "Total page views on the marketing site",
        "Cost per verified task and p95 latency",
        "Number of prompt templates stored in git",
        "Font size used in the chat window"
      ],
      "answer": 1,
      "explain": "Guardrails keep unit economics, speed, and safety bounded while teams push the North Star upward. Page views and template counts do not protect production reliability or cost."
    },
    {
      "q": "At Version B's send volume (24,000 attempts, 65.0% raw send rate), what is the highest revert rate that still matches Version A's 10,800 verified completions?",
      "options": [
        "10.0%",
        "20.0%",
        "54.0%",
        "30.8%"
      ],
      "answer": 3,
      "explain": "Out of 15,600 raw sends, keeping at least 10,800 verified leaves room for 4,800 reverts. Dividing 4,800 by 15,600 gives 30.8%."
    }
  ]
}
```
