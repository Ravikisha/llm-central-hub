---
title: "Agent evaluation harness walkthrough"
summary: "Score recorded agent trajectories in Python across outcome, tool order, redundancy, and step budget to catch regressions."
---

Comparing two agent versions by reading a few chat transcripts hides problems fast. A new prompt may solve one extra task while silently doubling tool calls, repeating failed arguments, and blowing past step budgets. An evaluation harness runs the same rubric across recorded trajectories so you can see both what improved and what regressed.

Drag left and right in the sketch below to change the blend weight $\alpha$. It shifts importance from trajectory quality (left) to final outcome (right). Watch where the blue line (v1) and the orange line (v2) cross.

```p5
// @title How weighting flips the winning agent
// @height 310
// @caption Drag left and right to change alpha between trajectory quality (0) and outcome (1).
function sketch(p, size) {
  var alpha = 0.5;
  var o1 = 0.5, t1 = 1.0;
  var o2 = 0.75, t2 = 0.675;
  var xStar = 0.565, sStar = 0.717;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateAlpha() {
    var L = 58, R = p.width - 28;
    alpha = p.constrain((p.mouseX - L) / (R - L), 0, 1);
  }
  p.mousePressed = updateAlpha;
  p.mouseDragged = updateAlpha;
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 58, R = p.width - 28, T = 44, B = p.height - 46;
    function X(a) { return L + a * (R - L); }
    function Y(s) { return B - ((s - 0.4) / 0.65) * (B - T); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0.5; g <= 1.01; g += 0.1) {
      p.line(L, Y(g), R, Y(g));
    }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0.5; g <= 1.01; g += 0.1) {
      p.text(g.toFixed(1), L - 8, Y(g));
    }
    p.textAlign(p.CENTER, p.TOP);
    for (var a = 0; a <= 1.01; a += 0.25) {
      p.text(a.toFixed(2), X(a), B + 6);
    }
    p.text("outcome weight alpha", (L + R) / 2, B + 25);
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.line(X(0), Y(t1), X(1), Y(o1));
    p.stroke(255, 79, 31);
    p.line(X(0), Y(t2), X(1), Y(o2));
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1.5);
    p.line(X(alpha), T, X(alpha), B);
    var s1 = alpha * o1 + (1 - alpha) * t1;
    var s2 = alpha * o2 + (1 - alpha) * t2;
    p.noStroke();
    p.fill(14, 140, 122);
    p.circle(X(xStar), Y(sStar), 9);
    p.fill(36, 70, 216);
    p.circle(X(alpha), Y(s1), 10);
    p.fill(255, 79, 31);
    p.circle(X(alpha), Y(s2), 10);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    var win = s1 > s2 ? "v1 leads" : (s2 > s1 ? "v2 leads" : "tie");
    p.text("alpha = " + alpha.toFixed(2) + "   v1 = " + s1.toFixed(3) + "   v2 = " + s2.toFixed(3) + "   (" + win + ")", L, 12);
    p.fill(14, 140, 122);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("crossover 0.565", X(xStar) + 6, Y(sStar) - 6);
  };
}
```

## Separating checks in a harness

A recorded **trajectory** is the log of one run: the task ID, the final answer, and every tool call made along the way, including whether the call arguments were valid. Scoring offline trajectories keeps evaluations fast and repeatable because you can re-grade past runs whenever you refine a metric.

The harness evaluates four separate checks, each scaled from $0$ to $1$:

- **Outcome ($o$):** $1$ if the final answer matches the expected substring, else $0$.
- **Tool recall ($t$):** the fraction of required tools called at least once with valid arguments.
- **Efficiency ($e$):** starts at $1$ and subtracts $0.25$ for every duplicate `(tool, key)` call, clamped at $0$.
- **Budget compliance ($b$):** $1$ if the total step count stays at or below `max_steps`, else $0$.

Notice why keeping these four columns separate matters. A single pass-or-fail number cannot tell you whether a version missed the right answer, passed bad arguments, looped on the same call, or exceeded its step limit.

## The scoring formula

Combine the three path checks into a trajectory score $\tau$, then blend it with outcome accuracy $o$:

$$
\tau = 0.5t + 0.3e + 0.2b
$$

$$
S(\alpha) = \alpha o + (1 - \alpha)\tau
$$

Here $t$ is tool recall, $e$ is efficiency, $b$ is budget compliance, $o$ is outcome match, and $\alpha \in [0, 1]$ sets how much weight goes to outcome versus trajectory quality. When two agent versions have mean scores $(o_1, \tau_1)$ and $(o_2, \tau_2)$ with $o_2 > o_1$ and $\tau_1 > \tau_2$, the two lines cross at:

$$
\alpha^* = \frac{\tau_1 - \tau_2}{(o_2 - o_1) + (\tau_1 - \tau_2)}
$$

Here $\alpha^*$ is the exact weight where both versions tie. Below $\alpha^*$, the cleaner trajectory wins; above it, the higher outcome rate wins.

## The worked example

The four tasks and recorded trajectories for `v1` and `v2` are illustrative. Each task requires two tools and allows at most `max_steps = 3`.

| Version | Mean outcome ($o$) | Mean tool recall ($t$) | Mean efficiency ($e$) | Mean budget ($b$) | Mean trajectory ($\tau$) |
|---|---:|---:|---:|---:|---:|
| v1 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 |
| v2 | 0.750 | 0.875 | 0.625 | 0.250 | 0.675 |

Look at what happened in `v2`. It solved task K2, lifting outcome accuracy from $0.500$ to $0.750$. At the same time, it repeated calls and ran 4 steps on K1, K2, and K4. On K4, its call to `open_ticket` had invalid arguments, so tool recall fell to $0.50$ on K4 and $0.875$ overall. Efficiency fell to $0.625$, and budget compliance dropped from $1.000$ to $0.250$.

Plug the means into the blend formula:

- At $\alpha = 0.0$ (trajectory only): `v1` scores $1.000$, `v2` scores $0.675$ (`v1` wins).
- At $\alpha = 0.5$ (equal weight): `v1` scores $0.750$, `v2` scores $0.713$ (`v1` wins).
- At $\alpha = 0.7$ (outcome-heavy): `v1` scores $0.650$, `v2` scores $0.727$ (`v2` wins).
- Crossover: $\alpha^* = (1.000 - 0.675) / ((0.750 - 0.500) + (1.000 - 0.675)) = 0.325 / 0.575 = 0.565$, where both versions score $0.717$.

A team that checks only outcome accuracy would ship `v2` without seeing that three of four runs breached the step budget. Printing the component table alongside $S(\alpha)$ makes the tradeoff obvious before release.

## Code

This pure-Python script grades all four tasks for both versions, prints per-task and mean metrics, sweeps $\alpha$, and computes the exact crossover point.

```python
# Illustrative agent evaluation harness scoring recorded trajectories
TASKS = [
    {"id": "K1", "expected": "48h", "required_tools": ["search_docs", "get_policy"], "max_steps": 3},
    {"id": "K2", "expected": "refunded", "required_tools": ["lookup_order", "issue_refund"], "max_steps": 3},
    {"id": "K3", "expected": "enabled", "required_tools": ["get_account", "toggle_mfa"], "max_steps": 3},
    {"id": "K4", "expected": "escalated", "required_tools": ["lookup_order", "open_ticket"], "max_steps": 3},
]

# Recorded trajectories for two illustrative agent versions
RUNS = {
    "v1": {
        "K1": {
            "answer": "Window is 48h",
            "steps": [("search_docs", "returns", True), ("get_policy", "p1", True)],
        },
        "K2": {
            "answer": "Pending review",
            "steps": [("lookup_order", "o2", True), ("issue_refund", "o2", True)],
        },
        "K3": {
            "answer": "MFA is enabled",
            "steps": [("get_account", "a3", True), ("toggle_mfa", "a3", True)],
        },
        "K4": {
            "answer": "Sent summary",
            "steps": [("lookup_order", "o4", True), ("open_ticket", "o4", True)],
        },
    },
    "v2": {
        "K1": {
            "answer": "Window is 48h",
            "steps": [
                ("search_docs", "returns", True),
                ("search_docs", "returns", True),
                ("get_policy", "p1", True),
                ("get_policy", "p1", True),
            ],
        },
        "K2": {
            "answer": "Order refunded",
            "steps": [
                ("lookup_order", "o2", True),
                ("lookup_order", "o2", True),
                ("issue_refund", "o2", False),
                ("issue_refund", "o2", True),
            ],
        },
        "K3": {
            "answer": "MFA is enabled",
            "steps": [("get_account", "a3", True), ("toggle_mfa", "a3", True)],
        },
        "K4": {
            "answer": "Sent summary",
            "steps": [
                ("lookup_order", "o4", True),
                ("lookup_order", "o4", True),
                ("open_ticket", "o4", False),
                ("lookup_order", "o4", True),
            ],
        },
    },
}

def score_trajectory(task, run):
    outcome = 1.0 if task["expected"] in run["answer"].lower() else 0.0
    valid_tools = {tool for tool, _, ok in run["steps"] if ok}
    req = set(task["required_tools"])
    tool_recall = len(req & valid_tools) / len(req)
    seen = set()
    dupes = 0
    for tool, key, _ in run["steps"]:
        if (tool, key) in seen:
            dupes += 1
        seen.add((tool, key))
    efficiency = max(0.0, 1.0 - 0.25 * dupes)
    budget = 1.0 if len(run["steps"]) <= task["max_steps"] else 0.0
    traj = 0.5 * tool_recall + 0.3 * efficiency + 0.2 * budget
    return {
        "outcome": outcome,
        "tool_recall": tool_recall,
        "efficiency": efficiency,
        "budget": budget,
        "dupes": dupes,
        "steps": len(run["steps"]),
        "traj": traj,
    }

def evaluate_version(version):
    rows = [score_trajectory(t, RUNS[version][t["id"]]) for t in TASKS]
    keys = ["outcome", "tool_recall", "efficiency", "budget", "traj"]
    means = {k: sum(r[k] for r in rows) / len(rows) for k in keys}
    return rows, means

results = {}
for v in ("v1", "v2"):
    rows, means = evaluate_version(v)
    results[v] = means
    print(f"=== {v} ===")
    for t, r in zip(TASKS, rows):
        print(
            f"  {t['id']}: o={r['outcome']:.2f} t={r['tool_recall']:.2f} "
            f"e={r['efficiency']:.2f} b={r['budget']:.2f} "
            f"steps={r['steps']} dupes={r['dupes']} traj={r['traj']:.3f}"
        )
    print(
        f"  mean: o={means['outcome']:.3f} t={means['tool_recall']:.3f} "
        f"e={means['efficiency']:.3f} b={means['budget']:.3f} traj={means['traj']:.3f}"
    )

# Blend S(alpha) = alpha * outcome + (1 - alpha) * traj
for alpha in (0.0, 0.3, 0.5, 0.7, 1.0):
    s1 = alpha * results["v1"]["outcome"] + (1 - alpha) * results["v1"]["traj"]
    s2 = alpha * results["v2"]["outcome"] + (1 - alpha) * results["v2"]["traj"]
    winner = "v1" if s1 > s2 else ("v2" if s2 > s1 else "tie")
    print(f"alpha={alpha:.1f}: v1={s1:.3f} v2={s2:.3f} winner={winner}")

# Exact crossover where v1 == v2
do = results["v2"]["outcome"] - results["v1"]["outcome"]
dt = results["v1"]["traj"] - results["v2"]["traj"]
alpha_star = dt / (do + dt)
s_star = alpha_star * results["v1"]["outcome"] + (1 - alpha_star) * results["v1"]["traj"]
print(f"crossover alpha*: {round(alpha_star, 3)} (both score {round(s_star, 3)})")
```

In a live test suite, you would run each task multiple times and put confidence intervals around each mean, because real model sampling varies from run to run.

## Where this shows up in LLMs

Teams shipping coding assistants, support bots, and research agents use trajectory-level evaluation harnesses inside continuous integration before changing prompts, tool schemas, or base models. Checking tool recall, duplicate calls, and step budgets alongside answer accuracy catches silent cost spikes and broken argument formatting early.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why does v2 score 0.50 on tool recall for task K4 even though it calls open_ticket?",
      "options": [
        "Its call to open_ticket has invalid arguments, so only lookup_order counts as valid",
        "K4 requires four different tools",
        "open_ticket is banned on K4",
        "The harness ignores the final step of every run"
      ],
      "answer": 0,
      "explain": "Tool recall only counts required tools that were called with valid arguments. On K4, open_ticket fails argument validation, leaving 1 of 2 required tools valid (0.50)."
    },
    {
      "q": "Using the worked example means, which version wins at alpha = 0.5 and which wins at alpha = 0.7?",
      "options": [
        "v2 wins at both weights",
        "v1 wins at 0.5 (0.750 vs 0.713), and v2 wins at 0.7 (0.727 vs 0.650)",
        "v1 wins at both weights",
        "v2 wins at 0.5, and v1 wins at 0.7"
      ],
      "answer": 1,
      "explain": "Because the crossover is at alpha = 0.565, v1 leads below it and v2 leads above it. At 0.5, v1 is 0.750 against 0.713; at 0.7, v2 pulls ahead at 0.727 against 0.650."
    },
    {
      "q": "Why should an evaluation harness report separate columns for outcome, tool recall, efficiency, and budget instead of only a single composite score?",
      "options": [
        "Composite scores cannot be computed in Python",
        "Separate columns make every agent pass all tests",
        "The individual columns show which failure mode changed, such as extra retries or bad arguments",
        "Weighted averages always equal 1.0"
      ],
      "answer": 2,
      "explain": "A single blended number can improve even while budget compliance collapses. Component scores reveal whether a change fixed reasoning, broke schemas, or started looping."
    },
    {
      "q": "On task K2, v2 runs 4 steps with 2 duplicate (tool, key) calls. What is its efficiency score?",
      "options": ["1.00", "0.75", "0.00", "0.50"],
      "answer": 3,
      "explain": "Efficiency starts at 1.0 and subtracts 0.25 per duplicate (tool, key) pair. With 2 duplicates (repeated lookup_order and repeated issue_refund on o2), 1.0 - 0.5 = 0.50."
    }
  ]
}
```
