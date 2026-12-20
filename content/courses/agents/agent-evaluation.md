---
title: "Evaluating agents"
summary: "Score agent runs on success, route and cost. Put confidence intervals on success rates, and repeat each task because agent runs vary."
---

An agent does not return one answer. It makes a chain of model calls and tool calls, reads each result, and decides what to do next. Two runs of the same task can take different routes, and one of them can reach the right answer by accident. Evaluating an agent means asking three things: did it finish the job, how did it get there, and what did the route cost?

Drag left and right in the picture below to change the number of trials. The orange dot is the observed success rate, and the blue bar is the 95 percent interval around it.

```p5
// @title How the interval narrows as trials grow
// @height 260
// @caption Drag left or right to change the number of trials. The observed rate stays at 65 percent.
function sketch(p, size) {
  var n = 20;
  var pHat = 0.65;
  var z = 1.96;
  var x0 = 60;
  function wilson(trials) {
    var denom = 1 + z * z / trials;
    var centre = (pHat + z * z / (2 * trials)) / denom;
    var half = z * Math.sqrt(pHat * (1 - pHat) / trials + z * z / (4 * trials * trials)) / denom;
    return [centre - half, centre + half];
  }
  function xOf(v) { return x0 + v * (p.width - 2 * x0); }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    var t = (p.mouseX - x0) / (p.width - 2 * x0);
    t = Math.max(0, Math.min(1, t));
    n = Math.round(10 + t * 190);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var ci = wilson(n);
    var y = p.height * 0.5;
    p.stroke(20, 24, 31, 30);
    p.line(x0, y + 40, p.width - x0, y + 40);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.CENTER);
    for (var k = 0; k <= 10; k += 2) {
      var v = k / 10;
      p.text(v.toFixed(1), xOf(v), y + 58);
    }
    p.fill(36, 70, 216, 90);
    p.rect(xOf(ci[0]), y - 14, xOf(ci[1]) - xOf(ci[0]), 28, 6);
    p.fill(255, 79, 31);
    p.circle(xOf(pHat), y, 14);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT);
    p.text("Trials n = " + n + ", observed rate 65 percent", x0, y - 62);
    p.text("95 percent Wilson interval: " + ci[0].toFixed(3) + " to " + ci[1].toFixed(3), x0, y - 42);
    p.text("Width of interval: " + (ci[1] - ci[0]).toFixed(3), x0, y - 22);
  };
}
```

## Task success and trajectory quality

Task success is the yes or no answer to one question: did the agent complete the task as specified? Trajectory quality is about the path. Which tools did it call, in what order, with what arguments, and how many steps did it take? A run can succeed with a poor trajectory, for example by searching the same thing five times. A run can also fail after a good trajectory that stopped one step early. Report both. Success tells you whether the product works. The trajectory tells you why it works or fails, and where to fix it.

## Success rate and its interval

Run each task many times and count the successes. If $s$ runs succeed out of $n$ trials, the observed success rate is $\hat p = s / n$. A 95 percent interval gives the range the true rate plausibly lies in. The normal approximation is

$$\hat p \pm z \sqrt{\frac{\hat p (1 - \hat p)}{n}}$$

where $z = 1.96$ is the critical value for 95 percent confidence, and the square root term is the standard error of the rate. The Wilson score interval is a better default when $n$ is small or the rate is near 0 or 1. It never runs outside the range 0 to 1, and it does not swing as widely as the normal approximation at small sample sizes.

## The worked example

Suppose an agent that books meeting rooms runs 20 trials, and 13 succeed. The observed rate is $13 / 20 = 0.65$.

For the normal approximation, the standard error is $\sqrt{0.65 \times 0.35 / 20} = \sqrt{0.011375} = 0.1067$. Multiply by 1.96 to get 0.209. The interval is $0.65 \pm 0.209$, which runs from 0.441 to 0.859.

For Wilson, $z^2 = 3.8416$, so $z^2 / n = 0.1921$ and $z^2 / (2n) = 0.0960$. The centre is $(0.65 + 0.0960) / 1.1921 = 0.626$. The half width is $1.96 \times \sqrt{0.011375 + 3.8416 / 1600} / 1.1921 = 1.96 \times 0.11737 / 1.1921 = 0.193$. The interval is $0.626 \pm 0.193$, which runs from 0.433 to 0.819.

Both intervals say the true rate is somewhere between about 43 and 86 percent. That is a very wide range. Twenty trials cannot tell an agent at 65 percent apart from one at 80 percent. Before you claim an improvement, you need enough trials that the two intervals stop overlapping.

## Step budgets and cost per task

Every model call costs money and time, so count steps for each run. A step budget is a cap, such as 10 model or tool calls. A run that hits the cap stops, and it counts as a failure or gets flagged for review. This stops an agent from looping forever. Cost per task is the mean number of calls multiplied by the price of one call. The numbers in the code are illustrative, and the price of $0.02 per call is invented for the example.

## Tool selection and arguments

A trial can fail in two different ways. The agent may pick the wrong tool, or it may pick the right tool with wrong arguments, such as a date in the wrong format. Grade these separately. Tool accuracy is the share of trials where the first correct tool was chosen. Argument accuracy is the share of tool-correct trials where the arguments were also correct. Mixing them into one score hides which part to fix.

## Why agent runs are noisy

Agents sample from a model, call tools whose results can change, and branch on small differences in wording. One run tells you very little. Run each task several times and judge a change by the spread across trials, not by a single run. The interval is the honest statement of what your trials can show.

```python
import math

def wilson(successes, n, z=1.96):
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half

def normal(successes, n, z=1.96):
    p = successes / n
    se = math.sqrt(p * (1 - p) / n)
    return p - z * se, p + z * se

# Illustrative trials, not a real agent: (tool chosen correctly, arguments correct)
trials = [(True, True)] * 13 + [(True, False)] * 3 + [(False, False)] * 4
n = len(trials)
successes = sum(1 for tool, args in trials if tool and args)
print("success", successes, "of", n, "rate", round(successes / n, 3))

lo, hi = normal(successes, n)
print("normal 95% CI", round(lo, 3), round(hi, 3))
lo, hi = wilson(successes, n)
print("Wilson 95% CI", round(lo, 3), round(hi, 3))

tool_ok = sum(1 for tool, _ in trials if tool)
args_ok = sum(1 for tool, args in trials if tool and args)
print("tool correct", round(tool_ok / n, 3))
print("arguments correct given tool", round(args_ok / tool_ok, 4))

# Illustrative step counts per trial, and an invented price per model call
steps = [4, 7, 12, 3, 9, 6, 5, 8, 10, 4, 6, 5, 7, 9, 3, 6, 8, 4, 5, 7]
mean_steps = sum(steps) / len(steps)
over_budget = sum(1 for s in steps if s > 10)
print("mean steps", round(mean_steps, 3))
print("runs over a 10-step budget", over_budget)
print("mean cost per task", round(0.02 * mean_steps, 3))
```

Expected output: success 13 of 20, rate 0.65, normal interval 0.441 to 0.859, Wilson interval 0.433 to 0.819, tool correct 0.8, arguments correct given tool 0.8125, mean steps 6.4, one run over the 10-step budget, and mean cost per task 0.128.

## Where this shows up in LLMs

Agent builders report success over many tasks, usually with repeated trials, and they log tool calls and step counts in production traces. The interval arithmetic in this lesson applies to any pass rate in a system that uses a language model. Splitting tool choice from argument checks is a common way to find which part of an agent to fix first.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "An agent finishes a task correctly but calls the same search tool five times. Why should an evaluation still record this run as a concern?",
      "options": [
        "The final answer is wrong, so the run must fail",
        "Successful runs never need trajectory checks",
        "The trajectory shows wasted steps and cost, which the success flag alone hides",
        "Search tools cannot be called more than once"
      ],
      "answer": 2,
      "explain": "Success only says the outcome was right. The repeated searches add cost and time and may signal a fragile route. Ignoring them hides a problem that will show up later."
    },
    {
      "q": "In the worked example, 13 of 20 trials succeed. Which interval is the normal approximation?",
      "options": [
        "0.433 to 0.819",
        "0.441 to 0.859",
        "0.650 to 0.800",
        "0.300 to 0.900"
      ],
      "answer": 1,
      "explain": "The normal approximation is symmetric around 0.65 with half width 0.209, giving 0.441 to 0.859. The 0.433 to 0.819 interval is the Wilson result, which is shifted toward 0.5."
    },
    {
      "q": "An agent picks the right tool in 16 of 20 trials, and its arguments are correct in 13 of those 16. What is the argument accuracy given the tool was right?",
      "options": [
        "0.8125",
        "0.65",
        "0.8",
        "0.52"
      ],
      "answer": 0,
      "explain": "Argument accuracy divides by the 16 tool-correct trials, giving 13 divided by 16, which is 0.8125. Dividing by 20 gives 0.65, which is the overall success rate, not the argument accuracy."
    },
    {
      "q": "Why run each task several times before comparing two versions of an agent?",
      "options": [
        "Each run is fully deterministic, so repeats add nothing",
        "Repeats are only needed for cost tracking",
        "The interval shrinks to zero after one run",
        "Agent runs vary between trials, so one run can mislead about the true rate"
      ],
      "answer": 3,
      "explain": "A single run gives one sample of a noisy process. With one run the interval is very wide, and a difference between versions can come from chance. Repeated trials make the comparison fair."
    }
  ]
}
```
