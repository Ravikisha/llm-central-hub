---
title: "Request scheduling policies"
summary: "How an inference server orders waiting requests shapes tail latency, head-of-line blocking, and fairness across short and long prompts."
---

Batching keeps a GPU busy, yet requests still wait in a queue whenever traffic exceeds the server's active capacity. The order in which the scheduler admits waiting requests decides whether a quick one-line answer finishes promptly or gets trapped behind a massive generation job.

Drag across the canvas below to change the length of request A, the slow job at the front of the queue. Watch the orange bar (first-come, first-served) climb while the blue bar (shortest job first) stays low. That gap is **head-of-line blocking**.

```p5
// @title Head-of-line blocking in FCFS vs SJF
// @height 340
// @caption Drag left and right to change request A from 20 to 160 decode steps.
function sketch(p, size) {
  var lenA = 80;
  var left = 52;
  var others = [10, 10, 20];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateLen() {
    var f = p.constrain((p.mouseX - left) / (p.width - 2 * left), 0, 1);
    lenA = Math.round(20 + f * 140);
  }
  p.mousePressed = updateLen;
  p.mouseDragged = updateLen;
  function meanWait(order) {
    var t = 0;
    var sum = 0;
    for (var i = 0; i < order.length; i++) {
      sum += t;
      t += order[i];
    }
    return sum / order.length;
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var barW = p.width - 2 * left;
    var fcfsOrder = [lenA, others[0], others[1], others[2]];
    var sjfOrder = [others[0], others[1], others[2], lenA];
    var wFcfs = meanWait(fcfsOrder);
    var wSjf = meanWait(sjfOrder);
    var maxScale = 140;

    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.text("Request A length: " + lenA + " steps (others: 10, 10, 20)", left, 32);

    p.text("FCFS mean wait: " + wFcfs.toFixed(1) + " steps", left, 86);
    p.fill(20, 24, 31, 30);
    p.rect(left, 98, barW, 28);
    p.fill(255, 79, 31);
    p.rect(left, 98, barW * Math.min(wFcfs / maxScale, 1), 28);

    p.fill(20, 24, 31);
    p.text("SJF mean wait: " + wSjf.toFixed(1) + " steps", left, 166);
    p.fill(20, 24, 31, 30);
    p.rect(left, 178, barW, 28);
    p.fill(36, 70, 216);
    p.rect(left, 178, barW * Math.min(wSjf / maxScale, 1), 28);

    var saved = ((wFcfs - wSjf) / wFcfs) * 100;
    p.fill(14, 140, 122);
    p.text("Mean wait cut by " + saved.toFixed(1) + "% using SJF", left, 242);

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(4);
    p.line(left, p.height - 42, left + barW, p.height - 42);
    var knobX = left + ((lenA - 20) / 140) * barW;
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(knobX, p.height - 42, 14);
    p.fill(110, 118, 129);
    p.text("Drag to resize request A", left, p.height - 16);
  };
}
```

## The core scheduling policies

A serving queue trades off three goals: low average latency, predictable tail latency, and fairness so no request waits forever. Four policies cover most practical designs.

**First-come, first-served (FCFS)** runs requests strictly in arrival order. It is simple and guarantees no request is overtaken forever, but it suffers from head-of-line blocking (the convoy effect). One long request stalls every short request behind it.

**Shortest job first (SJF)** admits the waiting request with the smallest estimated duration. When all jobs are known, SJF minimizes average waiting time. Its weakness is **starvation**: if short requests keep arriving, a long request sits at the back indefinitely.

**Priority queues** assign classes, such as interactive chat above offline batch summaries. High-priority traffic hits tight service-level objectives (SLOs), while low-priority work absorbs spare capacity. Without safeguards, strict priority also starves lower classes.

**Aging** fixes starvation in both SJF and priority queues. The longer a request waits, the higher its priority score climbs. Eventually, even the longest or lowest-tier request overtakes newly arrived short requests.

## The formulas

For a single-slot server executing non-preemptively, each request $i$ has arrival time $a_i$, start time $s_i$, and service duration $d_i$ (measured in steps). Its **waiting time** $W_i$ and **turnaround time** $T_i$ are:

$$
W_i = s_i - a_i, \qquad T_i = W_i + d_i
$$

Here $W_i$ is how long the request sat in the queue, and $T_i$ is the total time from arrival to completion. Across $n$ requests, the average waiting time is $\bar{W} = \frac{1}{n} \sum_{i=1}^n W_i$.

To blend short-job preference with starvation protection, an aging scheduler assigns a dynamic priority score $P_i(w)$ to each waiting request:

$$
P_i(w) = \frac{1}{d_i} + \alpha \cdot w
$$

Here $d_i$ is the job duration (or predicted duration), $w$ is how many steps the request has waited so far, and $\alpha > 0$ is the aging rate. Higher $P_i(w)$ runs first. At $w = 0$, the score favors short jobs because $1/d_i$ is larger for smaller $d_i$. As $w$ grows, the term $\alpha \cdot w$ lifts long waiting requests past newcomers.

## The worked example

Four requests arrive together at $t = 0$ on a single-slot server (illustrative decode steps): A needs 80 steps, B needs 10, C needs 10, and D needs 20. Total work is 120 steps regardless of order.

| Policy | Order | Waits (A, B, C, D) | Mean wait | Max wait | Mean turnaround |
|---|---|---|---|---|---|
| FCFS | A, B, C, D | 0, 80, 90, 100 | 67.5 | 100 | 97.5 |
| SJF | B, C, D, A | 40, 0, 10, 20 | 17.5 | 40 | 47.5 |

Switching from FCFS to SJF cuts mean wait from 67.5 steps to 17.5 steps (a 74.1% reduction, making FCFS 3.857 times worse on average). Even the maximum wait drops from 100 to 40 steps because only request A waits for the three quick jobs, rather than three quick jobs waiting for A. Notice that the final completion time stays 120 steps under both policies.

Now test starvation with $\alpha = 0.002$. Request A starts with $P_A(0) = 1/80 = 0.0125$, while a fresh short job of 10 steps starts with $P_{\text{short}}(0) = 1/10 = 0.100$. Request A catches up to a brand-new short job when:

$$
0.0125 + 0.002 \cdot w = 0.100 \implies w = 43.75
$$

At $w = 43$, $P_A = 0.0985$ (still behind). At $w = 44$, $P_A = 0.1005$ (ahead of any brand-new short job).

Suppose a short job $S_0$ already holds the server for $[0, 10)$, while A and $S_1$ arrive at $t = 0$, followed by a new 10-step job every 10 steps through $S_{11}$ at $t = 100$. Under pure SJF, all eleven short jobs run first, so A waits 120 steps and finishes at $t = 200$. Under aging, at $t = 50$ job $S_5$ has already waited 10 steps ($P = 0.120$), edging out A ($w = 50, P = 0.1125$). At $t = 60$, A reaches $P = 0.1325$ and beats $S_6$ ($P = 0.120$), cutting A's wait in half to 60 steps while the longest short-job wait rises to 90 steps.

## Code

This script reproduces the batch comparison, the aging crossover, and the arrival-stream simulation.

```python
def simulate(jobs, order):
    t = 0
    waits = {}
    turnarounds = {}
    for name in order:
        dur = jobs[name]
        waits[name] = t
        t += dur
        turnarounds[name] = t
    mean_wait = sum(waits.values()) / len(waits)
    mean_turn = sum(turnarounds.values()) / len(turnarounds)
    return waits, turnarounds, mean_wait, mean_turn, max(waits.values())

jobs = {"A": 80, "B": 10, "C": 10, "D": 20}
for label, order in [("FCFS", ["A", "B", "C", "D"]), ("SJF", ["B", "C", "D", "A"])]:
    w, tr, mw, mtr, mx = simulate(jobs, order)
    print(f"{label}: waits={w}, mean_wait={round(mw, 3)}, max_wait={mx}, mean_turn={round(mtr, 3)}")

_, _, mw_fcfs, _, _ = simulate(jobs, ["A", "B", "C", "D"])
_, _, mw_sjf, _, _ = simulate(jobs, ["B", "C", "D", "A"])
print("ratio FCFS/SJF:", round(mw_fcfs / mw_sjf, 3), "reduction %:", round((mw_fcfs - mw_sjf) / mw_fcfs * 100, 1))

alpha = 0.002
p_a0, p_s0 = 1.0 / 80, 1.0 / 10
print("crossover wait:", round((p_s0 - p_a0) / alpha, 3))
for w in (43, 44):
    print(f"  w={w}: P_A={round(p_a0 + alpha * w, 4)} vs P_short(0)={round(p_s0, 4)}")

def run_stream(use_aging, alpha=0.002):
    pending = [{"name": "S0", "dur": 10, "arr": 0}, {"name": "A", "dur": 80, "arr": 0}]
    for k in range(1, 12):
        pending.append({"name": f"S{k}", "dur": 10, "arr": (k - 1) * 10})
    remaining = list(pending)
    s0 = remaining.pop(0)
    done = {"S0": (0, 0, s0["dur"])}
    t = s0["dur"]
    while remaining:
        ready = [j for j in remaining if j["arr"] <= t]
        if use_aging:
            pick = max(ready, key=lambda j: (1.0 / j["dur"] + alpha * (t - j["arr"]), -j["arr"]))
        else:
            pick = min(ready, key=lambda j: (j["dur"], j["arr"]))
        remaining.remove(pick)
        done[pick["name"]] = (t - pick["arr"], t, t + pick["dur"])
        t += pick["dur"]
    short_waits = [v[0] for k, v in done.items() if k not in ("A", "S0")]
    return done["A"], max(short_waits)

print("stream pure SJF:", run_stream(False))
print("stream aging:   ", run_stream(True))
```

## Where this shows up in LLMs

Production inference servers rarely know an output's exact length before decoding begins, because generation ends only when the model emits a stop token. To approximate SJF without exact knowledge, engines can use prompt length as a rough proxy, predict output length with a small auxiliary model, or promote requests across multi-level queues based on how many tokens they have already produced. Priority tiers separate live user queries from background jobs, while aging prevents long reasoning traces from timing out behind a steady stream of short prompts.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example with jobs A=80, B=10, C=10, D=20 arriving at t=0, what is the mean waiting time under SJF?",
      "options": ["17.5 steps", "47.5 steps", "67.5 steps", "40.0 steps"],
      "answer": 0,
      "explain": "Under SJF order (B, C, D, A), the waits are 0, 10, 20, and 40, which average to 17.5 steps. 67.5 is FCFS, 47.5 is SJF mean turnaround time, and 40.0 is the max wait."
    },
    {
      "q": "Why does pure FCFS often hurt latency under mixed prompt workloads?",
      "options": [
        "It drops long requests before they finish",
        "One long request at the front blocks short requests behind it",
        "It requires knowing output length in advance",
        "It increases total GPU compute per token"
      ],
      "answer": 1,
      "explain": "Head-of-line blocking (the convoy effect) forces every short job behind a slow one to wait for its full duration. FCFS never drops jobs and needs no length estimate."
    },
    {
      "q": "What problem does adding the aging term alpha * w to the priority score solve?",
      "options": [
        "It removes the need for a KV cache",
        "It reduces the memory footprint of the model weights",
        "It prevents long or low-priority requests from starving",
        "It guarantees the smallest possible total completion time"
      ],
      "answer": 2,
      "explain": "As a waiting request accumulates wait time w, its priority climbs until it overtakes newly arrived short jobs. Total completion time for a fixed non-preemptive batch is unchanged."
    },
    {
      "q": "With alpha = 0.002 in the worked example, when does request A (length 80) beat a brand-new 10-step request arriving at wait time w?",
      "options": [
        "At w = 10 steps",
        "At w = 25 steps",
        "At w = 40 steps",
        "At w = 44 steps"
      ],
      "answer": 3,
      "explain": "Setting 1/80 + 0.002 * w = 1/10 gives w = 43.75. At w = 43 A still trails (0.0985 vs 0.100), and at w = 44 A overtakes (0.1005 vs 0.100)."
    }
  ]
}
```
