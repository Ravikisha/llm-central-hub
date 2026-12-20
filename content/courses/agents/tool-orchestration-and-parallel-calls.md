---
title: "Tool orchestration and parallel calls"
summary: "Running independent tool calls concurrently cuts wait time to the longest dependency chain while keeping concurrency limits and ordering safe."
---

When an agent needs weather data, flight prices, hotel listings, and transit times, running those four lookups one after another wastes time. Each call spends most of its duration waiting on a remote server. Parallel orchestration runs independent calls at the same time while still respecting dependencies and rate limits.

Drag left and right across the schedule below to change the concurrency limit from 1 worker to 4 workers. Watch how total latency shrinks until it hits the dashed vertical line at 850 ms, which is the critical path floor set by call `A` followed by call `E`.

```p5
// @title Parallel tool schedule by worker limit
// @height 340
// @caption Drag or click across the chart to change the worker cap k from 1 to 4.
function sketch(p, size) {
  var workers = 2;
  var tasks = [
    { name: "A", dur: 600, deps: [], crit: true },
    { name: "B", dur: 500, deps: [], crit: false },
    { name: "C", dur: 300, deps: [], crit: false },
    { name: "D", dur: 400, deps: [], crit: false },
    { name: "E", dur: 250, deps: ["A", "B"], crit: true }
  ];
  function runSchedule(k) {
    var pending = [0, 1, 2, 3, 4];
    var running = [];
    var sched = {};
    var now = 0;
    while (pending.length > 0 || running.length > 0) {
      var nextRun = [];
      for (var r = 0; r < running.length; r++) {
        if (running[r].end > now) { nextRun.push(running[r]); }
      }
      running = nextRun;
      var started = true;
      while (started && running.length < k) {
        started = false;
        for (var i = 0; i < pending.length; i++) {
          var idx = pending[i];
          var t = tasks[idx];
          var ok = true;
          for (var d = 0; d < t.deps.length; d++) {
            var dep = sched[t.deps[d]];
            if (!dep || dep.end > now) { ok = false; break; }
          }
          if (ok) {
            pending.splice(i, 1);
            var end = now + t.dur;
            sched[t.name] = { start: now, end: end };
            running.push({ end: end });
            started = true;
            break;
          }
        }
      }
      if (running.length > 0) {
        var soonest = running[0].end;
        for (var j = 1; j < running.length; j++) {
          if (running[j].end < soonest) { soonest = running[j].end; }
        }
        now = soonest;
      }
    }
    return { total: now, sched: sched };
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateWorkers() {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      workers = p.constrain(Math.round(p.map(p.mouseX, 60, p.width - 40, 1, 4)), 1, 4);
    }
  }
  p.mouseDragged = updateWorkers;
  p.mousePressed = updateWorkers;
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 70, R = p.width - 28, T = 58, rowH = 42, maxMs = 2100;
    function X(ms) { return L + (ms / maxMs) * (R - L); }
    var res = runSchedule(workers);

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 2000; g += 500) { p.line(X(g), T - 8, X(g), T + tasks.length * rowH); }

    for (var i = 0; i < tasks.length; i++) {
      var tk = tasks[i];
      var st = res.sched[tk.name];
      var y = T + i * rowH + 10;
      p.noStroke();
      p.fill(tk.crit ? 36 : 14, tk.crit ? 70 : 140, tk.crit ? 216 : 122);
      p.rect(X(st.start), y, Math.max(4, X(st.end) - X(st.start)), 20, 3);
      p.fill(20, 24, 31);
      p.textSize(13);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(tk.name + " (" + tk.dur + ")", L - 10, y + 10);
    }

    p.stroke(255, 79, 31);
    p.strokeWeight(2);
    p.line(X(850), T - 10, X(850), T + tasks.length * rowH + 4);
    p.noStroke();
    p.fill(255, 79, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("Critical path 850 ms", X(850) + 6, T - 12);

    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (var m = 0; m <= 2000; m += 500) { p.text(m + " ms", X(m), T + tasks.length * rowH + 8); }

    var speedup = (2050 / res.total).toFixed(2);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("Workers k = " + workers + "   |   Total: " + res.total + " ms   |   Speedup: " + speedup + "x", 24, 22);
    p.fill(36, 70, 216);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text("Critical path calls", R, 22);
  };
}
```

## Dependency graphs

Before launching calls in parallel, the runtime models them as a directed acyclic graph (DAG). Each node is a tool call, and each directed edge means "must finish before." A call is **ready** once every call it depends on has returned.

Read-only lookups with no shared target are usually independent, so they can start together. Any call that needs an earlier call's output (such as pricing a bundle from flight and hotel IDs) waits until its inputs arrive. Two writes that modify the same record should also be linked by an edge so they run in a predictable order instead of racing.

## Concurrency limits and safe merging

Unlimited concurrency can overwhelm an external API or trigger rate-limit errors that slow everything down. Orchestrators place a **semaphore** (a bounded pool of $k$ workers) in front of execution so at most $k$ calls run at once. When one call finishes, the next ready call takes its slot.

Two runtime habits prevent subtle bugs during parallel execution:

- **Match results by ID, not finish order.** A fast call launched third will finish before a slow call launched first. Map every returned payload back to its original `tool_call_id` before sending tool messages to the model.
- **Isolate partial failures.** If one branch times out, return a structured error for that single ID while keeping the successful sibling outputs intact. Discarding valid results forces unnecessary retries.

## The formula

Suppose a batch has $m$ tool calls with durations $d_1, \dots, d_m$, executed by up to $k$ parallel workers:

$$
T_{\text{seq}} = \sum_{i=1}^{m} d_i, \qquad T_{\text{par}} \ge \max\!\left(T_{\text{crit}},\, \frac{T_{\text{seq}}}{k}\right), \qquad S = \frac{T_{\text{seq}}}{T_{\text{par}}}
$$

Here $T_{\text{seq}}$ is the sequential sum of all durations, $T_{\text{crit}}$ is the sum of durations along the longest dependency chain (the **critical path**), $T_{\text{par}}$ is the actual parallel completion time, and $S$ is the speedup factor. Even with unlimited workers, a batch cannot finish faster than $T_{\text{crit}}$ because dependent steps must still wait. Real runtimes also pay a small scheduling and merge overhead.

## The worked example

Take an illustrative five-call travel-assistant turn. Calls `A`, `B`, `C`, and `D` are independent lookups. Call `E` prices a combined bundle and depends on both `A` and `B`:

- `A` (search flights): 600 ms, no dependencies
- `B` (search hotels): 500 ms, no dependencies
- `C` (check weather): 300 ms, no dependencies
- `D` (fetch transit): 400 ms, no dependencies
- `E` (price bundle): 250 ms, depends on `A` and `B`

The sequential total is $T_{\text{seq}} = 600 + 500 + 300 + 400 + 250 = 2{,}050$ ms. There are two dependency chains into `E`: `B -> E` totals 750 ms, and `A -> E` totals $600 + 250 = 850$ ms. Therefore $T_{\text{crit}} = 850$ ms.

Dispatching ready calls in listed order (`A, B, C, D, E`) produces the following schedules:

| Workers ($k$) | Lower bound (ms) | Actual total (ms) | Speedup ($S$) | Notes |
|---:|---:|---:|---:|---|
| 1 | 2,050.0 | 2,050 | 1.00x | Purely sequential |
| 2 | 1,025.0 | 1,050 | 1.95x | `A` 0–600, `B` 0–500, `C` 500–800, `D` 600–1,000, `E` 800–1,050 |
| 3 | 850.0 | 850 | 2.41x | Hits the critical path floor |
| 4 | 850.0 | 850 | 2.41x | Extra worker adds zero speed |

Notice that moving from $k = 2$ to $k = 3$ shaves off another 200 ms, reaching the theoretical ceiling of 2.41x speedup. Adding a fourth worker buys nothing here because `A -> E` (850 ms) already limits the finish time.

## Code

This Python simulator runs the same list-scheduling rule as the sketch above and reproduces every total, bound, and speedup.

```python
# List-scheduling simulator for a 5-call tool DAG (illustrative durations in ms)
tasks = [
    ("A", 600, []),
    ("B", 500, []),
    ("C", 300, []),
    ("D", 400, []),
    ("E", 250, ["A", "B"]),
]
dur_map = {name: dur for name, dur, _ in tasks}
deps_map = {name: deps for name, _, deps in tasks}

# Compute sequential total and critical path length
t_seq = sum(dur_map.values())
earliest_finish = {}
for name, dur, deps in tasks:
    start = max((earliest_finish[d] for d in deps), default=0)
    earliest_finish[name] = start + dur
t_crit = max(earliest_finish.values())

print("sequential total ms:", t_seq)
print("critical path ms:", t_crit)

def simulate(workers):
    pending = [name for name, _, _ in tasks]
    running = []      # list of (finish_time, name)
    schedule = {}     # name -> (start, end)
    now = 0
    while pending or running:
        done = [item for item in running if item[0] <= now]
        for _, name in done:
            running.remove((now, name))
        started = True
        while started and len(running) < workers:
            started = False
            for name in list(pending):
                if all(d in schedule and schedule[d][1] <= now for d in deps_map[name]):
                    pending.remove(name)
                    end = now + dur_map[name]
                    schedule[name] = (now, end)
                    running.append((end, name))
                    started = True
                    break
        if running:
            now = min(f for f, _ in running)
    return now, schedule

for k in (1, 2, 3, 4):
    total, sched = simulate(k)
    bound = max(t_crit, t_seq / k)
    speedup = t_seq / total
    print(f"k={k}: total={total} ms, bound={round(bound, 1)} ms, speedup={round(speedup, 2)}x")
    if k in (2, 4):
        for name, _, _ in tasks:
            s, e = sched[name]
            print(f"    {name}: {s}-{e} ms")

print("unbounded parallel speedup:", round(t_seq / t_crit, 2), "x")
```

## Where this shows up in LLMs

Modern tool-calling APIs let a model emit several tool requests inside a single assistant turn. Agent runtimes execute the independent calls concurrently under rate limits, collect every response keyed by `tool_call_id`, and feed them back together in the next prompt. That saves both wall-clock wait time and extra model reasoning turns.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why does raising the worker limit from k = 3 to k = 4 leave total latency at 850 ms?",
      "options": [
        "Tool call C refuses to run concurrently with D",
        "The sequential total is only 850 ms",
        "Call E waits for A (600 ms) before starting its 250 ms run, so the critical path is 850 ms",
        "Adding a fourth worker disables dependency tracking"
      ],
      "answer": 2,
      "explain": "Even with unlimited workers, dependent chain A -> E takes 600 + 250 = 850 ms. Three workers already finish all other independent calls inside that window."
    },
    {
      "q": "Why must an orchestrator match parallel tool responses using tool_call_id instead of arrival order?",
      "options": [
        "Fast calls finish before slow ones regardless of launch order, so arrival order scrambles results",
        "JSON parsers automatically sort arrays alphabetically",
        "Models reject any tool output that completes in under 500 ms",
        "Arrival order always drops failed sibling calls"
      ],
      "answer": 0,
      "explain": "Concurrent execution finishes out of order. Keying responses by tool_call_id guarantees the model sees each result paired with the exact request that produced it."
    },
    {
      "q": "Which pair of tool calls should be connected by a dependency edge instead of running in parallel?",
      "options": [
        "Two read-only weather queries for different cities",
        "Updating a record's status and deleting that same record",
        "Searching public docs and reading a user's saved theme",
        "Checking flight schedules and checking local transit"
      ],
      "answer": 1,
      "explain": "Two writes targeting the same record can race and leave inconsistent state. Independent read-only lookups parallelize safely."
    },
    {
      "q": "With k = 2 workers in the worked example, what is the actual completion time and speedup?",
      "options": [
        "850 ms (2.41x)",
        "2,050 ms (1.00x)",
        "1,025 ms (2.00x)",
        "1,050 ms (1.95x)"
      ],
      "answer": 3,
      "explain": "The lower bound T_seq / 2 is 1,025 ms, while list scheduling finishes D at 1,000 ms and E from 800 to 1,050 ms, giving 1,050 ms and a 1.95x speedup."
    }
  ]
}
```
