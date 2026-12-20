---
title: "Model serving containers and health checks"
summary: "Package a model server in a container and separate startup, liveness and readiness probes so traffic only hits loaded replicas."
---

A stateless web service boots in a fraction of a second. A model server does not. It has to download or mount gigabytes of weights, copy them into GPU memory, and warm up inference kernels before it can answer a single request. If you configure health checks the same way you do for a small API, the container orchestrator will kill healthy replicas while they are still loading and create an endless restart loop.

Drag left and right in the sketch below to change the model load time from 20 to 150 seconds. Watch the top row (naive liveness probe with no startup probe) get killed at 30 seconds once load time exceeds 30 seconds, while the bottom row (startup probe allowing 12 checks) waits safely up to 120 seconds before handing control to liveness and readiness.

```p5
// @title Container boot timeline: naive liveness vs startup probe
// @height 340
// @caption Drag left and right to vary model load time from 20 s to 150 s.
function sketch(p, size) {
  var loadS = 75;
  var tMax = 155;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function updateLoad() {
    var L = 56, R = p.width - 24;
    loadS = p.constrain(p.map(p.mouseX, L, R, 20, 150), 20, 150);
  }

  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateLoad();
    }
  };
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateLoad();
    }
  };

  function sim(delay, period, threshold) {
    var fails = 0, checks = [], t = delay;
    while (true) {
      var ok = t >= loadS;
      checks.push({ t: t, ok: ok });
      if (ok) { return { status: "ready", endT: t, checks: checks }; }
      fails++;
      if (fails >= threshold) { return { status: "killed", endT: t, checks: checks }; }
      t += period;
    }
  }

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 24;
    function X(t) { return L + (t / tMax) * (R - L); }

    var naive = sim(10, 10, 3);
    var withStartup = sim(10, 10, 12);

    // Header
    p.noStroke();
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("Model load + warmup time: " + Math.round(loadS) + " s", L, 16);
    p.textAlign(p.RIGHT, p.TOP);
    p.fill(14, 140, 122);
    p.text("pass", R - 50, 16);
    p.fill(255, 79, 31);
    p.text("fail", R, 16);

    // Vertical load-complete line
    var lx = X(loadS);
    p.stroke(36, 70, 216);
    p.strokeWeight(2);
    p.line(lx, 46, lx, 280);
    p.noStroke();
    p.fill(36, 70, 216);
    p.textAlign(p.CENTER, p.BOTTOM);
    p.text("weights ready (" + Math.round(loadS) + " s)", p.constrain(lx, L + 65, R - 65), 62);

    function drawLane(y, title, res) {
      p.stroke(20, 24, 31, 30);
      p.strokeWeight(1);
      p.line(L, y, R, y);

      p.noStroke();
      p.fill(20, 24, 31);
      p.textAlign(p.LEFT, p.BOTTOM);
      p.text(title, L, y - 18);

      p.textAlign(p.RIGHT, p.BOTTOM);
      if (res.status === "ready") {
        p.fill(14, 140, 122);
        p.text("ready at " + res.endT + " s", R, y - 18);
      } else {
        p.fill(255, 79, 31);
        p.text("killed at " + res.endT + " s (crash loop)", R, y - 18);
      }

      // Active bar
      if (res.status === "ready") { p.stroke(14, 140, 122); } else { p.stroke(255, 79, 31); }
      p.strokeWeight(4);
      p.line(L, y, X(res.endT), y);
      // Probe dots
      p.noStroke();
      for (var i = 0; i < res.checks.length; i++) {
        var c = res.checks[i];
        if (c.ok) { p.fill(14, 140, 122); } else { p.fill(255, 79, 31); }
        p.circle(X(c.t), y, 10);
      }
    }

    drawLane(132, "Case A: liveness only (delay 10 s, period 10 s, 3 fails)", naive);
    drawLane(228, "Case B: startup probe (delay 10 s, period 10 s, 12 fails)", withStartup);

    // Time axis
    var B = 286;
    p.stroke(20, 24, 31);
    p.strokeWeight(1);
    p.line(L, B, R, B);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (var tk = 0; tk <= 150; tk += 30) {
      p.text(tk + " s", X(tk), B + 6);
    }
    p.text("seconds since container start", (L + R) / 2, B + 26);
  };
}
```

## Packaging a model server

A container bundles the runtime, Python dependencies, serving code, and GPU driver bindings into one repeatable image. Keep large model weights outside the base image layer whenever possible. Storing tens of gigabytes inside the container image slows every code push, bloats registry storage, and wastes bandwidth when only a prompt template or HTTP handler changed. Instead, mount weights from fast local storage or pull them from an object store during startup.

Three practices keep serving containers predictable:

- **Pin dependency versions** in the image build so a minor library upgrade does not alter tokenizer behavior or GPU kernel performance between replicas.
- **Run a non-root user** and pass only the GPU device resources the replica needs through the host runtime plugin.
- **Log structured JSON to standard output** rather than writing files inside the ephemeral container filesystem.

## The three health probes

Container orchestrators separate health checking into three distinct probes. Each probe answers a different question and triggers a different action when it fails.

| Probe | Question it answers | Action on failure | Good target endpoint |
|---|---|---|---|
| **Startup** | Has the server finished loading weights and warming up? | Kill and restart container | `/health/startup` |
| **Liveness** | Is the process alive and not deadlocked? | Kill and restart container | `/health/live` |
| **Readiness** | Can this replica accept user requests right now? | Remove from load balancer | `/health/ready` |

Never wire a slow downstream call, such as a vector database query or an external API ping, into the **liveness** probe. If that dependency blips, every healthy model replica fails liveness simultaneously and restarts at once, turning a brief hiccup into a full cold-start outage. Put dependency checks in **readiness** instead, so traffic pauses without discarding loaded GPU weights.

## Probe timing and drain formulas

Assume the first probe fires at `initialDelay` seconds ($t_{\text{delay}}$), repeats every $t_{\text{period}}$ seconds, and triggers failure on the $k$-th consecutive failed check. If a failing check replies immediately, the container is killed at:

$$
T_{\text{fail}} = t_{\text{delay}} + (k - 1) \cdot t_{\text{period}}
$$

If each probe hangs until its timeout $t_{\text{timeout}}$ expires, the kill time shifts up to $T_{\text{fail}} + t_{\text{timeout}}$ on the final check.

When the orchestrator replaces a replica during a rollout, it sends a termination signal (`SIGTERM`). Graceful shutdown stops accepting new requests, lets in-flight responses finish, and then exits. Size the termination grace period above the longest normal streaming generation plus a safety buffer:

$$
T_{\text{grace}} \ge T_{\text{longest}} + T_{\text{buffer}}
$$

During a rolling update of $R$ replicas with at most $U$ unavailable at once, live serving capacity stays at $(R - U) / R$.

## The worked example

All timings below are illustrative. Suppose a model container pulls a 14 GB weight artifact (using decimal gigabytes, where 1 GB = 1,000 MB) at 250 MB/s and spends 19 seconds deserializing tensors into GPU memory and warming up kernels:

- Download time: $(14 \times 1{,}000) / 250 = 56.0\text{ s}$.
- Total load time: $56.0 + 19.0 = 75.0\text{ s}$.

Compare two probe setups:

- **Case A (liveness only, no startup probe):** $t_{\text{delay}} = 10\text{ s}$, $t_{\text{period}} = 10\text{ s}$, $k = 3$ failures. Probes fail at 10 s, 20 s, and 30 s. If checks fail immediately, the orchestrator kills the replica at $10 + (3 - 1) \times 10 = 30\text{ s}$. If each check hits a 2 s timeout, it dies at 32 s. Either way, it never reaches 75 s and restarts forever.
- **Case B (startup probe enabled):** $t_{\text{delay}} = 10\text{ s}$, $t_{\text{period}} = 10\text{ s}$, $k = 12$ failures. The maximum startup budget is $10 + (12 - 1) \times 10 = 120\text{ s}$. Probes fail at 10, 20, 30, 40, 50, 60, and 70 s (7 failures). The 8th check at 80 s sees loaded weights and passes, handing over to liveness and readiness probes. If a congested network slows the pull to 130 s, all 12 checks fail and the replica is rightly killed at 120 s.

For shutdowns, suppose the p99 streaming generation lasts 25 s and the buffer is 10 s. The orchestrator's common default grace period of 30 s leaves only 5 s of margin. Raising it to 35 s protects active streams during deploys. With 4 replicas and `maxUnavailable = 1`, at least 3 of 4 replicas (75.0%) stay live throughout the rollout.

## Code

This standard-library script reproduces every timing and state check above.

```python
# Illustrative model container sizing and probe timing
weights_gb = 14.0          # decimal GB (1 GB = 1000 MB)
download_mb_per_s = 250.0
warmup_s = 19.0

download_s = (weights_gb * 1000.0) / download_mb_per_s
load_time_s = download_s + warmup_s
print(f"download_s={download_s:.1f} warmup_s={warmup_s:.1f} load_time_s={load_time_s:.1f}")

def simulate_probe(load_s, initial_delay, period, failure_threshold, timeout=0):
    failures = 0
    checks = []
    t = initial_delay
    while True:
        checks.append(t)
        if t >= load_s:
            return ("ready", t, failures, checks)
        failures += 1
        if failures >= failure_threshold:
            return ("killed", t + timeout, failures, checks)
        t += period

# Case A: naive liveness probe, no startup probe
print("Case A (0s timeout):", simulate_probe(load_time_s, 10, 10, 3, timeout=0))
print("Case A (2s timeout):", simulate_probe(load_time_s, 10, 10, 3, timeout=2))

# Case B: startup probe with 120 s budget
res_b = simulate_probe(load_time_s, 10, 10, 12, timeout=0)
max_budget_b = 10 + (12 - 1) * 10
print("Case B (75s load):", res_b, "max_budget:", max_budget_b)
print("Case B (130s slow pull):", simulate_probe(130.0, 10, 10, 12, timeout=0))

# Graceful drain and rolling update capacity
p99_stream_s = 25
buffer_s = 10
print("drain margin at 30s grace:", 30 - p99_stream_s, "recommended:", p99_stream_s + buffer_s)
print(f"rolling update live: {(4 - 1)}/4 ({(3 / 4) * 100:.1f}%)")
```

## Where this shows up in LLMs

Open-weight LLM servers routinely spend one to three minutes loading sharded weights, allocating the KV cache, and compiling CUDA graphs or fused attention kernels before accepting prompts. Without a dedicated startup probe, scaling up during a traffic spike triggers crash loops right when demand peaks. Readiness probes also pull a replica out of rotation if its KV cache or GPU memory pool becomes saturated, while graceful draining prevents mid-sentence cuts on long streamed answers.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A replica can still answer basic requests, but its vector database dependency is temporarily unreachable. Which probe should fail?",
      "options": [
        "Startup probe, to reload GPU weights",
        "Readiness probe, to pause traffic without restarting the container",
        "Liveness probe, to force an immediate reboot",
        "None; ignore the failure and return empty responses"
      ],
      "answer": 1,
      "explain": "Restarting the container does not fix a downstream outage and wastes minutes reloading weights. Failing readiness removes the replica from the load balancer until the dependency recovers."
    },
    {
      "q": "In the worked example, why did Case A kill the container at 30 s when model loading took 75 s?",
      "options": [
        "Three consecutive liveness failures occurred at 10 s, 20 s and 30 s before weights finished loading",
        "The container image exceeded 14 GB",
        "The 30 s termination grace period expired during download",
        "GPU memory filled up at 30 s"
      ],
      "answer": 0,
      "explain": "With initial delay 10 s, period 10 s, and failure threshold 3, the third failure hits at 10 + (3 - 1) x 10 = 30 s. Adding a startup probe gives the container a 120 s window to finish loading."
    },
    {
      "q": "Why should teams usually keep multi-gigabyte model weights out of the base container image?",
      "options": [
        "Containers cannot read binary files inside image layers",
        "Health probes only work with external object storage",
        "GPUs reject weights stored on the local root filesystem",
        "Separating weights keeps code builds fast and avoids re-uploading huge layers on small code changes"
      ],
      "answer": 3,
      "explain": "Code and prompt handlers change far more often than model weights. Mounting or pulling weights separately speeds up CI builds, pushes, and rollbacks."
    },
    {
      "q": "In the worked example, how long does a Case B container take to pass its startup probe when total load time is 75 s?",
      "options": [
        "75 s",
        "70 s",
        "80 s",
        "120 s"
      ],
      "answer": 2,
      "explain": "Probes fire every 10 s. The 7th probe at 70 s still sees loading in progress and fails; the 8th probe at 80 s is the first check after 75 s and succeeds."
    }
  ]
}
```
