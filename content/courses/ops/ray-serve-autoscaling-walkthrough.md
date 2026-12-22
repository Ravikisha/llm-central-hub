---
title: "Ray Serve autoscaling walkthrough"
summary: "Model Ray Serve's queue-based autoscaler, upscale delay, downscale delay and cold-start lag across a traffic spike."
---

An LLM serving endpoint faces bursty traffic. Provisioning for peak demand keeps GPUs idle most of the day, while provisioning for average demand queues requests during spikes. Ray Serve is an open-source model serving framework that scales deployment replicas automatically using ongoing request counts, bounded by minimum and maximum replica limits and guarded by scale delays.

Drag left and right in the sketch below to change `target_ongoing_requests` from 1 to 6. Blue bars show the illustrative traffic spike across 120 seconds (in 10-second ticks). The orange step line shows provisioned replicas (`active`), and the teal dashed line shows serving replicas (`ready`), lagging one tick behind while new replicas cold-start.

```p5
// @title Ray Serve autoscaler simulator
// @height 340
// @caption Drag left and right to change target_ongoing_requests (1 to 6).
function sketch(p, size) {
  var ongoing = [2, 2, 6, 12, 14, 14, 8, 4, 2, 2, 2, 2];
  var target = 3;
  var dt = 10, minR = 1, maxR = 5, upDelay = 10, downDelay = 20, coldS = 10;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  p.mouseDragged = function () {
    target = Math.round(p.constrain(p.map(p.mouseX, 40, p.width - 40, 1, 6), 1, 6));
  };

  function simulate(T) {
    var active = 1, ready = 1, pending = [], upT = null, downT = null;
    var actArr = [], rdyArr = [], repS = 0, over = 0;
    for (var i = 0; i < ongoing.length; i++) {
      var nextP = [];
      for (var k = 0; k < pending.length; k++) {
        if (pending[k] - dt <= 0) ready++;
        else nextP.push(pending[k] - dt);
      }
      pending = nextP;
      var raw = ongoing[i] > 0 ? Math.ceil(ongoing[i] / T) : 0;
      var des = Math.min(maxR, Math.max(minR, raw));
      if (des > active) {
        downT = null;
        upT = upT === null ? 0 : upT + dt;
        if (upT >= upDelay) {
          for (var a = 0; a < des - active; a++) pending.push(coldS);
          active = des;
          upT = null;
        }
      } else if (des < active) {
        upT = null;
        downT = downT === null ? 0 : downT + dt;
        if (downT >= downDelay) {
          var drop = active - des;
          while (drop > 0 && pending.length) { pending.pop(); drop--; }
          if (drop > 0) ready = Math.max(minR, ready - drop);
          active = des;
          downT = null;
        }
      } else { upT = null; downT = null; }
      actArr.push(active);
      rdyArr.push(ready);
      repS += active * dt;
      over += Math.max(0, ongoing[i] - ready * T);
    }
    return { act: actArr, rdy: rdyArr, repS: repS, over: over };
  }

  p.draw = function () {
    p.background(250, 250, 251);
    var res = simulate(target);
    var L = 52, R = p.width - 28, T = 44, B = p.height - 62;
    var n = ongoing.length;
    function X(i) { return L + ((i + 0.5) / n) * (R - L); }
    function YQ(q) { return B - (q / 15) * (B - T); }
    function YR(r) { return B - (r / 6) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 6; g += 2) p.line(L, YR(g), R, YR(g));
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    var bw = ((R - L) / n) * 0.55;
    p.noStroke();
    p.fill(36, 70, 216);
    for (var i = 0; i < n; i++) p.rect(X(i) - bw / 2, YQ(ongoing[i]), bw, B - YQ(ongoing[i]), 2);

    p.stroke(255, 79, 31);
    p.strokeWeight(2.5);
    for (var j = 0; j < n - 1; j++) {
      p.line(X(j), YR(res.act[j]), X(j + 1), YR(res.act[j]));
      p.line(X(j + 1), YR(res.act[j]), X(j + 1), YR(res.act[j + 1]));
    }
    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    for (var m = 0; m < n - 1; m++) {
      p.line(X(m), YR(res.rdy[m]), X(m + 1), YR(res.rdy[m + 1]));
    }

    p.noStroke();
    p.textSize(13);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("target_ongoing_requests = " + target + "   |   replica-s: " + res.repS + " / 600   |   overloaded: " + res.over, L, 20);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (var t = 0; t < n; t += 2) p.text((t * dt) + "s", X(t), B + 6);
    p.textAlign(p.LEFT, p.CENTER);
    p.fill(36, 70, 216); p.text("Ongoing reqs", L, p.height - 20);
    p.fill(255, 79, 31); p.text("Active replicas", L + 115, p.height - 20);
    p.fill(14, 140, 122); p.text("Ready replicas (10s cold start)", L + 240, p.height - 20);
  };
}
```

## How queue-based autoscaling works

Ray Serve runs each deployment as a pool of **replicas** behind a router. Instead of waiting for CPU utilization to spike (which lags behind GPU-bound LLM queues), the autoscaler watches the total number of **ongoing requests** across the deployment, including requests already running and those waiting in the queue.

Four settings govern its behavior:

- **`min_replicas` and `max_replicas`.** Hard lower and upper bounds that keep latency warm at idle and cap GPU cost during bursts.
- **`target_ongoing_requests`.** The desired average number of concurrent requests per replica.
- **`upscale_delay_s` and `downscale_delay_s`.** How long a higher or lower desired replica count must persist before Ray Serve actually adds or removes replicas.

Delays stop the cluster from thrashing on brief blips. Asymmetric delays are common: upscale quickly so users do not wait, and downscale slowly so a second wave of traffic finds warm GPUs already loaded.

## The scaling formula

At control tick $t$, given total ongoing requests $Q(t)$ and target concurrency per replica $T$:

$$r_{\text{raw}}(t) = \left\lceil \frac{Q(t)}{T} \right\rceil, \qquad r_{\text{des}}(t) = \min\!\Big(r_{\max},\, \max\!\big(r_{\min},\, r_{\text{raw}}(t)\big)\Big)$$

Here $\lceil \cdot \rceil$ rounds up to the next whole replica, $r_{\min}$ and $r_{\max}$ are `min_replicas` and `max_replicas`, and $r_{\text{des}}(t)$ is the desired replica count before applying scale delays.

Because loading model weights takes time, newly requested replicas count toward `active` (billed) capacity right away but only enter `ready` (serving) capacity after a cold-start delay.

## The worked example

Simulate an illustrative traffic spike sampled every `10` seconds from `t = 0` to `t = 110` s (`12` ticks): `ongoing = [2, 2, 6, 12, 14, 14, 8, 4, 2, 2, 2, 2]`. Configure `min_replicas = 1`, `max_replicas = 5`, `target_ongoing_requests = 3`, `upscale_delay_s = 10`, `downscale_delay_s = 20`, and an illustrative `cold_start_s = 10`.

A timer starts at `0` seconds on the first tick where `desired` differs from `active`, and triggers once sustained pressure reaches the configured delay:

| `t` (s) | Ongoing | Raw | Desired | Active | Ready | Overload |
|---|---|---|---|---|---|---|
| 0 | 2 | 1 | 1 | 1 | 1 | 0 |
| 10 | 2 | 1 | 1 | 1 | 1 | 0 |
| 20 | 6 | 2 | 2 | 1 | 1 | 3 |
| 30 | 12 | 4 | 4 | 4 | 1 | 9 |
| 40 | 14 | 5 | 5 | 4 | 4 | 2 |
| 50 | 14 | 5 | 5 | 5 | 4 | 2 |
| 60 | 8 | 3 | 3 | 5 | 5 | 0 |
| 70 | 4 | 2 | 2 | 5 | 5 | 0 |
| 80 | 2 | 1 | 1 | 1 | 1 | 0 |
| 90–110 | 2 | 1 | 1 | 1 | 1 | 0 |

Notice the cold-start gap at `t = 30` s. Demand jumps to `12` requests, the upscale delay finishes, and `active` rises from `1` to `4`. Because the three new replicas need `10` seconds to load, `ready` stays at `1` during that tick, leaving `12 - 3 = 9` overloaded requests.

Watch the opposite side of the spike between `t = 60` s and `t = 80` s. Ongoing traffic falls below capacity at `t = 60` s (`desired = 3 < active = 5`), yet `active` stays at `5` through `t = 70` s because the `20`-second downscale delay has only reached `10` seconds. Only at `t = 80` s, after sustained low demand crosses `downscale_delay_s`, does Ray Serve scale back down to `1` replica.

Across the full `120` seconds, the autoscaler consumes `300` replica-seconds versus `600` replica-seconds for static provisioning at `max_replicas = 5` (a `50.0%` capacity savings), with `16` total overloaded request-ticks concentrated in the ramp-up. Raising `min_replicas` above `1` trades extra idle cost for smaller ramp-up overload during sudden bursts.

## Code

This standard-library script reproduces every row of the table, the total replica-seconds, the savings against static max provisioning, and the overloaded request count.

```python
import math

dt = 10
ongoing = [2, 2, 6, 12, 14, 14, 8, 4, 2, 2, 2, 2]
min_replicas, max_replicas, target = 1, 5, 3
upscale_delay_s, downscale_delay_s, cold_start_s = 10, 20, 10

active, ready = 1, 1
pending_queue = []
up_timer = down_timer = None
total_active_rep_s = total_overloaded_reqs = 0
peak_active = active

print("t_s  ongoing  raw  desired  active  ready  overload")
for i, q in enumerate(ongoing):
    t = i * dt
    still_starting = []
    for rem in pending_queue:
        if rem - dt <= 0:
            ready += 1
        else:
            still_starting.append(rem - dt)
    pending_queue = still_starting

    raw = math.ceil(q / target) if q > 0 else 0
    desired = min(max_replicas, max(min_replicas, raw))

    if desired > active:
        down_timer = None
        up_timer = 0 if up_timer is None else up_timer + dt
        if up_timer >= upscale_delay_s:
            pending_queue.extend([cold_start_s] * (desired - active))
            active = desired
            up_timer = None
    elif desired < active:
        up_timer = None
        down_timer = 0 if down_timer is None else down_timer + dt
        if down_timer >= downscale_delay_s:
            drop = active - desired
            while drop > 0 and pending_queue:
                pending_queue.pop()
                drop -= 1
            if drop > 0:
                ready = max(min_replicas, ready - drop)
            active = desired
            down_timer = None
    else:
        up_timer = down_timer = None

    overload = max(0, q - ready * target)
    total_active_rep_s += active * dt
    total_overloaded_reqs += overload
    peak_active = max(peak_active, active)
    print(f"{t:3d}  {q:7d}  {raw:3d}  {desired:7d}  {active:6d}  {ready:5d}  {overload:8d}")

static_rep_s = max_replicas * len(ongoing) * dt
print(f"peak_active: {peak_active}")
print(f"autoscaled_replica_s: {total_active_rep_s}")
print(f"static_max_replica_s: {static_rep_s}")
print(f"savings_pct: {(1 - total_active_rep_s / static_rep_s) * 100:.1f}%")
print(f"total_overloaded_reqs: {total_overloaded_reqs}")
```

Expected output: `peak_active: 5`, `autoscaled_replica_s: 300`, `static_max_replica_s: 600`, `savings_pct: 50.0%`, and `total_overloaded_reqs: 16`.

## Where this shows up in LLMs

Large LLM deployments often run vLLM replicas managed by Ray Serve, pairing continuous batching inside each GPU with replica autoscaling across nodes. Measuring cold-start duration alongside `upscale_delay_s` and `downscale_delay_s` lets teams choose `min_replicas` high enough to absorb sudden bursts without paying for idle peak GPUs all day.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does Ray Serve autoscale on ongoing requests instead of waiting only for CPU utilization?",
      "options": [
        "GPU servers have no CPU cores",
        "Request counts are always integers",
        "CPU utilization ignores downscale_delay_s",
        "LLM requests can queue on GPUs while CPU utilization still looks modest"
      ],
      "answer": 3,
      "explain": "Ongoing requests directly reflect in-flight and queued work at the router, catching saturation earlier than CPU load alone."
    },
    {
      "q": "Why is downscale_delay_s typically set longer than upscale_delay_s?",
      "options": [
        "Ray Serve forbids setting them equal",
        "To keep warm replicas alive between traffic waves and avoid repeated cold starts",
        "To force active replicas above max_replicas",
        "Because removing a replica takes longer than loading model weights"
      ],
      "answer": 1,
      "explain": "Scaling down too quickly triggers costly cold starts if another spike arrives shortly afterward. A longer downscale delay absorbs dips while preserving responsiveness."
    },
    {
      "q": "In the worked example, why are there 9 overloaded requests at t = 30 s even though active replicas just jumped to 4?",
      "options": [
        "target_ongoing_requests dropped to 1",
        "downscale_delay_s removed 3 replicas",
        "The 3 new replicas are still in their 10-second cold start, so only 1 replica is ready",
        "max_replicas capped active replicas at 1"
      ],
      "answer": 2,
      "explain": "With 1 ready replica and target 3, capacity is 3 requests. Twelve ongoing requests leave 12 - 3 = 9 overloaded until the newly started replicas finish loading."
    },
    {
      "q": "With 12 ticks of 10 seconds and max_replicas = 5, how much capacity does the worked example save compared with static peak provisioning?",
      "options": ["50.0% (300 vs 600 replica-seconds)", "16.0% (504 vs 600 replica-seconds)", "75.0% (150 vs 600 replica-seconds)", "0.0% (600 vs 600 replica-seconds)"],
      "answer": 0,
      "explain": "Static peak provisioning holds 5 replicas for 120 seconds (600 replica-seconds). The autoscaler uses 300 replica-seconds, cutting capacity usage in half."
    }
  ]
}
```
