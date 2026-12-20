---
title: "GPU cost and autoscaling"
summary: "Size a warm GPU floor and autoscaling replicas across daily traffic waves to lower cost per million tokens without starving sudden bursts."
---

LLM traffic rises and falls dramatically between midnight and midday. Keeping enough GPUs running all night to serve the afternoon peak wastes money on idle silicon. Scaling down to zero saves money overnight, yet cold-starting a large model can stall users while weights load into GPU memory. GPU autoscaling balances idle waste against cold-start latency using a warm floor, cooldown windows and smart scaling signals.

Drag left and right in the sketch below to change the warm floor (minimum active replicas) from 1 to 5 across an illustrative 24-hour demand profile. Cobalt bars show replicas needed for demand, the teal line marks the warm floor, and orange caps mark idle floor capacity that still gets billed.

```p5
// @title Daily GPU replicas and idle floor cost
// @height 340
// @caption Drag left and right to change the warm floor from 1 to 5 replicas.
function sketch(p, size) {
  var floor = 2;
  var price = 2.50;
  var tokPerGpuSec = 400;
  var reqs = [1, 3, 5, 2];
  var labels = ["00-06", "06-12", "12-18", "18-24"];
  var totalTokensM = 86.4;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function updateFloor() {
    var L = 58, R = p.width - 28;
    floor = Math.round(p.constrain(p.map(p.mouseX, L, R, 1, 5), 1, 5));
  }

  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateFloor();
    }
  };

  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateFloor();
    }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 58, R = p.width - 28, T = 52, B = p.height - 54;
    var yMax = 5.5;
    function Y(v) { return B - (v / yMax) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 5; g++) {
      p.line(L, Y(g), R, Y(g));
    }

    var bw = (R - L) / 4;
    var active = [];
    var baseHours = 0;
    for (var i = 0; i < 4; i++) {
      var a = Math.max(floor, reqs[i]);
      active.push(a);
      baseHours += a * 6;
    }
    var cooldown = 0;
    for (var j = 0; j < 4; j++) {
      var prev = active[(j + 3) % 4];
      var curr = active[j];
      if (prev > curr) {
        cooldown += (prev - curr) * 0.5;
      }
    }
    var totalGh = baseHours + cooldown;
    var cost = totalGh * price;
    var fixedCost = 120 * price;
    var savings = (fixedCost - cost) / fixedCost;
    var per1M = cost / totalTokensM;

    for (var k = 0; k < 4; k++) {
      var x0 = L + k * bw + bw * 0.16;
      var w = bw * 0.68;
      p.noStroke();
      p.fill(36, 70, 216);
      p.rect(x0, Y(reqs[k]), w, B - Y(reqs[k]), 3);

      if (active[k] > reqs[k]) {
        p.fill(255, 79, 31);
        p.rect(x0, Y(active[k]), w, Y(reqs[k]) - Y(active[k]), 3);
      }

      p.fill(110, 118, 129);
      p.textSize(13);
      p.textAlign(p.CENTER, p.TOP);
      p.text(labels[k], x0 + w / 2, B + 8);
    }

    p.stroke(14, 140, 122);
    p.strokeWeight(2.5);
    p.line(L, Y(floor), R, Y(floor));

    p.stroke(20, 24, 31);
    p.strokeWeight(1);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (var yl = 0; yl <= 5; yl++) {
      p.text(yl, L - 8, Y(yl));
    }

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("Warm floor: " + floor + "  |  " + totalGh.toFixed(1) + " GPU-h  |  $" + cost.toFixed(2) + "/day  |  $" + per1M.toFixed(3) + "/1M tok  |  " + (savings * 100).toFixed(1) + "% saved", L, T - 14);
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.TOP);
    p.text("cobalt: demand replicas  |  orange: idle floor replicas  |  teal: warm floor line", L, p.height - 26);
  };
}
```

## Scaling signals for inference

Generic web services autoscale on CPU utilization, which fails badly for LLM inference. A GPU serving long generations can sit near 100% memory bandwidth with heavy request queues while host CPU usage stays flat. Effective autoscalers watch inference-specific signals instead:

- **Waiting queue depth:** requests waiting for prefill before entering a batch.
- **KV-cache utilization:** fraction of GPU memory reserved by active sequences.
- **Time to first token (TTFT):** rising TTFT warns that batch slots are full before hard errors appear.

Autoscaling also needs asymmetry. Scale up quickly when queue depth rises, because waiting users leave. Scale down slowly with a **cooldown window** (for example, holding retiring replicas for 30 minutes) so short lulls do not trigger repeated tear-down and slow cold starts when traffic rebounds.

## The cost formulas

For a replica delivering effective output throughput $R$ (tokens per second) at an illustrative hourly price $P$ (dollars per GPU-hour), total daily spend and unit token cost are:

$$C_{\text{day}} = P \cdot \left(\sum_{i} n_i h_i + H_{\text{cool}}\right), \qquad C_{1\text{M}} = \frac{C_{\text{day}}}{T_{\text{day}} / 10^6}$$

Here $n_i$ is the active replica count during time block $i$ of length $h_i$ hours, $H_{\text{cool}}$ is extra GPU-hours billed during scale-down cooldowns, and $T_{\text{day}}$ is total output tokens served in 24 hours.

Average capacity utilization across the day measures how much of the provisioned GPU budget turned into delivered tokens:

$$U_{\text{avg}} = \frac{T_{\text{day}}}{G_{\text{total}} \cdot 3600 \cdot R}$$

Here $G_{\text{total}}$ is total billed GPU-hours for the day.

## The worked example

All figures below are **illustrative estimates** to make the trade-offs transparent, not pricing for any specific provider or GPU. Assume $P = \$2.50$ per GPU-hour and $R = 400$ effective output tokens per second per replica:

| Time block | Duration | Avg demand (tok/s) | Needed replicas | Ideal GPU-h | Ideal cost ($) |
|---|---|---|---|---|---|
| 00:00–06:00 | 6 h | 350 | 1 | 6 | 15.00 |
| 06:00–12:00 | 6 h | 1,100 | 3 | 18 | 45.00 |
| 12:00–18:00 | 6 h | 1,800 | 5 | 30 | 75.00 |
| 18:00–24:00 | 6 h | 750 | 2 | 12 | 30.00 |

Total daily output volume is $(350 + 1100 + 1800 + 750) \times 6 \times 3600 = 86.4$ million tokens.

1. **Fixed peak provisioning.** Holding all 5 peak replicas for 24 hours bills $120$ GPU-hours, costing $\$300.00$/day ($\$3.472$ per 1M output tokens). Average capacity utilization is $0.500$ (50.0%): half the rented capacity sits idle.
2. **Ideal step-matched autoscaling.** Matching exact demand per block uses $6 + 18 + 30 + 12 = 66$ GPU-hours, costing $\$165.00$/day ($\$1.910$ per 1M tokens), saving 45.0%.
3. **Warm floor plus cooldown.** Adding a warm floor of 2 replicas keeps the night block at 2 replicas (12 GPU-hours instead of 6), bringing active blocks to $12 + 18 + 30 + 12 = 72$ GPU-hours. Holding the 3 retiring replicas for a 0.5-hour cooldown when stepping from 5 to 2 at 18:00 adds $3 \times 0.5 = 1.5$ GPU-hours, totaling $73.5$ GPU-hours. Daily cost is $\$183.75$ ($\$2.127$ per 1M tokens), saving 38.8% versus fixed peak while lifting average utilization to $0.816$ (81.6%).

## Code

This script reproduces every replica count, GPU-hour total, unit token cost and utilization figure.

```python
import math

gpu_price_per_hour = 2.50  # illustrative $/GPU-hour
tok_per_gpu_sec = 400      # illustrative effective output tokens/s per GPU

blocks = [
    ("00:00-06:00", 6, 350),
    ("06:00-12:00", 6, 1100),
    ("12:00-18:00", 6, 1800),
    ("18:00-24:00", 6, 750),
]

total_tokens = sum(hours * 3600 * tps for _, hours, tps in blocks)
total_tokens_m = total_tokens / 1e6

ideal_gpu_hours = 0
peak_replicas = 0
print("block        tps   replicas  gpu_hours  cost_$")
for label, hours, tps in blocks:
    reps = math.ceil(tps / tok_per_gpu_sec)
    gh = reps * hours
    ideal_gpu_hours += gh
    peak_replicas = max(peak_replicas, reps)
    print(f"{label}  {tps:4d}  {reps:8d}  {gh:9d}  {gh * gpu_price_per_hour:6.2f}")

fixed_gpu_hours = peak_replicas * 24
fixed_cost = fixed_gpu_hours * gpu_price_per_hour
ideal_cost = ideal_gpu_hours * gpu_price_per_hour

warm_floor = 2
cooldown_gpu_hours = 3 * 0.5  # 5 -> 2 step-down held for 0.5 h
auto_gpu_hours = sum(max(warm_floor, math.ceil(tps / tok_per_gpu_sec)) * hours for _, hours, tps in blocks) + cooldown_gpu_hours
auto_cost = auto_gpu_hours * gpu_price_per_hour

cap_fixed = fixed_gpu_hours * 3600 * tok_per_gpu_sec
cap_auto = auto_gpu_hours * 3600 * tok_per_gpu_sec

print("total_tokens_M", round(total_tokens_m, 3))
print("peak_replicas", peak_replicas)
print("fixed_gpu_hours", fixed_gpu_hours, "cost", round(fixed_cost, 2))
print("ideal_gpu_hours", ideal_gpu_hours, "cost", round(ideal_cost, 2), "savings_pct", round((fixed_cost - ideal_cost) / fixed_cost, 3))
print("auto_gpu_hours", round(auto_gpu_hours, 2), "cost", round(auto_cost, 2), "savings_pct", round((fixed_cost - auto_cost) / fixed_cost, 3))
print("fixed_cost_per_1M", round(fixed_cost / total_tokens_m, 3))
print("ideal_cost_per_1M", round(ideal_cost / total_tokens_m, 3))
print("auto_cost_per_1M", round(auto_cost / total_tokens_m, 3))
print("util_fixed", round(total_tokens / cap_fixed, 3))
print("util_auto", round(total_tokens / cap_auto, 3))
```

Expected output: `total_tokens_M 86.4`, `peak_replicas 5`, `fixed_gpu_hours 120 cost 300.0`, `ideal_gpu_hours 66 cost 165.0 savings_pct 0.45`, `auto_gpu_hours 73.5 cost 183.75 savings_pct 0.388`, `fixed_cost_per_1M 3.472`, `ideal_cost_per_1M 1.91`, `auto_cost_per_1M 2.127`, `util_fixed 0.5` and `util_auto 0.816`.

## Where this shows up in LLMs

Self-hosted inference fleets often pair a reserved baseline pool (covering the predictable overnight floor at lower committed cost) with autoscaled burst replicas using pre-cached weight images on fast local storage to shorten cold starts. Even when a team uses a hosted API instead of renting GPUs directly, watching unit cost per million tokens and demand shape helps decide when switching to self-hosted replicas pays off.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why is the autoscaled unit cost $2.127 per 1M tokens instead of the ideal $1.910?",
      "options": [
        "The GPU hourly rate rises during afternoon peak hours",
        "The warm floor keeps 2 replicas running overnight and a 0.5-hour cooldown keeps retiring replicas billed briefly",
        "Output tokens are billed at twice the input token rate",
        "Peak traffic doubled above 1,800 tokens per second"
      ],
      "answer": 1,
      "explain": "Keeping 2 replicas overnight adds 6 GPU-hours and the 0.5-hour cooldown on 3 retiring replicas adds 1.5 GPU-hours, lifting billed time from 66 to 73.5 GPU-hours."
    },
    {
      "q": "Why is host CPU utilization a poor autoscaling trigger for LLM serving?",
      "options": [
        "GPUs can saturate memory bandwidth and build long queues while host CPU usage stays low",
        "LLM servers do not use CPUs at all",
        "CPU metrics only update once per day",
        "CPU utilization always forces replicas to scale to zero"
      ],
      "answer": 0,
      "explain": "Request queuing happens on GPU batching and KV-cache limits, so queue depth, KV-cache utilization and TTFT detect pressure much earlier than host CPU."
    },
    {
      "q": "What is the main purpose of a scale-down cooldown window?",
      "options": [
        "To compress model weights before shutdown",
        "To increase the hourly GPU price",
        "To prevent repeated tear-down and slow cold starts during short traffic dips",
        "To guarantee 100% average utilization across 24 hours"
      ],
      "answer": 2,
      "explain": "A cooldown keeps recently freed replicas warm long enough to absorb brief rebounds without paying the cold-start delay of reloading weights."
    },
    {
      "q": "In the worked example, keeping 5 fixed replicas all day yields what average capacity utilization?",
      "options": [
        "81.6%",
        "45.0%",
        "38.8%",
        "50.0%"
      ],
      "answer": 3,
      "explain": "Fixed peak provisions 120 GPU-hours (172.8M token capacity) to serve 86.4M tokens, so utilization is 86.4 / 172.8 = 0.500, or 50.0%. 81.6% is the autoscaled utilization."
    }
  ]
}
```
