---
title: "Track: infrastructure engineer"
summary: "A twelve-week track for serving, scaling and operating LLMs reliably across hardware, C++ systems, distributed training, inference engines and observability."
---

An infrastructure engineer keeps training clusters and production inference endpoints fast, predictable and affordable. You plan accelerator memory, debug collective stalls, tune batching and streaming APIs, and roll out model updates safely. This track organises twelve weeks at ten hours per week using the courses on this site.

Drag left and right in the sketch below to vary incoming request traffic. Watch the required replica count jump in whole steps as load crosses the 70% utilisation cap, while the spare headroom bar shrinks and resets.

```p5
// @title Replica sizing and utilisation headroom
// @height 340
// @caption Drag left and right or use arrow keys over the canvas to vary incoming requests per second.
function sketch(p, size) {
  var lam = 12;
  var dTok = 250;
  var capRaw = 1000;
  var utilCap = 0.70;
  function updateLam(mx) {
    var L = 52, R = p.width - 28;
    lam = Math.round(p.constrain(p.map(mx, L, R, 2, 24), 2, 24));
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) updateLam(p.mouseX);
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) updateLam(p.mouseX);
  };
  p.keyPressed = function () {
    if (p.mouseX < 0 || p.mouseX > p.width || p.mouseY < 0 || p.mouseY > p.height) return;
    if (p.keyCode === p.RIGHT_ARROW) { lam = Math.min(24, lam + 1); return false; }
    if (p.keyCode === p.LEFT_ARROW) { lam = Math.max(2, lam - 1); return false; }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var demand = lam * dTok;
    var muEff = capRaw * utilCap;
    var rMin = Math.ceil(demand / muEff);
    var util = demand / (rMin * capRaw);
    var L = 52, R = p.width - 28, T = 50, B = p.height - 98;
    var maxShow = 10;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 10; g += 2) {
      var gy = B - (g / 10) * (B - T);
      p.line(L, gy, R, gy);
    }
    var capY = B - utilCap * (B - T);
    p.stroke(255, 79, 31);
    p.strokeWeight(2);
    p.line(L, capY, R, capY);
    p.noStroke();
    p.textSize(13);
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 10; g += 2) {
      p.text((g * 10) + "%", L - 8, B - (g / 10) * (B - T));
    }
    var slotW = (R - L) / maxShow;
    for (var i = 0; i < maxShow; i++) {
      var x = L + i * slotW + 6;
      var w = Math.max(10, slotW - 12);
      if (i < rMin) {
        var fillH = util * (B - T);
        var freeH = (1 - util) * (B - T);
        p.fill(36, 70, 216);
        p.rect(x, B - fillH, w, fillH);
        p.fill(14, 140, 122);
        p.rect(x, T, w, freeH);
        p.fill(20, 24, 31);
      } else {
        p.noFill();
        p.stroke(20, 24, 31, 30);
        p.strokeWeight(1);
        p.rect(x, T, w, B - T);
        p.noStroke();
        p.fill(110, 118, 129);
      }
      p.textAlign(p.CENTER, p.TOP);
      p.text("R" + (i + 1), x + w / 2, B + 6);
    }
    p.fill(255, 79, 31);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("Target cap 70%", L + 4, capY - 4);
    p.fill(36, 70, 216);
    p.rect(L, 18, 10, 10);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("Active load", L + 14, 23);
    p.fill(14, 140, 122);
    p.rect(L + 115, 18, 10, 10);
    p.fill(20, 24, 31);
    p.text("Headroom", L + 129, 23);
    p.stroke(20, 24, 31, 30);
    p.line(20, p.height - 62, p.width - 20, p.height - 62);
    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Traffic: " + lam + " req/s (" + demand + " tok/s)  |  Replicas needed: " + rMin + "  |  Avg utilisation: " + (util * 100).toFixed(1) + "%", 24, p.height - 50);
    p.fill(110, 118, 129);
    p.text("Illustrative replica: 1000 tok/s saturation, 700 tok/s effective cap at 70% headroom target", 24, p.height - 28);
  };
}
```

## The role

AI infrastructure engineers own the path from raw silicon to reliable tokens on a user screen. On the training side, they wire up distributed jobs, fast storage tiers, checkpoint recovery and interconnect health checks. On the serving side, they manage KV-cache memory, continuous batching, token-streaming APIs, latency targets and incident response.

This differs from a research engineer, who spends most hours changing models and running ablations. It also differs from a general backend engineer, because LLM latency depends on accelerator memory bandwidth, prompt prefill spikes and per-sequence cache growth rather than stateless CPU handlers.

## Courses on this site

Use `python` and `arch` briefly if you need attention and KV-cache basics first. Follow these core folders:

- Systems base: `computer-science`, `hardware` (processes, networking, distributed systems, caches, NUMA, interconnects, low-precision formats).
- Low-level execution: `cpp`, `gpu`, `compilers` (memory layout, allocators, threading, streams, collective communication, profiling, fusion).
- Serving and production: `inference`, `train`, `ops`, `ecosystem` (prefill and decode, paged attention, quantization, sharding, streaming APIs, CI/CD, canaries, container orchestration, capacity planning).
- Hands-on builds: `projects`, `capstones` (KV cache manager, minimal inference engine, capstone serving system).

## The formulas

Two bounds decide whether an inference deployment holds up under load: throughput capacity and KV-cache concurrency.

$$
R_{\text{min}} = \left\lceil \frac{\lambda \cdot d}{\mu_{\text{eff}}} \right\rceil, \qquad B_{\text{kv}} = \left\lfloor \frac{M_{\text{avail}}}{M_{\text{seq}}} \right\rfloor
$$

Here $\lambda$ is the request arrival rate (requests per second), $d$ is average output tokens per request, and $\mu_{\text{eff}}$ is sustainable throughput per replica after leaving latency headroom (saturation throughput times the utilisation cap). $R_{\text{min}}$ is the minimum replica count. $M_{\text{avail}}$ is accelerator memory left after weights and runtime buffers, $M_{\text{seq}}$ is KV-cache memory per active sequence, and $B_{\text{kv}}$ is the maximum concurrent sequences one replica can hold.

## Worked example

Consider an illustrative serving endpoint handling $\lambda = 12$ requests per second with $d = 250$ output tokens each. Total demand is $12 \times 250 = 3{,}000$ output tokens per second. Assume one replica hits 1,000 tokens per second at saturation and we enforce a 0.70 utilisation cap so tail latency stays flat. Then $\mu_{\text{eff}} = 700$ tokens/s.

Dividing gives $3{,}000 / 700 = 4.286$, so we need $R_{\text{min}} = 5$ replicas. Average utilisation is $3{,}000 / (5 \times 1{,}000) = 0.600$ (60.0%). If traffic jumps 50% to 18 req/s (4,500 tokens/s), $R_{\text{min}}$ climbs to $\lceil 4{,}500 / 700 \rceil = 7$ replicas at 64.3% utilisation.

Now check memory on an illustrative 80 GB accelerator. Quantised weights take 16 GB and runtime overhead takes 8 GB, leaving $M_{\text{avail}} = 56$ GB for KV cache. At $M_{\text{seq}} = 0.5$ GB per sequence, one replica supports $B_{\text{kv}} = \lfloor 56 / 0.5 \rfloor = 112$ concurrent sequences (560 across 5 replicas). If context length doubles so $M_{\text{seq}} = 1.0$ GB, per-replica concurrency halves to 56.

## Twelve-week plan

Each week assumes 10 hours of reading, profiling and systems coding (120 hours total: 22 h systems/hardware, 23 h C++/GPU, 41 h serving/ops, 34 h builds).

| Week | Focus | Folders | Weekly deliverable | Hours |
|---|---|---|---|---|
| 1 | OS processes, TCP/HTTP and distributed basics | `computer-science` | Request latency breakdown diagram | 10 |
| 2 | Caches, NUMA, interconnects and FP8/FP4 | `hardware`, `computer-science` | Bandwidth-bound vs compute-bound sheet | 10 |
| 3 | Memory layout, allocators and threading | `cpp` | Cache-friendly buffer benchmark | 10 |
| 4 | GPU streams, collectives and profiling | `gpu`, `cpp` | Kernel launch and transfer timeline | 10 |
| 5 | Prefill, decode, paged KV and batching | `inference` | Memory-versus-concurrency spreadsheet | 10 |
| 6 | Quantization, TP/PP and graph fusion | `inference`, `compilers` | Trade-off note on latency vs cost | 10 |
| 7 | Sharded training and checkpoint recovery | `train`, `ops` | Failure-recovery checklist for runs | 10 |
| 8 | Streaming APIs, CI/CD and canary releases | `ops` | Model rollout and rollback spec | 10 |
| 9 | Data ETL, artifact storage and clusters | `ecosystem`, `ops` | Container scheduling and tiering map | 10 |
| 10 | Capacity planning, drift and incidents | `ops`, `ecosystem` | SLO alert thresholds and runbook | 10 |
| 11 | KV cache manager and minimal engine | `projects` | Working bounded-cache prototype | 10 |
| 12 | Inference-engine capstone and load test | `capstones` | Load-tested service and capacity doc | 10 |

## Capstone

Build the inference-engine capstone in `capstones`, starting from the KV cache manager in `projects`. Wrap a small open model behind a streaming HTTP container with readiness probes, bounded KV-cache accounting, latency tracking for time-to-first-token and time-per-output-token, and a simulated canary rollout gate. Run a synthetic load test at two utilisation caps and attach a short incident runbook explaining how to degrade gracefully during traffic spikes.

## Try it in Python

This block checks every capacity number and verifies the twelve-week hour split.

```python
import math

# Illustrative serving sizing
lam, d_tokens = 12.0, 250
demand = lam * d_tokens
cap_raw, util_cap = 1000.0, 0.70
mu_eff = cap_raw * util_cap

r_min = math.ceil(demand / mu_eff)
avg_util = demand / (r_min * cap_raw)
print("demand:", int(demand), "mu_eff:", int(mu_eff))
print("ratio:", round(demand / mu_eff, 3), "r_min:", r_min, "avg_util:", round(avg_util, 3))

# +50% traffic spike
demand_spike = 18.0 * d_tokens
r_spike = math.ceil(demand_spike / mu_eff)
print("spike_demand:", int(demand_spike), "ratio:", round(demand_spike / mu_eff, 3),
      "r_spike:", r_spike, "avg_util:", round(demand_spike / (r_spike * cap_raw), 3))

# Illustrative KV-cache concurrency bound
m_avail = 80.0 - 16.0 - 8.0
b_4k = math.floor(m_avail / 0.5)
b_8k = math.floor(m_avail / 1.0)
print("m_avail_gb:", m_avail, "kv_4k:", b_4k, "cluster_kv_4k:", r_min * b_4k, "kv_8k:", b_8k)

weeks = [
    (7, 1, 0, 2), (7, 1, 0, 2), (1, 7, 0, 2), (1, 7, 0, 2),
    (0, 2, 6, 2), (0, 2, 6, 2), (1, 1, 6, 2), (1, 0, 7, 2),
    (2, 0, 6, 2), (2, 0, 6, 2), (0, 1, 2, 7), (0, 1, 2, 7),
]
totals = [sum(w[i] for w in weeks) for i in range(4)]
print("total_hours:", sum(totals), "pillar_hours:", totals)
```

## Where this shows up in LLMs

Large serving platforms run continuously on these exact two bounds. Every long-context feature doubles pressure on KV memory, while bursty user traffic forces autoscalers and disaggregated prefill-decode pools to maintain headroom before tail latency spikes. Solid observability and safe rollout gates catch regressions before every user feels them.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does replica sizing use a utilisation cap such as 70% instead of dividing traffic by raw saturation throughput?",
      "options": [
        "Container schedulers reject jobs above 70% CPU",
        "Quantised weights stop fitting above 70% traffic",
        "Streaming protocols drop tokens at exact capacity",
        "Running near saturation removes headroom and drives sharp tail-latency spikes during bursts"
      ],
      "answer": 3,
      "explain": "Queueing delays climb steeply as utilisation approaches 100%. Leaving headroom absorbs short bursts and protects time-to-first-token and inter-token latency."
    },
    {
      "q": "In the worked example, if request rate rises from 12 to 18 requests per second at 250 tokens each, how many replicas are needed?",
      "options": [
        "6 replicas",
        "7 replicas",
        "5 replicas",
        "8 replicas"
      ],
      "answer": 1,
      "explain": "Demand reaches 4,500 tokens/s. Dividing by 700 tokens/s effective capacity gives 6.429, which rounds up to 7 replicas."
    },
    {
      "q": "On an illustrative 80 GB accelerator holding 16 GB of weights and 8 GB of runtime overhead, what happens to KV concurrency when per-sequence cache doubles from 0.5 GB to 1.0 GB?",
      "options": [
        "It stays at 112 sequences",
        "It drops by 8 sequences",
        "It halves from 112 to 56 sequences",
        "It increases to 224 sequences"
      ],
      "answer": 2,
      "explain": "Available KV memory stays fixed at 56 GB, so doubling M_seq halves B_kv from floor(56 / 0.5) = 112 to floor(56 / 1.0) = 56."
    },
    {
      "q": "Which concern belongs primarily to an infrastructure engineer rather than a research scientist?",
      "options": [
        "Canary rollouts, health probes and KV-cache capacity planning under tail-latency SLOs",
        "Proving a generalisation bound for a new loss function",
        "Drafting a literature review of attention variants",
        "Choosing statistical tests for a paper rebuttal"
      ],
      "answer": 0,
      "explain": "Infrastructure engineers keep serving and training clusters dependable, bounded in memory and safe to deploy. Theoretical proofs and rebuttals belong to research roles."
    }
  ]
}
```
