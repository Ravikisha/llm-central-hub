---
title: "LLM cost and latency budgeting"
summary: "Model per-request cost and latency from token counts, then split traffic between small and large models without letting tail latency blow past your SLA."
---

Every production LLM feature runs inside two ceilings: a monthly bill you cannot exceed and a response time users will actually wait for. Estimating both from a single "average" request hides two surprises. Output tokens cost far more than input tokens, and routing even a modest share of traffic to a slower model sends your p95 latency jumping far above the mean.

Drag left and right across the chart below to change the share of requests routed to the large model. Watch the cobalt p95 curve jump sharply past the 5% mark, even while the grey average line climbs slowly and stays under the teal latency limit.

```p5
// @title Latency and cost across a two-tier model split
// @height 340
// @caption Drag left and right to vary the share of requests sent to the large model.
function sketch(p, size) {
  var share = 0.20;
  var pts = [
    [0.00, 1915],
    [0.04, 2076],
    [0.15, 3199],
    [0.20, 3358],
    [0.25, 3447],
    [0.50, 3744],
    [1.00, 3949]
  ];
  var cSmall = 45.0;
  var cLarge = 450.0;
  var mSmall = 1430.0;
  var mLarge = 2950.0;
  var yMax = 4400;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateShare() {
    var L = 62, R = p.width - 24;
    share = p.constrain((p.mouseX - L) / (R - L), 0, 1);
  }
  p.mousePressed = updateShare;
  p.mouseDragged = updateShare;
  function interpP95(r) {
    for (var i = 1; i < pts.length; i++) {
      if (r <= pts[i][0]) {
        var t = (r - pts[i - 1][0]) / (pts[i][0] - pts[i - 1][0]);
        return pts[i - 1][1] + t * (pts[i][1] - pts[i - 1][1]);
      }
    }
    return pts[pts.length - 1][1];
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 62, R = p.width - 24, T = 40, B = p.height - 46;
    function X(r) { return L + r * (R - L); }
    function Y(ms) { return B - (ms / yMax) * (B - T); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4000; g += 1000) {
      p.line(L, Y(g), R, Y(g));
    }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (var gy = 0; gy <= 4000; gy += 1000) {
      p.text(gy, L - 8, Y(gy));
    }
    p.textAlign(p.CENTER, p.TOP);
    for (var hx = 0; hx <= 100; hx += 25) {
      p.text(hx + "%", X(hx / 100), B + 6);
    }
    p.text("share routed to large model", (L + R) / 2, B + 24);
    p.stroke(14, 140, 122);
    p.strokeWeight(1.5);
    p.line(X(0.243), T, X(0.243), B);
    p.fill(14, 140, 122);
    p.noStroke();
    p.textAlign(p.LEFT, p.TOP);
    p.text("mean cap 24.3%", X(0.243) + 6, T + 4);
    p.stroke(110, 118, 129);
    p.strokeWeight(2);
    p.line(X(0), Y(mSmall), X(1), Y(mLarge));
    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    for (var i = 1; i < pts.length; i++) {
      p.line(X(pts[i - 1][0]), Y(pts[i - 1][1]), X(pts[i][0]), Y(pts[i][1]));
    }
    var curCost = cSmall + share * (cLarge - cSmall);
    var curMean = mSmall + share * (mLarge - mSmall);
    var curP95 = interpP95(share);
    p.stroke(255, 79, 31);
    p.strokeWeight(1);
    p.line(X(share), T, X(share), B);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(X(share), Y(curP95), 10);
    p.fill(110, 118, 129);
    p.circle(X(share), Y(curMean), 7);
    p.fill(20, 24, 31);
    p.textAlign(share > 0.52 ? p.RIGHT : p.LEFT, p.TOP);
    var ox = share > 0.52 ? -10 : 10;
    p.text(
      Math.round(share * 100) + "% large | " + curCost.toFixed(1) + " units/mo | mean " +
      Math.round(curMean) + " ms | p95 " + Math.round(curP95) + " ms",
      X(share) + ox,
      T + 22
    );
    p.fill(36, 70, 216);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("p95 tail latency", R, Y(3949) - 6);
    p.fill(110, 118, 129);
    p.text("mean latency", R, Y(mLarge) + 18);
  };
}
```

## Two parts of cost and latency

A request's bill depends on its input tokens $I$, its output tokens $O$, and the model's rates per million tokens ($c_{\text{in}}$ and $c_{\text{out}}$):

$$
C_{\text{req}} = \frac{I \cdot c_{\text{in}} + O \cdot c_{\text{out}}}{10^6}
$$

Here $I$ is the total prompt length (instructions, retrieved context and user text), $O$ is the generated answer length, and $c_{\text{in}}$, $c_{\text{out}}$ are illustrative cost units per million tokens.

End-to-end latency splits into two phases:

$$
L_{\text{req}} = \text{TTFT} + \frac{O}{\text{TPS}}
$$

Here $\text{TTFT}$ is **time to first token** (queue wait plus prompt prefill), and $\text{TPS}$ is **tokens per second** during decoding. Streaming softens the wait for chat interfaces because readers start scanning the first sentence before generation ends. By contrast, a tool call or JSON parser cannot continue until the final token arrives, so it always pays the full sum. Keep track of which user-facing paths can stream and which ones block on complete output.

## Routing caps and the tail-latency cliff

Suppose you mix two tiers: a fast small model and a slower, pricier large model, sending fraction $r$ of requests to the large tier. Both monthly cost and mean latency scale linearly with $r$:

$$
C_{\text{month}}(r) = N \bigl((1 - r) C_s + r C_l\bigr)
$$

$$
\bar{L}(r) = (1 - r)\bar{L}_s + r \bar{L}_l
$$

Here $N$ is monthly request volume, and subscripts $s$ and $l$ mark the small and large tiers. Rearranging gives the largest share $r$ allowed under a monthly cost cap $B$ or a mean latency cap $L_{\max}$.

Tail latency does not blend linearly. **p95 latency** is the time exceeded by only the slowest 5% of all requests. As soon as $r$ rises past 5%, the slowest 5% of traffic sits entirely inside the large-model tier, so p95 jumps straight into the large model's distribution instead of sitting near the average.

## The worked example

All numbers below are **illustrative**. Model a support assistant handling $N = 100{,}000$ requests per month with $I = 1{,}200$ input tokens and $O = 150$ output tokens. Use a monthly cost budget of 150.0 units and a mean latency cap of 1,800 ms.

- **Small tier:** $c_{\text{in}} = 0.25$, $c_{\text{out}} = 1.00$, mean TTFT 180 ms, decode speed 120 tok/s. One thousand requests cost 0.45 units (45.0 per month). Decode takes 1,250 ms, so mean latency is 1,430 ms.
- **Large tier:** $c_{\text{in}} = 2.50$, $c_{\text{out}} = 10.00$, mean TTFT 450 ms, decode speed 60 tok/s. One thousand requests cost 4.50 units (450.0 per month). Decode takes 2,500 ms, so mean latency is 2,950 ms.

Solving the linear caps gives two ceilings:

- Cost cap (150.0 units/mo): $r \le (150 - 45) / (450 - 45) = 25.9\%$.
- Mean latency cap (1,800 ms): $r \le (1{,}800 - 1{,}430) / (2{,}950 - 1{,}430) = 24.3\%$.

Now add realistic jitter (a seeded log-normal spread on TTFT and variable output length) across 10,000 simulated requests:

| Large share | Monthly cost | Mean latency (ms) | p50 (ms) | p95 (ms) |
|---|---|---|---|---|
| 0% | 45.00 | 1,430.0 | 1,432.3 | 1,915.2 |
| 4% | 61.20 | 1,490.8 | 1,446.0 | 2,076.3 |
| 15% | 105.75 | 1,658.0 | 1,497.9 | 3,199.4 |
| 20% | 126.00 | 1,734.0 | 1,522.3 | 3,358.0 |
| 25% | 146.25 | 1,810.0 | 1,551.8 | 3,447.1 |
| 50% | 247.50 | 2,190.0 | 1,942.7 | 3,744.0 |
| 100% | 450.00 | 2,950.0 | 2,953.2 | 3,948.7 |

At a 20% split, both the cost cap (126.00 vs 150.0) and the mean latency cap (1,734.0 ms vs 1,800 ms) look comfortable, and the median user waits only 1,522.3 ms. Yet p95 jumps to 3,358.0 ms, over a full second slower than the 4% split (2,076.3 ms). Budgeting on mean latency alone misses that cliff completely.

## Controlling both budgets in practice

When you find that tail latency breaks your SLA before cost does, you have three direct levers. First, lower output length $O$ with tighter instructions or a hard `max_tokens` limit, because decode time scales directly with generated tokens and output tokens cost four times as much per token as input tokens in our illustrative table. Second, run independent retrieval or classification calls in parallel rather than sequentially so only the slowest branch sits on the critical path. Third, keep the large-tier router selective, reserving it for ambiguous queries where the quality gain justifies the slower tail.

## Code

This script computes the analytical caps and runs the seeded simulation behind the table and chart.

```python
import numpy as np

# Illustrative assumptions for a support assistant handling N requests per month
N_MONTH = 100_000
I_TOK = 1_200
O_TOK = 150

small = {"c_in": 0.25, "c_out": 1.00, "ttft_mean": 180, "tps": 120}
large = {"c_in": 2.50, "c_out": 10.00, "ttft_mean": 450, "tps": 60}

COST_CAP_MONTH = 150.0
MEAN_LAT_CAP_MS = 1800.0

def req_cost(m, inp=I_TOK, out=O_TOK):
    return (inp * m["c_in"] + out * m["c_out"]) / 1_000_000

c_small = req_cost(small)
c_large = req_cost(large)
l_small_mean = small["ttft_mean"] + (O_TOK / small["tps"]) * 1000
l_large_mean = large["ttft_mean"] + (O_TOK / large["tps"]) * 1000

print(f"small cost/1k: {round(c_small * 1000, 3)}, month: {round(c_small * N_MONTH, 2)}")
print(f"large cost/1k: {round(c_large * 1000, 3)}, month: {round(c_large * N_MONTH, 2)}")
print(f"small decode ms: {round((O_TOK / small['tps']) * 1000, 1)}, mean ms: {round(l_small_mean, 1)}")
print(f"large decode ms: {round((O_TOK / large['tps']) * 1000, 1)}, mean ms: {round(l_large_mean, 1)}")

r_cost_max = (COST_CAP_MONTH / N_MONTH - c_small) / (c_large - c_small)
r_lat_max = (MEAN_LAT_CAP_MS - l_small_mean) / (l_large_mean - l_small_mean)
print(f"max large share for cost cap ({COST_CAP_MONTH}): {round(r_cost_max * 100, 1)}%")
print(f"max large share for mean latency cap ({MEAN_LAT_CAP_MS} ms): {round(r_lat_max * 100, 1)}%")

rng = np.random.default_rng(0)
SIM_N = 10_000
sigma = 0.35
s_ttft = rng.lognormal(mean=np.log(small["ttft_mean"]) - 0.5 * sigma**2, sigma=sigma, size=SIM_N)
l_ttft = rng.lognormal(mean=np.log(large["ttft_mean"]) - 0.5 * sigma**2, sigma=sigma, size=SIM_N)
s_out = np.clip(rng.normal(loc=O_TOK, scale=35, size=SIM_N), 40, 400)
l_out = np.clip(rng.normal(loc=O_TOK, scale=35, size=SIM_N), 40, 400)
s_lat = s_ttft + (s_out / small["tps"]) * 1000
l_lat = l_ttft + (l_out / large["tps"]) * 1000

print(f"sim small mean/p50/p95 ms: {round(float(s_lat.mean()), 1)} / {round(float(np.percentile(s_lat, 50)), 1)} / {round(float(np.percentile(s_lat, 95)), 1)}")
print(f"sim large mean/p50/p95 ms: {round(float(l_lat.mean()), 1)} / {round(float(np.percentile(l_lat, 50)), 1)} / {round(float(np.percentile(l_lat, 95)), 1)}")

print("split | month_cost | mean_ms | p50_ms | p95_ms")
for r in (0.0, 0.04, 0.15, 0.20, 0.25, 0.50, 1.0):
    use_large = rng.random(SIM_N) < r
    lat = np.where(use_large, l_lat, s_lat)
    m_cost = N_MONTH * ((1 - r) * c_small + r * c_large)
    mean_ms = (1 - r) * l_small_mean + r * l_large_mean
    p50 = float(np.percentile(lat, 50))
    p95 = float(np.percentile(lat, 95))
    print(f"{int(r*100):>4}% | {m_cost:>10.2f} | {mean_ms:>7.1f} | {p50:>6.1f} | {p95:>6.1f}")
```

## Where this shows up in LLMs

Multi-step agents amplify every term in these formulas: five serial model calls multiply both token spend and tail latency, while running independent tool calls in parallel trims the wait without lowering token cost. Pair this budget with prefix caching, strict `max_tokens` caps, and separate dashboards for p50 and p95 latency per model tier.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, which ceiling caps the large-model traffic share more tightly?",
      "options": [
        "The monthly cost cap at 25.9%",
        "Neither cap applies below 50%",
        "They tie at exactly 25.0%",
        "The mean latency cap at 24.3%"
      ],
      "answer": 3,
      "explain": "At 24.3% large share the analytical mean reaches 1,800 ms, slightly before the cost cap is reached at 25.9%."
    },
    {
      "q": "Why does p95 latency leap from 2,076.3 ms at a 4% split to 3,199.4 ms at a 15% split?",
      "options": [
        "Once more than 5% of requests hit the large tier, the slowest 5% all come from the slow model",
        "The small model slows down whenever the large model is used",
        "Output token pricing changes above 10% traffic",
        "Median latency triples between 4% and 15%"
      ],
      "answer": 0,
      "explain": "Percentiles reflect the distribution tail rather than a weighted average. Past a 5% split, p95 sits entirely inside the large-model latency curve while the median barely moves."
    },
    {
      "q": "In the formula L = TTFT + O / TPS, which change directly shortens decode time?",
      "options": [
        "Caching the system prompt prefix",
        "Tightening the output length O with a concise format or token cap",
        "Moving the prompt timestamp to the end",
        "Lowering the monthly request volume N"
      ],
      "answer": 1,
      "explain": "Prefix caching lowers TTFT during prefill, whereas decode time depends on how many output tokens O are generated and the serving speed TPS."
    },
    {
      "q": "At a 20% large-model split, how close is monthly cost to the 150.0-unit budget?",
      "options": [
        "Over budget at 247.50 units",
        "Exactly at 150.00 units",
        "Under budget at 126.00 units",
        "Under budget at 61.20 units"
      ],
      "answer": 2,
      "explain": "Twenty percent on the large tier costs 126.00 units per month, leaving 24.00 units of headroom even though p95 latency has already climbed to 3,358.0 ms."
    }
  ]
}
```
