---
title: "Choosing a model for a task"
summary: "Picking the right model means turning quality, latency, cost and privacy requirements into weights, dropping dominated options and pricing real token volume."
---

Teams often reach for the largest available model by default, then discover the latency feels sluggish or the monthly bill outgrows the product. At the other extreme, a tiny model can save money while quietly failing on hard inputs. Choosing well means making your trade-offs explicit with measured criteria and real traffic shapes.

Drag left and right across the canvas below to shift priority from speed and cost toward task quality. Watch the weighted scores reorder three illustrative model tiers while privacy keeps a fixed 15 percent weight.

```p5
// @title Weighted model score as quality weight changes
// @height 340
// @caption Drag left and right to change the quality weight from 0.10 to 0.75.
function sketch(p, size) {
  var wq = 0.35;
  var left = 132;
  var models = [
    { name: "Model S (small)",  q: 3, s: 5, c: 5, pr: 4 },
    { name: "Model M (medium)", q: 4, s: 4, c: 3, pr: 4 },
    { name: "Model L (large)",  q: 5, s: 2, c: 1, pr: 2 }
  ];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateW() {
    var f = p.constrain((p.mouseX - 40) / (p.width - 80), 0, 1);
    wq = 0.10 + f * 0.65;
  }
  p.mousePressed = updateW;
  p.mouseDragged = updateW;
  p.draw = function () {
    p.background(250, 250, 251);
    var wp = 0.15;
    var ws = (0.85 - wq) / 2;
    var wc = (0.85 - wq) / 2;
    var barMax = p.width - left - 70;

    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Quality: " + wq.toFixed(2) + "   Speed: " + ws.toFixed(2) + "   Cost: " + wc.toFixed(2) + "   Privacy: " + wp.toFixed(2), 32, 20);

    var bestIdx = 0;
    var scores = [];
    for (var i = 0; i < models.length; i++) {
      var m = models[i];
      var sc = wq * m.q + ws * m.s + wc * m.c + wp * m.pr;
      scores.push(sc);
      if (sc > scores[bestIdx]) { bestIdx = i; }
    }

    for (i = 0; i < models.length; i++) {
      var y = 78 + i * 68;
      var mod = models[i];
      if (i === bestIdx) {
        p.fill(20, 24, 31);
      } else {
        p.fill(110, 118, 129);
      }
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(mod.name, left - 12, y + 18);

      p.fill(20, 24, 31, 30);
      p.rect(left, y + 4, barMax, 28);
      if (i === 0) {
        p.fill(14, 140, 122);
      } else if (i === 1) {
        p.fill(36, 70, 216);
      } else {
        p.fill(255, 79, 31);
      }
      p.rect(left, y + 4, barMax * (scores[i] / 5), 28);

      p.fill(20, 24, 31);
      p.textAlign(p.LEFT, p.CENTER);
      p.text(scores[i].toFixed(2) + (i === bestIdx ? "  best" : ""), left + barMax * (scores[i] / 5) + 8, y + 18);
    }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(4);
    p.line(40, p.height - 38, p.width - 40, p.height - 38);
    var knob = 40 + ((wq - 0.10) / 0.65) * (p.width - 80);
    p.noStroke();
    p.fill(36, 70, 216);
    p.circle(knob, p.height - 38, 14);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    p.text("Drag to shift weight toward task quality", p.width / 2, p.height - 26);
  };
}
```

## Five practical selection criteria

Before benchmarking models, write down the constraints that matter for the specific task. Skipping this step encourages teams to optimize for generic leaderboard scores that do not reflect user experience or unit economics.

- **Task quality:** measured on your own golden set, not public leaderboards. Include edge cases, domain phrasing and formatting rules that downstream code depends on.
- **Latency:** interactive chat cares about time to first token (TTFT) and streaming speed; background batch jobs care only about total throughput and completion window.
- **Cost:** model pricing charges separately for input and output tokens. Output tokens are typically several times more expensive because decode is sequential, so verbose reasoning traces can dominate bills quickly.
- **Context window:** make sure the model fits your longest realistic prompt with room to spare, and remember that filling a huge context increases both latency and cost even when the answer is short.
- **Privacy and hosting:** regulated data may require self-hosting, regional residency or zero-retention agreements, which immediately eliminates some hosted tiers before scoring begins.

Treat hard constraints as pass-or-fail filters rather than soft weights. A model that violates data residency rules or fails to fit your maximum prompt length should be removed before calculating any score.

## Pareto dominance and weighted scoring

Before assigning weights, remove any **Pareto-dominated** candidate. Model A dominates model B if A is at least as good as B on every criterion and strictly better on at least one. You never need to pick a dominated model regardless of weights, which keeps the comparison matrix clean and focused on genuine trade-offs.

For the remaining candidates, compute a **weighted score**:

$$
\text{Score}(m) = \sum_{j} w_j \, s_{m,j}
$$

Here $m$ is a candidate model, $w_j$ is the weight for criterion $j$ (all weights non-negative and summing to 1), and $s_{m,j}$ is model $m$'s rating on criterion $j$ using a common 1-to-5 scale. Putting every criterion on the same scale prevents raw millisecond or dollar magnitudes from overwhelming the weights.

Estimate monthly spending directly from expected traffic rather than per-token stickers:

$$
\text{Cost}_{\text{month}} = R \cdot \frac{T_{\text{in}} \, p_{\text{in}} + T_{\text{out}} \, p_{\text{out}}}{10^6}
$$

Here $R$ is monthly requests, $T_{\text{in}}$ and $T_{\text{out}}$ are average input and output tokens per request, and $p_{\text{in}}$ and $p_{\text{out}}$ are illustrative prices per million tokens. Also note that retries, tool loops and system prompts multiply effective token volume, so measure averages from real logs once a prototype runs.

## The worked example

All figures below are **illustrative** and represent generic model tiers rather than specific vendor products.

Suppose an app handles $R = 100{,}000$ requests per month, averaging 500 input tokens and 200 output tokens per request.

| Tier (illustrative) | Input $/1M | Output $/1M | Cost / 1,000 req | Monthly cost |
|---|---|---|---|---|
| Model S (small) | $0.20 | $0.80 | $0.26 | $26.00 |
| Model M (medium) | $1.00 | $4.00 | $1.30 | $130.00 |
| Model L (large) | $3.00 | $12.00 | $3.90 | $390.00 |

Notice the spread: Model L costs 15 times more than Model S and 3 times more than Model M.

Now rate four candidates on a 1-to-5 scale (higher is better):

| Candidate | Quality | Speed | Cost | Privacy | Support chat score | High-stakes score |
|---|---|---|---|---|---|---|
| Model S | 3 | 5 | 5 | 4 | **4.15** | 3.45 |
| Model M | 4 | 4 | 3 | 4 | 3.75 | 3.90 |
| Model L | 5 | 2 | 1 | 2 | 2.80 | **4.00** |
| Model D | 3 | 3 | 2 | 3 | 2.75 | 2.90 |

First check dominance: Model M equals or beats Model D on all four criteria (4 > 3, 4 > 3, 3 > 2, 4 > 3). Model D is **dominated** and eliminated immediately.

- **Support chat weights** (Quality 0.35, Speed 0.25, Cost 0.25, Privacy 0.15): Model S wins at $0.35(3) + 0.25(5) + 0.25(5) + 0.15(4) = 4.15$.
- **High-stakes review weights** (Quality 0.70, Speed 0.05, Cost 0.10, Privacy 0.15): Model L wins at $0.70(5) + 0.05(2) + 0.10(1) + 0.15(2) = 4.00$.

The exact same candidates produce opposite winners depending on the task's weights.

## Code

```python
# Illustrative monthly cost calculation (generic tiers, USD per 1M tokens)
requests_per_month = 100_000
in_tok, out_tok = 500, 200
pricing = {
    "Model S": (0.20, 0.80),
    "Model M": (1.00, 4.00),
    "Model L": (3.00, 12.00),
}
print("Monthly cost (100k reqs, 500 in / 200 out):")
for name, (p_in, p_out) in pricing.items():
    per_req = (in_tok * p_in + out_tok * p_out) / 1e6
    print(f"  {name}: per_1k=${per_req * 1000:.2f}, monthly=${per_req * requests_per_month:.2f}")

# Weighted scoring matrix (1 to 5 scale, higher is better)
criteria = ["quality", "speed", "cost", "privacy"]
scores = {
    "Model S": [3, 5, 5, 4],
    "Model M": [4, 4, 3, 4],
    "Model L": [5, 2, 1, 2],
    "Model D": [3, 3, 2, 3],
}

def is_dominated(name):
    a = scores[name]
    for other, b in scores.items():
        if other == name:
            continue
        if all(x >= y for x, y in zip(b, a)) and any(x > y for x, y in zip(b, a)):
            return other
    return None

print("\nPareto check:")
for name in scores:
    dom = is_dominated(name)
    print(f"  {name}:", f"dominated by {dom}" if dom else "on frontier")

profiles = {
    "Support chat": [0.35, 0.25, 0.25, 0.15],
    "High-stakes":  [0.70, 0.05, 0.10, 0.15],
}
for profile, weights in profiles.items():
    assert abs(sum(weights) - 1.0) < 1e-9
    ranked = sorted(
        ((sum(w * s for w, s in zip(weights, vals)), name) for name, vals in scores.items()),
        reverse=True,
    )
    print(f"\n{profile} ranking:")
    for sc, name in ranked:
        print(f"  {name}: {sc:.2f}")
```

## Where this shows up in LLMs

Many production systems avoid choosing a single model altogether. A router sends routine classification and short queries to a small tier while escalating ambiguous or high-value prompts to a larger tier. Re-running this scoring matrix whenever requirements or model capabilities shift keeps the stack balanced without guesswork.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "When is a candidate model Pareto-dominated by another candidate?",
      "options": [
        "When it costs more per output token than the median option",
        "When another model is at least as good on every criterion and strictly better on at least one",
        "When its quality score is below 4",
        "When it has a smaller context window"
      ],
      "answer": 1,
      "explain": "A dominated model loses under every valid set of positive weights, so you can drop it before deciding how to weight criteria. Losing on price or context alone is still a trade-off."
    },
    {
      "q": "In the worked example, why does Model S win for support chat while Model L wins for high-stakes review?",
      "options": [
        "Model S changed its pricing between workloads",
        "Task weights shifted from balanced speed and cost toward heavy emphasis on quality",
        "Model D was only added to the second table",
        "Model L had a higher privacy score in high-stakes review"
      ],
      "answer": 1,
      "explain": "The ratings stay fixed; raising quality weight from 0.35 to 0.70 moves Model L from 2.80 to 4.00 and drops Model S from 4.15 to 3.45."
    },
    {
      "q": "At 100,000 requests per month (500 input, 200 output tokens), how much more does Model L cost than Model S in the illustrative table?",
      "options": ["3 times more", "5 times more", "15 times more", "30 times more"],
      "answer": 2,
      "explain": "Model L costs $390.00 per month and Model S costs $26.00 per month, and 390 divided by 26 is 15. Three times is the ratio between Model L and Model M."
    },
    {
      "q": "Why should teams usually separate input and output token counts when estimating monthly cost?",
      "options": [
        "Output tokens are never billed",
        "Output tokens are usually priced several times higher than input tokens because decode is sequential",
        "Input tokens cannot be counted in advance",
        "Only output tokens use GPU memory"
      ],
      "answer": 1,
      "explain": "Using a single blended price hides the impact of verbose outputs. A prompt that generates 2,000 tokens costs much more than one that generates 200."
    }
  ]
}
```
