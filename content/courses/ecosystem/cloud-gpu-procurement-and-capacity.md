---
title: "Cloud GPU procurement and capacity"
summary: "GPU capacity comes in reserved, on-demand, and preemptible tiers. A break-even calculation helps balance cost, availability, and interruption risk."
---

Buying GPU capacity is not like renting web servers. High-memory accelerators often face regional quotas, long delivery lead times, and strict interconnect rules when multiple hosts train together. Over-committing strands idle budgets, while relying only on elastic supply leaves a product exposed to stockouts when demand spikes.

Drag left and right in the sketch below to change the expected utilization of a reserved GPU (from 25% to 100%, illustrative rates). Watch the orange dot move along the effective cost curve and cross the horizontal on-demand line at the break-even utilization.

```p5
// @title Reserved GPU effective cost vs utilization
// @height 340
// @caption Drag left and right to change reserved utilization and inspect the break-even point.
function sketch(p, size) {
  var util = 0.65;
  var cOD = 4.0;
  var cRes = 2.6;
  var cSpot = 1.2;
  var yMax = 11;
  var uMin = 0.25;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    util = p.constrain(p.map(p.mouseX, 60, p.width - 28, uMin, 1.0), uMin, 1.0);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 60, R = p.width - 28, T = 30, B = p.height - 52;
    function X(u) { return L + ((u - uMin) / (1.0 - uMin)) * (R - L); }
    function Y(c) { return B - (Math.min(c, yMax) / yMax) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 10; g += 2) { p.line(L, Y(g), R, Y(g)); }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 10; g += 2) { p.text("$" + g, L - 8, Y(g)); }
    p.textAlign(p.CENTER, p.TOP);
    for (var uTick = 0.25; uTick <= 1.01; uTick += 0.25) {
      p.text(Math.round(uTick * 100) + "%", X(uTick), B + 8);
    }
    p.text("Reserved GPU utilization", (L + R) / 2, B + 28);

    // On-demand reference line
    p.stroke(110, 118, 129);
    p.strokeWeight(2);
    p.line(L, Y(cOD), R, Y(cOD));

    // Preemptible reference line
    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    p.line(L, Y(cSpot), R, Y(cSpot));

    // Reserved effective cost curve
    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    var px = X(uMin), py = Y(cRes / uMin);
    for (var u = uMin + 0.01; u <= 1.001; u += 0.01) {
      var nx = X(u), ny = Y(cRes / u);
      p.line(px, py, nx, ny);
      px = nx;
      py = ny;
    }

    // Break-even marker
    var uStar = cRes / cOD;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(X(uStar), Y(cOD), X(uStar), B);

    // Interactive dot
    var cEff = cRes / util;
    var mx = X(util), my = Y(cEff);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(mx, my, 12);

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    var verdict = cEff < cOD ? "cheaper than on-demand" : (cEff > cOD ? "costlier than on-demand" : "at break-even");
    p.text("Utilization: " + Math.round(util * 100) + "%  |  Effective reserved: $" + cEff.toFixed(2) + "/hr (" + verdict + ")", L + 8, T - 4);
    p.fill(110, 118, 129);
    p.text("On-demand: $4.00/hr (break-even at 65%)", R - 255, Y(cOD) - 18);
    p.fill(14, 140, 122);
    p.text("Preemptible: $1.20/hr (interruptible)", R - 225, Y(cSpot) - 18);
  };
}
```

## The idea

Cloud providers typically sell GPU capacity in three commercial tiers, each trading price against commitment and availability.

**Reserved capacity** exchanges a multi-month or multi-year commitment for a lower hourly rate and guaranteed allocation in a chosen region. You pay for every allocated hour whether a model is running or sitting idle. That works well for predictable baseline traffic or long training programs.

**On-demand capacity** bills only while an instance runs, with no long-term lock-in. It absorbs daytime traffic peaks and short experiments, though popular accelerator types can still hit regional stockouts or account quotas when demand surges across the market.

**Preemptible (spot) capacity** offers steep discounts using spare pool capacity. The provider can reclaim the machine with short notice whenever higher-priority demand arrives. That makes it a poor fit for live user traffic, but a strong fit for offline evaluation, batch embedding, or fault-tolerant training jobs that checkpoint progress regularly.

Beyond pricing tier, capacity planning must account for **topology** and **quotas**. Distributed training needs high-bandwidth interconnects within a single cluster zone, not isolated GPUs scattered across regions. Teams therefore request quota increases early, spread stateless inference replicas across multiple zones or regions when possible, and decide how much downtime their product can tolerate before committing budget.

## The formula

Suppose a reserved GPU costs $c_R$ per allocated hour, an on-demand GPU costs $c_O$ per running hour, and a preemptible GPU costs $c_S$ per billed hour. If a reserved GPU performs useful work during a fraction $u \in (0, 1]$ of its allocated hours, its effective cost per useful GPU-hour is:

$$
c_{\text{eff}} = \frac{c_R}{u}
$$

Setting $c_{\text{eff}} = c_O$ gives the **break-even utilization**:

$$
u^* = \frac{c_R}{c_O}
$$

Below $u^*$, paying for idle reserved hours costs more per unit of work than on-demand billing. For a mixed fleet delivering reserved hours $H_R$, on-demand hours $H_O$, and useful preemptible hours $H_S$ with an interruption rework factor $r \ge 1$ (extra billed hours spent restarting from checkpoints), total monthly spend is:

$$
C_{\text{total}} = c_R H_R + c_O H_O + c_S \cdot r \cdot H_S
$$

Here $H_R$ counts all allocated reserved hours, including idle ones, while $r \cdot H_S$ captures the billed time lost to evictions and recovery.

## The worked example

Use illustrative rates per GPU-hour (not vendor quotes): on-demand $c_O = \$4.00$, reserved $c_R = \$2.60$ (a 35% discount), and preemptible $c_S = \$1.20$ (a 70% discount). Assume a 30-day month has $720$ hours per GPU.

1. **Break-even utilization.** $u^* = 2.60 / 4.00 = 0.65$ (65.0%). At 50% utilization, a reserved GPU effectively costs $\$2.60 / 0.50 = \$5.20$ per useful hour, worse than on-demand. At 80% utilization, it drops to $\$3.25$ per useful hour.
2. **Fleet demand.** Imagine an AI product needing $10{,}000$ useful GPU-hours in a month, with a steady floor of 8 GPUs, daytime bursts above that floor, and $1{,}500$ hours of overnight batch jobs that tolerate restarts ($r = 1.15$).
3. **Comparing three procurement plans:**

| Plan | Allocated / billed hours | Monthly cost | Notes |
|---|---|---|---|
| All on-demand | 10,000 on-demand hrs | $40,000.00 | Flexible, but highest unit price and quota risk |
| Peak-sized reserved (20 GPUs) | 14,400 reserved hrs | $37,440.00 | 69.4% utilization; pays for idle valleys |
| Blended portfolio | 5,760 res + 2,740 OD + 1,725 spot | $28,006.00 | 8 steady GPUs reserved, bursts on-demand, batch spot |

In the blended plan, 8 reserved GPUs run $8 \times 720 = 5{,}760$ hours ($\$14{,}976.00$), on-demand covers $2{,}740$ peak hours ($\$10{,}960.00$), and preemptible capacity delivers $1{,}500$ useful hours while billing $1{,}500 \times 1.15 = 1{,}725$ hours ($\$2{,}070.00$). Total spend is $\$28{,}006.00$, an average of $\$2.801$ per useful GPU-hour. That saves $\$11{,}994.00$ (30.0%) versus all on-demand and $\$9{,}434.00$ (25.2%) versus peak-sized reservations.

## Code

This Python block reproduces the break-even curve points and the monthly fleet comparison.

```python
c_od = 4.00      # illustrative on-demand $/GPU-hr
c_res = 2.60     # illustrative reserved $/GPU-hr (35% discount)
c_spot = 1.20    # illustrative preemptible $/GPU-hr (70% discount)
hours_per_month = 720

breakeven_u = c_res / c_od
print("breakeven_u:", round(breakeven_u, 3), f"({round(breakeven_u * 100, 1)}%)")

for u in [0.40, 0.50, 0.65, 0.80, 1.00]:
    print(f"u={u:.2f}: reserved_eff=${round(c_res / u, 2):.2f}/hr")

useful_hours = 10000
cost_all_od = useful_hours * c_od

peak_gpus = 20
alloc_peak_res = peak_gpus * hours_per_month
util_peak_res = useful_hours / alloc_peak_res
cost_peak_res = alloc_peak_res * c_res

res_hours = 8 * hours_per_month
od_hours = 2740
spot_useful = 1500
rework_factor = 1.15
spot_billed = spot_useful * rework_factor

cost_res_part = res_hours * c_res
cost_od_part = od_hours * c_od
cost_spot_part = spot_billed * c_spot
cost_blended = cost_res_part + cost_od_part + cost_spot_part

print(f"all_on_demand: ${round(cost_all_od, 2):.2f}")
print(f"peak_reserved_20: alloc={alloc_peak_res}h, util={round(util_peak_res * 100, 1)}%, cost=${round(cost_peak_res, 2):.2f}")
print(f"blended: res=${cost_res_part:.2f}, od=${cost_od_part:.2f}, spot=${cost_spot_part:.2f}, total=${cost_blended:.2f}")
print(f"savings_vs_od: ${cost_all_od - cost_blended:.2f} ({round((cost_all_od - cost_blended) / cost_all_od * 100, 1)}%)")
print(f"savings_vs_peak_res: ${cost_peak_res - cost_blended:.2f} ({round((cost_peak_res - cost_blended) / cost_peak_res * 100, 1)}%)")
print(f"blended_avg_cost: ${round(cost_blended / useful_hours, 3):.3f}/useful hr")
```

## Where this shows up in LLMs

Large-scale LLM operators treat GPU capacity as a portfolio problem rather than a single purchasing choice. Steady production inference endpoints sit on reserved capacity so latency targets never depend on spot availability, daytime spikes spill into on-demand or secondary regions, and offline tasks such as synthetic dataset generation, embedding backfills, and checkpointed training sweeps run on preemptible pools. Pairing those tiers with accurate utilization tracking prevents idle reservations from quietly erasing discount gains.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example (reserved $2.60/hr, on-demand $4.00/hr), when does a reserved GPU become cheaper per useful hour than on-demand?",
      "options": [
        "Above 35.0% utilization",
        "Above 50.0% utilization",
        "Above 65.0% utilization",
        "Only at 100.0% utilization"
      ],
      "answer": 2,
      "explain": "Break-even utilization is c_R / c_O = 2.60 / 4.00 = 0.65 (65.0%). Using 35% confuses the discount percentage with the break-even utilization."
    },
    {
      "q": "If a reserved GPU at $2.60/hr is kept busy only 50% of the month, what is its effective cost per useful GPU-hour?",
      "options": [
        "$5.20/hr",
        "$2.60/hr",
        "$3.25/hr",
        "$1.30/hr"
      ],
      "answer": 0,
      "explain": "You still pay $2.60 for the idle half, so dividing $2.60 by 0.50 gives $5.20 per useful hour, more expensive than the $4.00/hr on-demand rate."
    },
    {
      "q": "Which factor is represented by r = 1.15 in the preemptible cost term of the blended fleet plan?",
      "options": [
        "A regional sales tax on cloud invoices",
        "Extra GPU memory reserved for model weights",
        "The discount given for multi-year contracts",
        "Extra billed hours lost to evictions and restarting from checkpoints"
      ],
      "answer": 3,
      "explain": "When a preemptible machine is reclaimed, work done since the last checkpoint must be repeated. Multiplying useful hours by r captures that overhead."
    },
    {
      "q": "Why does a multi-host LLM training job care about cluster zone and interconnect topology, not just total GPU count?",
      "options": [
        "Because spot pricing is disabled inside a single zone",
        "Because frequent gradient synchronization stalls if GPUs are split across slow cross-region links",
        "Because GPUs cannot run floating-point math across different zones",
        "Because Kubernetes only schedules CPU pods inside single zones"
      ],
      "answer": 1,
      "explain": "Distributed training exchanges large tensors every step, so splitting GPUs across high-latency links bottlenecks compute and wastes paid GPU hours."
    }
  ]
}
```
