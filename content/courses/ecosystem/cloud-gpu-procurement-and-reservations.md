---
title: "Cloud GPU procurement and reservations"
summary: "Size GPU reservations using upfront amortization, marginal slot utilization, and the gap between discount commitments and hardware holds."
---

An earlier lesson compared reserved, on-demand, and preemptible GPU pricing using one fleet average. Real procurement gets trickier when you sign a specific contract: how many GPUs should you reserve, how long should the term be, and does a discount commitment actually guarantee hardware in a shortage?

Drag up and down in the sketch below to move the reserved GPU count $R$ from 0 to 18 across a monthly load duration curve (illustrative 720-hour month). Blue shows busy reserved hours, orange shows idle reserved waste, and teal shows on-demand bursts above the reservation line.

```p5
// @title Load duration curve and reservation sizing
// @height 340
// @caption Drag up and down to change reserved GPU count R and watch monthly cost.
function sketch(p, size) {
  var R = 6;
  var cRes = 2.60;
  var cOD = 4.00;
  var maxG = 18;
  var totalH = 720;
  // Disjoint hourly tiers sorted highest to lowest demand:
  // 144h at 18 GPUs, 216h at 12 GPUs, 360h at 6 GPUs
  var tiers = [
    { h: 144, g: 18 },
    { h: 216, g: 12 },
    { h: 360, g: 6 }
  ];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    var T = 56, B = p.height - 54;
    R = Math.round(p.constrain(p.map(p.mouseY, B, T, 0, maxG), 0, maxG));
  };
  function monthlyCost(resCount) {
    var resCost = resCount * totalH * cRes;
    var odHrs = 0;
    for (var i = 0; i < tiers.length; i++) {
      odHrs += tiers[i].h * Math.max(0, tiers[i].g - resCount);
    }
    return resCost + odHrs * cOD;
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, Rpx = p.width - 24, T = 56, B = p.height - 54;
    function X(h) { return L + (h / totalH) * (Rpx - L); }
    function Y(g) { return B - (g / maxG) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var gTick = 0; gTick <= maxG; gTick += 6) {
      p.line(L, Y(gTick), Rpx, Y(gTick));
    }

    var hCur = 0;
    for (var i = 0; i < tiers.length; i++) {
      var x0 = X(hCur), x1 = X(hCur + tiers[i].h);
      var d = tiers[i].g;
      var used = Math.min(R, d);
      if (used > 0) {
        p.noStroke();
        p.fill(36, 70, 216);
        p.rect(x0, Y(used), x1 - x0, B - Y(used));
      }
      if (R > d) {
        p.noStroke();
        p.fill(255, 79, 31);
        p.rect(x0, Y(R), x1 - x0, Y(d) - Y(R));
      }
      if (d > R) {
        p.noStroke();
        p.fill(14, 140, 122);
        p.rect(x0, Y(d), x1 - x0, Y(R) - Y(d));
      }
      hCur += tiers[i].h;
    }

    p.stroke(20, 24, 31);
    p.strokeWeight(2);
    p.line(L, Y(R), Rpx, Y(R));
    p.strokeWeight(1);
    p.line(L, B, Rpx, B);
    p.line(L, T, L, B);

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (gTick = 0; gTick <= maxG; gTick += 6) {
      p.text(gTick, L - 8, Y(gTick));
    }
    p.textAlign(p.CENTER, p.TOP);
    for (var hTick = 0; hTick <= totalH; hTick += 180) {
      p.text(hTick + "h", X(hTick), B + 8);
    }
    p.text("Sorted hours in a 720-hour month (load duration curve)", (L + Rpx) / 2, B + 28);

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    var cost = monthlyCost(R);
    p.text("Reserved R = " + R + " GPUs  |  Monthly cost: $" + Math.round(cost).toLocaleString(), L, 12);
    p.fill(36, 70, 216);
    p.text("Blue: used reserved", L, 32);
    p.fill(255, 79, 31);
    p.text("Orange: idle reserved", L + 145, 32);
    p.fill(14, 140, 122);
    p.text("Teal: on-demand", L + 305, 32);
  };
}
```

## The idea

Cloud GPU reservations bundle two distinct concepts that buyers often confuse: **price discounts** and **physical capacity holds**.

A **financial savings commitment** discounts your hourly bill in exchange for promising a minimum spend over one or three years. It protects your budget, not your supply. During a regional accelerator shortage, a discounted account can still fail to launch a machine.

A **capacity reservation** asks the provider to hold specific GPU hardware in a specific zone for your account. You pay whether instances run or sit empty, and hardware is normally locked to one chip family and zone so the provider can keep physical hosts available.

Payment structure also shapes risk. No-upfront contracts keep cash flexible with a smaller discount. Partial- or all-upfront contracts lower the effective hourly rate further, but tie up capital and deepen **obsolescence risk**: newer GPU generations can cut cost per token before a three-year contract expires.

Finally, sizing a reservation by *average* demand is a common mistake. What matters is the **marginal utilization** of the very next GPU slot you add.

## The formula

For a reservation with upfront payment $U$ spread across a term of $T$ hours plus a recurring hourly fee $h$, the amortized reserved rate per GPU-hour is:

$$
c_R = \frac{U}{T} + h
$$

Sort a month's demand from highest to lowest to form a **load duration curve**, where $u(k)$ is the fraction of hours needing at least $k$ GPUs. Adding the $k$-th reserved GPU saves money over on-demand rate $c_O$ only when:

$$
u(k) \ge \frac{c_R}{c_O}
$$

The optimal reservation count $R^*$ is the largest $k$ that satisfies that inequality.

## The worked example

All rates and demand tiers below are illustrative planning figures. Assume on-demand costs $c_O = \$4.00$ per GPU-hour.

Compare two partial-upfront contracts. A 1-year contract ($T = 8{,}760$ hours) with $U = \$6{,}570.00$ upfront and $h = \$1.85$ per hour amortizes to $c_R = \$2.60$ per hour (a $35.0\%$ discount). A 3-year contract ($T = 26{,}280$ hours) with $U = \$18{,}396.00$ upfront and $h = \$1.30$ per hour amortizes to $\$2.00$ per hour (a $50.0\%$ discount, $\$52{,}560.00$ over three years). If a new chip cuts on-demand rates to $\$2.80$ in year 3 (a 3-year average of $\$3.60$, or $\$94{,}608.00$ total), an always-busy 3-year reservation still saves money. If your team migrates half its load off that old chip in year 3, effective cost rises to $\$2.40$ per hour, shrinking the margin sharply.

Now size a 1-year reservation ($c_R = \$2.60$, break-even $u^* = 2.60 / 4.00 = 0.650$) against a 720-hour month: 360 hours at 6 GPUs (nights and weekends), 216 hours at 12 GPUs (business days), and 144 hours at 18 GPUs (peaks). Total demand is $7{,}344$ GPU-hours, so average demand is $10.2$ GPUs.

| Reserved count $R$ | Reserved cost | On-demand hours | On-demand cost | Avg reserved util | Total cost |
|---|---|---|---|---|---|
| 0 | $0.00 | 7,344 | $29,376.00 | 0.0% | $29,376.00 |
| 6 | $11,232.00 | 3,024 | $12,096.00 | 100.0% | $23,328.00 |
| 9 | $16,848.00 | 1,944 | $7,776.00 | 83.3% | $24,624.00 |
| 12 | $22,464.00 | 864 | $3,456.00 | 75.0% | $25,920.00 |
| 15 | $28,080.00 | 432 | $1,728.00 | 64.0% | $29,808.00 |
| 18 | $33,696.00 | 0 | $0.00 | 56.7% | $33,696.00 |

Reserving 6 GPUs minimizes cost at $\$23{,}328.00$, saving $\$6{,}048.00$ ($20.6\%$) versus all on-demand. Slot 6 is busy $720$ hours ($u = 1.000 \ge 0.650$), while slot 7 is busy only $360$ hours ($u = 0.500 < 0.650$). Notice the trap at $R = 12$: *average* reserved utilization looks healthy at $75.0\%$, yet reserving those extra 6 GPUs adds $\$2{,}592.00$ in waste because the marginal slots sit idle half the month.

## Code

This script reproduces the upfront amortization, obsolescence sensitivity, marginal slot test, and monthly cost table.

```python
hours_per_month = 720
c_od = 4.00

term_1y, up_1y, h_1y = 365 * 24, 6570.0, 1.85
term_3y, up_3y, h_3y = 3 * 365 * 24, 18396.0, 1.30
eff_1y = up_1y / term_1y + h_1y
eff_3y = up_3y / term_3y + h_3y
print(f"eff_1y=${round(eff_1y, 2):.2f}/hr ({round((1 - eff_1y / c_od) * 100, 1)}% off)")
print(f"eff_3y=${round(eff_3y, 2):.2f}/hr ({round((1 - eff_3y / c_od) * 100, 1)}% off)")

od_3y_avg = (2 * 4.00 + 1 * 2.80) / 3
res_util_3y = (2 * 1.0 + 1 * 0.5) / 3
print(f"od_3y_avg=${round(od_3y_avg, 2):.2f}/hr, 3y_res=${round(eff_3y * term_3y, 2):.2f}, 3y_od=${round(od_3y_avg * term_3y, 2):.2f}")
print(f"eff_3y_at_50pct_yr3=${round(eff_3y / res_util_3y, 2):.2f}/hr")

buckets = [(360, 6), (216, 12), (144, 18)]
total_gh = sum(h * g for h, g in buckets)
print(f"total_gpu_hours={total_gh}, avg_gpus={round(total_gh / hours_per_month, 2)}")

be_u = eff_1y / c_od
print("breakeven_u:", round(be_u, 3))
for slot in [6, 7, 12, 13, 18]:
    hrs = sum(h for h, g in buckets if g >= slot)
    u = hrs / hours_per_month
    print(f"slot {slot:2d}: {hrs}h, u={round(u, 3)}, keep={'yes' if u >= be_u else 'no'}")

for R in [0, 6, 9, 12, 15, 18]:
    res_cost = R * hours_per_month * eff_1y
    od_hrs = sum(h * max(0, g - R) for h, g in buckets)
    od_cost = od_hrs * c_od
    used_res = sum(h * min(R, g) for h, g in buckets)
    util = (used_res / (R * hours_per_month) * 100) if R > 0 else 0.0
    print(f"R={R:2d}: res=${res_cost:.2f}, od_hrs={od_hrs}, od=${od_cost:.2f}, util={round(util, 1)}%, total=${res_cost + od_cost:.2f}")
```

## Where this shows up in LLMs

Training teams rely on zone-locked capacity reservations so multi-node jobs have guaranteed co-located hosts with fast interconnects. Inference teams often mix a smaller 1-year capacity reservation for steady baseline traffic with elastic on-demand bursts, avoiding heavy 3-year lock-in because newer accelerators and quantization methods regularly cut serving cost per million tokens.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "How does a financial savings commitment differ from a capacity reservation?",
      "options": [
        "A savings commitment always guarantees GPUs in every zone",
        "A capacity reservation is only available on preemptible hardware",
        "A savings commitment lowers your price without holding physical hardware during a shortage",
        "They are identical terms for the same contract"
      ],
      "answer": 2,
      "explain": "Financial commitments exchange spend guarantees for hourly discounts, whereas capacity reservations actually hold physical GPU hosts in a chosen zone."
    },
    {
      "q": "In the worked example, why is R = 6 cheaper than R = 12 even though R = 12 has 75.0% average reserved utilization?",
      "options": [
        "Because slots 7 through 12 are each busy only 50.0% of the month, below the 65.0% break-even threshold",
        "Because on-demand capacity is free above 6 GPUs",
        "Because the 1-year contract doubles its hourly rate above 10 GPUs",
        "Because average utilization must exceed 95.0% to beat on-demand"
      ],
      "answer": 0,
      "explain": "Average utilization hides the idle slots at the top of the reservation. Each marginal slot from 7 to 12 runs 360 of 720 hours (0.500), which costs more reserved than on-demand."
    },
    {
      "q": "What is the amortized hourly rate of a 1-year (8,760-hour) reservation with $6,570.00 upfront and $1.85 per hour recurring?",
      "options": [
        "$1.85 per hour",
        "$2.00 per hour",
        "$3.10 per hour",
        "$2.60 per hour"
      ],
      "answer": 3,
      "explain": "Dividing $6,570.00 by 8,760 hours gives $0.75 per hour upfront. Adding the $1.85 recurring charge yields $2.60 per hour."
    },
    {
      "q": "Why do LLM inference teams often prefer 1-year terms over 3-year terms?",
      "options": [
        "Because 1-year terms always offer a larger percentage discount than 3-year terms",
        "Because newer GPU generations and quantization advances can shift workloads before year 3 finishes",
        "Because inference traffic cannot use reserved instances",
        "Because 3-year terms prohibit monitoring utilization"
      ],
      "answer": 1,
      "explain": "Three-year contracts offer steeper discounts, yet rapid hardware turnover creates obsolescence risk if your team migrates to faster, cheaper chips before the term ends."
    }
  ]
}
```
