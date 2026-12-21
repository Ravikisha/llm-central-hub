---
title: "Research direction: energy-aware scheduling"
summary: "Energy-aware LLM scheduling coordinates request deferral, clock scaling, and grid carbon intensity so batch jobs cut emissions without violating deadlines."
---

Single-GPU clock caps and batching cut energy per token inside one forward pass, yet real serving clusters also make decisions across *time*. Interactive requests demand fast replies now, while batch evaluations, document indexing, and offline summaries can wait minutes or hours. **Energy-aware scheduling** decides *when* each job runs and *at what clock speed* so total energy and carbon fall without missing latency targets.

Drag left and right across the chart below to vary the **batch deferral limit $D$** from $0$ to $4$ slots (2 hours per slot) under the marginal-$\text{CO}_2$ DVFS scheduler. Blue bars show interactive load, teal bars show scheduled batch load, orange bars mark heavy slots ($f \ge 0.85$), and the dark line traces illustrative grid carbon intensity.

```p5
// @title Marginal-CO2 schedule across 12 two-hour slots
// @height 340
// @caption Drag left and right to change max batch deferral D from 0 to 4 slots and watch energy and carbon shift.
function sketch(p, size) {
  var D = 3;
  var wInt = [25, 20, 22, 35, 45, 48, 50, 52, 60, 58, 42, 30];
  var wBat = [20, 25, 30, 30, 25, 25, 20, 20, 20, 15, 15, 15];
  var carbon = [260, 200, 140, 120, 100, 110, 160, 280, 460, 480, 420, 260];
  var cap = 100, pStatic = 80, pDyn = 320, gamma = 2.5, fMin = 0.5, slotH = 2.0;
  function dvfsCo2(load, ci) {
    var f = Math.max(fMin, Math.min(1.0, load / cap));
    var af = load / (cap * f);
    var pAct = pStatic + pDyn * Math.pow(f, gamma);
    var pAvg = af * pAct + (1 - af) * pStatic;
    return { wh: pAvg * slotH, co2: (pAvg * slotH / 1000) * ci, f: f };
  }
  function schedule(maxD) {
    var loads = wInt.slice();
    var batAdd = [];
    var t, s;
    for (t = 0; t < 12; t++) batAdd.push(0);
    for (t = 0; t < 12; t++) {
      var end = Math.min(12, t + maxD + 1);
      var bestS = t, bestM = 1e9;
      for (s = t; s < end; s++) {
        if (loads[s] + wBat[t] <= cap) {
          var marg = dvfsCo2(loads[s] + wBat[t], carbon[s]).co2 - dvfsCo2(loads[s], carbon[s]).co2;
          if (marg < bestM) { bestM = marg; bestS = s; }
        }
      }
      loads[bestS] += wBat[t];
      batAdd[bestS] += wBat[t];
    }
    var totWh = 0, totCo2 = 0;
    for (t = 0; t < 12; t++) {
      var r = dvfsCo2(loads[t], carbon[t]);
      totWh += r.wh;
      totCo2 += r.co2;
    }
    return { loads: loads, batAdd: batAdd, wh: totWh, co2: totCo2 };
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width) {
      D = p.constrain(Math.round(p.map(p.mouseX, 36, p.width - 30, 0, 4)), 0, 4);
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var res = schedule(D);
    var left = 52, right = p.width - 28, top = 52, bottom = p.height - 54;
    function yLoad(v) { return bottom - (v / 110) * (bottom - top); }
    function yCI(c) { return bottom - (c / 520) * (bottom - top); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    var g;
    for (g = 0; g <= 100; g += 25) { p.line(left, yLoad(g), right, yLoad(g)); }
    var slotW = (right - left) / 12;
    var barW = slotW * 0.62;
    var i;
    for (i = 0; i < 12; i++) {
      var cx = left + slotW * (i + 0.5);
      var yI = yLoad(wInt[i]);
      var yT = yLoad(res.loads[i]);
      p.noStroke();
      p.fill(36, 70, 216);
      p.rect(cx - barW / 2, yI, barW, bottom - yI);
      p.fill(res.loads[i] >= 85 ? p.color(255, 79, 31) : p.color(14, 140, 122));
      p.rect(cx - barW / 2, yT, barW, yI - yT);
      p.fill(110, 118, 129);
      p.textSize(13);
      p.textAlign(p.CENTER, p.TOP);
      p.text("S" + i, cx, bottom + 6);
    }
    p.stroke(20, 24, 31);
    p.strokeWeight(2);
    p.noFill();
    p.beginShape();
    for (i = 0; i < 12; i++) {
      p.vertex(left + slotW * (i + 0.5), yCI(carbon[i]));
    }
    p.endShape();
    p.line(left, bottom, right, bottom);
    p.line(left, top, left, bottom);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 100; g += 25) { p.text(g, left - 8, yLoad(g)); }
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Defer D = " + D + " slots   Energy: " + Math.round(res.wh) + " Wh", left, 14);
    p.fill(14, 140, 122);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("Carbon: " + res.co2.toFixed(1) + " gCO2", right, 14);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    p.text("Dark line: grid carbon intensity (gCO2/kWh, peaks at S8-S10)", (left + right) / 2, bottom + 28);
  };
}
```

## Existing work and established algorithms

This section distinguishes **published results** from **proposed ideas** and **unverified hypotheses**.

**Published results.** Two foundational ideas underpin energy-aware scheduling. First, the roofline model (Williams, Waterman, and Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures", 2009) shows why under-utilized servers waste static power while doing little arithmetic. Second, classical dynamic voltage and frequency scaling (DVFS) exploits the super-linear relation between clock frequency and CMOS dynamic power: stretching a job to just meet its deadline burns far less energy than running at peak speed and sitting idle.

Three scheduling levers are widely used in datacenter clusters:

- **Slack-based slowdown**, which lowers clocks on nodes with spare time before a deadline instead of racing to idle.
- **Temporal load shifting**, which delays flexible batch queues away from high-carbon or peak-tariff windows.
- **Consolidation and sleep states**, which pack light traffic onto fewer active nodes so unused machines draw minimal idle power.

## Open problems and hypotheses

A common pitfall treats grid carbon intensity and hardware power as separate knobs. Shifting work into a clean hour looks smart on paper, yet packing too many jobs into one slot forces clocks back up onto the steep end of the power curve, erasing the carbon win.

- **Proposed idea (unverified hypothesis):** Replacing grid-intensity-only placement with marginal-$\text{CO}_2$ admission control (charging each incoming batch job the actual power-curve jump it triggers) could outperform both static DVFS and greedy carbon shifting across fluctuating traffic traces.
- **Proposed idea (unverified hypothesis):** Coupling predicted output length with queue deadlines could let routers co-schedule short interactive queries alongside elastic batch prefills without triggering sudden power caps.
- **Open problem:** Multi-tenant clusters lack accurate, low-overhead forecasting for both arrival bursts and hourly marginal grid emissions, making reliable online deferral guarantees difficult.

## The formula

For a time slot $t$ of duration $\Delta h$ hours carrying normalized load $w_t \in [0, C_{\text{slot}}]$ at scaled clock $f_t \in [f_{\min}, 1]$, let $a_t = w_t / (C_{\text{slot}} f_t)$ be the active fraction of the slot. Under an illustrative CMOS power model with static power $P_{\text{static}}$, peak dynamic power $P_{\text{dyn}}$, and frequency exponent $\gamma$:

$$
P_{\text{avg}}(w_t, f_t) = P_{\text{static}} + a_t \, P_{\text{dyn}} \, f_t^{\gamma}, \qquad E_t = P_{\text{avg}}(w_t, f_t) \cdot \Delta h, \qquad G_t = \frac{E_t}{1000} \cdot c_t
$$

Here $E_t$ is energy in watt-hours (Wh), $c_t$ is grid carbon intensity in $\text{gCO}_2/\text{kWh}$, and $G_t$ is emitted carbon in $\text{gCO}_2$. A marginal-$\text{CO}_2$ scheduler assigns an arriving batch job of size $u$ to the feasible deadline slot $s$ that minimizes $G_s(w_s + u) - G_s(w_s)$.

## The worked example

The numbers below are illustrative for one node across $12$ two-hour slots ($\Delta h = 2.0$, capacity $C_{\text{slot}} = 100$ units, $P_{\text{static}} = 80$ W, $P_{\text{dyn}} = 320$ W, $\gamma = 2.5$, $f_{\min} = 0.5$, max batch deferral $D = 3$ slots). Grid carbon intensity dips to $100$ $\text{gCO}_2/\text{kWh}$ midday (slot 4) and spikes to $480$ in the evening (slot 9).

| Policy | Energy (Wh) | Carbon ($\text{gCO}_2$) | Peak power (W) | Avg batch delay |
|---|---|---|---|---|
| 1. Immediate peak ($f=1.0$) | 6,700.8 | 1,692.2 | 400.0 | 0.00 slots |
| 2. In-slot DVFS (no defer) | 4,480.7 (-33.1%) | 1,148.8 (-32.1%) | 263.2 | 0.00 slots |
| 3. Greedy carbon defer + DVFS | 5,359.1 (-20.0%) | 1,223.2 (-27.7%) | 400.0 | 1.75 slots |
| 4. Marginal-$\text{CO}_2$ defer + DVFS | 4,781.5 (-28.6%) | 1,129.7 (-33.2%) | 361.5 | 1.21 slots |

Notice the surprising trap between Policies 2 and 3. Greedy carbon shifting packs batch jobs into the lowest-carbon slots (`S4` and `S6` hit load `100`), driving clocks back to `1.0` and triggering the steep $f^{2.5}$ penalty. Policy 3 actually emits **74.4 $\text{gCO}_2$ more** and burns **878.4 Wh more** than simple in-slot DVFS with zero deferral! Accounting for the convex power curve in Policy 4 smooths peaks (`S4` stays at `75`, `S5` at `73`), cuts average batch delay from `1.75` to `1.21` slots, and achieves the lowest carbon total (`1,129.7` $\text{gCO}_2$, beating Policy 2 by `19.1` $\text{gCO}_2$). Policy 2 still wins on minimum energy (`4,480.7` Wh) and minimum peak power (`263.2` W).

## Code

This script reproduces every row in the table above.

```python
import numpy as np

slot_hours, cap, p_static, p_dyn, gamma, f_min, max_defer = 2.0, 100.0, 80.0, 320.0, 2.5, 0.5, 3
w_int = np.array([25, 20, 22, 35, 45, 48, 50, 52, 60, 58, 42, 30], dtype=float)
w_bat = np.array([20, 25, 30, 30, 25, 25, 20, 20, 20, 15, 15, 15], dtype=float)
carbon = np.array([260, 200, 140, 120, 100, 110, 160, 280, 460, 480, 420, 260], dtype=float)

def slot_energy_wh(load, freq):
    af = load / (cap * freq)
    p_act = p_static + p_dyn * (freq ** gamma)
    p_avg = af * p_act + (1.0 - af) * p_static
    return p_avg * slot_hours, p_act

def dvfs_co2(load, ci):
    wh, _ = slot_energy_wh(load, float(np.clip(load / cap, f_min, 1.0)))
    return (wh / 1000.0) * ci

def report(loads, freqs, name, delays=None):
    wh = np.array([slot_energy_wh(l, f)[0] for l, f in zip(loads, freqs)])
    pk = max(slot_energy_wh(l, f)[1] for l, f in zip(loads, freqs))
    co2 = float(((wh / 1000.0) * carbon).sum())
    avg_d = 0.0 if delays is None else float(np.average(delays, weights=w_bat))
    print(f"{name}: {wh.sum():.1f} Wh, {co2:.1f} gCO2, peak={pk:.1f} W, delay={avg_d:.2f}")
    return float(wh.sum()), co2

e1, c1 = report(w_int + w_bat, np.ones(12), "P1 peak")
e2, c2 = report(w_int + w_bat, np.clip((w_int + w_bat) / cap, f_min, 1.0), "P2 in-slot DVFS")

l3, d3 = w_int.copy(), np.zeros(12, dtype=int)
for t in range(12):
    feas = [s for s in range(t, min(12, t + max_defer + 1)) if l3[s] + w_bat[t] <= cap]
    s = min(feas, key=lambda x: (carbon[x], x))
    l3[s] += w_bat[t]; d3[t] = s - t
e3, c3 = report(l3, np.clip(l3 / cap, f_min, 1.0), "P3 greedy carbon", d3)

l4, d4 = w_int.copy(), np.zeros(12, dtype=int)
for t in range(12):
    feas = [s for s in range(t, min(12, t + max_defer + 1)) if l4[s] + w_bat[t] <= cap]
    s = min(feas, key=lambda x: (dvfs_co2(l4[x] + w_bat[t], carbon[x]) - dvfs_co2(l4[x], carbon[x]), x))
    l4[s] += w_bat[t]; d4[t] = s - t
e4, c4 = report(l4, np.clip(l4 / cap, f_min, 1.0), "P4 marginal-CO2", d4)

for lbl, e, c in [("P2", e2, c2), ("P3", e3, c3), ("P4", e4, c4)]:
    print(f"  {lbl} vs P1: {(1-e/e1)*100:.1f}% energy saved, {(1-c/c1)*100:.1f}% carbon saved")
```

## Implementation, benchmarks, and reproducibility

Reproducible scheduling studies replay anonymized production arrival traces alongside real hourly marginal carbon feeds. Always report **total energy (kWh)**, **total $\text{gCO}_2$**, **peak power draw (W)**, **interactive p95 latency**, and **batch deadline miss rate** together, because improving one metric often worsens another. Include the node idle power floor and thermal warmup state so race-to-idle and slowdown policies face a fair comparison.

## Where this shows up in LLMs

Large LLM platforms run interactive chat alongside massive offline pipelines such as synthetic data generation, document embedding, and nightly evaluation suites. Separating strict-SLA requests from elastic queues lets cluster schedulers keep clocks smooth, cap facility power during evening peaks, and shift flexible GPU hours into cleaner grid windows.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why did greedy carbon shifting (Policy 3) emit more CO2 than in-slot DVFS with zero deferral (Policy 2)?",
      "options": [
        "It packed batch jobs into the cleanest slots, forcing clock speeds back to 1.0 and triggering the steep f^2.5 power penalty",
        "It missed every batch deadline",
        "Static idle power doubled in clean slots",
        "DVFS was turned off inside Policy 3"
      ],
      "answer": 0,
      "explain": "Policy 3 ignored the convex power cost of stacking load into one slot. Pushing S4 and S6 to load 100 raised dynamic power sharply enough to erase the benefit of lower grid carbon intensity."
    },
    {
      "q": "Which policy in the worked example achieved the lowest total energy and lowest peak power draw?",
      "options": [
        "Policy 1 (immediate peak)",
        "Policy 2 (in-slot DVFS, no deferral)",
        "Policy 3 (greedy carbon defer)",
        "Policy 4 (marginal-CO2 defer)"
      ],
      "answer": 1,
      "explain": "Policy 2 smoothed clocks across every slot without concentrating batch jobs, reaching 4,480.7 Wh and 263.2 W peak. Policy 4 achieved the lowest carbon (1,129.7 gCO2), not the lowest energy."
    },
    {
      "q": "What does a marginal-CO2 scheduler compute before assigning a batch job of size u to candidate slot s?",
      "options": [
        "Only the grid carbon intensity c_s",
        "The number of interactive users online yesterday",
        "The change in slot emissions G_s(w_s + u) - G_s(w_s), capturing both carbon intensity and the extra clock-speed power",
        "The token vocabulary size of the model"
      ],
      "answer": 2,
      "explain": "Evaluating the marginal jump incorporates both how dirty slot s is and how steeply its power rises when load grows from w_s to w_s + u."
    },
    {
      "q": "Which statement in this lesson is an unverified hypothesis rather than an established result?",
      "options": [
        "Dynamic voltage and frequency scaling lowers power by slowing clocks when slack exists",
        "Under-utilized servers still draw static idle power",
        "Temporal shifting moves flexible batch queues away from peak windows",
        "Co-scheduling predicted output lengths with elastic batch prefills prevents sudden power-cap triggers"
      ],
      "answer": 3,
      "explain": "Length-aware co-scheduling against power caps is presented explicitly as a proposed idea, whereas DVFS, static idle draw, and temporal shifting are established concepts."
    }
  ]
}
```
