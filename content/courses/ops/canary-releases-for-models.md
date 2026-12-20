---
title: "Canary releases for models"
summary: "Roll a new model out to a small slice of live traffic, compare key metrics against the control, and promote or roll back safely."
---

Offline evaluations catch big mistakes, yet live traffic always carries surprises: rare phrasings, bursty loads, and unexpected client formats. Flipping 100% of users onto a new checkpoint at once turns every surprise into an outage. A canary release routes a small fraction of real requests to the candidate model first, watches it side by side with the stable control, and promotes only when the numbers hold.

Drag left and right in the sketch below to vary the canary traffic share from 1% to 25% over a window of 10,000 requests. Assume the control fails on 2.0% of requests and a buggy canary fails on 3.6%. Watch the cobalt z-score climb past the teal 1.96 rollback threshold as traffic grows, while the orange extra-error bar grows at the same time.

```p5
// @title Canary share: detection vs blast radius
// @height 340
// @caption Drag left and right to move the canary traffic share from 1% to 25%.
function sketch(p, size) {
  var share = 0.05;
  var N = 10000, p0 = 0.02, p1 = 0.036;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function stats(s) {
    var n1 = N * s;
    var n0 = N - n1;
    var pooled = (n0 * p0 + n1 * p1) / N;
    var se = Math.sqrt(pooled * (1 - pooled) * (1 / n0 + 1 / n1));
    var z = (p1 - p0) / se;
    var extra = (p1 - p0) * n1;
    return { n1: Math.round(n1), z: z, extra: extra };
  }

  function updateShare() {
    var L = 56, R = p.width - 56;
    share = p.constrain(p.map(p.mouseX, L, R, 0.01, 0.25), 0.01, 0.25);
  }

  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) { updateShare(); }
  };
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) { updateShare(); }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 56, T = 62, B = p.height - 50;
    function X(s) { return L + ((s - 0.01) / 0.24) * (R - L); }
    function YZ(z) { return B - (z / 5.0) * (B - T); }
    function YE(e) { return B - (e / 45.0) * (B - T); }

    // Grid lines
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 5; g++) { p.line(L, YZ(g), R, YZ(g)); }

    // Axes labels
    p.noStroke();
    p.textSize(13);
    p.fill(36, 70, 216);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 5; g++) { p.text(g, L - 8, YZ(g)); }
    p.fill(255, 79, 31);
    p.textAlign(p.LEFT, p.CENTER);
    for (var eg = 0; eg <= 45; eg += 15) { p.text(eg, R + 8, YE(eg)); }
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    var ticks = [0.01, 0.05, 0.10, 0.15, 0.20, 0.25];
    for (var t = 0; t < ticks.length; t++) { p.text(Math.round(ticks[t] * 100) + "%", X(ticks[t]), B + 8); }
    p.text("canary traffic share (N = 10,000 requests)", (L + R) / 2, B + 28);

    // Threshold z = 1.96
    p.stroke(14, 140, 122);
    p.strokeWeight(1.5);
    p.line(L, YZ(1.96), R, YZ(1.96));
    p.noStroke();
    p.fill(14, 140, 122);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("z = 1.96 gate", L + 6, YZ(1.96) - 4);

    // Cobalt curve: z-score
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.noFill();
    p.beginShape();
    for (var s = 0.01; s <= 0.2501; s += 0.005) { p.vertex(X(s), YZ(stats(s).z)); }
    p.endShape();

    // Signal curve: extra failed requests
    p.stroke(255, 79, 31);
    p.strokeWeight(2.5);
    p.noFill();
    p.beginShape();
    for (var s2 = 0.01; s2 <= 0.2501; s2 += 0.005) { p.vertex(X(s2), YE(stats(s2).extra)); }
    p.endShape();

    // Active share marker
    var cur = stats(share);
    var cx = X(share);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1.5);
    p.line(cx, T, cx, B);
    p.noStroke();
    p.fill(36, 70, 216);
    p.circle(cx, YZ(cur.z), 10);
    p.fill(255, 79, 31);
    p.circle(cx, YE(cur.extra), 10);

    // Top summary bar
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Share " + (share * 100).toFixed(1) + "%  (n1 = " + cur.n1 + ")", L, 16);
    p.fill(36, 70, 216);
    p.text("z = " + cur.z.toFixed(2) + (cur.z > 1.96 ? " (rollback)" : " (inconclusive)"), L, 36);
    p.fill(255, 79, 31);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("Extra errors: " + cur.extra.toFixed(1), R, 36);
  };
}
```

## The trade-off

Canary releases balance two opposing pressures. Send too little traffic to the candidate and you protect users, but random noise masks a real regression. Send too much traffic and you spot the regression fast, yet more users suffer before rollback fires.

Teams usually step through pre-set stages rather than jumping straight to full traffic:

| Stage | Traffic share | Typical purpose | Gate to move forward |
|---|---|---|---|
| Shadow | 0% user-facing (mirrored) | Check crashes, latency, and format parity | No runtime errors, latency within budget |
| Canary 1 | 1% to 5% | Catch obvious regressions with small blast radius | Hold window clean, no hard alerts |
| Canary 2 | 10% to 25% | Build statistical confidence on quality and cost | Metrics match or beat control |
| Full rollout | 100% | Retire previous version once warm | Keep rollback pointer active |

Notice the difference from a **blue-green** swap, which flips all traffic instantly between two identical environments. Blue-green gives fast rollback, while a canary limits how many users ever see a bad release.

## Blast radius and the z-test

For a window of $N$ total requests with canary share $p$, the canary serves $n_1 = N p$ requests and the control serves $n_0 = N - n_1$ requests. If the canary fails at rate $\hat{p}_1$ while the control fails at rate $\hat{p}_0$, the **extra failed requests** (blast radius above baseline) are:

$$
B = (\hat{p}_1 - \hat{p}_0) \cdot n_1
$$

To test whether the observed difference is unlikely to be random noise, compute the pooled failure rate $\hat{p}$ and the two-proportion z-score:

$$
\hat{p} = \frac{k_0 + k_1}{n_0 + n_1}, \qquad z = \frac{\hat{p}_1 - \hat{p}_0}{\sqrt{\hat{p}(1 - \hat{p})\left(\frac{1}{n_0} + \frac{1}{n_1}\right)}}
$$

Here $k_0$ and $k_1$ are the failed request counts for control and canary, and the denominator is the **standard error** of the difference. At a two-sided 5% significance level, a rollback rule fires when $\hat{p}_1 > \hat{p}_0$ and $z > 1.96$.

Checking $z$ continuously after every single request inflates false alarms. In practice, evaluate at pre-scheduled stage boundaries (or use sequential testing) so you do not stop a healthy rollout on a temporary fluke.

## The worked example

Consider an illustrative window of $N = 10{,}000$ requests where the control fails at $2.0\%$ and a faulty canary fails at about $3.6\%$. Compare four canary shares:

| Share | Control $n_0$ | Canary $n_1$ | Errors $(k_0, k_1)$ | Pooled $\hat{p}$ | Std error | $z$-score | Extra errors |
|---|---|---|---|---|---|---|---|
| 1% | 9,900 | 100 | (198, 4) | 0.0202 | 0.0141 | 1.415 | 2.0 |
| 5% | 9,500 | 500 | (190, 18) | 0.0208 | 0.0065 | 2.443 | 8.0 |
| 10% | 9,000 | 1,000 | (180, 36) | 0.0216 | 0.0048 | 3.302 | 16.0 |
| 25% | 7,500 | 2,500 | (150, 90) | 0.0240 | 0.0035 | 4.527 | 40.0 |

Walk through the 5% row step by step:

1. Sample sizes are $n_1 = 500$ and $n_0 = 9{,}500$. Observed error rates are $\hat{p}_1 = 18 / 500 = 0.036$ and $\hat{p}_0 = 190 / 9{,}500 = 0.020$.
2. Pooled error rate is $(190 + 18) / 10{,}000 = 0.0208$.
3. Standard error is $\sqrt{0.0208 \times 0.9792 \times (1/9{,}500 + 1/500)} = 0.0065$.
4. The z-score is $(0.036 - 0.020) / 0.0065 = 2.443$ (computed before rounding the standard error), which clears $1.96$ and triggers rollback.
5. Extra failed requests equal $(0.036 - 0.020) \times 500 = 8.0$.

Look at the 1% row too: rounding $100 \times 0.036$ to $4$ errors pushes the sample rate up to $0.040$, yet the standard error is so wide ($0.0141$) that $z = 1.415$ still falls short of $1.96$. It spares users (only $2.0$ extra errors), but you need a longer window before you can separate signal from noise.

## Code

This script reproduces every row in the worked example table.

```python
import math

N = 10000
control_rate = 0.020
canary_rate = 0.036

for share in (0.01, 0.05, 0.10, 0.25):
    n1 = int(round(N * share))
    n0 = N - n1
    k1 = int(round(n1 * canary_rate))
    k0 = int(round(n0 * control_rate))
    p1 = k1 / n1
    p0 = k0 / n0
    pooled = (k0 + k1) / (n0 + n1)
    se = math.sqrt(pooled * (1.0 - pooled) * (1.0 / n0 + 1.0 / n1))
    z = (p1 - p0) / se
    extra_errors = (p1 - p0) * n1
    print(
        f"share={share:.2f} n0={n0} n1={n1} k0={k0} k1={k1} "
        f"p0={p0:.3f} p1={p1:.3f} pooled={pooled:.4f} "
        f"se={se:.4f} z={z:.3f} extra_errors={extra_errors:.1f}"
    )
```

## Where this shows up in LLMs

Teams canary new model checkpoints, quantized weights, system prompts, and retrieval settings the same way. Because LLM regressions often appear as lower answer quality rather than HTTP 500 errors, canary gates track structured-output parse failures, refusal rates, time to first token, and user thumbs-down signals. Sticky routing by user or session hash keeps multi-turn conversations on one model so tone and style do not jump mid-chat.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does a shadow deployment precede a live canary for risky releases?",
      "options": [
        "Shadow traffic costs less GPU memory than a canary",
        "Shadow traffic automatically raises the z-score above 1.96",
        "Shadow deployments eliminate the need for offline evaluation",
        "Shadow mirrors real requests to test crashes, format, and latency without affecting user answers"
      ],
      "answer": 3,
      "explain": "Because shadow outputs are logged rather than returned to users, teams verify runtime stability and formatting before exposing any live traffic."
    },
    {
      "q": "In the worked example with N = 10,000, why did the 1% canary fail to cross z = 1.96 even though its observed error rate was 0.040?",
      "options": [
        "Its control error rate was higher than 0.040",
        "Only 100 canary requests gave a wide standard error (0.0141), leaving z at 1.415",
        "A 1% canary always has zero extra errors",
        "Pooled rate cannot be computed below 5%"
      ],
      "answer": 1,
      "explain": "Small sample sizes create wide uncertainty. With n1 = 100, the standard error is 0.0141, more than double the 0.0065 standard error at 5%, so the gap is not yet statistically distinct."
    },
    {
      "q": "In the worked example, how many extra failed requests occurred at a 25% canary share?",
      "options": [
        "8.0",
        "16.0",
        "40.0",
        "90.0"
      ],
      "answer": 2,
      "explain": "Extra errors equal (0.036 - 0.020) x 2,500 = 40.0. The value 90.0 is total canary errors, including the 50 baseline errors the control would also have produced."
    },
    {
      "q": "Why should multi-turn LLM chats use sticky routing during a canary release?",
      "options": [
        "To keep each user on one model version so replies stay consistent within a conversation",
        "To make every user hit the canary model simultaneously",
        "To avoid logging token counts",
        "To double the throughput of the KV cache"
      ],
      "answer": 0,
      "explain": "Hashing by user or session ID prevents a conversation from alternating between two models with different styles or formatting rules across turns."
    }
  ]
}
```
