---
title: "Research ethics and open-source release"
summary: "Decide what to release from an ML project by weighing dual-use risk, data consent, license terms, and staged access rules."
---

Publishing a paper used to mean sharing text and a few plots. Today, a language model release can include training code, evaluation scripts, datasets, and pretrained weights. Once weights are public, you cannot recall them or take back a flawed sample from the web. Responsible release means deciding *what* to share, *how* to document it, and *when* to widen access.

Drag left and right in the sketch below to change the mitigation credit $m$ (from 0.0 to 3.0) for an illustrative fine-tuned medical QA model after data scrubbing and license cleanup. Watch its net risk score cross the 3.0 boundary between gated release and full open release, and compare it against two other illustrative artifacts.

```p5
// @title Release risk score and tier cutoffs
// @height 340
// @caption Drag left and right to change the mitigation credit m for the cleaned medical QA model.
function sketch(p, size) {
  var m = 1.0;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    m = p.constrain(p.map(p.mouseX, 130, p.width - 36, 0, 3), 0, 3);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 148, R = p.width - 34, T = 62, B = p.height - 62;
    function X(val) { return L + (val / 10) * (R - L); }

    var cleaned = Math.max(0, 4.3 - m);
    var rows = [
      { label: "Eval suite", val: 0.5, active: false },
      { label: "Med QA (mitigated)", val: cleaned, active: true },
      { label: "Med QA (raw)", val: 6.6, active: false },
      { label: "Exploit LM", val: 6.5, active: false }
    ];

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 10; g += 2) {
      p.line(X(g), T - 8, X(g), B);
    }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);

    // Illustrative tier lines at 3.0 and 6.0
    p.stroke(14, 140, 122);
    p.strokeWeight(1.5);
    p.line(X(3), T - 12, X(3), B + 4);
    p.stroke(255, 79, 31);
    p.line(X(6), T - 12, X(6), B + 4);

    var step = (B - T) / rows.length;
    for (var i = 0; i < rows.length; i++) {
      var y = T + i * step + 10;
      var h = step - 20;
      p.noStroke();
      if (rows[i].active) {
        p.fill(255, 79, 31);
      } else if (rows[i].val < 3) {
        p.fill(14, 140, 122);
      } else {
        p.fill(36, 70, 216);
      }
      p.rect(L, y, Math.max(2, X(rows[i].val) - L), h, 3);
      p.fill(20, 24, 31);
      p.textSize(13);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(rows[i].label, L - 10, y + h / 2);
      p.textAlign(p.LEFT, p.CENTER);
      p.text(rows[i].val.toFixed(1), X(rows[i].val) + 6, y + h / 2);
    }

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.CENTER, p.TOP);
    for (g = 0; g <= 10; g += 2) { p.text(g, X(g), B + 10); }
    p.text("illustrative risk score (0 to 10)", (L + R) / 2, B + 28);

    p.textAlign(p.LEFT, p.BOTTOM);
    p.fill(14, 140, 122);
    p.text("open < 3", X(3) - 24, T - 16);
    p.fill(255, 79, 31);
    p.text("hold >= 6", X(6) - 26, T - 16);

    var tierName = cleaned < 3 ? "full open" : (cleaned < 6 ? "gated" : "hold back");
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("m = " + m.toFixed(2) + "   med QA net risk: " + cleaned.toFixed(2) + " (" + tierName + ")", L, 12);
  };
}
```

## The idea

Open science and safety are not opposites, but they pull in different directions on irreversible artifacts. Sharing code, evaluation suites, and training recipes speeds up replication and helps independent teams catch bugs. Sharing capable weights carries **dual-use risk**: the same model that summarizes software flaws for defenders can assist attackers.

Think of release along four practical checks:

- **Staged access.** Instead of a binary choice between fully private and fully public, teams use tiers: full open release, gated access (requiring a signed research agreement), or a monitored API while holding weights back. Releasing code and safety evaluations first preserves transparency without irreversible distribution.
- **Data consent and privacy.** Publicly accessible text is not the same as permission to redistribute it. Before sharing data or weights, strip personally identifiable information (PII), respect opt-out signals, and document what remains.
- **License compatibility.** A permissive software license such as MIT or Apache 2.0 covers your code, not automatically your training corpus or model weights. Share-alike or non-commercial clauses on upstream datasets can restrict how derived checkpoints may be redistributed.
- **Documentation and credit.** Record dataset sources, collection dates, and known gaps in a datasheet, as proposed by Gebru et al. (2021), "Datasheets for Datasets". Record intended uses, out-of-scope uses, and subgroup limitations in a model card, as proposed by Mitchell et al. (2019), "Model Cards for Model Reporting". Also disclose compute usage, negative findings, and fair compensation when human annotators are involved.

When a project uncovers a vulnerability in someone else's deployed model or dataset, follow coordinated disclosure: report it privately to the maintainer first and agree on a reasonable window before publishing reproduction steps.

## An illustrative rubric

Real release boards combine qualitative review with structured checklists. To make the trade-offs concrete, consider an **illustrative** weighted risk score for structuring team discussions (not an industry standard or safety guarantee):

$$
R = \max\!\left(0,\; w_h h + w_p p + w_l l - m\right)
$$

Here $h$ is dual-use harm potential, $p$ is privacy exposure, and $l$ is license or consent gap, each scored from 0 to 10. The weights $w_h$, $w_p$, and $w_l$ sum to 1 (we use illustrative weights 0.50, 0.30, and 0.20). The term $m$ is a mitigation credit from 0 to 3 earned from verified steps such as red-teaming or access controls.

Under illustrative cutoffs, $R < 3.0$ fits a full open release, $3.0 \le R < 6.0$ fits a gated release, and $R \ge 6.0$ means holding back weights while still publishing evaluation code and findings.

## The worked example

Consider four illustrative artifacts evaluated with weights $w_h = 0.50$, $w_p = 0.30$, and $w_l = 0.20$.

| Artifact | Harm $h$ | Privacy $p$ | License gap $l$ | Raw score | Credit $m$ | Net risk $R$ | Tier |
|---|---:|---:|---:|---:|---:|---:|---|
| Evaluation suite | 1 | 1 | 1 | 1.000 | 0.5 | 0.500 | Full open release |
| Med QA (raw) | 6 | 8 | 6 | 6.600 | 0.0 | 6.600 | Hold back weights |
| Med QA (mitigated) | 6 | 3 | 2 | 4.300 | 1.0 | 3.300 | Gated release |
| Exploit LM | 9 | 6 | 6 | 7.500 | 1.0 | 6.500 | Hold back weights |

The evaluation suite scores 0.500 and can ship openly right away with a datasheet and clear license. The raw medical QA model scores 6.600, pushed into the hold-back tier by high privacy exposure ($p = 8$) and unresolved license gaps ($l = 6$).

Notice what happens when the team fixes the underlying data problems rather than only writing disclaimers. Scrubbing PII lowers $p$ from 8 to 3, and removing unlicensed sources lowers $l$ from 6 to 2. That data cleanup alone drops the raw score by $2.300$ points (from 6.600 to 4.300). Adding verified red-teaming ($m = 1.0$) cuts the net risk by $3.300$ points overall to 3.300, moving the model into gated release. At $m = 1.3$ it sits right on the 3.000 cutoff, and at $m = 1.4$ it drops to 2.900 (full open release).

By contrast, the exploit model still scores 6.500 even with $m = 1.0$ because its dual-use harm ($h = 9$) dominates half the total weight. Mitigation credits help, yet they cannot erase extreme core harm.

## Code

This script reproduces every raw score, net risk, tier assignment, and sensitivity step from the worked example.

```python
w_h, w_p, w_l = 0.50, 0.30, 0.20

artifacts = [
    ("eval_suite", 1, 1, 1, 0.5),
    ("med_qa_raw", 6, 8, 6, 0.0),
    ("med_qa_mitigated", 6, 3, 2, 1.0),
    ("exploit_lm", 9, 6, 6, 1.0),
]

def tier(r):
    if r < 3.0:
        return "full open release"
    if r < 6.0:
        return "gated release"
    return "hold back weights"

for name, h, p, l, m in artifacts:
    raw = w_h * h + w_p * p + w_l * l
    risk = max(0.0, raw - m)
    print(f"{name:17s} raw={raw:.3f} mit={m:.1f} risk={risk:.3f} tier={tier(risk)}")

print("weight sum:", round(w_h + w_p + w_l, 3))
raw_drop = (w_h * 6 + w_p * 8 + w_l * 6) - (w_h * 6 + w_p * 3 + w_l * 2)
total_drop = 6.6 - max(0.0, 4.3 - 1.0)
print(f"med_qa data-fix drop={raw_drop:.3f} total drop={total_drop:.3f}")

for m_test in [0.0, 0.5, 1.0, 1.3, 1.4, 2.0]:
    r_test = max(0.0, w_h * 6 + w_p * 3 + w_l * 2 - m_test)
    print(f"med_qa_mitigated m={m_test:.1f} -> R={r_test:.3f} ({tier(r_test)})")
```

## Where this shows up in LLMs

Large language model teams run this kind of triage before publishing open-weight checkpoints, fine-tuning corpora, or evaluation harnesses. System cards document dual-use testing alongside license terms, and open-weight releases frequently ship in stages: technical report and evaluation code first, restricted research access next, and broader weight distribution only after risks are audited. Separating code, data, and weights lets you stay transparent even when one artifact cannot safely be released in full.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does an MIT license on a training repository not automatically allow redistributing the trained model weights?",
      "options": [
        "MIT licenses expire after one year",
        "Software licenses cover code, while upstream datasets may carry separate consent or redistribution restrictions",
        "Model weights cannot be licensed at all",
        "Open-source code must always use gated APIs"
      ],
      "answer": 1,
      "explain": "Code, training data, and model weights are distinct artifacts. Upstream share-alike, non-commercial, or privacy constraints can still restrict weight release."
    },
    {
      "q": "In the worked example, how much of the 3.300-point drop on the medical QA model came from data cleanup (PII scrubbing and license fixes) before applying the mitigation credit m?",
      "options": [
        "1.000 point",
        "3.300 points",
        "2.300 points",
        "0.500 points"
      ],
      "answer": 2,
      "explain": "The raw score fell from 6.600 to 4.300, a drop of 2.300 points. The remaining 1.000 point came from the mitigation credit m = 1.0."
    },
    {
      "q": "In the worked example, what is the smallest mitigation credit tested that moves med_qa_mitigated into the full open release tier (R < 3.0)?",
      "options": [
        "1.4",
        "1.0",
        "1.3",
        "0.5"
      ],
      "answer": 0,
      "explain": "At m = 1.3 the net risk equals 3.000, which still sits in gated release. At m = 1.4 the net risk falls to 2.900, below 3.0."
    },
    {
      "q": "What is the main advantage of staged release over a single all-or-nothing launch?",
      "options": [
        "It guarantees zero misuse forever",
        "It removes the need for model cards or datasheets",
        "It eliminates all training compute costs",
        "It lets teams share code and evaluations immediately while keeping irreversible weight release reversible until risks are checked"
      ],
      "answer": 3,
      "explain": "Published weights cannot be recalled. Staged access preserves transparency and auditing early while giving teams time to catch privacy or safety issues."
    }
  ]
}
```
