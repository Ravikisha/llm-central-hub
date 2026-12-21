---
title: "Track: research engineer"
summary: "A twelve-week track for turning model and training ideas into fast, reproducible experiments across architectures, kernels, post-training and evals."
---

A research engineer closes the gap between a paper idea and a reliable experiment. You write clean training loops, profile slow kernels, run controlled ablations, and verify claims with honest baselines. The track below maps twelve weeks of study at ten hours per week using the courses on this site.

Click a week or drag left and right in the sketch below. Watch how the weekly time shifts from model foundations to kernels, paper reproductions and a final capstone build.

```p5
// @title Twelve-week research engineer hour split
// @height 340
// @caption Click a bar or drag horizontally to inspect how weekly study hours shift across the track.
function sketch(p, size) {
  var sel = 3;
  var names = ["Models and training", "Kernels and compilers", "Papers and evals", "Projects and capstone"];
  var weeks = [
    [7, 0, 1, 2], [7, 0, 1, 2], [7, 0, 1, 2],
    [6, 0, 2, 2], [6, 1, 2, 1], [5, 1, 2, 2],
    [1, 6, 1, 2], [1, 6, 1, 2], [1, 1, 6, 2],
    [1, 1, 6, 2], [1, 1, 2, 6], [0, 1, 2, 7]
  ];
  var cols = [
    [36, 70, 216],
    [255, 79, 31],
    [14, 140, 122],
    [110, 118, 129]
  ];
  function pick(mx) {
    var L = 44, R = p.width - 24;
    var idx = Math.floor(((mx - L) / (R - L)) * 12);
    sel = p.constrain(idx, 0, 11);
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) pick(p.mouseX);
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) pick(p.mouseX);
  };
  p.keyPressed = function () {
    if (p.mouseX < 0 || p.mouseX > p.width || p.mouseY < 0 || p.mouseY > p.height) return;
    if (p.keyCode === p.RIGHT_ARROW) { sel = Math.min(11, sel + 1); return false; }
    if (p.keyCode === p.LEFT_ARROW) { sel = Math.max(0, sel - 1); return false; }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 44, R = p.width - 24, T = 52, B = p.height - 96;
    var bw = (R - L) / 12;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 10; g += 2) {
      var gy = B - (g / 10) * (B - T);
      p.line(L, gy, R, gy);
    }
    p.noStroke();
    p.textSize(13);
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 10; g += 2) {
      p.text(g, L - 8, B - (g / 10) * (B - T));
    }
    for (var i = 0; i < 12; i++) {
      var x = L + i * bw + 4;
      var w = Math.max(8, bw - 8);
      var yTop = B;
      for (var k = 0; k < 4; k++) {
        var h = (weeks[i][k] / 10) * (B - T);
        if (h > 0) {
          p.fill(cols[k][0], cols[k][1], cols[k][2]);
          p.rect(x, yTop - h, w, h);
          yTop -= h;
        }
      }
      if (i === sel) {
        p.noFill();
        p.stroke(20, 24, 31);
        p.strokeWeight(2);
        p.rect(x - 1, T - 1, w + 2, B - T + 2);
        p.noStroke();
      }
      p.fill(i === sel ? 20 : 110, i === sel ? 24 : 118, i === sel ? 31 : 129);
      p.textAlign(p.CENTER, p.TOP);
      p.text("W" + (i + 1), x + w / 2, B + 6);
    }
    var legW = 0;
    for (k = 0; k < 4; k++) { legW += 14 + p.textWidth(names[k]) + (k < 3 ? 18 : 0); }
    var lx = Math.max(16, (p.width - legW) / 2);
    p.textAlign(p.LEFT, p.CENTER);
    for (k = 0; k < 4; k++) {
      p.fill(cols[k][0], cols[k][1], cols[k][2]);
      p.rect(lx, 18, 10, 10);
      p.fill(20, 24, 31);
      p.text(names[k], lx + 14, 23);
      lx += 14 + p.textWidth(names[k]) + 18;
    }
    var cur = weeks[sel];
    p.stroke(20, 24, 31, 30);
    p.line(20, p.height - 62, p.width - 20, p.height - 62);
    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Week " + (sel + 1) + ": models " + cur[0] + " h, kernels " + cur[1] + " h, papers/evals " + cur[2] + " h, build " + cur[3] + " h", 24, p.height - 50);
    var cum = [0, 0, 0, 0];
    for (i = 0; i <= sel; i++) {
      for (k = 0; k < 4; k++) cum[k] += weeks[i][k];
    }
    p.fill(110, 118, 129);
    p.text("Cumulative (" + (sel + 1) + " weeks): " + cum[0] + " h models, " + cum[1] + " h kernels, " + cum[2] + " h papers, " + cum[3] + " h build", 24, p.height - 28);
  };
}
```

## The role

Research engineers sit between pure research and production serving. When a team asks whether a new attention layout, optimiser tweak or preference-tuning loss helps at scale, you build the testbed. Your daily work mixes small code experiments, hardware profiling, debugging diverging loss curves and keeping evaluation suites honest.

This role differs from two neighbouring paths. An AI product engineer mainly composes pretrained models with retrieval, tool calls and API wrappers. A research scientist spends more time framing theoretical hypotheses and writing papers. A research engineer wins by shortening the loop from idea to trustworthy number.

## Courses on this site

Start with `python` only if you need fluency with arrays, profiling or multiprocessing. The core track uses these folders in order:

- Foundations: `math`, `dl`, `arch` (gradients, attention, rotary embeddings, grouped-query attention, mixture of experts).
- Training and practice: `train`, `labs` (next-token loss, AdamW, scaling laws, mixed precision, LoRA, preference tuning, interactive sweeps).
- Speed and lowering: `gpu`, `compilers` (memory hierarchy, custom kernels, reductions, graph fusion, autotuning).
- Evidence and builds: `research`, `papers`, `projects`, `capstones` (ablations, statistical tests, landmark reproductions, end-to-end builds).

## The formula

Iteration speed governs how many hypotheses a research engineer can test in a day. Estimate the wall-clock time for an ablation sweep with:

$$
T_{\text{total}} = R \cdot \left(\frac{N_{\text{tok}} \cdot C_{\text{tok}}}{F_{\text{eff}}} + T_{\text{eval}}\right)
$$

Here $R$ is the number of runs in the sweep, $N_{\text{tok}}$ is the number of training tokens per run, and $C_{\text{tok}}$ is the compute per token in FLOPs. For a dense transformer with $N$ parameters, $C_{\text{tok}} \approx 6N$ accounts for one forward and backward pass. $F_{\text{eff}}$ is sustained effective FLOPs per second (peak hardware rate times utilisation), and $T_{\text{eval}}$ is evaluation plus checkpoint time per run.

## Worked example

Consider an illustrative single-accelerator ablation budget for a small dense model with $N = 120 \times 10^6$ parameters. Using the $6N$ rule gives $C_{\text{tok}} = 7.2 \times 10^8$ FLOPs per token. Each run trains on $N_{\text{tok}} = 10^8$ tokens, requiring $7.2 \times 10^{16}$ FLOPs.

At an illustrative sustained throughput of $F_{\text{eff}} = 6 \times 10^{13}$ FLOPs/s (60 TFLOP/s), training takes $1{,}200$ seconds (20 minutes) per run. Add $T_{\text{eval}} = 180$ seconds (3 minutes) for evaluation and checkpointing, so one run takes 23 minutes. A sweep of $R = 6$ runs costs 138 minutes (2.30 hours).

Now suppose kernel fusion and cleaner data loading raise utilisation by 1.5x, to $9 \times 10^{13}$ FLOPs/s. Training drops to 800 seconds (13.33 minutes), each run takes 16.33 minutes, and six runs finish in 98 minutes (1.63 hours). That saves 40 minutes per sweep, a 29.0% cut. Note that $T_{\text{eval}}$ does not shrink, so faster kernels yield diminishing returns once evaluation dominates.

## Twelve-week plan

Each week assumes 10 hours of focused study and hands-on coding (120 hours total: 43 h models and training, 18 h kernels and compilers, 27 h papers and evals, 32 h builds).

| Week | Focus | Folders | Weekly deliverable | Hours |
|---|---|---|---|---|
| 1 | Matrix calculus, likelihood and gradients | `math`, `dl` | Backprop check on a toy MLP | 10 |
| 2 | Self-attention, multi-head and RoPE | `arch`, `labs` | Attention-pattern lab notes | 10 |
| 3 | GQA, MoE and state-space variants | `arch`, `labs` | KV budget and MoE routing table | 10 |
| 4 | Next-token loss, AdamW and scaling laws | `train`, `papers` | Notes on Chinchilla compute optimality | 10 |
| 5 | Mixed precision, FSDP and checkpointing | `train`, `labs` | Learning-rate and batch-noise sweep | 10 |
| 6 | LoRA, preference tuning and contamination | `train`, `papers` | Reproduce LoRA rank arithmetic | 10 |
| 7 | GPU memory, coalescing and profiling | `gpu` | Bottleneck profile of a matmul loop | 10 |
| 8 | Custom reductions and graph fusion | `gpu`, `compilers` | Fused softmax timing comparison | 10 |
| 9 | Ablation design, baselines and statistics | `research` | Pre-registered experiment template | 10 |
| 10 | Reproducing scaling and optimisation papers | `papers`, `research` | Short reproduction note with error bars | 10 |
| 11 | Building core LLM pieces from scratch | `projects` | Tiny GPT pass, LoRA adapter, eval gate | 10 |
| 12 | End-to-end capstone and write-up | `capstones`, `research` | Reproducible ablation suite and note | 10 |

## Capstone

Finish the small-LLM capstone in `capstones` and extend it with a controlled experiment. Train a compact decoder-only model on a public text corpus, then test one change such as grouped-query attention, rotary embeddings or a LoRA adaptation pass. Log sustained throughput, peak memory and fixed-seed validation loss across three runs, wrapped in an automated eval regression gate from `projects`. Deliver the code, seed config and a two-page research note explaining what worked, what failed and how fast each run completed.

## Try it in Python

This script reproduces both sweep budgets and verifies the twelve-week hour split.

```python
# Illustrative ablation sweep budget
N_params = 120_000_000
C_tok = 6 * N_params
N_tok = 100_000_000
flops_per_run = C_tok * N_tok

F_eff_base = 6e13
F_eff_opt = 9e13
T_eval_sec = 180
R = 6

def sweep_minutes(f_eff):
    train_s = flops_per_run / f_eff
    run_s = train_s + T_eval_sec
    return train_s, run_s / 60, (R * run_s) / 60

base_tr, base_run, base_tot = sweep_minutes(F_eff_base)
opt_tr, opt_run, opt_tot = sweep_minutes(F_eff_opt)
saved = base_tot - opt_tot

print("C_tok:", f"{C_tok:.2e}", "flops/run:", f"{flops_per_run:.2e}")
print("base train_s:", round(base_tr, 1), "run_min:", round(base_run, 2), "sweep_min:", round(base_tot, 2), "sweep_h:", round(base_tot / 60, 2))
print("opt  train_s:", round(opt_tr, 1), "run_min:", round(opt_run, 2), "sweep_min:", round(opt_tot, 2), "sweep_h:", round(opt_tot / 60, 2))
print("saved_min:", round(saved, 2), "pct_saved:", round(saved / base_tot * 100, 1))

weeks = [
    (7, 0, 1, 2), (7, 0, 1, 2), (7, 0, 1, 2),
    (6, 0, 2, 2), (6, 1, 2, 1), (5, 1, 2, 2),
    (1, 6, 1, 2), (1, 6, 1, 2), (1, 1, 6, 2),
    (1, 1, 6, 2), (1, 1, 2, 6), (0, 1, 2, 7),
]
totals = [sum(w[i] for w in weeks) for i in range(4)]
print("total_hours:", sum(totals), "pillar_hours:", totals)
```

## Where this shows up in LLMs

On modern LLM teams, research engineers own the loop that turns hypotheses into shipped checkpoints. A small gain in kernel utilisation or data-loader overlap turns a week-long sweep into an overnight job, letting teams explore more architectures and post-training recipes before committing a full training run. Clear ablations and eval gates prevent noisy gains from entering a release.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which responsibility separates a research engineer most clearly from an AI product engineer?",
      "options": [
        "Designing prompt templates for customer chat interfaces",
        "Implementing model changes, profiling training loops and running controlled ablations",
        "Managing user authentication and billing webhooks",
        "Choosing brand voice guidelines for marketing copy"
      ],
      "answer": 1,
      "explain": "Research engineers work inside the model, optimiser and training stack to test hypotheses reliably. Prompting and web backends sit in product engineering."
    },
    {
      "q": "In the worked example, how many minutes does raising effective throughput from 60 to 90 TFLOP/s save across six runs?",
      "options": [
        "20 minutes",
        "69 minutes",
        "18 minutes",
        "40 minutes"
      ],
      "answer": 3,
      "explain": "Each run's training time falls from 20.00 to 13.33 minutes (a 6.67-minute drop). Across six runs that saves 40 minutes, bringing the sweep from 138 to 98 minutes."
    },
    {
      "q": "Why does a 1.5x speedup in kernel throughput cut total sweep time by 29.0% rather than 33.3% in the example?",
      "options": [
        "Evaluation and checkpoint time stays fixed at 3 minutes per run",
        "The model parameter count increases during the sweep",
        "The 6N rule only applies to inference",
        "Six runs always share one validation pass"
      ],
      "answer": 0,
      "explain": "Fixed per-run overhead (T_eval = 180 s) does not speed up when training kernels run faster. That limits total speedup by the same logic as Amdahl's law."
    },
    {
      "q": "Which study order matches the track's progression before attempting the capstone?",
      "options": [
        "Skip math and training, start directly with kernel autotuning",
        "Read only papers without running experiments",
        "Foundations and transformers, then training and kernels, then ablations and builds",
        "Start with the capstone on week 1 and inspect fundamentals later"
      ],
      "answer": 2,
      "explain": "You need transformer and training mechanics before profiling meaningful kernels, and you need experimental discipline before shipping a trustworthy ablation capstone."
    }
  ]
}
```
