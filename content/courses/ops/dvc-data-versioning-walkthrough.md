---
title: "DVC data versioning walkthrough"
summary: "Build a local DVC-style pipeline with content-addressed files, lock hashes and stage caching so unchanged steps never rerun."
---

Git works well for source code and small YAML files, not for multi-gigabyte training corpora or model checkpoints. DVC (Data Version Control) bridges that gap: it keeps small pointer files and pipeline definitions in Git while storing large files in a content-addressed cache. When you rerun a pipeline, DVC checks hashes before running any step so unchanged stages are skipped.

Click any of the four input toggles at the top of the sketch below to simulate editing a file. Watch which pipeline stages turn orange (cache miss, must rerun) and which stay teal (cache hit, skipped), and watch the rerun timer update.

```p5
// @title DVC pipeline stage cache simulator
// @height 340
// @caption Click an input button to simulate editing it and inspect downstream cache misses.
function sketch(p, size) {
  var edits = [false, false, false, false];
  var editLabels = ["raw.jsonl", "prepare.py", "params.yaml", "eval.py"];
  var stages = [
    { name: "prepare", secs: 15 },
    { name: "tokenize", secs: 25 },
    { name: "train", secs: 60 },
    { name: "eval", secs: 20 }
  ];

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function buttonRect(i) {
    var margin = 28;
    var gap = 12;
    var bw = (p.width - margin * 2 - gap * 3) / 4;
    return { x: margin + i * (bw + gap), y: 26, w: bw, h: 34 };
  }

  p.mousePressed = function () {
    for (var i = 0; i < 4; i++) {
      var r = buttonRect(i);
      if (p.mouseX >= r.x && p.mouseX <= r.x + r.w && p.mouseY >= r.y && p.mouseY <= r.y + r.h) {
        edits[i] = !edits[i];
      }
    }
  };

  function dirtyFlags() {
    var dPrep = edits[0] || edits[1];
    var dTok = dPrep;
    var dTrain = dTok || edits[2];
    var dEval = dTrain || edits[3];
    return [dPrep, dTok, dTrain, dEval];
  }

  p.draw = function () {
    p.background(250, 250, 251);
    p.textSize(13);

    p.noStroke();
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("Toggle edited inputs:", 28, 20);

    for (var i = 0; i < 4; i++) {
      var r = buttonRect(i);
      if (edits[i]) {
        p.fill(255, 79, 31);
        p.stroke(255, 79, 31);
      } else {
        p.fill(250, 250, 251);
        p.stroke(20, 24, 31, 30);
      }
      p.strokeWeight(1.5);
      p.rect(r.x, r.y, r.w, r.h, 6);
      p.noStroke();
      if (edits[i]) { p.fill(250, 250, 251); } else { p.fill(20, 24, 31); }
      p.textAlign(p.CENTER, p.CENTER);
      p.text(editLabels[i], r.x + r.w / 2, r.y + r.h / 2);
    }

    var dirty = dirtyFlags();
    var margin = 28;
    var gap = 22;
    var sw = (p.width - margin * 2 - gap * 3) / 4;
    var sy = 120;
    var sh = 74;
    var totalSecs = 0;
    var rerunSecs = 0;

    for (var s = 0; s < 4; s++) {
      totalSecs += stages[s].secs;
      if (dirty[s]) rerunSecs += stages[s].secs;
      var sx = margin + s * (sw + gap);

      if (s < 3) {
        p.stroke(110, 118, 129);
        p.strokeWeight(2);
        p.line(sx + sw, sy + sh / 2, sx + sw + gap, sy + sh / 2);
      }

      if (dirty[s]) {
        p.fill(255, 79, 31);
      } else {
        p.fill(14, 140, 122);
      }
      p.noStroke();
      p.rect(sx, sy, sw, sh, 8);
      p.fill(250, 250, 251);
      p.textAlign(p.CENTER, p.CENTER);
      p.text(stages[s].name + " (" + stages[s].secs + " s)", sx + sw / 2, sy + 26);
      p.text(dirty[s] ? "rerun" : "cached", sx + sw / 2, sy + 50);
    }

    var barX = 28;
    var barY = 248;
    var barW = p.width - 56;
    var frac = rerunSecs / totalSecs;
    p.fill(20, 24, 31, 30);
    p.rect(barX, barY, barW, 24, 6);
    if (rerunSecs > 0) {
      p.fill(255, 79, 31);
      p.rect(barX, barY, Math.max(6, barW * frac), 24, 6);
    }

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("Rerun time: " + rerunSecs + " s of " + totalSecs + " s  (" + Math.round((1 - frac) * 100) + "% saved)", barX, barY - 8);
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.TOP);
    p.text("orange: cache miss (recomputed)   |   teal: cache hit (reused from lock)", barX, barY + 36);
  };
}
```

## How DVC tracks files and pipelines

A local DVC workflow rests on three small text files committed to Git:

- A `.dvc` pointer file (created by `dvc add`) records the hash and byte size of a large data file while the bytes live in the local cache (`.dvc/cache`) or a remote store pushed with `dvc push`.
- `dvc.yaml` declares the pipeline stages: each stage lists its dependencies (`deps`), parameter keys (`params`), command, and outputs (`outs`).
- `dvc.lock` records the exact dependency hashes, parameter values and output hashes from the last successful `dvc repro` run.

Because DVC compares current hashes against `dvc.lock` in topological order, editing a downstream script never forces an expensive upstream step to run again. By contrast, editing an early file invalidates its output hash, which changes the dependency hash of every downstream stage. DVC typically uses MD5 for local cache addressing; the walkthrough below uses SHA-256 so it is easy to verify in standard Python.

## The cache-rerun formula

For a pipeline made of stages $S$, each with runtime $t_s$, the total time spent during `dvc repro` is:

$$T_{\text{repro}} = \sum_{s \in S} t_s \cdot \mathbb{I}[\text{key}(s) \neq \text{lock}(s)]$$

Here $\text{key}(s)$ is the combined hash of stage $s$'s current dependency hashes and parameter values, $\text{lock}(s)$ is the stored key from `dvc.lock`, and $\mathbb{I}[\cdot]$ equals 1 on a cache miss and 0 on a cache hit. The fraction of runtime saved compared to a full rebuild $T_{\text{full}} = \sum_{s \in S} t_s$ is $(T_{\text{full}} - T_{\text{repro}}) / T_{\text{full}}$.

## The worked example

Consider an illustrative four-stage training pipeline with total runtime $15 + 25 + 60 + 20 = 120$ s:

| Stage | Dependencies | Parameters | Output | Runtime (s) |
|---|---|---|---|---|
| `prepare` | `raw.jsonl`, `prepare.py` | none | `clean.jsonl` | 15 |
| `tokenize` | `clean.jsonl` | none | `tokens.bin` | 25 |
| `train` | `tokens.bin` | `lr`, `epochs` | `model.bin` | 60 |
| `eval` | `model.bin`, `eval.py` | none | `metrics.json` | 20 |

After an initial 120 s run creates `dvc.lock`, compare four edits:

1. **No change:** every key matches `dvc.lock`, so 0 stages rerun (0 s, 100.0% saved).
2. **Edit `eval.py`:** only `eval`'s key changes, so `prepare`, `tokenize` and `train` stay cached. Rerun time is 20 s (100 s saved, 83.3%).
3. **Edit `params.yaml` (`lr` from `1e-4` to `3e-4`):** `train` misses cache and produces a new `model.bin` hash, which in turn invalidates `eval`. Rerun time is $60 + 20 = 80$ s (40 s saved, 33.3%).
4. **Edit `raw.jsonl`:** every downstream output hash cascades, so all four stages rerun for 120 s (0.0% saved).

This pairs naturally with an experiment tracker such as MLflow: DVC versions the datasets and pipeline outputs cleanly in Git, while MLflow stores comparison charts and promotion metadata.

## Code

This script simulates `dvc.yaml` and `dvc.lock` in memory using only the Python standard library, with no disk side effects and no network calls.

```python
import hashlib
import json

def sha256_short(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]

# Illustrative DVC-style pipeline definition (mirrors dvc.yaml)
STAGES = {
    "prepare":  {"deps": ["raw.jsonl", "prepare.py"], "params": [], "outs": ["clean.jsonl"], "secs": 15},
    "tokenize": {"deps": ["clean.jsonl"],             "params": [], "outs": ["tokens.bin"],  "secs": 25},
    "train":    {"deps": ["tokens.bin"],              "params": ["lr", "epochs"], "outs": ["model.bin"], "secs": 60},
    "eval":     {"deps": ["model.bin", "eval.py"],    "params": [], "outs": ["metrics.json"], "secs": 20},
}
ORDER = ["prepare", "tokenize", "train", "eval"]

base_files = {
    "raw.jsonl": "q: reset\na: open settings\n",
    "prepare.py": "def clean(s): return s.strip()\n",
    "eval.py": "def score(p, r): return p == r\n",
}
base_params = {"lr": 1e-4, "epochs": 3}

def stage_key(name, files, params, produced_hashes):
    spec = STAGES[name]
    dep_hashes = {d: produced_hashes[d] if d in produced_hashes else sha256_short(files[d]) for d in spec["deps"]}
    param_vals = {p: params[p] for p in spec["params"]}
    payload = json.dumps({"deps": dep_hashes, "params": param_vals}, sort_keys=True)
    return sha256_short(payload)

def repro(files, params, lock):
    produced = {}
    new_lock = {}
    rerun = []
    cached = []
    rerun_secs = 0
    for name in ORDER:
        key = stage_key(name, files, params, produced)
        out_name = STAGES[name]["outs"][0]
        if lock.get(name, {}).get("key") == key:
            out_hash = lock[name]["out_hash"]
            cached.append(name)
        else:
            out_hash = sha256_short(f"{name}:{key}")
            rerun.append(name)
            rerun_secs += STAGES[name]["secs"]
        produced[out_name] = out_hash
        new_lock[name] = {"key": key, "out_hash": out_hash}
    return new_lock, rerun, cached, rerun_secs

full_secs = sum(STAGES[n]["secs"] for n in ORDER)
print("full_pipeline_secs:", full_secs)

lock0, rerun0, _, secs0 = repro(base_files, base_params, {})
print("initial_run:", rerun0, "secs:", secs0)
print("lock_hashes_initial:")
for n in ORDER:
    print(f"  {n:<9} key={lock0[n]['key']}  out={lock0[n]['out_hash']}")

scenarios = [
    ("no_change",   dict(base_files), dict(base_params)),
    ("edit_eval",   {**base_files, "eval.py": "def score(p, r): return p.lower() == r.lower()\n"}, dict(base_params)),
    ("edit_params", dict(base_files), {"lr": 3e-4, "epochs": 3}),
    ("edit_raw",    {**base_files, "raw.jsonl": "q: reset\na: click settings\n"}, dict(base_params)),
]

print(f"\n{'scenario':<13}{'rerun_secs':>11}{'saved_secs':>11}{'saved%':>8}  rerun_stages")
for label, files, params in scenarios:
    _, rerun, cached, secs = repro(files, params, lock0)
    saved = full_secs - secs
    saved_pct = (saved / full_secs) * 100.0
    print(f"{label:<13}{secs:>11}{saved:>11}{saved_pct:>8.1f}  {rerun}")
```

Expected output: `full_pipeline_secs: 120`, initial `prepare` key `9729dee14251` and `eval` key `7d16ef84f1ab`, then `no_change` reruns `0 s` (`100.0%` saved), `edit_eval` reruns `20 s` (`83.3%` saved), `edit_params` reruns `80 s` (`33.3%` saved), and `edit_raw` reruns `120 s` (`0.0%` saved).

## Where this shows up in LLMs

LLM data preparation involves expensive filtering, deduplication, tokenization and evaluation passes over large text files. Versioning each stage with DVC lets teams tweak a scoring script or evaluation rubric without re-tokenizing the corpus, and guarantees that every Git commit points to the exact dataset bytes used for a run.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does DVC commit .dvc pointer files and dvc.lock to Git instead of the raw training dataset?",
      "options": [
        "Pointer and lock files are tiny text files holding hashes, while large blobs stay in cache or remote storage",
        "Git cannot store JSON or text metadata",
        "DVC encrypts every file so Git cannot read it",
        "Git automatically skips files smaller than 1 MB"
      ],
      "answer": 0,
      "explain": "DVC separates version metadata from large binary data. Storing small hashes in Git keeps commits fast and exact while the large data bytes live in a content-addressed cache."
    },
    {
      "q": "In the worked example, why does editing lr in params.yaml cause eval to rerun even though eval does not read lr directly?",
      "options": [
        "eval.py always reruns on every dvc repro call",
        "DVC hashes all files into one single key for the whole pipeline",
        "train produces a new model.bin output hash, which changes eval's dependency hash",
        "params.yaml overrides eval.py's cache flag"
      ],
      "answer": 2,
      "explain": "eval depends on model.bin, which train produces. When lr changes, train reruns and emits a new model.bin hash, invalidating eval's lock entry."
    },
    {
      "q": "In the worked example, how much time is saved when only eval.py is edited?",
      "options": [
        "40 s (33.3%)",
        "100 s (83.3%)",
        "20 s (16.7%)",
        "120 s (100.0%)"
      ],
      "answer": 1,
      "explain": "Only eval (20 s) reruns out of the 120 s pipeline, saving 15 + 25 + 60 = 100 s (83.3%). 40 s is what is saved when editing params.yaml."
    },
    {
      "q": "Which file stores the exact dependency and output hashes from the last successful pipeline run?",
      "options": [
        "params.yaml",
        "dvc.yaml",
        "raw.jsonl",
        "dvc.lock"
      ],
      "answer": 3,
      "explain": "dvc.yaml declares the stage definitions and dependencies, whereas dvc.lock freezes the hashes observed on the last completed run so future runs can detect cache hits."
    }
  ]
}
```
