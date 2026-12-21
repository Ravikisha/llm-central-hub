---
title: "MLflow experiment tracking walkthrough"
summary: "Walk through a local MLflow-style tracking loop to log parameters, step metrics, artifacts and model promotions without any network calls."
---

When you fine-tune an adapter over several runs, keeping notes in a spreadsheet breaks down quickly. You forget which learning rate produced a checkpoint, or you overwrite a promising validation curve with a later overfitted epoch. Open-source trackers such as MLflow solve this by giving every run a structured local directory containing parameters, step-level metrics, tags and artifacts. Tools like Weights & Biases offer the same core tracking model with a different interface.

Read the diagram from left to right. Your training script opens a run, writes parameters once, appends metrics as steps advance, and attaches files such as a config JSON or checkpoint. Everything lands in a local store (`mlruns/` in MLflow's file-based mode), where a comparison step checks promotion gates before updating the registry.

```mermaid
flowchart LR
    S["Training script"] --> A["start_run()"]
    A --> P["log_param (lr, rank)"]
    A --> M["log_metric (val_loss, step)"]
    A --> F["log_artifact (config.json)"]
    P --> ST["Local store: mlruns/"]
    M --> ST
    F --> ST
    ST --> G["Compare and gate"]
    G --> R["Model registry"]
```

## Anatomy of a local MLflow run

MLflow groups related runs under an **experiment**, such as `support-adapter-sft`. Inside that experiment, each call to `mlflow.start_run()` creates a unique **run identifier** with four kinds of records:

- **Parameters** (`mlflow.log_param`) are static inputs set before training starts, such as learning rate or adapter rank.
- **Metrics** (`mlflow.log_metric`) are numeric outputs recorded with an optional `step` index, so you can plot loss over time instead of saving only the final number.
- **Tags** (`mlflow.set_tag`) are free-form labels such as `role=candidate` or `data=tickets-v2` used for filtering.
- **Artifacts** (`mlflow.log_artifact`) are files attached to the run, such as a JSON config, a tokenizer file, or model weights.

With a local file store or SQLite backend, MLflow writes all of these records to disk with no server or network call required. You call `mlflow.set_experiment("support-adapter-sft")`, wrap training inside `with mlflow.start_run():`, and inspect results later in the local UI or through the Python client.

## Why step history beats final loss

A common mistake is logging validation loss only when training finishes. If a higher learning rate learns quickly and then overfits, the final step looks worse than the best checkpoint. Logging every validation step lets you compare each run at its best step:

$$L^*_r = \min_{t} L_{r, t}$$

Here $L_{r, t}$ is the validation loss of run $r$ at step $t$, and $L^*_r$ is its lowest recorded loss. Once you have the best loss for both the baseline production run ($L^*_{\text{base}}$) and a candidate run ($L^*_{\text{cand}}$), compute the relative gain:

$$\Delta_{\%} = \frac{L^*_{\text{base}} - L^*_{\text{cand}}}{L^*_{\text{base}}} \times 100$$

A sensible **promotion gate** asks for two things together: the candidate must beat the baseline by at least a minimum margin $\delta$, and its serving latency must stay under a latency budget.

## The worked example

Consider four illustrative adapter fine-tuning runs evaluated at steps 100, 200 and 300. The baseline in production is `run_a`, the minimum gain threshold is $\delta = 0.020$, and the serving latency budget is 120 ms.

| Run | Learning rate | Rank | Step 100 | Step 200 | Step 300 (final) | Latency (ms) |
|---|---|---|---|---|---|---|
| `run_a` | `1e-4` | 8 | 0.812 | 0.695 | 0.660 | 92 |
| `run_b` | `3e-4` | 8 | 0.730 | 0.618 | 0.654 | 95 |
| `run_c` | `1e-4` | 16 | 0.790 | 0.648 | 0.631 | 138 |
| `run_d` | `3e-4` | 16 | 0.745 | 0.642 | 0.625 | 142 |

Looking only at step 300 picks `run_d` (0.625), followed by `run_c` (0.631), leaving `run_b` third (0.654). When you inspect the step history instead, `run_b` reached 0.618 at step 200 before rising to 0.654 at step 300.

Now apply the promotion gate against `run_a` (0.660):

- `run_b`: absolute gain is $0.660 - 0.618 = 0.042$ (a 6.36% drop), and latency is 95 ms (under 120 ms). It passes and is promoted using its step-200 checkpoint.
- `run_c`: gain is 4.39% (loss 0.631), but latency is 138 ms, which violates the budget.
- `run_d`: gain is 5.30% (loss 0.625), but latency is 142 ms, which also violates the budget.

In a real MLflow workflow, you link the promoted checkpoint to the registry with a production tag or alias and keep the SHA-256 hash of `config.json` with the run so anyone can verify the exact inputs later.

## Code

This script runs completely offline with the Python standard library. It mirrors MLflow's `start_run`, `log_param`, `log_metric` and `log_artifact` workflow in memory and reproduces every number above.

```python
import hashlib
import json

class LocalTracker:
    """Minimal offline mirror of MLflow's run, param, metric and artifact store."""

    def __init__(self, experiment_name):
        self.experiment_name = experiment_name
        self.runs = {}

    def start_run(self, run_id, tags=None):
        self.runs[run_id] = {
            "params": {},
            "metrics": {},
            "tags": dict(tags or {}),
            "artifacts": {},
        }
        return run_id

    def log_param(self, run_id, key, value):
        self.runs[run_id]["params"][key] = value

    def log_metric(self, run_id, key, value, step=0):
        self.runs[run_id]["metrics"].setdefault(key, []).append((step, value))

    def log_artifact(self, run_id, name, content):
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
        self.runs[run_id]["artifacts"][name] = {"bytes": len(content), "sha256": digest}

tracker = LocalTracker("support-adapter-sft")

# Real MLflow uses: mlflow.set_experiment(...); with mlflow.start_run(): mlflow.log_param/log_metric/log_artifact
specs = [
    ("run_a", 1e-4, 8,  [0.812, 0.695, 0.660], 92,  "prod"),
    ("run_b", 3e-4, 8,  [0.730, 0.618, 0.654], 95,  "candidate"),
    ("run_c", 1e-4, 16, [0.790, 0.648, 0.631], 138, "candidate"),
    ("run_d", 3e-4, 16, [0.745, 0.642, 0.625], 142, "candidate"),
]
steps = [100, 200, 300]

for run_id, lr, rank, losses, lat_ms, role in specs:
    tracker.start_run(run_id, tags={"role": role, "data": "tickets-v2"})
    tracker.log_param(run_id, "lr", lr)
    tracker.log_param(run_id, "rank", rank)
    tracker.log_metric(run_id, "latency_ms", lat_ms, step=0)
    for step, loss in zip(steps, losses):
        tracker.log_metric(run_id, "val_loss", loss, step=step)
    cfg = json.dumps({"lr": lr, "rank": rank, "data": "tickets-v2"}, sort_keys=True)
    tracker.log_artifact(run_id, "config.json", cfg)

baseline_loss = min(v for _, v in tracker.runs["run_a"]["metrics"]["val_loss"])
min_gain = 0.020
latency_budget = 120

print(f"{'run':<6}{'lr':>8}{'rank':>5}{'best':>7}{'step':>5}{'final':>7}{'gain%':>7}{'lat':>5}  gate")
for run_id, run in tracker.runs.items():
    history = run["metrics"]["val_loss"]
    best_step, best_loss = min(history, key=lambda pair: pair[1])
    final_loss = history[-1][1]
    lat = run["metrics"]["latency_ms"][0][1]
    gain = baseline_loss - best_loss
    gain_pct = (gain / baseline_loss) * 100.0
    if run_id == "run_a":
        status = "baseline"
    elif gain >= min_gain and lat <= latency_budget:
        status = "promote"
    elif lat > latency_budget:
        status = "too_slow"
    else:
        status = "hold"
    print(
        f"{run_id:<6}{run['params']['lr']:>8.0e}{run['params']['rank']:>5}"
        f"{best_loss:>7.3f}{best_step:>5}{final_loss:>7.3f}{gain_pct:>7.2f}{lat:>5}  {status}"
    )

best_final = min(tracker.runs, key=lambda r: tracker.runs[r]["metrics"]["val_loss"][-1][1])
best_step_run = min(tracker.runs, key=lambda r: min(v for _, v in tracker.runs[r]["metrics"]["val_loss"]))
print("best_by_final_step:", best_final)
print("best_by_step_history:", best_step_run)
print("run_b_gain_abs:", round(baseline_loss - 0.618, 3))
print("run_b_artifact_sha256:", tracker.runs["run_b"]["artifacts"]["config.json"]["sha256"])
print("total_runs:", len(tracker.runs))
```

Expected output: `run_b` shows best loss `0.618` at step `200`, final loss `0.654`, gain `6.36%`, latency `95` and gate `promote`. `run_c` and `run_d` show `too_slow` with gains `4.39%` and `5.30%`. `best_by_final_step` is `run_d`, `best_by_step_history` is `run_b`, `run_b_gain_abs` is `0.042`, `run_b_artifact_sha256` is `65e7d0bee09c`, and `total_runs` is `4`.

## Where this shows up in LLMs

Fine-tuning, quantization and prompt sweeps all generate dozens of runs that differ in data mix, adapter rank or sampling settings. Tracking step-level evaluation metrics alongside config artifacts and serving latency prevents teams from promoting an overfitted checkpoint or a model that misses latency budgets in vLLM or Ray Serve.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why does logging only the final validation step pick the wrong winner?",
      "options": [
        "Step 300 hides that run_b reached 0.618 at step 200 before overfitting to 0.654",
        "Final validation loss cannot be stored in MLflow",
        "run_a had higher latency at step 300",
        "Step 100 metrics are always more accurate than later steps"
      ],
      "answer": 0,
      "explain": "At step 300, run_d looks lowest at 0.625 and run_b looks worse at 0.654. Step-level tracking reveals that run_b achieved the lowest loss of all runs (0.618) at step 200."
    },
    {
      "q": "Which MLflow call records a static hyperparameter such as adapter rank?",
      "options": [
        "mlflow.log_metric",
        "mlflow.log_param",
        "mlflow.log_artifact",
        "mlflow.start_run"
      ],
      "answer": 1,
      "explain": "log_param stores fixed inputs set before training. log_metric records numeric outputs over steps, log_artifact stores files, and start_run opens the run record."
    },
    {
      "q": "In the worked example, why are run_c and run_d blocked from promotion even though both beat the 0.020 loss margin?",
      "options": [
        "Their artifact hashes did not match",
        "They used rank 16, which is not allowed in local stores",
        "Their latencies (138 ms and 142 ms) exceed the 120 ms serving budget",
        "Their final loss rose above the baseline"
      ],
      "answer": 2,
      "explain": "Both runs beat run_a by more than 0.020 in validation loss, but the promotion gate also requires latency under 120 ms. Rank 16 pushed both past that limit."
    },
    {
      "q": "What is the relative validation loss gain of run_b's best step (0.618) over run_a (0.660)?",
      "options": [
        "0.04%",
        "4.39%",
        "5.30%",
        "6.36%"
      ],
      "answer": 3,
      "explain": "(0.660 - 0.618) / 0.660 * 100 equals 6.36%. 0.042 is the absolute drop, 4.39% belongs to run_c, and 5.30% belongs to run_d."
    }
  ]
}
```
