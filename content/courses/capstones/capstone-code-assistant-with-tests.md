---
title: "Capstone: code assistant with tests"
summary: "Build a test-driven code assistant that generates patches, executes them inside a bounded sandbox, and evaluates pass rates, edit locality, and regressions."
---

A code assistant that prints plausible code is easy to demo and risky to trust. A patch can look clean, fail an edge case, break an existing test, or rewrite more lines than needed. In this capstone, you build a test-driven assistant that runs patches inside a bounded sandbox, repairs failures under a step cap, and gates releases on pass rate, locality, and regressions.

## Test-driven patch and repair flow

Read the diagram from left to right. Each task supplies a prompt, starter files, and frozen tests. The generator emits a patch, a diff guard checks its size, and a sandbox runs task and regression tests under a hard timeout. Failing output feeds back into the repair loop until tests pass or attempts run out, then the evaluator runs the release gate.

```mermaid
flowchart LR
    T["Task + repo context"] --> G["Patch generator"]
    G --> D["Diff guard (line cap)"]
    D --> S["Bounded sandbox (timeout)"]
    S --> TR["Task + regression tests"]
    TR -->|"fail, attempts left"| G
    TR -->|"pass or cap hit"| E["Eval (pass@k, locality, regressions)"]
    E --> R["Release gate (pass / hold)"]
```

## Project scope

Build a local Python harness over a fixed suite of at least 15 small coding tasks. Each task should include a starter repository snippet, a targeted test file for the requested behavior, and at least one existing test checking behavior that must stay intact.

Your system must:

- Sample multiple independent patches per task for single-shot scoring, and run a separate bounded repair loop (at most two or three attempts) that feeds back truncated test errors.
- Execute candidate patches in an isolated temporary directory with a hard wall-clock timeout so infinite loops cannot hang the run.
- Measure diff size (changed lines) and count regressions separately from task test failures.
- Enforce an automated release gate requiring minimum pass rate, zero regressions, zero timeouts, and a maximum changed-line budget.

Out of scope: cloning live repositories, opening pull requests automatically, and running untrusted code on your host machine. For untrusted model outputs, use a dedicated container; a temporary directory with a subprocess timeout suits controlled local experiments only.

## Milestones

Complete these steps in order and freeze your tests before tuning prompts or repair logic.

1. **Task suite and regression split.** Curate at least 15 self-contained tasks covering bug fixes, small features, and edge cases. Separate task tests (new behavior) from regression tests (existing behavior).
2. **Bounded sandbox runner.** Copy starter files into a fresh temporary directory, apply the patch, enforce a diff line cap, and run tests with a fixed timeout. Return structured codes: `pass`, `task_fail`, `regression`, `timeout`, or `diff_rejected`.
3. **Single-shot and repair loops.** Generate $n$ independent patches per task for single-shot scoring. Then run a capped repair loop feeding failing stderr back when attempts remain.
4. **Ablation and release gate.** Compare two settings on the frozen suite (for example, single-shot versus feedback repair). Inspect every regression, timeout, and oversized patch before gating.

## Formulas and worked example

To score single-shot generation fairly when sampling $n$ candidate patches per task, use the unbiased $\text{pass@}k$ estimator (Chen et al., Evaluating Large Language Models Trained on Code, 2021):

$$
\text{pass@}k = 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}}
$$

Here $n$ is the number of patches generated per task, $c$ is how many pass all tests, and $k$ is the sample budget. When $n - c < k$, $\text{pass@}k = 1$. The combinatorial ratio avoids the variance of checking only the first $k$ samples.

Consider an illustrative 6-task run with $n = 4$ single-shot samples per task, a 2-attempt repair loop, and a release gate requiring mean $\text{pass@}1 \ge 0.35$, repair-loop pass rate $\ge 0.80$, `total_regressions == 0`, `max_changed_lines <= 30`, and `total_timeouts == 0`.

| Task | `c / n` | `pass@1` | `pass@2` | Repair pass | Changed lines | Regressions | Timeout |
|---|---:|---:|---:|---:|---:|---:|---:|
| C1 | 4 / 4 | 1.000 | 1.000 | 1 | 8 | 0 | 0 |
| C2 | 2 / 4 | 0.500 | 0.833 | 1 | 12 | 0 | 0 |
| C3 | 1 / 4 | 0.250 | 0.500 | 1 | 18 | 0 | 0 |
| C4 | 0 / 4 | 0.000 | 0.000 | 1 | 22 | 0 | 0 |
| C5 | 2 / 4 | 0.500 | 0.833 | 1 | 34 | 1 | 0 |
| C6 | 0 / 4 | 0.000 | 0.000 | 0 | 15 | 0 | 1 |

From the table:

- **Single-shot scores:** Averaging across the six tasks gives mean $\text{pass@}1 = 0.375$ and mean $\text{pass@}2 = 0.528$. For `C2` ($n = 4, c = 2$), $\text{pass@}2 = 1 - \binom{2}{2} / \binom{4}{2} = 1 - 1/6 = 0.833$.
- **Repair loop gain:** Feeding failing test output back resolves `C3` and `C4` on the second attempt, lifting solved tasks to $5/6 = 0.833$ at a mean cost of $1.500$ attempts per task.
- **Clean patch rate and locality:** Mean diff size is $18.17$ lines, with a maximum of $34$ lines on `C5`. Only 4 of 6 tasks (`C1` through `C4`) pass cleanly with zero regressions and at most 30 changed lines, giving a clean patch rate of $0.667$.
- **Release gate:** Although mean $\text{pass@}1$ ($0.375$) and repair-loop pass rate ($0.833$) clear their floors, the gate returns `False`. `C5` breaks an existing test (`total_regressions = 1`) and exceeds the 30-line diff cap (`34`), and `C6` times out (`total_timeouts = 1`).

## Evaluation rubric

| Criterion | Meets expectations | Strong submission |
|---|---|---|
| Sandbox safety | Temporary directory copy plus hard wall-clock timeout per run | Structured status codes separating task failures, regressions, timeouts, and diff rejects |
| Metric rigor | Reports `pass@1`, `pass@2`, repair pass rate, and regression count | Tracks clean patch rate and mean attempts alongside diff size |
| Test hygiene | Task tests and regression tests kept separate and frozen | Ablation comparing single-shot sampling against feedback-driven repair |
| Release gate | Automated pass/hold check tied to explicit thresholds | Failure log citing the exact test name and diff size for each blocker |

## What to hand in

Submit a repository containing:

- The frozen task and regression test suites.
- The bounded runner, diff guard, single-shot sampler, and repair loop.
- Run logs, timeout and diff-cap unit tests, and a short gate report.

## Common pitfalls and stretch goals

Reporting only repair-loop pass rate hides first-draft quality and extra attempts. Allowing patches to edit test files lets failures disappear; mount or lock tests read-only. Skipping diff limits lets oversized patches like `C5` cause regressions in unrelated code.

Once the starter assertions pass, try one stretch goal:

- Add a test-integrity hash check that rejects any patch touching files inside the test directory.
- Deduplicate identical generated patches before estimating how much diversity helps `pass@k`.
- Track truncated stderr length passed into the repair loop and measure whether shorter error summaries match full stack traces.

## Python starter with assertions

This standard-library starter computes unbiased `pass@1` and `pass@2`, clean patch rate, edit locality, regression and timeout counts, and the release gate decision, verifying every number in the worked example.

```python
import math

# Illustrative 6-task coding suite (n = 4 sampled patches per task)
tasks = [
    {"id": "C1", "n": 4, "c": 4, "solved_repair": 1, "changed_lines": 8,  "regressions": 0, "timed_out": 0, "attempts": 1},
    {"id": "C2", "n": 4, "c": 2, "solved_repair": 1, "changed_lines": 12, "regressions": 0, "timed_out": 0, "attempts": 1},
    {"id": "C3", "n": 4, "c": 1, "solved_repair": 1, "changed_lines": 18, "regressions": 0, "timed_out": 0, "attempts": 2},
    {"id": "C4", "n": 4, "c": 0, "solved_repair": 1, "changed_lines": 22, "regressions": 0, "timed_out": 0, "attempts": 2},
    {"id": "C5", "n": 4, "c": 2, "solved_repair": 1, "changed_lines": 34, "regressions": 1, "timed_out": 0, "attempts": 1},
    {"id": "C6", "n": 4, "c": 0, "solved_repair": 0, "changed_lines": 15, "regressions": 0, "timed_out": 1, "attempts": 2},
]

def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)

p1_list = [pass_at_k(t["n"], t["c"], 1) for t in tasks]
p2_list = [pass_at_k(t["n"], t["c"], 2) for t in tasks]

mean_p1 = sum(p1_list) / len(tasks)
mean_p2 = sum(p2_list) / len(tasks)
repair_rate = sum(t["solved_repair"] for t in tasks) / len(tasks)
clean_rate = sum(
    1 for t in tasks if t["solved_repair"] == 1 and t["regressions"] == 0 and t["changed_lines"] <= 30
) / len(tasks)
mean_lines = sum(t["changed_lines"] for t in tasks) / len(tasks)
max_lines = max(t["changed_lines"] for t in tasks)
total_regressions = sum(t["regressions"] for t in tasks)
total_timeouts = sum(t["timed_out"] for t in tasks)
mean_attempts = sum(t["attempts"] for t in tasks) / len(tasks)

gate_pass = (
    mean_p1 >= 0.35
    and repair_rate >= 0.80
    and total_regressions == 0
    and max_lines <= 30
    and total_timeouts == 0
)

for t, p1, p2 in zip(tasks, p1_list, p2_list):
    print(f"{t['id']}: c={t['c']}/{t['n']} | pass@1={p1:.3f} | pass@2={p2:.3f} | repair={t['solved_repair']} | lines={t['changed_lines']} | reg={t['regressions']} | timeout={t['timed_out']}")

print(f"mean pass@1: {mean_p1:.3f}")
print(f"mean pass@2: {mean_p2:.3f}")
print(f"repair-loop pass rate: {sum(t['solved_repair'] for t in tasks)}/{len(tasks)} = {repair_rate:.3f}")
print(f"clean patch rate (pass, 0 reg, <=30 lines): {clean_rate:.3f}")
print(f"mean changed lines: {mean_lines:.2f} (max {max_lines})")
print(f"total regressions: {total_regressions}")
print(f"total timeouts: {total_timeouts}")
print(f"mean attempts: {mean_attempts:.3f}")
print(f"release gate pass: {gate_pass}")

assert round(mean_p1, 3) == 0.375
assert round(mean_p2, 3) == 0.528
assert round(repair_rate, 3) == 0.833
assert round(clean_rate, 3) == 0.667
assert round(mean_lines, 2) == 18.17
assert max_lines == 34
assert total_regressions == 1
assert total_timeouts == 1
assert round(mean_attempts, 3) == 1.500
assert gate_pass is False
print("All assertions passed.")
```

## Where this shows up in LLMs

Coding assistants and automated software-engineering agents pair language models with isolated test runners, linters, and diff checks. Evaluating `pass@k` alongside repair pass rate, edit size, and regressions prevents teams from shipping assistants that pass narrow checks by rewriting too much code or breaking existing behavior.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "For task C2 in the worked example (n = 4 sampled patches, c = 2 passing), what is pass@2?",
      "options": [
        "0.500",
        "0.750",
        "0.833",
        "1.000"
      ],
      "answer": 2,
      "explain": "There are C(4, 2) = 6 ways to pick 2 patches, and C(2, 2) = 1 way to pick 2 failing patches, so pass@2 = 1 - 1/6 = 0.833. The value 0.500 is pass@1."
    },
    {
      "q": "Why should a code-assistant harness run regression tests separately from the new task tests?",
      "options": [
        "To catch patches that satisfy the new prompt while breaking previously working behavior",
        "To double the value of pass@1 automatically",
        "To eliminate the need for execution timeouts",
        "To allow patches to modify the test directory safely"
      ],
      "answer": 0,
      "explain": "A patch can pass new unit tests and still break unrelated features. Separating regression tests makes those silent breaks visible in the release gate."
    },
    {
      "q": "In the worked example, why does the release gate return False even though mean pass@1 (0.375) and repair pass rate (0.833) meet their thresholds?",
      "options": [
        "Because mean changed lines exceeded 20",
        "Because task C4 needed two attempts",
        "Because pass@2 was below 0.60",
        "Because C5 caused a regression and exceeded 30 changed lines, and C6 timed out"
      ],
      "answer": 3,
      "explain": "Every gate rule must pass together. C5 violates both the zero-regression rule and the 30-line diff cap, while C6 violates the zero-timeout rule."
    },
    {
      "q": "Why should the harness lock or verify test files before scoring a generated patch?",
      "options": [
        "To speed up Python imports inside the sandbox",
        "To prevent a patch from deleting or weakening assertions to fake a passing run",
        "To make diff sizes appear larger in the report",
        "To ensure every task fails on the first attempt"
      ],
      "answer": 1,
      "explain": "If a patch can edit the test suite, it can pass by removing checks instead of fixing the bug. Hashing or mounting tests read-only preserves honest grading."
    }
  ]
}
```
