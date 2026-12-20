---
title: "Debugging and testing Python"
summary: "Shrink failing inputs, read tracebacks bottom-up, use tolerance checks for floats, and lock every bug fix behind an automated regression test."
---

Data and ML code rarely crashes on the first line with a syntax error. More often it finishes cleanly and prints a score that looks slightly too low or silently treats a missing case as zero. Good debugging shrinks a mysterious failure down to one tiny input, and automated tests make sure the same mistake never sneaks back in.

Follow the loop in the diagram. Start from the bad result, shrink the input until it still fails, inspect the state, fix the cause, and keep the minimal case as a regression test.

```mermaid
flowchart LR
  O["observe wrong output"] --> S["shrink to tiny input"]
  S --> I["inspect traceback or state"]
  I --> H["form hypothesis"]
  H --> T["write failing test"]
  T --> F["fix code"]
  F --> R["re-run full suite"]
  R -->|"still failing"| I
```

## Reading failures and narrowing down

When an exception occurs, read the **traceback** from the bottom up. The last line names the exception type and message; the frames directly above show the exact line where it triggered and the calls leading there.

For wrong outputs that do not raise an error, shrink the input until you can check the math by hand. Replace a batch of 64 vectors with one pair like `[3, 4]` and `[3, 4]`. Fix random seeds before reproducing flaky runs so the exact same failure happens every time. Inspect intermediate values with `assert` checks (especially on array shapes and finite values), targeted logging, or a step debugger (calling `breakpoint()` pauses execution so you can examine local variables interactively).

## Writing useful tests and comparing floats

Automated tests (`unittest` in the standard library, or third-party runners) check behavior without manual clicks:

- **Unit tests** verify one small function on ordinary inputs.
- **Edge-case tests** cover empty lists, duplicates, mismatched lengths and zero values.
- **Regression tests** reproduce a bug you previously fixed so it stays fixed.

Never test floating-point results with `==`. Rounding in binary arithmetic means values like `0.1 + 0.2` and `0.3` differ slightly. Instead, use `math.isclose` (or `numpy.allclose` for arrays), which checks:

$$
|a - b| \le \max\!\bigl(\text{rel\_tol} \cdot \max(|a|, |b|),\; \text{abs\_tol}\bigr)
$$

Here $a$ and $b$ are the actual and expected numbers, $\text{rel\_tol}$ is the allowed relative error (default `1e-9` in `math.isclose`), and $\text{abs\_tol}$ is the absolute floor used when comparing numbers near zero.

## Worked example

Suppose a helper `cosine_buggy(a, b)` tries to compute cosine similarity but forgets the square roots on both vector norms and skips the zero-vector check. On two identical vectors `[3, 4]` and `[3, 4]`, the dot product is $3^2 + 4^2 = 25$ and each squared norm is $25$:

- **Buggy output:** $25 / (25 \times 25) = 25 / 625 = 0.04$ instead of $1.0$.
- **Fixed output:** $25 / (\sqrt{25} \times \sqrt{25}) = 25 / (5 \times 5) = 1.0$.

Now build a 4-test `unittest.TestCase`:

| Test case | Input pair | Expected | Buggy result |
|---|---|---|---|
| `test_identical` | `[3, 4]`, `[3, 4]` | `1.0` | fails (`0.04`) |
| `test_orthogonal` | `[1, 0]`, `[0, 1]` | `0.0` | passes (`0.0`) |
| `test_scaled` | `[1, 2]`, `[2, 4]` | `1.0` | fails (`0.1`) |
| `test_zero_vector` | `[3, 4]`, `[0, 0]` | raises `ValueError` | error (`ZeroDivisionError`) |

Notice why the orthogonal test passes by accident: a zero dot product divided by `1 * 1` is still `0.0`. Running all four tests reports `run=4 failures=2 errors=1` for `cosine_buggy` (assertion mismatches count as failures; unexpected exceptions count as errors) and `run=4 failures=0 errors=0` for `cosine_fixed`.

For the floating-point check, `0.1 + 0.2 == 0.3` returns `False`. Their absolute difference is `5.551e-17`, which is millions of times smaller than `rel_tol * max(|a|, |b|) = 1e-9 * 0.3 = 3.000e-10`, so `math.isclose` returns `True`.

## Code

This runs the 4-test suite against both implementations and prints the floating-point tolerance check.

```python
import io
import math
import unittest


def cosine_buggy(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a_sq = sum(x * x for x in a)
    norm_b_sq = sum(y * y for y in b)
    return dot / (norm_a_sq * norm_b_sq)  # bug: missing square roots and zero check


def cosine_fixed(a, b):
    if len(a) != len(b):
        raise ValueError("vectors must have the same length")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("cosine similarity is undefined for a zero vector")
    return dot / (norm_a * norm_b)


def make_suite(fn):
    class TestCosine(unittest.TestCase):
        def test_identical(self):
            self.assertTrue(math.isclose(fn([3, 4], [3, 4]), 1.0, rel_tol=1e-9))

        def test_orthogonal(self):
            self.assertTrue(math.isclose(fn([1, 0], [0, 1]), 0.0, abs_tol=1e-9))

        def test_scaled(self):
            self.assertTrue(math.isclose(fn([1, 2], [2, 4]), 1.0, rel_tol=1e-9))

        def test_zero_vector(self):
            with self.assertRaises(ValueError):
                fn([3, 4], [0, 0])

    return unittest.defaultTestLoader.loadTestsFromTestCase(TestCosine)


print("buggy([3, 4], [3, 4]):", round(cosine_buggy([3, 4], [3, 4]), 4))
print("fixed([3, 4], [3, 4]):", round(cosine_fixed([3, 4], [3, 4]), 4))
print("fixed([1, 2], [2, 4]):", round(cosine_fixed([1, 2], [2, 4]), 4))

for label, fn in [("buggy", cosine_buggy), ("fixed", cosine_fixed)]:
    runner = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0)
    result = runner.run(make_suite(fn))
    print(f"{label}: run={result.testsRun} failures={len(result.failures)} errors={len(result.errors)}")

# Floating-point equality vs tolerance check
actual = 0.1 + 0.2
expected = 0.3
diff = abs(actual - expected)
print("0.1 + 0.2 == 0.3:", actual == expected)
print("abs diff:", f"{diff:.3e}")
print("rel_tol * max:", f"{1e-9 * max(abs(actual), abs(expected)):.3e}")
print("math.isclose:", math.isclose(actual, expected, rel_tol=1e-9))
```

Notice we pass `abs_tol=1e-9` when comparing to `0.0`: with relative tolerance alone, `rel_tol * 0.0` would require an exact zero match.

## Where this shows up in LLMs

Silent bugs in attention masks, embedding normalization or loss scaling can run for hours without throwing an exception and still degrade model quality. Small deterministic unit tests, explicit shape checks and tolerance assertions catch those bugs before expensive training or evaluation jobs run.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why did cosine_buggy report 2 failures and 1 error out of 4 tests?",
      "options": [
        "Identical and scaled vectors returned wrong numbers, zero vector raised ZeroDivisionError, and orthogonal passed by accident",
        "Python skipped the orthogonal test automatically",
        "All three vector pairs raised ValueError",
        "math.isclose treats any number under 1.0 as an error"
      ],
      "answer": 0,
      "explain": "unittest counts failed assertions separately from unexpected exceptions. Identical and scaled failed the closeness assertion (2 failures), zero vector raised ZeroDivisionError instead of ValueError (1 error), and orthogonal gave 0.0."
    },
    {
      "q": "When reading a Python traceback after an exception, where should you look first?",
      "options": [
        "The very first import line at the top of the file",
        "Only lines inside the standard library",
        "The last line for the exception type and message, then the frames right above it",
        "The middle line of the traceback"
      ],
      "answer": 2,
      "explain": "Tracebacks put the root exception type and message at the bottom and list the call stack above it, ending at the line that raised."
    },
    {
      "q": "Why does math.isclose need abs_tol when checking that a result is close to 0.0?",
      "options": [
        "rel_tol only works for negative numbers",
        "Relative tolerance scales with max(|a|, |b|), which shrinks toward zero near 0.0",
        "abs_tol disables floating-point rounding in Python",
        "math.isclose refuses to accept 0.0 without abs_tol"
      ],
      "answer": 1,
      "explain": "If expected is 0.0 and actual is 1e-16, the allowed relative gap is 1e-9 * 1e-16 = 1e-25, which is far too tight for floating-point noise. abs_tol provides a fixed floor near zero."
    },
    {
      "q": "What is a regression test?",
      "options": [
        "A test that fits a linear model to the code output",
        "A test that runs only after deployment",
        "A test that checks memory usage instead of correctness",
        "A test added for a specific bug to ensure the fix stays in place later"
      ],
      "answer": 3,
      "explain": "Turning each discovered bug into a permanent small test prevents future edits from reintroducing the same mistake."
    }
  ]
}
```
