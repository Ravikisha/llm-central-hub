---
title: "Typing and packaging Python code"
summary: "Type hints clarify function contracts for tools and readers, while a src layout and pyproject.toml keep projects reproducible across machines."
---

A single notebook script is fine when only you run it. Once a pipeline grows into several modules or feeds a serving API, missing type expectations hide bugs until runtime, and ad-hoc imports fail on the next laptop. Type hints and standard Python packaging turn loose experiments into code that teammates can install and check reliably.

Read the diagram from left to right. Source files inside `src/` carry type hints and pair with a `pyproject.toml` manifest. Static checking and tests verify the code before an editable install or wheel places it into an isolated virtual environment.

```mermaid
flowchart LR
  P["pyproject.toml (metadata, deps)"] --> B["package build"]
  S["src/pkg/ (typed modules)"] --> C["static type checker"]
  S --> T["automated tests"]
  S --> B
  B --> V["virtual environment (isolated install)"]
  C --> V
  T --> V
```

## What type hints do (and do not do)

A **type hint** labels what type a parameter, variable or return value expects, such as `str`, `int`, `list[str]` or `dict[str, float]`. A **`@dataclass`** bundles named fields with type hints into a clean record object, and setting `frozen=True` prevents accidental mutation after creation.

Python does **not** enforce type hints at runtime. When your code executes, Python treats annotations as metadata stored in `__annotations__` (which `typing.get_type_hints` resolves). Separate tools read them:

- **Static type checkers** scan your files before you run them and flag mismatches, such as passing a string where an integer is expected.
- **Validation libraries** inspect annotations at runtime to check incoming JSON payloads or generate API schemas.
- **Editors and readers** use them for autocomplete and clearer interfaces without guessing dictionary keys.

## Packaging essentials

Good project structure keeps imports predictable and dependencies isolated:

- **`pyproject.toml`** stores the project name, build backend, required packages and tool settings in one standard file.
- **`src/` layout** places your package at `src/your_pkg/` so tests import the installed package instead of accidentally picking up a stray file in the current folder.
- **Virtual environments** give each project its own installed packages so two projects do not clash over incompatible versions.
- **Editable installs** link the environment directly to your `src/` folder during development, so changes take effect without reinstalling after every edit.

To measure how much of a module's interface is typed, you can compute **annotation coverage**:

$$
C = \frac{a}{t}
$$

Here $C$ is annotation coverage, $a$ is the number of annotated parameter and return slots, and $t$ is the total number of parameter and return slots (excluding `self`).

## Worked example

Consider a tiny text-chunking module with one frozen dataclass `ChunkConfig(size: int, overlap: int = 0)` and three functions:

| Function | Parameters | Return | Annotated / Total |
|---|---|---|---|
| `normalize_text(text: str) -> str` | 1 annotated / 1 | 1 / 1 | 2 / 2 |
| `split_chunks(text: str, size: int, overlap: int = 0) -> list[str]` | 3 annotated / 3 | 1 / 1 | 4 / 4 |
| `score_chunk(chunk, query: str) -> float` | 1 annotated / 2 (`chunk` missing) | 1 / 1 | 2 / 3 |

Across all three functions, $a = 2 + 4 + 2 = 8$ and $t = 2 + 4 + 3 = 9$, so annotation coverage is $C = 8 / 9 \approx 0.889$ (88.9%).

Now trace the data with `ChunkConfig(size=2, overlap=1)` on `"Alpha   beta\ngamma delta epsilon"`. Normalizing lowers case and collapses whitespace to `"alpha beta gamma delta epsilon"` (five words). Stepping forward by `size - overlap = 2 - 1 = 1` word gives `4` overlapping chunks: `"alpha beta"`, `"beta gamma"`, `"gamma delta"` and `"delta epsilon"`. Against the query `"alpha delta"`, overlap scores are `0.5`, `0.0`, `0.5` and `0.5` (each counts how many of the two query words appear in the chunk).

Finally, constructing `ChunkConfig(size="two")` raises no error at runtime: Python accepts the `str` even though `size` is hinted as `int`. A static checker would catch that mistake before the program ever ran.

## Code

This reproduces the coverage count, resolved type hints, chunking scores, and the runtime check on `ChunkConfig`.

```python
import inspect
from dataclasses import dataclass
from typing import get_type_hints


@dataclass(frozen=True)
class ChunkConfig:
    size: int
    overlap: int = 0


def normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def split_chunks(text: str, size: int, overlap: int = 0) -> list[str]:
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start : start + size]
        if piece:
            chunks.append(" ".join(piece))
        if start + size >= len(words):
            break
    return chunks


def score_chunk(chunk, query: str) -> float:
    chunk_words = set(normalize_text(chunk).split())
    query_words = set(normalize_text(query).split())
    if not query_words:
        return 0.0
    return len(chunk_words & query_words) / len(query_words)


# 1. Compute annotation coverage across parameter and return slots
functions = [normalize_text, split_chunks, score_chunk]
annotated = 0
total = 0
for fn in functions:
    sig = inspect.signature(fn)
    params = [p for name, p in sig.parameters.items() if name != "self"]
    fn_total = len(params) + 1  # parameters plus return slot
    fn_ann = sum(1 for p in params if p.annotation is not inspect.Parameter.empty)
    if sig.return_annotation is not inspect.Signature.empty:
        fn_ann += 1
    total += fn_total
    annotated += fn_ann
    print(f"{fn.__name__}: {fn_ann}/{fn_total} annotated, hints={get_type_hints(fn)}")

print("total coverage:", f"{annotated}/{total}", round(annotated / total, 3))

# 2. Run the chunking and scoring example
cfg = ChunkConfig(size=2, overlap=1)
sample = "Alpha   beta\ngamma delta epsilon"
clean = normalize_text(sample)
chunks = split_chunks(clean, size=cfg.size, overlap=cfg.overlap)
print("clean:", clean)
print("chunks:", chunks, "count:", len(chunks))
for ch in chunks:
    print("score for 'alpha delta':", repr(ch), round(score_chunk(ch, "alpha delta"), 3))

# 3. Runtime behavior: Python does not enforce type hints automatically
print("normalized:", normalize_text("OK"))
try:
    bad = ChunkConfig(size="two")  # str passed where int is hinted
    print("dataclass accepted size type:", type(bad.size).__name__)
except TypeError as exc:
    print("raised:", exc)
```

Expected highlights: coverage `8/9 0.889`, `4` chunks, scores `0.5`, `0.0`, `0.5`, `0.5`, and `dataclass accepted size type: str`.

## Where this shows up in LLMs

Structured-output and tool-calling libraries read Python type hints directly to build JSON schemas that constrain model responses. Packaging a retrieval or evaluation pipeline with `pyproject.toml` and a `src/` layout lets researchers run the exact same code in notebooks, batch jobs and serving containers without fragile path hacks.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What happens in plain Python when you run ChunkConfig(size='two') even though size is annotated as int?",
      "options": [
        "Python raises a TypeError immediately",
        "Python converts 'two' to 2 automatically",
        "Python refuses to import the module",
        "Python stores the string without raising an error because hints are not enforced at runtime"
      ],
      "answer": 3,
      "explain": "Type hints are metadata, not runtime checks. You need a static type checker or an explicit validation library to catch mismatches automatically."
    },
    {
      "q": "In the worked example, why is annotation coverage 8/9 instead of 9/9?",
      "options": [
        "ChunkConfig is missing a return annotation",
        "The chunk parameter of score_chunk has no type annotation",
        "normalize_text is missing a parameter annotation",
        "Default arguments cannot carry type hints"
      ],
      "answer": 1,
      "explain": "Across normalize_text (2/2), split_chunks (4/4) and score_chunk (2/3), only the chunk parameter lacks an annotation, leaving 8 annotated slots out of 9."
    },
    {
      "q": "Why do Python packages often put their source code inside a src/ folder?",
      "options": [
        "Python refuses to install packages without a src/ folder",
        "It makes list comprehensions run faster",
        "It helps ensure tests import the installed package rather than an uninstalled local folder",
        "It replaces the need for pyproject.toml"
      ],
      "answer": 2,
      "explain": "A src/ layout avoids accidental imports from the repository root, so tests verify what users actually get when they install the package."
    },
    {
      "q": "Which file is the standard place to declare Python package metadata and dependencies?",
      "options": [
        "pyproject.toml",
        "__init__.py",
        "hints.json",
        "venv.cfg"
      ],
      "answer": 0,
      "explain": "pyproject.toml centralizes metadata, build settings, dependencies and tool configuration. __init__.py marks a package directory rather than declaring project dependencies."
    }
  ]
}
```
