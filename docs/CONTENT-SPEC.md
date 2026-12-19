# Lesson writing spec

Read this fully before writing. The site renders lessons from Markdown with fenced
blocks. `node scripts/check-content.mjs` must report no errors for your files.

## Who reads this

Someone who wants to become an LLM or NLP researcher or an AI engineer, starting from
their current level. Assume curiosity, not background. Define every term once, on first use.

## File

`content/courses/<course>/<lesson-slug>.md`. The slug must match the entry in that course's
`index.md`. Frontmatter:

```yaml
---
title: "Exact title from index.md"
summary: "One sentence, plain English, under 25 words."
---
```

Quote both values. Titles contain colons.

## Shape of a lesson (about 600 to 1,100 words of prose)

1. **Opening (2–4 sentences).** The problem, in plain words. No history lecture.
2. **Picture.** One interactive `p5` sketch OR one `mermaid` diagram, placed before any formula.
   Lead the reader to it: "Drag the amber point and watch..."
3. **Idea.** The concept explained from the picture. Short paragraphs.
4. **Formula (if the topic has one).** LaTeX, with each symbol named in words right after.
5. **Worked example.** Real numbers, computed step by step in prose or a small table.
   This is the most important section. Do not skip it.
6. **Code.** A `python` block the reader can run. It must reproduce the worked example.
7. **Where this shows up in LLMs.** Two or three sentences tying the idea to modern models.
8. **Check yourself.** A `quiz` block with 3 to 4 questions.

## Blocks

Use the fence language exactly.

### `p5` sketch (instance mode)

```p5
// @title Short title shown in the panel bar
// @height 340
// @caption One sentence telling the reader what to try.
function sketch(p, size) {
  var x = 0.5;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () { x = p.mouseX / p.width; };
  p.draw = function () {
    p.background(250, 250, 251);
    // draw here, using p.width / p.height
  };
}
```

Rules:
- Must be `function sketch(p, size)`. Use `var`, not `let`/`const`, at top level of the sketch.
- Set everything on `p.` (`p.setup`, `p.draw`, `p.mouseDragged`, `p.keyPressed`, ...).
- `size.width()` and `size.height()` are FUNCTIONS. Call them. Use `p.width` / `p.height` in `draw`.
- Do not use `window`, `document`, `fetch`, or globals. No external libraries.
- Keep state inside `sketch`. Keep it under 120 lines.
- Use the palette: background `(250,250,251)`, ink `(20,24,31)`, muted `(110,118,129)`,
  signal `(255,79,31)`, cobalt `(36,70,216)`, teal `(14,140,122)`, grey lines `(20,24,31,30)`.
  Write these exact RGB triples. The site maps each one to a theme colour, so the sketch
  works in light and dark mode. Any other colour is drawn as written and will not adapt.
- Use `p.textFont("sans-serif")`; the site swaps in its own font.
- Labels: `p.textSize(13)`, sentence case. No all-caps.
- Arrow keys only when the pointer is inside the canvas (check `p.mouseX`/`p.mouseY`), and
  `return false` from `keyPressed` so the page does not scroll.
- A sketch must show something that changes when the reader acts. Static pictures are not enough.

### `mermaid` diagram

Start with a valid type: `flowchart LR`, `flowchart TB`, `sequenceDiagram`, `stateDiagram-v2`.
Quote every node label that contains a bracket, colon, comma or parenthesis: `A["Q K^T / sqrt(d)"]`.
Keep to 12 nodes or fewer.

### `python` block (runs in the browser, Pyodide)

- Available: the standard library and `numpy`, `pandas`, `scipy`, `scikit-learn`.
  Imports are detected automatically.
- NOT available: PyTorch, TensorFlow, matplotlib image output (it will not display).
  Show results with `print`, and visualise with `p5` blocks instead.
- Must finish in under 3 seconds once packages are loaded. Use small data.
- Must print the numbers the worked example quotes. Use `round(x, 3)` style output.
- Seed randomness: `np.random.default_rng(0)`.

### `quiz` block

```quiz
{
  "questions": [
    {
      "q": "One sentence question.",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "answer": 1,
      "explain": "Why the answer is right, one or two sentences, and why the tempting wrong answer is wrong."
    }
  ]
}
```

- `answer` is the zero-based index. Vary the position of the correct option across questions.
- Test understanding, not recall of the sentence. Include one question that needs the worked example.
- Every question needs an `explain`.

## Style

- Plain English. Short sentences. Active voice. No filler, no "In this lesson we will".
- Sentence-case headings (`## The worked example`), not title case, not all caps.
- Notation: `$...$` inline and `$$...$$` display. Name each symbol in words right after.
- Do not use em dashes in every paragraph. Use commas, full stops and parentheses.
- Do not use "delve", "landscape", "crucial", "robust" or "leverage".
- Do not number headings or steps unless the content is a real sequence.
- Accuracy beats coverage. If you are not sure a claim holds, state less. No invented
  numbers, paper citations, or benchmark results. Use textbook-level facts.
- Headings: use `##` for main sections and `###` for sub-sections only. The table of contents
  is built from them.

## Length and balance

Less prose, more to look at. Target: at least one interactive picture, one worked example
with numbers, one runnable block, one quiz. A lesson with no picture is incomplete.

## Checking your work

Run `node scripts/check-content.mjs` from `D:/aihub`. Fix every ERROR in your files.
Warnings for other people's files can be ignored. Do not start the dev server or run a build;
the lead does that.
