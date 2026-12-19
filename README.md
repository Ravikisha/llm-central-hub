# LLM Central Hub

Free, interactive courses that take you from vectors and gradients to training,
serving and researching large language models.

Every lesson follows the same shape: a picture you can play with (a p5.js sketch or a
Mermaid diagram), the idea explained from that picture, the formula, a worked example with
real numbers, Python you can run in the browser, and a short quiz. Your progress is saved in
your browser.

## What's inside

14 courses, 93 lessons.

| Code | Course | Lessons |
|---|---|---|
| PY 100 | Python for AI | 6 |
| MATH 101 | Mathematics for AI | 9 |
| ML 201 | Machine Learning | 8 |
| DL 210 | Deep Learning | 5 |
| NLP 220 | Language Modelling Foundations | 7 |
| ARCH 230 | Transformer Architectures | 10 |
| TRAIN 240 | Training Large Language Models | 11 |
| ENG 250 | AI Engineering | 10 |
| RES 260 | Research Practice | 6 |
| INF 270 | Inference Engineering | 7 |
| AGT 275 | Agents and Tool Use | 6 |
| GPU 280 | GPU and CUDA Programming | 4 |
| MM 290 | Multimodal Models | 2 |
| OPS 300 | Infrastructure and MLOps | 2 |

Two suggested paths run through them: a research path (maths, language models,
architectures, training, multimodal, research practice) and an engineering path (maths,
language models, architectures, AI engineering, agents, inference, GPUs, MLOps).

## Features

- **Interactive sketches.** p5.js figures in instance mode. They pause when scrolled out of
  view and follow the light or dark colour scheme.
- **Diagrams.** Mermaid, themed from the same design tokens.
- **Runnable Python.** Pyodide runs NumPy code in the browser, with a syntax-highlighted
  editor. Nothing is sent to a server.
- **Quizzes.** Each lesson ends with questions and explanations; your best score is kept.
- **Progress.** Completed lessons and quiz scores live in `localStorage`. Export them to a
  file and import them in another browser from the Progress page.
- **Search.** Press `/` anywhere to search lessons.
- **Maths.** KaTeX for inline and display formulas.
- **Material 3 design.** Colour roles, type scale, shape and motion from
  [Material Design 3](https://m3.material.io/), with light and dark schemes.

## Run it locally

Needs Node.js 20 or later.

```bash
npm install
npm run dev            # http://localhost:3000
```

Other commands:

```bash
npm run build          # production build; prerenders every lesson
npm run start          # serve the production build
npm run check:content  # validate every lesson file
npx tsc --noEmit       # type check
```

## Project layout

```
content/courses/<course>/index.md     course metadata and lesson list
content/courses/<course>/<lesson>.md  one lesson
docs/CONTENT-SPEC.md                  how to write a lesson (read before writing)
docs/DESIGN-M3.md                     design tokens and layout rules
scripts/check-content.mjs             lesson validator
src/app/                              routes (Next.js App Router)
src/components/blocks/                p5, Mermaid, Python runner, quiz
src/components/learn/                 lesson, course and progress components
src/lib/                              content loader, progress store, highlighting
src/styles/                           tokens, primitives, one stylesheet per area
```

## Write a lesson

1. Read [`docs/CONTENT-SPEC.md`](docs/CONTENT-SPEC.md).
2. Add the lesson to its course's `index.md` (slug, title, minutes).
3. Create `content/courses/<course>/<slug>.md` with `title` and `summary` frontmatter.
4. Use fenced blocks: `p5`, `mermaid`, `python`, `quiz`.
5. Run `npm run check:content` and fix every error.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the review checklist.

## Built with

[Next.js](https://nextjs.org/), [React](https://react.dev/), [p5.js](https://p5js.org/),
[Mermaid](https://mermaid.js.org/), [Pyodide](https://pyodide.org/),
[Shiki](https://shiki.style/), [KaTeX](https://katex.org/),
[react-markdown](https://github.com/remarkjs/react-markdown).
