# LLM Central Hub: plan

Goal: take a learner from mathematics to LLM research and AI engineering, teaching
mostly with diagrams, sketches and runnable code, with little prose.

## Principles

1. **Picture first.** Every concept opens with a sketch or diagram, then the notation.
2. **Run it.** Python executes in the page (Pyodide). Change a number, see the result.
3. **Check it.** A short quiz per lesson. Answers are explained.
4. **Less text.** A lesson is a few hundred words plus visuals. Cut anything a figure says better.

## Content model

```
content/courses/<course>/index.md   course metadata + ordered lesson list
content/courses/<course>/<lesson>.md lesson body (frontmatter: title, summary)
```

Lessons listed in an index without a file render as "being written", so the outline
can ship before the content.

Block syntax inside lessons:

| Fence | Renders |
|---|---|
| ` ```p5 ` | p5.js sketch (instance mode), pauses offscreen |
| ` ```mermaid ` | Mermaid diagram, follows the theme |
| ` ```python ` | Editable Python, runs in Pyodide |
| ` ```quiz ` | JSON quiz with explanations |

Metadata lines at the top of a block: `// @title`, `// @height`, `// @caption`
(`#` and `%%` also work as comment markers).

## Curriculum (proposed order)

| Course | Code | Status |
|---|---|---|
| Mathematics for AI | MATH 101 | 2 lessons written: vectors, gradient descent |
| Language Modelling Foundations | NLP 201 | 1 written: tokenization |
| Transformer Architectures | ARCH 220 | 1 written: self-attention |
| Training Large Language Models | TRAIN 230 | 1 written: next-token prediction |
| AI Engineering | ENG 240 | 1 written: RAG |
| Research Practice | RES 250 | outline only |

Two learning paths on the home page: a research path and an engineering path.
Both start with mathematics. Edit `src/lib/paths.ts` to change them.

## Refactor notes (what the reference repo does, and what to do instead)

The reference (`pythoncentralhub`) is strong on content but carries cost:

- **Firebase in the core path.** Auth, Firestore and progress are wired through
  most pages. Here progress is local (`src/lib/progress.ts`) and versioned
  (`aihub:progress:v1`). Add accounts later behind one adapter, not in each page.
- **Parallel content pipelines.** The reference has several remark plugins
  (`lib/p5`, `lib/mermaid`) that inline sketches as base64 attributes and a
  separate browser bundle. Here one renderer (`Markdown.tsx`) maps fences to
  components. Keep it one renderer.
- **Large hand-written CSS per area.** Here one token file (`globals.css`) with
  semantic classes. If it grows past about 1,500 lines, split by area
  (`chrome`, `lesson`, `viz`, `quiz`) and keep the tokens in one place.
- **Build time.** The reference build takes about 12 minutes for 1,200 pages.
  Keep the lesson count moderate and prefer the outline-first approach so pages
  prerender in seconds.

## Next steps

1. Write the remaining lessons (send content and I will convert it to this format).
2. Add a content check script: every `available` lesson compiles, every quiz parses,
   every p5 sketch evaluates. Run it in CI.
3. Add a lesson-to-lesson search index export and a sitemap.
4. Add Vitest for `content.ts` and `progress.ts`, Playwright for the lesson flow.
5. Add an optional account layer (Supabase or Firebase) behind `progress.ts`.
6. Accessibility pass: keyboard alternatives for the p5 sketches (arrow keys
   already work in the gradient lesson; add the same to the vector lesson).
7. Replace the Pyodide CDN URL with a self-hosted copy for offline use.

## Known gaps in this first version

- Only six lessons have content; the rest are outlines.
- Sketches are mouse-driven first; touch works through p5's mouse events but
  has not been tested on a device.
- Search is client-side over titles and course names only, not lesson bodies.
