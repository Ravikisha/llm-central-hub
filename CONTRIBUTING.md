# Contributing

Thanks for helping. Most contributions are lessons, fixes to lessons, or new interactive
figures.

## Before you start

- Open an issue first for a new course or a large change, so the plan can be agreed.
- Small fixes (a wrong number, a typo, a broken sketch) can go straight to a pull request.

## Setup

```bash
npm install
npm run dev
```

## Lesson checklist

Read [`docs/CONTENT-SPEC.md`](docs/CONTENT-SPEC.md) first. A lesson is ready when:

- [ ] Its slug and title match the course `index.md` exactly.
- [ ] It opens with the problem, then a picture (p5 sketch or Mermaid diagram) before any formula.
- [ ] Every symbol in a formula is named in words right after it.
- [ ] It has a worked example with real numbers, computed step by step.
- [ ] Its Python block runs in the browser and prints the numbers the example quotes.
- [ ] The p5 sketch uses the spec palette exactly, so it adapts to dark mode.
- [ ] It ends with a quiz of 3 to 4 questions, each with an explanation.
- [ ] Claims are textbook-level or cite the original paper by title and year. No invented
      numbers, benchmarks or citations.
- [ ] `npm run check:content` reports no errors.

## Code changes

- Keep to the design tokens in `src/styles/tokens.css` and the primitives in
  `src/styles/base.css`. Do not add raw colours to area stylesheets.
- Run `npx tsc --noEmit` and `npm run build` before opening a pull request.
- Keep pull requests focused: one lesson or one fix each.

## Reporting a problem in a lesson

Open an issue with the lesson URL, what is wrong, and what you expected. For a wrong
number, include the calculation that shows the right one.
