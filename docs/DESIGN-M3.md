# Design: Material 3 (M3) across the site

Source system: https://m3.material.io/ (colour roles, type scale, shape, elevation, motion, components).
Implementation: plain CSS custom properties in `src/styles/tokens.css`, shared primitives in
`src/styles/base.css`, one stylesheet per area. No Tailwind, no component library.

## Brief

A learning site for LLM, NLP and AI engineering. Readers are researchers and engineers who open
lessons to study, and come back to resume. The job: read a lesson, run its code and sketches,
tick it off, and see progress.

## Palette (M3 tonal roles, seed #3F4FB8)

Core: primary #3F4FB8, primary-container #DDE1FF, surface #FEF7FF, on-surface #1D1B20,
outline #79747E, error #BA1A1A. Subject colours (course accent, used as tonal chips and a small
marker on course cards): foundations #8A6D00, math #3F4FB8, ml #1E7D68, nlp #B3266B,
arch #6A4BC4, train #B3261E, eng #2E7D32, research #3B3F4A.

Dark scheme follows `prefers-color-scheme: dark` through the same role names. No manual toggle.

## Type

One family: Roboto (body and display), Roboto Mono (code). Scale from M3:
display-large 57/64, display-medium 45/52, display-small 36/44, headline-large 32/40,
headline-medium 28/36, headline-small 24/32, title-large 22/28, title-medium 16/24 (500),
title-small 14/20 (500), body-large 16/24, body-medium 14/20, body-small 12/16,
label-large 14/20 (500), label-medium 12/16 (500), label-small 11/16 (500).
Lesson body text uses body-large at 17px with 1.7 line height, measure about 70ch.

## Shape

xs 4px, sm 8px, md 12px, lg 16px, xl 28px, full 999px. Buttons and chips are full. Cards are md or lg.

## Elevation and surface

Use tonal surfaces first (surface-container-low/high). Shadows only for floating things (menus,
snackbars). No hard offset shadows.

## Motion

Standard easing cubic-bezier(0.2, 0, 0, 1). Durations: short 200ms, medium 300ms, long 500ms.
One page-load moment on the home page only. Respect `prefers-reduced-motion`.

## Layout

- Top app bar (small) on every page: wordmark, search bar (M3 search), navigation links.
- Home: display-medium headline, one filled "continue" card, two outlined path cards, course list.
- Course catalogue: subject filter chips, then course cards with a linear progress indicator.
- Lesson: navigation drawer on the left (permanent at 1100px+, modal below), article column
  about 720px, table of contents on the right at 1280px+, bottom pager of two buttons.
- Interactive blocks (sketch, diagram, runner, quiz): outlined card with a tonal header bar.
- Progress and about: plain surface pages in the same shell.

## Principles

1. Tonal, not shadowed. Hierarchy from surface containers and type scale.
2. One accent per page: primary for actions, subject colour only for course identity.
3. Every control has a visible focus ring (`--md-focus-ring`), reachable by keyboard.
4. Code never scrolls the page sideways: code blocks and the runner scroll inside themselves.
5. Copy is plain and active: "Mark as complete", "Run", "Resume".

## Ownership (one agent per area, no shared files)

| Area | Files |
|---|---|
| Foundation (lead) | docs/DESIGN-M3.md, src/styles/tokens.css, src/styles/base.css, src/app/globals.css |
| Shell | src/components/layout/*, src/app/layout.tsx, src/app/not-found.tsx, src/styles/shell.css |
| Home | src/app/page.tsx, src/components/learn/ContinueCard.tsx, src/styles/home.css |
| Catalogue | src/app/courses/page.tsx, src/app/courses/[course]/page.tsx, src/components/learn/CourseList.tsx, CourseOutline.tsx, ProgressLine.tsx, src/styles/courses.css |
| Lesson | src/app/courses/[course]/[lesson]/page.tsx, src/components/learn/LessonSidebar.tsx, LessonToc.tsx, CompleteButton.tsx, src/styles/lesson.css |
| Blocks | src/components/learn/Markdown.tsx, src/components/blocks/*, src/styles/blocks.css |
| Progress and about | src/app/progress/page.tsx, src/components/learn/ProgressPanel.tsx, src/app/about/page.tsx, src/styles/progress.css |

Each agent rewrites its own CSS file from scratch and may change class names in its own TSX only.
Shared primitives come from `base.css` (`md-btn`, `md-chip`, `md-card`, `md-progress`, `md-divider`).
