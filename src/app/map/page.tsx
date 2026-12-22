import { pageMeta } from "@/lib/seo";
import type { Metadata } from "next";
import Link from "next/link";
import type { CSSProperties } from "react";
import { getCourses, SUBJECTS, type Course, type Subject } from "@/lib/content";
import {
  getCourseDepths,
  getPrerequisiteEdges,
  getPrerequisites,
  PREREQUISITES,
} from "@/lib/graph";

export const metadata: Metadata = pageMeta({
    title: "AI learning roadmap: course knowledge map",
    description: "How every course builds on the ones before it, from Python and maths to compilers and capstones.",
    path: "/map",
  });

const NODE_W = 208;
const NODE_H = 76;
const COL_GAP = 48;
const ROW_GAP = 16;
const PAD_X = 24;
const PAD_TOP = 52;
const PAD_BOTTOM = 24;

interface PositionedNode {
  course: Course;
  depth: number;
  x: number;
  y: number;
}

function wrapTitle(title: string, maxChars = 24): string[] {
  const words = title.split(/\s+/);
  const lines: string[] = [];
  let current = "";

  for (const word of words) {
    const next = current ? `${current} ${word}` : word;
    if (next.length <= maxChars || !current) {
      current = next;
    } else {
      lines.push(current);
      current = word;
    }
  }
  if (current) lines.push(current);

  if (lines.length <= 2) return lines;
  return [lines[0], `${lines.slice(1).join(" ")}`];
}

function buildEdgePath(from: PositionedNode, to: PositionedNode): string {
  const x1 = from.x + NODE_W;
  const y1 = from.y + NODE_H / 2;
  const x2 = to.x;
  const y2 = to.y + NODE_H / 2;
  const dx = x2 - x1;
  const colSpan = to.depth - from.depth;

  if (colSpan > 1) {
    const cpx = Math.max(48, dx * 0.42);
    const bow = y2 >= y1 ? 18 : -18;
    return `M ${x1} ${y1} C ${x1 + cpx} ${y1 + bow}, ${x2 - cpx} ${y2 + bow}, ${x2} ${y2}`;
  }

  const midX = x1 + dx / 2;
  return `M ${x1} ${y1} C ${midX} ${y1}, ${midX} ${y2}, ${x2} ${y2}`;
}

export default function MapPage() {
  const courses = getCourses();
  const slugs = courses.map((c) => c.slug);
  const validSlugs = new Set(slugs);
  const bySlug = new Map(courses.map((c) => [c.slug, c]));

  const depths = getCourseDepths(slugs);
  const edges = getPrerequisiteEdges(slugs);

  const preferredOrder = new Map(
    Object.keys(PREREQUISITES).map((slug, idx) => [slug, idx]),
  );

  const maxDepth = Math.max(0, ...depths.values());
  const columns: Course[][] = Array.from({ length: maxDepth + 1 }, () => []);
  for (const course of courses) {
    const d = depths.get(course.slug) ?? 0;
    columns[d].push(course);
  }
  for (const col of columns) {
    col.sort((a, b) => {
      const ia = preferredOrder.get(a.slug) ?? Number.MAX_SAFE_INTEGER;
      const ib = preferredOrder.get(b.slug) ?? Number.MAX_SAFE_INTEGER;
      if (ia !== ib) return ia - ib;
      return a.order - b.order;
    });
  }

  const maxRows = Math.max(1, ...columns.map((col) => col.length));
  const svgWidth =
    PAD_X * 2 + columns.length * NODE_W + Math.max(0, columns.length - 1) * COL_GAP;
  const svgHeight =
    PAD_TOP + maxRows * NODE_H + Math.max(0, maxRows - 1) * ROW_GAP + PAD_BOTTOM;

  const nodes: PositionedNode[] = [];
  const nodeBySlug = new Map<string, PositionedNode>();

  columns.forEach((col, depth) => {
    const x = PAD_X + depth * (NODE_W + COL_GAP);
    col.forEach((course, row) => {
      const y = PAD_TOP + row * (NODE_H + ROW_GAP);
      const positioned: PositionedNode = { course, depth, x, y };
      nodes.push(positioned);
      nodeBySlug.set(course.slug, positioned);
    });
  });

  const dependentsBySlug = new Map<string, Course[]>();
  for (const edge of edges) {
    const target = bySlug.get(edge.to);
    if (!target) continue;
    const list = dependentsBySlug.get(edge.from) ?? [];
    list.push(target);
    dependentsBySlug.set(edge.from, list);
  }

  const presentSubjects = new Set(courses.map((c) => c.subject));
  const legendSubjects = (Object.keys(SUBJECTS) as Subject[]).filter((key) =>
    presentSubjects.has(key),
  );

  return (
    <main id="main" className="wide map-page">
      <header className="map-head">
        <h1 className="md-display-small map-head__title">Knowledge map</h1>
        <p className="md-body-large map-head__lede">
          All {courses.length} courses laid out in {columns.length} columns by prerequisite
          depth, with {edges.length} direct links showing what each course builds on. Select
          any node to open its course page.
        </p>
      </header>

      <ul className="map-legend" aria-label="Course subjects">
        {legendSubjects.map((key) => (
          <li
            key={key}
            className="map-legend__item md-body-small"
            style={{ "--map-accent": `var(--subject-${key})` } as CSSProperties}
          >
            <span className="map-legend__dot" aria-hidden="true" />
            {SUBJECTS[key].label}
          </li>
        ))}
      </ul>

      <section className="map-diagram" aria-labelledby="map-diagram-heading">
        <div className="map-diagram__bar">
          <h2 id="map-diagram-heading" className="md-title-medium map-diagram__title">
            Prerequisite graph
          </h2>
          <p className="md-body-small md-muted map-diagram__hint">
            Arrows run left to right from prerequisite to dependent course. Scroll horizontally
            on narrower screens.
          </p>
        </div>

        <div
          className="md-card md-card--outlined map-canvas"
          role="region"
          aria-label="Scrollable prerequisite graph"
          tabIndex={0}
        >
          <svg
            className="map-graph"
            width={svgWidth}
            height={svgHeight}
            viewBox={`0 0 ${svgWidth} ${svgHeight}`}
            aria-labelledby="map-svg-title map-svg-desc"
          >
            <title id="map-svg-title">Course prerequisite graph</title>
            <desc id="map-svg-desc">
              {courses.length} courses arranged in {columns.length} columns by depth with{" "}
              {edges.length} arrows pointing from prerequisite courses to the courses that
              build on them. A full text list of every edge follows below.
            </desc>

            <defs>
              <marker
                id="map-arrow"
                viewBox="0 0 10 8"
                refX="9"
                refY="4"
                markerWidth="7"
                markerHeight="6"
                orient="auto"
              >
                <path d="M 0 0 L 10 4 L 0 8 z" className="map-edge__arrow" />
              </marker>
            </defs>

            <g className="map-columns" aria-hidden="true">
              {columns.map((col, depth) => {
                const x = PAD_X + depth * (NODE_W + COL_GAP);
                return (
                  <g key={depth}>
                    <text x={x} y={24} className="map-col-label">
                      Depth {depth}
                    </text>
                    <text x={x} y={39} className="map-col-count">
                      {col.length} {col.length === 1 ? "course" : "courses"}
                    </text>
                  </g>
                );
              })}
            </g>

            <g className="map-edges" aria-hidden="true">
              {edges.map((edge) => {
                const from = nodeBySlug.get(edge.from);
                const to = nodeBySlug.get(edge.to);
                if (!from || !to) return null;
                return (
                  <path
                    key={`${edge.from}->${edge.to}`}
                    d={buildEdgePath(from, to)}
                    className="map-edge"
                    markerEnd="url(#map-arrow)"
                  />
                );
              })}
            </g>

            <g className="map-nodes">
              {nodes.map(({ course, x, y }) => {
                const prereqs = getPrerequisites(course.slug, validSlugs)
                  .map((s) => bySlug.get(s)?.title)
                  .filter((t): t is string => Boolean(t));
                const lines = wrapTitle(course.title);
                const accent = `var(--subject-${course.subject})`;
                const label =
                  prereqs.length > 0
                    ? `${course.title} (${course.code}). Builds on ${prereqs.join(", ")}.`
                    : `${course.title} (${course.code}). Starting course with no prerequisites.`;

                return (
                  <Link
                    key={course.slug}
                    href={`/courses/${course.slug}`}
                    className="map-node"
                    aria-label={label}
                  >
                    <rect
                      x={x}
                      y={y}
                      width={NODE_W}
                      height={NODE_H}
                      rx={12}
                      ry={12}
                      className="map-node__rect"
                    />
                    <rect
                      x={x + 1}
                      y={y + 10}
                      width={4}
                      height={NODE_H - 20}
                      rx={2}
                      fill={accent}
                      aria-hidden="true"
                    />
                    <text x={x + 14} y={y + 22} className="map-node__code">
                      {course.code}
                    </text>
                    <text x={x + 14} y={y + 42} className="map-node__title">
                      {lines.map((line, i) => (
                        <tspan key={i} x={x + 14} dy={i === 0 ? 0 : 16}>
                          {line}
                        </tspan>
                      ))}
                    </text>
                  </Link>
                );
              })}
            </g>
          </svg>
        </div>
      </section>

      <section className="map-fallback" aria-labelledby="map-list-heading">
        <div className="map-fallback__head">
          <h2 id="map-list-heading" className="md-headline-small map-fallback__title">
            Courses and prerequisite list
          </h2>
          <p className="md-body-medium md-muted map-fallback__lede">
            Text version of the same {edges.length} edges, ordered by depth for screen readers
            and no-JavaScript browsing.
          </p>
        </div>

        <ol className="map-depth-list">
          {columns.map((col, depth) => (
            <li key={depth} className="map-depth-group">
              <h3 className="md-title-small map-depth-group__title">Depth {depth}</h3>
              <ul className="map-course-list">
                {col.map((course) => {
                  const prereqs = getPrerequisites(course.slug, validSlugs)
                    .map((s) => bySlug.get(s))
                    .filter((c): c is Course => Boolean(c));
                  const unlocks = dependentsBySlug.get(course.slug) ?? [];

                  return (
                    <li
                      key={course.slug}
                      className="md-card map-course-item"
                      style={
                        { "--map-accent": `var(--subject-${course.subject})` } as CSSProperties
                      }
                    >
                      <div className="map-course-item__head">
                        <span className="map-course-item__dot" aria-hidden="true" />
                        <span className="md-label-medium map-course-item__code">
                          {course.code}
                        </span>
                        <Link
                          href={`/courses/${course.slug}`}
                          className="md-title-medium map-course-item__title"
                        >
                          {course.title}
                        </Link>
                      </div>

                      <p className="md-body-small map-course-item__edges">
                        <strong>Builds on:</strong>{" "}
                        {prereqs.length > 0 ? (
                          prereqs.map((p, idx) => (
                            <span key={p.slug}>
                              {idx > 0 ? ", " : null}
                              <Link href={`/courses/${p.slug}`}>
                                {p.title} ({p.code})
                              </Link>
                            </span>
                          ))
                        ) : (
                          <span className="md-muted">None (starting point)</span>
                        )}
                      </p>

                      {unlocks.length > 0 ? (
                        <p className="md-body-small map-course-item__edges">
                          <strong>Leads to:</strong>{" "}
                          {unlocks.map((u, idx) => (
                            <span key={u.slug}>
                              {idx > 0 ? ", " : null}
                              <Link href={`/courses/${u.slug}`}>
                                {u.title} ({u.code})
                              </Link>
                            </span>
                          ))}
                        </p>
                      ) : null}
                    </li>
                  );
                })}
              </ul>
            </li>
          ))}
        </ol>
      </section>
    </main>
  );
}
