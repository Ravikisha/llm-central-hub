"use client";

import Link from "next/link";
import type { CSSProperties } from "react";
import { useProgress } from "@/lib/progress";

export interface ContinueItem {
  href: string;
  title: string;
  course: string;
  code: string;
}

/** Resume card: the last lesson opened, or the first lesson for a new visitor. */
export function ContinueCard({ items, start }: { items: ContinueItem[]; start: ContinueItem }) {
  const p = useProgress();
  const last = p.last ? items.find((i) => i.href === `/courses/${p.last}`) : undefined;
  const target = last ?? start;

  // Course progress for the target's course, derived from the lesson hrefs alone.
  const courseHref = target.href.slice(0, target.href.lastIndexOf("/"));
  const lessons = items.filter((i) => i.href.startsWith(`${courseHref}/`));
  const done = lessons.filter((i) => p.completed[i.href.slice("/courses/".length)] !== undefined).length;
  const fraction = lessons.length ? done / lessons.length : 0;

  return (
    <Link className="md-card md-card--filled-high home-resume" href={target.href}>
      <span className="md-label-medium home-resume__label">
        {last ? "Pick up where you left off" : "New here? Start with the first lesson"}
      </span>
      <span className="md-title-large home-resume__title">{target.title}</span>
      <span className="md-body-medium md-muted">
        {target.code}, {target.course}
      </span>
      {lessons.length > 0 && (
        <span className="home-resume__progress">
          <span
            className="md-progress"
            role="progressbar"
            aria-label={`${target.course} progress`}
            aria-valuemin={0}
            aria-valuemax={lessons.length}
            aria-valuenow={done}
            style={{ "--md-progress": fraction } as CSSProperties}
          >
            <span className="md-progress__bar" />
          </span>
          <span className="md-body-small md-muted">
            {done} of {lessons.length} lessons done
          </span>
        </span>
      )}
    </Link>
  );
}
