"use client";

import Link from "next/link";
import type { LessonMeta } from "@/lib/content";
import { useProgress } from "@/lib/progress";

/** The course's lessons in order as an M3 list, with done state. Unwritten lessons are listed, not linked. */
export function CourseOutline({ courseSlug, lessons }: { courseSlug: string; lessons: LessonMeta[] }) {
  const p = useProgress();
  return (
    <ol className="outline">
      {lessons.map((l) => {
        const done = !!p.completed[`${courseSlug}/${l.slug}`];
        const body = (
          <>
            <span className={`outline__mark ${done ? "is-done" : ""}`} aria-hidden="true">
              {done ? "✓" : ""}
            </span>
            <span className="outline__sr">{done ? "Completed: " : "Not completed: "}</span>
            <span className="md-title-medium outline__title">{l.title}</span>
            {l.available ? (
              <span className="md-label-medium outline__minutes">{l.minutes} min</span>
            ) : (
              <span className="md-label-small outline__badge">Being written</span>
            )}
            {l.available && (
              <span className="outline__chevron" aria-hidden="true">
                ›
              </span>
            )}
          </>
        );
        return (
          <li key={l.slug} className="outline__item">
            {l.available ? (
              <Link className="outline__row" href={`/courses/${courseSlug}/${l.slug}`}>
                {body}
              </Link>
            ) : (
              <div className="outline__row outline__row--static">{body}</div>
            )}
          </li>
        );
      })}
    </ol>
  );
}
