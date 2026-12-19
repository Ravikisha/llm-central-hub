"use client";

import { useState } from "react";
import Link from "next/link";
import type { CSSProperties } from "react";
import type { Course, Subject } from "@/lib/content";
import { ProgressLine } from "./ProgressLine";

export interface SubjectOption {
  key: Subject;
  label: string;
}

type Filter = "all" | Subject;

/**
 * Course cards. Pass `subjects` to get the M3 filter chips (client-side, "All" is the default).
 * Without `subjects` the list is plain. Subject labels arrive as props because lib/content reads the
 * filesystem and cannot be imported into this client component.
 */
export function CourseList({ courses, subjects }: { courses: Course[]; subjects?: SubjectOption[] }) {
  const [filter, setFilter] = useState<Filter>("all");
  const shown = filter === "all" ? courses : courses.filter((c) => c.subject === filter);
  const labelOf = (key: Subject) => subjects?.find((s) => s.key === key)?.label ?? key;
  const options: { key: Filter; label: string }[] = subjects ? [{ key: "all", label: "All" }, ...subjects] : [];

  return (
    <>
      {subjects && (
        <>
          <div className="courses-filter" role="group" aria-label="Filter courses by subject">
            {options.map((opt) => {
              const pressed = filter === opt.key;
              return (
                <button
                  key={opt.key}
                  type="button"
                  className="md-chip courses-filter__chip"
                  aria-pressed={pressed}
                  onClick={() => setFilter(opt.key)}
                >
                  {pressed && (
                    <span className="courses-filter__check" aria-hidden="true">
                      ✓
                    </span>
                  )}
                  {opt.label}
                </button>
              );
            })}
          </div>

          <p className="md-body-small courses-status" role="status">
            Showing {shown.length} of {courses.length} courses
          </p>
        </>
      )}

      <ul className="course-list">
        {shown.map((c) => {
          const keys = c.lessons.map((l) => `${c.slug}/${l.slug}`);
          const written = c.lessons.filter((l) => l.available).length;
          return (
            <li key={c.slug}>
              <Link
                href={`/courses/${c.slug}`}
                className="md-card md-card--filled-high course-card"
                style={{ "--course-accent": `var(--subject-${c.subject})` } as CSSProperties}
              >
                <span className="course-card__top">
                  <span className="course-card__marker" aria-hidden="true" />
                  <span className="md-label-medium course-card__code">{c.code}</span>
                  <span className="md-label-medium">{labelOf(c.subject)}</span>
                </span>
                <span className="md-title-large course-card__title">{c.title}</span>
                <span className="md-body-medium course-card__summary">{c.summary}</span>
                <span className="md-label-large course-card__facts">
                  {c.level} · {c.lessons.length} lessons · {written} written
                </span>
                <ProgressLine keys={keys} total={c.lessons.length} />
              </Link>
            </li>
          );
        })}
      </ul>
    </>
  );
}
