"use client";

import Link from "next/link";
import { useRef, useState, type CSSProperties } from "react";
import { exportProgress, importProgress, resetProgress, useProgress } from "@/lib/progress";

interface CourseInfo {
  slug: string;
  title: string;
  code: string;
  subject: string;
  lessons: { key: string; title: string; available: boolean }[];
}

/** Progress overview, export/import, and reset. Reset needs a second press. */
export function ProgressPanel({ courses }: { courses: CourseInfo[] }) {
  const p = useProgress();
  const fileInput = useRef<HTMLInputElement>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [armed, setArmed] = useState(false);

  const totalDone = courses.reduce((n, c) => n + c.lessons.filter((l) => p.completed[l.key]).length, 0);
  const totalLessons = courses.reduce((n, c) => n + c.lessons.filter((l) => l.available).length, 0);
  const quizCount = Object.keys(p.quizzes).length;
  const scored = Object.values(p.quizzes).filter((q) => q.total > 0);
  const avgScore = scored.length
    ? Math.round((scored.reduce((n, q) => n + q.best / q.total, 0) / scored.length) * 100)
    : null;

  function download() {
    const blob = new Blob([exportProgress()], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `llm-central-hub-progress-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
    setNotice("Exported. The file is in your downloads folder.");
  }

  async function importFile(file: File) {
    const result = importProgress(await file.text());
    setNotice(result.ok ? `Imported. ${result.added} new completed lessons.` : result.error);
  }

  return (
    <div className="pg-layout">
      <section className="pg-courses" aria-labelledby="pg-courses-title">
        <h2 id="pg-courses-title" className="md-title-large pg-section-title">
          Courses
        </h2>
        <ul className="pg-course-list">
          {courses.map((c) => {
            const done = c.lessons.filter((l) => p.completed[l.key]).length;
            const written = c.lessons.filter((l) => l.available).length;
            const quizzes = c.lessons.filter((l) =>
              Object.keys(p.quizzes).some((k) => k.startsWith(`${l.key}#`)),
            ).length;
            const ratio = written ? done / written : 0;
            return (
              <li
                key={c.slug}
                className="md-card md-card--outlined pg-course"
                style={{ "--pg-subject": `var(--subject-${c.subject})` } as CSSProperties}
              >
                <div className="pg-course__head">
                  <span className="pg-course__marker" aria-hidden="true" />
                  <Link href={`/courses/${c.slug}`} className="md-title-medium pg-course__title">
                    {c.title}
                  </Link>
                </div>
                <div
                  className="md-progress pg-course__bar"
                  style={{ "--md-progress": ratio } as CSSProperties}
                  aria-hidden="true"
                >
                  <span className="md-progress__bar" />
                </div>
                <p className="md-body-small pg-course__counts">
                  <span>
                    {done} of {written} lessons done
                  </span>
                  <span>
                    {quizzes} quiz{quizzes === 1 ? "" : "zes"} taken
                  </span>
                </p>
              </li>
            );
          })}
        </ul>
      </section>

      <aside className="pg-aside" aria-label="Progress summary and data">
        <section className="md-card md-card--filled-high pg-summary" aria-label="Summary">
          <dl className="pg-stats">
            <div className="pg-stat">
              <dt className="md-label-medium">Lessons completed</dt>
              <dd className="md-display-small pg-stat__value">
                {totalDone}
                <span className="pg-stat__of"> / {totalLessons}</span>
              </dd>
            </div>
            <hr className="md-divider" />
            <div className="pg-stat">
              <dt className="md-label-medium">Quizzes with a saved score</dt>
              <dd className="md-display-small pg-stat__value">{quizCount}</dd>
            </div>
            <hr className="md-divider" />
            <div className="pg-stat">
              <dt className="md-label-medium">Average quiz score</dt>
              <dd className="md-display-small pg-stat__value">{avgScore === null ? "–" : `${avgScore}%`}</dd>
            </div>
          </dl>
        </section>

        <section className="md-card md-card--outlined pg-actions" aria-label="Export, import and clear">
          <div className="pg-actions__row">
            <button type="button" className="md-btn md-btn--filled" onClick={download}>
              Export progress
            </button>
            <button
              type="button"
              className="md-btn md-btn--outlined"
              onClick={() => fileInput.current?.click()}
            >
              Import progress
            </button>
            <input
              ref={fileInput}
              type="file"
              accept="application/json,.json"
              hidden
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) importFile(f);
                e.target.value = "";
              }}
            />
          </div>

          {armed ? (
            <div className="pg-warning" role="alert">
              <p className="md-body-medium">
                This removes every completed lesson and quiz score in this browser. Export first if you want a
                copy. Press again to confirm.
              </p>
            </div>
          ) : null}

          <div className="pg-actions__row">
            {armed ? (
              <button
                type="button"
                className="md-btn md-btn--tonal pg-clear"
                onClick={() => {
                  resetProgress();
                  setArmed(false);
                  setNotice("Progress cleared in this browser.");
                }}
              >
                Press again to clear
              </button>
            ) : (
              <button type="button" className="md-btn md-btn--tonal pg-clear" onClick={() => setArmed(true)}>
                Clear progress
              </button>
            )}
          </div>
        </section>

        {notice ? (
          <p className="md-body-medium pg-notice" role="status" aria-live="polite">
            {notice}
          </p>
        ) : null}
      </aside>
    </div>
  );
}
