"use client";

import Link from "next/link";
import { useEffect, useId, useRef, useState, type CSSProperties } from "react";
import { MAX_NOTE_LENGTH, setBookmark, setNote, useProgress } from "@/lib/progress";

export interface BookmarkCourseInfo {
  slug: string;
  title: string;
  code: string;
  subject: string;
  lessons: { key: string; title: string; available: boolean }[];
}

/** Bookmark toggle button and private per-lesson notes stored in localStorage. */
export function LessonTools({ lessonKey }: { lessonKey: string }) {
  const p = useProgress();
  const bookmarked = !!p.bookmarks?.[lessonKey];
  const savedNote = p.notes?.[lessonKey] ?? "";

  const noteId = useId();
  const statusId = useId();
  const [draft, setDraft] = useState<string | null>(null);
  const [saved, setSaved] = useState(false);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current) clearTimeout(timerRef.current);
    };
  }, []);

  const value = draft ?? savedNote;

  function flashSaved() {
    setSaved(true);
    if (timerRef.current) clearTimeout(timerRef.current);
    timerRef.current = setTimeout(() => setSaved(false), 2000);
  }

  function handleBlur() {
    if (draft === null) return;
    const clamped = draft.slice(0, MAX_NOTE_LENGTH);
    if (clamped !== savedNote) {
      setNote(lessonKey, clamped);
      flashSaved();
    }
    setDraft(null);
  }

  return (
    <section className="lesson-tools" aria-label="Bookmark and notes">
      <div className="lesson-tools__bar">
        <button
          type="button"
          className={`md-btn lesson-tools__bookmark ${bookmarked ? "md-btn--tonal" : "md-btn--outlined"}`}
          aria-pressed={bookmarked}
          onClick={() => setBookmark(lessonKey, !bookmarked)}
        >
          <svg
            width="16"
            height="16"
            viewBox="0 0 24 24"
            fill={bookmarked ? "currentColor" : "none"}
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <path d="M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z" />
          </svg>
          {bookmarked ? "Bookmarked" : "Bookmark"}
        </button>
      </div>

      <div className="md-card md-card--outlined lesson-tools__notes">
        <div className="lesson-tools__notes-head">
          <label htmlFor={noteId} className="md-label-large lesson-tools__label">
            Lesson notes
          </label>
          <span
            id={statusId}
            className={`md-label-medium lesson-tools__status${saved ? " is-visible" : ""}`}
            role="status"
            aria-live="polite"
          >
            {saved ? "Saved" : ""}
          </span>
        </div>
        <textarea
          id={noteId}
          className="lesson-tools__textarea"
          rows={3}
          maxLength={MAX_NOTE_LENGTH}
          placeholder="Write a note for this lesson (saves when you click away)…"
          value={value}
          onChange={(e) => {
            setSaved(false);
            setDraft(e.target.value.slice(0, MAX_NOTE_LENGTH));
          }}
          onBlur={handleBlur}
          aria-describedby={statusId}
        />
        <div className="lesson-tools__footer">
          <span className="md-body-small md-muted">Saved in this browser only.</span>
          <span className="md-body-small md-muted lesson-tools__count">
            {value.length} / {MAX_NOTE_LENGTH}
          </span>
        </div>
      </div>
    </section>
  );
}

/** Bookmarked lessons list for the progress page. */
export function BookmarksSection({ courses }: { courses: BookmarkCourseInfo[] }) {
  const p = useProgress();

  const items = courses.flatMap((course) =>
    course.lessons
      .filter((lesson) => p.bookmarks?.[lesson.key])
      .map((lesson) => {
        const [, lessonSlug] = lesson.key.split("/");
        return {
          key: lesson.key,
          title: lesson.title,
          href: `/courses/${course.slug}/${lessonSlug}`,
          courseTitle: course.title,
          courseCode: course.code,
          subject: course.subject,
          note: p.notes?.[lesson.key] ?? "",
        };
      }),
  );

  return (
    <section className="pg-bookmarks" aria-labelledby="pg-bookmarks-title">
      <h2 id="pg-bookmarks-title" className="md-title-large pg-section-title">
        Bookmarks
      </h2>
      {items.length === 0 ? (
        <p className="md-body-medium md-muted pg-bookmarks__empty">
          No bookmarked lessons yet. Open any lesson and press Bookmark to save it here.
        </p>
      ) : (
        <ul className="pg-bookmark-list">
          {items.map((item) => (
            <li
              key={item.key}
              className="md-card md-card--outlined pg-bookmark"
              style={{ "--pg-subject": `var(--subject-${item.subject})` } as CSSProperties}
            >
              <div className="pg-bookmark__head">
                <div className="pg-bookmark__meta">
                  <span className="pg-course__marker" aria-hidden="true" />
                  <div className="pg-bookmark__text">
                    <Link href={item.href} className="md-title-medium pg-bookmark__title">
                      {item.title}
                    </Link>
                    <span className="md-body-small md-muted">
                      {item.courseCode} · {item.courseTitle}
                    </span>
                  </div>
                </div>
                <button
                  type="button"
                  className="md-btn md-btn--text pg-bookmark__remove"
                  onClick={() => setBookmark(item.key, false)}
                  aria-label={`Remove bookmark for ${item.title}`}
                >
                  Remove
                </button>
              </div>
              {item.note ? <p className="md-body-small md-muted pg-bookmark__note">{item.note}</p> : null}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
