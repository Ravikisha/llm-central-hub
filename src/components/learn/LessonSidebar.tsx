"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import type { LessonMeta } from "@/lib/content";
import { useProgress } from "@/lib/progress";

const PERMANENT_QUERY = "(min-width: 1100px)";

/**
 * Course outline as an M3 navigation drawer. Permanent beside the reading column at 1100px and up;
 * below that it is a modal drawer opened from a text button in the top strip.
 */
export function LessonSidebar({
  courseSlug,
  courseTitle,
  lessons,
  current,
}: {
  courseSlug: string;
  courseTitle: string;
  lessons: LessonMeta[];
  current: string;
}) {
  const p = useProgress();
  const [open, setOpen] = useState(false);
  const navRef = useRef<HTMLElement>(null);
  const toggleRef = useRef<HTMLButtonElement>(null);
  const wasOpen = useRef(false);

  const close = () => setOpen(false);

  // Move focus into the drawer on open and back to the toggle on close (modal only).
  useEffect(() => {
    if (open) {
      navRef.current?.querySelector<HTMLElement>("a[href]")?.focus();
    } else if (wasOpen.current) {
      toggleRef.current?.focus();
    }
    wasOpen.current = open;
  }, [open]);

  // Modal behaviour while open: Escape closes, Tab stays inside the drawer, page scroll is locked.
  useEffect(() => {
    if (!open) return;
    const main = document.getElementById("main");
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    if (main) main.inert = true;

    function onKey(e: KeyboardEvent) {
      if (e.key === "Escape") {
        e.preventDefault();
        setOpen(false);
        return;
      }
      const nav = navRef.current;
      if (e.key !== "Tab" || !nav) return;
      const items = Array.from(nav.querySelectorAll<HTMLElement>("a[href], button:not([disabled])"));
      if (!items.length) return;
      const first = items[0];
      const last = items[items.length - 1];
      const active = document.activeElement;
      const inside = active instanceof Node && nav.contains(active);
      if (e.shiftKey && (!inside || active === first)) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && (!inside || active === last)) {
        e.preventDefault();
        first.focus();
      }
    }

    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onKey);
      document.body.style.overflow = prevOverflow;
      if (main) main.inert = false;
    };
  }, [open]);

  // Crossing into the permanent layout closes the modal state so nothing stays locked.
  useEffect(() => {
    const mq = window.matchMedia(PERMANENT_QUERY);
    const onChange = () => {
      if (mq.matches) setOpen(false);
    };
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  return (
    <>
      <div className="lesson__strip">
        <button
          ref={toggleRef}
          type="button"
          className="md-btn md-btn--text lesson__toggle"
          aria-expanded={open}
          aria-controls="lesson-nav"
          onClick={() => setOpen((v) => !v)}
        >
          Course lessons
        </button>
        <span className="lesson__strip-course">{courseTitle}</span>
      </div>

      <div
        className={`lesson__scrim${open ? " is-open" : ""}`}
        aria-hidden="true"
        onClick={close}
      />

      <nav
        ref={navRef}
        id="lesson-nav"
        className={`lesson__nav${open ? " is-open" : ""}`}
        aria-label="Course lessons"
        onClick={(e) => {
          // Following a lesson link closes the modal drawer; the page changes under it.
          if ((e.target as HTMLElement).closest("a[href]")) setOpen(false);
        }}
      >
        <Link className="lesson__course" href={`/courses/${courseSlug}`}>
          {courseTitle}
        </Link>
        <ol className="lesson__list">
          {lessons.map((l) => {
            const done = !!p.completed[`${courseSlug}/${l.slug}`];
            const isCurrent = l.slug === current;
            const classes = [
              "lesson__item",
              isCurrent ? "is-current" : "",
              done ? "is-done" : "",
            ]
              .filter(Boolean)
              .join(" ");
            return (
              <li key={l.slug} className={l.available ? undefined : "is-soon"}>
                <Link
                  href={`/courses/${courseSlug}/${l.slug}`}
                  aria-current={isCurrent ? "page" : undefined}
                  className={classes}
                >
                  <span className="lesson__check" aria-hidden="true">
                    {done ? "✓" : ""}
                  </span>
                  <span className="lesson__name">{l.title}</span>
                  {done ? <span className="lesson__sr"> (done)</span> : null}
                </Link>
              </li>
            );
          })}
        </ol>
      </nav>
    </>
  );
}
