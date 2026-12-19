"use client";

import { useEffect } from "react";
import { markLastOpened, setLessonDone, useProgress } from "@/lib/progress";

/** Marks the lesson done and remembers it as the place to resume. Filled when open, tonal when done. */
export function CompleteButton({ lessonKey }: { lessonKey: string }) {
  const p = useProgress();
  const done = !!p.completed[lessonKey];

  useEffect(() => {
    markLastOpened(lessonKey);
  }, [lessonKey]);

  return (
    <button
      type="button"
      className={`md-btn complete ${done ? "md-btn--tonal is-done" : "md-btn--filled"}`}
      aria-pressed={done}
      onClick={() => setLessonDone(lessonKey, !done)}
    >
      {done ? <span aria-hidden="true">✓</span> : null}
      {done ? "Completed" : "Mark as complete"}
    </button>
  );
}
