"use client";

import type { CSSProperties } from "react";
import { useProgress } from "@/lib/progress";

/** Completion bar for one course. `keys` are "course/lesson" keys. The bar takes the course accent via CSS. */
export function ProgressLine({ keys, total }: { keys: string[]; total: number }) {
  const p = useProgress();
  const done = keys.filter((k) => p.completed[k]).length;
  const ratio = total ? done / total : 0;
  return (
    <span className="progress-line">
      <span
        className="md-progress"
        role="progressbar"
        aria-label="Course completion"
        aria-valuemin={0}
        aria-valuemax={total}
        aria-valuenow={done}
        aria-valuetext={`${done} of ${total} done`}
        style={{ "--md-progress": ratio } as CSSProperties}
      >
        <span className="md-progress__bar" />
      </span>
      <span className="md-label-medium progress-line__label">
        {done} of {total} done
      </span>
    </span>
  );
}
