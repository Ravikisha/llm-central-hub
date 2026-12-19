"use client";

import { useEffect, useState } from "react";
import type { Heading } from "@/lib/content";

/** Table of contents. The heading nearest the top of the reading column is highlighted. */
export function LessonToc({ headings }: { headings: Heading[] }) {
  const [active, setActive] = useState<string | null>(headings[0]?.id ?? null);

  useEffect(() => {
    const els = headings
      .map((h) => document.getElementById(h.id))
      .filter((el): el is HTMLElement => el !== null);
    if (!els.length) return;
    const obs = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible.length) setActive(visible[0].target.id);
      },
      { rootMargin: "-80px 0px -65% 0px" },
    );
    els.forEach((el) => obs.observe(el));
    return () => obs.disconnect();
  }, [headings]);

  if (!headings.length) return null;
  return (
    <ul className="toc">
      {headings.map((h) => (
        <li key={h.id} className={`depth-${h.depth}`}>
          <a href={`#${h.id}`} className={active === h.id ? "is-active" : undefined}>
            {h.text}
          </a>
        </li>
      ))}
    </ul>
  );
}
