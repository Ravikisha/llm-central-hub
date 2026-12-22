import { pageMeta } from "@/lib/seo";
import type { Metadata } from "next";
import Link from "next/link";
import type { CSSProperties } from "react";
import { getCourse, getLesson, SUBJECTS } from "@/lib/content";

export const metadata: Metadata = pageMeta({
    title: "Interactive AI and machine learning labs",
    description: "Guided experiments with interactive sketches and Python.",
    path: "/labs",
  });

export default function LabsPage() {
  const course = getCourse("labs");
  const subject = course?.subject ?? "eng";
  const labs = (course?.lessons ?? []).map((lesson) => {
    const page = getLesson("labs", lesson.slug);
    return {
      slug: lesson.slug,
      title: lesson.title,
      minutes: lesson.minutes,
      available: lesson.available,
      summary: page?.summary ?? "",
      href: `/courses/labs/${lesson.slug}`,
    };
  });
  const totalMinutes = labs.reduce((sum, lab) => sum + lab.minutes, 0);

  return (
    <main
      id="main"
      className="wide labs-page"
      style={{ "--labs-accent": `var(--subject-${subject})` } as CSSProperties}
    >
      <nav className="labs-nav" aria-label="Breadcrumb">
        <Link href="/courses" className="md-btn md-btn--text labs-back">
          <span aria-hidden="true">←</span>
          <span>Back to courses</span>
        </Link>
      </nav>

      <header className="labs-head">
        {course && (
          <p className="md-label-large labs-head__eyebrow">
            <span className="labs-head__marker" aria-hidden="true" />
            <span className="labs-head__code">{course.code}</span>
            <span>{SUBJECTS[course.subject].label}</span>
          </p>
        )}
        <h1 className="md-display-small labs-head__title">Labs</h1>
        <p className="md-body-large labs-head__lede">
          Labs are guided experiments that pair interactive sketches with Python. Change a parameter
          in the sketch, observe what moves, and reproduce the same numbers in code.
        </p>
        {labs.length > 0 && (
          <p className="md-label-large labs-head__meta">
            {labs.length} {labs.length === 1 ? "lab" : "labs"} · About {totalMinutes} min total
          </p>
        )}
      </header>

      <section aria-label="Interactive labs">
        {labs.length === 0 ? (
          <p className="md-body-large labs-empty">No labs are published yet.</p>
        ) : (
          <ul className="labs-grid">
            {labs.map((lab, index) => (
              <li key={lab.slug}>
                <article className="md-card md-card--filled-high labs-card">
                  <div className="labs-card__top">
                    <span className="md-label-medium labs-card__index" aria-hidden="true">
                      {String(index + 1).padStart(2, "0")}
                    </span>
                    <span className="md-label-medium labs-card__minutes">
                      {lab.minutes} min
                    </span>
                  </div>
                  <h2 className="md-title-large labs-card__title">{lab.title}</h2>
                  {lab.summary && (
                    <p className="md-body-medium labs-card__summary">{lab.summary}</p>
                  )}
                  <div className="labs-card__actions">
                    {lab.available ? (
                      <Link
                        href={lab.href}
                        className="md-btn md-btn--tonal labs-card__link"
                        aria-label={`Open ${lab.title}`}
                      >
                        Open lab
                      </Link>
                    ) : (
                      <span className="md-label-medium labs-card__badge">Being written</span>
                    )}
                  </div>
                </article>
              </li>
            ))}
          </ul>
        )}
      </section>
    </main>
  );
}
