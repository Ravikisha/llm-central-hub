import { JsonLd } from "@/components/brand/JsonLd";
import { absoluteUrl, breadcrumbs, pageMeta } from "@/lib/seo";
import { SITE_NAME, SITE_URL } from "@/lib/site";
import type { Metadata } from "next";
import { notFound } from "next/navigation";
import type { CSSProperties } from "react";
import { getCourse, getCourses, SUBJECTS } from "@/lib/content";
import { CourseOutline } from "@/components/learn/CourseOutline";
import { ProgressLine } from "@/components/learn/ProgressLine";

export function generateStaticParams() {
  return getCourses().map((c) => ({ course: c.slug }));
}

export async function generateMetadata({ params }: { params: Promise<{ course: string }> }): Promise<Metadata> {
  const { course } = await params;
  const c = getCourse(course);
  return c
    ? pageMeta({
        title: c.title,
        description: c.summary,
        path: `/courses/${c.slug}`,
        image: `/courses/${c.slug}/opengraph-image`,
      })
    : {};
}

export default async function CoursePage({ params }: { params: Promise<{ course: string }> }) {
  const { course: slug } = await params;
  const course = getCourse(slug);
  if (!course) notFound();

  const keys = course.lessons.map((l) => `${course.slug}/${l.slug}`);
  const minutes = course.lessons.reduce((n, l) => n + l.minutes, 0);
  const written = course.lessons.filter((l) => l.available).length;

  return (
    <main id="main" className="wide course-page">
      <JsonLd
        data={{
          "@context": "https://schema.org",
          "@type": "Course",
          name: course.title,
          description: course.summary,
          url: absoluteUrl(`/courses/${course.slug}`),
          inLanguage: "en",
          isAccessibleForFree: true,
          educationalLevel: course.level,
          provider: { "@type": "Organization", name: SITE_NAME, url: SITE_URL },
        }}
      />
      <JsonLd
        data={breadcrumbs([
          ["Courses", "/courses"],
          [course.title, `/courses/${course.slug}`],
        ])}
      />
      <header
        className="md-card course-head"
        style={{ "--course-accent": `var(--subject-${course.subject})` } as CSSProperties}
      >
        <p className="md-label-large course-head__code">
          <span className="course-head__marker" aria-hidden="true" />
          <span>{course.code}</span>
          <span className="course-head__subject">{SUBJECTS[course.subject].label}</span>
        </p>
        <h1 className="md-headline-medium course-head__title">{course.title}</h1>
        <p className="md-body-large course-head__summary">{course.summary}</p>
        <dl className="course-head__meta">
          <div>
            <dt className="md-label-medium">Level</dt>
            <dd className="md-title-medium">{course.level}</dd>
          </div>
          <div>
            <dt className="md-label-medium">Lessons</dt>
            <dd className="md-title-medium">{course.lessons.length}</dd>
          </div>
          <div>
            <dt className="md-label-medium">Reading time</dt>
            <dd className="md-title-medium">About {minutes} min</dd>
          </div>
          <div>
            <dt className="md-label-medium">Written</dt>
            <dd className="md-title-medium">{written} of {course.lessons.length}</dd>
          </div>
        </dl>
        <ProgressLine keys={keys} total={course.lessons.length} />
      </header>

      <section className="course-outline" aria-labelledby="course-lessons-heading">
        <h2 id="course-lessons-heading" className="md-title-large course-outline__title">
          Lessons
        </h2>
        <CourseOutline courseSlug={course.slug} lessons={course.lessons} />
      </section>
    </main>
  );
}
