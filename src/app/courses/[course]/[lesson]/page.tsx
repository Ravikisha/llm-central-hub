import { JsonLd } from "@/components/brand/JsonLd";
import { absoluteUrl, breadcrumbs, pageMeta } from "@/lib/seo";
import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import type { CSSProperties } from "react";
import { getCourses, getLesson, SUBJECTS } from "@/lib/content";
import { Markdown } from "@/components/learn/Markdown";
import { CompleteButton } from "@/components/learn/CompleteButton";
import { LessonTools } from "@/components/learn/LessonTools";
import { LessonSidebar } from "@/components/learn/LessonSidebar";
import { LessonToc } from "@/components/learn/LessonToc";

export function generateStaticParams() {
  return getCourses().flatMap((c) =>
    c.lessons.map((l) => ({ course: c.slug, lesson: l.slug })),
  );
}

type Params = Promise<{ course: string; lesson: string }>;

export async function generateMetadata({ params }: { params: Params }): Promise<Metadata> {
  const { course, lesson } = await params;
  const page = getLesson(course, lesson);
  if (!page) return {};
  return pageMeta({
    title: page.lesson.title,
    description: page.summary || page.course.summary,
    path: `/courses/${course}/${lesson}`,
    image: `/courses/${course}/opengraph-image`,
    type: "article",
  });
}

export default async function LessonPage({ params }: { params: Params }) {
  const { course: courseSlug, lesson: lessonSlug } = await params;
  const page = getLesson(courseSlug, lessonSlug);
  if (!page) notFound();

  const { course, lesson, body, headings, prev, next, summary } = page;
  const key = `${course.slug}/${lesson.slug}`;
  const total = course.lessons.length;
  const position = course.lessons.findIndex((l) => l.slug === lesson.slug) + 1;

  return (
    <div className="lesson" style={{ "--subject": SUBJECTS[course.subject].color } as CSSProperties}>
      <LessonSidebar
        courseSlug={course.slug}
        courseTitle={course.title}
        lessons={course.lessons}
        current={lesson.slug}
      />

      <article id="main" className="lesson__main">
        <JsonLd
          data={{
            "@context": "https://schema.org",
            "@type": "LearningResource",
            name: lesson.title,
            headline: lesson.title,
            description: summary || course.summary,
            url: absoluteUrl(`/courses/${key}`),
            inLanguage: "en",
            isAccessibleForFree: true,
            timeRequired: `PT${lesson.minutes}M`,
            educationalLevel: course.level,
            isPartOf: { "@type": "Course", name: course.title, url: absoluteUrl(`/courses/${course.slug}`) },
          }}
        />
        <JsonLd
          data={breadcrumbs([
            ["Courses", "/courses"],
            [course.title, `/courses/${course.slug}`],
            [lesson.title, `/courses/${key}`],
          ])}
        />
        <p className="lesson__crumb">
          <Link href="/courses">Courses</Link> / <Link href={`/courses/${course.slug}`}>{course.code}</Link>
        </p>
        <h1 className="lesson__title">{lesson.title}</h1>
        {summary ? <p className="lesson__summary">{summary}</p> : null}

        <div className="lesson__meta">
          <div className="lesson__facts">
            <span>{lesson.minutes} minutes</span>
            <span>{course.level}</span>
          </div>
          {lesson.available ? <CompleteButton lessonKey={key} /> : null}
        </div>

        {lesson.available ? <LessonTools key={key} lessonKey={key} /> : null}

        <div className="lesson__progress-row">
          <span className="lesson__progress-label">
            Lesson {position} of {total}
          </span>
          <div
            className="md-progress lesson__progress"
            role="progressbar"
            aria-label="Position in course"
            aria-valuemin={0}
            aria-valuemax={total}
            aria-valuenow={position}
            aria-valuetext={`Lesson ${position} of ${total}`}
            style={{ "--md-progress": total ? position / total : 0 } as CSSProperties}
          >
            <span className="md-progress__bar" />
          </div>
        </div>

        <div className="lesson__body">
          {lesson.available ? (
            <Markdown source={body} lessonKey={key} />
          ) : (
            <div className="lesson__draft">
              This lesson is being written. Its place in the course is shown in the outline, and it
              will open here when it is ready.
            </div>
          )}
        </div>

        <nav className="lesson__pager" aria-label="Previous and next lesson">
          {prev ? (
            <Link className="md-btn md-btn--text pager__link" href={`/courses/${prev.course}/${prev.slug}`}>
              <span className="pager__label">Previous</span>
              <span className="pager__title">{prev.title}</span>
            </Link>
          ) : (
            <span />
          )}
          {next ? (
            <Link
              className="md-btn md-btn--text pager__link pager__link--next"
              href={`/courses/${next.course}/${next.slug}`}
            >
              <span className="pager__label">Next</span>
              <span className="pager__title">{next.title}</span>
            </Link>
          ) : null}
        </nav>
      </article>

      <aside className="lesson__toc" aria-label="On this page">
        <p className="lesson__toc-title">On this page</p>
        <LessonToc headings={headings} />
      </aside>
    </div>
  );
}
