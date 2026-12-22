import type { Metadata } from "next";
import Link from "next/link";
import { JsonLd } from "@/components/brand/JsonLd";
import { SITE_DESCRIPTION, SITE_NAME, SITE_URL } from "@/lib/site";
import type { CSSProperties } from "react";
import { getCourses, getSearchIndex, SUBJECTS } from "@/lib/content";
import { PATHS } from "@/lib/paths";
import { HERO_SKETCH } from "@/lib/sketches/hero";
import { P5Sketch } from "@/components/blocks/P5Sketch";
import { ContinueCard } from "@/components/learn/ContinueCard";
import { CourseList } from "@/components/learn/CourseList";

export const metadata: Metadata = { alternates: { canonical: "/" } };

export default function Home() {
  const courses = getCourses();
  const index = getSearchIndex();
  const bySlug = Object.fromEntries(courses.map((c) => [c.slug, c]));
  const start = index.find((i) => i.href === "/courses/math/vectors-and-dot-products") ?? index[0];
  const lessonCount = courses.reduce((n, c) => n + c.lessons.length, 0);

  return (
    <main id="main" className="home">
      <JsonLd
        data={{
          "@context": "https://schema.org",
          "@type": "WebSite",
          name: SITE_NAME,
          url: SITE_URL,
          description: SITE_DESCRIPTION,
          inLanguage: "en",
        }}
      />
      <section className="home__hero" aria-labelledby="home-title">
        <div className="home__intro">
          <h1 id="home-title" className="md-display-medium home__title">
            Learn how language models work, one picture at a time.
          </h1>
          <p className="md-body-large home__lede">
            {courses.length} courses, from the first line of Python to training and serving an LLM.
            Every idea starts as a picture and ends in code you can run here.
          </p>
          <div className="home__actions">
            <Link className="md-btn md-btn--filled" href={start.href}>
              Start with vectors
            </Link>
            <Link className="md-btn md-btn--text" href="/courses">
              All {lessonCount} lessons
            </Link>
          </div>
          <ContinueCard
            items={index}
            start={{ href: start.href, title: start.title, course: start.course, code: start.code }}
          />
        </div>
        <figure className="md-card md-card--outlined home__figure">
          <P5Sketch code={HERO_SKETCH} title="Words as directions" height={340} />
          <figcaption className="md-body-medium md-muted home__caption">
            Words as directions. Press and drag: the three closest directions to your arrow light up.
          </figcaption>
        </figure>
      </section>

      <section className="home__section" aria-labelledby="home-paths">
        <div className="home__head">
          <h2 id="home-paths" className="md-headline-small">Two routes through the courses</h2>
          <p className="md-body-large md-muted">
            Both start with the mathematics and the Python. After that, you choose how deep to go into the model.
          </p>
        </div>
        <div className="home__paths">
          {PATHS.map((path) => (
            <article key={path.id} className="md-card md-card--outlined home__path">
              <h3 className="md-title-large">{path.title}</h3>
              <p className="md-body-medium md-muted">{path.summary}</p>
              <ul className="home__chips" aria-label={`Courses on the ${path.id} path`}>
                {path.courses.map((slug) => {
                  const c = bySlug[slug];
                  if (!c) return null;
                  return (
                    <li key={slug}>
                      <Link
                        className="md-chip md-chip--subject"
                        href={`/courses/${c.slug}`}
                        style={{ "--chip-color": SUBJECTS[c.subject].color } as CSSProperties}
                      >
                        {c.title}
                      </Link>
                    </li>
                  );
                })}
              </ul>
            </article>
          ))}
        </div>
      </section>

      <section className="home__section" id="courses" aria-labelledby="home-courses">
        <div className="home__head">
          <h2 id="home-courses" className="md-headline-small">Courses</h2>
          <p className="md-body-large md-muted">
            Each row is one course, in order. A course lists its lessons, and marks the ones still being written.
          </p>
        </div>
        <CourseList courses={courses} />
      </section>

      <section className="home__section" aria-labelledby="home-how">
        <div className="home__head">
          <h2 id="home-how" className="md-headline-small">What a lesson is made of</h2>
          <p className="md-body-large md-muted">Three parts, in this order every time.</p>
        </div>
        <div className="home__how">
          <div className="md-card home__step">
            <h3 className="md-title-medium">A picture</h3>
            <p className="md-body-medium md-muted">A sketch or a diagram you can change before any notation appears.</p>
          </div>
          <div className="md-card home__step">
            <h3 className="md-title-medium">A worked example</h3>
            <p className="md-body-medium md-muted">
              Real numbers, computed by hand, then checked by a short Python program you can edit.
            </p>
          </div>
          <div className="md-card home__step">
            <h3 className="md-title-medium">A check</h3>
            <p className="md-body-medium md-muted">Three or four questions. Your best score is saved in this browser.</p>
          </div>
        </div>
      </section>
    </main>
  );
}
