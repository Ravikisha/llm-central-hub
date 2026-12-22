import { pageMeta } from "@/lib/seo";
import type { Metadata } from "next";
import { getCourses } from "@/lib/content";
import { ProgressPanel } from "@/components/learn/ProgressPanel";
import { BookmarksSection } from "@/components/learn/LessonTools";

export const metadata: Metadata = {
  ...pageMeta({
    title: "Progress",
    description: "Your completed lessons and quiz scores, kept in this browser.",
    path: "/progress",
  }),
  robots: { index: false },
};

export default function ProgressPage() {
  const courses = getCourses().map((c) => ({
    slug: c.slug,
    title: c.title,
    code: c.code,
    subject: c.subject,
    lessons: c.lessons.map((l) => ({ key: `${c.slug}/${l.slug}`, title: l.title, available: l.available })),
  }));
  return (
    <main id="main" className="pg-page">
      <header className="pg-header">
        <h1 className="md-headline-medium pg-header__title">Your notebook</h1>
        <p className="md-body-large pg-header__lede">
          Everything here is saved in this browser only. Export a file to keep a copy or move to another
          browser, and import it there.
        </p>
      </header>
      <ProgressPanel courses={courses} />
      <BookmarksSection courses={courses} />
    </main>
  );
}
