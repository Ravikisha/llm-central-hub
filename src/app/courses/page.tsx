import { pageMeta } from "@/lib/seo";
import type { Metadata } from "next";
import { getCourses, SUBJECTS, type Subject } from "@/lib/content";
import { CourseList, type SubjectOption } from "@/components/learn/CourseList";

export const metadata: Metadata = pageMeta({
    title: "All AI, ML and LLM courses",
    description: "Every course, in order, with its lessons and how far you have got.",
    path: "/courses",
  });

export default function CoursesPage() {
  const courses = getCourses();
  const present = new Set(courses.map((c) => c.subject));
  const subjects: SubjectOption[] = (Object.keys(SUBJECTS) as Subject[])
    .filter((key) => present.has(key))
    .map((key) => ({ key, label: SUBJECTS[key].label }));

  return (
    <main id="main" className="wide courses-page">
      <header className="courses-head">
        <h1 className="md-display-small courses-head__title">Courses</h1>
        <p className="md-body-large courses-head__lede">
          {courses.length} courses, in the order they build on each other. Filter by subject, or scroll the full list.
        </p>
      </header>
      <section aria-label="Course list">
        <CourseList courses={courses} subjects={subjects} />
      </section>
    </main>
  );
}
