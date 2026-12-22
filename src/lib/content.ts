import fs from "node:fs";
import path from "node:path";
import matter from "gray-matter";
import GithubSlugger from "github-slugger";

/**
 * Server-side content loader.
 *
 * Content lives in `content/courses/<course>/`:
 *   index.md          course metadata + the ordered lesson list (frontmatter)
 *   <lesson>.md       one lesson body. A lesson listed in index.md with no
 *                     file is shown as "being written", so the outline can
 *                     be published before the content is.
 *
 * Everything here runs on the server (fs access). Client code receives
 * plain serialisable data only.
 */

export const SUBJECTS = {
  foundations: { label: "Foundations", color: "#9a6b00" },
  math: { label: "Mathematics", color: "#2446d8" },
  ml: { label: "Machine learning", color: "#0e8c7a" },
  nlp: { label: "Language", color: "#c2246b" },
  arch: { label: "Architectures", color: "#6a3fd0" },
  train: { label: "Training", color: "#b4232a" },
  eng: { label: "AI engineering", color: "#2f7d32" },
  research: { label: "Research", color: "#14181f" },
} as const;

export type Subject = keyof typeof SUBJECTS;

export interface LessonMeta {
  slug: string;
  title: string;
  minutes: number;
  /** True when a lesson file exists. */
  available: boolean;
}

export interface Course {
  slug: string;
  title: string;
  code: string;
  subject: Subject;
  summary: string;
  level: string;
  order: number;
  lessons: LessonMeta[];
}

export interface Heading {
  depth: 2 | 3;
  text: string;
  id: string;
}

export interface LessonPage {
  course: Course;
  lesson: LessonMeta;
  index: number;
  summary: string;
  body: string;
  headings: Heading[];
  prev: LessonMeta & { course: string } | null;
  next: LessonMeta & { course: string } | null;
}

const ROOT = path.join(process.cwd(), "content", "courses");

function readCourse(dir: string): Course | null {
  const file = path.join(ROOT, dir, "index.md");
  if (!fs.existsSync(file)) return null;
  const { data } = matter(fs.readFileSync(file, "utf8"));
  const lessons: LessonMeta[] = (data.lessons ?? []).map(
    (l: { slug: string; title: string; minutes?: number }) => ({
      slug: l.slug,
      title: l.title,
      minutes: l.minutes ?? 10,
      available: fs.existsSync(path.join(ROOT, dir, `${l.slug}.md`)),
    }),
  );
  return {
    slug: dir,
    title: data.title,
    code: data.code,
    subject: data.subject,
    summary: data.summary,
    level: data.level ?? "All levels",
    order: data.order ?? 0,
    lessons,
  };
}

export function getCourses(): Course[] {
  return fs
    .readdirSync(ROOT, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => readCourse(d.name))
    .filter((c): c is Course => c !== null)
    .sort((a, b) => a.order - b.order);
}

export function getCourse(slug: string): Course | null {
  if (!/^[a-z0-9-]+$/.test(slug)) return null;
  return readCourse(slug);
}

/** Headings for the table of contents, with the same ids rehype-slug makes. */
function extractHeadings(body: string): Heading[] {
  const slugger = new GithubSlugger();
  const out: Heading[] = [];
  let inFence = false;
  for (const line of body.split("\n")) {
    if (line.startsWith("```")) inFence = !inFence;
    if (inFence) continue;
    const m = /^(#{2,3})\s+(.+?)\s*$/.exec(line);
    if (m) {
      const text = m[2].replace(/[*_`]/g, "");
      out.push({
        depth: m[1].length as 2 | 3,
        text,
        id: slugger.slug(text),
      });
    }
  }
  return out;
}

export function getLesson(courseSlug: string, lessonSlug: string): LessonPage | null {
  const course = getCourse(courseSlug);
  if (!course) return null;
  const index = course.lessons.findIndex((l) => l.slug === lessonSlug);
  if (index === -1) return null;
  const lesson = course.lessons[index];

  let body = "";
  let summary = "";
  if (lesson.available) {
    const parsed = matter(
      // A Windows checkout has CRLF endings, which the block metadata parser does not expect.
      fs.readFileSync(path.join(ROOT, courseSlug, `${lessonSlug}.md`), "utf8").replace(/\r\n/g, "\n"),
    );
    body = parsed.content;
    summary = parsed.data.summary ?? "";
  }

  const prev = course.lessons[index - 1] ?? null;
  const next = course.lessons[index + 1] ?? null;

  return {
    course,
    lesson,
    index,
    summary,
    body,
    headings: extractHeadings(body),
    prev: prev ? { ...prev, course: course.slug } : null,
    next: next ? { ...next, course: course.slug } : null,
  };
}

/** Flat list of every lesson, for search and the "continue" card. */
export function getSearchIndex() {
  return getCourses().flatMap((c) =>
    c.lessons.map((l) => ({
      href: `/courses/${c.slug}/${l.slug}`,
      title: l.title,
      course: c.title,
      code: c.code,
      subject: c.subject,
      available: l.available,
    })),
  );
}
