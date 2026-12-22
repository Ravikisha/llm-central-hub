import { getCourse, getCourses } from "@/lib/content";
import { OG_SIZE, ogImage } from "@/lib/og";
import { SITE_NAME } from "@/lib/site";

export const size = OG_SIZE;
export const contentType = "image/png";
export const alt = `Course on ${SITE_NAME}`;

export function generateStaticParams() {
  return getCourses().map((c) => ({ course: c.slug }));
}

export default async function Image({ params }: { params: Promise<{ course: string }> }) {
  const { course: slug } = await params;
  const course = getCourse(slug);
  return ogImage(course?.title ?? SITE_NAME, course?.summary ?? "");
}
