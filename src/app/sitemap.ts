import type { MetadataRoute } from "next";
import { getCourses } from "@/lib/content";
import { absoluteUrl } from "@/lib/seo";

export default function sitemap(): MetadataRoute.Sitemap {
  const pages = ["/", "/courses", "/labs", "/map", "/about"];
  for (const course of getCourses()) {
    pages.push(`/courses/${course.slug}`);
    for (const lesson of course.lessons) {
      if (lesson.available) pages.push(`/courses/${course.slug}/${lesson.slug}`);
    }
  }
  return pages.map((path) => ({ url: absoluteUrl(path) }));
}
