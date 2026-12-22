import type { Metadata } from "next";
import { SITE_NAME, SITE_URL } from "@/lib/site";

/** Title, description, canonical link and share cards for one page. */
export function pageMeta({
  title,
  description,
  path,
  image = "/opengraph-image",
  type = "website",
}: {
  title: string;
  description: string;
  path: string;
  image?: string;
  type?: "website" | "article";
}): Metadata {
  const images = [{ url: image, width: 1200, height: 630, alt: `${title} on ${SITE_NAME}` }];
  return {
    title,
    description,
    alternates: { canonical: path },
    openGraph: { title, description, url: path, siteName: SITE_NAME, locale: "en_US", type, images },
    twitter: { card: "summary_large_image", title, description, images },
  };
}

export const absoluteUrl = (path: string) => new URL(path, SITE_URL).toString();

export function breadcrumbs(trail: Array<[name: string, path: string]>) {
  return {
    "@context": "https://schema.org",
    "@type": "BreadcrumbList",
    itemListElement: trail.map(([name, path], i) => ({
      "@type": "ListItem",
      position: i + 1,
      name,
      item: absoluteUrl(path),
    })),
  };
}
