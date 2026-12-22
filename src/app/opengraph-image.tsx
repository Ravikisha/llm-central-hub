import { OG_SIZE, ogImage } from "@/lib/og";
import { SITE_NAME } from "@/lib/site";

export const size = OG_SIZE;
export const contentType = "image/png";
export const alt = `${SITE_NAME}: free courses from mathematics to large language models`;

export default function Image() {
  return ogImage(
    "Learn how language models work",
    "Free courses from mathematics to LLM training and AI engineering, with sketches and Python you can run.",
  );
}
