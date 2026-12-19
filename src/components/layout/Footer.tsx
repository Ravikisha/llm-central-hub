import Link from "next/link";
import { SITE_NAME } from "@/lib/site";

export function Footer() {
  return (
    <footer className="site-footer">
      <div className="site-footer__inner">
        <p>
          {SITE_NAME}. Free, self-paced, no account needed. Progress is kept in
          this browser.
        </p>
        <nav aria-label="Footer">
          <Link href="/courses">Courses</Link>
          <Link href="/about">About</Link>
        </nav>
      </div>
    </footer>
  );
}
