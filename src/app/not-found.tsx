import Link from "next/link";

export default function NotFound() {
  return (
    <main id="main" className="empty-state">
      <p className="md-label-large md-muted">Page not found</p>
      <h1 className="md-headline-medium">This page is not in the course.</h1>
      <p className="md-body-large md-muted">
        The lesson may have moved, or the link may be wrong.
      </p>
      <Link className="md-btn md-btn--filled" href="/courses">
        Browse the courses
      </Link>
    </main>
  );
}
