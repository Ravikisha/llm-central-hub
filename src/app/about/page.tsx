import { pageMeta } from "@/lib/seo";
import type { Metadata } from "next";
import { SITE_NAME } from "@/lib/site";

export const metadata: Metadata = pageMeta({
    title: "About",
    description: `What ${SITE_NAME} teaches, and how it is built.`,
    path: "/about",
  });

export default function About() {
  return (
    <main id="main" className="pg-about">
      <article className="pg-about__body">
        <h1 className="md-headline-medium pg-about__title">About {SITE_NAME}</h1>
        <p className="md-body-large">
          A free, self-paced route from the first line of Python to the training and serving of large
          language models. It is for people who want to understand the machinery well enough to build on it,
          or to research it.
        </p>

        <h2 className="md-headline-medium pg-about__heading">How it is taught</h2>
        <p className="md-body-large">
          Each idea starts with a picture you can change: a sketch, a diagram, or a small simulation. The
          notation follows once the picture is clear. Then a worked example with real numbers, and a short
          Python program that reproduces it.
        </p>

        <h2 className="md-headline-medium pg-about__heading">What you need</h2>
        <p className="md-body-large">
          High-school algebra to start. The code runs in your browser, so there is nothing to install. The
          first course covers the Python you need.
        </p>

        <h2 className="md-headline-medium pg-about__heading">Your progress</h2>
        <section className="md-card md-card--outlined pg-about__card" aria-label="How progress is saved">
          <ul className="md-body-large pg-about__list">
            <li>Saved in this browser&apos;s local storage only. Nothing is sent to a server.</li>
            <li>Covers completed lessons, quiz scores and where you stopped.</li>
            <li>No account is needed.</li>
            <li>
              To keep a copy or move to another browser, export a file from the Progress page, then import it
              there.
            </li>
          </ul>
        </section>
      </article>
    </main>
  );
}
