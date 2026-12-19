"use client";

import { useEffect, useState } from "react";
import { highlight } from "@/lib/highlight";

/**
 * Runnable Python in the page, via Pyodide (CPython compiled to WebAssembly).
 * The interpreter (~10 MB) is fetched only when the reader first presses Run,
 * and is shared by every runner on the page.
 *
 * The source is highlighted by an overlay behind a transparent textarea, so
 * the text stays editable. Until the highlighter loads, the plain text shows.
 */

const PYODIDE_VERSION = "0.27.7";
const PYODIDE_BASE = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Pyodide = any;
let pyPromise: Promise<Pyodide> | null = null;

function getPyodide(): Promise<Pyodide> {
  if (!pyPromise) {
    pyPromise = (async () => {
      const mod = await import(
        /* webpackIgnore: true */ /* turbopackIgnore: true */ `${PYODIDE_BASE}pyodide.mjs`
      );
      return mod.loadPyodide({ indexURL: PYODIDE_BASE });
    })();
    pyPromise.catch(() => (pyPromise = null));
  }
  return pyPromise;
}

type Status = "idle" | "loading" | "running" | "done" | "error";

export function PythonRunner({ code, caption }: { code: string; caption?: string }) {
  const [src, setSrc] = useState(code);
  const [html, setHtml] = useState<string | null>(null);
  const [output, setOutput] = useState("");
  const [status, setStatus] = useState<Status>("idle");

  // Re-highlight on every edit. A trailing newline keeps the last line's
  // height in step with the textarea.
  useEffect(() => {
    let alive = true;
    highlight(src + "\n", "python")
      .then((h) => alive && setHtml(h))
      .catch(() => alive && setHtml(null));
    return () => {
      alive = false;
    };
  }, [src]);

  async function run() {
    setStatus("loading");
    setOutput("");
    try {
      const py = await getPyodide();
      const lines: string[] = [];
      py.setStdout({ batched: (s: string) => lines.push(s) });
      py.setStderr({ batched: (s: string) => lines.push(s) });
      setStatus("running");
      await py.loadPackagesFromImports(src);
      await py.runPythonAsync(src);
      setOutput(lines.join("\n") || "(no output)");
      setStatus("done");
    } catch (e) {
      setOutput(e instanceof Error ? e.message : String(e));
      setStatus("error");
    }
  }

  const busy = status === "loading" || status === "running";
  const rows = Math.min(14, src.split("\n").length + 1);

  return (
    <figure className="viz viz--python">
      <div className="viz__bar">
        <span className="viz__tag">python</span>
        <span className="viz__title">Run in your browser</span>
        <span className="viz__lib">Pyodide</span>
        <span className="viz__controls">
          <button type="button" className="viz__btn viz__btn--primary" onClick={run} disabled={busy}>
            {status === "loading" ? "Loading Python…" : status === "running" ? "Running…" : "Run"}
          </button>
        </span>
      </div>
      <div className="py__wrap">
        {html ? (
          <div
            className="py__hl"
            aria-hidden="true"
            // Shiki escapes the source; this HTML is built from the reader's own text.
            dangerouslySetInnerHTML={{ __html: html }}
          />
        ) : null}
        <textarea
          className={`py__src ${html ? "is-highlighted" : ""}`}
          value={src}
          onChange={(e) => setSrc(e.target.value)}
          onScroll={(e) => {
            const hl = e.currentTarget.parentElement?.querySelector<HTMLElement>(".py__hl");
            if (hl) {
              hl.scrollTop = e.currentTarget.scrollTop;
              hl.scrollLeft = e.currentTarget.scrollLeft;
            }
          }}
          spellCheck={false}
          rows={rows}
          aria-label="Python source, editable"
        />
      </div>
      {status !== "idle" ? (
        <pre className={`py__out py__out--${status}`} aria-live="polite">
          {output || (busy ? "…" : "")}
        </pre>
      ) : null}
      {caption ? <figcaption className="viz__caption">{caption}</figcaption> : null}
    </figure>
  );
}
