import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import rehypeSlug from "rehype-slug";
import type { ReactNode } from "react";
import { Mermaid } from "@/components/blocks/Mermaid";
import { P5Sketch } from "@/components/blocks/P5Sketch";
import { PythonRunner } from "@/components/blocks/PythonRunner";
import { Quiz } from "@/components/blocks/Quiz";
import { highlight } from "@/lib/highlight";

/**
 * Renders a lesson body. Fenced blocks become interactive components:
 *
 *   ```mermaid      diagram (flowchart, sequence, state, ...)
 *   ```p5           p5.js sketch, instance mode
 *   ```python       runnable Python (Pyodide), highlighted and editable
 *   ```quiz         JSON: { "questions": [{ q, options, answer, explain }] }
 *
 * Any other fence is highlighted at build time with Shiki.
 *
 * A block may open with metadata comments, which are stripped before use:
 *   // @title Dot product      (also # or %% as the comment marker)
 *   // @height 340
 *   // @caption What to notice
 */

type Meta = { title?: string; height?: number; caption?: string };

function splitMeta(code: string): { code: string; meta: Meta } {
  const lines = code.split("\n");
  const meta: Meta = {};
  let i = 0;
  for (; i < lines.length; i++) {
    const m = /^\s*(?:\/\/|#|%%)\s*@(\w+)\s*(.*)$/.exec(lines[i]);
    if (!m) break;
    const [, key, value] = m;
    if (key === "title") meta.title = value.trim();
    if (key === "caption") meta.caption = value.trim();
    if (key === "height") meta.height = Number(value) || undefined;
  }
  return { code: lines.slice(i).join("\n"), meta };
}

type CodeProps = { className?: string; children?: ReactNode };

function Block({ child, lang, lessonKey }: { child: CodeProps; lang: string; lessonKey?: string }) {
  const { code, meta } = splitMeta(String(child.children ?? "").replace(/\n$/, ""));
  switch (lang) {
    case "mermaid":
      return <Mermaid chart={code} caption={meta.caption} />;
    case "p5":
      return <P5Sketch code={code} title={meta.title} height={meta.height} caption={meta.caption} />;
    case "python":
      return <PythonRunner code={code} caption={meta.caption} />;
    case "quiz":
      return <Quiz data={code} lessonKey={lessonKey} />;
    default:
      return null;
  }
}

const INTERACTIVE = new Set(["mermaid", "p5", "python", "quiz"]);
const FENCE = /^```([\w+-]*)[^\n]*\n([\s\S]*?)^```/gm;

export async function Markdown({ source, lessonKey }: { source: string; lessonKey?: string }) {
  // Highlight every static code block up front; Shiki is async, the renderer is not.
  const highlighted = new Map<string, string>();
  for (const m of source.matchAll(FENCE)) {
    const lang = m[1];
    if (!lang || INTERACTIVE.has(lang)) continue;
    const code = m[2].replace(/\n$/, "");
    const key = `${lang}\n${code}`;
    if (!highlighted.has(key)) highlighted.set(key, await highlight(code, lang));
  }

  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm, remarkMath]}
      rehypePlugins={[rehypeSlug, rehypeKatex]}
      components={{
        pre({ children }) {
          const child = (Array.isArray(children) ? children[0] : children) as {
            props?: CodeProps;
          } | null;
          const lang = /language-(\S+)/.exec(child?.props?.className ?? "")?.[1] ?? "";
          if (child?.props && INTERACTIVE.has(lang)) {
            return <Block child={child.props} lang={lang} lessonKey={lessonKey} />;
          }
          const code = String(child?.props?.children ?? "").replace(/\n$/, "");
          const html = lang ? highlighted.get(`${lang}\n${code}`) : undefined;
          if (html) {
            // Shiki escapes the code itself; the HTML comes only from our own lesson files.
            return <div className="code" dangerouslySetInnerHTML={{ __html: html }} />;
          }
          return (
            <div className="code">
              <pre>{children}</pre>
            </div>
          );
        },
      }}
    >
      {source}
    </ReactMarkdown>
  );
}
