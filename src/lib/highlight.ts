import {
  createCssVariablesTheme,
  createHighlighter,
  type Highlighter,
} from "shiki/bundle/web";

/**
 * Syntax highlighting, shared by the server (static code blocks) and the
 * browser (the editable Python runner).
 *
 * Uses a CSS-variables theme: each token's colour is a variable such as
 * --shiki-token-keyword. globals.css sets those variables, so the code palette
 * lives in one place and matches the rest of the page.
 */

const LANGS = ["python", "javascript", "typescript", "json", "bash", "html", "css"] as const;
const THEME = createCssVariablesTheme({
  name: "css-variables",
  variablePrefix: "--shiki-",
  fontStyle: true,
});

let highlighter: Promise<Highlighter> | null = null;

function getHighlighter(): Promise<Highlighter> {
  if (!highlighter) {
    highlighter = createHighlighter({ themes: [THEME], langs: [...LANGS] });
  }
  return highlighter;
}

/** Returns a complete <pre class="shiki">…</pre>. Unknown languages render as plain text. */
export async function highlight(code: string, lang: string): Promise<string> {
  const h = await getHighlighter();
  const language = (LANGS as readonly string[]).includes(lang) ? lang : "text";
  return h.codeToHtml(code, { lang: language, theme: "css-variables" });
}
