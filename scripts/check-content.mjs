// Validates course and lesson content before it is published.
// Usage: node scripts/check-content.mjs   (exit 1 on any error)
import fs from "node:fs";
import path from "node:path";
import matter from "gray-matter";

const ROOT = path.join(process.cwd(), "content", "courses");
const SUBJECTS = ["foundations", "math", "ml", "nlp", "arch", "train", "eng", "research"];
const errors = [];
const warnings = [];
const err = (f, m) => errors.push(`${f}: ${m}`);
const warn = (f, m) => warnings.push(`${f}: ${m}`);

function fences(body) {
  const out = [];
  const re = /^```([\w-]*)[^\n]*\n([\s\S]*?)^```/gm;
  let m;
  while ((m = re.exec(body))) out.push({ lang: m[1], code: m[2] });
  return out;
}

function checkBlock(file, { lang, code }) {
  if (lang === "quiz") {
    let data;
    try { data = JSON.parse(code); } catch (e) { return err(file, `quiz JSON invalid: ${e.message}`); }
    if (!Array.isArray(data.questions) || !data.questions.length) return err(file, "quiz has no questions");
    data.questions.forEach((q, i) => {
      if (!q.q) err(file, `quiz q${i + 1} missing "q"`);
      if (!Array.isArray(q.options) || q.options.length < 2) err(file, `quiz q${i + 1} needs 2+ options`);
      if (!Number.isInteger(q.answer) || q.answer < 0 || q.answer >= (q.options?.length ?? 0))
        err(file, `quiz q${i + 1} answer index out of range`);
      if (!q.explain) warn(file, `quiz q${i + 1} has no explain`);
    });
  } else if (lang === "p5") {
    const body = code.split("\n").filter((l) => !/^\s*\/\/\s*@/.test(l)).join("\n");
    if (!/function\s+sketch\s*\(\s*p\b/.test(body)) return err(file, "p5 block must define function sketch(p, size)");
    try { new Function(`${body}\nreturn sketch;`); } catch (e) { err(file, `p5 syntax error: ${e.message}`); }
    if (!/p\.setup\s*=/.test(body)) err(file, "p5 sketch has no p.setup");
    if (!/p\.draw\s*=/.test(body) && !/p\.setup[\s\S]*noLoop/.test(body)) warn(file, "p5 sketch has no p.draw");
  } else if (lang === "mermaid") {
    if (!/^\s*(flowchart|graph|sequenceDiagram|stateDiagram|classDiagram|erDiagram|gantt|mindmap|timeline)/m.test(code))
      err(file, "mermaid block does not start with a known diagram type");
  } else if (lang === "python") {
    if (!code.trim()) err(file, "empty python block");
  }
}

const dirs = fs.readdirSync(ROOT, { withFileTypes: true }).filter((d) => d.isDirectory());
let lessons = 0, interactiveLessons = 0;
for (const d of dirs) {
  const idxFile = path.join(ROOT, d.name, "index.md");
  if (!fs.existsSync(idxFile)) { err(d.name, "missing index.md"); continue; }
  const { data: c } = matter(fs.readFileSync(idxFile, "utf8"));
  const cf = `${d.name}/index.md`;
  for (const k of ["title", "code", "subject", "summary", "order"]) if (c[k] === undefined) err(cf, `missing ${k}`);
  if (c.subject && !SUBJECTS.includes(c.subject)) err(cf, `unknown subject "${c.subject}"`);
  if (!Array.isArray(c.lessons) || !c.lessons.length) err(cf, "no lessons listed");
  for (const l of c.lessons ?? []) {
    const f = `${d.name}/${l.slug}.md`;
    if (!/^[a-z0-9-]+$/.test(l.slug ?? "")) err(cf, `bad slug "${l.slug}"`);
    if (!l.title) err(cf, `lesson ${l.slug} has no title`);
    if (!l.minutes) warn(cf, `lesson ${l.slug} has no minutes`);
    const file = path.join(ROOT, d.name, `${l.slug}.md`);
    if (!fs.existsSync(file)) { warn(f, "listed but not written yet"); continue; }
    lessons++;
    const { data: m, content } = matter(fs.readFileSync(file, "utf8"));
    if (!m.title) err(f, "missing title");
    if (!m.summary) err(f, "missing summary");
    if (m.title && m.title !== l.title) warn(f, `title differs from index ("${m.title}" vs "${l.title}")`);
    const blocks = fences(content);
    const interactive = blocks.filter((b) => ["p5", "mermaid", "python", "quiz"].includes(b.lang));
    if (interactive.length) interactiveLessons++;
    if (!blocks.some((b) => b.lang === "quiz")) warn(f, "no quiz");
    if (!/\$\$|\$[^$\n]+\$/.test(content) && !/formula|equation/i.test(content)) warn(f, "no maths or code notation at all");
    const words = content.replace(/```[\s\S]*?```/g, "").split(/\s+/).length;
    if (words < 250) warn(f, `short prose (${words} words)`);
    if (words > 1400) warn(f, `long prose (${words} words), consider splitting`);
    if (!interactive.some((b) => b.lang === "p5" || b.lang === "mermaid")) warn(f, "no diagram or sketch");
    blocks.forEach((b) => checkBlock(f, b));
  }
  const listed = (c.lessons ?? []).map((l) => l.slug);
  const dupes = listed.filter((s, i) => listed.indexOf(s) !== i);
  for (const s of new Set(dupes)) err(cf, `slug listed twice: ${s}`);
  for (const file of fs.readdirSync(path.join(ROOT, d.name))) {
    if (!file.endsWith(".md") || file === "index.md") continue;
    const slug = file.slice(0, -3);
    if (!listed.includes(slug)) err(`${d.name}/${file}`, "lesson file not listed in index.md (would not be served)");
  }
}

console.log(`Checked ${dirs.length} courses, ${lessons} written lessons (${interactiveLessons} with interactive blocks).`);
for (const w of warnings) console.log(`warn  ${w}`);
for (const e of errors) console.log(`ERROR ${e}`);
console.log(errors.length ? `\n${errors.length} error(s).` : "\nNo errors.");
process.exit(errors.length ? 1 : 0);
