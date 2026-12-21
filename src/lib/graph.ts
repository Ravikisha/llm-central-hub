/**
 * Prerequisite graph for courses under `content/courses/`.
 *
 * Each key is a course folder slug and its value lists the course folder
 * slugs it builds on directly (edge direction: prerequisite -> course).
 * Every key and entry matches an existing folder in `content/courses/`.
 */
export const PREREQUISITES = {
  python: [],
  cpp: [],
  "computer-science": [],
  math: ["python"],
  hardware: ["cpp"],
  ml: ["math"],
  dl: ["ml"],
  arch: ["dl"],
  nlp: ["dl"],
  multimodal: ["arch"],
  train: ["arch"],
  inference: ["arch", "hardware"],
  labs: ["arch", "nlp"],
  eng: ["nlp"],
  research: ["train"],
  gpu: ["inference", "hardware"],
  tracks: ["arch", "inference"],
  ops: ["computer-science", "train"],
  ecosystem: ["computer-science", "eng"],
  agents: ["eng"],
  projects: ["eng", "arch"],
  papers: ["research"],
  compilers: ["gpu"],
  roadmap: ["tracks"],
  capstones: ["agents", "projects"],
} as const satisfies Record<string, readonly string[]>;

export type GraphEdge = {
  from: string;
  to: string;
};

/**
 * Return direct prerequisite slugs for a course, restricted to slugs that
 * exist in `validSlugs`.
 */
export function getPrerequisites(
  slug: string,
  validSlugs?: ReadonlySet<string>,
): string[] {
  const list: readonly string[] =
    PREREQUISITES[slug as keyof typeof PREREQUISITES] ?? [];
  if (!validSlugs) return [...list];
  return list.filter((p) => validSlugs.has(p));
}

/**
 * Compute each course's column depth (0 for courses with no prerequisites,
 * otherwise 1 + the maximum depth of its prerequisites). Guards against cycles.
 */
export function getCourseDepths(slugs: readonly string[]): Map<string, number> {
  const valid = new Set(slugs);
  const memo = new Map<string, number>();
  const visiting = new Set<string>();

  function depthOf(slug: string): number {
    const cached = memo.get(slug);
    if (cached !== undefined) return cached;
    if (visiting.has(slug)) return 0;

    visiting.add(slug);
    const prereqs = getPrerequisites(slug, valid);
    let depth = 0;
    for (const p of prereqs) {
      depth = Math.max(depth, depthOf(p) + 1);
    }
    visiting.delete(slug);
    memo.set(slug, depth);
    return depth;
  }

  for (const slug of slugs) {
    depthOf(slug);
  }
  return memo;
}

/**
 * Flatten the prerequisite map into directed edges (prerequisite -> course)
 * restricted to courses in `slugs`.
 */
export function getPrerequisiteEdges(slugs: readonly string[]): GraphEdge[] {
  const valid = new Set(slugs);
  const edges: GraphEdge[] = [];
  for (const slug of slugs) {
    for (const prereq of getPrerequisites(slug, valid)) {
      edges.push({ from: prereq, to: slug });
    }
  }
  return edges;
}
