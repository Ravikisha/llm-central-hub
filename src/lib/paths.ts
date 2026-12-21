/**
 * Learning paths: the courses in the order they build on each other.
 * Edit here to add a path; courses are referred to by folder name.
 */
export const PATHS = [
  {
    id: "researcher",
    title: "Research path: from the maths to a paper",
    summary: "For people who want to read, reproduce and extend LLM research.",
    courses: ["math", "python", "ml", "dl", "nlp", "arch", "train", "multimodal", "research", "papers", "projects", "labs", "roadmap"],
  },
  {
    id: "engineer",
    title: "Engineering path: from the maths to a product",
    summary: "For people who build with models: retrieval, evaluation, serving and agents.",
    courses: ["math", "python", "computer-science", "nlp", "arch", "cpp", "hardware", "eng", "agents", "inference", "gpu", "compilers", "ops", "ecosystem", "projects", "labs", "capstones", "roadmap"],
  },
];
