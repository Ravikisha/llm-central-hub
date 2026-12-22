---
title: "AI engineer track"
summary: "A 12-week plan for engineers building reliable LLM applications with retrieval, structured outputs, tool use, evaluation and monitoring."
---

Most real-world LLM products do not start by training a new model from scratch. They start with an existing model and wrap it in retrieval, clear prompts, schema checks, tool calls, evaluations and cost controls. An AI engineer turns a capable but unpredictable text generator into software a team can test, monitor and ship.

Drag left and right across the chart below to change your weekly study pace from 4 to 20 hours. Watch how the total 12-week budget and each phase's allocated hours update immediately.

```p5
// @title Twelve-week AI engineer study budget
// @height 340
// @caption Drag left and right to adjust weekly hours (4 to 20 h/week).
function sketch(p, size) {
  var hpw = 8;
  var phases = [
    { label: "Foundations", weeks: 2 },
    { label: "Retrieval and prompts", weeks: 3 },
    { label: "Agents and multimodal", weeks: 2 },
    { label: "Eval and safety", weeks: 2 },
    { label: "Ops and shipping", weeks: 1 },
    { label: "Capstone build", weeks: 2 }
  ];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      hpw = Math.round(p.constrain(p.map(p.mouseX, 20, p.width - 20, 4, 20), 4, 20));
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 165, R = p.width - 54, T = 54, B = p.height - 34;
    var maxH = 3 * 20;
    var rowH = (B - T) / phases.length;
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Weekly pace: " + hpw + " h/week  |  12-week total: " + (hpw * 12) + " h", 18, 16);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 60; g += 20) {
      var gx = L + (g / maxH) * (R - L);
      p.line(gx, T, gx, B);
      p.noStroke();
      p.fill(110, 118, 129);
      p.textAlign(p.CENTER, p.TOP);
      p.text(g + " h", gx, B + 6);
      p.stroke(20, 24, 31, 30);
    }
    for (var i = 0; i < phases.length; i++) {
      var hrs = phases[i].weeks * hpw;
      var y = T + i * rowH + 8;
      var bh = rowH - 16;
      var w = (hrs / maxH) * (R - L);
      p.noStroke();
      p.fill(20, 24, 31);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(phases[i].label, L - 10, y + bh / 2);
      if (i === 1) { p.fill(255, 79, 31); }
      else if (i === 5) { p.fill(14, 140, 122); }
      else { p.fill(36, 70, 216); }
      p.rect(L, y, w, bh, 4);
      p.fill(20, 24, 31);
      p.textAlign(p.LEFT, p.CENTER);
      p.text(hrs + " h", L + w + 8, y + bh / 2);
    }
  };
}
```

## The role

AI engineers sit between software engineering and applied modelling. Day to day, they design retrieval pipelines, enforce structured outputs, wire up external tools, test for hallucinations and prompt injections, and measure latency and token spend in production. Instead of asking whether a model can answer once in a chat window, they ask whether it clears an automated evaluation suite reliably across hundreds of messy user queries.

Software habits matter here as much as model intuition. Versioned prompts, deterministic schemas, clear fallback messages, and honest offline tests separate a weekend prototype from a dependable feature.

## What it covers in this site

This track spans eleven existing course folders (named here in plain text): `python` and `math` refresh data structures, arrays and similarity scoring. `nlp` explains tokens, context limits and language modelling basics. `eng` is the core spine, covering retrieval-augmented generation, hybrid keyword and dense search, reranking, structured outputs, evaluation pipelines and prompt caching. `agents` covers tool-calling loops, shared tool protocols and multi-agent failure modes. `multimodal` extends those patterns to images and documents. `ecosystem` and `ops` cover pipelines, sandboxing, streaming APIs, monitoring and incident response. `labs`, `projects` and `capstones` provide hands-on builds.

## Twelve-week study plan

The table below uses the default illustrative pace of 8 hours per week (96 hours total). Adjust the weekly target in the sketch above to match your own schedule.

| Week | Hours | Course folders | Main output |
|---|---|---|---|
| 1 | 8 | `python`, `math` | Cosine similarity and JSON parsing script |
| 2 | 8 | `nlp` | Token counting and context budget notes |
| 3 | 8 | `eng` | Prompt template with structured JSON schema check |
| 4 | 8 | `eng` | BM25, dense and hybrid retrieval prototype |
| 5 | 8 | `eng`, `labs` | Reranking comparison and recall-at-$k$ notes |
| 6 | 8 | `agents` | Single-agent ReAct tool loop with error guards |
| 7 | 8 | `agents`, `multimodal` | MCP tool or document-OCR extraction workflow |
| 8 | 8 | `eng`, `agents` | Task evaluation dataset, rubric and agent harness |
| 9 | 8 | `eng`, `ecosystem` | Prompt-injection tests and tool-sandbox plan |
| 10 | 8 | `ops`, `projects` | Streaming API logs, tracing and CI eval gate |
| 11 | 8 | `capstones` | Retrieval assistant with citations and tool call |
| 12 | 8 | `capstones` | Eval report, latency budget and demo notes |

Treat the twelve weeks as three four-week checkpoints:

- **Weeks 1 to 4 (retrieval):** Master token limits, schema validation and hybrid retrieval. Verify where BM25 beats dense vectors (exact codes, IDs) and fuse both lists cleanly.
- **Weeks 5 to 8 (tools and evals):** Add reranking, a guarded tool loop, one document or image extractor and an automated eval suite with unanswerable prompts.
- **Weeks 9 to 12 (safety and shipping):** Test prompt injections, bound tool permissions, log traces and token spend, and wire evals into CI.

## The formulas

Total study hours across the 12 weeks follow a simple sum:

$$
H_{\text{total}} = \sum_{w=1}^{12} h_w
$$

Here $H_{\text{total}}$ is total hours and $h_w$ is hours studied in week $w$. When designing a retrieval application, total request latency splits into stages:

$$
L = L_{\text{ret}} + L_{\text{rerank}} + L_{\text{prefill}} + n_{\text{out}} \cdot t_{\text{tok}}
$$

Here $L$ is end-to-end latency in milliseconds, $L_{\text{ret}}$ is retrieval time, $L_{\text{rerank}}$ is reranking time, $L_{\text{prefill}}$ is prompt processing time, $n_{\text{out}}$ is generated output tokens, and $t_{\text{tok}}$ is milliseconds per generated token.

## The worked example

At an illustrative 8 hours per week, the 12-week budget is 96 hours: 16 h (16.7%) in foundations, 24 h (25.0%) in retrieval and prompts, 16 h (16.7%) in agents and multimodal workflows, 16 h (16.7%) in evaluation and safety, 8 h (8.3%) in ops and shipping, and 16 h (16.7%) in the capstone build.

Now inspect an illustrative latency budget for a grounded support assistant: retrieval takes 45 ms, reranking takes 80 ms, prompt prefill takes 120 ms, and generating 150 output tokens at 14 ms per token takes 2100 ms. End-to-end latency is 2345 ms (2.345 s), meaning token generation accounts for 89.6% of total wait time.

On token volume, assume each query sends 1400 input tokens (prompt plus retrieved passages) and generates 150 output tokens. Across 1,000 queries, the app processes 1400k input tokens and 150k output tokens, an input-to-output ratio of 9.33. Those ratios guide where caching, shorter chunks or concise outputs save the most time and money.

## Code

This Python block reproduces every study-hour, latency and token-volume figure above.

```python
phase_hours = {
    "Foundations (w1-w2)": 2 * 8,
    "Retrieval & prompting (w3-w5)": 3 * 8,
    "Agents & multimodal (w6-w7)": 2 * 8,
    "Eval & safety (w8-w9)": 2 * 8,
    "Ops & shipping (w10)": 1 * 8,
    "Capstone build (w11-w12)": 2 * 8,
}
total = sum(phase_hours.values())
print("AI track total hours:", total)
for name, hrs in phase_hours.items():
    print(f"  {name}: {hrs} h ({round(100 * hrs / total, 1)}%)")

ret_ms, rerank_ms, prompt_ms, decode_tokens, ms_per_tok = 45, 80, 120, 150, 14
decode_ms = decode_tokens * ms_per_tok
total_ms = ret_ms + rerank_ms + prompt_ms + decode_ms
print("RAG latency ms -> ret:", ret_ms, "rerank:", rerank_ms, "prefill:", prompt_ms,
      "decode:", decode_ms, "total:", total_ms, f"({round(total_ms / 1000, 3)} s)")
print("Decode share %:", round(100 * decode_ms / total_ms, 1))

input_tok_per_q = 1400
output_tok_per_q = 150
total_in_k = 1000 * input_tok_per_q / 1000
total_out_k = 1000 * output_tok_per_q / 1000
print("Per 1,000 queries -> input:", int(total_in_k), "k tokens, output:", int(total_out_k),
      "k tokens, ratio in/out:", round(input_tok_per_q / output_tok_per_q, 2))
```

## Skills checklist

Verify each item on messy inputs rather than happy-path prompts.

**Retrieval and structured output**
- [ ] Fuse BM25 with dense search via reciprocal rank fusion, measuring recall at $k$ before tuning prompts.
- [ ] Enforce strict JSON schemas with retry or fallback handling for malformed outputs.
- [ ] Track prompt, context and output token budgets, applying prompt caching for repeated prefixes.

**Tool use and multimodal workflows**
- [ ] Write narrow tool schemas (or an MCP server) with timeouts, step caps and clear errors.
- [ ] Cite retrieved chunk IDs inline and abstain cleanly when evidence is missing.
- [ ] Extract structured fields from scanned documents or images and check against a hand-labelled sample.

**Evaluation, safety and operations**
- [ ] Keep an eval set with normal, unanswerable and prompt-injection cases running automatically in CI.
- [ ] Log request traces, latency splits, tool errors and token counts per query.

## Project ideas

- **Hybrid retrieval benchmark (`labs`, `projects`):** Score BM25, dense search and hybrid fusion on paraphrased and exact-code queries, logging failure chunks.
- **Guarded tool assistant (`projects`, `agents`):** Pair the minimal agent harness with the MCP server walkthrough, exposing two read-only tools with step and timeout caps.
- **Token-budget and eval gate (`projects`):** Truncate long histories cleanly, compare cached vs uncached input volume, and fail CI if citation accuracy drops.

## Capstone to build

Build a grounded retrieval assistant over a real set of technical documents. Combine keyword and dense search, add a reranking step, return structured JSON with inline citations, and wire at least one read-only tool call. Ship it alongside a small evaluation set containing answerable, unanswerable and adversarial prompts, wired into an automated check so prompt or chunking changes cannot silently break quality. The `eng`, `agents` and `capstones` folders map out each piece.

## Where this shows up in LLMs

Product teams building copilots, search assistants and workflow automation spend most of their engineering cycles on retrieval recall, tool reliability, eval coverage and streaming UX. Because decode time often dominates end-to-end latency, keeping answers concise and measuring token budgets early prevents costly surprises after launch.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example's RAG latency budget, which stage consumes 89.6% of the 2345 ms total?",
      "options": [
        "Keyword and dense retrieval",
        "Token generation (decode)",
        "Reranking",
        "Prompt prefill"
      ],
      "answer": 1,
      "explain": "Generating 150 tokens at 14 ms each takes 2100 ms out of 2345 ms, or 89.6%. Retrieval (45 ms), reranking (80 ms) and prefill (120 ms) are much smaller combined."
    },
    {
      "q": "Which combination of course folders forms the practical core of the AI engineer track?",
      "options": [
        "gpu, compilers and cpp",
        "train, papers and hardware",
        "math, dl and research only",
        "eng, agents, ops and ecosystem"
      ],
      "answer": 3,
      "explain": "AI engineers focus on application architecture, retrieval, tool use, evals, monitoring and supporting pipelines, which live in eng, agents, ops and ecosystem. Low-level CUDA and compiler courses belong mainly to the inference track."
    },
    {
      "q": "With 1400 input tokens and 150 output tokens per query, what is the input-to-output token ratio?",
      "options": [
        "9.33",
        "0.11",
        "1.55",
        "14.0"
      ],
      "answer": 0,
      "explain": "Dividing 1400 by 150 gives 9.33. Context passages dominate input volume in retrieval apps, which is why prompt caching and careful chunking matter."
    },
    {
      "q": "Why should an AI engineer capstone include unanswerable prompts in its evaluation set?",
      "options": [
        "To make the average retrieval score higher",
        "To increase the decode latency share",
        "To verify the assistant abstains instead of inventing citations",
        "To avoid writing a JSON schema validator"
      ],
      "answer": 2,
      "explain": "Testing unanswerable queries checks whether the system refuses cleanly when evidence is missing. It does not replace schema validation or raise retrieval recall."
    }
  ]
}
```
