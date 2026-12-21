---
title: "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection"
summary: "Asai et al. (2023) train a model to emit reflection tokens that decide when to retrieve, judge passages, and critique answers."
---

Akari Asai, Zeqiu Wu, Yizhong Wang, Avirup Sil, and Hannaneh Hajishirzi, "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection" (2023). Standard retrieval-augmented generation (RAG) pulls in a fixed batch of passages for every prompt and trusts the generator to sort out what helps. Self-RAG teaches one model to decide when retrieval is needed, filter irrelevant text, and grade whether its own output actually follows the evidence.

## The problem

Always retrieving has two clear downsides. First, many prompts need no external lookup, such as creative writing or simple rewriting, so fetching passages wastes latency and adds distracting context. Second, retrieved documents are noisy. A standard generator treats every passage in its prompt the same way, so it can copy stale facts or fluently state claims that no passage supports.

Separating the generator from an external verifier helps, but adds extra models and rigid rules that cannot easily adapt to different tasks at test time.

## The contribution

Self-RAG introduces **reflection tokens**: special discrete tokens added to the vocabulary of a single autoregressive language model. One token controls retrieval, and three critique tokens grade relevance, support, and overall utility:

- **Retrieve**: decides whether the model should fetch passages now (`Yes`, `No`, or `Continue`).
- **ISREL**: judges whether a retrieved passage is relevant to the prompt (`Relevant` or `Irrelevant`).
- **ISSUP**: checks whether the generated segment is supported by that passage (`Fully supported`, `Partially supported`, or `No support`).
- **ISUSE**: scores how useful the full response is on a five-point scale (1 to 5).

To train the model, a separate **critic model** annotates training passages and outputs with reflection tokens. Those tokens are interleaved into the training targets so the **generator model** learns standard next-token prediction over both regular text and self-critique tokens. Loss is masked on the retrieved passage spans so the model learns to evaluate passages rather than memorize them.

## The method

Drag left and right across the canvas to adjust the grounding weight $w_{\text{sup}}$ while $w_{\text{rel}}$ stays fixed at `1.0`. Watch candidate B (grounded) overtake candidate C (partial support) after the crossover near `0.545`, while fluent but unsupported candidate A stays behind both.

```p5
// @title Self-RAG segment scores vs grounding weight
// @height 330
// @caption Drag left and right to sweep w_sup from 0.0 to 2.0 with w_rel fixed at 1.0.
function sketch(p, size) {
  var wSup = 1.5;
  var wRel = 1.0;
  var cands = [
    { name: "A (fluent)", logp: -0.80, rel: 0.200, sup: 0.200, col: [110, 118, 129] },
    { name: "B (grounded)", logp: -1.40, rel: 0.900, sup: 0.900, col: [14, 140, 122] },
    { name: "C (partial)", logp: -1.10, rel: 0.750, sup: 0.625, col: [36, 70, 216] }
  ];

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      wSup = p.constrain(p.map(p.mouseX, 60, p.width - 28, 0.0, 2.0), 0.0, 2.0);
    }
  };
  function score(c, ws) {
    return c.logp + wRel * c.rel + ws * c.sup;
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 60, R = p.width - 28, T = 54, B = p.height - 54;
    var yMin = -0.8, yMax = 1.4;
    function X(w) { return L + (w / 2.0) * (R - L); }
    function Y(v) { return B - ((v - yMin) / (yMax - yMin)) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = -0.5; g <= 1.5; g += 0.5) { p.line(L, Y(g), R, Y(g)); }
    p.line(X(0.545), T, X(0.545), B);
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    for (var i = 0; i < cands.length; i++) {
      var c = cands[i];
      p.stroke(c.col[0], c.col[1], c.col[2]);
      p.strokeWeight(3);
      p.line(X(0.0), Y(score(c, 0.0)), X(2.0), Y(score(c, 2.0)));
      var mx = X(wSup), my = Y(score(c, wSup));
      p.noStroke();
      p.fill(c.col[0], c.col[1], c.col[2]);
      p.circle(mx, my, 9);
    }

    var bestIdx = 0;
    var bestVal = score(cands[0], wSup);
    for (var j = 1; j < cands.length; j++) {
      var val = score(cands[j], wSup);
      if (val > bestVal) { bestVal = val; bestIdx = j; }
    }
    p.stroke(255, 79, 31);
    p.strokeWeight(1.5);
    p.line(X(wSup), T, X(wSup), B);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(X(wSup), Y(bestVal), 11);

    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = -0.5; g <= 1.01; g += 0.5) { p.text(g.toFixed(1), L - 8, Y(g)); }
    p.textAlign(p.CENTER, p.TOP);
    for (var t = 0; t <= 2.01; t += 0.5) { p.text(t.toFixed(1), X(t), B + 6); }
    p.text("support weight w_sup (w_rel = 1.0)", (L + R) / 2, B + 26);

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("w_sup = " + wSup.toFixed(2) + " | winner: " + cands[bestIdx].name + " (" + bestVal.toFixed(3) + ")", L + 6, 14);
    p.fill(14, 140, 122);
    p.text("B grounded", L + 6, 33);
    p.fill(36, 70, 216);
    p.text("C partial", L + 110, 33);
    p.fill(110, 118, 129);
    p.text("A fluent | vertical line at 0.545", L + 195, 33);
  };
}
```

At inference time, when `Retrieve` triggers, the model branches in parallel over the top-$K$ retrieved passages. For each candidate segment $y_t$ conditioned on passage $d$, Self-RAG computes a combined score from its language-model log-probability and normalized critique probabilities:

$$
f(y_t, d) = \log p(y_t \mid x, d, y_{<t}) + \sum_{G \in \mathcal{G}} w^G s_t^G
$$

Here $x$ is the prompt, $y_{<t}$ is the generated prefix, $d$ is one retrieved passage, $\mathcal{G}$ is the active set of critique groups (such as `ISREL` and `ISSUP` at each segment, with `ISUSE` applied at the end of the response), and $w^G \ge 0$ is a user-chosen weight. Because reflection tokens compete with normal words in the full vocabulary, each critique score is normalized inside its own group $\mathcal{V}_G$:

$$
s_t^G = \frac{p_t(r^G)}{\sum_{r \in \mathcal{V}_G} p_t(r)}
$$

Here $r^G$ is a desirable critique token (for instance, `Relevant`). For graded tokens such as `ISSUP` or `ISUSE`, $s_t^G$ takes a weighted average over the normalized level probabilities. Adjusting $w^G$ at test time lets an operator favor fluency or strict grounding without retraining.

## The worked example

Consider an illustrative single-segment choice across three retrieved passages (A, B, and C). Each entry below shows the segment's generation log-probability alongside raw model probabilities for the reflection tokens (which sum to `0.80` inside each group, leaving `0.20` on other vocabulary tokens). For `ISSUP`, assign weights `1.0` to `Fully`, `0.5` to `Partially`, and `0.0` to `No`:

| Candidate | $\log p(y_t)$ | `ISREL` (rel, irrel) | `ISSUP` (full, part, none) | $s_{\text{rel}}$ | $s_{\text{sup}}$ |
|---|---|---|---|---|---|
| A (fluent, unsupported) | -0.80 | 0.16, 0.64 | 0.08, 0.16, 0.56 | 0.200 | 0.200 |
| B (grounded, relevant) | -1.40 | 0.72, 0.08 | 0.68, 0.08, 0.04 | 0.900 | 0.900 |
| C (partial support) | -1.10 | 0.60, 0.20 | 0.32, 0.36, 0.12 | 0.750 | 0.625 |

Walk through candidate C's normalization:

1. For `ISREL`, the group sum is `0.60 + 0.20 = 0.80`, so $s_{\text{rel}} = 0.60 / 0.80 = 0.750$.
2. For `ISSUP`, the group sum is `0.32 + 0.36 + 0.12 = 0.80`, giving normalized weights `0.40`, `0.45`, and `0.15`.
3. The graded support score is $s_{\text{sup}} = 1.0 \times 0.40 + 0.5 \times 0.45 = 0.625$.

Now apply two test-time weight profiles:

- **Fluency-heavy** ($w_{\text{rel}} = 0.2$, $w_{\text{sup}} = 0.2$): A scores `-0.720`, C scores `-0.825`, and B scores `-1.040`. Candidate A wins because the critique penalties are too small to override its higher log-probability.
- **Grounding-heavy** ($w_{\text{rel}} = 1.0$, $w_{\text{sup}} = 1.5$): B scores `0.850`, C scores `0.587`, and A scores `-0.300`. Candidate B wins despite having the lowest raw fluency score.

With $w_{\text{rel}} = 1.0$ fixed, solving for the tie points shows that B already beats A for $w_{\text{sup}} > -0.143$, and overtakes C once $w_{\text{sup}} > 0.545$.

## Try it in Python

This script normalizes the reflection-token groups, compares both test-time weight profiles, and finds the exact crossover thresholds.

```python
import numpy as np

# Illustrative Self-RAG segment-level scoring across 3 retrieved passages.
# Token probabilities inside each reflection group sum to 0.80, so we normalize per group.
candidates = [
    {
        "name": "A (fluent, unsupported)",
        "logp": -0.80,
        "p_rel": {"rel": 0.16, "irrel": 0.64},
        "p_sup": {"full": 0.08, "part": 0.16, "none": 0.56},
    },
    {
        "name": "B (grounded, relevant)",
        "logp": -1.40,
        "p_rel": {"rel": 0.72, "irrel": 0.08},
        "p_sup": {"full": 0.68, "part": 0.08, "none": 0.04},
    },
    {
        "name": "C (partial support)",
        "logp": -1.10,
        "p_rel": {"rel": 0.60, "irrel": 0.20},
        "p_sup": {"full": 0.32, "part": 0.36, "none": 0.12},
    },
]

def critique_scores(c):
    rel_sum = c["p_rel"]["rel"] + c["p_rel"]["irrel"]
    s_rel = c["p_rel"]["rel"] / rel_sum

    sup_sum = c["p_sup"]["full"] + c["p_sup"]["part"] + c["p_sup"]["none"]
    p_full = c["p_sup"]["full"] / sup_sum
    p_part = c["p_sup"]["part"] / sup_sum
    s_sup = 1.0 * p_full + 0.5 * p_part
    return s_rel, s_sup

for c in candidates:
    s_rel, s_sup = critique_scores(c)
    c["s_rel"], c["s_sup"] = s_rel, s_sup
    print(f"{c['name']:24s} logp={c['logp']:5.2f}  s_rel={s_rel:.3f}  s_sup={s_sup:.3f}")

for label, w_rel, w_sup in [("Fluency-heavy", 0.2, 0.2), ("Grounding-heavy", 1.0, 1.5)]:
    print(f"\n=== {label} (w_rel={w_rel}, w_sup={w_sup}) ===")
    scored = []
    for c in candidates:
        total = c["logp"] + w_rel * c["s_rel"] + w_sup * c["s_sup"]
        scored.append((total, c["name"]))
        print(f"{c['name']:24s} total={total:.3f}")
    best = max(scored)
    print(f"Winner: {best[1]} ({best[0]:.3f})")

w_rel = 1.0
a, b, c_cand = candidates
def crossover(c1, c2):
    lhs = (c1["logp"] + w_rel * c1["s_rel"]) - (c2["logp"] + w_rel * c2["s_rel"])
    return lhs / (c2["s_sup"] - c1["s_sup"])

print(f"\nCrossover (w_rel={w_rel}): B beats A at w_sup > {crossover(a, b):.3f}")
print(f"Crossover (w_rel={w_rel}): B beats C at w_sup > {crossover(c_cand, b):.3f}")
```

## What to reproduce

To recreate the Self-RAG loop on a small model:

1. **Extend the tokenizer.** Add dedicated special tokens for retrieval decisions, relevance, support, and utility.
2. **Label a small dataset.** Prompt a stronger model to annotate examples with reflection labels and insert them into training targets while masking passage tokens from the loss.
3. **Add segment beam search.** At inference time, run top-$K$ retrieved passages in parallel and verify that sweeping $w_{\text{sup}}$ shifts outputs from unsupported guesses to grounded claims.

## Where the paper stops

Reflection tokens are only as reliable as the critic annotations that supervise them. If the critic systematically misses subtle contradictions, the generator inherits that blind spot. Parallel decoding over $K$ retrieved passages also multiplies compute and memory compared with a single-pass answer.

Because the model predicts reflection tokens autoregressively, a single miscalibrated `ISREL` or `ISSUP` token can prematurely drop a useful passage or reward a weak one.

### Where this shows up in LLMs

Adaptive retrieval and self-critique have become standard ingredients in modern RAG and agent pipelines. Production systems often implement the same ideas either through special fine-tuned control tokens or through lightweight router and grounding-check stages around a general model.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does Self-RAG mask out retrieved passage tokens from the generator training loss?",
      "options": [
        "To prevent the tokenizer from splitting passage words",
        "To keep the context window smaller during inference",
        "So the model learns to critique and condition on passages rather than waste capacity memorizing them",
        "Because passage tokens have no embeddings"
      ],
      "answer": 2,
      "explain": "The model should generate answers and reflection tokens, not memorize raw reference documents. Masking loss on passage spans focuses training on reasoning and critique."
    },
    {
      "q": "In the worked example under the Grounding-heavy profile (w_rel = 1.0, w_sup = 1.5), which candidate wins and with what score?",
      "options": [
        "Candidate B (grounded, relevant) with 0.850",
        "Candidate A (fluent, unsupported) with -0.300",
        "Candidate C (partial support) with 0.587",
        "Candidate A with -0.720"
      ],
      "answer": 0,
      "explain": "Candidate B combines logp -1.40 with 1.0 * 0.900 + 1.5 * 0.900 = 2.250, giving 0.850. Candidate A reaches only -0.300 under those weights, and -0.720 is its score under the Fluency-heavy profile."
    },
    {
      "q": "Why are reflection-token probabilities normalized within their own group V_G?",
      "options": [
        "Because the model uses a separate transformer for each critique",
        "Because softmax only outputs integers",
        "To force the generator to ignore log p(y_t)",
        "Because reflection tokens compete against ordinary words in the shared vocabulary, so raw probabilities inside a group sum to less than 1"
      ],
      "answer": 3,
      "explain": "One shared softmax covers both text and reflection tokens. Dividing by the sum over the tokens in group G turns them into a clean conditional distribution for scoring."
    },
    {
      "q": "Which reflection token checks whether a generated segment is backed by the retrieved passage?",
      "options": [
        "Retrieve",
        "ISSUP",
        "ISREL",
        "ISUSE"
      ],
      "answer": 1,
      "explain": "ISSUP grades factual support relative to the passage. ISREL checks whether the passage itself is relevant to the input, Retrieve decides whether to search, and ISUSE rates overall usefulness."
    }
  ]
}
```
