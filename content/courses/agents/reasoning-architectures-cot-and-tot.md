---
title: "Reasoning architectures: chain of thought and tree of thoughts"
summary: "Chain of thought writes one linear reasoning path; tree of thoughts branches, scores intermediate steps, and searches when a greedy step would fail."
---

A language model generates text one token at a time, left to right. On a hard puzzle, the very first wrong turn locks the rest of the answer onto a bad track. Chain of thought helps by letting the model write intermediate steps before guessing an answer. Tree of thoughts goes further: it explores several candidate steps, scores them, and drops dead ends.

Drag left and right in the sketch below to change the beam width $b$. It shows the toy arithmetic puzzle from the worked example: reach 20 from the numbers 2, 3 and 4 using `+` and `*`. At beam width 1, search commits to the highest-scoring first step (`2 * 3 = 6`) and misses the answer. Raising the beam width to 2 keeps the second branch alive and reaches `5 * 4 = 20`.

```p5
// @title Beam width in a tree of thoughts
// @height 360
// @caption Drag left and right to change beam width b from 1 to 3.
function sketch(p, size) {
  var beam = 2;
  var d1 = [
    { label: "2 * 3 = 6", score: 0.75, kids: ["6 + 4 = 10", "6 * 4 = 24"], vals: [10, 24] },
    { label: "2 + 3 = 5", score: 0.65, kids: ["5 + 4 = 9", "5 * 4 = 20"], vals: [9, 20] },
    { label: "3 + 4 = 7", score: 0.20, kids: ["7 + 2 = 9", "7 * 2 = 14"], vals: [9, 14] }
  ];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    var r = p.constrain(p.mouseX / p.width, 0, 1);
    beam = r < 0.34 ? 1 : (r < 0.67 ? 2 : 3);
  };
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      var r = p.constrain(p.mouseX / p.width, 0, 1);
      beam = r < 0.34 ? 1 : (r < 0.67 ? 2 : 3);
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var W = p.width, H = p.height;
    var rootX = W / 2, rootY = 48;
    var y1 = 152, y2 = 276;
    var xs1 = [W * 0.2, W * 0.5, W * 0.8];
    var solved = false;

    p.textSize(13);
    p.strokeWeight(2);
    for (var i = 0; i < 3; i++) {
      var kept = i < beam;
      p.stroke(kept ? p.color(36, 70, 216) : p.color(20, 24, 31, 30));
      p.line(rootX, rootY + 18, xs1[i], y1 - 22);
      for (var j = 0; j < 2; j++) {
        var lx = xs1[i] + (j === 0 ? -W * 0.08 : W * 0.08);
        var isGoal = kept && d1[i].vals[j] === 20;
        if (isGoal) solved = true;
        p.stroke(isGoal ? p.color(14, 140, 122) : (kept ? p.color(36, 70, 216) : p.color(20, 24, 31, 30)));
        p.line(xs1[i], y1 + 22, lx, y2 - 18);

        p.noStroke();
        p.fill(isGoal ? p.color(14, 140, 122) : (kept ? p.color(250, 250, 251) : p.color(250, 250, 251)));
        p.stroke(isGoal ? p.color(14, 140, 122) : (kept ? p.color(36, 70, 216) : p.color(20, 24, 31, 30)));
        p.rectMode(p.CENTER);
        p.rect(lx, y2, 86, 32, 6);

        p.noStroke();
        p.fill(isGoal ? p.color(250, 250, 251) : (kept ? p.color(20, 24, 31) : p.color(110, 118, 129)));
        p.textAlign(p.CENTER, p.CENTER);
        p.text(d1[i].kids[j], lx, y2);
      }
      p.fill(250, 250, 251);
      p.stroke(kept ? p.color(36, 70, 216) : p.color(20, 24, 31, 30));
      p.rectMode(p.CENTER);
      p.rect(xs1[i], y1, 108, 42, 6);
      p.noStroke();
      p.fill(kept ? p.color(20, 24, 31) : p.color(110, 118, 129));
      p.textAlign(p.CENTER, p.CENTER);
      p.text(d1[i].label, xs1[i], y1 - 8);
      p.fill(kept ? p.color(36, 70, 216) : p.color(110, 118, 129));
      p.text("score " + d1[i].score.toFixed(2), xs1[i], y1 + 10);
    }

    p.fill(250, 250, 251);
    p.stroke(20, 24, 31);
    p.rectMode(p.CENTER);
    p.rect(rootX, rootY, 104, 34, 6);
    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.CENTER, p.CENTER);
    p.text("[2, 3, 4] -> 20", rootX, rootY);

    var calls = 4 + 3 * beam;
    p.textAlign(p.LEFT, p.CENTER);
    p.fill(20, 24, 31);
    p.text("Beam width b = " + beam + "  |  model calls = " + calls, 20, H - 24);
    p.textAlign(p.RIGHT, p.CENTER);
    p.fill(solved ? p.color(14, 140, 122) : p.color(255, 79, 31));
    p.text(solved ? "Target 20 found" : "Missed target 20", W - 20, H - 24);
  };
}
```

## Linear thinking and branching search

**Direct prompting** asks the model for the final answer immediately. It uses one short call, so it is cheap, but multi-step arithmetic and logic often fail because the model has to do all the work inside a single forward pass.

**Chain of thought** (CoT), introduced by Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models" (2022), asks the model to write out intermediate steps before answering. Each generated token becomes context for the next, giving the model extra working space. Still, standard CoT writes only one linear chain. If an early step looks plausible yet leads to a dead end, the model rarely backs up.

**Tree of thoughts** (ToT), introduced by Yao et al., "Tree of Thoughts: Deliberate Problem Solving with Large Language Models" (2023), turns reasoning into a search over partial solutions. It needs four pieces:

- A **state**, representing the problem and the steps taken so far.
- A **thought generator**, which prompts the model to propose $k$ candidate next steps from a state.
- A **state evaluator**, which scores each candidate for promise (a heuristic rule, a model prompt, or an external check).
- A **search algorithm**, such as breadth-first beam search or depth-first search with backtracking.

Breadth-first beam search expands all kept states level by level, retaining only the top $b$ states at each depth. Depth-first search follows one promising branch all the way down, then backtracks when an evaluator rejects it.

## The call-budget formula

Search trades extra compute for a better chance of recovering from a bad step. Suppose a root state emits $k$ candidate first steps using one proposal call and $k$ separate evaluation calls. Then, for each of the remaining $d - 1$ depth levels, the search keeps $b$ active states and expands each into $m$ next steps using one proposal call and $m$ evaluation calls:

$$
C = (1 + k) + (d - 1) \, b \, (1 + m)
$$

Here $C$ is the total number of model calls, $d$ is the search depth, $b$ is the beam width, $k$ is the number of candidates proposed at the root, and $m$ is the number of candidates proposed from each kept state. Calls grow linearly with both depth $d$ and beam width $b$. Because batching evaluation into one prompt reduces the $(1 + m)$ factor, practical implementations often score all candidates together.

## The worked example

Consider the puzzle of reaching 20 from `[2, 3, 4]` using two operations chosen from `+` and `*`. The numbers below are illustrative evaluator scores. At depth 1, suppose the model proposes three first steps, and its heuristic evaluator slightly overrates `2 * 3 = 6`:

| First step | Remaining numbers | Evaluator score |
|---|---|---|
| `2 * 3 = 6` | (6, 4) | 0.75 |
| `2 + 3 = 5` | (5, 4) | 0.65 |
| `3 + 4 = 7` | (7, 2) | 0.20 |

At depth 2, every kept state branches into $m = 2$ leaves (`+` and `*`). Each leaf is scored by closeness to the target:

$$
v(x) = \frac{1}{1 + |x - 20|}
$$

Here $x$ is the value produced at the leaf, so hitting 20 gives a score of 1.000.

- **Beam $b = 1$ (greedy CoT):** Keeps only `2 * 3 = 6`. Its leaves are `6 + 4 = 10` (score 0.091) and `6 * 4 = 24` (score 0.200). Best result is 24, so it fails. It scores 5 nodes and spends $4 + 1 \times 3 = 7$ calls.
- **Beam $b = 2$:** Keeps `2 * 3 = 6` and `2 + 3 = 5`, pruning `3 + 4 = 7`. Expanding `2 + 3 = 5` produces `5 + 4 = 9` (score 0.083) and `5 * 4 = 20` (score 1.000). Target 20 is found after scoring 7 nodes and spending $4 + 2 \times 3 = 10$ calls.
- **Beam $b = 3$ (full tree):** Expands all three depth-1 states, including `3 + 4 = 7` (`7 + 2 = 9`, score 0.083; `7 * 2 = 14`, score 0.143). It also finds 20, but scores 9 nodes and spends $4 + 3 \times 3 = 13$ calls.

On deeper trees the gap matters more. At $d = 4$, $k = 3$ and $m = 3$, beam widths 1, 2 and 3 cost 16, 28 and 40 calls respectively.

## Code

This script reproduces the beam search results and call-budget counts from the worked example.

```python
# Worked example: CoT greedy (b=1) vs ToT beam search (b=2) vs full tree (b=3)
# Puzzle: reach target 20 from [2, 3, 4] using two binary operations (+ or *).
target = 20

# Illustrative evaluator scores at depth 1 (after first operation)
# Suppose a heuristic model slightly overrates 2 * 3 = 6 over 2 + 3 = 5.
depth1 = [
    {"expr": "2 * 3 = 6", "rem": (6, 4), "score": 0.75},
    {"expr": "2 + 3 = 5", "rem": (5, 4), "score": 0.65},
    {"expr": "3 + 4 = 7", "rem": (7, 2), "score": 0.20},
]

def expand_leaf(node):
    a, b = node["rem"]
    children = []
    for op, val in [("+", a + b), ("*", a * b)]:
        dist = abs(val - target)
        score = 1.0 / (1.0 + dist)
        children.append({
            "parent": node["expr"],
            "expr": f"{a} {op} {b} = {val}",
            "val": val,
            "dist": dist,
            "score": score,
        })
    return children

def run_beam(beam_width):
    ranked = sorted(depth1, key=lambda n: n["score"], reverse=True)
    kept = ranked[:beam_width]
    leaves = []
    for node in kept:
        leaves.extend(expand_leaf(node))
    best = max(leaves, key=lambda l: l["score"])
    nodes_scored = len(depth1) + len(leaves)
    calls_gen = 1 + len(kept)
    calls_eval = len(depth1) + len(leaves)
    return kept, leaves, best, nodes_scored, calls_gen + calls_eval

for b in (1, 2, 3):
    kept, leaves, best, nodes_scored, total_calls = run_beam(b)
    print(f"Beam b={b}: best={best['expr']} solved={best['val'] == target} "
          f"nodes={nodes_scored} calls={total_calls}")
    for lf in leaves:
        print(f"  from {lf['parent']} -> {lf['expr']:<12} score={lf['score']:.3f}")

def call_budget(d, b, k, m=2):
    return (1 + k) + (d - 1) * b * (1 + m)

print("Deeper tree (d=4, k=3, m=3):")
for b in (1, 2, 3):
    print(f"  b={b}: {call_budget(4, b, 3, 3)} calls")
```

## Where this shows up in LLMs

Reasoning models trained with reinforcement learning often internalize branching behaviors inside a long thinking trace, pausing to say "wait" and trying another path. Outside the weights, agent harnesses still use explicit tree search for tasks where backtracking is expensive to miss, such as code repair with automated unit tests acting as the exact evaluator, or theorem proving with a formal verifier checking each candidate step.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why does beam width 1 fail to reach 20?",
      "options": [
        "The evaluator slightly overrates '2 * 3 = 6', so greedy search prunes the winning branch early",
        "Addition is not allowed in the depth-2 expansion",
        "Beam width 1 only expands leaves without evaluating them",
        "The puzzle has no solution using '+' and '*'"
      ],
      "answer": 0,
      "explain": "At depth 1, '2 * 3 = 6' scores 0.75 while '2 + 3 = 5' scores 0.65. With beam width 1, the winning branch is discarded before its leaves are ever checked."
    },
    {
      "q": "Which component of Tree of Thoughts decides which partial solutions to keep and which to prune?",
      "options": [
        "The tokenizer",
        "The state evaluator",
        "The system prompt temperature",
        "The output parser"
      ],
      "answer": 1,
      "explain": "The state evaluator scores candidate partial states so the search algorithm can prioritize promising paths and drop dead ends. The tokenizer only splits text into tokens."
    },
    {
      "q": "Using the call-budget formula with d = 4, k = 3 and m = 3, how many calls does beam width b = 2 use?",
      "options": [
        "16",
        "24",
        "28",
        "40"
      ],
      "answer": 2,
      "explain": "Substituting into (1 + 3) + (4 - 1) * 2 * (1 + 3) gives 4 + 24 = 28 calls. 16 is for b = 1 and 40 is for b = 3."
    },
    {
      "q": "When is Tree of Thoughts least worth its extra model calls?",
      "options": [
        "On a puzzle with many dead ends and a reliable verifier",
        "When an early error ruins the entire solution",
        "When a single forward pass needs to backtrack",
        "On a simple lookup or formatting task that one pass answers reliably"
      ],
      "answer": 3,
      "explain": "Tree search multiplies latency and token cost, so it only pays off when single-chain reasoning fails and the evaluator can distinguish better branches from worse ones."
    }
  ]
}
```
