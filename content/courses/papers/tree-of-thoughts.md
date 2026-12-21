---
title: "Tree of Thoughts: Deliberate Problem Solving with Large Language Models"
summary: "Yao et al. (2023) cast LLM reasoning as search over intermediate thoughts, letting models evaluate branches, prune dead ends and backtrack."
---

Yao et al., "Tree of Thoughts: Deliberate Problem Solving with Large Language Models" (2023), generalizes chain-of-thought prompting from a single linear sequence into a branching search tree. By letting the language model propose multiple candidate next steps, score partial states and backtrack out of dead ends, the framework solves tasks that require lookahead and planning.

## The problem

Standard autoregressive generation commits to each token left to right. Chain-of-thought prompting (Wei et al., 2022) helps by writing intermediate steps before the answer, yet it still follows one path with no way to compare alternatives or undo an early mistake.

On puzzles, planning problems or constrained writing tasks, a single bad choice in step one can make the rest of the problem impossible. Even sampling multiple full chains independently waits until the end to filter answers instead of pruning bad branches early.

## The contribution

Tree of Thoughts (ToT) frames reasoning as explicit search over partial solutions. Instead of relying on one decoding pass, it breaks the reasoning system into four modular components:

1. **Thought decomposition:** split the problem into coherent intermediate units (an arithmetic step, a short outline, or a few words).
2. **Thought generator $G(p_\theta, s, k)$:** ask the language model $p_\theta$ to propose $k$ candidate next thoughts from the current state $s$.
3. **State evaluator $V(p_\theta, S)$:** use the language model itself to judge whether partial states in a candidate set $S$ are promising (scoring each state independently or voting across states).
4. **Search algorithm:** combine the generator and evaluator with classical search, such as breadth-first search (BFS) keeping the top $b$ states per level, or depth-first search (DFS) backtracking when a branch falls below a score threshold.

The paper demonstrates this framework on three tasks: the arithmetic Game of 24, creative writing and mini crosswords.

## The method

Drag left and right in the sketch below to change the BFS beam width $b$ (1, 2 or 3) on an illustrative Game of 24 search tree starting from `[4, 5, 6, 10]`. At $b = 1$, BFS behaves like a single greedy chain. Raising $b$ keeps more promising branches alive in parallel while pruning dead ends marked in muted grey.

```p5
// @title Breadth-first search on a Game of 24 tree
// @height 340
// @caption Drag left and right to change beam width b (1, 2 or 3) and watch kept vs pruned nodes.
function sketch(p, size) {
  var beam = 2;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    var t = p.constrain(p.map(p.mouseX, 30, p.width - 30, 1, 3.99), 1, 3.99);
    beam = Math.floor(t);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var W = p.width;
    var root = { label: "[4, 5, 6, 10]", x: W * 0.5, y: 80, kept: true };
    var d1 = [
      { label: "[4, 4, 5] (sure)", x: W * 0.22, y: 168, rank: 1 },
      { label: "[6, 10, 20] (likely)", x: W * 0.52, y: 168, rank: 2 },
      { label: "[4, 10, 11] (no)", x: W * 0.82, y: 168, rank: 3 }
    ];
    var d2 = [
      { label: "[4, 20] -> 24", x: W * 0.14, y: 268, parent: 0, rank: 1, win: true },
      { label: "[5, 8] (no)", x: W * 0.34, y: 268, parent: 0, rank: 3, win: false },
      { label: "[6, 30] -> 24", x: W * 0.56, y: 268, parent: 1, rank: 2, win: true },
      { label: "[10, 26] (no)", x: W * 0.78, y: 268, parent: 1, rank: 4, win: false }
    ];

    p.noStroke();
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("Beam width b = " + beam + " | Kept states per depth: " + beam, 24, 18);
    p.fill(110, 118, 129);
    p.text("Cobalt: kept. Teal: solved (24). Grey: pruned before expanding.", 24, 38);

    // Draw edges
    for (var i = 0; i < d1.length; i++) {
      var k1 = d1[i].rank <= beam;
      if (k1) {
        p.stroke(36, 70, 216);
        p.strokeWeight(2.5);
      } else {
        p.stroke(20, 24, 31, 30);
        p.strokeWeight(1.5);
      }
      p.line(root.x, root.y + 15, d1[i].x, d1[i].y - 15);
    }
    for (var j = 0; j < d2.length; j++) {
      var par = d1[d2[j].parent];
      var parentKept = par.rank <= beam;
      var nodeKept = parentKept && d2[j].rank <= beam;
      if (nodeKept) {
        p.stroke(14, 140, 122);
        p.strokeWeight(2.5);
      } else {
        p.stroke(20, 24, 31, 30);
        p.strokeWeight(1.5);
      }
      p.line(par.x, par.y + 15, d2[j].x, d2[j].y - 15);
    }

    function drawBox(txt, x, y, w, kind) {
      p.noStroke();
      if (kind === "signal") { p.fill(255, 79, 31); }
      else if (kind === "cobalt") { p.fill(36, 70, 216); }
      else if (kind === "teal") { p.fill(14, 140, 122); }
      else { p.fill(20, 24, 31, 30); }
      p.rect(x - w / 2, y - 16, w, 32, 6);
      if (kind === "muted") { p.fill(20, 24, 31); }
      else { p.fill(250, 250, 251); }
      p.textAlign(p.CENTER, p.CENTER);
      p.text(txt, x, y);
    }

    drawBox(root.label, root.x, root.y, 128, "signal");
    for (i = 0; i < d1.length; i++) {
      k1 = d1[i].rank <= beam;
      drawBox(d1[i].label, d1[i].x, d1[i].y, 134, k1 ? "cobalt" : "muted");
    }
    for (j = 0; j < d2.length; j++) {
      var pk = d1[d2[j].parent].rank <= beam;
      var nk = pk && d2[j].rank <= beam;
      var kind = "muted";
      if (nk && d2[j].win) { kind = "teal"; }
      else if (nk) { kind = "cobalt"; }
      drawBox(d2[j].label, d2[j].x, d2[j].y, 118, kind);
    }
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Note: muted nodes are pruned (greyed out), keeping active beam focused.", 24, 308);
  };
}
```

A node at depth $i$ represents a partial state:

$$
s = [x, z_1, \dots, z_i]
$$

Here $x$ is the original input problem and $z_1, \dots, z_i$ are the intermediate thoughts taken along the path from the root. In ToT-BFS over depth $T$ with beam width $b$ and $k$ proposed thoughts per active state, depth 1 generates and evaluates $k$ candidates from the single root state, while each later depth $t \in \{2, \dots, T\}$ expands the $b$ kept states into $b \cdot k$ candidates:

$$
N_{\text{states}}(T, b, k) = k + (T - 1)\, b\, k
$$

Here $N_{\text{states}}$ is the total number of candidate states generated and evaluated across all $T$ steps. The number of parent generator calls (assuming one call proposes all $k$ candidates per parent) is $1 + (T - 1)b$.

## The worked example

Trace an **illustrative** Game of 24 puzzle starting with `[4, 5, 6, 10]`, using exact arithmetic to confirm which states are genuinely solvable (echoing the paper's `sure` / `likely` / `impossible` labels).

At **depth 1**, the generator proposes $k = 3$ candidate equations:

- `10 - 6 = 4`, leaving `[4, 4, 5]` (solvable: **True**).
- `5 * 4 = 20`, leaving `[6, 10, 20]` (solvable: **True**).
- `6 + 5 = 11`, leaving `[4, 10, 11]` (solvable: **False**, pruned).

With beam width $b = 2$, BFS keeps `[4, 4, 5]` and `[6, 10, 20]`.

At **depth 2**, each kept state spawns 3 candidates ($2 \times 3 = 6$ total):

- From `[4, 4, 5]`: `4 * 5 = 20` leaves `[4, 20]` (**True**); `4 + 4 = 8` leaves `[5, 8]` (**False**); `5 - 4 = 1` leaves `[1, 4]` (**False**).
- From `[6, 10, 20]`: `20 + 10 = 30` leaves `[6, 30]` (**True**); `20 - 6 = 14` leaves `[10, 14]` (**True**); `20 + 6 = 26` leaves `[10, 26]` (**False**).

Keeping the top two states leads directly to **depth 3** solutions: Path A gives `(10 - 6) * 5 + 4 = 24`, and Path B gives `(5 * 4) + 10 - 6 = 24`.

Now compare the total search budget for depth $T = 3$:

| Method | Per-depth candidates | Total candidate states | Generator calls |
|---|---|---|---|
| Linear CoT ($b = 1, k = 1$) | `[1, 1, 1]` | 3 | 3 |
| ToT-BFS ($b = 2, k = 3$) | `[3, 6, 6]` | 15 | 5 |
| ToT-BFS ($b = 5, k = 3$) | `[3, 15, 15]` | 33 | 11 |

Even a modest beam ($b = 2, k = 3$) evaluates **5x** more candidate states than a single chain, before counting separate evaluator calls.

## Try it in Python

This script runs an exact rational-arithmetic Game of 24 solver to verify solvability at every node, checks both winning equations and computes the BFS budget table.

```python
from fractions import Fraction

def can_make_24(nums):
    if len(nums) == 1:
        return nums[0] == Fraction(24)
    for i in range(len(nums)):
        for j in range(i + 1, len(nums)):
            rest = [nums[k] for k in range(len(nums)) if k not in (i, j)]
            a, b = nums[i], nums[j]
            cands = [a + b, a - b, b - a, a * b]
            if b != 0:
                cands.append(a / b)
            if a != 0:
                cands.append(b / a)
            for c in cands:
                if can_make_24(rest + [c]):
                    return True
    return False

print("Start [4, 5, 6, 10] solvable:", can_make_24([Fraction(x) for x in [4, 5, 6, 10]]))

print("\nDepth 1 candidates:")
for expr, rem in [("10 - 6 = 4", [4, 4, 5]), ("5 * 4 = 20", [6, 10, 20]), ("6 + 5 = 11", [4, 10, 11])]:
    print(f"  {expr:10s} -> {rem} | solvable: {can_make_24([Fraction(x) for x in rem])}")

print("\nDepth 2 candidates:")
d2 = [
    ("[4, 4, 5]", "4 * 5 = 20", [4, 20]),
    ("[4, 4, 5]", "4 + 4 = 8", [5, 8]),
    ("[4, 4, 5]", "5 - 4 = 1", [1, 4]),
    ("[6, 10, 20]", "20 + 10 = 30", [6, 30]),
    ("[6, 10, 20]", "20 - 6 = 14", [10, 14]),
    ("[6, 10, 20]", "20 + 6 = 26", [10, 26]),
]
for parent, expr, rem in d2:
    print(f"  {parent} | {expr:12s} -> {rem} | solvable: {can_make_24([Fraction(x) for x in rem])}")

print("\nWinning paths:")
print("  Path A: (10 - 6) * 5 + 4 =", (10 - 6) * 5 + 4)
print("  Path B: (5 * 4) + 10 - 6 =", (5 * 4) + 10 - 6)

print("\nSearch budget (T = 3):")
for label, b, k in [("Linear CoT (b=1, k=1)", 1, 1), ("ToT-BFS (b=2, k=3)", 2, 3), ("ToT-BFS (b=5, k=3)", 5, 3)]:
    per_d = [k if d == 1 else b * k for d in range(1, 4)]
    print(f"  {label:22s}: per-depth={per_d} | total states={sum(per_d):2d} | generator calls={1 + 2 * b:2d}")
```

## What to reproduce

To reproduce the core ToT mechanism without heavy API spend:

1. **Pick a small verifiable task.** Use 20 to 30 Game of 24 puzzles so you can check final answers automatically.
2. **Write two prompts.** One proposes up to $k$ next arithmetic operations from the remaining numbers; the second rates a remaining multiset as `sure`, `likely` or `impossible`.
3. **Run BFS with $b = 1$, $b = 2$ and $b = 5$.** Log both final solve rate and total tokens consumed at each beam width.
4. **Measure evaluator errors.** Check how often the LLM evaluator mistakenly marks a truly solvable state as `impossible` and prunes the winning path.

## Where the paper stops

Tree of Thoughts trades compute for accuracy. Running BFS or DFS multiplies both latency and token usage, which is often unnecessary on simple factual questions that a single pass already handles well.

The framework also relies on the base model being a reliable judge of its own partial states. When the evaluator assigns noisy scores, search can waste its budget expanding bad branches or discard the only valid solution early.

### Where this shows up in LLMs

Viewing inference as deliberate search over intermediate states shaped later work on test-time compute scaling. Modern reasoning systems combine similar ideas, such as branching exploration, backtracking, step-level verifiers and reinforcement learning trained over search trajectories, to spend extra compute when a problem is hard.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which four modular components define the Tree of Thoughts framework?",
      "options": [
        "Tokenizer, embedding table, attention mask and softmax",
        "Thought decomposition, thought generator, state evaluator and search algorithm",
        "Retriever, reranker, vector index and citation formatter",
        "LoRA adapter, reward model, optimizer and learning rate schedule"
      ],
      "answer": 1,
      "explain": "ToT separates how a problem is split into thoughts, how candidate next thoughts are proposed, how partial states are scored and which classical search strategy (BFS or DFS) explores the tree."
    },
    {
      "q": "In the Game of 24 worked example with T = 3, beam width b = 2 and branching k = 3, how many candidate states are generated across all three depths?",
      "options": [
        "3",
        "9",
        "33",
        "15"
      ],
      "answer": 3,
      "explain": "Depth 1 generates k = 3 candidates from the root. Depths 2 and 3 each expand b = 2 active states into 2 * 3 = 6 candidates. Total states = 3 + 6 + 6 = 15."
    },
    {
      "q": "In the worked example starting from [4, 5, 6, 10], which first step leaves an unsolvable multiset that should be pruned?",
      "options": [
        "6 + 5 = 11 leaving [4, 10, 11]",
        "10 - 6 = 4 leaving [4, 4, 5]",
        "5 * 4 = 20 leaving [6, 10, 20]",
        "All three leave solvable multisets"
      ],
      "answer": 0,
      "explain": "The exact rational solver confirms [4, 4, 5] and [6, 10, 20] can reach 24, whereas [4, 10, 11] cannot."
    },
    {
      "q": "What is one main risk of relying on the language model itself as the state evaluator V(p_theta, S)?",
      "options": [
        "It prevents the model from using addition or multiplication",
        "It shrinks the context window to a single token",
        "Noisy evaluations can prune the only valid branch early or waste compute on dead ends",
        "It disables BFS completely"
      ],
      "answer": 2,
      "explain": "Search quality depends on the evaluator distinguishing promising states from dead ends. If the judge mis-scores a valid partial solution, backtracking or pruning can discard it."
    }
  ]
}
```
