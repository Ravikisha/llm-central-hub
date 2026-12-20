---
title: "Planning, MDPs and tree search"
summary: "Markov decision processes model sequential agent choices with rewards and uncertainty, and Monte Carlo tree search uses UCB1 to balance trying new paths against known good ones."
---

When an agent takes an action in the world, the outcome is rarely guaranteed. A tool call can fail, a query can return partial results, and spending extra steps has a cost. Choosing well requires looking past the next action to the future value it unlocks. Markov decision processes (MDPs) give a clean mathematical frame for these choices, and Monte Carlo tree search (MCTS) helps search through them when the tree is too big to enumerate.

Drag left and right in the sketch below to change the exploration constant $c$ in the UCB1 formula. Each bar represents one candidate branch (`A`, `B` or `C`) from the worked example at step 1 ($N = 5$). The cobalt bottom shows its average reward so far, and the orange top shows the exploration bonus. Watch `c` push the chosen branch from `A` (highest average) to `B` (fewest visits).

```p5
// @title How UCB1 balances exploitation and exploration
// @height 340
// @caption Drag left and right to adjust c from 0.0 to 2.5 and see which branch wins.
function sketch(p, size) {
  var cVal = 1.4;
  var items = [
    { name: "A", w: 1.6, n: 2 },
    { name: "B", w: 0.5, n: 1 },
    { name: "C", w: 0.8, n: 2 }
  ];
  var N = 5;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    cVal = p.constrain(p.map(p.mouseX, 60, p.width - 40, 0, 2.5), 0, 2.5);
  };
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      cVal = p.constrain(p.map(p.mouseX, 60, p.width - 40, 0, 2.5), 0, 2.5);
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 60, R = p.width - 30, T = 40, B = p.height - 56;
    var yMax = 4.2;
    function Y(v) { return B - (v / yMax) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) { p.line(L, Y(g), R, Y(g)); }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    var bestIdx = 0, bestScore = -1;
    var scores = [];
    for (var i = 0; i < items.length; i++) {
      var mean = items[i].w / items[i].n;
      var bonus = cVal * Math.sqrt(Math.log(N) / items[i].n);
      var tot = mean + bonus;
      scores.push({ mean: mean, bonus: bonus, tot: tot });
      if (tot > bestScore) { bestScore = tot; bestIdx = i; }
    }

    p.textSize(13);
    var bw = Math.min(84, (R - L) / 5);
    for (i = 0; i < items.length; i++) {
      var cx = L + ((i + 0.5) / items.length) * (R - L);
      var mH = (scores[i].mean / yMax) * (B - T);
      var bH = (scores[i].bonus / yMax) * (B - T);
      p.rectMode(p.CORNER);
      p.noStroke();
      p.fill(36, 70, 216);
      p.rect(cx - bw / 2, B - mH, bw, mH);
      p.fill(255, 79, 31);
      p.rect(cx - bw / 2, B - mH - bH, bw, bH);

      if (i === bestIdx) {
        p.noFill();
        p.stroke(14, 140, 122);
        p.strokeWeight(2.5);
        p.rect(cx - bw / 2 - 4, B - mH - bH - 4, bw + 8, mH + bH + 4, 4);
      }

      p.noStroke();
      p.fill(20, 24, 31);
      p.textAlign(p.CENTER, p.BOTTOM);
      p.text(scores[i].tot.toFixed(2), cx, B - mH - bH - 8);
      p.textAlign(p.CENTER, p.TOP);
      p.text(items[i].name + " (n=" + items[i].n + ")", cx, B + 8);
    }

    p.noStroke();
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 4; g++) { p.text(g, L - 8, Y(g)); }

    p.textAlign(p.LEFT, p.CENTER);
    p.fill(20, 24, 31);
    p.text("c = " + cVal.toFixed(2) + "   |   Next pick: " + items[bestIdx].name, L, 18);
    p.fill(36, 70, 216);
    p.text("mean reward", R - 190, 18);
    p.fill(255, 79, 31);
    p.text("exploration bonus", R - 102, 18);
  };
}
```

## Decisions as an MDP

A Markov decision process describes a planning problem with five parts:

- **States** $S$: the situations the agent can be in (for example, the current draft, test output, and remaining budget).
- **Actions** $A$: the choices available in a state (edit a file, run tests, search docs, stop).
- **Transition model** $P(s' \mid s, a)$: the probability of landing in next state $s'$ after taking action $a$ in state $s$.
- **Reward** $R(s, a)$: the immediate payoff or cost of taking action $a$ in state $s$.
- **Discount factor** $\gamma \in [0, 1]$: how strongly future rewards matter relative to immediate ones.

"Markov" means the next state depends only on the current state and action, not on earlier history. The optimal value $V^*(s)$ of a state is the highest expected discounted reward achievable from $s$, given by the Bellman optimality equation:

$$
V^*(s) = \max_{a \in A} \left( R(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V^*(s') \right)
$$

Here the inner sum computes the expected value of the next state across all possible outcomes $s'$, multiplied by $\gamma$ and added to the immediate reward $R(s, a)$. The outer $\max$ picks the best action $a$.

## Monte Carlo tree search and UCB1

Full Bellman backups require enumerating every reachable state, which explodes quickly for language agents. **Monte Carlo tree search** (MCTS) builds the search tree asymmetrically, spending more simulations on promising paths. Each iteration has four phases:

1. **Selection:** Starting at the root, pick the child node that maximizes a selection score until reaching a leaf or an unexpanded state.
2. **Expansion:** Add one or more new child actions to that node.
3. **Simulation:** Estimate the child's value, either with a fast rollout to the end or with a value model call.
4. **Backpropagation:** Walk back up to the root, updating visit counts $n_i$ and cumulative rewards $w_i$ along the path.

The standard selection rule is **UCB1** (Upper Confidence Bound), analyzed by Auer, Cesa-Bianchi and Fischer, "Finite-time Analysis of the Multiarmed Bandit Problem" (2002), and applied to tree search by Kocsis and Szepesvári, "Bandit based Monte-Carlo Planning" (2006):

$$
\text{UCB1}(i) = \frac{w_i}{n_i} + c \sqrt{\frac{\ln N}{n_i}}
$$

Here $w_i$ is the total reward collected through child $i$, $n_i$ is how many times child $i$ has been visited, $N$ is the total visits to the parent, and $c$ is the exploration constant. The first term exploits branches with high average reward. The second term boosts under-visited branches, because smaller $n_i$ makes the square root larger.

## The worked example

### Part 1: choosing an action in a mini-MDP

An agent in state `Start` has two choices. `fast` costs 0 immediately and reaches `Pass` (value 10) with probability 0.5, or `Fail` (value 0) with probability 0.5. `verify` pays a step cost of $-1$ immediately, then reaches `Pass` with probability 0.9 or `Fail` with probability 0.1. Set $\gamma = 0.9$:

- $Q(\text{Start}, \text{fast}) = 0.0 + 0.9 \times (0.5 \times 10 + 0.5 \times 0) = 0.0 + 0.9 \times 5.00 = 4.50$.
- $Q(\text{Start}, \text{verify}) = -1.0 + 0.9 \times (0.9 \times 10 + 0.1 \times 0) = -1.0 + 0.9 \times 9.00 = 7.10$.

The optimal action is `verify`, giving $V^*(\text{Start}) = 7.10$. Only when future rewards are discounted heavily does `fast` win: the break-even discount satisfies $-1 + 9\gamma = 5\gamma$, which gives $\gamma = 0.25$.

### Part 2: three UCB1 steps

Now trace three MCTS selection steps at a parent node with three candidate branches (`A`, `B`, `C`) and $c = 1.4$ (close to $\sqrt{2}$). All rewards are illustrative:

- Initially: `A` has $w=1.6, n=2$; `B` has $w=0.5, n=1$; `C` has $w=0.8, n=2$. Total visits $N = 5$.

| Step | $N$ | Branch A (mean / bonus / total) | Branch B (mean / bonus / total) | Branch C (mean / bonus / total) | Picked |
|---|---|---|---|---|---|
| 1 | 5 | 0.800 / 1.256 / 2.056 | 0.500 / 1.776 / 2.276 | 0.400 / 1.256 / 1.656 | B (r = 0.9) |
| 2 | 6 | 0.800 / 1.325 / 2.125 | 0.700 / 1.325 / 2.025 | 0.400 / 1.325 / 1.725 | A (r = 0.7) |
| 3 | 7 | 0.767 / 1.128 / 1.894 | 0.700 / 1.381 / 2.081 | 0.400 / 1.381 / 1.781 | B (r = 0.5) |

Notice how UCB1 alternates smoothly. Step 1 picks `B` despite its lower mean (0.500 vs 0.800) because its visit count is only 1. After `B` earns a reward of 0.9 and reaches $n = 2$, Step 2 favors `A` for its higher mean. Once `A` climbs to $n = 3$, its bonus shrinks and Step 3 revisits `B`.

## Code

This script reproduces both the Bellman action values and the three-step UCB1 trace.

```python
import math

# Part 1: Mini-MDP action values (gamma = 0.9)
gamma = 0.9
V_term = {"Pass": 10.0, "Fail": 0.0}
actions = {
    "fast": {"reward": 0.0, "probs": {"Pass": 0.5, "Fail": 0.5}},
    "verify": {"reward": -1.0, "probs": {"Pass": 0.9, "Fail": 0.1}},
}

print("Mini-MDP action values (gamma = 0.9):")
q_vals = {}
for name, info in actions.items():
    exp_next = sum(prob * V_term[s] for s, prob in info["probs"].items())
    q = info["reward"] + gamma * exp_next
    q_vals[name] = q
    print(f"  Q(Start, {name:<6}) = {info['reward']:.1f} + {gamma} * {exp_next:.2f} = {q:.2f}")
best_act = max(q_vals, key=q_vals.get)
print(f"Optimal action: {best_act}, V*(Start) = {q_vals[best_act]:.2f}")
print(f"Break-even gamma: {1.0 / (9.0 - 5.0):.2f}")

# Part 2: UCB1 trace over 3 branches (A, B, C) with c = 1.4
c = 1.4
nodes = {
    "A": {"w": 1.6, "n": 2},
    "B": {"w": 0.5, "n": 1},
    "C": {"w": 0.8, "n": 2},
}
sim_rewards = {"A": [0.7], "B": [0.9], "C": [0.4]}

def ucb1(w, n, N, c):
    mean = w / n
    bonus = c * math.sqrt(math.log(N) / n)
    return mean, bonus, mean + bonus

print("\nUCB1 iterations (c = 1.4):")
for step in range(1, 4):
    N = sum(d["n"] for d in nodes.values())
    print(f"Step {step} (N={N}):")
    scores = {}
    for k, d in nodes.items():
        mean, bonus, total = ucb1(d["w"], d["n"], N, c)
        scores[k] = total
        print(f"  {k}: mean={mean:.3f}, bonus={bonus:.3f}, UCB1={total:.3f}")
    pick = max(scores, key=scores.get)
    r = sim_rewards[pick].pop(0) if sim_rewards[pick] else 0.5
    nodes[pick]["w"] += r
    nodes[pick]["n"] += 1
    print(f"  -> picked {pick}, reward {r:.1f}")
```

## Where this shows up in LLMs

Agent planners for software engineering, web navigation, and mathematical proof search borrow directly from MCTS. Instead of training a dedicated simulator, the agent uses the LLM itself to propose candidate next steps and estimate state values, or uses an environment checkpoint (such as a container snapshot) so it can safely try and roll back tool calls. The same UCB1 tension shows up when tuning an agent's budget: too little exploration traps it on a mediocre first draft, while too much burns calls on weak branches.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the mini-MDP worked example with gamma = 0.9, what happens if the discount factor drops below 0.25?",
      "options": [
        "verify still beats fast because its pass rate is higher",
        "fast becomes optimal because the -1 immediate cost outweighs the discounted future gain",
        "Both actions always equal 0",
        "The transition probabilities change"
      ],
      "answer": 1,
      "explain": "At gamma = 0.25, both actions score 1.25. Below 0.25, future success matters so little that paying -1 now for a higher pass chance costs more than it returns."
    },
    {
      "q": "In step 1 of the UCB1 trace (c = 1.4, N = 5), why does branch B get picked even though branch A has a higher mean reward?",
      "options": [
        "Branch B has a higher cumulative reward w",
        "Branch B is listed after A alphabetically",
        "Branch B has only 1 visit, giving it a much larger exploration bonus",
        "Branch A has already reached a terminal state"
      ],
      "answer": 2,
      "explain": "B's mean is 0.500 versus A's 0.800, but its smaller visit count (n = 1) raises its exploration bonus to 1.776, pushing its total UCB1 score to 2.276 above A's 2.056."
    },
    {
      "q": "What is the order of the four phases in one Monte Carlo tree search iteration?",
      "options": [
        "Selection, expansion, simulation, backpropagation",
        "Backpropagation, selection, expansion, simulation",
        "Expansion, backpropagation, simulation, selection",
        "Simulation, pruning, softmax, backpropagation"
      ],
      "answer": 0,
      "explain": "MCTS walks down the tree (selection), adds a new child (expansion), estimates its value (simulation), and updates ancestor counts and totals (backpropagation)."
    },
    {
      "q": "If you set the exploration constant c = 0 in UCB1, how does the rule behave?",
      "options": [
        "It picks branches uniformly at random",
        "It always chooses the least-visited branch",
        "It stops updating visit counts",
        "It becomes purely greedy, always exploiting the branch with the highest mean reward so far"
      ],
      "answer": 3,
      "explain": "With c = 0, the exploration bonus vanishes, leaving only w_i / n_i. A branch that scores poorly on its first lucky or unlucky sample may never be revisited."
    }
  ]
}
```
