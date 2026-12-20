---
title: "Multi-agent coordination and consensus"
summary: "Multi-agent groups resolve disagreements with weighted voting, Borda rankings and quorum rules, but correlated errors quickly shrink the benefit of extra agents."
---

Splitting work across multiple agents helps when different specialists bring different evidence or prompts. It also creates a new problem: what should the system do when two agents disagree? A naive majority vote treats a weak guesser the same as a strong specialist, and it breaks down completely when agents share the same blind spot or when one agent fails badly.

Read the diagram from left to right. Five agents send proposals and weights into a consensus aggregator. The aggregator checks whether enough agents agree to meet a quorum threshold. If they do, it outputs the chosen decision; if not, it routes the conflict to arbitration or a human reviewer.

```mermaid
flowchart LR
    A1["Agent 1 (w=1.386)"] --> AGG["Consensus aggregator"]
    A2["Agent 2 (w=1.386)"] --> AGG
    A3["Agent 3 (w=0.201)"] --> AGG
    A4["Agent 4 (w=0.201)"] --> AGG
    A5["Agent 5 (w=0.201)"] --> AGG
    AGG --> Q{"Quorum met?"}
    Q -->|"Yes"| OUT["Accepted decision"]
    Q -->|"No"| ESC["Arbitrate or escalate"]
```

## Voting rules and optimal weights

Earlier in this course, we looked at multi-agent topologies such as orchestrator-worker and critic loops. Once those agents emit candidate answers, a coordination layer has to combine them. Four simple rules cover most cases:

- **Majority vote:** Every agent gets one vote, and the candidate with more than half wins. Simple, but ignores differences in reliability.
- **Weighted vote:** Each agent's vote carries a weight $\alpha_i$, reflecting how trustworthy that agent is on this type of task.
- **Borda count:** For multi-option choices, each agent ranks all $m$ options. First place earns $m - 1$ points, second earns $m - 2$, and last earns $0$. This prevents a polarizing option with slight first-place support from beating a consensus choice.
- **Quorum and escalation:** Require a minimum agreement fraction before acting. If agents split below the threshold, stop and ask a stronger verifier or a human instead of guessing.

For binary decisions ($y \in \{0, 1\}$), give candidate $y$ the total weighted score:

$$
S(y) = \sum_{i=1}^{n} \alpha_i \, \mathbb{I}[y_i = y]
$$

Here $n$ is the number of agents, $y_i$ is agent $i$'s vote, $\alpha_i$ is its weight, and $\mathbb{I}[y_i = y]$ equals 1 when agent $i$ votes for $y$ and 0 otherwise. When agents make **independent** errors and agent $i$ has known accuracy $p_i \in (0, 1)$, the Bayes-optimal weight is its log-odds:

$$
\alpha_i = \ln\!\left(\frac{p_i}{1 - p_i}\right)
$$

Notice how this scales. An agent with $p = 0.50$ gets weight $\ln(1) = 0$ (no vote). An agent with $p = 0.80$ gets much more influence than one barely above random guessing.

## Correlated errors and faulty agents

Independent errors are rare in practice. When five agents share the same base model, the same training data, or the same flawed search snippet, they tend to make the **same** mistake together. If a shared misconception flips all five agents at once, adding more copies of the same model changes nothing.

In distributed systems, a stricter threat is a faulty or adversarial agent that actively sends wrong or inconsistent messages. A classical result by Lamport, Shostak and Pease, "The Byzantine Generals Problem" (1982), shows that tolerating $f$ arbitrary faulty participants without trusted signatures requires at least $n \ge 3f + 1$ total nodes. Tolerating even $f = 1$ faulty agent needs at least 4 nodes; $f = 2$ needs 7; and $f = 3$ needs 10. That bound comes from consensus protocols over arbitrary messages, not directly from LLM prompts, yet it explains why small 2- or 3-agent teams cannot safely outvote a single corrupted or hallucinating peer.

## The worked example

### Part 1: weighted vs equal voting

Consider 5 independent binary agents: two strong specialists ($p = 0.80$) and three weaker generalists ($p = 0.55$). Their log-odds weights are:

- Specialists (Agents 1 and 2): $\ln(0.80 / 0.20) = \ln(4) = 1.386$ each.
- Generalists (Agents 3, 4 and 5): $\ln(0.55 / 0.45) = 0.201$ each (unrounded sum for all three is 0.602).

Suppose both specialists vote `1` while all three weaker agents vote `0`. Under equal voting, `0` wins 3 to 2. Under log-odds weighting, the specialists carry $2.773$ against the trio's $0.602$, so `1` wins. Summing over all $2^5 = 32$ possible vote outcomes:

- Equal-weight majority accuracy: **0.772** (worse than one specialist alone at 0.800!).
- Bayes log-odds weighted accuracy: **0.824** (+0.052 over equal voting, and better than any single agent).

### Part 2: Borda count avoids a polarizing split

Five agents rank three options (`A`, `B`, `C`): two vote `A > B > C`, one votes `B > C > A`, one votes `C > B > A`, and one votes `B > A > C`. First-place votes tie between `A` (2) and `B` (2), with `C` getting 1. Borda scores award 2 points for first, 1 for second, and 0 for third:

- `A`: $2 + 2 + 0 + 0 + 1 = 5$.
- `B`: $1 + 1 + 2 + 1 + 2 = 7$.
- `C`: $0 + 0 + 1 + 2 + 0 = 3$.

Option `B` wins cleanly with 7 points because almost every agent ranks it first or second.

### Part 3: shared-error correlation

Now consider 5 agents that each have accuracy $p = 0.70$. With probability $\rho$, all five share the same error signal (acting like a single vote with accuracy 0.70); with probability $1 - \rho$, they vote independently:

| Shared-error rate $\rho$ | 0.00 | 0.25 | 0.50 | 0.75 | 1.00 |
|---|---|---|---|---|---|
| Majority accuracy | 0.837 | 0.803 | 0.768 | 0.734 | 0.700 |

As correlation rises from 0 to 1, the entire consensus bonus evaporates back to 0.700.

## Code

This script computes exact voting accuracies across all 32 outcomes, the Borda tally, the correlation sweep, and the Byzantine node counts.

```python
import itertools
import math

probs = [0.80, 0.80, 0.55, 0.55, 0.55]
weights = [math.log(p / (1.0 - p)) for p in probs]

for i, (p, w) in enumerate(zip(probs, weights), start=1):
    print(f"Agent {i}: p={p:.2f}, weight={w:.3f}")

eq_acc = 0.0
wt_acc = 0.0
for bits in itertools.product([0, 1], repeat=len(probs)):
    p_bits = 1.0
    for b, p in zip(bits, probs):
        p_bits *= p if b == 1 else (1.0 - p)
    if sum(bits) >= 3:
        eq_acc += p_bits
    s1 = sum(w for b, w in zip(bits, weights) if b == 1)
    s0 = sum(w for b, w in zip(bits, weights) if b == 0)
    if s1 > s0:
        wt_acc += p_bits
    elif s1 == s0:
        wt_acc += 0.5 * p_bits

print(f"Equal-weight accuracy: {eq_acc:.3f}")
print(f"Weighted accuracy:     {wt_acc:.3f} (diff={wt_acc - eq_acc:.3f})")
print(f"Experts sum: {sum(weights[:2]):.3f}, weaker sum: {sum(weights[2:]):.3f}")

rankings = [
    ["A", "B", "C"], ["A", "B", "C"], ["B", "C", "A"],
    ["C", "B", "A"], ["B", "A", "C"],
]
first = {"A": 0, "B": 0, "C": 0}
borda = {"A": 0, "B": 0, "C": 0}
for r in rankings:
    first[r[0]] += 1
    for rank, opt in enumerate(r):
        borda[opt] += (len(r) - 1 - rank)
print("First-place:", first, "Borda:", borda)

def corr_majority(k, p, rho):
    ind = sum(math.comb(k, j) * (p ** j) * ((1 - p) ** (k - j))
              for j in range((k + 1) // 2, k + 1))
    return rho * p + (1 - rho) * ind

for rho in (0.0, 0.25, 0.50, 0.75, 1.0):
    print(f"rho={rho:.2f} -> accuracy={corr_majority(5, 0.70, rho):.3f}")
for f in (1, 2, 3):
    print(f"f={f} -> min Byzantine nodes={3 * f + 1}")
```

## Where this shows up in LLMs

Production LLM-as-a-judge panels and ensemble routers use weighted voting across diverse model families precisely to lower error correlation $\rho$. When a task carries real risk (code merges, policy approvals, medical triage), teams avoid letting identical prompts outvote a specialist check, and they wire disagreement directly to an escalation queue rather than forcing a noisy tiebreak.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example with two specialists (p = 0.80) and three weaker agents (p = 0.55), why does equal majority voting score lower than a single specialist?",
      "options": [
        "Three weaker agents can outvote both specialists together, pulling accuracy down to 0.772",
        "Equal voting ignores the votes of agents 1 and 2",
        "Log-odds weights can only be used with even numbers of agents",
        "A specialist cannot vote for option 1"
      ],
      "answer": 0,
      "explain": "Under equal voting, every vote counts as 1, so the three 0.55 agents frequently override the two 0.80 experts. Bayes log-odds weighting fixes this, raising accuracy to 0.824."
    },
    {
      "q": "What is the Borda score of option B in the worked example?",
      "options": [
        "3",
        "5",
        "7",
        "9"
      ],
      "answer": 2,
      "explain": "Option B gets two first-place rankings (2 points each) and three second-place rankings (1 point each), totaling 7 points, beating A (5) and C (3)."
    },
    {
      "q": "Why does raising error correlation rho shrink the benefit of majority voting?",
      "options": [
        "It reduces each agent's token limit",
        "Agents fail on the same cases together, so extra copies stop providing independent evidence",
        "It forces the aggregator to use Borda count",
        "It makes log-odds weights negative"
      ],
      "answer": 1,
      "explain": "When agents share the same misconception, they vote wrongly in lockstep. At rho = 1.0, five agents achieve only 0.700, the same as a single agent."
    },
    {
      "q": "By the classical Byzantine bound n >= 3f + 1, what is the minimum number of nodes needed to tolerate f = 2 arbitrary faulty agents?",
      "options": [
        "3",
        "4",
        "5",
        "7"
      ],
      "answer": 3,
      "explain": "Substituting f = 2 into 3f + 1 gives 7 nodes. 4 nodes only tolerate f = 1 faulty agent."
    }
  ]
}
```
