---
title: "Game theory and Nash equilibrium"
summary: "Game theory models strategic choices where every player's outcome depends on others, using Nash equilibrium and minimax to predict stable strategies."
---

Optimization assumes the world holds still while you choose the best action. In a game, other agents react to your choice with goals of their own, so what counts as best depends on what everyone else does. Game theory formalises that interaction and defines stability through equilibrium: a point where nobody gains by changing strategy alone.

Move or drag inside the square below to pick a pair of mixed strategies $(p, q)$ for a penalty kick. Here $p$ is the chance the kicker shoots Left, and $q$ is the chance the goalie dives Left. The cobalt line shows the kicker's best response for any $q$, and the teal line shows the goalie's best response for any $p$. Watch the arrows at your chosen dot: they point the way each player wants to shift. The two lines cross only at the orange dot $(0.67, 0.33)$, where neither player has any reason to move.

```p5
// @title Best-response curves in a penalty kick game
// @height 360
// @caption Drag inside the square to test strategy pairs (p, q) against the Nash equilibrium.
function sketch(p, size) {
  var probP = 0.5;
  var probQ = 0.5;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updatePos() {
    var L = 70, R = p.width - 170, T = 36, B = p.height - 54;
    if (R < L + 120) { R = p.width - 28; }
    if (p.mouseX >= L - 10 && p.mouseX <= R + 10 && p.mouseY >= T - 10 && p.mouseY <= B + 10) {
      probP = p.constrain(p.map(p.mouseX, L, R, 0, 1), 0, 1);
      probQ = p.constrain(p.map(p.mouseY, B, T, 0, 1), 0, 1);
    }
  }
  p.mouseDragged = updatePos;
  p.mousePressed = updatePos;
  p.draw = function () {
    p.background(250, 250, 251);
    var wide = p.width >= 480;
    var L = 66, R = wide ? p.width - 185 : p.width - 28;
    var T = 36, B = wide ? p.height - 54 : p.height - 82;
    var W = R - L, H = B - T;
    function X(val) { return L + val * W; }
    function Y(val) { return B - val * H; }

    // Square frame
    p.fill(250, 250, 251);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.rect(L, T, W, H);
    p.line(X(0.5), T, X(0.5), B);
    p.line(L, Y(0.5), R, Y(0.5));

    var pStar = 2 / 3, qStar = 1 / 3;

    // Kicker best response p*(q): if q < 1/3 -> 1, if q > 1/3 -> 0
    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    p.line(X(1), Y(0), X(1), Y(qStar));
    p.line(X(1), Y(qStar), X(0), Y(qStar));
    p.line(X(0), Y(qStar), X(0), Y(1));

    // Goalie best response q*(p): if p < 2/3 -> 0, if p > 2/3 -> 1
    p.stroke(14, 140, 122);
    p.strokeWeight(3);
    p.line(X(0), Y(0), X(pStar), Y(0));
    p.line(X(pStar), Y(0), X(pStar), Y(1));
    p.line(X(pStar), Y(1), X(1), Y(1));

    // Current dot and deviation arrows
    var cx = X(probP), cy = Y(probQ);
    var kickerPref = probQ < qStar ? 1 : (probQ > qStar ? -1 : 0);
    var goaliePref = probP > pStar ? 1 : (probP < pStar ? -1 : 0);
    p.strokeWeight(2.5);
    if (kickerPref !== 0 && Math.abs(probQ - qStar) > 0.02) {
      p.stroke(36, 70, 216);
      p.line(cx, cy, cx + kickerPref * 28, cy);
    }
    if (goaliePref !== 0 && Math.abs(probP - pStar) > 0.02) {
      p.stroke(14, 140, 122);
      p.line(cx, cy, cx, cy - goaliePref * 28);
    }

    // Equilibrium dot
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(X(pStar), Y(qStar), 12);

    // User dot
    p.fill(20, 24, 31);
    p.circle(cx, cy, 9);

    // Expected score for kicker: p(1-q) + 2(1-p)q
    var ek = probP * (1 - probQ) + 2 * (1 - probP) * probQ;

    // Labels
    p.textSize(13);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    p.text("0.0", X(0), B + 6);
    p.text("0.67", X(pStar), B + 6);
    p.text("1.0", X(1), B + 6);
    p.text("Kicker P(Left) = p", (L + R) / 2, B + 26);

    p.textAlign(p.RIGHT, p.CENTER);
    p.text("1.0", L - 8, Y(1));
    p.text("0.33", L - 8, Y(qStar));
    p.text("0.0", L - 8, Y(0));

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Goalie P(Left) = q", L, 10);

    var infoX = wide ? R + 16 : L;
    var infoY = wide ? T + 12 : B + 46;
    p.text("p = " + probP.toFixed(2) + ", q = " + probQ.toFixed(2), infoX, infoY);
    p.fill(255, 79, 31);
    p.text("Nash: (0.67, 0.33)", infoX, infoY + (wide ? 24 : 18));
    if (wide) {
      p.fill(20, 24, 31);
      p.text("Kicker E = " + ek.toFixed(3), infoX, infoY + 56);
      p.fill(36, 70, 216);
      p.text("Blue: kicker best", infoX, infoY + 96);
      p.fill(14, 140, 122);
      p.text("Teal: goalie best", infoX, infoY + 118);
    }
  };
}
```

## The idea

A strategic game has three ingredients: the players, the actions available to each player, and the payoffs each combination of actions produces. A **pure strategy** picks one action for sure. A **mixed strategy** assigns probabilities across actions, keeping an opponent guessing.

Sometimes one action beats another no matter what the opponent picks. That inferior option is **strictly dominated**, and rational players never choose it. In the Prisoner's Dilemma, defecting always gives a higher payoff than cooperating whether the other player cooperates or defects, so both defect even though mutual cooperation would leave both better off.

When no pure strategy survives as a mutual best response, John Nash proved (1950) that every finite game still has at least one equilibrium if players are allowed to mix. At a **Nash equilibrium**, every player is already playing a best response to the others, so no one can improve by deviating unilaterally. In two-player **zero-sum** games, where one player's gain is the other's loss, John von Neumann's minimax theorem (1928) guarantees this equilibrium equals the best worst-case guarantee either player can secure.

## The formulas

For a two-player zero-sum game with payoff matrix $A$, the row player picks a probability vector $\mathbf{p}$ and the column player picks a probability vector $\mathbf{q}$. The expected payoff to the row player is:

$$
E(\mathbf{p}, \mathbf{q}) = \mathbf{p}^{\top} A \mathbf{q}
$$

Here $A_{ij}$ is the row player's payoff when row picks action $i$ and column picks action $j$ (the column player receives $-A_{ij}$).

By the minimax theorem, the equilibrium value $V^*$ satisfies:

$$
V^* = \max_{\mathbf{p}} \min_{\mathbf{q}} \mathbf{p}^{\top} A \mathbf{q} = \min_{\mathbf{q}} \max_{\mathbf{p}} \mathbf{p}^{\top} A \mathbf{q}
$$

To find a mixed equilibrium in a $2 \times 2$ game, use the **indifference principle**: each player picks probabilities that make the opponent's pure actions yield the exact same expected payoff. Otherwise, the opponent would switch purely to the higher-paying action.

## The worked example

First, check **strict dominance** in the Prisoner's Dilemma. Row payoffs are shown first in each pair (C = cooperate, D = defect):

| | Col: C | Col: D |
|---|---|---|
| **Row: C** | $(-1, -1)$ | $(-3, 0)$ |
| **Row: D** | $(0, -3)$ | $(-2, -2)$ |

If Column plays C, Row gets $0$ from D versus $-1$ from C (difference $+1$). If Column plays D, Row gets $-2$ from D versus $-3$ from C (difference $+1$). Defecting strictly dominates cooperating for both players, so $(D, D)$ is the unique Nash equilibrium.

Now solve the **asymmetric penalty kick** from the sketch. Rows are the kicker (Left, Right) and columns are the goalie (Left, Right). Entries give the kicker's expected score (the goalie gets the negative):

| | Goalie: Left | Goalie: Right |
|---|---|---|
| **Kicker: Left** | $0$ (saved) | $1$ (goal) |
| **Kicker: Right** | $2$ (goal, strong side) | $0$ (saved) |

Let $p$ be the kicker's probability of shooting Left, and $q$ be the goalie's probability of diving Left.

- **Make the goalie indifferent.** If the goalie dives Left, the kicker expects $0 \cdot p + 2(1 - p) = 2 - 2p$. If the goalie dives Right, the kicker expects $1 \cdot p + 0 \cdot (1 - p) = p$. Setting $2 - 2p = p$ gives $p^* = 2/3 \approx 0.667$.
- **Make the kicker indifferent.** If the kicker shoots Left, the kicker expects $0 \cdot q + 1(1 - q) = 1 - q$. If the kicker shoots Right, the kicker expects $2q$. Setting $1 - q = 2q$ gives $q^* = 1/3 \approx 0.333$.
- **Game value.** At $(p^*, q^*) = (0.667, 0.333)$, both pure kicker shots and both pure goalie dives yield $V^* = 2/3 \approx 0.667$.

Notice the counterintuitive twist: the kicker shoots Left two-thirds of the time even though Right pays twice as much when open! That extra frequency toward Left stops the goalie from sitting on the stronger Right side. By contrast, at $(0.5, 0.5)$ the expected score is $0.750$, and the kicker would prefer pure Right ($1.0$ instead of $0.5$ for Left), while the goalie would prefer pure Right (losing $-0.5$ instead of $-1.0$ for Left).

## Code

This script verifies the equilibrium mix, indifference condition, non-equilibrium deviation payoffs at $(0.5, 0.5)$, and Prisoner's Dilemma dominance.

```python
import numpy as np

# Asymmetric zero-sum penalty kick game (Kicker's payoff matrix)
A = np.array([[0.0, 1.0],
              [2.0, 0.0]])

p = 2.0 / 3.0
q = 1.0 / 3.0
kicker_mix = np.array([p, 1.0 - p])
goalie_mix = np.array([q, 1.0 - q])

value = float(kicker_mix @ A @ goalie_mix)
print("Kicker mix [Left, Right]:", np.round(kicker_mix, 3))
print("Goalie mix [Left, Right]:", np.round(goalie_mix, 3))
print("Game value:", round(value, 3))
print("Kicker pure [L, R] vs q*:", np.round(A @ goalie_mix, 3))
print("Kicker mix vs pure goalie [L, R]:", np.round(kicker_mix @ A, 3))

# Check non-equilibrium profile (0.5, 0.5)
p0 = np.array([0.5, 0.5])
q0 = np.array([0.5, 0.5])
print("At (0.5, 0.5) E_K:", round(float(p0 @ A @ q0), 3))
print("  Kicker pure L:", round(float(np.array([1, 0]) @ A @ q0), 3),
      "pure R:", round(float(np.array([0, 1]) @ A @ q0), 3))
print("  Goalie (-E_K) pure L:", round(float(-(p0 @ A @ np.array([1, 0]))), 3),
      "pure R:", round(float(-(p0 @ A @ np.array([0, 1]))), 3))

# Prisoner's Dilemma dominance check for row player
PD_row = np.array([[-1, -3], [0, -2]])
print("PD Defect minus Cooperate [vs C, vs D]:", PD_row[1] - PD_row[0])
```

## Where this shows up in LLMs

Preference alignment can be cast as a two-player game where a policy tries to produce answers preferred by human judges over an opposing policy, turning reward-model optimization into a search for a Nash equilibrium against a rival. Classic adversarial training frameworks such as generative adversarial networks also solve a minimax game between a generator and a discriminator. Multi-agent language model systems, from debate protocols to negotiation benchmarks, rely on the same equilibrium concepts to analyse whether agents cooperate, bluff, or defect.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the asymmetric penalty kick game, why does the kicker shoot Left 2/3 of the time even though Right yields 2 points when open?",
      "options": [
        "Right is strictly dominated by Left",
        "Shooting Left more often makes the goalie indifferent between diving Left and diving Right",
        "The kicker is trying to minimize the expected score",
        "The goalie never dives Right in zero-sum games"
      ],
      "answer": 1,
      "explain": "If the kicker shot Right more than 1/3 of the time, the goalie would always dive Right and shut down the strong side. Playing p = 2/3 makes both goalie dives give the same expected loss (0.667), removing any incentive to exploit."
    },
    {
      "q": "Why is the strategy pair (0.5, 0.5) not a Nash equilibrium in the worked example?",
      "options": [
        "Both players receive zero expected payoff",
        "It violates the probability sum rule",
        "Given the opponent plays 0.5, the kicker gains by switching to pure Right (1.0 vs 0.5)",
        "Mixed strategies cannot sum to 1"
      ],
      "answer": 2,
      "explain": "At q = 0.5, shooting pure Right yields expected score 1.0 versus 0.5 for Left (and 0.75 for mixing). Because a player can strictly improve by deviating unilaterally, (0.5, 0.5) is unstable."
    },
    {
      "q": "In the Prisoner's Dilemma table, what does it mean that Defect strictly dominates Cooperate?",
      "options": [
        "Defect gives a higher payoff regardless of what the other player chooses",
        "Both players earn their highest possible combined score at (D, D)",
        "Players must flip a fair coin between C and D",
        "Cooperate is only worse when the opponent cooperates"
      ],
      "answer": 0,
      "explain": "Row gains +1 from switching C to D both when Column plays C (0 vs -1) and when Column plays D (-2 vs -3). Mutual cooperation (-1, -1) actually beats mutual defection (-2, -2), which is the dilemma."
    },
    {
      "q": "What defines a Nash equilibrium in any finite game?",
      "options": [
        "Every player achieves the maximum possible payoff in the payoff matrix",
        "Players take turns revealing their choices before acting",
        "Total payoffs across all players must equal zero",
        "No player can gain a higher expected payoff by changing only their own strategy"
      ],
      "answer": 3,
      "explain": "Stability means unilateral deviation cannot help anyone. Total payoffs do not need to be zero (as in the Prisoner's Dilemma), and players do not always reach the best joint outcome."
    }
  ]
}
```
