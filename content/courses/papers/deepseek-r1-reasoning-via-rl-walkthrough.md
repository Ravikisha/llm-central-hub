---
title: "DeepSeek-R1: Incentivizing Reasoning Capability via Reinforcement Learning"
summary: "DeepSeek-AI (2025) used group-relative RL with verifiable rewards to induce self-checking reasoning, then stabilized and distilled it into smaller models."
---

DeepSeek-AI, "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning" (2025). Strong reasoning models normally rely on large supervised datasets of human-written step-by-step solutions. DeepSeek-R1 asked whether pure reinforcement learning (RL) with verifiable outcome rewards can teach a base model to think longer, verify its own steps and backtrack without imitating human traces first.

## The problem

Supervised fine-tuning on curated chains of thought is expensive to scale and caps reasoning style at what human annotators write down. Traditional RL with Proximal Policy Optimization (PPO) also adds heavy memory overhead: alongside the policy model, it trains a separate value (critic) network of similar size just to estimate token-level baselines. For a 671B-parameter model, doubling resident training weights is costly.

## The contribution

Building on Group Relative Policy Optimization (GRPO) from Shao et al., "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models" (2024), the authors released two milestones:

- **DeepSeek-R1-Zero** ran RL directly on the pretrained DeepSeek-V3-Base checkpoint with **no supervised fine-tuning**. It used only deterministic, rule-based **accuracy rewards** (exact math answers, passing code tests) and **format rewards** (reasoning placed inside `<think>...</think>` tags). Longer reasoning, self-verification and backtracking emerged on their own, though the outputs suffered from poor readability and mixed languages.
- **DeepSeek-R1** added a four-stage pipeline to fix readability and generalize beyond math and code: (1) cold-start SFT on thousands of clean reasoning traces, (2) reasoning-oriented RL adding a language-consistency reward, (3) rejection sampling plus SFT mixing verified reasoning outputs with general non-reasoning data, and (4) final RL across all scenarios combining rule-based checks with helpfulness and safety reward models.

The team also distilled R1's generated reasoning traces into smaller dense open-weight models (based on Qwen and Llama families, from 1.5B to 70B parameters), showing that distillation beat running RL directly on small models from scratch.

## The method

Drag left and right in the sketch to move the probability ratio $\rho = \pi_\theta / \pi_{\theta_{\text{old}}}$, and click to flip between a positive advantage (a winning answer) and a negative advantage (a losing answer). The cobalt line is the unclipped objective $\rho \hat{A}$; the orange curve is the clipped GRPO surrogate that stops pushing too hard once $\rho$ leaves $[0.8, 1.2]$.

```p5
// @title How GRPO clips policy updates
// @height 330
// @caption Drag to change ratio rho. Click to flip positive or negative advantage.
function sketch(p, size) {
  var rho = 1.35;
  var adv = 1.207;
  var eps = 0.2;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    rho = p.constrain(p.map(p.mouseX, 56, p.width - 24, 0.5, 1.5), 0.5, 1.5);
  };
  p.mouseClicked = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      adv = adv > 0 ? -1.114 : 1.207;
    }
  };
  function surr(r) {
    var c = p.constrain(r, 1 - eps, 1 + eps);
    return Math.min(r * adv, c * adv);
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 24, T = 36, B = p.height - 46;
    var yMin = -2.0, yMax = 2.0;
    function X(r) { return L + ((r - 0.5) / 1.0) * (R - L); }
    function Y(v) { return B - ((v - yMin) / (yMax - yMin)) * (B - T); }
    p.fill(20, 24, 31, 30);
    p.noStroke();
    p.rect(X(1 - eps), T, X(1 + eps) - X(1 - eps), B - T);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = -2; g <= 2; g += 1) { p.line(L, Y(g), R, Y(g)); }
    p.stroke(20, 24, 31);
    p.line(L, Y(0), R, Y(0));
    p.line(L, T, L, B);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = -2; g <= 2; g += 1) { p.text(g.toFixed(1), L - 8, Y(g)); }
    p.textAlign(p.CENTER, p.TOP);
    for (var r = 0.5; r <= 1.51; r += 0.25) { p.text(r.toFixed(2), X(r), B + 6); }
    p.text("probability ratio rho", (L + R) / 2, B + 24);
    p.stroke(36, 70, 216);
    p.strokeWeight(2);
    p.line(X(0.5), Y(0.5 * adv), X(1.5), Y(1.5 * adv));
    p.stroke(255, 79, 31);
    p.strokeWeight(3);
    var px = X(0.5), py = Y(surr(0.5));
    for (var s = 0.51; s <= 1.501; s += 0.01) {
      var nx = X(s), ny = Y(surr(s));
      p.line(px, py, nx, ny);
      px = nx; py = ny;
    }
    var mx = X(rho), my = Y(surr(rho));
    p.noStroke();
    p.fill(14, 140, 122);
    p.circle(mx, my, 10);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("A = " + adv.toFixed(3) + " | rho = " + rho.toFixed(2) + " | clipped = " + surr(rho).toFixed(3), L + 8, T - 8);
    p.fill(36, 70, 216);
    p.textAlign(p.LEFT, p.TOP);
    p.text("unclipped rho * A", L + 8, T + 6);
    p.fill(255, 79, 31);
    p.text("clipped surrogate (eps = 0.2)", L + 8, T + 24);
  };
}
```

GRPO removes the learned critic by sampling a group of $G$ completions $\{o_1, \dots, o_G\}$ for each prompt $q$, scoring them with rules to get rewards $\{r_1, \dots, r_G\}$, and standardizing each reward against its own group:

$$
\hat{A}_i = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}{\operatorname{std}(r_1, \dots, r_G)}
$$

Here $\hat{A}_i$ is the group-relative advantage of completion $i$. The policy maximizes the clipped token objective minus a KL divergence penalty to reference model $\pi_{\text{ref}}$:

$$
\mathcal{L}_{\text{token}} = \min\!\bigl(\rho_{i,t}\hat{A}_i,\ \operatorname{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_i\bigr) - \beta \left(\frac{\pi_{\text{ref}}}{\pi_\theta} - \log\frac{\pi_{\text{ref}}}{\pi_\theta} - 1\right)
$$

Here $\rho_{i,t} = \pi_\theta(o_{i,t}) / \pi_{\theta_{\text{old}}}(o_{i,t})$ is the probability ratio for token $t$, $\epsilon$ sets the clipping width, and $\beta$ weights the non-negative KL estimator that keeps the policy from drifting too far from $\pi_{\text{ref}}$.

## The worked example

Take an **illustrative** group of $G = 5$ completions to one math prompt with rewards $r = [1.0, 1.0, 0.2, 0.0, 0.2]$: two right and formatted (`1.0`), two wrong but formatted (`0.2`), and one wrong and unformatted (`0.0`).

The group mean is `0.480` and population standard deviation is `0.431`. Standardizing gives advantages:

| Completion | Reward $r_i$ | Advantage $\hat{A}_i$ | Signal |
|---|---|---|---|
| $o_1, o_2$ | 1.0 | +1.207 | Reinforce tokens |
| $o_3, o_5$ | 0.2 | -0.650 | Suppress tokens |
| $o_4$ | 0.0 | -1.114 | Suppress strongly |

Notice what happens when a prompt is too easy or too hard and all rewards tie (`[1, 1, 1, 1, 1]`): every advantage becomes `0.0`, producing zero learning signal for that prompt.

Now evaluate one token with $\epsilon = 0.2$ and $\beta = 0.04$:

- For winning completion $o_1$ ($\hat{A}_1 = 1.207$) at $\rho = 1.35$: unclipped is `1.629`, clipped is $1.2 \times 1.207 = 1.448$, so the minimum caps the term at `1.448`. If $\pi_{\text{ref}} / \pi_\theta = 0.80$, the KL term equals `0.0231`, subtracting $\beta \cdot \text{KL} = 0.0009$ for a net objective of `1.447`.
- For losing completion $o_4$ ($\hat{A}_4 = -1.114$) at $\rho = 0.65$: unclipped is `-0.724` and clipped is `-0.891`, so the minimum picks `-0.891` and limits further probability drops. At $\rho = 1.35$, the minimum picks the unclipped `-1.504`, letting the update push a bad token back down.

## Try it in Python

This script reproduces the group advantages, tied-group collapse, clipped surrogate cases and KL penalty.

```python
import numpy as np

r = np.array([1.0, 1.0, 0.2, 0.0, 0.2])
mean_r, std_r = float(r.mean()), float(r.std())
adv = (r - mean_r) / std_r
print("mean:", round(mean_r, 3), "std:", round(std_r, 3))
print("advantages:", np.round(adv, 3).tolist())

r_tie = np.ones(5)
adv_tie = (r_tie - r_tie.mean()) / (r_tie.std() + 1e-8)
print("tied advantages:", np.round(adv_tie, 3).tolist())

eps, beta = 0.2, 0.04
def token_surr(rho, a):
    unclipped = rho * a
    clipped = float(np.clip(rho, 1 - eps, 1 + eps)) * a
    return unclipped, clipped, min(unclipped, clipped)

u1, c1, s1 = token_surr(1.35, adv[0])
ref_over_pi = 0.80
kl = ref_over_pi - float(np.log(ref_over_pi)) - 1.0
print(f"win  rho=1.35: unclipped={u1:.3f}, clipped={c1:.3f}, min={s1:.3f}")
print(f"kl={kl:.4f}, beta*kl={beta*kl:.4f}, net={s1 - beta*kl:.3f}")

for rho in [0.65, 1.35]:
    u, c, s = token_surr(rho, adv[3])
    print(f"lose rho={rho:.2f}: unclipped={u:.3f}, clipped={c:.3f}, min={s:.3f}")
```

## What to reproduce

1. **Wrap a small verifier.** Pair a small open math model with an exact numeric answer checker and a `<think>...</think>` regex format check.
2. **Sample groups of $G = 8$ answers.** Log how often all completions tie (producing zero advantage), since those batches waste generation compute.
3. **Compare RL versus distillation.** Fine-tune a small model on verified traces emitted by a stronger model and compare validation gains per GPU hour against direct RL.

## Where the paper stops

The authors candidly documented two approaches that did **not** work well: Process Reward Models (defining clean intermediate steps and stopping reward hacking proved hard) and Monte Carlo Tree Search (the token action space dwarfs board games, making value estimation brittle). R1 also shows sensitivity to few-shot prompting, working best with direct zero-shot problem statements, and relies on non-trivial general reward modeling for non-verifiable tasks such as open-ended writing.

### Where this shows up in LLMs

GRPO-style RL with verifiable rewards (RLVR) rapidly became the standard recipe for training reasoning models in math, code and agentic tool use. Pairing a cold-start format stage with critic-free RL lets teams scale reasoning compute at test time by training models to spend extra thinking tokens when a problem is hard.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does GRPO cut training memory substantially compared to standard PPO?",
      "options": [
        "It freezes all transformer attention layers during RL",
        "It replaces exact rewards with random noise",
        "It trains only one token per prompt",
        "It removes the separate learned critic network and normalizes rewards inside each sampled group"
      ],
      "answer": 3,
      "explain": "PPO normally holds a separate critic model roughly the size of the policy. GRPO computes advantages from the mean and standard deviation of G sampled completions for the same prompt instead."
    },
    {
      "q": "In the worked example with r = [1.0, 1.0, 0.2, 0.0, 0.2], what happens to every advantage if all five completions tie at 1.0?",
      "options": [
        "Every advantage jumps to +1.0",
        "Every advantage becomes 0.0, giving no gradient signal for that prompt",
        "The model switches automatically to PPO",
        "The KL penalty turns negative"
      ],
      "answer": 1,
      "explain": "Subtracting the group mean yields zero for every sample when all rewards match, so easy or impossible prompts where every attempt agrees contribute zero advantage."
    },
    {
      "q": "Which weakness appeared in DeepSeek-R1-Zero before adding cold-start SFT and a language-consistency reward?",
      "options": [
        "Inability to generate more than 50 tokens",
        "Refusal to use the think tag format",
        "Poor readability and mixing multiple languages inside reasoning traces",
        "Zero ability to verify its own calculations"
      ],
      "answer": 2,
      "explain": "Pure RL without SFT spontaneously developed self-verification and long thinking traces, but outputs often blended languages and read poorly."
    },
    {
      "q": "In the worked example for a losing token (A = -1.114), what does the min() clipping rule pick when rho = 1.35?",
      "options": [
        "The unclipped value -1.504, so the update can still push down a bad token whose probability rose",
        "The clipped value -1.337",
        "Zero",
        "The positive advantage +1.207"
      ],
      "answer": 0,
      "explain": "Because the objective takes min(rho * A, clip(rho) * A), for negative A and rho > 1.2 the unclipped value is lower (-1.504 vs -1.337), so it is kept to penalize the bad token."
    }
  ]
}
```
