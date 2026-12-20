---
title: "GRPO and rejection sampling"
summary: "Rejection sampling reinforces the best model drafts with supervised loss, while GRPO removes PPO's critic network by scoring each sample against the rest of its group."
---

When a task has a checker, such as a unit test or a math answer key, a model can produce several drafts and learn from the ones that pass. Standard PPO supports this, yet it requires a second neural network called the critic to estimate baseline values, which roughly doubles memory for that stage. Rejection sampling and Group Relative Policy Optimisation (GRPO) both sidestep the critic.

Drag left and right in the sketch below to change the single-attempt pass rate $p$. The curve shows the probability that at least one draft out of $n$ succeeds, and the dots mark $n = 4$, $n = 8$ and $n = 16$. Watch how even a modest $p$ jumps close to certainty when you sample more drafts.

```p5
// @title Best-of-n pass rate as sample count grows
// @height 340
// @caption Drag left and right to change single-attempt pass rate p.
function sketch(p, size) {
  var pSingle = 0.30;
  var nMax = 16;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateP() {
    pSingle = p.constrain(p.map(p.mouseX, 56, p.width - 24, 0.05, 0.80), 0.05, 0.80);
  }
  p.mouseDragged = updateP;
  p.mousePressed = updateP;
  function passRate(n) {
    return 1 - Math.pow(1 - pSingle, n);
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 24, T = 28, B = p.height - 48;
    function X(n) { return L + ((n - 1) / (nMax - 1)) * (R - L); }
    function Y(v) { return B - v * (B - T); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) { p.line(L, Y(g * 0.25), R, Y(g * 0.25)); }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 4; g++) { p.text((g * 25) + "%", L - 8, Y(g * 0.25)); }
    p.textAlign(p.CENTER, p.TOP);
    var ticks = [1, 4, 8, 12, 16];
    for (var i = 0; i < ticks.length; i++) { p.text(ticks[i], X(ticks[i]), B + 6); }
    p.text("number of sampled drafts n", (L + R) / 2, B + 26);
    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    for (var n = 1; n < nMax; n++) {
      p.line(X(n), Y(passRate(n)), X(n + 1), Y(passRate(n + 1)));
    }
    var marks = [
      { n: 4, col: [255, 79, 31] },
      { n: 8, col: [14, 140, 122] },
      { n: 16, col: [36, 70, 216] }
    ];
    for (var m = 0; m < marks.length; m++) {
      var mk = marks[m];
      var vy = passRate(mk.n);
      p.noStroke();
      p.fill(mk.col[0], mk.col[1], mk.col[2]);
      p.circle(X(mk.n), Y(vy), 10);
      p.fill(20, 24, 31);
      p.textAlign(mk.n === 16 ? p.RIGHT : p.CENTER, p.BOTTOM);
      p.text((vy * 100).toFixed(1) + "%", X(mk.n), Y(vy) - 10);
    }
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("single-attempt p = " + pSingle.toFixed(2), L + 12, T + 12);
    p.fill(110, 118, 129);
    p.text("best-of-4: " + passRate(4).toFixed(3) + "  best-of-8: " + passRate(8).toFixed(3), L + 12, T + 32);
  };
}
```

## The idea

**Rejection sampling fine-tuning** is the simplest loop. For each prompt, generate $n$ independent drafts, score each one with a reward model or verifier, keep the winners (either the single top draft or every draft that passes), and train the policy on those winners with ordinary supervised cross-entropy. It only teaches from positive examples, so it never actively pushes down bad reasoning paths.

**GRPO**, introduced by Shao et al. (2024) in *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*, keeps the policy-gradient updates of PPO so both good and bad drafts shape the weights. Instead of training a separate critic to predict the prompt's expected reward, GRPO samples a group of $G$ outputs for the same prompt, scores all $G$ of them, and compares each output against the group average. Drafts above the group mean receive a positive advantage; drafts below it receive a negative advantage.

That group baseline frees the GPU memory that PPO spends on the critic network and its optimiser states. It also matches the way rule-based verifiers behave: when every output gets the same score (all right or all wrong), the group tells the model nothing new about which path was better.

## The formulas

If a single draft passes with probability $p$, the chance that at least one of $n$ independent drafts passes is:

$$
P(\text{pass at least once in } n) = 1 - (1 - p)^n
$$

Here $p$ is the single-attempt success probability and $n$ is the number of independent samples.

For GRPO, sample a group of $G$ outputs $\{o_1, \dots, o_G\}$ with rewards $\{r_1, \dots, r_G\}$. The group-relative advantage for output $o_i$ is:

$$
\hat{A}_i = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}{\operatorname{std}(r_1, \dots, r_G)}
$$

Here $\operatorname{mean}$ and $\operatorname{std}$ are taken over the $G$ rewards in that prompt's group. In code, add a small floor such as $10^{-8}$ to the denominator (or zero the advantage) when all rewards are equal so you never divide by zero.

For each output, let $\rho_i = \pi_\theta(o_i) / \pi_{\theta_{\text{old}}}(o_i)$ be the importance ratio and $\varepsilon$ be the clip range (such as $0.2$). The clipped objective minus a non-negative KL penalty is:

$$
J_{\text{GRPO}}(\theta) = \frac{1}{G}\sum_{i=1}^{G}\Big[\min\big(\rho_i \hat{A}_i,\; \operatorname{clip}(\rho_i, 1-\varepsilon, 1+\varepsilon)\hat{A}_i\big) - \beta\, D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})\Big]
$$

Here $\beta$ weights the KL penalty against the frozen reference policy $\pi_{\text{ref}}$. The usual token-level estimator is $D_{\text{KL}} = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$, which is always zero or positive.

## The worked example

The numbers below are illustrative, made up to show the arithmetic. First check rejection sampling when a single draft succeeds with $p = 0.30$:
- At $n = 1$, pass rate is $0.300$.
- At $n = 4$, $1 - 0.70^4 = 0.760$.
- At $n = 8$, $1 - 0.70^8 = 0.942$.
- At $n = 16$, $1 - 0.70^{16} = 0.997$.

Now take a GRPO group of $G = 4$ drafts with rewards $(1.0, 0.8, 0.2, 0.0)$. The mean is $0.500$ and the population standard deviation is $0.412$. Dividing $(r_i - 0.500)$ by $0.412$ gives advantages $(+1.213, +0.728, -0.728, -1.213)$.

Set $\varepsilon = 0.2$ and $\beta = 0.04$, and evaluate one illustrative token position per draft:

| Draft | Reward | $\hat{A}_i$ | Ratio $\rho_i$ | Clipped $\rho_i$ | $\min$ surrogate | $\pi_{\text{ref}}/\pi_\theta$ | KL | Total |
|---|---|---|---|---|---|---|---|---|
| $o_1$ | 1.0 | $+1.213$ | 1.30 | 1.20 | $+1.455$ | 0.80 | 0.0231 | $+1.4543$ |
| $o_2$ | 0.8 | $+0.728$ | 0.90 | 0.90 | $+0.655$ | 1.00 | 0.0000 | $+0.6548$ |
| $o_3$ | 0.2 | $-0.728$ | 0.70 | 0.80 | $-0.582$ | 1.25 | 0.0269 | $-0.5832$ |
| $o_4$ | 0.0 | $-1.213$ | 1.10 | 1.10 | $-1.334$ | 1.05 | 0.0012 | $-1.3340$ |

Notice both clips in action. For $o_1$, $\hat{A}_1$ is positive and $\rho_1 = 1.30$ exceeds $1.20$, so the minimum picks $1.20 \times 1.213 = +1.455$ instead of $+1.576$. For $o_3$, $\hat{A}_3$ is negative and $\rho_3 = 0.70$ falls below $0.80$, so the minimum picks $0.80 \times (-0.728) = -0.582$ instead of $-0.509$. Averaging the four totals gives a group objective of $+0.048$. Rejection sampling on the same rewards would simply keep $o_1$ (reward $1.000$) or the two drafts with reward $\ge 0.8$ (mean $0.900$), discarding the negative signal from $o_3$ and $o_4$.

## Code

This script reproduces the pass-rate curve and the full GRPO table.

```python
import numpy as np

# Rejection sampling best-of-n pass rate
p_single = 0.30
for n in (1, 4, 8, 16):
    pass_n = 1.0 - (1.0 - p_single) ** n
    print(f"best-of-{n:>2} pass rate: {pass_n:.3f}")

# GRPO group of G = 4 (illustrative numbers)
rewards = np.array([1.0, 0.8, 0.2, 0.0])
mean_r = rewards.mean()
std_r = rewards.std(ddof=0)
advantages = (rewards - mean_r) / std_r
print(f"mean={mean_r:.3f}, std={std_r:.3f}")
print("advantages:", np.round(advantages, 3))

ratios = np.array([1.30, 0.90, 0.70, 1.10])
ref_ratios = np.array([0.80, 1.00, 1.25, 1.05])
eps, beta_kl = 0.2, 0.04

clipped = np.clip(ratios, 1.0 - eps, 1.0 + eps)
surr1 = ratios * advantages
surr2 = clipped * advantages
min_surr = np.minimum(surr1, surr2)
kl = ref_ratios - np.log(ref_ratios) - 1.0
total = min_surr - beta_kl * kl

for i in range(4):
    print(
        f"o{i+1}: A={advantages[i]:+.3f} s1={surr1[i]:+.3f} s2={surr2[i]:+.3f} "
        f"min={min_surr[i]:+.3f} kl={kl[i]:.4f} total={total[i]:+.4f}"
    )

print(f"GRPO mean objective: {total.mean():+.3f}")
print(f"rejection kept >= 0.8 mean: {rewards[rewards >= 0.8].mean():.3f}")
```

## Where this shows up in LLMs

Reasoning and coding pipelines rely heavily on both ideas whenever answers can be checked automatically by unit tests, symbolic solvers, or answer keys. Rejection sampling is a simple way to bootstrap supervised training data from an existing checkpoint, while GRPO serves as a memory-light reinforcement learning stage for pushing performance further without paying to store and train a separate critic model.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What component of PPO does GRPO eliminate to save GPU memory?",
      "options": [
        "The separate critic (value) network",
        "The frozen reference policy",
        "The tokenizer",
        "The clipping parameter epsilon"
      ],
      "answer": 0,
      "explain": "GRPO computes advantages by normalising rewards within a group of G samples for the same prompt, removing the critic network. It still keeps the reference policy for the KL penalty and uses clipping."
    },
    {
      "q": "Using the worked example, why is o3 clipped from rho = 0.70 to 0.80?",
      "options": [
        "Because its reward is the highest in the group",
        "Because its advantage is negative and the minimum selects the lower product (-0.582 vs -0.509)",
        "Because KL divergence must be negative",
        "Because the standard deviation is zero"
      ],
      "answer": 1,
      "explain": "For negative advantage -0.728, reducing the ratio to 0.70 makes the unclipped term -0.509 less negative than -0.582, so the minimum takes the clipped value and stops pushing the probability down further."
    },
    {
      "q": "If a model solves a math prompt correctly on 30% of single attempts, about how often does at least one of 8 independent drafts succeed?",
      "options": ["30.0%", "76.0%", "99.7%", "94.2%"],
      "answer": 3,
      "explain": "The chance all 8 fail is 0.7^8 = 0.058, so at least one succeeds with probability 1 - 0.058 = 0.942 (94.2%). The value 76.0% is for 4 drafts."
    },
    {
      "q": "What happens to the group-relative advantage if all G drafts in a GRPO group receive the exact same reward?",
      "options": [
        "Every draft receives advantage +1.0",
        "The clipped ratio doubles automatically",
        "The variance is zero, so the group provides no learning signal unless skipped or floored",
        "GRPO switches to rejection sampling automatically"
      ],
      "answer": 2,
      "explain": "When all rewards match, r_i - mean(r) is zero for every draft and std(r) is zero, which produces division by zero unless implementations add a small epsilon or skip the group."
    }
  ]
}
```
