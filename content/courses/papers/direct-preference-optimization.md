---
title: "Direct Preference Optimization: Your Language Model is Secretly a Reward Model"
summary: "Rafailov et al. (2023) turned RLHF into a simple classification loss on preference pairs, optimizing the policy directly without fitting a separate reward model."
---

Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, and Chelsea Finn, "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (2023). Aligning a language model with human preferences normally takes a tricky reinforcement learning pipeline. DPO uses an exact algebraic rewrite to remove both the reward model and the RL loop. This lesson covers the bottleneck, the rewrite, a worked example, and the limits.

## The problem

Standard reinforcement learning from human feedback (RLHF) starts from a supervised fine-tuned reference model $\pi_{\text{ref}}$ and runs two more stages. First, it fits a separate reward model $r_\phi(x, y)$ on pairs of human preferences $(x, y_w, y_l)$, where $y_w$ is the chosen completion and $y_l$ is the rejected one for prompt $x$. Second, it runs online reinforcement learning (usually PPO) to adjust the policy $\pi_\theta$ so it earns high reward while staying close to $\pi_{\text{ref}}$ under a KL-divergence penalty controlled by $\beta$.

That pipeline is fragile. Training holds several large models in memory, samples fresh completions online, and tunes sensitive RL settings like value updates and KL schedules. Small errors let the policy exploit reward-model flaws and drift into unnatural text.

## The contribution

The authors show that the optimal policy of the KL-constrained RLHF objective has an exact closed-form relationship to the reward function. Rearranging that equation expresses the reward directly in terms of the policy and the frozen reference model. When you substitute that expression into the Bradley-Terry preference model, the intractable normalizing constant cancels out completely.

The result is a single **binary cross-entropy loss** computed directly on the offline dataset of preference pairs. No separate reward model is trained, no online rollouts are sampled, and no RL optimizer is needed.

## The method

Drag left and right to vary the implicit reward margin $\Delta = \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l)$. Watch the cobalt DPO loss $-\log \sigma(\Delta)$ and teal gradient weight $\sigma(-\Delta)$: both grow large when the policy prefers the rejected answer.

```p5
// @title DPO loss and gradient weight vs reward margin
// @height 330
// @caption Drag left and right to move the implicit reward margin from -3 to +3.
function sketch(p, size) {
  var margin = -0.5;
  function sigmoid(z) { return 1.0 / (1.0 + Math.exp(-z)); }

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    margin = p.constrain(p.map(p.mouseX, 56, p.width - 28, -3.0, 3.0), -3.0, 3.0);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 60, R = p.width - 28, T = 50, B = p.height - 54;
    var xMin = -3.0, xMax = 3.0, yMin = 0.0, yMax = 3.2;
    function X(m) { return L + ((m - xMin) / (xMax - xMin)) * (R - L); }
    function Y(v) { return B - ((v - yMin) / (yMax - yMin)) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 3; g++) { p.line(L, Y(g), R, Y(g)); }
    p.line(X(0), T, X(0), B);
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    var px = X(xMin), py = Y(-Math.log(sigmoid(xMin)));
    for (var m = xMin + 0.08; m <= xMax + 0.001; m += 0.08) {
      var nx = X(m), ny = Y(Math.min(yMax, -Math.log(sigmoid(m))));
      p.line(px, py, nx, ny);
      px = nx;
      py = ny;
    }

    p.stroke(14, 140, 122);
    p.strokeWeight(3);
    px = X(xMin);
    py = Y(sigmoid(-xMin));
    for (m = xMin + 0.08; m <= xMax + 0.001; m += 0.08) {
      nx = X(m);
      ny = Y(sigmoid(-m));
      p.line(px, py, nx, ny);
      px = nx;
      py = ny;
    }

    var prob = sigmoid(margin);
    var loss = -Math.log(prob);
    var gradW = sigmoid(-margin);
    var mx = X(margin);
    p.stroke(255, 79, 31);
    p.strokeWeight(1.5);
    p.line(mx, T, mx, B);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(mx, Y(Math.min(yMax, loss)), 11);
    p.circle(mx, Y(gradW), 9);

    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 3; g++) { p.text(g.toFixed(1), L - 8, Y(g)); }
    p.textAlign(p.CENTER, p.TOP);
    for (var t = -3; t <= 3; t += 1) { p.text(t.toFixed(0), X(t), B + 6); }
    p.text("implicit reward margin (chosen minus rejected)", (L + R) / 2, B + 26);

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("margin = " + margin.toFixed(2) + " | loss = " + loss.toFixed(3) + " | grad weight = " + gradW.toFixed(3), L + 6, 14);
    p.fill(36, 70, 216);
    p.text("DPO loss: -log sigmoid(margin)", L + 6, 32);
    p.fill(14, 140, 122);
    p.text("Gradient weight: sigmoid(-margin)", L + 230, 32);
  };
}
```

Start from the KL-constrained reward maximization problem. Its unique optimal policy $\pi_r$ satisfies:

$$
\pi_r(y \mid x) = \frac{1}{Z(x)} \, \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta}\, r(x, y)\right)
$$

Here $\pi_{\text{ref}}$ is the frozen reference policy, $r(x, y)$ is the reward function, $\beta > 0$ sets how strongly the policy is pulled toward $\pi_{\text{ref}}$, and $Z(x) = \sum_y \pi_{\text{ref}}(y \mid x) \exp(r(x, y)/\beta)$ is the partition function that ensures probabilities sum to one.

Taking logs and solving for $r(x, y)$ gives:

$$
r(x, y) = \beta \log \frac{\pi_r(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)
$$

Next, plug this reward into the Bradley-Terry preference model, $p(y_w \succ y_l \mid x) = \sigma(r(x, y_w) - r(x, y_l))$, where $\sigma(z) = 1 / (1 + e^{-z})$ is the sigmoid function. Because $\beta \log Z(x)$ depends only on the prompt $x$, subtracting $r(x, y_l)$ from $r(x, y_w)$ cancels it out exactly. Replacing $\pi_r$ with our learned policy $\pi_\theta$ gives the DPO objective over dataset $\mathcal{D}$:

$$
\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\!\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]
$$

With implicit reward $\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$ and margin $\Delta = \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l)$, the loss is simply $-\log \sigma(\Delta)$. Its gradient weights each pair by $\sigma(-\Delta) = 1 - \sigma(\Delta)$: misranked pairs get a larger push, while correct pairs get a smaller update.

## The worked example

Consider one prompt $x$ with a chosen answer $y_w$, a rejected answer $y_l$, and $\beta = 0.1$. In an autoregressive language model, $\log \pi(y \mid x)$ is the sum of token log-probabilities across completion $y$. Use illustrative sequence log-probabilities where the reference model initially favors the rejected answer: $\log \pi_{\text{ref}}(y_w \mid x) = -12.0$ and $\log \pi_{\text{ref}}(y_l \mid x) = -11.0$.

Evaluate three policy states:

| Policy state | $\log \pi_\theta(y_w)$ | $\log \pi_\theta(y_l)$ | $\hat{r}_\theta(y_w)$ | $\hat{r}_\theta(y_l)$ | Margin $\Delta$ | Loss | Grad weight |
|---|---|---|---|---|---|---|---|
| Start ($\pi_\theta = \pi_{\text{ref}}$) | -12.0 | -11.0 | 0.000 | 0.000 | 0.000 | 0.693 | 0.500 |
| Misaligned | -14.0 | -8.0 | -0.200 | 0.300 | -0.500 | 0.974 | 0.622 |
| Aligned | -7.0 | -16.0 | 0.500 | -0.500 | 1.000 | 0.313 | 0.269 |

Walk through the misaligned row step by step:

1. Compute the log-ratios relative to $\pi_{\text{ref}}$: $-14.0 - (-12.0) = -2.0$ for $y_w$, and $-8.0 - (-11.0) = 3.0$ for $y_l$.
2. Multiply by $\beta = 0.1$ to get implicit rewards: $\hat{r}_\theta(y_w) = -0.200$ and $\hat{r}_\theta(y_l) = 0.300$.
3. Subtract to get the margin $\Delta = -0.200 - 0.300 = -0.500$.
4. Apply the sigmoid: $\sigma(-0.500) = 0.378$, so the loss is $-\ln(0.378) = 0.974$ and the gradient weight is $\sigma(0.500) = 0.622$.

At initialization ($\pi_\theta = \pi_{\text{ref}}$), both implicit rewards are zero and the loss is $\ln 2 = 0.693$. Once aligned ($\Delta = 1.000$), the loss drops to $0.313$ and the gradient weight shrinks to $0.269$.

## Try it in Python

The script below reproduces the three rows above and verifies on a tiny three-completion distribution that the partition function term $\beta \log Z(x)$ cancels out identically.

```python
import math
import numpy as np

def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))

beta = 0.1
ref_w, ref_l = -12.0, -11.0
cases = [
    ("Start", -12.0, -11.0),
    ("Misaligned", -14.0, -8.0),
    ("Aligned", -7.0, -16.0),
]

print("=== Worked example (beta = 0.1) ===")
for name, lp_w, lp_l in cases:
    r_w = beta * (lp_w - ref_w)
    r_l = beta * (lp_l - ref_l)
    margin = r_w - r_l
    loss = -math.log(sigmoid(margin))
    grad_w = sigmoid(-margin)
    print(f"{name:10s} r_w={r_w:6.3f} r_l={r_l:6.3f} margin={margin:6.3f} loss={loss:.3f} grad_w={grad_w:.3f}")

# Toy 3-completion check showing Z(x) cancels out in reward differences
pi_ref = np.array([0.2, 0.5, 0.3])
rewards = np.array([2.0, 0.5, 1.0])
beta_toy = 0.5

unnorm = pi_ref * np.exp(rewards / beta_toy)
Z = float(unnorm.sum())
pi_star = unnorm / Z

imp_0 = float(beta_toy * np.log(pi_star[0] / pi_ref[0]))
imp_1 = float(beta_toy * np.log(pi_star[1] / pi_ref[1]))
print("\n=== Partition function check ===")
print("Z(x):", round(Z, 3), "| beta * log Z(x):", round(beta_toy * math.log(Z), 3))
print("implicit r(y0):", round(imp_0, 3), "vs true:", rewards[0])
print("implicit r(y1):", round(imp_1, 3), "vs true:", rewards[1])
print("true diff:", round(rewards[0] - rewards[1], 3), "| implicit diff:", round(imp_0 - imp_1, 3))
print("abs diff:", abs((rewards[0] - rewards[1]) - (imp_0 - imp_1)))
```

## What to reproduce

To test DPO on a small setup:

1. **Precompute reference log-probs.** Run the frozen SFT model once over every $(x, y_w)$ and $(x, y_l)$ pair and store the sequence log-probabilities so $\pi_{\text{ref}}$ does not need to sit in memory during training.
2. **Train with the DPO loss.** Optimize the policy $\pi_\theta$ with a small learning rate and $\beta$ around $0.1$, logging both the margin $\Delta$ and the individual chosen and rejected log-ratios.
3. **Watch for likelihood drop.** Track whether $\log \pi_\theta(y_w \mid x)$ stays high or falls alongside $\log \pi_\theta(y_l \mid x)$, since the loss constrains only their difference.

## Where the paper stops

Standard DPO trains offline on fixed preference pairs, whereas online RLHF scores fresh policy samples. Distribution shift can hurt when preferences are noisy or far from the reference model.

Because the loss uses only the *difference* of log-ratios, both log-probabilities can drop during training as long as the rejected answer drops faster. It is also sensitive to $\beta$ and label noise.

### Where this shows up in LLMs

DPO and follow-up preference optimization losses are now standard tools for post-training open-weight language models. Many modern alignment pipelines still start with SFT and then apply DPO directly, or repeat preference collection across several rounds to close the gap with online RLHF.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What makes the intractable partition function Z(x) disappear in the DPO derivation?",
      "options": [
        "Setting beta equal to zero",
        "Subtracting the rejected reward from the chosen reward inside the Bradley-Terry model cancels Z(x) because it depends only on the prompt x",
        "Replacing softmax with a linear layer",
        "Estimating Z(x) with a separate critic network"
      ],
      "answer": 1,
      "explain": "Both r(x, y_w) and r(x, y_l) share the same additive term beta * log Z(x). Taking their difference eliminates it exactly without needing to sum over all completions."
    },
    {
      "q": "Using the worked example (beta = 0.1), what is the DPO loss when the policy starts at pi_theta = pi_ref?",
      "options": [
        "0.000",
        "0.313",
        "0.974",
        "0.693"
      ],
      "answer": 3,
      "explain": "At initialization, both log-ratios are 0, so the margin is 0. Sigmoid(0) is 0.5, giving a loss of -ln(0.5) = ln(2) = 0.693. Zero loss would require an infinite positive margin."
    },
    {
      "q": "Why does the gradient weight sigma(-margin) help stabilize DPO training?",
      "options": [
        "It pushes harder on pairs the policy currently ranks backwards and eases off once the margin is large and positive",
        "It zeroes out the gradient whenever the policy prefers the rejected answer",
        "It removes the reference model from the forward pass",
        "It guarantees chosen probabilities strictly increase at every step"
      ],
      "answer": 0,
      "explain": "When the policy mistakes y_l for the better answer, the margin is negative and sigma(-margin) approaches 1, applying a strong correction. When the ranking is already confident and right, the weight shrinks toward 0."
    },
    {
      "q": "What can happen to the individual log-probabilities of chosen and rejected answers during DPO training?",
      "options": [
        "Both must strictly increase",
        "The chosen log-probability is clamped at zero",
        "Both can decrease together as long as the rejected completion falls faster than the chosen one",
        "The rejected log-probability stays equal to the reference model"
      ],
      "answer": 2,
      "explain": "The DPO loss optimizes only the difference between the chosen and rejected implicit rewards. A policy can keep a positive margin even while pushing down likelihood on both responses."
    }
  ]
}
```
