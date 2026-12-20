---
title: "Training models to follow instructions (InstructGPT)"
summary: "Ouyang and colleagues tuned a language model with demonstrations, a reward learned from human rankings, and reinforcement learning held close to its starting point."
---

*Ouyang et al. (2022), "Training language models to follow instructions with human feedback."*

## The problem

A large pretrained language model has read a great deal of text, but it was not built to answer requests. Given "Summarise this article in two sentences", it may continue with another instruction, or with an essay nobody asked for. Its training objective, predicting the next token of web text, does not say "be helpful". The paper asks how to close that gap between what the model learned to do and what a user wants.

## The contribution

The paper gives a practical recipe that uses human feedback. Labellers wrote demonstrations of good answers. They also ranked several answers to the same prompt. A reward model learned to score answers from those rankings, and reinforcement learning then tuned the model against that score. The headline result is qualitative. Labellers preferred outputs from a tuned model that was far smaller than the base model they were compared against. The lesson is that helpfulness can come from a modest amount of targeted human data, not only from more scale.

## The method

Drag across the canvas and watch how the loss changes as the chosen answer pulls ahead of the rejected one.

```p5
// @title Preference loss as the score gap changes
// @height 340
// @caption Drag across the canvas to change the score gap between the chosen and rejected answers, and watch the loss fall.
function sketch(p, size) {
  var gap = 1.0;
  var L = 60, R = 30, T = 30, B = 50;
  function lossOf(d) { return Math.log(1 + Math.exp(-d)); }
  function xOf(d) { return L + (d + 3) / 6 * (p.width - L - R); }
  function yOf(v) { return p.height - B - v / 3.5 * (p.height - T - B); }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      gap = (p.mouseX - L) / (p.width - L - R) * 6 - 3;
      gap = Math.max(-3, Math.min(3, gap));
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(L, yOf(0), p.width - R, yOf(0));
    p.line(L, T, L, p.height - B);
    p.noFill(); p.stroke(36, 70, 216); p.strokeWeight(2);
    p.beginShape();
    for (var d = -3; d <= 3; d += 0.05) p.vertex(xOf(d), yOf(lossOf(d)));
    p.endShape();
    var lv = lossOf(gap);
    p.stroke(255, 79, 31); p.strokeWeight(2);
    p.line(xOf(gap), T, xOf(gap), p.height - B);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(xOf(gap), yOf(lv), 12);
    p.fill(20, 24, 31); p.textSize(13);
    p.text("score gap (chosen minus rejected): " + gap.toFixed(2), L, T - 10);
    p.text("loss: " + lv.toFixed(3), p.width - R - 110, yOf(lv) - 12);
    p.fill(110, 118, 129);
    p.text("score gap", p.width / 2 - 30, p.height - 14);
  };
}
```

The method has three stages, and each one starts from the output of the stage before it. The first is supervised fine-tuning (SFT). It runs ordinary next-token training on prompts paired with demonstrations written by labellers, with the loss counted only on the demonstration tokens. This teaches the model the shape of a helpful reply.

The second stage trains a reward model $r_\phi(x, y)$. It takes a prompt $x$ and a response $y$, and returns one number. Labellers rank several responses to each prompt, and every ranking yields pairs. Write $y_c$ for the preferred response and $y_r$ for the less preferred one. The pairwise loss is

$$
\mathcal{L}_{\text{RM}}(\phi) = -\,\mathbb{E}_{(x, y_c, y_r)}\big[\log \sigma\big(r_\phi(x, y_c) - r_\phi(x, y_r)\big)\big]
$$

Here $\sigma$ is the sigmoid, which maps any score gap to a value between 0 and 1. The expectation means an average over pairs taken from the data. The loss is small when the preferred answer scores well above the other one.

The third stage optimises a policy $\pi_\theta$, which starts as the SFT model. The policy writes answers, the reward model scores them, and the policy is updated with proximal policy optimisation (PPO), a reinforcement learning method that makes small, clipped updates. A KL penalty keeps the policy near the frozen SFT model $\pi_{\text{SFT}}$:

$$
\mathrm{objective}(\theta) = \mathbb{E}_{x,\; y \sim \pi_\theta}\Big[\, r_\phi(x, y) - \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{SFT}}(y \mid x)} \,\Big]
$$

Here $\beta$ sets how strongly drift from the SFT model is punished, and the log-ratio is measured on each sampled answer. Without the penalty, the policy can find answers that score well with the reward model but read badly. The penalty is a leash, not a guarantee.

## The worked example

Labellers ranked three responses, A, B and C, for the prompt "Explain photosynthesis in one sentence." The ranking is A over B over C. The reward scores below are illustrative, not from the paper: $r_A = 1.5$, $r_B = 0.4$ and $r_C = -0.3$.

Each ranking gives three pairs. For each pair, take the gap, pass it through the sigmoid, and take the negative log.

| Pair (preferred over rejected) | Gap | Sigmoid of gap | Loss |
|---|---|---|---|
| A over B | 1.5 - 0.4 = 1.1 | 0.750 | 0.287 |
| A over C | 1.5 - (-0.3) = 1.8 | 0.858 | 0.153 |
| B over C | 0.4 - (-0.3) = 0.7 | 0.668 | 0.403 |

The pair with the smallest gap, B over C, has the largest loss. The reward model is least sure of that order, so it is pushed hardest there. The mean loss over the three pairs is about 0.281.

For the policy step, take $\beta = 0.1$. Suppose one sampled answer has reward 1.2, and the policy gives it $\log \pi_\theta = -2.0$ while the SFT model gives it $\log \pi_{\text{SFT}} = -2.5$. The log-ratio is $-2.0 - (-2.5) = 0.5$. The penalty is $0.1 \times 0.5 = 0.05$, so the penalised reward is $1.2 - 0.05 = 1.15$. The policy keeps most of its reward and pays a small cost for moving away from the SFT model.

## Try it in Python

```python
import itertools
import numpy as np

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

# Illustrative reward scores for one ranking, most preferred first
rewards = {"A": 1.5, "B": 0.4, "C": -0.3}
ranking = ["A", "B", "C"]

losses = []
for better, worse in itertools.combinations(ranking, 2):
    gap = rewards[better] - rewards[worse]
    loss = -np.log(sigmoid(gap))
    losses.append(loss)
    print(f"{better} over {worse}: gap {gap:.2f}, sigmoid {sigmoid(gap):.3f}, loss {loss:.3f}")
print(f"mean pairwise loss: {np.mean(losses):.3f}")

# KL-penalised reward for one sampled answer
beta = 0.1
reward_sample = 1.2
log_pi_policy, log_pi_sft = -2.0, -2.5
log_ratio = log_pi_policy - log_pi_sft
penalised = reward_sample - beta * log_ratio
print(f"log ratio: {log_ratio:.3f}")
print(f"penalised reward: {penalised:.3f}")
```

## What to reproduce

A realistic small version of this paper needs four pieces, and each can be checked on its own.

1. Collect preferences. Write about 100 prompts. For each, generate three or four answers from a small open model, and rank them yourself. Keep a held-out set of pairs.
2. Fine-tune with SFT. Take a small open base model and train it on a few hundred of your best written answers. Compare its replies with the untuned model on the same prompts.
3. Train a reward model. Put a scalar head on a pretrained model and train it with the pairwise loss above. Check that it ranks held-out pairs better than chance. If it does not, fix this before moving on, because everything after depends on it.
4. Optimise with a KL penalty. Use an RL library or a simpler stand-in such as best-of-n sampling. Run it with several values of $\beta$, log the reward and the KL estimate at each step, and judge the outputs blind, side by side with the SFT model.

## Where the paper stops

The labellers and prompts were a narrow group, so the preferences reflect their judgement, not everyone's. The reward model is a proxy, and an optimiser can exploit a proxy. The KL penalty limits this but does not remove it. The paper also reports that tuning can cost some performance on standard NLP benchmarks, and it tried mixing pretraining updates back into the RL stage to reduce that cost. The tuned model still makes factual mistakes, and it can follow harmful instructions.

What came after built on the same idea. Direct preference optimisation (DPO) drops the separate reward model and the RL loop, and trains the policy directly on preference pairs. Other methods use AI feedback in place of some human labels. Most chat models you use today go through a pipeline of this kind, or a close variant.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, what is the pairwise loss for A over C, where the gap is 1.8?",
      "options": ["0.287", "0.403", "0.153", "0.843"],
      "answer": 2,
      "explain": "The sigmoid of 1.8 is about 0.858, and its negative log is about 0.153. The value 0.843 is the sum of all three losses, not one pair."
    },
    {
      "q": "Why is the B over C pair the one with the largest loss in the worked example?",
      "options": [
        "Its reward for B is negative",
        "Its score gap is the smallest, so the reward model is least sure of that order",
        "Its sigmoid equals one",
        "Its response is the longest of the three"
      ],
      "answer": 1,
      "explain": "B scores 0.4 and C scores -0.3, a gap of only 0.7, so the sigmoid is about 0.668 and the loss is about 0.403. Reward B is positive, not negative, and the lengths of the responses play no part in the calculation."
    },
    {
      "q": "What is the role of the KL penalty in the third stage?",
      "options": [
        "It replaces the reward model with a fixed rule",
        "It makes labellers rank answers faster",
        "It removes the need for demonstrations",
        "It keeps the policy near the SFT model, so it cannot drift far just to exploit the reward"
      ],
      "answer": 3,
      "explain": "The penalty is subtracted from the reward and grows as the policy moves away from the frozen SFT model. It does not replace the reward model, and it does not remove the earlier demonstration stage."
    },
    {
      "q": "The paper's headline is that labellers preferred a much smaller tuned model over a larger base model. What does this suggest?",
      "options": [
        "Scale alone is the only route to helpful answers",
        "Human preference data can matter more than raw size for helpfulness, at least for these labellers and prompts",
        "Smaller models never need a reward model",
        "The base model was never trained on text"
      ],
      "answer": 1,
      "explain": "The claim is qualitative and tied to the paper's labellers and prompts, so it is not a universal law. The other options either claim that scale is everything or contradict how the base model was built."
    }
  ]
}
```
