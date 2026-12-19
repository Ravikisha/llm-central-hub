---
title: "Instruction tuning and RLHF"
summary: "A base model continues text. Instruction tuning teaches it to follow requests, and RLHF uses human preferences to push its answers toward the ones people prefer."
---

A pretrained model is very good at continuing text, but it does not know that a question should be answered. Ask it "What is photosynthesis?" and it may continue with more questions. Post-training turns that text continuer into an assistant. It uses three stages: learn from examples of good replies, learn a scoring function from human preferences, and then adjust the model to earn high scores while staying close to where it started.

## The picture

The pipeline below runs from a base model to a deployed assistant. Each stage starts from the output of the stage before it.

```mermaid
flowchart LR
    BASE["base model (pretrained)"] --> SFT["supervised fine-tuning on demonstrations"]
    SFT --> RM["reward model trained on preference pairs"]
    SFT --> POL["policy starts as the SFT model"]
    RM --> RL["policy optimisation with a KL penalty"]
    POL --> RL
    RL --> OUT["assistant"]
```

The SFT model is copied twice. One copy becomes the frozen reference, and the other becomes the policy that gets updated. The reward model scores the policy's answers during the last stage, and the KL penalty keeps the policy from drifting too far from the reference.

## Stage one: supervised fine-tuning

Supervised fine-tuning (SFT) is ordinary next-token training on a smaller dataset. Each example is a prompt and a response written by a person or a strong model. The loss is the same cross-entropy from the previous lesson, but it is computed only on the response tokens. The model learns the style and shape of a helpful reply. It does not yet learn which of several replies is best.

## Stage two: a reward model from preferences

Humans find it easier to compare two answers than to write a perfect one. So the next step collects pairs. For one prompt, a person marks the answer they prefer, the chosen response $y_c$, and the one they like less, the rejected response $y_r$. A reward model $r_\phi(x, y)$ gives each prompt-response pair a single number. It is trained so that the chosen answer scores higher.

The standard choice models the probability that the chosen answer wins as a sigmoid of the score difference:

$$
\mathcal{L}_{\text{RM}} = -\log \sigma\big(r_\phi(x, y_c) - r_\phi(x, y_r)\big), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}
$$

Here $\sigma$ is the sigmoid function, which turns any difference into a probability between 0 and 1. The loss is small when the chosen answer scores well above the rejected one, and large when the order is reversed.

## Stage three: optimise the policy with a KL penalty

The policy $\pi_\theta$ generates answers. The reward model scores them, and the policy is updated to raise that score. Left alone, it finds ways to exploit the reward model, such as long answers that flatter the scorer, and it drifts away from fluent language. A KL penalty measures how far the policy has moved from the frozen reference $\pi_{\text{ref}}$ and subtracts that distance from the reward:

$$
\max_\theta \; \mathbb{E}\big[ r_\phi(x, y) \big] - \beta\, \mathrm{KL}\big( \pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x) \big)
$$

Here $\beta$ is a coefficient that sets how strongly drift is punished. A larger $\beta$ keeps the policy closer to the reference. For a single sampled answer, the KL term is estimated by the log-probability difference, $\log \pi_\theta(y \mid x) - \log \pi_{\text{ref}}(y \mid x)$.

## The worked example

Take one preference pair. The prompt is "Explain photosynthesis in one sentence." The chosen answer is "Plants turn light, water and carbon dioxide into sugar and oxygen." The rejected answer is "Photosynthesis is a thing plants do."

Suppose the reward model scores them $r_c = 1.2$ and $r_r = 0.2$.

Step 1. The score difference is $r_c - r_r = 1.2 - 0.2 = 1.0$.

Step 2. The sigmoid is $\sigma(1.0) = 1 / (1 + e^{-1}) = 1 / 1.36788 \approx 0.73106$.

Step 3. The loss is $-\ln(0.73106) \approx 0.313$. The model agrees with the human, so the loss is small.

Now reverse the scores, so the reward model prefers the rejected answer: $r_c = 0.2$ and $r_r = 1.2$. The difference is $-1.0$, the sigmoid is $\sigma(-1.0) \approx 0.26894$, and the loss is $-\ln(0.26894) \approx 1.313$. The loss is about four times larger, which pushes the reward model to fix its ranking.

For the policy step, take a KL coefficient $\beta = 0.1$. Suppose the policy assigns the chosen answer $\log \pi_\theta = -2.0$, and the reference assigns it $\log \pi_{\text{ref}} = -2.5$. The log-ratio is $-2.0 - (-2.5) = 0.5$. With the reward $r = 1.2$, the penalised score is $1.2 - 0.1 \times 0.5 = 1.15$. The policy is rewarded for the high score and charged a small amount for moving away from the reference.

## Measure it

```python
import numpy as np

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

r_chosen, r_rejected = 1.2, 0.2
loss = -np.log(sigmoid(r_chosen - r_rejected))
print(f"preference loss, correct order: {loss:.3f}")

loss_reversed = -np.log(sigmoid(r_rejected - r_chosen))
print(f"preference loss, reversed:      {loss_reversed:.3f}")

beta = 0.1
log_pi_policy, log_pi_ref = -2.0, -2.5
kl_estimate = log_pi_policy - log_pi_ref
penalised = r_chosen - beta * kl_estimate
print(f"KL estimate: {kl_estimate:.3f}")
print(f"penalised reward: {penalised:.3f}")
```

## Where this shows up in LLMs

Most chat models go through some version of this pipeline. The preference data can come from human raters, from a model judging against written principles, or from a mix. Newer methods such as direct preference optimisation fold the reward model into the policy update, which saves a stage, but they keep the same idea: prefer the chosen answer and stay near the reference.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, the reward model scores the chosen answer 1.2 and the rejected one 0.2. What is the preference loss to three decimals?",
      "options": ["0.313", "1.313", "0.731", "0.200"],
      "answer": 0,
      "explain": "The difference is 1.0, the sigmoid of 1.0 is about 0.731, and minus its natural log is about 0.313. The value 1.313 comes from reversing the scores, which is the wrong order."
    },
    {
      "q": "What is the job of the KL penalty during policy optimisation?",
      "options": [
        "To make the reward model more accurate",
        "To keep the policy close to the reference so it does not drift or exploit the reward",
        "To replace the softmax over tokens",
        "To remove the need for human preferences"
      ],
      "answer": 1,
      "explain": "The penalty measures how far the policy has moved from the frozen reference, and subtracting it discourages reward hacking. It does not train the reward model or remove preferences."
    },
    {
      "q": "Why is supervised fine-tuning not enough on its own to rank answers?",
      "options": [
        "It has no loss function",
        "It learns the style of good replies, but not which of several replies a person prefers",
        "It only works on images",
        "It removes the transformer"
      ],
      "answer": 1,
      "explain": "SFT imitates demonstrations, so it learns good reply shape. Ranking between candidate answers needs the preference data and the reward model."
    },
    {
      "q": "In the worked example, the KL estimate is 0.5 and beta is 0.1. What is the penalised reward when the raw reward is 1.2?",
      "options": ["1.15", "1.25", "0.70", "1.20"],
      "answer": 0,
      "explain": "The penalty is beta times the KL estimate, which is 0.05, so 1.2 minus 0.05 gives 1.15. The answer 1.20 forgets the penalty, and 1.25 adds it instead of subtracting."
    }
  ]
}
```
