---
title: "Direct preference optimisation"
summary: "DPO trains a language model straight from preference pairs. It turns the reward into a log-ratio against a reference model, which removes the separate reward model and the RL loop."
---

Preference data says which of two answers a person likes better. The usual route to using it is two-step: train a reward model on the pairs, then run reinforcement learning against that reward model. That route needs a second network, a sampling loop, and careful tuning. Direct preference optimisation (DPO), from Rafailov et al. (2023), asks whether the language model itself can learn from the pairs with one ordinary loss.

## The picture

The diagram compares the two routes. The top path needs a reward model and a reinforcement learning loop. The bottom path needs only the policy and a frozen reference.

```mermaid
flowchart TB
    PAIRS["preference pairs (x, y_w, y_l)"] --> RM["reward model, RLHF route"]
    RM --> RL["RL loop with sampling"]
    RL --> A["policy"]
    PAIRS --> DPO["DPO loss on log-ratios"]
    REF["frozen reference model"] --> DPO
    DPO --> B["policy, one supervised-style loss"]
```

The reference model is the frozen copy from the supervised fine-tuning stage. Both paths use it to keep the policy near the start.

## Preference pairs and the Bradley-Terry model

A preference pair has three parts: a prompt $x$, a chosen response $y_w$ (the "winner"), and a rejected response $y_l$ (the "loser"). People produce these by comparing two answers.

The Bradley-Terry model, from Bradley and Terry (1952), describes how pairwise choices arise from scores. Each option has a latent score, and the chance that one beats the other is a sigmoid of the score difference. With reward $r(x, y)$ for each response, the probability that the chosen response wins is

$$
P(y_w \succ y_l \mid x) = \sigma\big( r(x, y_w) - r(x, y_l) \big), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}
$$

Here $\sigma$ is the sigmoid, which maps any real difference to a number between 0 and 1. Training a reward model means choosing its scores so that this probability is high for the pairs people actually labelled.

## The reward a policy implies

DPO's key step is an algebra trick. The RLHF objective has a closed-form optimal policy for any reward, and that policy can be inverted to express the reward in terms of the policy. Up to a constant that cancels in comparisons, the implied reward is

$$
\hat r(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}
$$

Here $\pi_\theta$ is the policy being trained, $\pi_{\text{ref}}$ is the frozen reference, and $\beta$ is a positive coefficient that controls how strongly the policy is pulled toward the reference. The log-ratio is the policy's log-probability of the response minus the reference's log-probability. A response the policy has made more likely than the reference gets a positive implied reward.

## The DPO loss

Put the implied reward into the Bradley-Terry likelihood and take the negative log. The result is

$$
\mathcal{L}_{\text{DPO}} = -\log \sigma\Big( \beta \big[ \log \tfrac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \tfrac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \big] \Big)
$$

Read the bracket from the inside out. Each log-ratio measures how much the policy has moved a response relative to the reference. The bracket is the difference between the winner's movement and the loser's movement. The loss is small when the policy has moved the winner up more than the loser, and large when it has moved the loser up instead. The reference model appears only as a fixed number, so no reward model and no sampling loop are needed. The training step is ordinary gradient descent on this loss.

## The worked example

The numbers below are illustrative, made up to show the arithmetic. They are not measurements from any model. Use $\beta = 0.1$ and two pairs. Each row gives the policy and reference log-probabilities of the chosen response $y_w$ and the rejected response $y_l$.

| Pair | $\log \pi_\theta(y_w)$ | $\log \pi_{\text{ref}}(y_w)$ | $\log \pi_\theta(y_l)$ | $\log \pi_{\text{ref}}(y_l)$ |
|---|---|---|---|---|
| 1 | $-12.0$ | $-13.0$ | $-14.0$ | $-13.5$ |
| 2 | $-20.0$ | $-19.0$ | $-18.0$ | $-18.5$ |

Pair 1. The winner's log-ratio is $-12.0 - (-13.0) = 1.0$. The loser's is $-14.0 - (-13.5) = -0.5$. The bracket is $1.0 - (-0.5) = 1.5$, and multiplied by $\beta$ it gives $0.15$. The sigmoid of $0.15$ is about $0.537$, and the loss is $-\ln(0.537) \approx 0.621$. The policy already prefers the winner, so the loss is below the value $\ln 2 \approx 0.693$ that a model with no preference would get.

Pair 2. The winner's log-ratio is $-20.0 - (-19.0) = -1.0$. The loser's is $-18.0 - (-18.5) = 0.5$. The bracket is $-1.0 - 0.5 = -1.5$, and multiplied by $\beta$ it gives $-0.15$. The sigmoid is about $0.463$, and the loss is $-\ln(0.463) \approx 0.771$. Here the policy has moved the loser up and the winner down, so the loss is above $\ln 2$ and the gradient will push hard on this pair.

The average over the two pairs is $(0.621 + 0.771) / 2 \approx 0.696$.

## Measure it

```python
import numpy as np

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

beta = 0.1

# Illustrative log-probabilities (made up, not measured)
pairs = [
    {"w_pol": -12.0, "w_ref": -13.0, "l_pol": -14.0, "l_ref": -13.5},
    {"w_pol": -20.0, "w_ref": -19.0, "l_pol": -18.0, "l_ref": -18.5},
]

losses = []
for i, p in enumerate(pairs, start=1):
    log_ratio_w = p["w_pol"] - p["w_ref"]
    log_ratio_l = p["l_pol"] - p["l_ref"]
    margin = beta * (log_ratio_w - log_ratio_l)
    loss = -np.log(sigmoid(margin))
    losses.append(loss)
    print(f"pair {i}: margin {margin:.3f}, loss {loss:.3f}")

print(f"mean DPO loss: {np.mean(losses):.3f}")

# Implied rewards for the chosen response of pair 1
print(f"implied reward, chosen, pair 1: {beta * (pairs[0]['w_pol'] - pairs[0]['w_ref']):.3f}")
```

Change one log-probability and rerun. You will see the loss fall when the winner's log-ratio rises, and rise when the loser's log-ratio rises. That is the whole gradient signal in miniature.

## Trade-offs

DPO is simpler to run than RLHF with PPO. It needs one reference forward pass per pair and no sampling during training, so it is cheaper and more stable to set up. The costs are real. It learns only from the preference data it sees, so it cannot explore answers that the data does not cover. It can also drift toward giving very short or very long answers when the pairs have a length bias. And $\beta$ still matters: too small and the policy wanders from the reference, too large and it barely moves.

## Where this shows up in LLMs

Many open chat models after 2023 were tuned with DPO or a close variant, because it removes the reward model from the loop. The same pattern appears in the lesson on instruction tuning: a reference model anchors the policy, and preferences decide which way it moves. The difference is that DPO folds the reward into the policy's own log-probabilities, so the policy is the reward model.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, pair 2 has a bracket of -1.5 and beta 0.1. What is its DPO loss to three decimals?",
      "options": ["0.771", "0.463", "0.693", "1.500"],
      "answer": 0,
      "explain": "The margin is minus 0.15, the sigmoid is about 0.463, and minus its log is about 0.771. The value 0.463 is the sigmoid itself, not the loss."
    },
    {
      "q": "Why does DPO not need a separate reward model?",
      "options": [
        "It sets the reward to a constant",
        "It expresses the implied reward as beta times a log-ratio of the policy against the reference",
        "It trains the reward model and the policy in one forward pass without preferences",
        "It uses the loser's log-probability alone"
      ],
      "answer": 1,
      "explain": "The implied reward is a function of the policy and the frozen reference, so it can be plugged into the preference likelihood directly. The other options either drop the preferences or misstate the loss."
    },
    {
      "q": "A policy raises the loser's log-probability relative to the reference. What happens to the DPO loss, all else equal?",
      "options": ["It falls", "It stays the same", "It rises", "It becomes zero"],
      "answer": 2,
      "explain": "A rising loser log-ratio lowers the bracket, so the sigmoid falls and the negative log rises. That is the signal that pushes the policy back toward the winner."
    },
    {
      "q": "Which statement about DPO's trade-offs is correct?",
      "options": [
        "It explores new answers during training, which RLHF cannot do",
        "It needs no reference model because the policy is compared to itself",
        "It learns only from the preference data it is given, so it cannot explore beyond that data",
        "Beta has no effect on the result"
      ],
      "answer": 2,
      "explain": "DPO trains on fixed pairs, so it does not sample new answers the way RL does. It still needs a reference model, and beta controls how far the policy moves from it."
    }
  ]
}
```
