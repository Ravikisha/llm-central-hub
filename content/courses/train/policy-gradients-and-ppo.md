---
title: "Policy gradients and PPO"
summary: "A policy is a probability distribution over actions. Policy gradients raise the probability of good actions, and PPO clips each update so one step cannot move the policy too far."
---

Supervised training tells a model the right answer for each input. Many useful problems have no such label. A chatbot never gets told the exact best reply, only that one reply scored higher than another. Policy gradient methods learn from that kind of signal. They sample an action, observe a reward, and nudge the probabilities so that rewarded actions become more likely.

## The picture

The loop below runs once per batch of samples. The policy generates actions, a reward and an advantage are computed, and the clipped update changes the policy a little.

```mermaid
flowchart LR
    POL["policy pi_theta"] --> SAMP["sample actions"]
    SAMP --> REW["reward R"]
    REW --> ADV["advantage A = R - baseline"]
    ADV --> RAT["ratio r = pi_new / pi_old"]
    RAT --> CLIP["clipped objective"]
    CLIP --> UPD["gradient step on theta"]
    UPD --> POL
```

Keep this loop in mind as you read the formulas. Each formula is one box in the diagram.

## The policy is a distribution

A policy $\pi_\theta(a)$ gives a probability to every action $a$ in a set of choices. Here $\theta$ is the set of parameters, such as the weights of a network. A common way to build the distribution is a softmax over scores, called logits, $z_a = \theta_a$. The softmax turns logits into probabilities that are positive and sum to one. An LLM does the same thing over its vocabulary at every token position.

## The REINFORCE gradient

Williams (1992) showed how to estimate how the expected reward changes when $\theta$ changes, without differentiating the reward itself. The reward can be a black box, such as a score from a reward model. The estimate is

$$
\nabla_\theta J(\theta) \approx \big( R - b \big) \, \nabla_\theta \log \pi_\theta(a)
$$

Here $a$ is the action that was sampled, $R$ is the reward it received, $b$ is a baseline, and $\nabla_\theta \log \pi_\theta(a)$ is the direction in parameter space that makes $a$ more likely. The term $R - b$ is the advantage $A$. A positive advantage pushes the probability of $a$ up. A negative one pushes it down.

The baseline $b$ is often the average reward over the batch. Subtracting it does not change the expected gradient, because the expected value of $\nabla \log \pi$ is zero. It does shrink the variance of the estimate, so training is less noisy.

## The importance ratio and the clipped objective

REINFORCE uses each batch once and then throws it away, which is wasteful. PPO, from Schulman et al. (2017), reuses a batch for several small updates. To do that safely, it measures how far the new policy has moved from the policy that collected the data:

$$
r(\theta) = \frac{\pi_\theta(a)}{\pi_{\theta_{\text{old}}}(a)}
$$

Here $\pi_{\theta_{\text{old}}}$ is the policy before the update, and $r$ is the ratio. A ratio of 1 means no change. The PPO objective clips the ratio to the range $[1 - \varepsilon, 1 + \varepsilon]$, where $\varepsilon$ is a small number such as 0.2:

$$
L^{\text{CLIP}}(\theta) = \mathbb{E}\Big[ \min\big( r(\theta)\, A,\; \operatorname{clip}(r(\theta), 1 - \varepsilon, 1 + \varepsilon)\, A \big) \Big]
$$

The minimum is the key. When the advantage is positive, the objective stops rewarding the ratio once it passes $1 + \varepsilon$. When the advantage is negative, it stops rewarding a ratio that falls below $1 - \varepsilon$. In both cases the sample stops pushing the policy further, so one batch cannot pull the policy far from where it was.

## The worked example

Take a policy over three actions. Its logits are $\theta = (1.0, 0.0, -1.0)$. The softmax gives

$$
\pi_k = \frac{e^{\theta_k}}{\sum_j e^{\theta_j}}, \qquad \pi \approx (0.665, 0.245, 0.090)
$$

Here $\pi_k$ is the probability of action $k$, and the denominator adds $e^{1} + e^{0} + e^{-1} \approx 4.086$ over all three logits.

Action 0 is sampled and earns reward $R = 2$. Use a baseline $b = 1$, so the advantage is $A = 1$.

For a softmax policy, the gradient of $\log \pi(a)$ with respect to the logits is the one-hot vector for $a$ minus the probability vector. For $a = 0$ that is $(1, 0, 0) - (0.665, 0.245, 0.090) = (0.335, -0.245, -0.090)$. Multiply by the advantage $A = 1$, and the gradient is $(0.335, -0.245, -0.090)$. The logit of the sampled action rises, and the other two fall.

One gradient step with learning rate 0.1 gives new logits $(1.0335, -0.0245, -1.009)$. The probability of action 0 rises from 0.665 to about 0.677.

Now the PPO clip. Suppose the ratio is $r = 1.5$, because the new policy already makes this action 50% more likely, and the advantage is $A = 2$, which is positive. With $\varepsilon = 0.2$, the clipped ratio is $\operatorname{clip}(1.5, 0.8, 1.2) = 1.2$. The two candidates are $r A = 3.0$ and $1.2 \times 2 = 2.4$. The minimum is $2.4$. The objective is flat at this sample, so its gradient is zero and the update stops pushing action 0 further.

## Measure it

```python
import numpy as np

def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()

theta = np.array([1.0, 0.0, -1.0])
pi = softmax(theta)
print("pi:", pi.round(3))

action, reward, baseline = 0, 2.0, 1.0
advantage = reward - baseline

# Analytic REINFORCE gradient for a softmax policy
grad_analytic = advantage * (np.eye(3)[action] - pi)
print("analytic gradient:", grad_analytic.round(3))

# Finite-difference check: nudge each logit and measure the change
def objective(th):
    return advantage * np.log(softmax(th)[action])

eps = 1e-6
grad_numeric = np.array([
    (objective(theta + eps * np.eye(3)[i]) - objective(theta - eps * np.eye(3)[i])) / (2 * eps)
    for i in range(3)
])
print("numeric gradient:", grad_numeric.round(3))
print("max difference:", float(np.abs(grad_numeric - grad_analytic).max()) < 1e-6)

# One update, then the new probability of action 0
new_theta = theta + 0.1 * grad_analytic
print("new pi:", softmax(new_theta).round(3))

# PPO clipped term for ratio 1.5 and positive advantage 2.0
r, A, clip_eps = 1.5, 2.0, 0.2
clipped_r = np.clip(r, 1 - clip_eps, 1 + clip_eps)
print("unclipped:", r * A, "clipped:", round(clipped_r * A, 3),
      "objective:", round(min(r * A, clipped_r * A), 3))
```

The finite-difference check is worth doing on your own code. If the analytic gradient and the numeric one disagree, the bug is in the gradient, not in the optimiser.

## Where this shows up in LLMs

In RLHF, the action is a token and the policy is the language model. The reward usually comes from a reward model trained on preference pairs. PPO is the optimiser in the classic RLHF pipeline. Each sampled response gets a per-token KL penalty against a frozen reference model, so the reward becomes roughly $r_\phi(x, y) - \beta \log\frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$. Here $\beta$ sets how strongly the policy is held near the reference. The penalty keeps the model fluent and stops it from exploiting quirks of the reward model.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, the sampled action has reward 2 and baseline 1. What is the sign of the change to that action's logit?",
      "options": ["Negative, because the probability is below one", "Zero, because the baseline cancels the reward", "Positive, because the advantage is positive", "Depends on the learning rate only"],
      "answer": 2,
      "explain": "The advantage is 2 minus 1, which is 1. A positive advantage pushes the logit of the sampled action up. The learning rate scales the size of the step, not its direction."
    },
    {
      "q": "Why does PPO clip the ratio pi_new / pi_old?",
      "options": ["To make the reward larger", "To stop one batch from moving the policy too far from the one that collected it", "To remove the need for an advantage", "To make the softmax sum to two"],
      "answer": 1,
      "explain": "The clip removes the incentive to push a ratio past one plus or minus epsilon. The reward is not changed, and the advantage is still needed."
    },
    {
      "q": "A ratio of 1.5 and a positive advantage of 2.0 are used with epsilon 0.2. What is the value of the clipped objective?",
      "options": ["3.0", "1.2", "1.5", "2.4"],
      "answer": 3,
      "explain": "The unclipped term is 3.0 and the clipped term is 1.2 times 2, which is 2.4. The minimum of the two is 2.4. The value 3.0 is the unclipped term, which the clip is there to stop."
    },
    {
      "q": "Why does the REINFORCE estimate subtract a baseline?",
      "options": ["It makes the reward model more accurate", "It changes the expected gradient in a useful direction", "It lowers the variance of the estimate without changing its expected value", "It replaces the logits with probabilities"],
      "answer": 2,
      "explain": "The expected value of the score function is zero, so the baseline leaves the expected gradient alone. It reduces the noise from sample to sample. It does not change the reward model."
    }
  ]
}
```
