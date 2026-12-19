---
title: "Speculative decoding"
summary: "A small draft model guesses several tokens, and the large model checks them in one pass. A careful accept-or-resample rule keeps the output exactly the large model's distribution."
---

A large model produces one token per forward pass, and each pass reads all of its weights from memory. That is slow when the model is big and the hardware is idle between reads. Speculative decoding gets several tokens out of one large-model pass. A small, cheap **draft model** guesses ahead, and the large **target model** checks the guesses all at once.

The picture below shows one round. The draft proposes, the target verifies, and a single rule decides which tokens are kept.

```mermaid
flowchart TB
    D["Draft model proposes x1 to xk, sampled from q"] --> T["Target model scores all k positions in one pass, giving p"]
    T --> C{"For each i: accept xi with probability min(1, p over q)?"}
    C -->|yes, check the next token| N["Keep token i and move to position i + 1"]
    N --> C
    C -->|no| R["Resample from the residual max(0, p - q), normalised, then stop"]
    C -->|all k accepted| B["Sample one bonus token from p"]
```

## The idea

Let $p$ be the target model's probability for the next token and $q$ the draft model's probability for the same token. Here $q$ is the distribution the draft used to propose the token. If the draft proposes a token that the target also likes, keep it. If the target dislikes it, reject it and draw a replacement from the part of the target's distribution the draft missed.

Doing this for $k$ proposed tokens in a row gives two things. The target pass costs about the same as one normal step, because it scores all $k$ positions in parallel. And the number of tokens emitted per pass is between 1 and $k + 1$, depending on how many guesses survive.

## The accept and reject rule

For each proposed token $x$, accept it with probability

$$\alpha_x = \min\!\left(1,\ \frac{p(x)}{q(x)}\right)$$

Here $p(x)$ is the target's probability for $x$ and $q(x)$ is the draft's probability for $x$. If the target gives the token at least as much probability as the draft did, it is always accepted. If the target gives less, it is accepted only part of the time.

When a token is rejected, the output is drawn from the residual distribution

$$r(x) = \frac{\max\bigl(0,\ p(x) - q(x)\bigr)}{\sum_y \max\bigl(0,\ p(y) - q(y)\bigr)}$$

The residual keeps only the tokens where the target has more mass than the draft, and rescales them to sum to one. The reason this works is that the accepted tokens and the resampled tokens together have exactly the distribution $p$. The draft can be poor, and the output is still the target's distribution. A poor draft only lowers the speed.

If all $k$ tokens are accepted, the target has already computed the distribution for one more position, so one extra token is sampled from $p$ for free.

## The worked example

Suppose the draft proposes three tokens after the prompt: "the", "cat", "sat". The numbers below are made up for illustration. They are the probabilities at each position, given the tokens before it.

| Position | Token | Draft $q$ | Target $p$ | Accept chance $\min(1, p/q)$ |
|---|---|---|---|---|
| 1 | "the" | 0.50 | 0.40 | 0.40 / 0.50 = 0.8 |
| 2 | "cat" | 0.40 | 0.60 | 1 (target likes it more) |
| 3 | "sat" | 0.30 | 0.15 | 0.15 / 0.30 = 0.5 |

If all three are accepted, the chance is $0.8 \times 1 \times 0.5 = 0.40$. Suppose the random draws accept positions 1 and 2, then reject position 3. The rejection happens with probability $1 - 0.5 = 0.5$. At position 3 the target's full distribution over "sat", "ran" and "slept" is $p = (0.15,\ 0.35,\ 0.50)$ and the draft's is $q = (0.30,\ 0.25,\ 0.45)$. The positive part of $p - q$ is $(0,\ 0.10,\ 0.05)$, which sums to $0.15$. Normalising gives $0.667$ for "ran" and $0.333$ for "slept". The step emits three tokens, "the", "cat" and a resampled third, from one large-model pass.

## Expected tokens per step

If the chance of accepting each token is the same value $\alpha$ at every position, then the expected number of tokens emitted per step, counting the final token from the target, is

$$E[\text{tokens}] = \frac{1 - \alpha^{k+1}}{1 - \alpha}$$

Here $\alpha$ is the per-token acceptance rate, $k$ is the number of drafted tokens, and $\alpha^{k+1}$ is the chance that every token and the bonus token survive. For $\alpha = 0.7$ and $k = 3$, the formula gives $(1 - 0.7^4) / 0.3 = 2.533$ tokens per large-model pass, against 1 without speculation. The code below checks this by simulation on a three-word vocabulary where the acceptance rate is exactly 0.7.

## Code

This block runs the arithmetic from the example and simulates 10,000 speculative steps with the real accept and resample rule.

```python
import numpy as np

vocab = ["sat", "ran", "slept"]
p3 = np.array([0.15, 0.35, 0.50])
q3 = np.array([0.30, 0.25, 0.45])
resid = np.maximum(0.0, p3 - q3)
resid = resid / resid.sum()
print("residual at position 3:", [round(float(x), 3) for x in resid])
print("accept chance at position 3:", round(min(1.0, 0.15 / 0.30), 3))
print("all three accepted:", round(0.8 * 1.0 * 0.5, 3))

p = np.array([0.5, 0.3, 0.2])    # target distribution over 3 tokens
q = np.array([0.2, 0.5, 0.3])    # draft distribution over the same tokens
alpha = np.minimum(p, q).sum()
print("per-token acceptance alpha:", round(float(alpha), 3))

def speculative_step(rng, k):
    drafts = rng.choice(3, size=k, p=q)
    emitted = []
    for x in drafts:
        if rng.random() < min(1.0, p[x] / q[x]):
            emitted.append(x)
        else:
            r = np.maximum(0.0, p - q)
            emitted.append(rng.choice(3, p=r / r.sum()))
            return emitted
    emitted.append(rng.choice(3, p=p))   # bonus token from the target
    return emitted

rng = np.random.default_rng(0)
k, trials = 3, 10000
total = 0
first = np.zeros(3)
for _ in range(trials):
    toks = speculative_step(rng, k)
    total += len(toks)
    first[toks[0]] += 1
print("simulated tokens per step:", round(total / trials, 3))
print("closed form:", round((1 - alpha ** (k + 1)) / (1 - alpha), 3))
print("first-token frequencies:", [round(float(f), 3) for f in first / trials])
print("target distribution:", [float(x) for x in p])
```

Expected output: residual at position 3 is 0.0, 0.667, 0.333; accept chance 0.5; all three accepted 0.4; alpha 0.7; simulated tokens per step 2.522 against the closed form 2.533. The gap of 0.011 is sampling noise from 10,000 random trials, and the simulation is not an exact proof. The first-token frequencies are 0.508, 0.29 and 0.201, close to the target distribution $(0.5,\ 0.3,\ 0.2)$. The output follows the target even though the draft proposed most of the tokens, which is the point of the rule.

## Where this shows up in LLMs

Speculative decoding is used in production serving, usually with a small model from the same family as the target or with extra prediction heads attached to the target itself. The gain depends on how often the draft agrees with the target. Predictable text such as code and boilerplate tends to be accepted more often than open-ended creative writing, so the speed-up varies by workload. Systems also tune $k$, because a longer draft costs more when most of it is rejected.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does the output keep the target model's distribution even though a cheap draft model proposes the tokens?",
      "options": [
        "The draft model is always correct",
        "Accepted tokens are rescaled to match the draft",
        "Tokens are accepted or resampled so that the final distribution equals the target's",
        "The target model re-reads the whole prompt and rewrites the answer"
      ],
      "answer": 2,
      "explain": "The accept rule and the residual resampling together make the emitted token follow p exactly. The draft only changes how fast this happens, not what comes out."
    },
    {
      "q": "In the worked example, what is the chance that the third token is accepted, and what does the step emit if it is rejected?",
      "options": [
        "0.8, then the draft's own token",
        "1.0, because the target likes sat more than the draft does",
        "0.15, then a token from the draft",
        "0.5, then a token resampled from the normalised residual, which gives 0.667 for ran and 0.333 for slept"
      ],
      "answer": 3,
      "explain": "The chance is min(1, 0.15 over 0.30), which is 0.5. Rejection triggers resampling from the residual, not from the draft. The tempting 0.15 is the target's probability, not the acceptance chance."
    },
    {
      "q": "With a constant acceptance rate of 0.7 and k equal to 3, what does the formula predict for tokens per step?",
      "options": [
        "2.1",
        "2.533",
        "3.0",
        "4.0"
      ],
      "answer": 1,
      "explain": "The formula is (1 minus 0.7 to the power of 4) divided by 0.3, which is 2.533. The tempting 2.1 is 3 times 0.7, which ignores the chance that later tokens survive only if earlier ones do."
    },
    {
      "q": "Why does speculative decoding help more on predictable text than on open-ended writing?",
      "options": [
        "The draft agrees with the target more often, so more proposed tokens are accepted per pass",
        "Predictable text needs no target model at all",
        "The rule accepts every token when the text is predictable",
        "Predictable text is shorter, so fewer passes are needed"
      ],
      "answer": 0,
      "explain": "A higher per-token acceptance rate alpha raises the expected tokens per pass. The target is still needed for verification, and the rule does not accept everything, so the answer is about agreement between the two models."
    }
  ]
}
```
