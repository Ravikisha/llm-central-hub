---
title: "Project: build a speculative decoder simulator"
summary: "Simulate speculative decoding with a draft and target distribution, verify exact lossless rejection sampling, and measure target forward-pass savings."
---

Large language models generate text one token at a time, and each step requires a full forward pass through the model's weights. Often, most next tokens are easy to guess with a much smaller draft model. Speculative decoding lets the small model propose several tokens in a row, then uses a single parallel call of the large target model to verify them all without changing the output distribution. This project builds that verification simulator in NumPy and proves it is exact.

## What you will build

A speculative decoding simulator implementing the accept-reject algorithm from Leviathan, Kalman and Matias (*Fast Inference from Transformers via Speculative Decoding*, 2023). Given a draft distribution $q$, a target distribution $p$, and a draft length $K$, the module runs one verification step: it accepts drafted tokens with probability $\min(1, p(x)/q(x))$, resamples from the normalized residual distribution $\max(0, p - q)$ at the first rejection, or draws one bonus token from $p$ if all $K$ drafts pass.

In production LLM serving stacks, speculative decoding speeds up memory-bandwidth-bound decoding on long outputs. Because the target model verifies $K$ drafted tokens and the bonus position in one batched pass, every accepted draft skips a full target decoding step while keeping the final sampled text mathematically indistinguishable from standard sampling from the target model.

## The design

The draft model proposes $K$ sequential tokens cheaply, and one target pass checks them left to right until either a rejection triggers a residual draw or every token passes and yields a bonus token.

```mermaid
flowchart LR
    Q["draft model proposes K tokens"] --> P["single target pass scores K+1 positions"]
    P --> R{"accept x_i with min(1, p/q)"}
    R -->|"reject first i"| RES["sample residual norm(max(0, p-q))"]
    R -->|"all K accepted"| B["sample bonus token from p_(K+1)"]
    RES --> OUT["emit i accepted + 1 replacement"]
    B --> OUT2["emit K accepted + 1 bonus"]
```

Notice why the algorithm never emits fewer than one token per target call. Even if the very first draft token is rejected, the residual resample produces a valid token at position 1, guaranteeing forward progress every step.

## Step by step

1. **Compute the residual distribution.** Given target vector $p$ and draft vector $q$, compute $\max(0, p - q)$ elementwise and divide by its sum. If $p$ and $q$ are identical, the sum is zero and the residual is unused.
2. **Verify each draft token in order.** For position $i$ from $0$ to $K-1$, sample a candidate $x$ from $q_i$ and accept it with probability $\min(1, p_i(x) / q_i(x))$. If accepted, append $x$ and move to $i + 1$.
3. **Handle rejection.** On the first rejected draft token, discard the remaining drafts, sample one replacement token from the residual distribution at position $i$, append it, and stop the step.
4. **Handle full acceptance.** If all $K$ drafted tokens are accepted, sample one bonus token directly from the target distribution $p_K$ at position $K + 1$. That is why a single step can emit up to $K + 1$ tokens.
5. **Check exactness.** Analytically compute the single-step output marginal:
   $$P(X = x) = q(x)\min\!\left(1, \frac{p(x)}{q(x)}\right) + (1 - \alpha)\,\frac{\max(0, p(x) - q(x))}{\sum_y \max(0, p(y) - q(y))}$$
   Here $p(x)$ is the target probability of token $x$, $q(x)$ is the draft probability, and $\alpha = \sum_y \min(p(y), q(y))$ is the total acceptance probability. Because the denominator of the residual equals $1 - \alpha$, the two terms simplify directly to $\min(p(x), q(x)) + \max(0, p(x) - q(x)) = p(x)$.
6. **Compare throughput.** When $\alpha$ stays constant across positions, the expected number of tokens emitted per target call is:
   $$\mathbb{E}[N] = \frac{1 - \alpha^{K+1}}{1 - \alpha}$$
   Here $K$ is the number of drafted tokens per step and $\alpha$ is the per-position acceptance rate. Run 400 seeded steps and assert the empirical average lands near this formula and the first-token frequencies match $p$.

## The worked example

Consider an illustrative 3-token vocabulary `["A", "B", "C"]` at a single position, with draft distribution `q = [0.5, 0.4, 0.1]` and target distribution `p = [0.2, 0.5, 0.3]`.

| Token | Draft $q$ | Target $p$ | Accept $\min(1, p/q)$ | Accepted mass $\min(p, q)$ | Residual mass $\max(0, p-q)$ | Normalized residual |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0.5 | 0.2 | 0.4 | 0.2 | 0.0 | 0.0 |
| B | 0.4 | 0.5 | 1.0 | 0.4 | 0.1 | 0.333 |
| C | 0.1 | 0.3 | 1.0 | 0.1 | 0.2 | 0.667 |

Summing the accepted mass gives total acceptance probability $\alpha = 0.2 + 0.4 + 0.1 = 0.7$, so the rejection probability is $1 - \alpha = 0.3$. The residual vector `[0.0, 0.1, 0.2]` sums to `0.3`, normalizing to `[0.0, 0.333, 0.667]` (exactly `[0, 1/3, 2/3]`). Check the exact marginal for each token:

- Token A: `0.5 * 0.4 + 0.3 * 0.0 = 0.2` (matches $p(A)$).
- Token B: `0.4 * 1.0 + 0.3 * (1/3) = 0.4 + 0.1 = 0.5` (matches $p(B)$).
- Token C: `0.1 * 1.0 + 0.3 * (2/3) = 0.1 + 0.2 = 0.3` (matches $p(C)$).

With draft length $K = 4$ and constant $\alpha = 0.7$, the theoretical expected tokens per target call is $(1 - 0.7^5) / (1 - 0.7) = 2.773$. Simulating 400 seeded steps in the code below emits `1117` total tokens across `400` target calls (`95` steps earn a bonus token), giving an empirical rate of `2.792` tokens per call instead of `1117` naive target calls. The empirical first-token frequencies are `[0.215, 0.502, 0.282]`, closely tracking target `p = [0.2, 0.5, 0.3]`.

## The code

Run the block below to print the acceptance table, exact marginal, theoretical throughput, and 400-step simulation summary, then verify every claim and edge case with assertions.

```python
import numpy as np


def residual_dist(p, q):
    diff = np.maximum(0.0, p - q)
    total = diff.sum()
    if total == 0.0:
        return np.zeros_like(p)
    return diff / total


def exact_single_step_marginal(p, q):
    """Exact output probability of one speculative accept/reject step."""
    accept_prob = np.minimum(1.0, np.where(q > 0, p / np.where(q > 0, q, 1.0), 0.0))
    alpha = float(np.sum(np.minimum(p, q)))
    res = residual_dist(p, q)
    return q * accept_prob + (1.0 - alpha) * res, alpha, accept_prob, res


def speculative_step(target_ps, draft_ps, rng):
    """Simulate one speculative verification step over K drafted tokens.

    target_ps has shape (K + 1, V): positions 0..K-1 verify drafts, position K is bonus.
    draft_ps has shape (K, V).
    """
    k = draft_ps.shape[0]
    emitted = []
    accepted = 0
    for i in range(k):
        p = target_ps[i]
        q = draft_ps[i]
        x = int(rng.choice(len(q), p=q))
        accept_p = min(1.0, p[x] / q[x]) if q[x] > 0 else 0.0
        if rng.random() < accept_p:
            emitted.append(x)
            accepted += 1
        else:
            res = residual_dist(p, q)
            replacement = int(rng.choice(len(res), p=res))
            emitted.append(replacement)
            return emitted, accepted, False
    # All K drafts accepted: sample one bonus token from target at position K
    bonus = int(rng.choice(len(target_ps[k]), p=target_ps[k]))
    emitted.append(bonus)
    return emitted, accepted, True


vocab = ["A", "B", "C"]
# Illustrative draft (q) and target (p) next-token probabilities
q = np.array([0.5, 0.4, 0.1])
p = np.array([0.2, 0.5, 0.3])

marginal, alpha, accept_probs, res = exact_single_step_marginal(p, q)
print("accept probs min(1, p/q):", np.round(accept_probs, 3))
print("total acceptance alpha:", round(alpha, 3))
print("residual distribution:", np.round(res, 3))
print("exact single-step marginal:", np.round(marginal, 3))

# Theoretical expected tokens per target call for constant alpha and draft length K
K = 4
expected_tokens = (1.0 - alpha ** (K + 1)) / (1.0 - alpha)
print(f"theoretical tokens per call (K={K}, alpha={round(alpha, 3)}): {round(expected_tokens, 3)}")

# Simulate 400 speculative verification steps with constant p and q at each position
rng = np.random.default_rng(0)
n_steps = 400
target_ps = np.tile(p, (K + 1, 1))
draft_ps = np.tile(q, (K, 1))

total_emitted = 0
total_accepted = 0
bonus_steps = 0
first_token_counts = np.zeros(len(vocab), dtype=int)

for _ in range(n_steps):
    emitted, n_acc, got_bonus = speculative_step(target_ps, draft_ps, rng)
    total_emitted += len(emitted)
    total_accepted += n_acc
    bonus_steps += int(got_bonus)
    first_token_counts[emitted[0]] += 1

emp_tokens_per_call = total_emitted / n_steps
emp_freqs = first_token_counts / n_steps
print(f"simulated {n_steps} steps: emitted={total_emitted}, bonus_steps={bonus_steps}")
print("empirical tokens per call:", round(emp_tokens_per_call, 3))
print("naive target calls for same tokens:", total_emitted)
print("speedup factor (calls saved):", round(total_emitted / n_steps, 3))
print("empirical first-token freqs:", np.round(emp_freqs, 3))

# Tests
assert np.isclose(p.sum(), 1.0) and np.isclose(q.sum(), 1.0)
assert np.isclose(alpha, 0.7)
assert np.allclose(res, np.array([0.0, 1.0 / 3.0, 2.0 / 3.0]))
assert np.allclose(marginal, p)
assert np.isclose(expected_tokens, 2.773, atol=1e-3)
assert abs(emp_tokens_per_call - expected_tokens) < 0.25
assert np.all(np.abs(emp_freqs - p) < 0.08)

# Edge case: identical draft and target -> every draft accepted, K + 1 tokens always
same_target = np.tile(p, (K + 1, 1))
same_draft = np.tile(p, (K, 1))
emitted, n_acc, got_bonus = speculative_step(same_target, same_draft, np.random.default_rng(1))
assert len(emitted) == K + 1 and n_acc == K and got_bonus is True

# Edge case: disjoint support -> 0 drafts accepted, residual equals target p
p_dis = np.array([0.0, 0.6, 0.4])
q_dis = np.array([1.0, 0.0, 0.0])
m_dis, a_dis, _, res_dis = exact_single_step_marginal(p_dis, q_dis)
assert a_dis == 0.0 and np.allclose(res_dis, p_dis) and np.allclose(m_dis, p_dis)

print("all tests passed")
```

Note that this simulation measures saved target calls rather than wall-clock time; real speedup also depends on how cheap the draft model is compared to the target pass.

## Extend it

1. Add a draft-to-target latency ratio parameter $c$ to compute net wall-clock speedup $\frac{1 - \alpha^{K+1}}{(1 - \alpha)(Kc + 1)}$ and find the optimal draft length $K$.
2. Vary $\alpha$ by position (for example, harder tokens later in the draft) and compare simulated tokens per call against the constant-$\alpha$ formula.
3. Implement greedy speculative verification where the target only accepts a token if it equals `argmax(p)` and otherwise emits `argmax(p)`.

## Where this shows up in LLMs

Production inference servers use speculative decoding with a small draft model and a large target model to generate several tokens per expensive target forward pass while keeping the exact target distribution. Acceptance rate and draft overhead determine whether speculation actually speeds up serving.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does speculative decoding resample from norm(max(0, p - q)) on rejection instead of sampling directly from target p?",
      "options": [
        "Because p is undefined whenever a draft token is rejected",
        "To lower the draft model's memory usage",
        "Because sampling directly from p would double-count probability mass for tokens the draft already over-proposed",
        "To force the model to output the highest-probability token only"
      ],
      "answer": 2,
      "explain": "Accepted drafts already supply min(p(x), q(x)) mass for each token. The residual supplies exactly the missing mass max(0, p(x) - q(x)), keeping the total output distribution equal to p."
    },
    {
      "q": "In the worked example with q = [0.5, 0.4, 0.1] and p = [0.2, 0.5, 0.3], what is the residual probability of token A?",
      "options": [
        "0.0",
        "0.2",
        "0.333",
        "0.4"
      ],
      "answer": 0,
      "explain": "The draft proposed A with probability 0.5 while the target wants only 0.2. Because p(A) - q(A) is negative, max(0, p - q) clamps token A to zero in the residual distribution."
    },
    {
      "q": "What is the maximum number of tokens a single speculative step can emit when draft length is K?",
      "options": [
        "K - 1",
        "K",
        "2K",
        "K + 1"
      ],
      "answer": 3,
      "explain": "If all K drafted tokens pass verification, the single target pass also evaluated the logits at position K + 1, allowing one extra bonus token to be sampled for free."
    },
    {
      "q": "When the draft distribution equals the target distribution everywhere, what happens to the expected tokens per target call?",
      "options": [
        "It drops to 1",
        "It reaches K + 1 because every draft is accepted and a bonus token is always sampled",
        "It equals alpha / K",
        "It becomes zero because the residual vector sums to zero"
      ],
      "answer": 1,
      "explain": "When q equals p, min(1, p/q) is 1.0 for every token, so the residual is never called, all K drafts are accepted, and the bonus token brings the total to K + 1."
    }
  ]
}
```
