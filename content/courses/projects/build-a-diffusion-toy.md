---
title: "Project: build a diffusion toy"
summary: "Build a 1-D forward noising schedule and closed-form reverse denoiser on a two-mode toy distribution, and verify the marginal formula numerically."
---

Diffusion models generate images, audio, and other continuous data by learning to undo noise one small step at a time. Training looks mysterious until you strip away the neural network and watch the math work in one dimension. When the clean data sits at just two points, Bayes' rule gives the exact optimal denoiser in a single line.

In this project you implement the forward noising process, check the closed-form shortcut numerically against step-by-step noising, and run a reverse sampling loop that turns pure Gaussian noise back into a clean two-mode distribution.

## What you will build

A 1-D diffusion toy in numpy with four functions: `forward_stepwise` applies Gaussian noise one step at a time, `forward_closed_form` jumps directly from clean data $x_0$ to step $t$, `exact_denoiser` returns the Bayes-optimal clean estimate $\hat{x}_0(x_t)$ and implied noise $\hat{\epsilon}(x_t, t)$ for a symmetric two-point distribution $\{-m, +m\}$, and `sample_ddpm` runs the reverse loop from pure standard normal noise.

The same forward schedule and reverse mean formula underpin modern diffusion image and video models, as well as discrete-diffusion text experiments that compete with autoregressive LLMs. Real systems replace `exact_denoiser` with a learned neural network (often a transformer or U-Net) because the true data distribution has no closed form.

## The design

The forward process marches right, shrinking signal by $\sqrt{\alpha_t}$ and adding variance $\beta_t$ at each step. The reverse process marches left, using the denoiser to estimate the clean point and stepping toward the posterior mean.

```mermaid
flowchart LR
    X0["clean data x_0 (-2 or +2)"] --> F["forward noising (t = 1..T)"]
    F --> XT["noisy x_t ~ sqrt(a_bar)*x_0 + sqrt(1-a_bar)*eps"]
    XT --> T["near N(0, 1) at t = T"]
    T --> D["exact Bayes denoiser x0_hat(x_t)"]
    D --> R["DDPM reverse step to x_{t-1}"]
    R -->|repeat down to t = 0| S["generated sample (-2 or +2)"]
```

A useful algebraic property makes diffusion training fast: a sum of independent Gaussians is still Gaussian. That collapses $t$ sequential noising steps into one draw from a single normal distribution, controlled solely by the cumulative product $\bar{\alpha}_t$.

## Step by step

1. **Define the variance schedule.** Pick small positive step variances $\beta_1, \dots, \beta_T \in (0, 1)$. Set $\alpha_t = 1 - \beta_t$ and the cumulative product $\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s$.
2. **Apply forward noise.** A single step updates the value as:
   $$x_t = \sqrt{1 - \beta_t}\, x_{t-1} + \sqrt{\beta_t}\, \epsilon_t, \qquad \epsilon_t \sim \mathcal{N}(0, 1)$$
   Chaining $t$ steps yields the closed-form marginal:
   $$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon, \qquad \epsilon \sim \mathcal{N}(0, 1)$$
   Here $\sqrt{\bar{\alpha}_t}$ shrinks the original value toward zero and $\sqrt{1 - \bar{\alpha}_t}$ is the noise standard deviation.
3. **Write the exact posterior.** For an equal mixture $x_0 \in \{-m, +m\}$, Bayes' rule gives the probability that $x_t$ came from $+m$:
   $$p(x_0 = +m \mid x_t) = \sigma\!\left(\frac{2 m x_t \sqrt{\bar{\alpha}_t}}{1 - \bar{\alpha}_t}\right)$$
   Here $\sigma(z) = 1 / (1 + e^{-z})$ is the sigmoid function. Notice that the quadratic terms $x_t^2$ and $m^2 \bar{\alpha}_t$ cancel out of the ratio.
4. **Compute the optimal denoiser.** The minimum-mean-square estimate of $x_0$ given $x_t$ is the posterior mean:
   $$\hat{x}_0(x_t) = m \tanh\!\left(\frac{m x_t \sqrt{\bar{\alpha}_t}}{1 - \bar{\alpha}_t}\right)$$
   From $\hat{x}_0$, recover the implied noise prediction $\hat{\epsilon} = (x_t - \sqrt{\bar{\alpha}_t}\,\hat{x}_0) / \sqrt{1 - \bar{\alpha}_t}$.
5. **Take reverse steps.** Starting from $x_T \sim \mathcal{N}(0, 1)$, update down to $x_0$ with the DDPM posterior mean and variance:
   $$\tilde{\mu}_t = \frac{\sqrt{\bar{\alpha}_{t-1}}\,\beta_t}{1 - \bar{\alpha}_t}\,\hat{x}_0(x_t) + \frac{\sqrt{\alpha_t}\,(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t}\,x_t, \qquad \tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}\,\beta_t$$
   At the final step ($t = 1$), $\bar{\alpha}_0 = 1$, so $\tilde{\beta}_1 = 0$ and the loop outputs $\hat{x}_0(x_1)$ directly.
6. **Verify numerically.** Draw thousands of samples from both the iterative loop and the closed-form formula and check that their empirical means and variances match the theory.

## The worked example

Take a two-step schedule chosen so every square root is exact (illustrative numbers): $\beta_1 = 0.36$ and $\beta_2 = 0.4375$. Data comes from $x_0 \in \{-2, +2\}$ with equal probability ($m = 2$).

| Step $t$ | $\beta_t$ | $\alpha_t$ | $\bar{\alpha}_t$ | $\sqrt{\bar{\alpha}_t}$ | $1 - \bar{\alpha}_t$ | $\sqrt{1 - \bar{\alpha}_t}$ |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.36 | 0.64 | 0.64 | 0.8 | 0.36 | 0.6 |
| 2 | 0.4375 | 0.5625 | 0.36 | 0.6 | 0.64 | 0.8 |

Start from $x_0 = 2.0$. By step $t = 2$, the closed-form conditional distribution has mean $0.6 \times 2.0 = 1.2$, standard deviation $0.8$, and variance $0.64$. With a single noise draw $\epsilon = 0.5$:

$$x_2 = 0.6 \times 2.0 + 0.8 \times 0.5 = 1.2 + 0.4 = 1.6$$

Now plug $x_2 = 1.6$ into the exact denoiser with $\bar{\alpha}_2 = 0.36$ and $m = 2$:

- Argument $u = \frac{2 \times 1.6 \times 0.6}{0.64} = \frac{1.92}{0.64} = 3.0$.
- Posterior $p(x_0 = +2 \mid x_2 = 1.6) = \sigma(6.0) = \frac{1}{1 + e^{-6}} \approx 0.998$.
- Clean estimate $\hat{x}_0 = 2 \tanh(3.0) \approx 1.990$.
- Implied noise $\hat{\epsilon} = \frac{1.6 - 0.6 \times 1.9901}{0.8} \approx 0.507$.

Because $1.6$ sits well on the positive side, the denoiser assigns probability 0.998 to $+2$ and recovers the true noise draw ($0.5$) within $0.007$. By contrast, at the exact midpoint $x_2 = 0.0$, we get $u = 0.0$, $p = 0.5$, $\hat{x}_0 = 0.0$, and $\hat{\epsilon} = 0.0$: the average of the two equally likely modes.

## The code

Run the block below. It checks the two-step worked example, verifies the forward marginal formula numerically on both the two-step schedule and a 30-step linear schedule, generates 4,000 samples with the reverse DDPM loop, and runs all assertions.

```python
import numpy as np

def make_schedule(betas):
    betas = np.asarray(betas, dtype=float)
    alphas = 1.0 - betas
    alpha_bars = np.cumprod(alphas)
    return betas, alphas, alpha_bars

def forward_stepwise(x0, betas, rng):
    x = np.array(x0, dtype=float, copy=True)
    for b in betas:
        x = np.sqrt(1.0 - b) * x + np.sqrt(b) * rng.standard_normal(x.shape)
    return x

def forward_closed_form(x0, alpha_bar, eps):
    return np.sqrt(alpha_bar) * x0 + np.sqrt(1.0 - alpha_bar) * eps

def exact_denoiser(x_t, alpha_bar, m=2.0):
    u = m * x_t * np.sqrt(alpha_bar) / (1.0 - alpha_bar)
    p_pos = 1.0 / (1.0 + np.exp(-np.clip(2.0 * u, -50.0, 50.0)))
    x0_hat = m * np.tanh(u)
    eps_hat = (x_t - np.sqrt(alpha_bar) * x0_hat) / np.sqrt(1.0 - alpha_bar)
    return p_pos, x0_hat, eps_hat

def sample_ddpm(n, betas, m, rng):
    betas, alphas, alpha_bars = make_schedule(betas)
    x = rng.standard_normal(n)
    for t in range(len(betas) - 1, -1, -1):
        ab = alpha_bars[t]
        ab_prev = alpha_bars[t - 1] if t > 0 else 1.0
        b = betas[t]
        a = alphas[t]

        _, x0_hat, _ = exact_denoiser(x, ab, m=m)
        coef_x0 = np.sqrt(ab_prev) * b / (1.0 - ab)
        coef_xt = np.sqrt(a) * (1.0 - ab_prev) / (1.0 - ab)
        mu = coef_x0 * x0_hat + coef_xt * x

        if t > 0:
            var = (1.0 - ab_prev) / (1.0 - ab) * b
            x = mu + np.sqrt(var) * rng.standard_normal(n)
        else:
            x = mu
    return x

# 1. Two-step worked example
betas_ex, alphas_ex, ab_ex = make_schedule([0.36, 0.4375])
x2_ex = float(forward_closed_form(2.0, ab_ex[1], 0.5))
p_pos_ex, x0_hat_ex, eps_hat_ex = exact_denoiser(x2_ex, ab_ex[1], m=2.0)
p_mid, x0_mid, eps_mid = exact_denoiser(0.0, ab_ex[1], m=2.0)
print("alpha_bars:", ab_ex.round(4))
print("x2:", round(x2_ex, 3))
print("denoiser at 1.6 -> p:", round(float(p_pos_ex), 3), "x0_hat:", round(float(x0_hat_ex), 3), "eps_hat:", round(float(eps_hat_ex), 3))
print("denoiser at 0.0 -> p:", round(float(p_mid), 3), "x0_hat:", round(float(x0_mid), 3), "eps_hat:", round(float(eps_mid), 3))

# 2. Numerical check of the forward formula (20,000 samples)
rng = np.random.default_rng(0)
n_check = 20000
x0_batch = np.full(n_check, 2.0)
x_iter_2 = forward_stepwise(x0_batch, betas_ex, rng)
print("2-step mean:", round(float(x_iter_2.mean()), 3), "theory: 1.2")
print("2-step var: ", round(float(x_iter_2.var()), 3), "theory: 0.64")

betas_30 = np.linspace(0.01, 0.3, 30)
_, _, ab_30 = make_schedule(betas_30)
ab_T = ab_30[-1]
x_iter_30 = forward_stepwise(x0_batch, betas_30, rng)
x_closed_30 = forward_closed_form(x0_batch, ab_T, rng.standard_normal(n_check))
print("30-step theory mean:", round(float(2.0 * np.sqrt(ab_T)), 3), "var:", round(float(1.0 - ab_T), 3))
print("30-step iter   mean:", round(float(x_iter_30.mean()), 3), "var:", round(float(x_iter_30.var()), 3))
print("30-step closed mean:", round(float(x_closed_30.mean()), 3), "var:", round(float(x_closed_30.var()), 3))

# 3. Reverse sampling from pure Gaussian noise
samples = sample_ddpm(4000, betas_30, m=2.0, rng=rng)
near_modes = float(np.mean(np.minimum(np.abs(samples - 2.0), np.abs(samples + 2.0)) < 0.3))
pos_frac = float(np.mean(samples > 0.0))
print("reverse mean:", round(float(samples.mean()), 3), "pos frac:", round(pos_frac, 3), "near modes:", round(near_modes, 3))

# Tests
assert np.allclose(ab_ex, [0.64, 0.36])
assert abs(x2_ex - 1.6) < 1e-12
assert round(float(p_pos_ex), 3) == 0.998
assert round(float(x0_hat_ex), 3) == 1.99
assert round(float(eps_hat_ex), 3) == 0.507
assert p_mid == 0.5 and x0_mid == 0.0 and eps_mid == 0.0

assert abs(x_iter_2.mean() - 1.2) < 0.04
assert abs(x_iter_2.var() - 0.64) < 0.04
assert abs(x_iter_30.mean() - 2.0 * np.sqrt(ab_T)) < 0.05
assert abs(x_iter_30.var() - (1.0 - ab_T)) < 0.05
assert abs(x_iter_30.mean() - x_closed_30.mean()) < 0.06
assert abs(x_iter_30.var() - x_closed_30.var()) < 0.06

assert abs(samples.mean()) < 0.15
assert 0.35 < pos_frac < 0.65
assert near_modes > 0.9
print("all tests passed")
```

Notice how the final variance at step 30 nearly reaches 1.0 while the signal mean shrinks close to zero, so pure standard normal noise is a valid starting point for the reverse loop.

## Extend it

1. Replace the two point masses with an asymmetric mixture where $+2$ has probability 0.7 and $-2$ has probability 0.3, and update the log-odds inside `exact_denoiser` to verify the sampler reproduces the 70/30 split.
2. Add a deterministic DDIM sampler that sets step noise to zero and compare how many reverse steps it needs against DDPM to match the two modes.
3. Replace the closed-form denoiser with a tiny two-layer numpy MLP trained on random $(x_t, t, \epsilon)$ triples to see how closely a learned score matches the Bayes-optimal curve.

## Where this shows up in LLMs

Diffusion models follow this same forward-noising and iterative-denoising loop to generate images, audio, and video paired with language models in multimodal systems. Discrete diffusion variants also apply iterative unmasking directly to text tokens as an alternative to autoregressive decoding.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the two-step worked example with beta_1 = 0.36 and beta_2 = 0.4375, what is the cumulative product alpha_bar_2?",
      "options": [
        "0.2025",
        "0.36",
        "0.5625",
        "0.64"
      ],
      "answer": 1,
      "explain": "alpha_1 = 1 - 0.36 = 0.64 and alpha_2 = 1 - 0.4375 = 0.5625, so alpha_bar_2 = 0.64 * 0.5625 = 0.36. Taking alpha_1 alone gives 0.64."
    },
    {
      "q": "Why does the closed-form forward formula make diffusion training practical?",
      "options": [
        "It lets you sample x_t at any step t directly from x_0 without looping through steps 1 to t - 1",
        "It removes the need for Gaussian noise",
        "It guarantees the reverse denoiser is always linear",
        "It makes every beta_t equal to zero"
      ],
      "answer": 0,
      "explain": "Because a sum of independent Gaussians stays Gaussian, you can jump straight to any random step t in one line during training instead of simulating the whole Markov chain."
    },
    {
      "q": "What does the exact denoiser output when x_t = 0.0 on the symmetric distribution {-2, +2}?",
      "options": [
        "+2.0, breaking ties upward",
        "-2.0, breaking ties downward",
        "0.0, the equal-weight average of both modes",
        "1.0, half of the positive mode"
      ],
      "answer": 2,
      "explain": "At x_t = 0.0 both modes are equally likely, so p(+2 | 0) = 0.5 and the posterior mean is 0.5 * 2 + 0.5 * (-2) = 0.0."
    },
    {
      "q": "Why is the reverse sampling noise variance set to zero at the final step t = 1?",
      "options": [
        "To keep the forward process invertible",
        "Because alpha_bar_0 equals 1, so the final step outputs the clean estimate x0_hat directly",
        "Because random number generators cannot run at t = 1",
        "To force all generated samples to be positive"
      ],
      "answer": 1,
      "explain": "In the posterior variance formula (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t) * beta_t, plugging in alpha_bar_0 = 1 makes the numerator zero so no extra noise is injected on the last step."
    }
  ]
}
```
