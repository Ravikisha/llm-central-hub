---
title: "Diffusion models"
summary: "A diffusion model learns to undo gradual noise, so it can start from pure static and build a clean sample step by step."
---

Generating an image means producing a whole grid of pixel values that together look like a photo. A model that picks one value at a time struggles with this, because every value must fit all the others. Diffusion models take a different route. They learn to remove a little noise at a time, starting from pure static, until a clean sample is left.

The picture below shows the first half of the story, the process that adds noise. Drag left and right to move the step $t$ from 0 to 1000. At $t = 0$ the data are two clean clusters, one orange and one blue. Drag to the right and watch the clusters spread out and merge into one blob of noise.

```p5
// @title Forward noising, one dimension
// @height 340
// @caption Drag left and right to move the step t from 0 (clean data) to 1000 (almost pure noise). The two clusters spread and merge.
function sketch(p, size) {
  var T = 1000, N = 160;
  var alphaBar = [], x0 = [], eps = [];
  var t = 0;
  function rng(seed) {                       // mulberry32: same numbers every run
    var s = seed >>> 0;
    return function () {
      s = (s + 0x6D2B79F5) >>> 0;
      var z = s;
      z = Math.imul(z ^ (z >>> 15), z | 1);
      z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
      return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(r) {                        // Box-Muller
    var u = r() + 1e-9, v = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
    var prod = 1;
    alphaBar[0] = 1;
    for (var s = 1; s <= T; s++) {
      var beta = 0.0001 + (0.02 - 0.0001) * (s - 1) / (T - 1);   // linear schedule
      prod *= (1 - beta);
      alphaBar[s] = prod;
    }
    var r = rng(7);
    for (var i = 0; i < N; i++) {
      var centre = (i % 2 === 0) ? -0.6 : 0.6;
      x0.push(centre + 0.12 * gauss(r));
      eps.push(gauss(r));
    }
  };
  p.mousePressed = function () { setT(); };
  p.mouseDragged = function () { setT(); return false; };
  function setT() {
    var f = Math.max(0, Math.min(1, p.mouseX / p.width));
    t = Math.round(f * T);
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var ab = alphaBar[t];
    var a = Math.sqrt(ab), s = Math.sqrt(1 - ab);
    var cy = p.height * 0.42, sx = p.width / 8;     // x runs from -4 to 4
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(0, cy + 40, p.width, cy + 40);
    p.noStroke();
    for (var i = 0; i < N; i++) {
      var x = a * x0[i] + s * eps[i];                // x_t = sqrt(ab) x0 + sqrt(1-ab) eps
      var px = p.width / 2 + x * sx;
      var py = cy + ((i * 37) % 11 - 5) * 4;
      if (i % 2 === 0) p.fill(36, 70, 216, 200); else p.fill(255, 79, 31, 200);
      p.circle(px, py, 6);
    }
    // slider track
    var kx = 30 + (p.width - 60) * t / T;
    p.stroke(20, 24, 31, 30); p.line(30, p.height - 40, p.width - 30, p.height - 40);
    p.noStroke(); p.fill(20, 24, 31); p.circle(kx, p.height - 40, 12);
    p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("t = " + t + "   alpha_bar_t = " + ab.toFixed(4), 30, 14);
    p.fill(110, 118, 129);
    p.text("signal weight " + a.toFixed(3) + ", noise weight " + s.toFixed(3), 30, 34);
  };
}
```

## The idea

Diffusion has two halves. The forward process is fixed and needs no learning. It takes a clean image and adds a little Gaussian noise at each of $T$ steps. How much noise each step adds is set by a variance schedule, a list of small numbers $\beta_1, \dots, \beta_T$, each between 0 and 1. The 2020 paper *Denoising Diffusion Probabilistic Models* (Ho, Jain, and Abbeel) used a schedule that rises linearly from 0.0001 to 0.02 over 1000 steps. In the sketch above, that is the schedule behind the slider.

The reverse process is learned. A neural network receives a noisy image and the step number $t$, and it tries to predict the noise that was added. Subtracting a scaled version of that prediction leaves a slightly cleaner image. Repeat this from pure noise at step $T$ down to step 0 and you have a sample.

Training is simpler than sampling. Take a real image, pick a random step, add the noise for that step, and ask the network to predict the noise. Penalise the squared difference between the true noise and the prediction. Averaged over many images and steps, that is a plain mean squared error, the same kind of loss used for regression.

### Latent diffusion

Running diffusion on every pixel of a large image is expensive. Latent diffusion first uses an autoencoder to compress the image into a smaller grid of numbers, then runs the noising and denoising on that compressed grid. A decoder turns the cleaned-up latent back into pixels at the end. The idea is the same as before, but the grid is much smaller, so each step is cheaper.

## The formula

Define $\alpha_t = 1 - \beta_t$, the fraction of signal kept at step $t$. Let $\bar\alpha_t = \prod_{s=1}^{t} \alpha_s$ be the running product, the fraction of the original signal kept after $t$ steps. The closed form for any step is

$$
x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)
$$

Here $x_0$ is the clean image, $x_t$ is the noisy image at step $t$, and $\epsilon$ is a fresh sample of standard Gaussian noise. The square root of $\bar\alpha_t$ scales the signal, and the square root of $1 - \bar\alpha_t$ scales the noise. Because of this closed form, training can jump straight to a random step $t$ without simulating every earlier step.

The training loss is

$$
L = \mathbb{E}\left[\, \left\| \epsilon - \epsilon_\theta(x_t, t) \right\|^2 \,\right]
$$

Here $\epsilon_\theta$ is the network with weights $\theta$, and the expectation averages over images, steps and noise. The network predicts the noise $\epsilon$, not the clean image.

## The worked example

Use a tiny linear schedule with $T = 4$ steps and betas 0.1, 0.2, 0.3, 0.4. The alphas are 0.9, 0.8, 0.7 and 0.6. The running products are:

| step $t$ | $\beta_t$ | $\alpha_t$ | $\bar\alpha_t$ | $\sqrt{\bar\alpha_t}$ | $\sqrt{1-\bar\alpha_t}$ |
|---|---|---|---|---|---|
| 1 | 0.1 | 0.9 | 0.9 | 0.949 | 0.316 |
| 2 | 0.2 | 0.8 | 0.72 | 0.849 | 0.529 |
| 3 | 0.3 | 0.7 | 0.504 | 0.710 | 0.704 |
| 4 | 0.4 | 0.6 | 0.3024 | 0.550 | 0.835 |

Each $\bar\alpha_t$ is the previous one times the new alpha. For step 2, $0.9 \times 0.8 = 0.72$. Note that $\bar\alpha_2$ is not 0.8, which is $\alpha_2$ alone.

Now noise a clean value $x_0 = 1.0$ at step 2 using $\epsilon = 0.5$. The signal part is $\sqrt{0.72} \times 1.0 = 0.8485$. The noise part is $\sqrt{0.28} \times 0.5 = 0.5292 \times 0.5 = 0.2646$. Adding them gives $x_2 = 0.8485 + 0.2646 = 1.1131$, which rounds to 1.113.

By step 4 the signal weight is 0.550 and the noise weight is 0.835. With only four steps the schedule destroys the signal fast, which is why real schedules use many more steps with much smaller betas.

The code below reproduces these numbers and then noises a small batch with a fixed seed.

```python
import numpy as np

# Linear schedule with T = 4 steps, as in the worked example.
betas = np.array([0.1, 0.2, 0.3, 0.4])
alphas = 1.0 - betas
alpha_bar = np.cumprod(alphas)          # alpha_bar[t-1] is alpha_bar_t

for t in range(1, 5):
    ab = alpha_bar[t - 1]
    print("t =", t, "alpha_bar =", round(ab, 4),
          "signal =", round(np.sqrt(ab), 3), "noise =", round(np.sqrt(1 - ab), 3))

# Closed-form forward noising: x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps
x0, eps, t = 1.0, 0.5, 2
ab = alpha_bar[t - 1]
x_t = np.sqrt(ab) * x0 + np.sqrt(1 - ab) * eps
print("x_2 =", round(x_t, 4))

# The same formula on a batch of values, with seeded noise.
rng = np.random.default_rng(0)
x0_batch = rng.normal(0.0, 1.0, size=5)
eps_batch = rng.normal(0.0, 1.0, size=5)
x2_batch = np.sqrt(ab) * x0_batch + np.sqrt(1 - ab) * eps_batch
print("noised batch at t = 2:", np.round(x2_batch, 3))
```

Running the script prints `t = 2 alpha_bar = 0.72`, then `x_2 = 1.1131`. Its first lines show the table values: $\bar\alpha$ 0.9, 0.72, 0.504 and 0.3024. The batch line is printed with a fixed seed, so it is the same on every run.

## Where this shows up in LLMs

Most image generators in use today are diffusion models, often latent diffusion models. Multimodal systems pair a language model with an image generator of this kind, so a text prompt steers the denoising. Research on diffusion applied to text tokens also exists, and it uses the same noise-and-predict recipe on discrete sequences.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the standard training setup, what does the network learn to predict?",
      "options": [
        "The clean image x_0",
        "The noise epsilon that was added at step t",
        "The variance schedule beta_t",
        "The number of steps T"
      ],
      "answer": 1,
      "explain": "The network predicts the added noise, and the loss is the squared error between that prediction and the true epsilon. Predicting x_0 is a valid alternative, but it is not the setup described here."
    },
    {
      "q": "With betas 0.1, 0.2, 0.3, 0.4, what is alpha_bar at step 3?",
      "options": [
        "0.504",
        "0.7",
        "0.72",
        "0.3024"
      ],
      "answer": 0,
      "explain": "alpha_bar_3 is 0.9 times 0.8 times 0.7, which is 0.504. The tempting wrong answer 0.7 is alpha_3 alone, and 0.3024 is alpha_bar_4."
    },
    {
      "q": "Why can training use the closed form x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) epsilon?",
      "options": [
        "It removes the need for a neural network",
        "It makes every step use the same noise scale",
        "It fixes the number of steps at four",
        "It jumps directly to a random step t without simulating the earlier steps"
      ],
      "answer": 3,
      "explain": "The product alpha_bar_t summarises all earlier steps, so one formula gives x_t directly. The network is still needed for the reverse process, and the noise scale changes with t."
    },
    {
      "q": "In the p5 sketch, what happens to the two clusters as the slider moves toward t = 1000?",
      "options": [
        "They move further apart",
        "They stay where they are",
        "They spread out and merge into one noisy blob",
        "They sharpen into two narrow peaks"
      ],
      "answer": 2,
      "explain": "As alpha_bar_t falls toward zero, the signal weight shrinks and the noise weight grows, so the clusters blur into one spread-out cloud. Sharpening would mean the noise is going down, which is the opposite of forward noising."
    }
  ]
}
```
