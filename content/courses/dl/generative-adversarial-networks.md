---
title: "Generative adversarial networks"
summary: "Two networks play a minimax game: a generator creates candidates while a discriminator spots fakes, pushing the fake distribution toward the real one."
---

Training a model to generate realistic data is hard because many outputs can look right for the same prompt. A simple squared-error loss averages those options together and produces blurry results. Generative adversarial networks (GANs) replace a fixed pixel-by-pixel loss with a second network that learns to tell real examples apart from fake ones.

Drag left and right in the sketch below to move the generator's curve toward the real data curve. Watch the teal line, which shows the best possible discriminator probability. When the two curves overlap, the discriminator can only guess at 0.5 everywhere.

```p5
// @title Two distributions and the optimal discriminator
// @height 330
// @caption Drag left and right to shift the generator mean toward the real curve.
function sketch(p, size) {
  var muG = -1.6;
  var muR = 0.8;
  var sig = 0.85;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    muG = p.constrain(p.map(p.mouseX, 48, p.width - 24, -2.5, 2.5), -2.5, 2.5);
  };
  function gauss(x, mu, s) {
    var z = (x - mu) / s;
    return Math.exp(-0.5 * z * z) / (s * Math.sqrt(2 * Math.PI));
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 48, R = p.width - 24, T = 46, B = p.height - 46;
    var xMin = -4, xMax = 4, yMax = 0.55;
    function X(x) { return L + ((x - xMin) / (xMax - xMin)) * (R - L); }
    function Y(y) { return B - (y / yMax) * (B - T); }
    function Yd(d) { return B - d * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(L, Yd(0.5), R, Yd(0.5));
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    var steps = 120;
    var dx = (xMax - xMin) / steps;
    var jsd = 0;

    p.noFill();
    p.strokeWeight(2.5);
    p.stroke(36, 70, 216);
    p.beginShape();
    for (var i = 0; i <= steps; i++) {
      var x = xMin + i * dx;
      var pr = gauss(x, muR, sig);
      var pg = gauss(x, muG, sig);
      var m = 0.5 * (pr + pg);
      if (i < steps && m > 1e-12) {
        if (pr > 1e-12) { jsd += 0.5 * pr * Math.log(pr / m) * dx; }
        if (pg > 1e-12) { jsd += 0.5 * pg * Math.log(pg / m) * dx; }
      }
      p.vertex(X(x), Y(pr));
    }
    p.endShape();

    p.stroke(255, 79, 31);
    p.beginShape();
    for (i = 0; i <= steps; i++) {
      x = xMin + i * dx;
      p.vertex(X(x), Y(gauss(x, muG, sig)));
    }
    p.endShape();

    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    p.beginShape();
    for (i = 0; i <= steps; i++) {
      x = xMin + i * dx;
      var a = gauss(x, muR, sig);
      var b = gauss(x, muG, sig);
      var dStar = a / (a + b + 1e-12);
      p.vertex(X(x), Yd(dStar));
    }
    p.endShape();

    p.noStroke();
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(36, 70, 216);
    p.text("Real density (mean 0.80)", L + 8, 12);
    p.fill(255, 79, 31);
    p.text("Generator (mean " + muG.toFixed(2) + ")", L + 185, 12);
    p.fill(14, 140, 122);
    p.text("Optimal discriminator D*", L + 365, 12);

    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text("0.5", L - 8, Yd(0.5));
    p.text("1.0", L - 8, Yd(1.0));
    p.text("0.0", L - 8, B);
    p.textAlign(p.CENTER, p.TOP);
    p.text("Data value x  |  JSD = " + jsd.toFixed(3) + "  |  V(D*, G) = " + (-Math.log(4) + 2 * jsd).toFixed(3), (L + R) / 2, B + 14);
  };
}
```

## The idea

A GAN pairs two neural networks introduced by Goodfellow, Pouget-Abadie, Mirza, Xu, Warde-Farley, Ozair, Courville, and Bengio in "Generative Adversarial Nets" (2014). The **generator** $G$ takes random noise $z$ from a simple prior distribution and maps it to a fake sample $G(z)$. The **discriminator** $D$ takes a sample $x$ (either real or generated) and outputs a probability $D(x) \in (0, 1)$ that $x$ came from the real data.

Training alternates between two goals. First, $D$ learns to assign high probability to real data and low probability to fakes. Next, $G$ updates its weights to make $D$ assign a high probability to its fakes. Each side improves against a moving opponent.

In practice, this alternating optimisation is fragile. Two common failure modes show up quickly:

- **Mode collapse.** The generator discovers a few outputs that fool the current discriminator and produces only those, ignoring the rest of the real distribution.
- **Vanishing gradients.** If the discriminator becomes too strong too early, it assigns probabilities near zero to every fake sample, leaving the generator with almost no learning signal.

## The formula

The two networks play a minimax game with value function $V(D, G)$:

$$
\min_G \max_D \; V(D, G) = \mathbb{E}_{x \sim p_{\text{data}}}[\ln D(x)] + \mathbb{E}_{z \sim p_z}[\ln(1 - D(G(z)))]
$$

Here $p_{\text{data}}$ is the real data distribution, $p_z$ is the noise prior, $G(z)$ follows an induced distribution $p_g$, and $\mathbb{E}$ denotes expectation. The discriminator maximises $V$, while the generator minimises it.

For any fixed generator $G$, the optimal discriminator has a closed form:

$$
D^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)}
$$

Substituting $D^*$ back into $V$ turns the generator's objective into a distance between distributions:

$$
V(D^*, G) = -\ln 4 + 2\,\operatorname{JSD}(p_{\text{data}} \| p_g)
$$

Here $\operatorname{JSD}(p \| q) = \frac{1}{2}\operatorname{KL}(p \| m) + \frac{1}{2}\operatorname{KL}(q \| m)$ is the Jensen-Shannon divergence with mixture $m = \frac{1}{2}(p + q)$, measured in nats using natural logarithms. Because $\operatorname{JSD} \ge 0$, the global minimum occurs when $p_g = p_{\text{data}}$, where $D^*(x) = 0.5$ and $V(D^*, G) = -\ln 4 \approx -1.3863$.

## The worked example

Consider an illustrative discrete dataset with three bins and real probabilities $p_{\text{data}} = [0.1, 0.7, 0.2]$. Compare three candidate generators:

| Generator | Fake probabilities $p_g$ | Optimal $D^*$ | $V(D^*, G)$ | $\operatorname{JSD}$ |
|---|---|---|---|---|
| Early ($G_1$) | $[0.50, 0.20, 0.30]$ | $[0.167, 0.778, 0.400]$ | $-1.0836$ | $0.1514$ |
| Closer ($G_2$) | $[0.15, 0.65, 0.20]$ | $[0.400, 0.519, 0.500]$ | $-1.3803$ | $0.0030$ |
| Exact ($G_3$) | $[0.10, 0.70, 0.20]$ | $[0.500, 0.500, 0.500]$ | $-1.3863$ | $0.0000$ |

For bin 1 of the early generator $G_1$, the real probability is $0.1$ and the fake probability is $0.5$, so $D^* = 0.1 / (0.1 + 0.5) = 0.167$. The discriminator easily spots fakes in bin 1 and real samples in bin 2 ($D^* = 0.7 / 0.9 = 0.778$). Checking the divergence identity for $G_1$ gives $-\ln 4 + 2 \times 0.1514 = -1.0836$, matching $V(D^*, G_1)$ directly.

Now suppose the discriminator is very confident on a fake sample and outputs $D(G(z)) = 0.01$. Under the original generator loss $\ln(1 - D(G(z)))$, the loss is $-0.0101$ and its derivative magnitude with respect to $D$ is $1 / (1 - 0.01) = 1.01$. Under the standard non-saturating alternative, where the generator instead minimises $-\ln D(G(z))$, the loss is $4.6052$ and the derivative magnitude is $1 / 0.01 = 100.0$. That stronger slope keeps learning moving early in training.

## Code

This script reproduces every number in the tables and gradient check.

```python
import numpy as np

p_data = np.array([0.1, 0.7, 0.2])
generators = {
    "early (G1)": np.array([0.50, 0.20, 0.30]),
    "closer (G2)": np.array([0.15, 0.65, 0.20]),
    "exact (G3)": np.array([0.10, 0.70, 0.20]),
}

for name, p_g in generators.items():
    d_star = p_data / (p_data + p_g)
    m = 0.5 * (p_data + p_g)
    jsd = 0.5 * (np.sum(p_data * np.log(p_data / m)) + np.sum(p_g * np.log(p_g / m)))
    v_opt = np.sum(p_data * np.log(d_star) + p_g * np.log(1.0 - d_star))
    print(name, "D*:", np.round(d_star, 3), "V:", round(float(v_opt), 4),
          "JSD:", round(float(jsd), 4), "check:", round(float(-np.log(4.0) + 2.0 * jsd), 4))

d_fake = 0.01
print("D=0.01 saturating loss:", round(float(np.log(1.0 - d_fake)), 4),
      "|dL/dD|:", round(float(1.0 / (1.0 - d_fake)), 3))
print("D=0.01 non-saturating loss:", round(float(-np.log(d_fake)), 4),
      "|dL/dD|:", round(float(1.0 / d_fake), 3))
```

## Where this shows up in LLMs

Pure GANs are rarely used to train text generators directly because discrete token sampling breaks gradient flow from the discriminator back to the generator. Even so, the two-network pattern persists across modern AI. Vision and audio codecs paired with multimodal LLMs sometimes add adversarial losses to sharpen reconstructions, and alignment workflows train a separate critic or reward model to score generated outputs against human preferences instead of relying on token-level likelihood alone.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "When the generator distribution matches the real data distribution everywhere, what does the optimal discriminator output?",
      "options": [
        "1.0 for every sample",
        "0.0 for every sample",
        "0.5 for every sample",
        "A value equal to the sample's log probability"
      ],
      "answer": 2,
      "explain": "Because D*(x) = p_data(x) / (p_data(x) + p_g(x)), matching distributions give p / (2p) = 0.5 everywhere. Outputs of 1.0 or 0.0 mean the discriminator can perfectly separate real from fake."
    },
    {
      "q": "In the worked example, why is the optimal discriminator output 0.778 on bin 2 for the early generator G1?",
      "options": [
        "Bin 2 has real probability 0.7 and fake probability 0.2, so 0.7 / (0.7 + 0.2) = 0.778",
        "The generator always assigns 0.778 to the largest bin",
        "It equals the Jensen-Shannon divergence of bin 2",
        "It equals 1 minus the learning rate"
      ],
      "answer": 0,
      "explain": "Plugging p_data = 0.7 and p_g = 0.2 into D* gives 0.7 / 0.9 = 0.778. Because real samples outnumber fake samples in bin 2, the optimal discriminator leans toward calling bin 2 real."
    },
    {
      "q": "Why do practitioners often replace minimising log(1 - D(G(z))) with minimising -log D(G(z)) for the generator?",
      "options": [
        "It removes the need to train a discriminator",
        "It gives a much larger gradient when the discriminator confidently rejects fakes",
        "It prevents the real data distribution from changing",
        "It turns the game into a single convex problem"
      ],
      "answer": 1,
      "explain": "At D(G(z)) = 0.01, the derivative magnitude jumps from 1.01 to 100.0. The discriminator is still trained, and the overall game remains non-convex."
    },
    {
      "q": "What describes mode collapse during GAN training?",
      "options": [
        "The discriminator stops updating because its loss hits zero",
        "The learning rate increases until weights become NaN",
        "The generator samples too much noise and outputs pure static",
        "The generator produces only a narrow subset of realistic outputs and ignores other modes"
      ],
      "answer": 3,
      "explain": "Mode collapse happens when the generator locks onto a few outputs that fool the current discriminator instead of covering the full real distribution."
    }
  ]
}
```
