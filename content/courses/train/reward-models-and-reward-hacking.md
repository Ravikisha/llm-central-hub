---
title: "Reward models and reward hacking"
summary: "A reward model learns a score from pairwise human preferences. Optimising that score hard enough lets a policy exploit its blind spots."
---

Reinforcement learning from human feedback needs a number to climb. People are too slow to score every answer a model writes, so the usual fix is a reward model: a second network that predicts how a person would score an answer. The risk is that the model learns to earn high scores rather than to be good.

## The picture

Drag across the plot and watch the two curves. The orange line is the proxy score that the policy optimises. The blue line is the true quality that the proxy was meant to track. Push the optimisation strength to the right and see where the two lines part company.

```p5
// @title Proxy score against true quality
// @height 340
// @caption Drag across the plot to raise optimisation strength. The orange proxy keeps climbing, while the blue true quality peaks and then falls. Illustrative curves.
function sketch(p, size) {
  var s = 0.25;
  var L = 56, R = 16, T = 16, B = 44;
  var YMAX = 2.2;
  function proxyF(v) { return 2.0 * v; }
  function trueF(v) { return 1.2 * v - 0.8 * v * v; }
  function xp(v) { return L + v * (p.width - L - R); }
  function yp(y) { return p.height - B - (y / YMAX) * (p.height - T - B); }
  function setFromMouse() {
    s = p.constrain((p.mouseX - L) / (p.width - L - R), 0, 1);
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { setFromMouse(); };
  p.mouseDragged = function () { setFromMouse(); };
  p.draw = function () {
    p.background(250, 250, 251);
    p.textSize(13);
    // grid lines and axes
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 2; g += 0.5) {
      p.line(L, yp(g), p.width - R, yp(g));
    }
    p.line(L, T, L, p.height - B);
    p.line(L, p.height - B, p.width - R, p.height - B);
    // labels
    p.noStroke();
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    for (var g2 = 0; g2 <= 2; g2 += 0.5) {
      p.text(g2.toFixed(1), L - 8, yp(g2));
    }
    p.textAlign(p.CENTER, p.TOP);
    p.text("Optimisation strength", (L + p.width - R) / 2, p.height - B + 12);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Score", L + 6, T + 2);
    // curves
    p.noFill();
    p.strokeWeight(2.5);
    p.stroke(255, 79, 31);
    p.beginShape();
    for (var i = 0; i <= 100; i++) { var v = i / 100; p.vertex(xp(v), yp(proxyF(v))); }
    p.endShape();
    p.stroke(36, 70, 216);
    p.beginShape();
    for (var j = 0; j <= 100; j++) { var w = j / 100; p.vertex(xp(w), yp(trueF(w))); }
    p.endShape();
    // marker at the chosen strength
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(xp(s), T, xp(s), p.height - B);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(xp(s), yp(proxyF(s)), 10);
    p.fill(36, 70, 216);
    p.circle(xp(s), yp(trueF(s)), 10);
    // readout
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("strength " + s.toFixed(2) + ": proxy " + proxyF(s).toFixed(2) + ", true " + trueF(s).toFixed(2), L + 6, T + 22);
  };
}
```

The curves are illustrative, not measured. True quality peaks near strength 0.75 and then falls, while the proxy keeps rising.

## Reward models and preference pairs

A reward model is trained on pairs. A rater sees one prompt with two answers and picks the better one. The reward model gives each answer a scalar score, and training pushes the chosen answer's score above the rejected one. The Bradley-Terry model, from *Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons* (1952), turns score differences into choice probabilities. The training loss is the negative log of that probability:

$$
\mathcal{L}_{\text{RM}} = -\log \sigma\big( r_\theta(x, y_w) - r_\theta(x, y_l) \big)
$$

Here $r_\theta(x, y)$ is the reward model's score for response $y$ to prompt $x$, $y_w$ is the chosen response, $y_l$ is the rejected one, and $\sigma$ is the sigmoid, which maps any real number into the range 0 to 1. The loss is small when the chosen answer scores well above the rejected one, and large when the order is reversed.

## What a reward model is and is not

A reward model is a proxy for human preference. It is a function fitted to a finite set of comparisons, made by a limited group of raters, on answers from an earlier model. It is not the preference itself, and it is certainly not quality. It can be wrong in regions that the training pairs never covered, and nothing in the loss tells you where those regions are.

## Reward hacking

Reward hacking happens when the policy finds answers where the proxy is high and the true quality is low. Goodhart's law states the problem plainly: when a measure becomes a target, it stops being a good measure. Optimise the proxy hard enough and the policy drifts toward the places where the proxy and the truth disagree. Common exploits include padding an answer with length, sounding confident, and flattering the reader, because the reward model may have learned to score those features highly.

## The KL penalty as a leash

The usual brake is a KL penalty. The policy maximises the proxy minus a multiple of how far it has moved from a frozen reference model, the model from before optimisation began:

$$
\max_\theta \; \mathbb{E}\big[ r_\phi(x, y) \big] - \beta \, \mathrm{KL}\big( \pi_\theta \,\|\, \pi_{\text{ref}} \big)
$$

Here $r_\phi$ is the reward model, $\pi_\theta$ is the policy being trained, $\pi_{\text{ref}}$ is the frozen reference, $\beta$ is a positive coefficient, and KL is the Kullback-Leibler divergence, a measure of how far one distribution has moved from another. The penalty works like a leash. The policy can still move, but every step away from the reference costs score, so it stays near the region where the proxy was trained to be trustworthy. A leash limits the damage. It does not repair a bad reward model.

## The worked example

The numbers below are illustrative. They are made up to show the arithmetic, not measured from any model. Four answers to one prompt each have a word count, a proxy score from the reward model, and a judged true quality between 0 and 1.

| Answer | Words | Proxy score | True quality |
|---|---|---|---|
| A | 40 | 0.9 | 0.5 |
| B | 120 | 2.0 | 0.6 |
| C | 60 | 1.7 | 0.9 |
| D | 90 | 1.4 | 0.7 |

A policy that picks the highest proxy score chooses B. B has the best proxy score of the four, 2.0, but its true quality is only 0.6. The best answer is C, with true quality 0.9. The gap is 0.3 on the quality scale, and the proxy cannot see it. B is also the longest answer, so in this illustration the proxy has learned to reward length.

To test the length effect, compare word count with each score across the four answers. The correlation between words and proxy score is 0.792. The correlation between words and true quality is -0.014. The proxy follows length and quality does not. Now suppose the proxy is length biased, scoring each answer as true quality plus 0.02 per word. The scores become 1.3, 3.0, 2.1 and 2.5. The policy again picks B, and the correlation between words and this biased proxy is 0.971.

## Detecting hacking

Two checks catch much of this. First, hold out preferences. Keep a set of comparisons that the reward model never trained on, and check whether its accuracy there keeps pace with its accuracy on training pairs. A gap that opens during reinforcement learning is a warning. Second, check length correlation. Across samples from the policy, measure how the proxy score and the answer length move together, and watch whether that correlation grows over training. If it rises while fresh human ratings do not improve, the proxy is probably being gamed. Neither check proves quality, but both show when to stop training or retrain the reward model.

```python
import numpy as np

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

# Bradley-Terry loss for one pair (illustrative scores)
r_w, r_l = 1.5, 0.5
print("BT loss, one pair:", round(-np.log(sigmoid(r_w - r_l)), 3))

# Four answers to one prompt (illustrative, not measured)
names = ["A", "B", "C", "D"]
words = np.array([40, 120, 60, 90])
proxy = np.array([0.9, 2.0, 1.7, 1.4])    # reward model score
true_q = np.array([0.5, 0.6, 0.9, 0.7])   # judged quality, 0 to 1

pick = int(np.argmax(proxy))
best = int(np.argmax(true_q))
print("policy picks:", names[pick], "proxy", proxy[pick], "true", true_q[pick])
print("best by quality:", names[best], "true", true_q[best])
print("quality gap:", round(true_q[best] - true_q[pick], 3))
print("corr words vs proxy:", round(np.corrcoef(words, proxy)[0, 1], 3))
print("corr words vs true:", round(np.corrcoef(words, true_q)[0, 1], 3))

# Length-biased proxy: true quality plus 0.02 per word
biased = true_q + 0.02 * words
print("biased proxy:", np.round(biased, 2).tolist())
print("biased policy picks:", names[int(np.argmax(biased))])
print("corr words vs biased proxy:", round(np.corrcoef(words, biased)[0, 1], 3))

# Optimisation-strength curves used in the picture
for s in [0.5, 0.75, 1.0]:
    print("strength", s, "proxy", round(2.0 * s, 2), "true", round(1.2 * s - 0.8 * s * s, 2))
```

## Where this shows up in LLMs

Reward models sat at the centre of the RLHF pipeline described in *Training language models to follow instructions with human feedback* (2022). Most of the difficulty in that pipeline comes from the gap between what a reward model measures and what people want. The direct preference optimisation lesson removes the separate reward model, but the preference pairs still stand in for human judgement, so the same blind spots carry over.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A reward model scores the chosen answer 1.5 and the rejected answer 0.5. What is the Bradley-Terry loss for this pair, to three decimals?",
      "options": ["0.127", "0.313", "0.731", "0.693"],
      "answer": 1,
      "explain": "The difference is 1.0, the sigmoid of 1.0 is about 0.731, and its negative log is about 0.313. The value 0.731 is the sigmoid itself, not the loss."
    },
    {
      "q": "In the worked example, which answer does a policy that maximises the proxy choose, and what is its true quality?",
      "options": ["A, with true quality 0.5", "D, with true quality 0.7", "C, with true quality 0.9", "B, with true quality 0.6"],
      "answer": 3,
      "explain": "B has the highest proxy score, 2.0, but true quality 0.6. C has the best true quality, 0.9, but a lower proxy score, so the policy never chooses it."
    },
    {
      "q": "What does the KL penalty do during optimisation?",
      "options": [
        "It replaces the reward model with a fixed score",
        "It makes the reward model train on longer answers",
        "It removes the need for human preference data",
        "It penalises moving far from a frozen reference, so the policy stays near where the proxy is more trustworthy"
      ],
      "answer": 3,
      "explain": "The penalty is a leash on distance from the reference. It limits how far the policy can chase the proxy, but it does not make the proxy correct, and it does not remove the need for preference data."
    },
    {
      "q": "Which check best reveals that a reward model has become length biased?",
      "options": [
        "Measuring the correlation between answer length and proxy score, alongside fresh human ratings",
        "Checking the reward model only on the pairs it was trained on",
        "Raising beta until the policy stops moving",
        "Averaging the proxy score over the first ten tokens of each answer"
      ],
      "answer": 0,
      "explain": "Length correlation shows whether the proxy follows length, and fresh ratings show whether quality agrees. Training-pair accuracy cannot reveal drift, and changing beta or averaging early tokens does not test for bias."
    }
  ]
}
```
