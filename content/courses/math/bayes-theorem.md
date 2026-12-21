---
title: "Bayes' theorem"
summary: "Bayes' theorem combines a prior belief with new evidence to give an updated belief. Medical tests and spam filters both rely on it."
---

A test is 90 percent accurate, and your result is positive. Should you panic? The accuracy alone does not answer that. You also need to know how common the condition is before anyone is tested. Bayes' theorem is the rule that combines those two pieces, so a belief can be updated as new evidence arrives.

Drag left and right on the grid to change how common the condition is. Each square is one person out of 10,000. Orange squares are sick people who test positive. Blue squares are healthy people who test positive. Muted squares test negative. Watch how the orange share of all positives changes as the condition gets rarer.

```p5
// @title Population grid: 10,000 people
// @height 360
// @caption Drag left and right to change how common the condition is. Orange: sick and positive. Blue: healthy and positive. Muted: sick and negative.
function sketch(p, size) {
  var prev = 0.01;
  var N = 10000, COLS = 100;
  var sens = 0.9, fpr = 0.05;
  function fillFor(c) { p.fill(c[0], c[1], c[2], c[3] === undefined ? 255 : c[3]); }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mouseDragged = function () {
    prev = 0.001 + 0.199 * Math.max(0, Math.min(1, p.mouseX / p.width));
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var sick = Math.round(prev * N);
    var sp = Math.round(sens * sick);
    var hp = Math.round(fpr * (N - sick));
    var cs = Math.min((p.height - 60) / COLS, (p.width * 0.55) / COLS);
    var gridW = COLS * cs;
    var x0 = Math.max(20, (p.width - (gridW + 24 + 190)) / 2);
    var y0 = (p.height - gridW) / 2;
    p.noStroke();
    for (var i = 0; i < N; i++) {
      var col = i % COLS, row = Math.floor(i / COLS);
      var c;
      if (i < sp) c = [255, 79, 31];
      else if (i < sick) c = [110, 118, 129];
      else if (i - sick < hp) c = [36, 70, 216];
      else c = [20, 24, 31, 30];
      fillFor(c);
      p.rect(x0 + col * cs, y0 + row * cs, cs, cs);
    }
    var tx = x0 + COLS * cs + 24;
    p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("Prevalence: " + (prev * 100).toFixed(1) + " percent", tx, 40);
    p.text("Sick: " + sick + ", positive: " + sp, tx, 66);
    p.text("Healthy: " + (N - sick) + ", positive: " + hp, tx, 88);
    p.fill(255, 79, 31);
    p.text("Posterior: " + (sp / (sp + hp)).toFixed(3), tx, 124);
  };
}
```

## Prior, likelihood, evidence, posterior

Bayes' theorem is about a hypothesis, written $H$, and some data, written $D$. In the test example, $H$ is "this person has the condition" and $D$ is "the test is positive". The theorem has four named parts.

- The **prior**, $P(H)$, is your belief in $H$ before you see the data. Here it is the prevalence, 1 percent.
- The **likelihood**, $P(D \mid H)$, is how probable the data is if $H$ is true. Here it is the sensitivity, 90 percent.
- The **evidence**, $P(D)$, is how probable the data is overall, whether or not $H$ holds.
- The **posterior**, $P(H \mid D)$, is your updated belief in $H$ after seeing the data.

$$
P(H \mid D) = \frac{P(D \mid H)\,P(H)}{P(D)}
$$

Read it as: posterior equals likelihood times prior, divided by evidence. The evidence is the division that keeps the posterior between 0 and 1.

## The evidence comes from total probability

The evidence is rarely given directly. The law of total probability splits it into two cases: $H$ is true, or $H$ is false. Write $\neg H$ for "not $H$". Then

$$
P(D) = P(D \mid H)\,P(H) + P(D \mid \neg H)\,P(\neg H)
$$

The two cases cover every possibility, so their probabilities add up to the whole. Here $P(D \mid \neg H)$ is the false positive rate, the chance of a positive test in a healthy person.

## Updating a belief

Bayes' theorem is an update rule. The posterior after one piece of evidence becomes the prior for the next. A belief moves toward or away from a hypothesis each time data arrives. When the pieces of evidence are independent once you know whether $H$ holds, the order you process them in does not change the final answer.

## Base-rate neglect

People often judge a test by its accuracy alone and ignore the prior. This is called base-rate neglect. A 90 percent accurate test sounds decisive, but when the condition is rare, most positive results are false alarms. The cure is to always write down the base rate first.

## The worked example

A condition has prevalence 1 percent. A test has sensitivity 90 percent and false positive rate 5 percent. A person tests positive. What is the chance they have the condition?

- Prior: $P(H) = 0.01$, so $P(\neg H) = 0.99$.
- Likelihood: $P(+ \mid H) = 0.90$.
- Evidence, by total probability: $P(+) = 0.90 \times 0.01 + 0.05 \times 0.99 = 0.009 + 0.0495 = 0.0585$.
- Posterior: $P(H \mid +) = 0.009 / 0.0585 \approx 0.154$.

A positive result gives about a 15 percent chance of the condition, not 90 percent. The same numbers in a grid of 10,000 people: 100 are sick, and 90 of them test positive. 9,900 are healthy, and 5 percent of them, 495 people, also test positive. That gives 585 positives, and 90 of those 585 are sick. $90 / 585 \approx 0.154$.

Now a second positive test, assumed independent of the first once you know the person's true status. The posterior from the first test, 0.154, is the new prior.

- Evidence: $P(+_2) = 0.90 \times 0.154 + 0.05 \times 0.846 = 0.1385 + 0.0423 = 0.1808$.
- Posterior: $P(H \mid +_2) = 0.1385 / 0.1808 \approx 0.766$.

Check with the grid. After two positives, the sick group is $90 \times 0.9 = 81$ people, and the healthy group is $495 \times 0.05 = 24.75$ people. Then $81 / (81 + 24.75) \approx 0.766$. The same answer, and the grid shows why: most of the first round of positives was healthy people, and the second test removes most of them.

## Try it in Python

This reproduces every number in the worked example.

```python
prevalence = 0.01
sensitivity = 0.90
false_positive_rate = 0.05

# Law of total probability: P(+) = P(+|H) P(H) + P(+|not H) P(not H)
p_pos = sensitivity * prevalence + false_positive_rate * (1 - prevalence)
posterior = sensitivity * prevalence / p_pos
print("evidence P(+) =", round(p_pos, 4))
print("P(sick | one positive) =", round(posterior, 3))

# Second, independent positive test: the first posterior is the new prior
prior2 = posterior
p_pos2 = sensitivity * prior2 + false_positive_rate * (1 - prior2)
posterior2 = sensitivity * prior2 / p_pos2
print("P(sick | two positives) =", round(posterior2, 3))

# The same update in odds form: each positive multiplies the odds by 0.90 / 0.05 = 18
odds = prevalence / (1 - prevalence) * (sensitivity / false_positive_rate) ** 2
print("odds after two positives =", round(odds, 3))
print("probability from odds =", round(odds / (1 + odds), 3))
```

## Bayesian reasoning and MAP estimation

Bayesian reasoning appears in classifiers. A naive Bayes classifier scores each label by its prior times the likelihood of the features, and picks the label with the highest posterior. Maximum a posteriori (MAP) estimation does the same for model parameters. Instead of choosing the value that maximizes the likelihood alone, MAP chooses the value that maximizes likelihood times prior. A Gaussian prior on the weights of a linear model turns MAP estimation into ridge regression, the same as adding an L2 penalty. So the prior you pick is the regularization you apply.

## Where this shows up in LLMs

A language model does not run Bayes' theorem as an explicit step, but the same idea is at work. Each new word in a prompt changes the model's probabilities for what comes next, which is an update from prior to posterior as evidence arrives. Weight decay, a penalty used when training large models, can be read as a Gaussian prior on the weights, so it is a MAP estimate in disguise.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the test example, which quantity is the prior?",
      "options": ["The sensitivity, 90 percent", "The false positive rate, 5 percent", "The prevalence, 1 percent before any test", "The posterior, about 15 percent"],
      "answer": 2,
      "explain": "The prior is the belief before the data arrives, which is the 1 percent prevalence. Sensitivity and false positive rate are likelihoods, and the posterior is the result of the update, not an input."
    },
    {
      "q": "Using the worked example, why is the chance of the condition after one positive test about 15 percent and not 90 percent?",
      "options": ["Most positives come from the large healthy group, and 5 percent of 9,900 healthy people is a lot of false alarms", "The sensitivity is too low to be useful", "Bayes' theorem only works with two tests", "The false positive rate should be subtracted from 100 percent"],
      "answer": 0,
      "explain": "Healthy people outnumber sick people 99 to 1, so even a 5 percent false positive rate produces 495 false positives against 90 true ones. The tempting answer, 90 percent, ignores the base rate."
    },
    {
      "q": "In the worked example, which calculation gives the evidence P(+)?",
      "options": ["Dividing 0.009 by 0.0585", "Multiplying 0.9 by 0.154", "Taking 1 minus the posterior", "Adding 0.9 times 0.01 and 0.05 times 0.99"],
      "answer": 3,
      "explain": "The law of total probability adds the chance of a positive when sick and the chance of a positive when healthy, each weighted by its group's size. Dividing 0.009 by 0.0585 gives the posterior, which is the last step, not the evidence."
    },
    {
      "q": "When a second independent positive test arrives, what becomes the prior for that update?",
      "options": ["The likelihood of the second test", "The posterior from the first test, about 0.154", "The evidence from the first test, 0.0585", "Zero, because the first update used it up"],
      "answer": 1,
      "explain": "Each update's posterior becomes the next prior, so the second update starts from 0.154. Using 0.0585 confuses the evidence, which is a probability of a positive result, with a belief about the condition."
    }
  ]
}
```
