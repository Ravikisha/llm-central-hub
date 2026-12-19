---
title: "Synthetic data and distillation"
summary: "A strong model can write training data for a smaller one, and its full probability outputs can teach more than right answers. Temperature softens those outputs, and KL divergence measures the gap."
---

Good training data is scarce, slow to label and expensive to write. A team that wants a model to follow instructions in a niche field may have a few hundred examples and need tens of thousands. One way out is to ask a strong model to write the examples. The text it produces is called **synthetic data**. A second idea goes further. Instead of keeping only the strong model's final answers, a small model learns from the strong model's full probability outputs. That is **knowledge distillation**.

## Generating data with a strong model

The recipe has three steps. First, write a set of seed prompts or topics. Second, ask a strong **teacher** model to answer each one, or to write new questions and answers in a given style. Third, keep the outputs that pass checks and use them to train a smaller **student** model.

Generated data needs filtering. A teacher can repeat itself, produce confident errors, or drift into a house style. Typical quality filters include:

- length and format checks, such as dropping replies that are empty or do not match the requested schema,
- a second model, or a rubric, that scores each example and drops the weakest,
- checks against known facts or unit tests where the task has a right answer.

Deduplication matters just as much. A generator asked for the same topic a thousand times will often produce near copies. Exact duplicates are found by normalising the text (lower case, collapsed spaces) and comparing hashes. Near duplicates need fuzzier methods, such as comparing sets of overlapping word sequences. Duplicates waste training steps and make the model memorise a few patterns.

## The risk of model collapse

Generated data has a hidden cost. If each new model is trained on text produced by the previous model, and that text is then used again, the tails of the original distribution start to disappear. Rare words, unusual facts and minority styles appear less often in each generation, and the outputs become narrower and more repetitive. Researchers have studied this drift as **model collapse**. The practical rule is simple: keep real, human-written data in every training mix, track the diversity of what you generate, and do not feed a model only its own output.

## Distillation: learning from probabilities

A classifier does not output a single label. It outputs a score for every class, called a **logit**, and a softmax turns those scores into probabilities. Imagine a teacher that scores a photo as "cat" with logit 2.0, "dog" with 1.0 and "fox" with 0.1. The label "cat" is the answer, but the other two scores also say that "dog" is much more plausible than "fox". A student that learns only the label loses that information.

Distillation keeps it. The student is trained to match the teacher's full distribution, the **soft targets**. A **temperature** $T$ controls how soft they are. The softmax with temperature is

$$
p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}
$$

Here $z_i$ is the logit for class $i$, and $T$ is the temperature. With $T = 1$ you get the ordinary softmax. A larger $T$ divides the logits by a bigger number, so the differences between them shrink and the distribution flattens. The student is compared with the teacher using the **KL divergence**, which measures how far one distribution is from another. For teacher distribution $p$ and student distribution $q$:

$$
\mathrm{KL}(p \,\|\, q) = \sum_i p_i \log \frac{p_i}{q_i}
$$

The KL divergence is zero only when the two distributions match, and it is never negative. Each term in the sum can be negative, but the total cannot. In practice the student's loss is this KL at a chosen temperature, often mixed with the ordinary loss on the true labels.

Drag the mouse left and right in the sketch below to change $T$. Watch how the teacher's bars move from peaked to flat.

```p5
// @title Temperature softens the teacher
// @height 320
// @caption Move the mouse left and right to change the temperature T. Low T gives a peaked distribution, high T a flat one.
function sketch(p, size) {
  var logits = [2.0, 1.0, 0.1];
  var labels = ["cat", "dog", "fox"];
  var T = 1.0;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseMoved = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      T = 0.5 + 4.5 * (p.mouseX / p.width);
    }
  };
  p.mouseDragged = function () { p.mouseMoved(); };
  function softmax(z, t) {
    var m = Math.max.apply(null, z);
    var e = z.map(function (v) { return Math.exp((v - m) / t); });
    var s = e.reduce(function (a, b) { return a + b; }, 0);
    return e.map(function (v) { return v / s; });
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var probs = softmax(logits, T);
    var baseY = p.height - 60;
    var barW = 90, gap = 60;
    var x0 = (p.width - (3 * barW + 2 * gap)) / 2;
    var maxH = p.height - 130;
    p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("Teacher distribution at T = " + T.toFixed(2), 14, 12);
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(x0 - 20, baseY, x0 + 3 * barW + 2 * gap + 20, baseY);
    for (var i = 0; i < 3; i++) {
      var h = probs[i] * maxH;
      var x = x0 + i * (barW + gap);
      p.noStroke();
      if (i === 0) { p.fill(255, 79, 31); } else { p.fill(36, 70, 216); }
      p.rect(x, baseY - h, barW, h, 4);
      p.fill(20, 24, 31); p.textSize(13);
      p.textAlign(p.CENTER, p.TOP);
      p.text(labels[i], x + barW / 2, baseY + 8);
      p.textAlign(p.CENTER, p.BOTTOM);
      p.text(probs[i].toFixed(3), x + barW / 2, baseY - h - 4);
    }
  };
}
```

## The worked example

Take the teacher logits $(2.0, 1.0, 0.1)$ and a student with logits $(1.5, 0.5, 0.2)$.

At $T = 1$, the teacher's exponentials are $e^{2.0} \approx 7.389$, $e^{1.0} \approx 2.718$ and $e^{0.1} \approx 1.105$. Their sum is $11.213$, so the probabilities are $0.659$, $0.242$ and $0.099$. The teacher is confident in the first class.

At $T = 2$, divide each logit by 2 first, giving $(1.0, 0.5, 0.05)$. The exponentials are $2.718$, $1.649$ and $1.051$, with sum $5.418$. The teacher's soft targets are $0.502$, $0.304$ and $0.194$. The second and third classes now carry visible weight.

The student is compared at the same temperature. Its logits divided by 2 are $(0.75, 0.25, 0.10)$, with exponentials $2.117$, $1.284$ and $1.105$, and sum $4.506$. Its probabilities are $0.470$, $0.285$ and $0.245$.

Now the KL divergence from the teacher to the student, using $p = (0.502, 0.304, 0.194)$ and $q = (0.470, 0.285, 0.245)$. Each term $p_i \log(p_i / q_i)$ is small. The total is about $0.0075$. The student is close to the teacher. The largest mismatch is in the third class, where the student gives 0.245 against the teacher's 0.194, so the student over-weights a class the teacher finds unlikely. Training pushes that gap down.

## Try it

```python
import numpy as np

def softmax(z, T=1.0):
    z = np.asarray(z, dtype=float) / T
    e = np.exp(z - z.max())
    return e / e.sum()

def kl(p, q):
    return float(np.sum(p * np.log(p / q)))

teacher = np.array([2.0, 1.0, 0.1])
student = np.array([1.5, 0.5, 0.2])

print("T=1 teacher:", np.round(softmax(teacher, 1.0), 3))
print("T=2 teacher:", np.round(softmax(teacher, 2.0), 3))
print("T=2 student:", np.round(softmax(student, 2.0), 3))

T = 2.0
p = softmax(teacher, T)
q = softmax(student, T)
print("KL terms:", np.round(p * np.log(p / q), 4))
print("KL(teacher || student) at T=2:", round(kl(p, q), 4))

# Exact deduplication after light normalisation
docs = [
    "Paris is the capital of France.",
    "paris is the capital of france.",
    "Berlin is the capital of Germany.",
]
seen, kept = set(), []
for d in docs:
    key = " ".join(d.lower().split())
    if key not in seen:
        seen.add(key)
        kept.append(d)
print("kept after dedup:", len(kept), "of", len(docs))
```

Running this prints the teacher and student distributions from the worked example, the KL value $0.0075$, and `kept after dedup: 2 of 3`. The two Paris sentences differ only in case, so one is removed.

## Where this shows up in LLMs

Many small chat models are trained on answers that a larger model wrote, and some use the larger model's token probabilities as soft targets. Teams also mix generated data with human-written data and filter it heavily, because the generator's blind spots become the student's blind spots. The same ideas explain why a model's outputs can be much more uniform than the data it was originally trained on.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A generator writes 1,000 questions, and 300 of them are near copies of others. What should happen first?",
      "options": [
        "Train on all 1,000 because more data always helps",
        "Remove the near copies with deduplication before training",
        "Raise the temperature of the generator",
        "Replace the teacher with a student"
      ],
      "answer": 1,
      "explain": "Near copies waste training steps and encourage memorisation, so deduplication comes first. Raising the temperature changes the generator's output style, not the repetition in the data."
    },
    {
      "q": "In the worked example, the teacher logits are (2.0, 1.0, 0.1). At T = 2 the teacher's probabilities are 0.502, 0.304 and 0.194. Why are they flatter than at T = 1?",
      "options": [
        "Dividing the logits by a larger T shrinks the gaps between them",
        "The softmax stops being normalised",
        "The logits are replaced by their logarithms",
        "The second class is removed"
      ],
      "answer": 0,
      "explain": "Dividing by T = 2 halves every gap between logits, so the exponentials are closer together. The sum still normalises to 1, and the probabilities are not zero or removed."
    },
    {
      "q": "Two distributions match exactly. What is their KL divergence?",
      "options": [
        "1",
        "-1",
        "0",
        "The temperature"
      ],
      "answer": 2,
      "explain": "KL divergence is zero only when the two distributions are equal. It is never negative in total, so -1 is impossible, and 1 has no special meaning here."
    },
    {
      "q": "Why does a student trained on soft targets usually learn more than one trained only on the teacher's top label?",
      "options": [
        "Soft targets remove the need for any training data",
        "Soft targets show how plausible each wrong class is, not just which class won",
        "Soft targets always have a higher accuracy on the true labels",
        "The student copies the teacher's weights exactly"
      ],
      "answer": 1,
      "explain": "The full distribution carries the relative plausibility of the other classes, which the top label hides. It does not guarantee higher accuracy, and the student has its own weights to learn."
    }
  ]
}
```
