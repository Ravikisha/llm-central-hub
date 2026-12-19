---
title: "Interpretability and probing"
summary: "Looking inside a model means reading its hidden activations and testing them with causal interventions. Probes find what is readable, patching finds what matters, and both can mislead."
---

A model answers a question, but nobody wrote down how. Its behaviour comes from billions of numbers in hidden layers. Interpretability is the work of reading those numbers and testing claims about them, so that a statement like "this part of the model tracks the subject of a sentence" is backed by evidence rather than a guess.

The picture below is the toy setting for the first tool. Each dot is a hidden activation, a point in a two-dimensional space, coloured by its true label. Drag the blue line and watch the accuracy change.

```p5
// @title Drag the threshold on a toy probe
// @height 340
// @caption Drag the blue line left and right. A probe reads only the horizontal axis. Heavy outlines mark wrong answers.
function sketch(p, size) {
  var pts = [[0.2,0.9,0],[0.5,0.1,0],[0.8,0.6,0],[1.4,0.5,0],
             [1.2,0.2,1],[0.9,0.7,1],[1.6,0.8,1],[2.0,0.4,1]];
  var t = 0.85;
  function sx(v) { return 40 + v / 2.2 * (p.width - 80); }
  function sy(v) { return p.height - 40 - v * (p.height - 80); }
  function acc() {
    var ok = 0;
    for (var i = 0; i < pts.length; i++) {
      var pred = pts[i][0] > t ? 1 : 0;
      if (pred === pts[i][2]) ok++;
    }
    return ok / pts.length;
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    var v = (p.mouseX - 40) / (p.width - 80) * 2.2;
    if (v > 0.1 && v < 2.1) t = v;
  };
  p.draw = function () {
    p.background(250, 250, 251);
    p.stroke(36, 70, 216);
    p.strokeWeight(2);
    p.line(sx(t), 30, sx(t), p.height - 40);
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.text("threshold " + t.toFixed(2) + "   accuracy " + (acc() * 100).toFixed(1) + "%", 40, 22);
    for (var i = 0; i < pts.length; i++) {
      var pred = pts[i][0] > t ? 1 : 0;
      var ok = pred === pts[i][2];
      if (pts[i][2] === 0) { p.fill(14, 140, 122); } else { p.fill(255, 79, 31); }
      p.stroke(20, 24, 31);
      p.strokeWeight(ok ? 1 : 3);
      p.ellipse(sx(pts[i][0]), sy(pts[i][1]), 14, 14);
    }
    p.noStroke();
    p.fill(110, 118, 129);
    p.text("teal = class 0, orange = class 1", 40, p.height - 14);
  };
}
```

## Why look inside

A model is trained on outcomes, such as the next token, and nothing in that training says which internal part should do which job. Reading the internals serves three goals. It helps you find out what information a model carries at each layer. It lets you test whether a component is responsible for a behaviour. And it gives you a way to catch a model that is right for the wrong reason.
## Linear probes

A probe is a small classifier trained on hidden activations to predict a property of the input. Take a sentence, record the activation at one layer, and train a linear classifier to predict, say, whether the subject is singular or plural. If the classifier does well on held-out sentences, the property is linearly readable at that layer. The probe does not show that the model uses the property. It shows that the information is present in a form a straight line can separate.

The main caveat is capacity. A deep probe can memorise a pattern that the model never uses. To check for this, train the same probe on a control task: the same activations with labels that are assigned at random. A probe that does well on the control is memorising, not reading. The gap between the real score and the control score is the selectivity.

## The logit lens

The model's output is a score for every token in its vocabulary, computed by multiplying the final hidden state by an unembedding matrix. The logit lens applies that same step to an intermediate layer. It projects the residual stream at layer $l$ through the unembedding, $\text{logits}_l = h_l W_U$, where $h_l$ is the residual vector at layer $l$ and $W_U$ is the unembedding matrix. The result shows which token the model would predict if it stopped at that layer. It is a quick view of how a guess forms, but intermediate states were not trained to be read this way, so the view can be noisy.

## Activation patching

Probes ask what information is present. Patching asks what matters. Run the model on a clean input and on a corrupted one, where a small change flips the answer. Then copy one activation from the clean run into the corrupted run, and measure how far the output moves back toward the clean answer. If patching one component restores most of the difference, that component carries something the output depends on. This is a causal test, because you changed one thing and watched the result.

The measure is a logit difference: the score of the correct answer minus the score of the wrong one. The fraction recovered is

$$\text{recovered} = \frac{\Delta_{\text{patched}} - \Delta_{\text{corrupt}}}{\Delta_{\text{clean}} - \Delta_{\text{corrupt}}}$$

Here $\Delta$ is the logit difference, $\Delta_{\text{clean}}$ and $\Delta_{\text{corrupt}}$ are the values from the two full runs, and $\Delta_{\text{patched}}$ is the value after the single patch. A value of 1 means the patch restores the clean answer, and 0 means it does nothing.

## The worked example

The toy numbers below are illustrative. The eight activations are two-dimensional. A probe reads only the first coordinate and predicts class 1 when the value is above a threshold $t$. Scanning the midpoints between sorted values gives the best threshold.

Between 0.8 and 0.9 the best cut is at $t = 0.85$. Points above it are predicted as class 1. Seven of the eight points are right. The one error is the class 0 point at 1.4, which lies above the cut. A cut at $t = 1.3$ is worse: it puts the class 1 points at 0.9 and 1.2 on the wrong side, and misses the class 0 point at 1.4 as well, so three are wrong and the accuracy is 5 of 8.

The control task uses the same activations with the labels shuffled. The best threshold still reaches 0.75 on random labels, because the search tries many cuts and some fit by chance. The selectivity is $0.875 - 0.75 = 0.125$. A small selectivity warns that the probe's apparent success may come from the search itself.

For patching, take a toy model with three components. Each writes a value into the logit difference. The clean run gives $\Delta_{\text{clean}} = 2.9$ and the corrupted run gives $\Delta_{\text{corrupt}} = -0.58$. The table shows what each single patch does.

| Run or patch | Logit difference | Fraction recovered |
|---|---|---|
| Corrupted, no patch | -0.58 | 0 |
| Patch attention, layer 3 | 1.42 | 0.575 |
| Patch MLP, layer 5 | 0.54 | 0.322 |
| Patch attention, layer 7 | -0.22 | 0.103 |
| Clean, full run | 2.9 | 1 |

Patching layer 3 attention recovers 57.5 percent of the gap, so it is the strongest of the three. The three recovered shares do not add up to 100 percent. The toy model adds contributions, but real networks combine components in ways that interact, so single patches rarely add up cleanly.

## Code

This block reproduces the probe, the control, the logit lens and the patching table.

```python
import numpy as np

# Linear (threshold) probe on toy 2-d activations
H = np.array([[0.2,0.9],[0.5,0.1],[0.8,0.6],[1.4,0.5],
              [1.2,0.2],[0.9,0.7],[1.6,0.8],[2.0,0.4]])
y = np.array([0,0,0,0,1,1,1,1])

def best_threshold(feat, labels):
    vals = np.sort(np.unique(feat))
    cands = (vals[:-1] + vals[1:]) / 2
    best = (0.0, None)
    for t in cands:
        acc = np.mean((feat > t).astype(int) == labels)
        if acc > best[0]:
            best = (acc, t)
    return best

acc, t = best_threshold(H[:, 0], y)
print("probe threshold on dim 0:", round(t, 3), "accuracy:", round(acc, 3))

# Control task: same activations, labels shuffled
rng = np.random.default_rng(0)
ctrl = rng.permutation(y)
cacc, ct = best_threshold(H[:, 0], ctrl)
print("control accuracy on shuffled labels:", round(cacc, 3))
print("selectivity (real minus control):", round(acc - cacc, 3))

# Logit lens: project each residual state through the unembedding
W_U = np.array([[1.0, 0.2, 0.5],
                [0.3, 1.1, -0.4]])
vocab = ["Paris", "Rome", "London"]
resid = {"layer 0": np.array([0.1, 0.0]),
         "layer 1": np.array([0.0, 0.9]),
         "layer 2": np.array([0.9, 0.6]),
         "layer 3": np.array([1.2, 0.3])}
for name, h in resid.items():
    logits = h @ W_U
    print(name, "logits", np.round(logits, 2).tolist(), "top:", vocab[int(np.argmax(logits))])

# Activation patching on a toy linear readout (illustrative)
w = np.array([1.0, 0.8, 1.2])
clean = np.array([1.5, 1.0, 0.5])
corrupt = np.array([-0.5, -0.4, 0.2])
names = ["attn L3", "mlp L5", "attn L7"]

base_clean = w @ clean
base_corr = w @ corrupt
print("clean logit diff:", round(base_clean, 2), "corrupted logit diff:", round(base_corr, 2))
for i, n in enumerate(names):
    patched = corrupt.copy()
    patched[i] = clean[i]
    ld = w @ patched
    recovered = (ld - base_corr) / (base_clean - base_corr)
    print(f"patch {n}: logit diff {round(ld, 2)}, recovered {round(recovered, 3)}")
```

Expected output: the probe threshold is 0.85 with accuracy 0.875, the control accuracy is 0.75, and the selectivity is 0.125. The logit lens prints layer 0 with top Paris, layer 1 with top Rome, layer 2 with top Paris and layer 3 with top Paris. The patching lines show a clean logit difference of 2.9 and a corrupted one of -0.58, then recovered shares of 0.575 for attention layer 3, 0.322 for the MLP at layer 5 and 0.103 for attention at layer 7.

## Limits

Probes find correlations. A property can be linearly readable at a layer without the model ever using it, and the control task only partly guards against that. Patching is stronger, because it intervenes, but a single patch measures one component in one context. A component can look unimportant alone and matter in combination with others. Patching results are also sensitive to the choice of corrupted input. A good interpretability claim states the input, the layer, the patch and the metric, and it is tested on more than one input before anyone calls it a mechanism.

## Where this shows up in LLMs

Probing and patching are standard tools in mechanistic interpretability research on language models. They are used to find circuits that carry out tasks such as copying or answering a factual question, and to check whether a feature is used or merely present. Knowing their limits matters when you read claims about what a model "knows" from its activations.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A linear probe scores 90 percent on held-out data. What does that show on its own?",
      "options": [
        "The model uses the property when it answers",
        "The property is linearly readable from that layer's activations",
        "The probe is free of bias",
        "The layer is the most important one"
      ],
      "answer": 1,
      "explain": "A good probe score shows the information is present in a form a linear classifier can read. It does not show the model relies on it. Control tasks and patching are needed for that."
    },
    {
      "q": "In the worked example, the best threshold probe reaches 0.875 on real labels and 0.75 on shuffled labels. What is the selectivity, and what does it warn about?",
      "options": [
        "0.875, which proves the probe is correct",
        "0.75, which means the probe failed",
        "0.125, which suggests the high score is partly from the search over many cuts",
        "0.5, which means chance"
      ],
      "answer": 2,
      "explain": "Selectivity is the real score minus the control score: 0.875 minus 0.75 gives 0.125. A small gap means the search alone can fit noise, so the real score says less than it seems."
    },
    {
      "q": "In the patching table, patching attention at layer 3 moves the logit difference from -0.58 to 1.42. What is the fraction recovered, and what does it indicate?",
      "options": [
        "0.575, meaning the component carries much of what the output depends on",
        "1.42, meaning the output is now correct",
        "0.103, meaning the component does nothing",
        "2.0, meaning the clean run is twice as strong"
      ],
      "answer": 0,
      "explain": "The fraction is (1.42 minus -0.58) divided by (2.9 minus -0.58), which is 2.0 divided by 3.48, about 0.575. It shows a strong causal effect, not a complete explanation."
    },
    {
      "q": "Why is the logit lens an imperfect view of a model's reasoning?",
      "options": [
        "It only works on the final layer",
        "Intermediate states were not trained to be read through the unembedding, so the readout can be noisy",
        "It requires a control task to run",
        "It changes the weights of the model"
      ],
      "answer": 1,
      "explain": "The lens reads intermediate residual states as if they were final outputs. That shows how a guess forms, but the readout is not guaranteed to match what the model uses."
    }
  ]
}
```
