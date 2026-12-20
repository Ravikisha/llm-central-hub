---
title: "Evaluation metrics"
summary: "Accuracy can mislead on imbalanced data. Precision, recall and F1 come from the confusion matrix and show the errors you care about."
---

Imagine a spam filter that marks nothing as spam. If only 5 per cent of mail is spam, it is right 95 per cent of the time, and it is also useless. A single number can hide a bad model. To judge a classifier you need to see its errors separately, and that is what this lesson does.

## Move the threshold

A classifier usually outputs a score, and a **threshold** turns the score into a decision. Drag across the line to move the threshold. Dots to the right of the line are predicted spam. The top row is truly spam, and the bottom row is truly not spam. Faded dots are the ones on the wrong side of the line. Watch how the counts and the two scores trade off as you move it.

```p5
// @title Move the threshold
// @height 260
// @caption Drag across the line to move the threshold. Dots right of the line are predicted spam. Watch precision and recall trade off.
function sketch(p, size) {
  var pos = [0.95, 0.9, 0.8, 0.7, 0.6, 0.4];
  var neg = [0.65, 0.5, 0.3, 0.2, 0.1, 0.05];
  var t = 0.5, drag = false;
  function X(s) { return 40 + s * (p.width - 80); }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mousePressed = function () { drag = true; };
  p.mouseDragged = function () {
    t = Math.max(0, Math.min(1, (p.mouseX - 40) / (p.width - 80)));
  };
  p.mouseReleased = function () { drag = false; };
  p.draw = function () {
    p.background(250, 250, 251);
    var tp = 0, fp = 0, fn = 0, tn = 0, i;
    for (i = 0; i < pos.length; i++) { if (pos[i] >= t) tp++; else fn++; }
    for (i = 0; i < neg.length; i++) { if (neg[i] >= t) fp++; else tn++; }
    var yA = p.height * 0.45, yB = p.height * 0.7;
    p.stroke(20, 24, 31, 40); p.strokeWeight(1);
    p.line(X(0), yA, X(1), yA);
    p.line(X(0), yB, X(1), yB);
    p.noStroke();
    for (i = 0; i < pos.length; i++) {
      p.fill(255, 79, 31, pos[i] >= t ? 255 : 90);
      p.circle(X(pos[i]), yA, 14);
    }
    for (i = 0; i < neg.length; i++) {
      p.fill(36, 70, 216, neg[i] >= t ? 255 : 90);
      p.circle(X(neg[i]), yB, 14);
    }
    p.stroke(20, 24, 31); p.strokeWeight(2);
    p.line(X(t), 60, X(t), p.height - 20);
    var prec = tp + fp > 0 ? tp / (tp + fp) : 0;
    var rec = tp + fn > 0 ? tp / (tp + fn) : 0;
    p.noStroke(); p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("Threshold " + t.toFixed(2) + "   TP " + tp + "  FP " + fp + "  FN " + fn + "  TN " + tn, 14, 12);
    p.text("Precision " + prec.toFixed(2) + "   Recall " + rec.toFixed(2), 14, 32);
  };
}
```

## The confusion matrix

Every classifier decision falls into one of four boxes. Rows are the true labels, columns are the predictions.

| | Predicted spam | Predicted not spam |
| --- | --- | --- |
| **Actually spam** | true positive (TP) | false negative (FN) |
| **Actually not spam** | false positive (FP) | true negative (TN) |

A false positive is a legitimate email sent to the spam folder. A false negative is spam that reached the inbox. Which error matters more depends on the task, and that choice is what the metrics express.

## The formulas

Accuracy counts all correct decisions:

$$
\text{accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
$$

Precision asks: of the emails we flagged, how many were really spam? Recall asks: of the spam, how much did we catch?

$$
\text{precision} = \frac{TP}{TP + FP}, \qquad \text{recall} = \frac{TP}{TP + FN}
$$

**F1** combines precision and recall into one number. It is their harmonic mean, which stays low if either one is low:

$$
F_1 = \frac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}} = \frac{2\,TP}{2\,TP + FP + FN}
$$

## Worked example

Suppose we test a filter on 200 emails: 50 are spam and 150 are not. The filter flags 60 emails as spam. Of those 60, 40 really are spam and 20 are legitimate. Of the 50 spam emails, 40 were caught and 10 were missed. Of the 150 legitimate emails, 130 passed and 20 were flagged.

The confusion matrix is:

- TP = 40, FN = 10, FP = 20, TN = 130
- Check: $40 + 10 + 20 + 130 = 200$, which matches the total.

Now the metrics:

- Accuracy: $(40 + 130) / 200 = 170 / 200 = 0.850$
- Precision: $40 / (40 + 20) = 40 / 60 = 0.667$
- Recall: $40 / (40 + 10) = 40 / 50 = 0.800$
- F1: $2 \times 40 / (2 \times 40 + 20 + 10) = 80 / 110 = 0.727$

In words: two in three flagged emails really were spam, and the filter caught eight in ten spam emails. The accuracy of 0.85 looks good, but a filter that never flags anything would score $150 / 200 = 0.75$ on this data while catching no spam at all. That is why accuracy alone is not enough.

Choosing between precision and recall depends on the cost of each error. If you block an important work email by mistake, a false positive hurts, so you raise the threshold to favour precision. If you are screening for a serious disease or fraud, missing a positive case is worse than sending an extra item for human review, so you lower the threshold to favour recall. F1 offers a balanced single number when both errors carry similar weight, though it hides which error type dominates unless you still inspect precision and recall side by side.

## Try it

The same confusion matrix in numpy, with a check from scikit-learn. Press **Run**.

```python
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

y_true = np.array([1] * 50 + [0] * 150)
y_pred = np.array([1] * 40 + [0] * 10 + [1] * 20 + [0] * 130)

tp = np.sum((y_true == 1) & (y_pred == 1))
fp = np.sum((y_true == 0) & (y_pred == 1))
fn = np.sum((y_true == 1) & (y_pred == 0))
tn = np.sum((y_true == 0) & (y_pred == 0))
print("TP, FP, FN, TN:", tp, fp, fn, tn)

precision = tp / (tp + fp)
recall = tp / (tp + fn)
print("accuracy:", round(np.mean(y_true == y_pred), 3))
print("precision:", round(precision, 3))
print("recall:", round(recall, 3))
print("F1:", round(2 * precision * recall / (precision + recall), 3))

# scikit-learn gives the same numbers. Rows are true labels, columns predictions.
print(confusion_matrix(y_true, y_pred).tolist())
print(round(accuracy_score(y_true, y_pred), 3), round(precision_score(y_true, y_pred), 3),
      round(recall_score(y_true, y_pred), 3), round(f1_score(y_true, y_pred), 3))
```

## Where this shows up in LLMs

Language model benchmarks are mostly multiple-choice or pass/fail, so they reduce to the same counts. A safety classifier that screens model outputs is judged on precision and recall, because blocking too much and blocking too little are both costly. Choosing the threshold is a product decision, not only a technical one.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A filter predicts not spam for every email. Only 5 per cent of mail is spam. What is its accuracy?",
      "options": ["0.05", "0.5", "0.95", "1.0"],
      "answer": 2,
      "explain": "It is right on the 95 per cent of mail that is not spam. Its recall is zero, which accuracy alone does not show. The 0.05 figure is the chance an email is spam, not the accuracy."
    },
    {
      "q": "Which metric is TP divided by (TP + FN)?",
      "options": ["Accuracy", "Precision", "Recall", "F1"],
      "answer": 2,
      "explain": "Recall divides the caught spam by all the spam that exists. Precision divides by all flagged emails, which is TP plus FP."
    },
    {
      "q": "Using the worked example, what is the precision?",
      "options": ["0.667", "0.800", "0.850", "0.727"],
      "answer": 0,
      "explain": "Precision is 40 / 60 = 0.667. The 0.800 figure is recall, and 0.727 is F1."
    },
    {
      "q": "In the sketch, raising the threshold usually does what?",
      "options": ["Increases recall and reduces precision", "Reduces recall and increases precision", "Changes nothing", "Makes accuracy exactly 1"],
      "answer": 1,
      "explain": "A higher threshold flags fewer emails, so there are fewer false positives (precision rises) but more missed spam (recall falls). The first option describes the opposite move."
    }
  ]
}
```
