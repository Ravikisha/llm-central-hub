---
title: "Overfitting and regularisation"
summary: "A model that memorises noise fits its training data well and fails on new data. Regularisation keeps the weights small to prevent this."
---

A student who memorises last year's exam answers scores perfectly on that paper and struggles on the next one. They learned the paper, not the subject. Models can do the same thing, and it is called **overfitting**.

## Fit too well

The dots are noisy samples of a smooth curve. The dashed grey line is that true curve, which the model never sees. Press the arrow keys with the pointer over the sketch: right and left change the **degree** of the polynomial, and up and down change the **regularisation strength** $\lambda$ (lambda). Watch the orange fit, the training error, and the size of the weights.

```p5
// @title Degree and regularisation
// @height 340
// @caption With the pointer over the sketch, right and left arrows change the degree and up and down change lambda. Compare the orange fit with the dashed true curve.
function sketch(p, size) {
  var xs = [], ys = [], noise = [0.12, -0.18, 0.05, 0.22, -0.1, -0.2, 0.15, 0.08, -0.12, 0.1];
  var lams = [0, 0.001, 0.01, 0.1, 1], deg = 1, li = 0;
  for (var i = 0; i < 10; i++) { var x0 = -1 + i * 2 / 9; xs.push(x0); ys.push(Math.sin(2 * x0) + noise[i]); }
  function fit(d, lam) {
    var m = d + 1, M = [], v = [], j, k, n, s, t, f, tv, piv;
    for (j = 0; j < m; j++) {
      M.push([]);
      for (k = 0; k < m; k++) {
        s = 0;
        for (n = 0; n < xs.length; n++) s += Math.pow(xs[n], j + k);
        M[j].push(s + (j === k && j > 0 ? lam : 0));
      }
      t = 0;
      for (n = 0; n < xs.length; n++) t += Math.pow(xs[n], j) * ys[n];
      v.push(t);
    }
    for (j = 0; j < m; j++) {
      piv = j;
      for (k = j + 1; k < m; k++) if (Math.abs(M[k][j]) > Math.abs(M[piv][j])) piv = k;
      t = M[j]; M[j] = M[piv]; M[piv] = t;
      tv = v[j]; v[j] = v[piv]; v[piv] = tv;
      for (k = j + 1; k < m; k++) {
        f = M[k][j] / M[j][j];
        for (n = j; n < m; n++) M[k][n] -= f * M[j][n];
        v[k] -= f * v[j];
      }
    }
    var w = new Array(m);
    for (j = m - 1; j >= 0; j--) {
      s = v[j];
      for (k = j + 1; k < m; k++) s -= M[j][k] * w[k];
      w[j] = s / M[j][j];
    }
    return w;
  }
  function f(w, x) { var s = 0; for (var j = w.length - 1; j >= 0; j--) s = s * x + w[j]; return s; }
  function X(x) { return 30 + (x + 1) / 2 * (p.width - 60); }
  function Y(y) { return p.height / 2 - y * p.height * 0.36; }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.keyPressed = function () {
    var inside = p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height;
    if (!inside) return;
    if (p.keyCode === p.RIGHT_ARROW) deg = Math.min(9, deg + 1);
    else if (p.keyCode === p.LEFT_ARROW) deg = Math.max(1, deg - 1);
    else if (p.keyCode === p.UP_ARROW) li = Math.min(lams.length - 1, li + 1);
    else if (p.keyCode === p.DOWN_ARROW) li = Math.max(0, li - 1);
    else return;
    return false;
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var lam = lams[li], w = fit(deg, lam), i, n, norm = 0, mse = 0;
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(X(-1), Y(0), X(1), Y(0));
    p.drawingContext.setLineDash([5, 5]);
    p.stroke(110, 118, 129); p.strokeWeight(1.5);
    for (i = 0; i < 120; i++) {
      var a = -1 + i / 120 * 2, b = -1 + (i + 1) / 120 * 2;
      p.line(X(a), Y(Math.sin(2 * a)), X(b), Y(Math.sin(2 * b)));
    }
    p.drawingContext.setLineDash([]);
    p.stroke(255, 79, 31); p.strokeWeight(3);
    for (i = 0; i < 200; i++) {
      var c = -1 + i / 200 * 2, d = -1 + (i + 1) / 200 * 2;
      p.line(X(c), Y(f(w, c)), X(d), Y(f(w, d)));
    }
    p.noStroke(); p.fill(20, 24, 31);
    for (n = 0; n < xs.length; n++) {
      p.circle(X(xs[n]), Y(ys[n]), 9);
      var e = ys[n] - f(w, xs[n]);
      mse += e * e;
    }
    mse /= xs.length;
    for (i = 1; i < w.length; i++) norm += w[i] * w[i];
    p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("Degree " + deg + ", lambda " + lam, 14, 12);
    p.text("Training error " + mse.toFixed(4) + ", size of weights " + norm.toFixed(1), 14, 30);
  };
}
```

## The idea

A polynomial of degree $d$ has the form $\hat{y} = w_0 + w_1 x + \dots + w_d x^d$, with $d + 1$ weights to learn. Each extra degree gives the curve more freedom to bend. With 10 points and degree 9, the curve has 10 weights, enough to pass through every point, noise included. The training error drops to almost zero, but the curve swings wildly between the points, so predictions on new inputs are poor. That gap between training and new-data performance is overfitting.

**Regularisation** fixes this by changing the loss. Ridge regularisation adds a penalty on the size of the weights:

$$
L_{\text{ridge}} = \sum_{i=1}^{n} \bigl(y_i - \hat{y}_i\bigr)^2 + \lambda \sum_{j \ge 1} w_j^2
$$

The first term is the usual squared error. The second term grows with the squared weights, and $\lambda \ge 0$ sets how strongly we care about it. With $\lambda = 0$ there is no penalty. As $\lambda$ grows, the fit must accept a little more training error in exchange for smaller weights, and a smoother curve. The constant term $w_0$ is left out of the penalty, since it only shifts the curve up or down.

## Worked example

Regularisation is easiest to see in the simplest case: a model with no intercept, $\hat{y} = wx$, and three points $(1, 2)$, $(2, 3)$, $(3, 7)$.

Setting the derivative of the ridge loss to zero gives

$$
w = \frac{\sum x_i y_i}{\sum x_i^2 + \lambda}
$$

For these points, $\sum x_i y_i = 1 \times 2 + 2 \times 3 + 3 \times 7 = 29$, and $\sum x_i^2 = 1 + 4 + 9 = 14$. So:

- $\lambda = 0$: $w = 29 / 14 = 2.071$
- $\lambda = 1$: $w = 29 / 15 = 1.933$
- $\lambda = 5$: $w = 29 / 19 = 1.526$

The weight shrinks as $\lambda$ grows. That is regularisation as shrinking weights.

Now compare two models on the same three points. A straight line $\hat{y} = w_0 + w_1 x$ fitted by least squares has slope $2.5$ and intercept $-1$. Its residuals are $0.5$, $-1$ and $0.5$, so its training error is $0.25 + 1 + 0.25 = 1.5$. A quadratic has three weights, so it passes exactly through all three points and has training error $0$. That looks better on the training data, but three points cannot tell us whether the quadratic's bend is real. This is overfitting in its smallest form.

This tension is the **bias-variance trade-off**. A model that is too simple (high bias) misses the real pattern and underfits both training and new data. A model that is too flexible (high variance) reacts strongly to random noise in the sample and overfits. Regularisation shifts the balance without changing the model family: you try several values of $\lambda$ on a separate validation set and keep the one whose new-data error is lowest.

## Try it

The same numbers in numpy. Press **Run**.

```python
import numpy as np

x = np.array([1.0, 2.0, 3.0])
y = np.array([2.0, 3.0, 7.0])

for lam in [0, 1, 5]:
    w = np.sum(x * y) / (np.sum(x * x) + lam)
    print("lambda", lam, "weight", round(w, 3))

line = np.polyfit(x, y, 1)
print("line weights:", np.round(line, 3))
print("line training error:", round(np.sum((y - np.polyval(line, x)) ** 2), 3))

quad = np.polyfit(x, y, 2)
print("quadratic training error:", round(np.sum((y - np.polyval(quad, x)) ** 2), 6))
```

## Where this shows up in LLMs

Large models have billions of weights and are trained on huge but finite text, so overfitting is a real risk. Practitioners use weight decay, which is ridge regularisation applied during training, along with dropout and early stopping. Checking performance on held-out text is what tells you whether the model is generalising or memorising.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A model has near-zero training error but high error on new data. What is this?",
      "options": ["Underfitting", "Overfitting", "Regularisation", "Validation"],
      "answer": 1,
      "explain": "A model that fits the training data closely but fails on new data has learned noise. Underfitting is the opposite: poor fit even on the training data."
    },
    {
      "q": "In the ridge example, what is the weight when lambda is 5?",
      "options": ["2.071", "1.933", "1.526", "29"],
      "answer": 2,
      "explain": "The weight is 29 divided by (14 + 5), which is 29 / 19 = 1.526. The value 29 is the numerator, which is not the weight."
    },
    {
      "q": "Why does a degree-9 polynomial on 10 points usually overfit?",
      "options": ["It has as many weights as points, so it can pass exactly through the noisy points", "Its loss function is not convex", "Degree 9 is always larger than the data", "It cannot compute a training error"],
      "answer": 0,
      "explain": "Ten weights can match ten points exactly, including their noise. The model then has nothing left to explain the true pattern."
    },
    {
      "q": "What does increasing lambda do to the weights?",
      "options": ["Grows them", "Sets them all to one", "Shrinks them toward zero", "Has no effect on training"],
      "answer": 2,
      "explain": "The penalty term grows with the squared weights, so a larger lambda pushes them toward zero. It does not set them to one, and it does change training, because the fit must trade error for smaller weights."
    }
  ]
}
```
