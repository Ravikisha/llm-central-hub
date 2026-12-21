---
title: "Linear regression"
summary: "Fit a straight line by making the total squared distance from the points as small as possible, then check the result by hand."
---

A house with more floor area usually sells for more. Given a few pairs of size and price, you want a rule that predicts the price of a house you have not seen. **Linear regression** finds the straight line that does this best.

## Fit the line by dragging

Drag the orange handles at the two ends of the line. The dark points are fixed. Each orange square is the **squared error** of one point: the area of the square whose side is the vertical gap between the point and the line. Watch the total in the corner. Press **b** with the pointer over the sketch to snap to the best line, and compare its total with the total you reached.

```p5
// @title Drag the line, watch the squares
// @height 340
// @caption Drag the orange handles to move the line. Press b to snap to the least-squares line. Each orange square is one point's squared error.
function sketch(p, size) {
  var pts = [[1, 2], [2, 3], [3, 5], [4, 4]];
  var yL = 0.5, yR = 5.5, drag = null;
  function X(x) { return 60 + x * (p.width - 120) / 5; }
  function Y(y) { return p.height - 50 - y * (p.height - 90) / 6; }
  function lineY(x) { return yL + (yR - yL) * x / 5; }
  function sse() {
    var s = 0;
    for (var i = 0; i < pts.length; i++) { var r = pts[i][1] - lineY(pts[i][0]); s += r * r; }
    return s;
  }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mousePressed = function () {
    if (Math.hypot(p.mouseX - X(0), p.mouseY - Y(yL)) < 22) drag = "L";
    else if (Math.hypot(p.mouseX - X(5), p.mouseY - Y(yR)) < 22) drag = "R";
  };
  p.mouseDragged = function () {
    var y = (p.height - 50 - p.mouseY) * 6 / (p.height - 90);
    y = Math.max(-1, Math.min(7, y));
    if (drag === "L") yL = y;
    if (drag === "R") yR = y;
  };
  p.mouseReleased = function () { drag = null; };
  p.keyPressed = function () {
    if (p.mouseX < 0 || p.mouseX > p.width || p.mouseY < 0 || p.mouseY > p.height) return;
    if (p.key === "b" || p.key === "B") { yL = 1.5; yR = 5.5; return false; }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(X(0), Y(0), X(5), Y(0));
    p.line(X(0), Y(0), X(0), Y(6));
    var s = (p.height - 90) / 6, i;
    p.noStroke(); p.fill(255, 79, 31, 80);
    for (i = 0; i < pts.length; i++) {
      var x = pts[i][0], y = pts[i][1], ph = lineY(x);
      var side = Math.abs(y - ph) * s;
      p.rect(X(x), Y(Math.max(y, ph)), side, side);
    }
    p.stroke(36, 70, 216); p.strokeWeight(3);
    p.line(X(0), Y(yL), X(5), Y(yR));
    p.noStroke(); p.fill(20, 24, 31);
    for (i = 0; i < pts.length; i++) p.circle(X(pts[i][0]), Y(pts[i][1]), 10);
    p.fill(255, 79, 31); p.circle(X(0), Y(yL), 16); p.circle(X(5), Y(yR), 16);
    p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("Squared error: " + sse().toFixed(2), 14, 12);
    p.fill(110, 118, 129);
    p.text("Line: y = " + yL.toFixed(2) + " + " + ((yR - yL) / 5).toFixed(2) + " x", 14, 30);
  };
}
```

## The idea

A straight line is written $\hat{y} = b + wx$. Here $x$ is the input (the size), $\hat{y}$ (read "y hat") is the prediction, $w$ is the **slope** (how much the prediction rises per unit of $x$), and $b$ is the **intercept** (the prediction when $x$ is zero).

For each point, the **residual** is the gap between the true value and the prediction: $r_i = y_i - \hat{y}_i$. Residuals can be positive or negative, so we square them before adding. Squaring stops the gaps cancelling out, and it punishes a big miss more than several small ones. The total is the loss:

$$
L(w, b) = \sum_{i=1}^{n} \bigl(y_i - (w x_i + b)\bigr)^2
$$

Here $n$ is the number of points, and the sum runs over all of them. **Least squares** means choosing $w$ and $b$ to make $L$ as small as possible. Taking the partial derivatives of $L$ with respect to $w$ and $b$ and setting both to zero gives a closed form for the answer, with $\bar{x}$ and $\bar{y}$ the means of the $x$ and $y$ values:

$$
w = \frac{\sum_i (x_i - \bar{x})(y_i - \bar{y})}{\sum_i (x_i - \bar{x})^2}, \qquad b = \bar{y} - w\,\bar{x}
$$

Read the slope formula as a ratio of two summaries. The numerator measures whether $x$ and $y$ rise together relative to their averages: positive when high $x$ pairs with high $y$, negative when they move in opposite directions, and zero when there is no linear trend. The denominator measures how spread out the $x$ values are. Dividing scales the trend into units of $y$ per unit of $x$. Notice also that when you plug $x = \bar{x}$ into the fitted line, you get $\hat{y} = b + w\bar{x} = \bar{y}$, so the least-squares line always passes through the centre of the data, $(\bar{x}, \bar{y})$.

When a model has many input features instead of one, the same least-squares rule still has an exact matrix solution, though inverting a large matrix becomes expensive. In those cases, fitting the line by stepping downhill against the gradient of $L$ reaches the same minimum without solving the matrix equation directly.

## Worked example

Four points: $(1, 2)$, $(2, 3)$, $(3, 5)$, $(4, 4)$.

1. The means are $\bar{x} = (1+2+3+4)/4 = 2.5$ and $\bar{y} = (2+3+5+4)/4 = 3.5$.
2. For each point, find the deviations from the means and their products:

| $x$ | $y$ | $x - 2.5$ | $y - 3.5$ | product | $(x - 2.5)^2$ |
| --- | --- | --- | --- | --- | --- |
| 1 | 2 | -1.5 | -1.5 | 2.25 | 2.25 |
| 2 | 3 | -0.5 | -0.5 | 0.25 | 0.25 |
| 3 | 5 | 0.5 | 1.5 | 0.75 | 0.25 |
| 4 | 4 | 1.5 | 0.5 | 0.75 | 2.25 |
| Total | | | | 4.0 | 5.0 |

3. The slope is $w = 4.0 / 5.0 = 0.8$.
4. The intercept is $b = 3.5 - 0.8 \times 2.5 = 3.5 - 2.0 = 1.5$. The line is $\hat{y} = 1.5 + 0.8x$.
5. Predict each point and square the residuals:

| $x$ | $y$ | $\hat{y}$ | residual | residual squared |
| --- | --- | --- | --- | --- |
| 1 | 2 | 2.3 | -0.3 | 0.09 |
| 2 | 3 | 3.1 | -0.1 | 0.01 |
| 3 | 5 | 3.9 | 1.1 | 1.21 |
| 4 | 4 | 4.7 | -0.7 | 0.49 |

The squared errors add to $0.09 + 0.01 + 1.21 + 0.49 = 1.80$. As a check, the residuals add to $-0.3 - 0.1 + 1.1 - 0.7 = 0$, as they must for a least-squares line.

6. Compare with the starting line in the sketch, $\hat{y} = 0.5 + 1.0x$. Its residuals are $0.5, 0.5, 1.5, -0.5$, with squares summing to $3.00$. The least-squares line gets $1.80$, so it is the better fit.

To use the fitted line on a new input, plug it in. At $x = 5$, the line predicts $\hat{y} = 1.5 + 0.8 \times 5 = 5.5$. Treat predictions far outside the training range with caution, because a relationship that looks linear between 1 and 4 may bend or flatten beyond it. Squared error also gives outliers strong influence: one point far from the trend can pull the fitted line noticeably toward it.

## Try it

The same calculation in numpy. Press **Run**.

```python
import numpy as np

x = np.array([1, 2, 3, 4], dtype=float)
y = np.array([2, 3, 5, 4], dtype=float)

xbar, ybar = x.mean(), y.mean()
slope = np.sum((x - xbar) * (y - ybar)) / np.sum((x - xbar) ** 2)
intercept = ybar - slope * xbar
pred = intercept + slope * x
sse = np.sum((y - pred) ** 2)

print("slope:", round(slope, 3))
print("intercept:", round(intercept, 3))
print("predictions:", np.round(pred, 3))
print("squared error:", round(sse, 3))

# numpy's built-in fit, as a check. It returns [slope, intercept].
print("polyfit check:", np.round(np.polyfit(x, y, 1), 3))
print("error of y = 0.5 + x:", round(np.sum((y - (0.5 + 1.0 * x)) ** 2), 3))
print("prediction at x = 5:", round(intercept + slope * 5.0, 3))
```

## Where this shows up in LLMs

The idea of minimising a squared error by adjusting parameters is the core of training. Linear regression can be solved with a formula, but a neural network has millions of parameters and no formula. Instead it moves the parameters step by step against the gradient of the loss, which is the gradient-descent idea from the Maths course.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, what is the slope of the least-squares line?",
      "options": ["0.8", "0.5", "1.5", "2.0"],
      "answer": 0,
      "explain": "The slope is 4.0 divided by 5.0, which is 0.8. The 1.5 is the intercept, not the slope."
    },
    {
      "q": "Why are the residuals squared before they are added?",
      "options": ["Squares are always whole numbers", "Squaring makes the line pass through every point", "It makes the intercept zero", "Positive and negative gaps would cancel, so a bad line could score zero"],
      "answer": 3,
      "explain": "Without squaring, the positive and negative residuals of a poor line can add to zero. Squaring also makes big misses count more than several small ones."
    },
    {
      "q": "Using the worked example, what is the squared error of the line y = 1 + x?",
      "options": ["0", "1.8", "2.0", "3.0"],
      "answer": 2,
      "explain": "The predictions are 2, 3, 4 and 5, so the residuals are 0, 0, 1 and -1. Their squares add to 2. The least-squares line does better, at 1.8."
    },
    {
      "q": "What does the intercept b mean?",
      "options": ["The slope of the line", "The predicted value when x is zero", "The average residual", "The number of points"],
      "answer": 1,
      "explain": "The intercept is where the line crosses the vertical axis, which is the prediction at x = 0. Its average residual is zero for a least-squares line, which is a different quantity."
    }
  ]
}
```
