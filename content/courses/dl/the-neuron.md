---
title: "The neuron"
summary: "A neuron multiplies its inputs by weights, adds a bias, and squashes the result. Every deep network is built from this one step, repeated."
---

A neural network is a pile of very simple calculators. Each calculator takes a few numbers in, combines them, and passes one number out. The smallest such calculator is the **neuron**, and the whole field of deep learning is what you get when you wire many of them together and tune their settings from data.

Each setting in the neuron is a number you can change. Drag a slider and watch what happens to the output.

```p5
// @title One neuron: weighted sum, then sigmoid
// @height 340
// @caption Drag any slider on the left. The orange dot is the neuron's output a. Moving a slider slides the dot along the curve.
function sketch(p, size) {
  var names = ["x1", "x2", "w1", "w2", "b"];
  var lo = [-2, -2, -2, -2, -3];
  var hi = [2, 2, 2, 2, 3];
  var val = [1.0, 2.0, 0.5, -0.25, 0.1];
  var active = -1;
  function sx() { return 70; }
  function sw() { return Math.max(120, p.width * 0.36 - 90); }
  function rowY(i) { return 64 + i * 50; }
  function setFromMouse(i) {
    var t = (p.mouseX - sx()) / sw();
    t = Math.max(0, Math.min(1, t));
    val[i] = lo[i] + t * (hi[i] - lo[i]);
  }
  function sig(z) { return 1 / (1 + Math.exp(-z)); }
  function gx(z) { return p.width * 0.58 + (z + 6) / 12 * (p.width * 0.4 - 20); }
  function gy(a) { return p.height - 50 - a * (p.height - 100); }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () {
    for (var i = 0; i < 5; i++) {
      if (Math.abs(p.mouseY - rowY(i)) < 18 && p.mouseX >= sx() - 10 && p.mouseX <= sx() + sw() + 10) {
        active = i; setFromMouse(i); return;
      }
    }
  };
  p.mouseDragged = function () { if (active >= 0) setFromMouse(active); };
  p.mouseReleased = function () { active = -1; };
  p.draw = function () {
    p.background(250, 250, 251);
    var z = val[0] * val[2] + val[1] * val[3] + val[4];
    var a = sig(z);
    // sliders
    p.textSize(13); p.textAlign(p.LEFT, p.CENTER);
    for (var i = 0; i < 5; i++) {
      var y = rowY(i), t = (val[i] - lo[i]) / (hi[i] - lo[i]);
      p.noStroke(); p.fill(20, 24, 31); p.text(names[i], 14, y);
      p.stroke(20, 24, 31, 30); p.strokeWeight(3); p.line(sx(), y, sx() + sw(), y);
      p.noStroke(); p.fill(i < 2 ? 36 : 255, i < 2 ? 70 : 79, i < 2 ? 216 : 31);
      p.circle(sx() + t * sw(), y, 14);
      p.fill(110, 118, 129); p.text(val[i].toFixed(2), sx() + sw() + 16, y);
    }
    // curve and axes
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(gx(0), gy(0), gx(0), gy(1));
    p.line(gx(-6), gy(0.5), gx(6), gy(0.5));
    p.stroke(36, 70, 216); p.strokeWeight(2); p.noFill();
    p.beginShape();
    for (var zz = -6; zz <= 6; zz += 0.1) p.vertex(gx(zz), gy(sig(zz)));
    p.endShape();
    // output point
    p.noStroke(); p.fill(255, 79, 31); p.circle(gx(Math.max(-6, Math.min(6, z))), gy(a), 12);
    p.fill(110, 118, 129); p.textAlign(p.CENTER, p.TOP); p.textSize(12);
    p.text("z (weighted sum)", gx(0), gy(0) + 8);
    p.textAlign(p.LEFT, p.CENTER); p.textSize(14); p.fill(20, 24, 31);
    p.text("z = " + z.toFixed(3), p.width * 0.58, 30);
    p.text("a = sigmoid(z) = " + a.toFixed(3), p.width * 0.58, 52);
  };
}
```

## The idea

A neuron does two things. First it takes a **weighted sum** of its inputs. Each input $x_i$ gets a **weight** $w_i$, which says how much that input matters and in which direction. A positive weight pushes the output up when the input grows, and a negative weight pushes it down. The neuron adds a **bias** $b$, a single number that shifts the total regardless of the inputs.

Second, the neuron passes that total through an **activation function**. The total can be any real number, from very negative to very positive. Real neurons fire or stay quiet, so the activation squashes the total into a bounded range. The sigmoid is the classic choice: it turns any total into a value between 0 and 1.

In the picture, the two blue sliders are the inputs $x_1$ and $x_2$. The orange sliders $w_1$, $w_2$ and $b$ are the settings the network learns. Notice that the output depends on the whole sum, not on each input alone. Drag $w_1$ to zero and the first input stops mattering entirely.

## The formula

The weighted sum with bias, for two inputs, is

$$
z = w_1 x_1 + w_2 x_2 + b
$$

where $x_1$ and $x_2$ are the inputs, $w_1$ and $w_2$ are their weights, $b$ is the bias, and $z$ is the **pre-activation**, the total before squashing. The output is

$$
a = \sigma(z) = \frac{1}{1 + e^{-z}}
$$

where $\sigma$ is the sigmoid function and $a$ is the neuron's **activation**, the number it passes to the next layer. Written with a dot product, the weighted sum is $z = \mathbf{w}\cdot\mathbf{x} + b$, which is the operation from the vectors lesson.

## The worked example

Take inputs $x_1 = 1.0$ and $x_2 = 2.0$, weights $w_1 = 0.5$ and $w_2 = -0.25$, and bias $b = 0.1$. Work through it one piece at a time.

| Step | Calculation | Result |
|---|---|---|
| First product | $0.5 \times 1.0$ | $0.5$ |
| Second product | $-0.25 \times 2.0$ | $-0.5$ |
| Add the bias | $0.5 + (-0.5) + 0.1$ | $z = 0.1$ |
| Sigmoid | $1 / (1 + e^{-0.1}) = 1 / 1.9048$ | $a \approx 0.525$ |

The neuron outputs about 0.525. Notice that the second input, the 2.0, is pushed down by its negative weight, so the two products cancel almost exactly. The bias is the only thing that keeps the total above zero.

Geometrically, the equation $w_1 x_1 + w_2 x_2 + b = 0$ draws a straight line across the $(x_1, x_2)$ plane. On that line, $z = 0$ and the sigmoid sits at its midpoint, $0.5$. Points on one side yield outputs above $0.5$, and points on the other side yield outputs below $0.5$. Moving the bias shifts the line without rotating it, while changing the weights rotates the line and controls how steeply the sigmoid transitions from 0 to 1.

Extreme values of $z$ behave differently from values near zero. When $z = 5$, the sigmoid reaches $0.993$; when $z = -5$, it falls to $0.007$. In both tails the curve is nearly flat, so changing $z$ barely alters the output. That saturation keeps the output bounded, though later lessons show why flat tails slow down learning when neurons are stacked deep.

## Try it

Compute the same neuron in Python. Press **Run**.

```python
import numpy as np

x = np.array([1.0, 2.0])    # inputs
w = np.array([0.5, -0.25])  # weights
b = 0.1                     # bias

z = w @ x + b                  # weighted sum plus bias
a = 1 / (1 + np.exp(-z))       # sigmoid activation

print("z:", round(z, 3))
print("a:", round(a, 3))

# With z = 0 the sigmoid sits exactly at 0.5.
print("sigmoid(0):", round(1 / (1 + np.exp(0)), 3))
print("sigmoid(5):", round(1 / (1 + np.exp(-5)), 3))
print("sigmoid(-5):", round(1 / (1 + np.exp(5)), 3))
```

## Where this shows up in LLMs

A transformer is mostly weighted sums. Each attention head and each feed-forward block multiplies its input by a large weight matrix, adds a bias, and applies a non-linearity. The matrix multiply is just many neurons computed side by side, and the same weighted-sum pattern appears in every layer of a large language model.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "With inputs x = [1, 2], weights w = [0.5, -0.25] and bias b = 0.1, what is the weighted sum z?",
      "options": ["0.5", "0.6", "0.1", "-0.4"],
      "answer": 2,
      "explain": "0.5 times 1 is 0.5, and -0.25 times 2 is -0.5. Adding the bias 0.1 gives 0.1. The tempting 0.5 comes from forgetting the second input and the bias."
    },
    {
      "q": "What does the bias b do in a neuron?",
      "options": ["It multiplies every input", "It shifts the point where the neuron switches on", "It sets the learning rate", "It makes the neuron linear"],
      "answer": 1,
      "explain": "The bias adds a fixed amount to the weighted sum, so the neuron can produce a high output even when its inputs are zero. It moves the threshold, and it does not scale inputs."
    },
    {
      "q": "What is the sigmoid of z = 0?",
      "options": ["0", "1", "-0.5", "0.5"],
      "answer": 3,
      "explain": "The sigmoid is 1 divided by (1 + e to the power of 0), which is 1 divided by 2. The output 0.5 is the midpoint of its curve."
    },
    {
      "q": "Why does a network need an activation function between layers?",
      "options": ["Without one, stacked weighted sums collapse into a single weighted sum", "It makes the weights bigger", "It removes the need for a bias", "It stores the training data"],
      "answer": 0,
      "explain": "A weighted sum of weighted sums is still a weighted sum, so ten linear layers act like one. The non-linearity is what lets depth add new shapes to what the network can represent."
    }
  ]
}
```
