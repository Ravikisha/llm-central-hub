---
title: "Residual networks and skip connections"
summary: "A residual block adds its input back to its output, so each layer learns a correction and gradients keep a direct path backwards."
---

Adding layers should never make a network less able to fit its data, because the extra layers could copy what the smaller network already does. Yet very deep plain networks often did worse than shallower ones. A **residual network** fixes this with one small change: each block adds its input back onto its output. That single addition makes very deep networks trainable.

Start with the picture. Drag the orange point along the bottom track and watch the block. The orange point sets the input $x$. The orange arc is the **skip path**, which carries $x$ over the block unchanged. Pay attention to what happens when $x$ goes negative.

```p5
// @title Residual block: the skip path carries x past F
// @height 340
// @caption Drag the orange point along the bottom track. For negative x the block F switches off, yet y still equals x, because the skip path stays open.
function sketch(p, size) {
  var xv = 1.5;
  var W1 = 0.8;
  var W2 = 0.5;
  function F(v) { return v > 0 ? W2 * W1 * v : 0; }
  function slope(v) { return v > 0 ? 1 + W1 * W2 : 1; }
  function arrow(x1, y1, x2, y2) {
    p.stroke(20, 24, 31);
    p.strokeWeight(2);
    p.line(x1, y1, x2, y2);
    var a = Math.atan2(y2 - y1, x2 - x1);
    p.push();
    p.translate(x2, y2);
    p.rotate(a);
    p.fill(20, 24, 31);
    p.noStroke();
    p.triangle(0, 0, -9, -4, -9, 4);
    p.pop();
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      xv = p.constrain(p.map(p.mouseX, 40, p.width - 40, -2, 2), -2, 2);
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var W = p.width;
    var H = p.height;
    var yc = H * 0.5;
    var xin = W * 0.08;
    var boxX = W * 0.28;
    var boxW = W * 0.2;
    var sumX = W * 0.62;
    var outX = W * 0.9;
    var Fv = F(xv);
    var yv = xv + Fv;

    // skip path (identity)
    p.noFill();
    p.stroke(255, 79, 31);
    p.strokeWeight(3);
    p.bezier(xin, yc - 14, xin, yc - 90, sumX, yc - 90, sumX, yc - 18);
    arrow(sumX, yc - 40, sumX, yc - 17);
    p.noStroke();
    p.fill(255, 79, 31);
    p.textSize(13);
    p.textAlign(p.CENTER, p.CENTER);
    p.text("skip path: identity", W * 0.42, yc - 78);

    // main path
    arrow(xin + 12, yc, boxX, yc);
    p.stroke(36, 70, 216);
    p.strokeWeight(2);
    p.fill(250, 250, 251);
    p.rect(boxX, yc - 30, boxW, 60, 6);
    arrow(boxX + boxW, yc, sumX - 16, yc);
    p.stroke(20, 24, 31);
    p.fill(250, 250, 251);
    p.ellipse(sumX, yc, 30, 30);
    arrow(sumX + 15, yc, outX - 8, yc);

    // labels
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.CENTER, p.CENTER);
    p.text("F(x)", boxX + boxW / 2, yc - 10);
    p.text(Fv.toFixed(2), boxX + boxW / 2, yc + 10);
    p.text("+", sumX, yc);
    p.text("y", outX, yc - 14);
    p.text(yv.toFixed(2), outX, yc + 4);
    p.fill(20, 24, 31);
    p.ellipse(xin, yc, 10, 10);
    p.text("x", xin, yc + 18);

    // readout
    p.textAlign(p.LEFT, p.TOP);
    p.text("x = " + xv.toFixed(2), 12, 12);
    p.text("F(x) = w2 relu(w1 x) = " + Fv.toFixed(2), 12, 30);
    p.text("y = x + F(x) = " + yv.toFixed(2), 12, 48);
    p.text("slope dy/dx = " + slope(xv).toFixed(2), 12, 66);

    // track
    var trackY = H - 36;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(2);
    p.line(40, trackY, W - 40, trackY);
    var dotX = p.map(xv, -2, 2, 40, W - 40);
    p.noStroke();
    p.fill(255, 79, 31);
    p.ellipse(dotX, trackY, 16, 16);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.CENTER);
    p.text("drag x", W / 2, trackY - 16);
  };
}
```

## The degradation problem

Imagine a hypothetical 20-layer network that fits its data well. A 56-layer network built from the same kind of layers could copy those 20 layers and make the other 36 do nothing. It should therefore be no worse. Plain networks did not reliably reach that result. When researchers trained deeper plain networks, the training error went up, not just the test error. Overfitting would show low training error and high test error. Here the training error itself was higher, so the optimiser could not even find a good setting for the extra layers. This is the **degradation problem**.

## A block that learns a correction

A residual block takes an input $x$ and computes

$$
y = x + F(x)
$$

Here $x$ is the block input, $F(x)$ is a small stack of layers with its own weights, and $y$ is the block output. The block does not have to learn the whole output. It learns only the **correction** $F(x)$, the change to add to the input. If the best thing is to pass the input through unchanged, the block only has to push $F(x)$ towards zero. That is far easier than forcing a plain stack of layers to reproduce its input exactly.

Residual networks used this block to train image classifiers far deeper than before. The paper *Deep Residual Learning for Image Recognition* (2016) introduced the design. Vision backbones built on it became the default for many years, and the skip connection now appears in nearly every deep architecture.

## Why gradients keep flowing

The skip connection also changes the backward pass. Differentiate the block:

$$
\frac{\partial y}{\partial x} = I + \frac{\partial F}{\partial x}
$$

Here $\partial y / \partial x$ is how the output responds to the input, $I$ is the identity, which is simply 1 for a scalar, and $\partial F / \partial x$ is the slope of the layers. The identity term means that some of the gradient always passes straight back through the block. A plain block has only the second term. If those slopes are smaller than one, the product over many layers shrinks towards zero, and the early layers stop learning. The identity term gives the gradient a route that does not shrink on each step.

Where the activation sits matters too. In the original **post-activation** design, the ReLU comes after the addition, so the skip path passes through a nonlinearity at every block. In the **pre-activation** design, the normalisation and ReLU move inside the residual branch, so the skip path is a pure addition from input to output. Both designs work, but the pre-activation form is often preferred for very deep stacks.

## The worked example

Take a scalar block $y = x + w_2 \cdot \mathrm{relu}(w_1 x)$ with $w_1 = 0.8$ and $w_2 = 0.5$. Here $w_1$ and $w_2$ are the two weights, and $\mathrm{relu}(z)$ is $z$ when $z > 0$ and $0$ otherwise. Its slope is 1 for positive inputs and 0 for negative ones.

For a positive input, $x = 2$. The layer gives $\mathrm{relu}(0.8 \cdot 2) = 1.6$, so $y = 2 + 0.5 \cdot 1.6 = 2.8$. The slope is $\partial y / \partial x = 1 + w_2 w_1 = 1 + 0.4 = 1.4$.

For a negative input, $x = -1$. Now $w_1 x = -0.8$, the ReLU outputs 0, and $y = -1$. The layer contributes nothing, but the identity still contributes its 1. The slope is $\partial y / \partial x = 1$.

Now stack ten blocks with the same weights, and compare with ten **plain** blocks, where $y = w_2 \cdot \mathrm{relu}(w_1 x)$ with no skip. At $x = 2$, every residual block multiplies the gradient by 1.4, so the total is $1.4^{10} \approx 28.925$. Each plain block multiplies by $w_1 w_2 = 0.4$, so the total is $0.4^{10} \approx 0.000105$. The plain stack has shrunk the signal to almost nothing.

At $x = -1$ the difference is starker. Every residual block has slope 1, so the gradient is 1 through all ten. Every plain block has slope 0, so the gradient is 0. These weights were chosen to make the arithmetic easy. The residual gradient grows here because $1.4 > 1$. The point is the floor: each residual block keeps a slope of at least 1 from the identity path, while the plain stack has no such floor.

The code below reproduces these numbers and checks the slopes with a finite-difference estimate.

## Try it

```python
def relu(z):
    return max(0.0, z)

w1, w2 = 0.8, 0.5

def block(x):                 # residual: y = x + w2 * relu(w1 * x)
    return x + w2 * relu(w1 * x)

def plain(x):                 # plain: y = w2 * relu(w1 * x), no skip
    return w2 * relu(w1 * x)

def stack(f, x, n=10):
    for _ in range(n):
        x = f(x)
    return x

def slope(f, x, eps=1e-6):    # numerical dy/dx
    return (f(x + eps) - f(x - eps)) / (2 * eps)

for x in [2.0, -1.0]:
    print("x =", x, "block y =", round(block(x), 3), "dy/dx =", round(slope(block, x), 3))

for x in [2.0, -1.0]:
    res_grad = slope(lambda v: stack(block, v), x)
    plain_grad = slope(lambda v: stack(plain, v), x)
    print("x =", x, "| 10 residual blocks: grad =", round(res_grad, 3),
          "| 10 plain blocks: grad =", float(f"{plain_grad:.3e}"))

print("residual output at x = 2:", round(stack(block, 2.0), 3))
print("plain output at x = 2:", float(f"{stack(plain, 2.0):.3e}"))

assert abs(slope(lambda v: stack(block, v), 2.0) - 1.4 ** 10) < 1e-3
assert abs(slope(lambda v: stack(plain, v), 2.0) - 0.4 ** 10) < 1e-8
print("1.4^10 =", round(1.4 ** 10, 3), " 0.4^10 =", float(f"{0.4 ** 10:.3e}"))
```

## Where this shows up in LLMs

Modern transformer language models wrap every attention layer and every feedforward layer in a residual connection. Each sublayer adds its output to a running vector called the **residual stream**, so the vector keeps the token's information as it passes through dozens of layers. Gradients reach early layers through the same identity route you saw above. Without it, transformers with many layers would be very hard to train.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A plain 50-layer network has a higher training error than a 20-layer network built from the same kind of layers. What does this most directly show?",
      "options": [
        "The deeper network overfits its training set",
        "The deeper network has too few weights",
        "The optimiser struggles to train the deeper network, so the problem is not overfitting",
        "The 20-layer network was missing skip connections"
      ],
      "answer": 2,
      "explain": "Overfitting would show low training error and high test error. Here the training error itself is higher, which is the degradation problem: the optimiser cannot find a good setting for the extra layers. The tempting overfitting answer ignores that the training error is the thing that went up."
    },
    {
      "q": "In the block y = x + w2 * relu(w1 * x), with w1 = 0.8 and w2 = 0.5, what is dy/dx at x = -1?",
      "options": [
        "0",
        "0.4",
        "1.0",
        "1.4"
      ],
      "answer": 2,
      "explain": "At x = -1 the ReLU is inactive, so the layer slope is 0 and the identity term gives 1. The value 1.4 is the slope for positive inputs, where the ReLU is active and both terms add up."
    },
    {
      "q": "At x = -1, why does the residual stack keep a gradient of 1 through all ten blocks, while the plain stack gets 0?",
      "options": [
        "The residual weights are larger than the plain weights",
        "ReLU has slope 2 for negative inputs",
        "Ten blocks cancel each other out in the residual stack",
        "The skip path passes gradient through as an identity term, even when F is switched off"
      ],
      "answer": 3,
      "explain": "The residual derivative is I plus dF/dx, and the identity term survives even when dF/dx is zero. The plain block has no identity term, so its slope is zero and the product is zero. The weights are the same in both stacks, so they are not the cause."
    },
    {
      "q": "What does the pre-activation placement change compared with the post-activation design?",
      "options": [
        "Normalisation and ReLU sit inside the residual branch, so the skip path is a pure addition",
        "The skip path gets a ReLU after the addition",
        "The addition is removed from the block",
        "It only works for image models"
      ],
      "answer": 0,
      "explain": "In the pre-activation design, the skip path carries only the addition, so no nonlinearity reshapes the signal or the gradient on that path. The post-activation design puts a ReLU after the addition, which is the opposite of what the pre-activation design does."
    }
  ]
}
```
