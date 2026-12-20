---
title: "Activations and initialisation"
summary: "The activation function's slope decides whether gradients survive a deep stack, and the starting weights decide whether the signal survives the first pass."
---

Stack thirty layers of neurons and two things can go wrong before training even starts. The signal can fade to nearly zero by the output, or it can blow up into huge numbers. Both problems come from two choices you make on day one: the **activation function** that each neuron applies, and the **initial weights** the network starts with. This lesson covers both, because they interact.

The picture shows the four activation functions that matter most, together with their slopes. Drag the vertical marker across the plots and read the values at that point.

```p5
// @title Activation shapes and their slopes
// @height 340
// @caption Drag across the plots to move the marker. Watch where each slope (bottom plot) falls close to zero: that is where learning stalls.
function sketch(p, size) {
  var xm = 1.0, drag = false;
  function sig(x) { return 1 / (1 + Math.exp(-x)); }
  function gelu(x) { return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x))); }
  function dgelu(x) { var h = 1e-5; return (gelu(x + h) - gelu(x - h)) / (2 * h); }
  var fns = [
    { n: "sigmoid", f: sig, d: function (x) { var s = sig(x); return s * (1 - s); }, c: [36, 70, 216] },
    { n: "tanh", f: Math.tanh, d: function (x) { var t = Math.tanh(x); return 1 - t * t; }, c: [14, 140, 122] },
    { n: "ReLU", f: function (x) { return Math.max(0, x); }, d: function (x) { return x > 0 ? 1 : 0; }, c: [255, 79, 31] },
    { n: "GELU", f: gelu, d: dgelu, c: [110, 118, 129] }
  ];
  function X(x) { return 50 + (x + 3) / 6 * (p.width - 70); }
  function Y(v, top, bot, lo, hi) { return bot - (v - lo) / (hi - lo) * (bot - top); }
  function setFromMouse() {
    xm = Math.max(-3, Math.min(3, -3 + (p.mouseX - 50) / (p.width - 70) * 6));
  }
  function panel(top, bot, lo, hi, key, title) {
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(X(0), top, X(0), bot);
    p.line(50, Y(0, top, bot, lo, hi), p.width - 20, Y(0, top, bot, lo, hi));
    p.noFill();
    for (var k = 0; k < 4; k++) {
      var fn = fns[k];
      p.stroke(fn.c[0], fn.c[1], fn.c[2]); p.strokeWeight(2);
      p.beginShape();
      for (var x = -3; x <= 3; x += 0.05) p.vertex(X(x), Y(fn[key](x), top, bot, lo, hi));
      p.endShape();
    }
    p.stroke(20, 24, 31, 80); p.strokeWeight(1);
    p.line(X(xm), top, X(xm), bot);
    p.noStroke();
    for (var j = 0; j < 4; j++) {
      p.fill(fns[j].c[0], fns[j].c[1], fns[j].c[2]);
      p.circle(X(xm), Y(fns[j][key](xm), top, bot, lo, hi), 9);
    }
    p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text(title, 50, top - 20);
    for (var m = 0; m < 4; m++) {
      p.fill(fns[m].c[0], fns[m].c[1], fns[m].c[2]);
      p.text(fns[m].n, 200 + m * 84, top - 20);
    }
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { drag = true; setFromMouse(); };
  p.mouseDragged = function () { if (drag) setFromMouse(); };
  p.mouseReleased = function () { drag = false; };
  p.draw = function () {
    p.background(250, 250, 251);
    panel(40, 170, -1.2, 3.2, "f", "Activation f(x)");
    panel(212, 312, -0.2, 1.2, "d", "Slope f'(x)");
    p.noStroke(); p.fill(110, 118, 129); p.textSize(12); p.textAlign(p.LEFT, p.TOP);
    p.text("x = " + xm.toFixed(2) + ". Drag across the plots to move the marker.", 50, p.height - 16);
  };
}
```

## The idea

Every neuron applies an activation after its weighted sum. Without it, as the earlier lessons showed, the network is just one big linear map. The activation adds the bend, but it also sets the slope that gradients pass through during training. Those two jobs pull against each other.

The **sigmoid** squashes any input into the range from 0 to 1. Its slope is largest at zero and falls toward zero far out on either side. The **tanh** is a sigmoid rescaled to run from minus one to one, so its outputs are centred on zero, which helps the next layer. The **ReLU**, short for rectified linear unit, passes positive inputs through unchanged and returns zero for negatives. Its slope is exactly 1 for every positive input, which is why it became the default for deep networks. The **GELU** is a smooth version of ReLU: it weights the input by the probability that a standard normal variable is below it, so small negative values leak through a little. Transformers use it widely.

## The formulas

The sigmoid and its slope are

$$
\sigma(x) = \frac{1}{1 + e^{-x}}, \qquad \sigma'(x) = \sigma(x)\big(1 - \sigma(x)\big)
$$

where $\sigma'$ is the derivative, the slope at $x$. The tanh and its slope are

$$
\tanh(x), \qquad \frac{d}{dx}\tanh(x) = 1 - \tanh^2(x)
$$

The ReLU is $\max(0, x)$, with slope 1 when $x > 0$ and 0 when $x < 0$. GELU is $x\,\Phi(x)$, where $\Phi$ is the cumulative distribution function of the standard normal, and the code below uses its common tanh approximation.

## Vanishing gradients

Backpropagation multiplies one local slope per layer, as the backpropagation lesson showed. Take a deep sigmoid network. The sigmoid slope $\sigma'(x)$ peaks at $0.25$ when $x = 0$, and is smaller everywhere else. Each layer therefore shrinks the gradient by a factor of at least 4. After ten such layers the gradient is scaled by $0.25^{10}$, which is about $9.5 \times 10^{-7}$. The early layers receive almost no learning signal. This is the **vanishing gradient** problem.

ReLU avoids the shrinkage for active units, because its slope is 1. Its cost is the opposite failure: a unit whose input stays negative gets zero gradient forever, and it "dies". GELU and similar smooth functions keep a small slope on the negative side to reduce this.

## Initialisation

The initial weights set the scale of the signal. If each layer multiplies the signal by a factor a little above 1, the signal explodes. A little below 1, and it vanishes. Good initialisation keeps the variance of the activations roughly the same from layer to layer.

Two rules do this. **Xavier** (also called Glorot) initialisation draws weights with variance $\operatorname{Var}(w) = \dfrac{2}{n_{in} + n_{out}}$, and suits sigmoid and tanh. **He** initialisation uses variance $\operatorname{Var}(w) = \dfrac{2}{n_{in}}$, which compensates for ReLU zeroing half of its inputs, and suits ReLU. Here $n_{in}$ and $n_{out}$ are the number of inputs and outputs of the layer. The standard deviation is the square root of the variance.

## The worked example

Take a layer 256 neurons wide, so $n_{in} = n_{out} = 256$. The Xavier standard deviation is $\sqrt{2 / 512} = 0.0625$. The He standard deviation is $\sqrt{2 / 256} \approx 0.0884$.

Now push 512 random inputs through a ten-layer network and measure the spread (standard deviation) of the activations after each layer. Each layer uses a weight matrix drawn with the stated standard deviation, then applies the activation.

| Setup | Layer 1 | Layer 5 | Layer 10 |
|---|---|---|---|
| Sigmoid, Xavier scale | 0.2085 | 0.1223 | 0.1187 |
| ReLU, scale $1/\sqrt{n}$ (too small) | 0.5846 | 0.1519 | 0.0277 |
| ReLU, He scale | 0.8267 | 0.8594 | 0.8872 |

The sigmoid spread settles near 0.12 and stops shrinking, because the signal sits in the flat part of the curve. The too-small ReLU setup loses more than 95 percent of its spread in ten layers. The He setup stays between 0.8 and 1.1 throughout. These are the numbers from the code below, which uses a fixed random seed so you can reproduce them.

## Try it

The activation values, their slopes, the $0.25^{10}$ calculation, and the depth experiment. Press **Run**.

```python
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def relu(x):
    return np.maximum(0, x)

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

xs = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
print("sigmoid:", np.round(sigmoid(xs), 4))
print("tanh:   ", np.round(np.tanh(xs), 4))
print("relu:   ", relu(xs))
print("gelu:   ", np.round(gelu(xs), 4))
print("sigmoid slope:", np.round(sigmoid(xs) * (1 - sigmoid(xs)), 4))

grid = np.linspace(-6, 6, 1201)
print("largest sigmoid slope:", round(float(np.max(sigmoid(grid) * (1 - sigmoid(grid)))), 4))
print("0.25 ** 10 =", f"{0.25 ** 10:.2e}")

def simulate(act, scale, depth=10, n=256):
    rng = np.random.default_rng(0)
    h = rng.standard_normal((512, n))
    stds = []
    for _ in range(depth):
        W = rng.standard_normal((n, n)) * scale(n)
        h = act(h @ W)
        stds.append(float(h.std()))
    return np.round(stds, 4)

print("sigmoid, Xavier:", simulate(sigmoid, lambda n: np.sqrt(2 / (n + n))))
print("relu, too small:", simulate(relu, lambda n: np.sqrt(1 / n)))
print("relu, He:", simulate(relu, lambda n: np.sqrt(2 / n)))
```

## Where this shows up in LLMs

Modern language models use GELU or a close relative, often in a gated form called SwiGLU, inside their feed-forward blocks. They also use careful initialisation scaled to layer width, because a model with dozens of layers would otherwise start with a signal that is already too large or too small to train.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the largest slope a sigmoid can have, and why does that cause trouble in deep networks?",
      "options": ["1, so gradients always grow", "0.25, so each layer shrinks the gradient", "0, so no learning happens at all", "0.5, so gradients are stable"],
      "answer": 1,
      "explain": "The sigmoid's slope peaks at 0.25 when x is 0. Multiplying many such factors together shrinks the gradient toward zero, the vanishing gradient problem. The tempting answer 0.5 is the sigmoid's output at zero, not its slope."
    },
    {
      "q": "Which initialisation rule suits a ReLU network?",
      "options": ["Variance 1, for every layer", "All weights set to zero", "Variance 2 divided by the number of inputs (He)", "Variance 2 divided by the sum of inputs and outputs (Xavier)"],
      "answer": 2,
      "explain": "He initialisation uses 2 divided by the number of inputs, which compensates for ReLU zeroing about half of its inputs. Xavier is tuned for sigmoid and tanh, and zero weights stop the network from learning."
    },
    {
      "q": "A ReLU unit receives only negative inputs during training. What happens to its gradient?",
      "options": ["It is 1, so it learns fastest", "It flips sign", "It becomes a sigmoid", "It is 0, so the unit stops learning"],
      "answer": 3,
      "explain": "The ReLU slope is 0 for negative inputs, so no gradient reaches the unit's weights. This is the dying ReLU problem, and it is why smoother functions such as GELU keep a small slope on the negative side."
    },
    {
      "q": "Four sigmoid layers each have slope 0.25 at their best point. What is the largest possible scaling of the gradient through them?",
      "options": ["0.0039", "0.25", "1", "0.0625"],
      "answer": 0,
      "explain": "0.25 to the power of 4 is 0.25 times 0.25 times 0.25 times 0.25, which is 0.00390625. The tempting 0.0625 is 0.25 squared, which only covers two layers."
    }
  ]
}
```
