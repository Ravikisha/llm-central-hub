---
title: "Depthwise and dilated convolutions"
summary: "Depthwise separable convolutions cut parameters by separating spatial and channel mixing, while dilated convolutions expand the receptive field without downsampling."
---

Standard convolutions spend a lot of compute doing two jobs at once: combining neighbouring pixels across space and mixing all input channels together. They also see only a small local window unless you stack many layers or shrink the resolution with pooling. Depthwise separable convolutions and dilated convolutions solve those two bottlenecks separately.

Click the button pills in the sketch below to switch between fixed dilation (`[1, 1, 1]`) and exponential dilation (`[1, 2, 4]`) across three causal layers of kernel size 3. Watch how many earlier input positions feed into the rightmost output cell without adding a single extra weight.

```p5
// @title Causal receptive field with dilated convolutions
// @height 330
// @caption Click either mode button to compare fixed and exponential dilations.
function sketch(p, size) {
  var expMode = true;
  var nPos = 15;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () {
    if (p.mouseX < 0 || p.mouseX > p.width || p.mouseY < 0 || p.mouseY > p.height) { return; }
    if (p.mouseY >= 10 && p.mouseY <= 42) {
      if (p.mouseX >= 18 && p.mouseX <= 178) { expMode = false; }
      if (p.mouseX >= 190 && p.mouseX <= 380) { expMode = true; }
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var dils = expMode ? [1, 2, 4] : [1, 1, 1];
    var active = [[], [], [], []];
    active[3] = [nPos - 1];
    for (var l = 2; l >= 0; l--) {
      var seen = {};
      var d = dils[l];
      for (var a = 0; a < active[l + 1].length; a++) {
        var t = active[l + 1][a];
        for (var j = 0; j < 3; j++) {
          var idx = t - d * j;
          if (idx >= 0) { seen[idx] = true; }
        }
      }
      var list = [];
      for (var k in seen) { if (seen.hasOwnProperty(k)) { list.push(parseInt(k, 10)); } }
      active[l] = list;
    }

    p.textSize(13);
    p.strokeWeight(1.5);
    p.stroke(expMode ? p.color(20, 24, 31, 30) : p.color(36, 70, 216));
    p.fill(expMode ? p.color(250, 250, 251) : p.color(36, 70, 216));
    p.rect(18, 12, 160, 28, 6);
    p.noStroke();
    p.fill(expMode ? p.color(20, 24, 31) : p.color(250, 250, 251));
    p.textAlign(p.CENTER, p.CENTER);
    p.text("Fixed [1, 1, 1]", 98, 26);

    p.stroke(expMode ? p.color(36, 70, 216) : p.color(20, 24, 31, 30));
    p.fill(expMode ? p.color(36, 70, 216) : p.color(250, 250, 251));
    p.rect(190, 12, 190, 28, 6);
    p.noStroke();
    p.fill(expMode ? p.color(250, 250, 251) : p.color(20, 24, 31));
    p.text("Exponential [1, 2, 4]", 285, 26);

    var L = 72, R = p.width - 28, T = 72, B = p.height - 54;
    function X(i) { return L + (i / (nPos - 1)) * (R - L); }
    function Y(layer) { return B - (layer / 3) * (B - T); }

    // Draw edges from layer l+1 back to layer l
    p.strokeWeight(1.2);
    for (l = 2; l >= 0; l--) {
      d = dils[l];
      for (a = 0; a < active[l + 1].length; a++) {
        t = active[l + 1][a];
        for (j = 0; j < 3; j++) {
          idx = t - d * j;
          if (idx >= 0) {
            p.stroke(l === 0 ? p.color(255, 79, 31) : p.color(20, 24, 31, 30));
            p.line(X(t), Y(l + 1), X(idx), Y(l));
          }
        }
      }
    }

    var labels = ["Input", "L1 (d=" + dils[0] + ")", "L2 (d=" + dils[1] + ")", "Out (d=" + dils[2] + ")"];
    for (var layer = 0; layer <= 3; layer++) {
      var map = {};
      for (var m = 0; m < active[layer].length; m++) { map[active[layer][m]] = true; }
      for (var i = 0; i < nPos; i++) {
        var on = !!map[i];
        p.stroke(20, 24, 31, 30);
        p.strokeWeight(1);
        if (layer === 3 && i === nPos - 1) { p.fill(36, 70, 216); }
        else if (on && layer === 0) { p.fill(255, 79, 31); }
        else if (on) { p.fill(14, 140, 122); }
        else { p.fill(250, 250, 251); }
        p.circle(X(i), Y(layer), on ? 14 : 9);
      }
      p.noStroke();
      p.fill(110, 118, 129);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(labels[layer], L - 10, Y(layer));
    }

    var rf = 1 + 2 * (dils[0] + dils[1] + dils[2]);
    p.fill(20, 24, 31);
    p.textAlign(p.CENTER, p.TOP);
    p.text("Receptive field width R = " + rf + " positions  (blue: target, orange: covered inputs)", (L + R) / 2, B + 22);
  };
}
```

## The idea

A **depthwise separable convolution** factors a standard $k \times k$ convolution into two cheaper steps:

1. **Depthwise convolution.** Apply one $k \times k$ filter per input channel independently, mixing across space without combining channels.
2. **Pointwise convolution.** Apply a $1 \times 1$ convolution at each position, mixing across channels without looking at neighbours.

Because the spatial and channel steps no longer multiply together inside one giant tensor, both parameter count and multiply-add operations (MACs) drop sharply.

A **dilated convolution** (also called an atrous convolution) keeps the same small number of weights, such as $k = 3$, and inserts gaps between the sampled positions. A dilation rate $d = 1$ reads adjacent inputs. A dilation rate $d = 2$ skips one step between taps, and $d = 4$ skips three steps. When stacked with exponentially doubling dilations ($1, 2, 4, 8, \dots$), the receptive field grows exponentially with depth while keeping full sequence resolution.

## The formulas

For a 2D convolution with kernel size $k \times k$, $C_{\text{in}}$ input channels, and $C_{\text{out}}$ output channels (excluding biases):

$$
\frac{P_{\text{sep}}}{P_{\text{std}}} = \frac{k^2 C_{\text{in}} + C_{\text{in}} C_{\text{out}}}{k^2 C_{\text{in}} C_{\text{out}}} = \frac{1}{C_{\text{out}}} + \frac{1}{k^2}
$$

Here $P_{\text{std}}$ is the standard parameter count and $P_{\text{sep}}$ is the depthwise-plus-pointwise total. Because every output location performs one multiply-add per weight, MACs shrink by the same ratio.

For a causal 1D dilated convolution with kernel $w$ of length $k$ and dilation $d$:

$$
(x *_d w)[t] = \sum_{j=0}^{k-1} w[j] \, x[t - d \cdot j]
$$

Stacking $L$ layers with kernel size $k$ and dilations $d_1, \dots, d_L$ gives a receptive field width of:

$$
R = 1 + (k - 1) \sum_{l=1}^{L} d_l
$$

## The worked example

**Depthwise separable savings.** Take an illustrative layer with $k = 3$, $C_{\text{in}} = 32$, $C_{\text{out}} = 64$, and a $16 \times 16$ output grid:

| Layer type | Parameters | MACs ($16 \times 16$ output) |
|---|---|---|
| Standard $3 \times 3$ | $18{,}432$ | $4{,}718{,}592$ |
| Depthwise $3 \times 3$ | $288$ | $73{,}728$ |
| Pointwise $1 \times 1$ | $2{,}048$ | $524{,}288$ |
| Separable total | $2{,}336$ | $598{,}016$ |

The ratio is $2{,}336 / 18{,}432 = 0.127$ (matching $1/64 + 1/9 = 0.127$), making the separable layer 7.89 times smaller in both parameters and compute.

**Causal 1D dilated convolution.** Take input $x = [1, 2, 0, 3, 4, 1, 2, 6, 4]$ and kernel $w = [0.5, -1.0, 0.5]$ evaluated at $t = 8$:

- At $d = 1$, indices are $[8, 7, 6]$ with values $[4.0, 6.0, 2.0]$, giving $0.5(4) - 1.0(6) + 0.5(2) = -3.000$.
- At $d = 2$, indices are $[8, 6, 4]$ with values $[4.0, 2.0, 4.0]$, giving $0.5(4) - 1.0(2) + 0.5(4) = 2.000$.
- At $d = 4$, indices are $[8, 4, 0]$ with values $[4.0, 4.0, 1.0]$, giving $0.5(4) - 1.0(4) + 0.5(1) = -1.500$.

Across 4 stacked causal layers of kernel size $k = 3$, fixed dilations $[1, 1, 1, 1]$ reach a receptive field of $R = 1 + 2(4) = 9$, while exponential dilations $[1, 2, 4, 8]$ reach $R = 1 + 2(15) = 31$ with the same parameter count.

## Code

This script reproduces the parameter savings, MAC counts, dilated outputs, and receptive fields.

```python
import numpy as np

k, c_in, c_out, h_out, w_out = 3, 32, 64, 16, 16
std_params = (k * k) * c_in * c_out
dw_params = (k * k) * c_in
pw_params = c_in * c_out
sep_params = dw_params + pw_params
ratio = sep_params / std_params
print("params std/dw/pw/sep:", std_params, dw_params, pw_params, sep_params)
print("ratio:", round(ratio, 3), "speedup:", round(1.0 / ratio, 2))
print("MACs std/sep:", std_params * h_out * w_out, sep_params * h_out * w_out)

x = np.array([1.0, 2.0, 0.0, 3.0, 4.0, 1.0, 2.0, 6.0, 4.0])
w = np.array([0.5, -1.0, 0.5])
t = 8
for d in (1, 2, 4):
    idxs = [t - d * j for j in range(len(w))]
    vals = [float(x[i]) for i in idxs]
    print(f"d={d}: idx={idxs}, x={vals}, out={round(float(np.dot(w, vals)), 3)}")

for name, dils in [("fixed", [1, 1, 1, 1]), ("exponential", [1, 2, 4, 8])]:
    print(name, "R =", 1 + (k - 1) * sum(dils))
```

## Where this shows up in LLMs

Multimodal LLMs often rely on efficient vision and audio encoders built with depthwise separable convolutions to convert raw pixels or waveforms into tokens cheaply. Inside modern text backbones, short causal depthwise 1D convolutions sit inside gated linear and state-space blocks to capture local n-gram context right before long-range mixing, while dilated convolutions remain the textbook non-attention method for widening context without shrinking sequence length.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In a depthwise separable convolution, what does the 1x1 pointwise step do?",
      "options": [
        "Mixes information across channels at each spatial position",
        "Expands the spatial receptive field to the full image",
        "Downsamples height and width by a factor of two",
        "Replaces the nonlinear activation function"
      ],
      "answer": 0,
      "explain": "The depthwise stage handles spatial mixing inside each channel separately, and the 1x1 pointwise stage combines channels at each position without looking at neighbours."
    },
    {
      "q": "With k = 3, C_in = 32, and C_out = 64 (no bias), approximately how large is the separable layer compared with a standard convolution?",
      "options": [
        "Half the size (0.500)",
        "About one-eighth the size (0.127)",
        "The same size (1.000)",
        "One-thirty-second the size (0.031)"
      ],
      "answer": 1,
      "explain": "1/64 + 1/9 = 0.127, giving 2,336 parameters versus 18,432 (7.89x smaller)."
    },
    {
      "q": "For a 1D causal convolution with k = 3, what is the receptive field after 4 layers with dilations [1, 2, 4, 8]?",
      "options": [
        "9",
        "15",
        "31",
        "63"
      ],
      "answer": 2,
      "explain": "Using R = 1 + (k - 1) * sum(d_l) gives 1 + 2 * (1 + 2 + 4 + 8) = 31. The value 9 is for fixed dilations [1, 1, 1, 1]."
    },
    {
      "q": "Why does increasing the dilation rate d widen the receptive field without adding parameters?",
      "options": [
        "It adds extra hidden channels inside every filter",
        "It concatenates multiple pooling layers automatically",
        "It removes every second layer from the network",
        "It spaces the same k filter taps farther apart across the input"
      ],
      "answer": 3,
      "explain": "A kernel of length 3 still stores exactly 3 weights; dilation only changes the stride between the indices it reads."
    }
  ]
}
```
