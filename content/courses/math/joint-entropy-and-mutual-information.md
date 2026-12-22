---
title: "Joint entropy, conditional entropy and mutual information"
summary: "Joint and conditional entropy split uncertainty across variables, mutual information measures shared bits, and the data processing inequality bounds what pipelines keep."
---

In [Information and entropy](/courses/math/information-and-entropy), a single random variable carries an average surprise called entropy. Real AI systems deal with many variables at once: an input prompt, a hidden representation, a retrieved passage, and a predicted token. To track how uncertainty splits across them and how much one tells you about another, you need joint entropy, conditional entropy, and mutual information.

## Picture uncertainty sharing

Drag left and right across the canvas to change the flip probability $e$ of a noisy binary channel. A fair bit $X$ enters the channel and exits as $Y$, flipped with probability $e$. The top bar represents $H(X)$, the bottom bar represents $H(Y)$, and the cobalt middle section is the **mutual information** $I(X; Y)$ they share. Watch it drop from 1 bit to 0 as noise rises to 0.5.

```p5
// @title How noise turns shared bits into separate uncertainty
// @height 340
// @caption Drag left and right to adjust channel noise e from 0 to 0.5.
function sketch(p, size) {
  var e = 0.1;
  function hBin(v) {
    if (v <= 0 || v >= 1) return 0;
    return -(v * Math.log(v) + (1 - v) * Math.log(1 - v)) / Math.LN2;
  }
  function update() {
    var margin = Math.max(24, p.width * 0.08);
    var t = (p.mouseX - margin) / (p.width - 2 * margin);
    e = Math.max(0, Math.min(0.5, t));
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { update(); };
  p.mouseDragged = function () { update(); };
  p.draw = function () {
    p.background(250, 250, 251);
    var pad = Math.max(24, p.width * 0.08);
    var span = p.width - 2 * pad;
    var hCond = hBin(e);
    var mi = 1 - hCond;
    var hJoint = 1 + hCond;
    var scale = span / 2;
    var x0 = pad + (span - hJoint * scale) / 2;
    var wCond = hCond * scale;
    var wMi = mi * scale;
    var topY = p.height * 0.30;
    var botY = p.height * 0.50;
    var barH = Math.max(28, p.height * 0.13);

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(pad, botY + barH + 22, p.width - pad, botY + barH + 22);

    p.noStroke();
    p.fill(255, 79, 31);
    if (wCond > 0.5) p.rect(x0, topY, wCond, barH);
    p.fill(36, 70, 216);
    if (wMi > 0.5) p.rect(x0 + wCond, topY, wMi, barH);

    p.fill(36, 70, 216);
    if (wMi > 0.5) p.rect(x0 + wCond, botY, wMi, barH);
    p.fill(14, 140, 122);
    if (wCond > 0.5) p.rect(x0 + wCond + wMi, botY, wCond, barH);

    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Noise e = " + e.toFixed(2), pad, 14);
    p.text("Joint H(X, Y) = " + hJoint.toFixed(3) + " bits", pad, 34);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("Shared I(X; Y) = " + mi.toFixed(3) + " bits", p.width - pad, 14);
    p.text("Each conditional = " + hCond.toFixed(3) + " bits", p.width - pad, 34);

    p.textAlign(p.LEFT, p.BOTTOM);
    p.fill(255, 79, 31);
    p.text("H(X|Y) only X", pad, p.height - 46);
    p.textAlign(p.CENTER, p.BOTTOM);
    p.fill(36, 70, 216);
    p.text("I(X; Y) shared", p.width / 2, p.height - 46);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.fill(14, 140, 122);
    p.text("H(Y|X) only Y", p.width - pad, p.height - 46);

    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    p.text("Total span is H(X, Y) = H(X|Y) + I(X; Y) + H(Y|X)", p.width / 2, botY + barH + 30);
    p.text("Noiseless (e = 0): full overlap. Pure noise (e = 0.5): no overlap.", p.width / 2, p.height - 22);
  };
}
```

At $e = 0$, the bars stack right on top of each other because $Y$ is an exact copy of $X$. At $e = 0.5$, $Y$ is independent of $X$, the cobalt overlap disappears, and the joint span reaches 2 bits. All sums below use base-2 logarithms (bits) and the convention $0 \log_2 0 = 0$.

## Joint entropy

For two discrete random variables $X$ and $Y$ with joint distribution $p(x, y)$, the **joint entropy** measures the total average surprise of observing the pair $(x, y)$ together:

$$
H(X, Y) = -\sum_{x, y} p(x, y) \log_2 p(x, y)
$$

Here $x$ and $y$ range over the finite alphabets of $X$ and $Y$. Joint entropy satisfies $\max(H(X), H(Y)) \le H(X, Y) \le H(X) + H(Y)$. Equality on the right holds if and only if $X$ and $Y$ are independent.

## Conditional entropy

Once you observe $Y = y$, the remaining uncertainty about $X$ is $H(X \mid Y = y) = -\sum_x p(x \mid y) \log_2 p(x \mid y)$. The **conditional entropy** $H(X \mid Y)$ averages that over all values of $Y$ with $p(y) > 0$:

$$
H(X \mid Y) = \sum_{y} p(y) H(X \mid Y = y) = -\sum_{x, y} p(x, y) \log_2 p(x \mid y)
$$

Here $p(x \mid y) = p(x, y) / p(y)$ is the conditional probability of $x$ given $y$. In general $H(X \mid Y) \ne H(Y \mid X)$. On average, conditioning never increases entropy: $0 \le H(X \mid Y) \le H(X)$, with equality on the right if and only if $X$ and $Y$ are independent.

## The chain rule of entropy

Because $p(x, y) = p(x) p(y \mid x)$, taking $-\log_2$ and averaging gives the **chain rule of entropy**:

$$
H(X, Y) = H(X) + H(Y \mid X) = H(Y) + H(X \mid Y)
$$

For any finite list of discrete random variables $X_1, \dots, X_n$, repeating the split gives

$$
H(X_1, \dots, X_n) = \sum_{i=1}^{n} H(X_i \mid X_1, \dots, X_{i-1})
$$

Autoregressive language models factor sequence probability the same way: total sequence surprise equals the sum of conditional next-token surprises.

## Mutual information

**Mutual information** $I(X; Y)$ measures how many bits knowing one variable tells you about the other. Equivalently, using the [KL divergence](/courses/math/kl-divergence-and-mle) between the joint distribution and the product of marginals:

$$
I(X; Y) = H(X) - H(X \mid Y) = H(Y) - H(Y \mid X) = D_{\mathrm{KL}}\!\left(P_{X,Y} \,\|\, P_X P_Y\right)
$$

Here $P_{X,Y}$ is the joint distribution and $P_X P_Y$ is the independent distribution with the same marginals $p(x)p(y)$. From the chain rule, $I(X; Y) = H(X) + H(Y) - H(X, Y)$. Unlike KL divergence, mutual information is symmetric: $I(X; Y) = I(Y; X)$. It is always non-negative, and equals zero if and only if $X$ and $Y$ are independent.

## Conditional mutual information

Given a third discrete variable $Y$, the **conditional mutual information** $I(X; Z \mid Y)$ measures what $Z$ still tells you about $X$ after $Y$ is already known:

$$
I(X; Z \mid Y) = H(X \mid Y) - H(X \mid Y, Z) = \sum_{y} p(y)\, D_{\mathrm{KL}}\!\left(P_{X,Z \mid Y=y} \,\|\, P_{X \mid Y=y} P_{Z \mid Y=y}\right)
$$

Here $H(X \mid Y, Z) = H(X, Y, Z) - H(Y, Z)$. It is always non-negative and equals zero if and only if $X$ and $Z$ are conditionally independent given $Y$.

Conditioning can either reduce or **increase** mutual information. Take two independent fair coins $X$ and $Y$, and let $Z = X \oplus Y$ (exclusive OR). Without knowing $Y$, $Z$ is a fair coin independent of $X$, so $I(X; Z) = 0$ bits. Once you know $Y$, $Z$ determines $X$ completely, so $I(X; Z \mid Y) = 1$ bit.

## Information gain

In supervised learning and decision trees, **information gain** is another name for mutual information between a target label $X$ and a feature or split $Y$:

$$
\mathrm{IG}(X; Y) = H(X) - H(X \mid Y) = I(X; Y)
$$

A split with higher information gain removes more label uncertainty on average. When building a tree, you greedily pick the feature that maximizes $\mathrm{IG}(X; Y)$ at each node.

## The data processing inequality

Suppose discrete random variables $X, Y, Z$ form a **Markov chain** $X \to Y \to Z$, meaning $p(x, y, z) = p(x)\, p(y \mid x)\, p(z \mid y)$ (equivalently, $I(X; Z \mid Y) = 0$). Then the **data processing inequality (DPI)** states:

$$
I(X; Z) \le I(X; Y) \quad \text{and} \quad I(X; Z) \le I(Y; Z)
$$

The proof follows directly from the chain rule for mutual information. Write $I(X; Y, Z) = I(X; Y) + I(X; Z \mid Y) = I(X; Z) + I(X; Y \mid Z)$. Since $X \to Y \to Z$ implies $I(X; Z \mid Y) = 0$ and non-negativity gives $I(X; Y \mid Z) \ge 0$, you get $I(X; Z) \le I(X; Y)$. The symmetric argument gives $I(X; Z) \le I(Y; Z)$. No deterministic or random post-processing of $Y$ alone can create new information about $X$.

## Worked example

Consider an illustrative Markov chain $X \to Y \to Z$: weather $X \in \{\text{rain}, \text{sun}\}$, sidewalk state $Y \in \{\text{wet}, \text{dry}\}$, and an umbrella decision $Z \in \{\text{umbrella}, \text{none}\}$ made using only $Y$.

Set $P(X = \text{rain}) = 0.4$ and $P(X = \text{sun}) = 0.6$. For $Y \mid X$, set $P(\text{wet} \mid \text{rain}) = 0.8$ and $P(\text{wet} \mid \text{sun}) = 0.1$. For $Z \mid Y$, set $P(\text{umbrella} \mid \text{wet}) = 0.9$ and $P(\text{umbrella} \mid \text{dry}) = 0.2$.

| Joint $(X, Y)$ | $Y = \text{wet}$ | $Y = \text{dry}$ | Marginal $P(X)$ |
|---|---|---|---|
| $X = \text{rain}$ | 0.32 | 0.08 | 0.40 |
| $X = \text{sun}$ | 0.06 | 0.54 | 0.60 |
| Marginal $P(Y)$ | 0.38 | 0.62 | 1.00 |

- **Marginal entropies.** $H(X) = 0.971$ bits and $H(Y) = 0.958$ bits.
- **Joint entropy.** Summing $-p \log_2 p$ over $(0.32, 0.08, 0.06, 0.54)$ gives $H(X, Y) = 1.541$ bits.
- **Conditional entropies.** $H(Y \mid X = \text{rain}) = 0.722$ and $H(Y \mid X = \text{sun}) = 0.469$, averaging to $H(Y \mid X) = 0.4(0.722) + 0.6(0.469) = 0.570$ bits. Flipping gives $H(X \mid Y) = 0.583$ bits.
- **Chain rule check.** $H(X) + H(Y \mid X) = 0.971 + 0.570 = 1.541$ bits, matching $H(Y) + H(X \mid Y) = 0.958 + 0.583 = 1.541$ bits.
- **Mutual information and information gain.** $I(X; Y) = \mathrm{IG}(X; Y) = 0.971 - 0.583 = 0.388$ bits. Checking $Y$ cuts weather uncertainty by 0.388 bits.
- **Three-variable chain rule and DPI.** Adding $Z$ gives $H(Z \mid Y) = 0.626$ bits and $H(X, Y, Z) = 2.167$ bits ($= 0.971 + 0.570 + 0.626$). Conditional mutual information $I(X; Z \mid Y) = 0.000$ bits. Meanwhile $I(X; Z) = 0.174$ bits and $I(Y; Z) = 0.371$ bits, confirming $0.174 \le 0.388$ and $0.174 \le 0.371$: the noisy decision loses 0.214 bits about $X$.

## Try it in Python

This reproduces every number above and verifies the XOR synergy contrast.

```python
import numpy as np

def H_bits(p):
    p = np.asarray(p, dtype=float).ravel()
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))

def kl_bits(p, q):
    p = np.asarray(p, dtype=float).ravel()
    q = np.asarray(q, dtype=float).ravel()
    m = p > 0
    return float(np.sum(p[m] * np.log2(p[m] / q[m])))

px = np.array([0.4, 0.6])
py_x = np.array([[0.8, 0.2], [0.1, 0.9]])
pz_y = np.array([[0.9, 0.1], [0.2, 0.8]])

pxy = px[:, None] * py_x
py = pxy.sum(axis=0)
pxyz = pxy[:, :, None] * pz_y[None, :, :]
pxz = pxyz.sum(axis=1)
pyz = pxyz.sum(axis=0)
pz = pxyz.sum(axis=(0, 1))

HX, HY, HZ = H_bits(px), H_bits(py), H_bits(pz)
HXY, HXZ, HYZ, HXYZ = H_bits(pxy), H_bits(pxz), H_bits(pyz), H_bits(pxyz)
HY_X, HX_Y, HZ_Y = HXY - HX, HXY - HY, HYZ - HY
IXY = HX - HX_Y
IXZ = HX + HZ - HXZ
IYZ = HY + HZ - HYZ
IXZ_Y = HXY + HYZ - HY - HXYZ

print("H(X), H(Y), H(X,Y):", round(HX, 3), round(HY, 3), round(HXY, 3))
print("H(Y|X), H(X|Y):", round(HY_X, 3), round(HX_Y, 3))
print("chain H(X)+H(Y|X):", round(HX + HY_X, 3))
print("I(X;Y) via entropy:", round(IXY, 3), "via KL:", round(kl_bits(pxy, np.outer(px, py)), 3))
print("IG(X;Y):", round(HX - HX_Y, 3))
print("H(Z|Y), H(X,Y,Z):", round(HZ_Y, 3), round(HXYZ, 3))
print("I(X;Z), I(Y;Z), I(X;Z|Y):", round(IXZ, 3), round(IYZ, 3), round(IXZ_Y, 3))
print("data lost I(X;Y)-I(X;Z):", round(IXY - IXZ, 3))
print("DPI holds:", IXZ <= IXY and IXZ <= IYZ)

# XOR contrast: independent fair X, Y with Z = X xor Y
pxor = np.zeros((2, 2, 2))
for x in (0, 1):
    for y in (0, 1):
        pxor[x, y, x ^ y] = 0.25
ixz_xor = H_bits(pxor.sum((1, 2))) + H_bits(pxor.sum((0, 1))) - H_bits(pxor.sum(1))
ixz_y_xor = H_bits(pxor.sum(2)) + H_bits(pxor.sum(0)) - H_bits(pxor.sum((0, 2))) - H_bits(pxor)
print("XOR I(X;Z):", round(ixz_xor, 3), "I(X;Z|Y):", round(ixz_y_xor, 3))
```

## Where this shows up in AI and LLMs

Mutual information appears in representation learning (for example, contrastive objectives approximate lower bounds on $I(X; Z)$ between views of the same example) and in feature selection via information gain. The chain rule of entropy is why autoregressive language models break sequence log-probability into one conditional term per token. The data processing inequality explains why every layer, compressor, or truncation step in a pipeline can only preserve or lose information about the original input unless it receives new external signal.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, H(X) = 0.971 bits and H(Y|X) = 0.570 bits. What is H(X, Y)?",
      "options": ["0.401 bits", "1.929 bits", "1.541 bits", "0.388 bits"],
      "answer": 2,
      "explain": "By the chain rule, H(X, Y) = H(X) + H(Y|X) = 0.971 + 0.570 = 1.541 bits. Subtracting gives 0.401, and 0.388 is the mutual information I(X; Y)."
    },
    {
      "q": "If X -> Y -> Z is a Markov chain, what is I(X; Z | Y)?",
      "options": ["Exactly 0", "Always equal to I(X; Y)", "Negative whenever Z is noisy", "Equal to H(Z)"],
      "answer": 0,
      "explain": "In a Markov chain, X and Z are conditionally independent given Y, so knowing Z adds no extra information about X once Y is known. Mutual information is never negative."
    },
    {
      "q": "For independent fair bits X and Y with Z = X xor Y, which pair is right?",
      "options": [
        "I(X; Z) = 1 bit and I(X; Z | Y) = 0 bits",
        "I(X; Z) = 1 bit and I(X; Z | Y) = 1 bit",
        "I(X; Z) = 0.5 bits and I(X; Z | Y) = 0.5 bits",
        "I(X; Z) = 0 bits and I(X; Z | Y) = 1 bit"
      ],
      "answer": 3,
      "explain": "Marginally Z looks like a fair coin independent of X, so I(X; Z) = 0. Given Y, Z determines X uniquely, so conditioning raises mutual information to 1 bit."
    },
    {
      "q": "A pipeline maps input X to summary Y, then predicts Z from Y alone. What does the data processing inequality guarantee?",
      "options": [
        "H(Z) must exceed H(X)",
        "I(X; Z) cannot exceed I(X; Y)",
        "I(X; Z) must equal I(X; Y)",
        "Information gain is always 1 bit"
      ],
      "answer": 1,
      "explain": "Post-processing Y without seeing X again cannot create information about X, so I(X; Z) <= I(X; Y). It can strictly shrink, as in the weather example where 0.214 bits were lost."
    }
  ]
}
```
