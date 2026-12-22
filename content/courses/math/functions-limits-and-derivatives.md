---
title: "Functions, limits and derivatives"
summary: "Functions map inputs to outputs, limits capture nearby behavior, and derivatives turn local slopes into rules for training neural networks."
---

Every neural network is a stack of functions, and training asks how the final output changes when an input nudges by a tiny amount. To make that question precise, you need three ideas: mappings that connect inputs to outputs, limits that describe behavior near a point, and derivatives that turn local secant slopes into exact rates of change.

Drag left and right across the sketch to move the step size $h$ toward zero from either side. Click the canvas to switch between a smooth sigmoid curve at $x_0 = 0.5$ and ReLU at $x_0 = 0$. Watch whether the left and right secant slopes settle on the same number.

```p5
// @title Secant slope approaching the derivative
// @height 340
// @caption Drag left or right to change step h. Click to toggle between sigmoid and ReLU.
function sketch(p, size) {
  var mode = 0;
  var h = 0.7;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function inside() {
    return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height;
  }
  function fn(x) {
    if (mode === 0) return 1 / (1 + Math.exp(-(2 * x - 1)));
    return x > 0 ? x : 0;
  }
  p.mouseDragged = function () {
    if (!inside()) return;
    var raw = p.map(p.mouseX, 56, p.width - 24, -1.2, 1.2);
    raw = p.constrain(raw, -1.2, 1.2);
    if (Math.abs(raw) < 0.02) raw = raw < 0 ? -0.02 : 0.02;
    h = raw;
  };
  p.mouseClicked = function () {
    if (!inside()) return;
    mode = 1 - mode;
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 24, T = 56, B = p.height - 44;
    var x0 = mode === 0 ? 0.5 : 0;
    var xMin = mode === 0 ? -1.0 : -1.4;
    var xMax = mode === 0 ? 2.0 : 1.4;
    var yMin = mode === 0 ? -0.1 : -0.2;
    var yMax = mode === 0 ? 1.15 : 1.5;
    function X(x) { return L + ((x - xMin) / (xMax - xMin)) * (R - L); }
    function Y(y) { return B - ((y - yMin) / (yMax - yMin)) * (B - T); }
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    for (var i = 0; i <= 4; i++) {
      var gy = yMin + (i / 4) * (yMax - yMin);
      p.line(L, Y(gy), R, Y(gy));
    }
    p.stroke(20, 24, 31);
    p.line(L, Y(0), R, Y(0));
    p.line(X(0), T, X(0), B);
    p.noFill(); p.stroke(36, 70, 216); p.strokeWeight(2.5);
    p.beginShape();
    for (var s = 0; s <= 120; s++) {
      var xv = xMin + (s / 120) * (xMax - xMin);
      p.vertex(X(xv), Y(fn(xv)));
    }
    p.endShape();
    var y0 = fn(x0);
    var x1 = p.constrain(x0 + h, xMin + 0.05, xMax - 0.05);
    var hEff = x1 - x0;
    if (Math.abs(hEff) < 0.01) hEff = h < 0 ? -0.02 : 0.02;
    var y1 = fn(x0 + hEff);
    var slope = (y1 - y0) / hEff;
    var tA = xMin, tB = xMax;
    if (Math.abs(slope) > 1e-9) {
      var xLo = x0 + (yMin - y0) / slope;
      var xHi = x0 + (yMax - y0) / slope;
      tA = Math.max(tA, Math.min(xLo, xHi));
      tB = Math.min(tB, Math.max(xLo, xHi));
    }
    p.stroke(255, 79, 31); p.strokeWeight(2);
    if (tB > tA) {
      p.line(X(tA), Y(y0 + slope * (tA - x0)),
             X(tB), Y(y0 + slope * (tB - x0)));
    }
    p.noStroke(); p.fill(20, 24, 31);
    p.circle(X(x0), Y(y0), 9);
    p.fill(14, 140, 122);
    p.circle(X(x0 + hEff), Y(y1), 9);
    p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    var label = mode === 0 ? "Sigmoid(2x - 1) at x0 = 0.5" : "ReLU(x) at x0 = 0";
    p.text(label + "   h = " + (hEff >= 0 ? "+" : "") + hEff.toFixed(2) + "   secant slope = " + slope.toFixed(3), L, 12);
    p.fill(110, 118, 129);
    p.text("Click to switch curve. Drag left or right to shrink h.", L, 32);
    p.textAlign(p.CENTER, p.TOP);
    p.text("x", (L + R) / 2, B + 14);
  };
}
```

## Functions and mappings

A **function** (or **mapping**) $f: A \to B$ assigns each element $x$ in its **domain** $A$ to exactly one element $f(x)$ in its **codomain** $B$. The **image** (or range) is the subset of $B$ that $f$ actually hits: $\{f(x) : x \in A\}$.

Three structural properties classify mappings:

- **Injective** (one-to-one): distinct inputs produce distinct outputs ($f(x_1) = f(x_2) \implies x_1 = x_2$).
- **Surjective** (onto): every element in $B$ is hit by at least one input in $A$.
- **Bijective**: both injective and surjective, guaranteeing a unique **inverse** $f^{-1}: B \to A$ with $f^{-1}(f(x)) = x$.

Given $f: A \to B$ and $g: B \to C$, their **composition** $(g \circ f)(x) = g(f(x))$ applies $f$ first and $g$ second. Neural network layers are compositions of affine maps and activations such as $\sigma(u) = (1 + e^{-u})^{-1}$ and $\operatorname{ReLU}(u) = \max(0, u)$.

## Limits

A **limit** describes what $f(x)$ approaches as $x$ gets arbitrarily close to a point $a$, without requiring $x = a$. Let $a$ be a limit point of the domain $D$ of $f$ (every open interval around $a$ contains a point of $D$ other than $a$). We write $\lim_{x \to a} f(x) = L$ if for every $\varepsilon > 0$ there exists $\delta > 0$ such that for all $x \in D$,

$$
0 < |x - a| < \delta \implies |f(x) - L| < \varepsilon
$$

Here $\varepsilon$ is the allowed output error, $\delta$ is the required input closeness, and $0 < |x - a|$ excludes $a$ itself. A two-sided limit exists if and only if both **one-sided limits** $\lim_{x \to a^-} f(x)$ and $\lim_{x \to a^+} f(x)$ exist and agree.

When $\lim_{x \to a} f(x) = L$ and $\lim_{x \to a} g(x) = M$ both exist, limits preserve sums ($L + M$), products ($LM$), and quotients ($L/M$ when $M \neq 0$). Limits fail at jumps (like the unit step function at $0$, which gives $0$ from the left and $1$ from the right) and rapid oscillations.

## Continuity

A function $f: D \to \mathbb{R}$ is **continuous at $a \in D$** if three conditions hold: $f(a)$ is defined, $\lim_{x \to a} f(x)$ exists, and the two values are equal ($\lim_{x \to a} f(x) = f(a)$). Equivalently, for every $\varepsilon > 0$ there is $\delta > 0$ with $|x - a| < \delta \implies |f(x) - f(a)| < \varepsilon$ for $x \in D$.

Two core theorems require continuity on a closed, bounded interval $[a, b]$:

- **Intermediate Value Theorem:** if $f$ is continuous on $[a, b]$ and $y$ lies between $f(a)$ and $f(b)$, there exists $c \in [a, b]$ with $f(c) = y$.
- **Extreme Value Theorem:** if $f$ is continuous on $[a, b]$, then $f$ attains both a global maximum and a global minimum on $[a, b]$.

ReLU is continuous everywhere, including $x = 0$, because both sides approach $0 = \operatorname{ReLU}(0)$. The unit step function is discontinuous at $0$.

## Differentiability

A function $f$ defined on an open interval containing $a$ is **differentiable at $a$** if the difference-quotient limit exists:

$$
f'(a) = \lim_{h \to 0} \frac{f(a + h) - f(a)}{h}
$$

Here $h$ is a nonzero step and $(f(a+h) - f(a))/h$ is the slope of the secant line connecting $(a, f(a))$ and $(a+h, f(a+h))$. The limit $f'(a)$ is the slope of the tangent line, meaning $f(a + h) \approx f(a) + f'(a)h$ near $a$.

**Theorem:** if $f$ is differentiable at $a$, then $f$ is continuous at $a$. Proof: as $h \to 0$, $f(a+h) - f(a) = \frac{f(a+h)-f(a)}{h} \cdot h \to f'(a) \cdot 0 = 0$. The converse is false: $\operatorname{ReLU}(x)$ and $|x|$ are continuous at $0$, yet at $0$ the left derivative of ReLU is $0$ and the right derivative is $1$, so the two-sided limit does not exist.

## Derivative rules

Suppose $f$ and $g$ are differentiable at $x$, and $c$ is a constant:

- **Constant and power:** $(c)' = 0$, and $(x^n)' = n x^{n-1}$ (valid for all real $n$ where $x^n$ is defined).
- **Linearity:** $(c f + g)' = c f' + g'$.
- **Product rule:** $(fg)' = f'g + fg'$.
- **Quotient rule** (requires $g(x) \neq 0$): $(f/g)' = (f'g - fg') / g^2$.

Common ML building blocks are $(e^x)' = e^x$, $(\ln x)' = 1/x$ for $x > 0$, and by the quotient rule on $\sigma(u) = (1 + e^{-u})^{-1}$, $\sigma'(u) = \sigma(u)(1 - \sigma(u))$.

## The chain rule

If $f$ is differentiable at $x$ and $g$ is differentiable at $u = f(x)$, then the composition $h(x) = g(f(x))$ is differentiable at $x$ with

$$
h'(x) = g'(f(x)) \cdot f'(x), \qquad \frac{dh}{dx} = \frac{dg}{du}\,\frac{du}{dx}
$$

Here $du/dx$ is the inner sensitivity and $dg/du$ is the outer sensitivity. Chaining multiplies local scaling factors from layer to layer. For vectors and matrices, the same rule becomes a product of Jacobians, covered in [Matrix calculus and Jacobians](/courses/math/matrix-calculus-and-jacobians).

## Higher-order derivatives

Differentiating $f'$ gives the **second derivative** $f''(x) = d^2f/dx^2$, which measures how fast the slope changes (curvature). On an interval where $f''(x) > 0$, $f$ is convex (bends upward); where $f''(x) < 0$, $f$ is concave (bends downward). A point where concavity switches sign is an **inflection point**.

A function belongs to class $C^k$ if its first $k$ derivatives exist and are continuous. Second derivatives power [Newton's method and quasi-Newton](/courses/math/newton-and-quasi-newton) and appear in [Taylor series and approximations](/courses/math/taylor-series-and-approximations), while first derivatives drive [Gradients and gradient descent](/courses/math/gradient-descent).

## The worked example

Consider $f(x) = \sigma(u(x))$ with $u(x) = 2x - 1$ and $\sigma(u) = 1 / (1 + e^{-u})$. Since $u'(x) = 2$ and $u''(x) = 0$:

$$
f'(x) = \sigma'(u) \cdot 2 = 2\sigma(u)(1 - \sigma(u)), \qquad f''(x) = 4\sigma'(u)(1 - 2\sigma(u))
$$

At $x = 0.5$, $u = 0$: $f(0.5) = 0.500000$, $\sigma'(0) = 0.250000$, so $f'(0.5) = 0.500000$. Because $1 - 2(0.5) = 0$, $f''(0.5) = 0.000000$: an inflection point. Secant slopes with $h = \pm 0.50, \pm 0.10, \pm 0.01$ give $0.462117, 0.498340, 0.499983$, converging to $0.500000$.

At $x = 1.0$, $u = 1$: $f(1.0) = 0.731059$, $\sigma'(1) = 0.196612$, so $f'(1.0) = 0.393224$. Then $\sigma''(1) = -0.090858$, giving $f''(1.0) = -0.363431$ (concave).

As a rule check, the quotient rule on $\sigma$ at $u = 1.0$ also yields $0.196612$, and the product rule on $x^2 e^{-x}$ at $x = 1.5$ gives $0.167348$. On ReLU at $x = 0$, steps $h = -0.50, -0.01$ give slope $0.000000$ while $h = +0.01, +0.50$ give $1.000000$, confirming non-differentiability.

## Try it in Python

```python
import numpy as np

def sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))

def f(x):
    return sigmoid(2.0 * x - 1.0)

def df_chain(x):
    s = f(x)
    return 2.0 * s * (1.0 - s)

def d2f_chain(x):
    s = f(x)
    sp = s * (1.0 - s)
    return 4.0 * sp * (1.0 - 2.0 * s)

h, h2 = 1e-5, 1e-4
for x in (0.5, 1.0):
    u = 2.0 * x - 1.0
    s = sigmoid(u)
    sp = s * (1.0 - s)
    spp = sp * (1.0 - 2.0 * s)
    df_num = (f(x + h) - f(x - h)) / (2.0 * h)
    d2f_num = (f(x + h2) - 2.0 * f(x) + f(x - h2)) / (h2 ** 2)
    print(f"x={x:.1f}, u={u:.1f}: f={s:.6f}, s'={sp:.6f}, s''={spp:.6f}")
    print(f"  f'(x) analytic={df_chain(x):.6f}, numeric={df_num:.6f}")
    print(f"  f''(x) analytic={d2f_chain(x):.6f}, numeric={d2f_num:.6f}")

u = 1.0
g = 1.0 + np.exp(-u)
dg = -np.exp(-u)
print(f"quotient rule at u=1.0: {(0.0 * g - dg) / (g ** 2):.6f}, s(1-s): {sigmoid(u) * (1 - sigmoid(u)):.6f}")

x0 = 1.5
prod_fn = lambda x: (x ** 2) * np.exp(-x)
prod_an = (2.0 * x0) * np.exp(-x0) + (x0 ** 2) * (-np.exp(-x0))
prod_num = (prod_fn(x0 + h) - prod_fn(x0 - h)) / (2.0 * h)
print(f"product rule at x=1.5: analytic={prod_an:.6f}, numeric={prod_num:.6f}")

print("secant slopes near x=0.5:")
for step in (-0.5, -0.1, -0.01, 0.01, 0.1, 0.5):
    print(f"  h={step:+.2f}: {(f(0.5 + step) - f(0.5)) / step:.6f}")

print("ReLU slopes at x=0:")
for step in (-0.5, -0.01, 0.01, 0.5):
    print(f"  h={step:+.2f}: {(max(0.0, step) - 0.0) / step + 0.0:.6f}")
```

## Where this shows up in AI and ML

Automatic differentiation in deep learning libraries applies derivative rules and the chain rule across every operation in a forward pass. Sigmoid's maximum derivative of $0.25$ explains vanishing gradients when many saturated sigmoids multiply together, while smooth alternatives such as GELU avoid the kink of ReLU at zero. Second derivatives quantify loss curvature, guiding learning-rate stability and adaptive optimization.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which statement about continuity and differentiability at a point a is true?",
      "options": [
        "Continuity implies differentiability",
        "Neither property is related to the other",
        "Differentiability implies continuity, but the converse is false",
        "A function can be differentiable at a jump discontinuity"
      ],
      "answer": 2,
      "explain": "Differentiability forces f(a+h) - f(a) to shrink to 0 as h approaches 0, giving continuity. ReLU at x = 0 shows the converse fails."
    },
    {
      "q": "In the worked example for f(x) = sigmoid(2x - 1), what is f'(0.5)?",
      "options": ["0.500", "0.250", "0.000", "1.000"],
      "answer": 0,
      "explain": "At x = 0.5, u = 0 so sigmoid'(0) = 0.25. Multiplying by the inner derivative u'(0.5) = 2 via the chain rule yields 0.500."
    },
    {
      "q": "What does a negative second derivative f''(x) indicate about the curve at x?",
      "options": [
        "The function value f(x) is negative",
        "The function is decreasing at x",
        "The derivative f'(x) does not exist",
        "The slope is decreasing, so the curve is concave down"
      ],
      "answer": 3,
      "explain": "The second derivative measures how f' changes. A negative f'' means the curve bends downward, regardless of the sign of f(x) or f'(x)."
    },
    {
      "q": "What requirement must hold before applying the quotient rule to f(x) / g(x) at x?",
      "options": [
        "f(x) must be nonzero",
        "Both f and g must be differentiable at x, and g(x) must be nonzero",
        "g(x) must be strictly positive",
        "f(x) must be greater than g(x)"
      ],
      "answer": 1,
      "explain": "Dividing by g(x)^2 fails when g(x) = 0, and both derivatives are needed in the numerator. Negative g(x) and zero f(x) are allowed."
    }
  ]
}
```
