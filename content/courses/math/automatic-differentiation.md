---
title: "Automatic differentiation"
summary: "Forward and reverse mode compute exact derivatives of programs through the chain rule, and reverse mode powers neural network training."
---

Training a model requires derivatives of code, not tidy equations on paper. Symbolic differentiation expands expressions until they explode. Finite differences nudge an input by $h$, costing extra evaluations and trading truncation error (large $h$) against floating-point cancellation (tiny $h$). **Automatic differentiation** (autodiff) computes exact derivatives up to floating-point precision by decomposing code into elementary operations and applying the chain rule to numbers.

Explore the graph below first. Switch between forward and reverse mode, and drag the slider to vary $x_1$. Forward mode produces one derivative column per pass; reverse mode fills both input sensitivities in one backward sweep.

```p5
// @title Forward and reverse mode on a graph
// @height 400
// @caption Click a mode button to compare forward tangents and reverse adjoints. Drag the slider to change x1.
function sketch(p, size) {
  var mode = 2, x1 = 2.0, x2 = 1.0;
  var buttons = ["Forward (x1)", "Forward (x2)", "Reverse (both)"];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function sliderBounds() {
    return { l: p.width * 0.14, r: p.width * 0.86, y: p.height - 24 };
  }
  function setX1FromMouse() {
    var s = sliderBounds();
    x1 = p.constrain(0.5 + (p.mouseX - s.l) / (s.r - s.l) * 3.5, 0.5, 4.0);
  }
  function btnLayout() {
    var bw = Math.min(136, (p.width - 36) / 3 - 8);
    return { bw: bw, sx: (p.width - (bw * 3 + 16)) / 2 };
  }
  p.mousePressed = function () {
    if (p.mouseY >= 10 && p.mouseY <= 38) {
      var bl = btnLayout();
      for (var i = 0; i < 3; i++) {
        var bx = bl.sx + i * (bl.bw + 8);
        if (p.mouseX >= bx && p.mouseX <= bx + bl.bw) { mode = i; return; }
      }
    }
    var s = sliderBounds();
    if (p.mouseY >= s.y - 16 && p.mouseY <= s.y + 16) setX1FromMouse();
  };
  p.mouseDragged = function () {
    var s = sliderBounds();
    if (p.mouseY >= s.y - 28 && p.mouseY <= p.height) setX1FromMouse();
  };
  function compute() {
    var v1 = x1, v2 = x2;
    var v3 = Math.log(v1), v4 = v1 * v2, v5 = Math.sin(v2);
    var v6 = v3 + v4, v7 = v6 - v5;
    var d1 = mode === 0 ? 1 : 0, d2 = mode === 1 ? 1 : 0;
    var d3 = d1 / v1, d4 = v1 * d2 + d1 * v2, d5 = Math.cos(v2) * d2;
    var d6 = d3 + d4, d7 = d6 - d5;
    var b2 = v1 - Math.cos(v2), b1 = 1 / v1 + v2;
    return [
      { id: "v1: x1", v: v1, d: d1, b: b1, cx: 0.12, cy: 0.36 },
      { id: "v2: x2", v: v2, d: d2, b: b2, cx: 0.12, cy: 0.64 },
      { id: "v3: ln(v1)", v: v3, d: d3, b: 1, cx: 0.38, cy: 0.25 },
      { id: "v4: v1*v2", v: v4, d: d4, b: 1, cx: 0.38, cy: 0.50 },
      { id: "v5: sin(v2)", v: v5, d: d5, b: -1, cx: 0.38, cy: 0.75 },
      { id: "v6: v3+v4", v: v6, d: d6, b: 1, cx: 0.65, cy: 0.38 },
      { id: "v7: v6-v5", v: v7, d: d7, b: 1, cx: 0.88, cy: 0.52 }
    ];
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var W = p.width, H = p.height, bl = btnLayout();
    p.textSize(13); p.textAlign(p.CENTER, p.CENTER);
    for (var i = 0; i < 3; i++) {
      var bx = bl.sx + i * (bl.bw + 8), active = i === mode;
      p.strokeWeight(1.5);
      if (active && i === 2) { p.stroke(255, 79, 31); p.fill(255, 79, 31); }
      else if (active) { p.stroke(36, 70, 216); p.fill(36, 70, 216); }
      else { p.stroke(20, 24, 31, 30); p.fill(250, 250, 251); }
      p.rect(bx, 12, bl.bw, 26, 6);
      p.noStroke();
      if (active) { p.fill(250, 250, 251); } else { p.fill(20, 24, 31); }
      p.text(buttons[i], bx + bl.bw / 2, 25);
    }
    var nodes = compute(), nw = Math.min(110, W * 0.20), nh = Math.min(62, H * 0.16);
    var edges = [[0, 2], [0, 3], [1, 3], [1, 4], [2, 5], [3, 5], [5, 6], [4, 6]];
    var isRev = mode === 2;
    if (isRev) { p.stroke(255, 79, 31); } else { p.stroke(36, 70, 216); }
    p.strokeWeight(1.8);
    for (var e = 0; e < edges.length; e++) {
      var a = nodes[edges[e][0]], c = nodes[edges[e][1]];
      var x1e = a.cx * W + nw / 2, y1e = a.cy * H;
      var x2e = c.cx * W - nw / 2, y2e = c.cy * H;
      p.line(x1e, y1e, x2e, y2e);
      var ang = Math.atan2(y2e - y1e, x2e - x1e);
      p.push();
      p.translate(isRev ? x1e : x2e, isRev ? y1e : y2e);
      p.rotate(isRev ? ang + Math.PI : ang);
      p.line(0, 0, -7, -4); p.line(0, 0, -7, 4);
      p.pop();
    }
    for (var k = 0; k < nodes.length; k++) {
      var n = nodes[k], nx = n.cx * W - nw / 2, ny = n.cy * H - nh / 2;
      p.fill(250, 250, 251); p.stroke(20, 24, 31, 30); p.strokeWeight(1.5);
      p.rect(nx, ny, nw, nh, 7);
      p.noStroke(); p.fill(20, 24, 31);
      p.text(n.id, n.cx * W, ny + nh * 0.22);
      p.fill(14, 140, 122);
      p.text("v=" + n.v.toFixed(2), n.cx * W, ny + nh * 0.52);
      if (isRev) { p.fill(255, 79, 31); } else { p.fill(36, 70, 216); }
      p.text(isRev ? "bar=" + n.b.toFixed(2) : "dot=" + n.d.toFixed(2), n.cx * W, ny + nh * 0.80);
    }
    var s = sliderBounds(), kx = s.l + (x1 - 0.5) / 3.5 * (s.r - s.l);
    p.stroke(20, 24, 31, 30); p.strokeWeight(4); p.line(s.l, s.y, s.r, s.y);
    p.noStroke(); p.fill(14, 140, 122); p.circle(kx, s.y, 14);
    p.fill(110, 118, 129); p.textAlign(p.LEFT, p.CENTER);
    p.text("x1 = " + x1.toFixed(2), s.l, s.y - 16);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text("x2 = 1.00 (fixed)", s.r, s.y - 16);
  };
}
```

## Computational graphs

A **computational graph** is a directed acyclic graph $G=(V,E)$ recording how inputs become outputs. Each node $v_i \in V$ stores a value from an elementary operation $\phi_i$ (addition, multiplication, logarithm, sine). A directed edge $(v_j,v_i) \in E$ marks $v_j$ as a **parent** (input) of $v_i$. Because $G$ is acyclic, its nodes admit a **topological order**: $j<i$ whenever $v_j$ is a parent of $v_i$, ensuring every input is computed before use.

Our running example is $f(x_1,x_2)=\ln(x_1)+x_1 x_2-\sin(x_2)$ at $(x_1,x_2)=(2,1)$, with output $v_7$. Its seven nodes are already in topological order, and both $v_1$ and $v_2$ have **fan-out** two (each feeds two downstream nodes).

## Forward mode with dual numbers

**Forward mode** propagates derivatives alongside values using **dual numbers**:

$$
\mathbb{D}=\{a+b\varepsilon : a,b\in\mathbb{R},\ \varepsilon^2=0,\ \varepsilon\neq 0\}
$$

Here $a$ is the **primal** value, $b$ is the **tangent**, and $\varepsilon$ is a nilpotent symbol (not a small step like $h$). With $\varepsilon^2=0$:

$$
(a+b\varepsilon)+(c+d\varepsilon)=(a+c)+(b+d)\varepsilon, \qquad (a+b\varepsilon)(c+d\varepsilon)=ac+(ad+bc)\varepsilon
$$

Every differentiable elementary function $h$ extends via $h(a+b\varepsilon)=h(a)+h'(a)b\varepsilon$, so $\ln(a+b\varepsilon)=\ln(a)+(b/a)\varepsilon$ ($a>0$) and $\sin(a+b\varepsilon)=\sin(a)+\cos(a)b\varepsilon$.

**Exactness theorem.** If $g:\mathbb{R}\to\mathbb{R}$ composes operations that are each differentiable at the intermediate values reached at $a$, evaluating $g(a+b\varepsilon)$ returns $g(a)+g'(a)b\varepsilon$ exactly (up to rounding). For $f:\mathbb{R}^n\to\mathbb{R}^m$ differentiable at $x$, seeding input $x$ with vector $v$ yields $f(x)$ and the **Jacobian-vector product** (JVP) $J_f(x)v$ in one forward pass (see [matrix calculus and Jacobians](/courses/math/matrix-calculus-and-jacobians)).

At $(2,1)$ with seed $(\dot{x}_1,\dot{x}_2)=(1,0)$:

| Node | Primal $v_i$ | Tangent $\dot{v}_i$ |
|---|---|---|
| $v_1=x_1$ | $2.0000$ | $1.0000$ |
| $v_2=x_2$ | $1.0000$ | $0.0000$ |
| $v_3=\ln(v_1)$ | $0.6931$ | $0.5000$ |
| $v_4=v_1 v_2$ | $2.0000$ | $1.0000$ |
| $v_5=\sin(v_2)$ | $0.8415$ | $0.0000$ |
| $v_6=v_3+v_4$ | $2.6931$ | $1.5000$ |
| $v_7=v_6-v_5$ | $1.8517$ | $1.5000$ |

A second pass with seed $(0,1)$ gives $\partial f/\partial x_2 = 1.4597$.

## Reverse mode

**Reverse mode** runs two phases. First, a forward pass stores every primal $v_i$. Second, for scalar output $y=v_K$, define each node's **adjoint** $\bar{v}_i=\partial y/\partial v_i$, set $\bar{v}_K=1$, and walk in **reverse topological order** ($i=K,\dots,1$).

Assuming every operation $\phi_k$ is differentiable at the evaluated primals, the **multivariate chain rule** sums sensitivities from all **children** $\operatorname{ch}(i)$ that directly consume $v_i$:

$$
\bar{v}_i=\sum_{k\in\operatorname{ch}(i)}\bar{v}_k\frac{\partial v_k}{\partial v_i}
$$

Summing across outgoing edges handles fan-out automatically. For $f:\mathbb{R}^n\to\mathbb{R}^m$ differentiable at $x$, seeding the output adjoint with $\bar{y}\in\mathbb{R}^m$ computes the **vector-Jacobian product** (VJP) $J_f(x)^\top\bar{y}$ in one sweep.

On our graph at $(2,1)$, one backward pass gives both partials:

| Node | Update | $\bar{v}_i$ |
|---|---|---|
| $v_7$ | seed output | $1.0000$ |
| $v_6$ | $\bar{v}_7\cdot 1$ | $1.0000$ |
| $v_5$ | $\bar{v}_7\cdot(-1)$ | $-1.0000$ |
| $v_4$ | $\bar{v}_6\cdot 1$ | $1.0000$ |
| $v_3$ | $\bar{v}_6\cdot 1$ | $1.0000$ |
| $v_2=x_2$ | $\bar{v}_4 v_1+\bar{v}_5\cos(v_2)$ | $1.4597$ |
| $v_1=x_1$ | $\bar{v}_3/v_1+\bar{v}_4 v_2$ | $1.5000$ |

The cost is memory: primals such as $v_1$ and $v_2$ must stay stored until the backward sweep finishes (or be recomputed).

## Cost comparison

Suppose $f:\mathbb{R}^n\to\mathbb{R}^m$ is differentiable at $x$ with forward cost $\operatorname{cost}(f)$. Computing the full $m\times n$ Jacobian needs one pass per column in forward mode, or one per row in reverse mode.

| Method | Full Jacobian work | Error | Trade-off |
|---|---|---|---|
| Forward mode | $O(n\cdot\operatorname{cost}(f))$ | Exact (float) | Low memory; slow for large $n$ |
| Reverse mode | $O(m\cdot\operatorname{cost}(f))$ | Exact (float) | Saves primals; fast for small $m$ |
| Central finite diff | $2n\cdot\operatorname{cost}(f)$ | Truncation + rounding | No graph; slow and noisy for large $n$ |

**Forward mode** wins when $m\gg n$ (for $n=1,m=1{,}000$: 1 pass vs 1,000). **Reverse mode** wins when $n\gg m$ (for $n=1{,}000,m=1$: 1 pass vs 1,000 forward or 2,000 central finite-difference evaluations). Even at $n=1{,}000{,}000,m=1$, reverse mode needs just 1 backward pass, with a small constant-factor overhead.

## Backpropagation as reverse mode

Neural network training minimizes a single scalar loss $L(\theta)$ ($m = 1$) with respect to millions or billions of parameters $\theta$ ($n \gg 1$). **Backpropagation** is reverse-mode autodiff applied to that network. See [backpropagation](/courses/dl/backpropagation) for a complete step-by-step pass on a two-layer network, and [gradients and gradient descent](/courses/math/gradient-descent) for how the resulting gradient updates the weights.

In modern libraries, each graph node is a whole tensor operation (such as a matrix multiply) rather than a single scalar, and its local backward rule is the VJP from matrix calculus. Reverse-mode autodiff also generalizes classic fixed-layer backpropagation to arbitrary dynamic control flow, including loops, branches, and residual connections. For piecewise smooth functions such as ReLU, which is not differentiable at $0$, libraries pick a fixed subgradient convention (usually $0$) at the kink so the backward pass always produces a finite number.

## Implement a tiny autodiff in Python

The script below implements both forward mode (`Dual`) and reverse mode (`Value`), reproduces the worked example, checks both against central finite differences, and shows the step-size trade-off for plain forward finite differences.

```python
import math


class Dual:
    def __init__(self, val, dot=0.0):
        self.val = float(val)
        self.dot = float(dot)

    def __add__(self, other):
        other = other if isinstance(other, Dual) else Dual(other)
        return Dual(self.val + other.val, self.dot + other.dot)

    def __sub__(self, other):
        other = other if isinstance(other, Dual) else Dual(other)
        return Dual(self.val - other.val, self.dot - other.dot)

    def __mul__(self, other):
        other = other if isinstance(other, Dual) else Dual(other)
        return Dual(self.val * other.val, self.val * other.dot + self.dot * other.val)


def dual_log(x):
    return Dual(math.log(x.val), x.dot / x.val)


def dual_sin(x):
    return Dual(math.sin(x.val), math.cos(x.val) * x.dot)


def f_dual(x1, x2):
    v3 = dual_log(x1)
    v4 = x1 * x2
    v5 = dual_sin(x2)
    v6 = v3 + v4
    return v3, v4, v5, v6, v6 - v5


v3, v4, v5, v6, v7 = f_dual(Dual(2.0, 1.0), Dual(1.0, 0.0))
_, _, _, _, v7_x2 = f_dual(Dual(2.0, 0.0), Dual(1.0, 1.0))
print(f"Forward (1,0) nodes: v3={v3.val:.4f}/{v3.dot:.4f}, v4={v4.val:.4f}/{v4.dot:.4f}, v5={v5.val:.4f}/{v5.dot:.4f}, v6={v6.val:.4f}/{v6.dot:.4f}")
print(f"Forward seed (1,0): v7={v7.val:.4f}, df/dx1={v7.dot:.4f}")
print(f"Forward seed (0,1): df/dx2={v7_x2.dot:.4f}")


class Value:
    def __init__(self, data, children=()):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(children)

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other))

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __sub__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data - other.data, (self, other))

        def _backward():
            self.grad += out.grad
            other.grad -= out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other))

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,))

        def _backward():
            self.grad += (1.0 / self.data) * out.grad

        out._backward = _backward
        return out

    def sin(self):
        out = Value(math.sin(self.data), (self,))

        def _backward():
            self.grad += math.cos(self.data) * out.grad

        out._backward = _backward
        return out

    def backward(self):
        topo, visited = [], set()

        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)

        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()


x1, x2 = Value(2.0), Value(1.0)
rv3, rv4, rv5 = x1.log(), x1 * x2, x2.sin()
rv6 = rv3 + rv4
rv7 = rv6 - rv5
rv7.backward()
print(f"Reverse pass: df/dx1={x1.grad:.4f}, df/dx2={x2.grad:.4f}")
print(f"Internal bars: v6={rv6.grad:.4f}, v5={rv5.grad:.4f}, v4={rv4.grad:.4f}, v3={rv3.grad:.4f}")


def f_plain(a, b):
    return math.log(a) + a * b - math.sin(b)


h = 1e-6
fd_x1 = (f_plain(2.0 + h, 1.0) - f_plain(2.0 - h, 1.0)) / (2.0 * h)
fd_x2 = (f_plain(2.0, 1.0 + h) - f_plain(2.0, 1.0 - h)) / (2.0 * h)
print(f"Central fd: df/dx1={fd_x1:.4f}, df/dx2={fd_x2:.4f}")
print(f"Max diff (rev vs fd): {max(abs(x1.grad - fd_x1), abs(x2.grad - fd_x2)):.2e}")
print(f"Max diff (fwd vs rev): {max(abs(v7.dot - x1.grad), abs(v7_x2.dot - x2.grad)):.2e}")
for hs in [1e-2, 1e-6, 1e-12]:
    approx = (f_plain(2.0 + hs, 1.0) - f_plain(2.0, 1.0)) / hs
    print(f"Fwd fd h={hs:.0e}: approx={approx:.10f}, err={abs(approx - 1.5):.2e}")
```

## Where this shows up in LLMs

Every modern training stack runs reverse-mode autodiff over attention, normalization, and MLP blocks to produce gradients for billions of parameters in one backward pass per step. Because saving every intermediate activation eats GPU memory during long-context training, systems use **activation checkpointing** to drop selected primals and recompute them on the fly during the backward sweep. Forward mode also appears alongside reverse mode: composing a JVP with a VJP computes exact Hessian-vector products without ever forming the full Hessian matrix.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the dual number ring, what is the product (2 + 3e)(4 + 5e) when e^2 = 0?",
      "options": ["8 + 15e", "8 + 10e", "8 + 22e", "6 + 8e"],
      "answer": 2,
      "explain": "Multiplying gives 2*4 + (2*5 + 3*4)e + 15e^2 = 8 + 22e because e^2 = 0. The option 8 + 15e forgets the cross terms and multiplies tangents directly."
    },
    {
      "q": "In the worked example f(x1, x2) = ln(x1) + x1*x2 - sin(x2) at (2, 1), why is the adjoint of v1 equal to 1.5?",
      "options": ["It sums the two outgoing path contributions: 0.5 from ln(v1) and 1.0 from v1*v2", "It averages the two outgoing path contributions", "It multiplies the two outgoing path contributions", "It only uses the edge into v1*v2"],
      "answer": 0,
      "explain": "Because v1 feeds both v3 = ln(v1) and v4 = v1*v2, the multivariate chain rule adds both local contributions: 1*(1/2) + 1*1 = 1.5. Multiplying or averaging ignores how fan-out works in the chain rule."
    },
    {
      "q": "A function maps 2 inputs to 10,000 outputs. Which method computes the full Jacobian with the fewest passes?",
      "options": ["Reverse mode", "Central finite differences", "Symbolic expansion", "Forward mode"],
      "answer": 3,
      "explain": "Forward mode scales with the number of inputs (2 passes), while reverse mode scales with the number of outputs (10,000 passes). Reverse mode only wins when inputs outnumber outputs."
    },
    {
      "q": "Why does reverse-mode autodiff use more memory than forward mode during neural network training?",
      "options": ["It runs twice as many optimizer steps", "It must keep intermediate primal values from the forward pass to compute local derivatives in reverse", "It stores the full Hessian matrix", "It copies the model weights for every layer"],
      "answer": 1,
      "explain": "Local derivatives like 1/v1 or v1 in multiplication depend on forward-pass values, so those values must be stored until the backward sweep visits their node (unless recomputed via checkpointing)."
    }
  ]
}
```
