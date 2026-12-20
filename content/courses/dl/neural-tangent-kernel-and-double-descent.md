---
title: "Neural tangent kernel and double descent"
summary: "Wide networks behave like kernel machines under the neural tangent kernel, helping explain why overparameterised models can improve past the interpolation threshold."
---

Classical statistics warns against giving a model more parameters than training examples: test error drops at first, then climbs sharply as the model memorises noise. Modern neural networks routinely violate that rule and generalise well with far more parameters than data points. Two ideas help explain why: the neural tangent kernel (NTK) links wide network training to linear regression, and double descent shows what happens to test error right at and past the interpolation threshold.

Click either button in the sketch below to compare the unregularised minimum-norm curve ($\lambda = 0$) with ridge regularisation ($\lambda = 0.5$) across feature counts $p$ for $n = 20$ training points. Watch the sharp spike at $p = n = 20$ vanish when ridge regularisation damps the tiny singular value.

```p5
// @title Double descent at the interpolation threshold (n = 20)
// @height 340
// @caption Click either button to compare minimum-norm (lambda = 0) with ridge (lambda = 0.5).
function sketch(p, size) {
  var useRidge = false;
  var ps = [4, 12, 18, 20, 22, 40, 80];
  var mse0 = [0.412, 0.454, 7.476, 27.673, 10.119, 1.062, 0.479];
  var mseR = [0.403, 0.354, 0.480, 0.711, 0.691, 0.706, 0.431];

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () {
    if (p.mouseX < 0 || p.mouseX > p.width || p.mouseY < 0 || p.mouseY > p.height) { return; }
    if (p.mouseY >= 10 && p.mouseY <= 42) {
      if (p.mouseX >= 18 && p.mouseX <= 198) { useRidge = false; }
      if (p.mouseX >= 210 && p.mouseX <= 390) { useRidge = true; }
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 58, R = p.width - 28, T = 56, B = p.height - 48;
    var yMax = useRidge ? 1.2 : 30.0;
    function X(val) {
      var idx = 0;
      for (var i = 0; i < ps.length; i++) { if (ps[i] === val) { idx = i; } }
      return L + (idx / (ps.length - 1)) * (R - L);
    }
    function Y(v) { return B - (v / yMax) * (B - T); }

    p.textSize(13);
    p.strokeWeight(1.5);
    p.stroke(useRidge ? p.color(20, 24, 31, 30) : p.color(255, 79, 31));
    p.fill(useRidge ? p.color(250, 250, 251) : p.color(255, 79, 31));
    p.rect(18, 12, 180, 28, 6);
    p.noStroke();
    p.fill(useRidge ? p.color(20, 24, 31) : p.color(250, 250, 251));
    p.textAlign(p.CENTER, p.CENTER);
    p.text("No ridge (lambda = 0)", 108, 26);

    p.stroke(useRidge ? p.color(36, 70, 216) : p.color(20, 24, 31, 30));
    p.fill(useRidge ? p.color(36, 70, 216) : p.color(250, 250, 251));
    p.rect(210, 12, 180, 28, 6);
    p.noStroke();
    p.fill(useRidge ? p.color(250, 250, 251) : p.color(20, 24, 31));
    p.text("Ridge (lambda = 0.5)", 300, 26);

    // Axes and grid
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(L, Y(yMax / 2), R, Y(yMax / 2));
    p.line(X(20), T, X(20), B);
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    // Curve
    var data = useRidge ? mseR : mse0;
    p.stroke(useRidge ? p.color(36, 70, 216) : p.color(255, 79, 31));
    p.strokeWeight(3);
    p.noFill();
    p.beginShape();
    for (var i = 0; i < ps.length; i++) { p.vertex(X(ps[i]), Y(data[i])); }
    p.endShape();

    for (i = 0; i < ps.length; i++) {
      p.noStroke();
      p.fill(ps[i] === 20 ? p.color(14, 140, 122) : (useRidge ? p.color(36, 70, 216) : p.color(255, 79, 31)));
      p.circle(X(ps[i]), Y(data[i]), ps[i] === 20 ? 11 : 7);
    }

    p.noStroke();
    p.fill(14, 140, 122);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("p = n = 20: " + data[3].toFixed(2), X(20) + 10, Y(data[3]) + (useRidge ? -12 : 4));

    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text(yMax.toFixed(1), L - 8, T);
    p.text((yMax / 2).toFixed(1), L - 8, Y(yMax / 2));
    p.text("0.0", L - 8, B);
    p.textAlign(p.CENTER, p.TOP);
    for (i = 0; i < ps.length; i++) { p.text(ps[i], X(ps[i]), B + 6); }
    p.text("Number of random features p  (note rescaled y-axis)", (L + R) / 2, B + 26);
  };
}
```

## The idea

When a neural network becomes very wide, each individual weight barely moves during gradient descent. Because the change $\theta - \theta_0$ is tiny, a straight-line approximation around the initial weights $\theta_0$ stays accurate throughout training. The network behaves like a linear model built on fixed gradient features, measured by the **neural tangent kernel** (NTK), introduced by Jacot, Gabriel, and Hongler in "Neural Tangent Kernel: Convergence and Generalization in Neural Networks" (2018).

**Double descent**, described by Belkin, Hsu, Ma, and Mandal in "Reconciling modern machine-learning practice and the classical bias-variance trade-off" (2019), tracks test error as model capacity grows past the **interpolation threshold** (where the model has just enough freedom to fit every training point exactly, $p \approx n$):

- Below $n$, error drops then rises as the model starts chasing noise.
- Right at $p = n$, the design matrix is nearly square and often has a tiny smallest singular value $\sigma_{\min}$. Fitting noisy targets forces huge weights that explode on new data.
- Past $n$, extra parameters let gradient descent pick the shortest weight vector that still fits the data. That minimum-norm solution spreads the fit smoothly across directions, pulling test error back down.

## The formulas

Expanding network output $f(x; \theta)$ to first order around initialisation $\theta_0$:

$$
f(x; \theta) \approx f(x; \theta_0) + \nabla_\theta f(x; \theta_0)^\top (\theta - \theta_0)
$$

The neural tangent kernel matrix has entries:

$$
\Theta(x, x') = \nabla_\theta f(x; \theta_0)^\top \nabla_\theta f(x'; \theta_0)
$$

Here $\nabla_\theta f$ is the gradient of the network output with respect to parameters $\theta$. Under squared loss $L = \frac{1}{2} \|f - y\|^2$ and learning rate $\eta$, one linearised gradient step changes predictions by $\Delta f \approx -\eta \Theta (f - y)$.

For a linear or random-feature matrix $\Phi \in \mathbb{R}^{n \times p}$ with $p > n$, the minimum-$\ell_2$-norm interpolator is:

$$
\hat{w} = \Phi^\top (\Phi \Phi^\top)^{-1} y
$$

Adding ridge regularisation $\lambda > 0$ replaces $\Phi^\top \Phi$ with $\Phi^\top \Phi + \lambda I$, bounding how much a tiny singular value $\sigma_{\min}$ can amplify noise.

## The worked example

**Tiny NTK step.** Take a two-unit ReLU network $f(x; \theta) = v_1 \operatorname{ReLU}(w_1 x) + v_2 \operatorname{ReLU}(w_2 x)$ with $\theta_0 = (w_1, w_2, v_1, v_2) = (1, -1, 0.5, -0.5)$, inputs $x = [1, -1]$, and targets $y = [1.5, -0.5]$. At initialisation, $f_0 = [0.5, -0.5]$.

The Jacobian rows $\nabla_\theta f(x; \theta_0)$ are $[0.5, 0, 1, 0]$ for $x = 1$ and $[0, 0.5, 0, 1]$ for $x = -1$. Thus $\Theta = J J^\top$ is diagonal with entries $0.5^2 + 1^2 = 1.25$ on the diagonal and $0$ off the diagonal. After one step with $\eta = 0.05$, the linearised NTK predicts $f_1 = [0.5625, -0.5000]$, while the exact nonlinear network gives $[0.5638, -0.5000]$ (a maximum gap of just $0.0012$). Notice the second output does not move because $f_0(-1)$ already equals its target $-0.5$.

**Double descent.** Using a seeded synthetic problem (`n_train = 20`, 10 input dimensions, linear target plus Gaussian noise of standard deviation 0.35, tested on 400 points) with nested ReLU random features:

| Features $p$ | Smallest singular value $\sigma_{\min}$ | Test MSE ($\lambda = 0$) | Test MSE ($\lambda = 0.5$) |
|---|---|---|---|
| 4 | $1.777$ | $0.412$ | $0.403$ |
| 12 | $0.347$ | $0.454$ | $0.354$ |
| 18 | $0.094$ | $7.476$ | $0.480$ |
| 20 | $0.029$ | $27.673$ | $0.711$ |
| 22 | $0.086$ | $10.119$ | $0.691$ |
| 40 | $0.434$ | $1.062$ | $0.706$ |
| 80 | $1.069$ | $0.479$ | $0.431$ |

Right at $p = 20$, $\sigma_{\min}$ collapses to $0.029$ and unregularised test MSE shoots up to $27.673$. By $p = 80$, $\sigma_{\min}$ rebounds to $1.069$ and test MSE falls back down to $0.479$. With $\lambda = 0.5$, the peak drops to $0.711$.

## Code

This script reproduces both the toy NTK comparison and the double-descent table.

```python
import numpy as np

def forward(x, theta):
    w1, w2, v1, v2 = theta
    return v1 * max(0.0, w1 * x) + v2 * max(0.0, w2 * x)

def grad_theta(x, theta):
    w1, w2, v1, v2 = theta
    a1 = 1.0 if w1 * x > 0 else 0.0
    a2 = 1.0 if w2 * x > 0 else 0.0
    return np.array([v1 * a1 * x, v2 * a2 * x, max(0.0, w1 * x), max(0.0, w2 * x)])

theta0 = np.array([1.0, -1.0, 0.5, -0.5])
xs = np.array([1.0, -1.0])
ys = np.array([1.5, -0.5])
f0 = np.array([forward(x, theta0) for x in xs])
J = np.vstack([grad_theta(x, theta0) for x in xs])
K = J @ J.T
eta = 0.05
theta1 = theta0 - eta * (J.T @ (f0 - ys))
f1_actual = np.array([forward(x, theta1) for x in xs])
f1_ntk = f0 - eta * (K @ (f0 - ys))
print("Theta:\n", np.round(K, 3))
print("actual f1:", np.round(f1_actual, 4), "NTK f1:", np.round(f1_ntk, 4),
      "diff:", round(float(np.max(np.abs(f1_actual - f1_ntk))), 4))

rng = np.random.default_rng(0)
n_train, n_test, d_in = 20, 400, 10
true_w = rng.normal(size=d_in) / np.sqrt(d_in)
X_tr = rng.normal(size=(n_train, d_in))
y_tr = X_tr @ true_w + 0.35 * rng.normal(size=n_train)
X_te = rng.normal(size=(n_test, d_in))
y_te = X_te @ true_w + 0.35 * rng.normal(size=n_test)
W = rng.normal(size=(d_in, 80)) / np.sqrt(d_in)
Ptr_all = np.maximum(0.0, X_tr @ W)
Pte_all = np.maximum(0.0, X_te @ W)

for p in (4, 12, 18, 20, 22, 40, 80):
    Ptr, Pte = Ptr_all[:, :p], Pte_all[:, :p]
    s_min = float(np.linalg.svd(Ptr, compute_uv=False)[-1])
    w0 = np.linalg.pinv(Ptr) @ y_tr
    wr = np.linalg.solve(Ptr.T @ Ptr + 0.5 * np.eye(p), Ptr.T @ y_tr)
    mse0 = float(np.mean((Pte @ w0 - y_te) ** 2))
    mser = float(np.mean((Pte @ wr - y_te) ** 2))
    print(f"p={p:>2} s_min={s_min:.3f} mse0={mse0:.3f} mse_ridge={mser:.3f}")
```

## Where this shows up in LLMs

Large language models operate well beyond the classical interpolation regime, so double descent helps frame why scaling parameter counts alongside data can keep improving test loss rather than causing runaway overfitting. NTK analysis gives intuition for optimisation in very wide layers and motivated width-aware scaling rules, though real LLMs still train outside the pure lazy NTK regime so they can learn new internal representations rather than relying only on fixed initial features.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the neural tangent kernel view, why does a very wide network behave like a linear model during training?",
      "options": [
        "Its ReLU activations turn into identity functions",
        "Each weight changes very little from initialisation, so a first-order Taylor expansion stays accurate",
        "It uses only a single training example per epoch",
        "It removes all bias parameters from every layer"
      ],
      "answer": 1,
      "explain": "When theta stays close to theta_0, f(x; theta) is well approximated by f(x; theta_0) plus the linear gradient term, making training evolve like kernel regression."
    },
    {
      "q": "In the double-descent experiment (n = 20), what causes the huge test MSE spike of 27.673 at p = 20?",
      "options": [
        "The smallest singular value shrinks to 0.029, amplifying label noise in the unregularised fit",
        "The test set changes at p = 20",
        "The learning rate doubles automatically",
        "ReLU outputs become strictly negative at p = 20"
      ],
      "answer": 0,
      "explain": "Right at the interpolation threshold p = n, the feature matrix is nearly singular (s_min = 0.029), forcing huge weights that overfit noise."
    },
    {
      "q": "What happened in the worked example when ridge regularisation (lambda = 0.5) was added at p = 20?",
      "options": [
        "Test MSE increased further above 50",
        "The model stopped fitting all training features",
        "The smallest singular value became negative",
        "Test MSE dropped sharply from 27.673 to 0.711"
      ],
      "answer": 3,
      "explain": "Adding lambda * I prevents near-zero singular values from exploding the weights, suppressing the interpolation spike."
    },
    {
      "q": "In the tiny NTK worked example, why is the second entry of the output unchanged after one step?",
      "options": [
        "Its gradient vector is all zeros",
        "The learning rate is zero for the second sample",
        "Its initial prediction (-0.5) already matches its target (-0.5), so the error is zero",
        "ReLU is undefined at x = -1"
      ],
      "answer": 2,
      "explain": "Because f0(-1) - y(-1) = 0 and the NTK matrix is diagonal, the update on the second point is zero. Its gradient [0, 0.5, 0, 1] is nonzero."
    }
  ]
}
```
