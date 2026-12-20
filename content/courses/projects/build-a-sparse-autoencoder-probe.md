---
title: "Project: build a sparse autoencoder probe"
summary: "Train a tiny sparse autoencoder with numpy on synthetic activations, measure reconstruction error and sparsity, and verify both with assertions."
---

A single neuron inside a language model rarely stands for one neat concept. Models pack more features than they have dimensions by mixing directions together, a habit called superposition. A sparse autoencoder (SAE) untangles those mixtures by projecting an activation into a wider space where only a few units switch on at once.

In this project you build the training and probing loop from scratch in numpy, check the forward pass and gradients against hand-computed numbers, and train on synthetic activations that live in superposition.

## What you will build

A complete sparse autoencoder probe in one Python script. It implements five functions: `forward` computes the hidden code and reconstruction, `losses` splits the objective into reconstruction error and an L1 sparsity penalty, `backward` computes exact gradients, `normalise_decoder` keeps every decoder direction at unit length, and `train_sae` fits the weights with Adam on synthetic superposed vectors. The assertions check the hand-worked forward pass, compare analytical gradients with finite differences, and verify that training cuts reconstruction error while keeping hidden codes sparse.

This mirrors the probing setup used in mechanistic interpretability on large language models. Researchers collect residual stream or MLP activations from a frozen model, train a wide SAE on those vectors, and inspect which hidden units fire on specific concepts. The synthetic dataset here keeps the geometry small enough to run in the browser while preserving the main difficulty: six true feature directions squeezed into four dimensions.

## The design

The encoder maps a dense activation into an overcomplete hidden layer, where the number of hidden units $m$ is larger than the input width $d$. A ReLU drops negative values to zero, and the decoder maps the sparse code back to the original space.

```mermaid
flowchart LR
    X["activation x (d)"] --> ENC["linear + bias"]
    ENC --> RELU["ReLU"]
    RELU --> Z["sparse code z (m > d)"]
    Z --> DEC["unit-norm decoder"]
    DEC --> XH["reconstruction x_hat (d)"]
    XH --> MSE["squared error vs x"]
    Z --> L1["L1 penalty lambda * |z|"]
    MSE --> LOSS["total loss"]
    L1 --> LOSS
    LOSS --> UPD["Adam step + row normalise"]
```

One constraint keeps the sparsity penalty honest. If the decoder rows were allowed to grow freely, the network could scale decoder rows up by ten and shrink the hidden code by ten, cutting the L1 penalty without changing the reconstruction at all. Normalising each row of the decoder matrix to unit Euclidean norm after every update closes that loophole.

## Step by step

1. **Encode.** Multiply the input batch $X$ by the encoder matrix $W_{\text{enc}}$, add the bias $b_{\text{enc}}$, and apply ReLU:
   $$z = \operatorname{ReLU}(X W_{\text{enc}} + b_{\text{enc}})$$
   Here $X$ has shape $(N, d)$ for $N$ examples of width $d$, $W_{\text{enc}}$ has shape $(d, m)$, $b_{\text{enc}}$ has shape $(m,)$, and $z$ is the sparse code of shape $(N, m)$.
2. **Decode.** Reconstruct the input with the decoder matrix $W_{\text{dec}}$ of shape $(m, d)$ and decoder bias $b_{\text{dec}}$ of shape $(d,)$:
   $$\hat{x} = z W_{\text{dec}} + b_{\text{dec}}$$
3. **Score reconstruction and sparsity.** Measure mean squared Euclidean error plus an L1 penalty weighted by $\lambda$:
   $$\mathcal{L} = \frac{1}{N}\sum_{i=1}^{N} \|\hat{x}_i - x_i\|_2^2 + \frac{\lambda}{N}\sum_{i=1}^{N} \|z_i\|_1$$
   Here $\lambda$ controls the trade-off between faithful reconstruction and few active units.
4. **Backpropagate.** Differentiate the loss with respect to $\hat{x}$, propagate through $W_{\text{dec}}$, add $\lambda / N$ where $z > 0$, mask by the ReLU derivative where pre-activations are positive, and collect gradients for $W_{\text{enc}}$ and $b_{\text{enc}}$.
5. **Update and normalise.** Apply an Adam step to all four parameters, then divide each row of $W_{\text{dec}}$ by its L2 norm (floored at a tiny positive constant to avoid division by zero).
6. **Generate superposed data.** Draw six unit-norm feature vectors in four dimensions. Build each synthetic activation by picking one random feature and multiplying it by a random amplitude between 0.8 and 1.5.
7. **Measure the probe.** Track initial and final total loss, reconstruction error, L1 penalty, and the active fraction (the share of entries in $z$ strictly greater than zero).

## The worked example

Before training on random data, check the math on a single hand-picked vector of width $d = 2$ with $m = 4$ hidden units and $\lambda = 0.25$ (illustrative numbers chosen so every step is exact). Let:

- $x = [1.0,\ 0.5]$
- $b_{\text{enc}} = [-0.2,\ -0.2,\ -0.2,\ -0.2]$ and $b_{\text{dec}} = [0.0,\ 0.0]$
- $W_{\text{enc}}$ rows: $[1,\ 0,\ -1,\ 0.5]$ and $[0,\ 1,\ 0.5,\ -1]$
- $W_{\text{dec}}$ rows: $[1,\ 0]$, $[0,\ 1]$, $[-1,\ 0]$, $[0,\ -1]$ (each row has unit norm)

| Step | Calculation | Result |
| --- | --- | --- |
| Pre-activation $a$ | $x W_{\text{enc}} + b_{\text{enc}}$ | $[0.8,\ 0.3,\ -0.95,\ -0.2]$ |
| Code $z$ | $\operatorname{ReLU}(a)$ | $[0.8,\ 0.3,\ 0.0,\ 0.0]$ |
| Active fraction | 2 positive entries out of 4 | $0.5$ |
| Reconstruction $\hat{x}$ | $z W_{\text{dec}} + b_{\text{dec}}$ | $[0.8,\ 0.3]$ |
| Residual $r$ | $\hat{x} - x$ | $[-0.2,\ -0.2]$ |
| Reconstruction loss | $(-0.2)^2 + (-0.2)^2$ | $0.08$ |
| L1 term | $0.8 + 0.3 + 0 + 0$ | $1.1$ |
| Total loss | $0.08 + 0.25 \times 1.1$ | $0.355$ |

Look at how the negative bias shrinks the active coordinates. Both coordinates of $\hat{x}$ fall 0.2 short of $x$, so the squared error is small at 0.08 while half the dictionary stays strictly zero. Raising $\lambda$ pushes those active values down further, trading a larger residual for a smaller L1 term.

## The code

Run the block below. It checks the worked example first, verifies the analytical encoder-bias gradient with a central finite difference, trains the SAE on 200 synthetic activations (6 features packed into 4 dimensions, using 8 hidden units), and runs all assertions.

```python
import numpy as np

def forward(X, W_enc, b_enc, W_dec, b_dec):
    pre = X @ W_enc + b_enc
    z = np.maximum(0.0, pre)
    x_hat = z @ W_dec + b_dec
    return pre, z, x_hat

def losses(X, z, x_hat, lam):
    recon = float(np.mean(np.sum((x_hat - X) ** 2, axis=1)))
    l1 = float(np.mean(np.sum(np.abs(z), axis=1)))
    return recon, l1, recon + lam * l1

def backward(X, pre, z, x_hat, W_dec, lam):
    n = X.shape[0]
    d_xhat = (2.0 / n) * (x_hat - X)
    d_W_dec = z.T @ d_xhat
    d_b_dec = np.sum(d_xhat, axis=0)
    d_z = d_xhat @ W_dec.T + (lam / n) * (z > 0)
    d_pre = d_z * (pre > 0)
    d_W_enc = X.T @ d_pre
    d_b_enc = np.sum(d_pre, axis=0)
    return d_W_enc, d_b_enc, d_W_dec, d_b_dec

def normalise_decoder(W_dec):
    norms = np.linalg.norm(W_dec, axis=1, keepdims=True)
    return W_dec / np.maximum(norms, 1e-8)

def train_sae(X, m=8, lam=0.08, lr=0.05, steps=500, seed=0):
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    W_dec = normalise_decoder(rng.normal(size=(m, d)))
    params = {
        "W_enc": W_dec.T.copy(),
        "b_enc": np.zeros(m),
        "W_dec": W_dec,
        "b_dec": np.zeros(d),
    }
    m_adam = {k: np.zeros_like(v) for k, v in params.items()}
    v_adam = {k: np.zeros_like(v) for k, v in params.items()}
    b1, b2, eps = 0.9, 0.999, 1e-8

    history = []
    for t in range(1, steps + 1):
        pre, z, x_hat = forward(X, params["W_enc"], params["b_enc"], params["W_dec"], params["b_dec"])
        recon, l1, total = losses(X, z, x_hat, lam)
        active = float(np.mean(z > 0))
        history.append((recon, l1, total, active))

        grads_tuple = backward(X, pre, z, x_hat, params["W_dec"], lam)
        grads = dict(zip(["W_enc", "b_enc", "W_dec", "b_dec"], grads_tuple))
        for k in params:
            m_adam[k] = b1 * m_adam[k] + (1.0 - b1) * grads[k]
            v_adam[k] = b2 * v_adam[k] + (1.0 - b2) * (grads[k] ** 2)
            m_hat = m_adam[k] / (1.0 - b1 ** t)
            v_hat = v_adam[k] / (1.0 - b2 ** t)
            params[k] = params[k] - lr * m_hat / (np.sqrt(v_hat) + eps)
        params["W_dec"] = normalise_decoder(params["W_dec"])
    return params, history

# 1. Worked example check
X_ex = np.array([[1.0, 0.5]])
W_enc_ex = np.array([[1.0, 0.0, -1.0, 0.5], [0.0, 1.0, 0.5, -1.0]])
b_enc_ex = np.array([-0.2, -0.2, -0.2, -0.2])
W_dec_ex = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
b_dec_ex = np.array([0.0, 0.0])

pre_ex, z_ex, x_hat_ex = forward(X_ex, W_enc_ex, b_enc_ex, W_dec_ex, b_dec_ex)
recon_ex, l1_ex, total_ex = losses(X_ex, z_ex, x_hat_ex, lam=0.25)
active_ex = float(np.mean(z_ex > 0))
print("worked z:", z_ex[0].round(3))
print("worked x_hat:", x_hat_ex[0].round(3))
print("worked recon:", round(recon_ex, 3), "l1:", round(l1_ex, 3), "total:", round(total_ex, 3))
print("worked active fraction:", round(active_ex, 3))

# Finite-difference check on b_enc[0]
_, d_b_enc_ex, _, _ = backward(X_ex, pre_ex, z_ex, x_hat_ex, W_dec_ex, lam=0.25)
delta = 1e-5
b_plus = b_enc_ex.copy()
b_plus[0] += delta
b_minus = b_enc_ex.copy()
b_minus[0] -= delta
_, z_p, xh_p = forward(X_ex, W_enc_ex, b_plus, W_dec_ex, b_dec_ex)
_, z_m, xh_m = forward(X_ex, W_enc_ex, b_minus, W_dec_ex, b_dec_ex)
num_grad = (losses(X_ex, z_p, xh_p, 0.25)[2] - losses(X_ex, z_m, xh_m, 0.25)[2]) / (2 * delta)
print("grad b_enc[0] exact vs numeric:", round(float(d_b_enc_ex[0]), 3), round(num_grad, 3))

# 2. Synthetic superposition task: 6 true features inside 4 dimensions
rng = np.random.default_rng(0)
features = normalise_decoder(rng.normal(size=(6, 4)))
idx = rng.integers(0, 6, size=200)
amps = rng.uniform(0.8, 1.5, size=(200, 1))
X_syn = features[idx] * amps

params, hist = train_sae(X_syn, m=8, lam=0.08, lr=0.05, steps=500, seed=0)
r0, l0, t0, a0 = hist[0]
r1, l1, t1, a1 = hist[-1]
print("init  recon:", round(r0, 3), "total:", round(t0, 3), "active:", round(a0, 3))
print("final recon:", round(r1, 3), "total:", round(t1, 3), "active:", round(a1, 3))

# Tests
assert np.allclose(z_ex[0], [0.8, 0.3, 0.0, 0.0])
assert np.allclose(x_hat_ex[0], [0.8, 0.3])
assert abs(recon_ex - 0.08) < 1e-9
assert abs(l1_ex - 1.1) < 1e-9
assert abs(total_ex - 0.355) < 1e-9
assert active_ex == 0.5
assert abs(float(d_b_enc_ex[0]) - num_grad) < 1e-5
assert np.all(np.linalg.norm(params["W_dec"], axis=1) <= 1.0 + 1e-6)
assert t1 < t0
assert r1 < 0.25 * r0
assert a1 < 0.5
print("all tests passed")
```

Notice how the worked example prints exact numbers that match the table, while the training run prints both start and end metrics so you can see the drop in reconstruction error alongside the fraction of active units.

## Extend it

1. Add a dead-unit check that counts how many hidden units never fire across the entire dataset, and print that count after training.
2. Compute the maximum cosine similarity between each true synthetic feature row and every learned decoder row to measure how cleanly the SAE recovered the six underlying directions.
3. Sweep $\lambda$ across several values from 0.01 to 0.3 and print a table comparing final reconstruction error against active fraction to expose the sparsity trade-off.

## Where this shows up in LLMs

Mechanistic interpretability teams train much larger sparse autoencoders on residual-stream and MLP activations to disentangle polysemantic neurons into readable features. Tracking reconstruction loss alongside sparsity mirrors the same trade-off you balance in this tiny probe.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does the training loop normalise each row of the decoder matrix to unit length after every update?",
      "options": [
        "To keep the encoder pre-activations negative",
        "To stop the model from shrinking hidden codes by inflating decoder rows to dodge the L1 penalty",
        "To guarantee that every hidden unit fires on at least one example",
        "To turn ReLU into a softmax layer"
      ],
      "answer": 1,
      "explain": "Without unit-norm decoder rows, scaling W_dec up and z down cuts the L1 term while keeping the reconstruction identical. Normalisation fixes the scale of each dictionary direction so sparsity stays meaningful."
    },
    {
      "q": "In the worked example with x = [1.0, 0.5] and lambda = 0.25, what is the total loss?",
      "options": [
        "0.08",
        "0.275",
        "0.355",
        "1.18"
      ],
      "answer": 2,
      "explain": "The reconstruction error is (-0.2)^2 + (-0.2)^2 = 0.08, and the weighted L1 term is 0.25 * (0.8 + 0.3) = 0.275, giving 0.355. Picking 1.18 forgets to multiply the L1 sum of 1.1 by lambda."
    },
    {
      "q": "What happens if you raise the L1 weight lambda while keeping everything else fixed?",
      "options": [
        "Active fraction tends to fall and reconstruction error tends to rise",
        "Both active fraction and reconstruction error fall to zero",
        "The encoder stops using ReLU",
        "Active fraction always moves toward 1.0"
      ],
      "answer": 0,
      "explain": "A stronger L1 penalty charges more for every positive hidden value, pushing more units to zero and shrinking active magnitudes, which raises reconstruction error."
    },
    {
      "q": "Why is the hidden layer wider than the input width in a sparse autoencoder probe?",
      "options": [
        "A narrower layer cannot compute dot products",
        "Superposed activations can hold more features than dimensions, so the probe needs extra slots to separate them",
        "The L1 penalty only works when m is divisible by d",
        "Adam requires more columns than rows"
      ],
      "answer": 1,
      "explain": "When six features share four dimensions, no four-unit basis can give each feature its own slot. An overcomplete hidden layer gives separate units room to represent separate features sparsely."
    }
  ]
}
```
