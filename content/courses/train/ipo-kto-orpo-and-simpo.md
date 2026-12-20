---
title: "IPO, KTO, ORPO and SimPO"
summary: "Four preference optimisation losses address different limits of DPO: overfitting deterministic pairs, requiring paired data, and needing a frozen reference model."
---

Direct preference optimisation (DPO) removes the separate reward model and the reinforcement learning loop. It still carries three awkward requirements: it can push margins to infinity on clean pairs, it needs paired answers to the same prompt, and it keeps a frozen reference model in memory. Four follow-up methods, IPO, KTO, ORPO and SimPO, each relax one or more of those constraints.

Drag left and right in the sketch below to move the log-ratio margin $h$. The cobalt curve shows the DPO loss and the signal curve shows the IPO loss, both drawn at $\beta = 0.5$ so they share one vertical axis. Watch how DPO keeps dropping forever as $h$ grows, while IPO reaches zero at its target margin and then climbs back up.

```p5
// @title DPO vs IPO loss as the margin grows
// @height 340
// @caption Drag left and right to change the margin h. Notice where each curve stops decreasing.
function sketch(p, size) {
  var hVal = 1.0;
  var beta = 0.5;
  var hMin = -1.0;
  var hMax = 3.0;
  var yMax = 4.2;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateH() {
    hVal = p.constrain(p.map(p.mouseX, 56, p.width - 24, hMin, hMax), hMin, hMax);
  }
  p.mouseDragged = updateH;
  p.mousePressed = updateH;
  function dpo(h) {
    return Math.log(1 + Math.exp(-beta * h));
  }
  function ipo(h) {
    var diff = h - 1 / (2 * beta);
    return diff * diff;
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 24, T = 28, B = p.height - 48;
    function X(h) { return L + ((h - hMin) / (hMax - hMin)) * (R - L); }
    function Y(v) { return B - (v / yMax) * (B - T); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) { p.line(L, Y(g), R, Y(g)); }
    p.line(X(1.0), T, X(1.0), B);
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 4; g++) { p.text(g, L - 8, Y(g)); }
    p.textAlign(p.CENTER, p.TOP);
    for (var t = -1; t <= 3; t++) { p.text(t, X(t), B + 6); }
    p.text("log-ratio margin h (beta = 0.5)", (L + R) / 2, B + 26);
    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    var px = X(hMin), py = Y(dpo(hMin));
    for (var s = hMin + 0.05; s <= hMax + 0.001; s += 0.05) {
      var nx = X(s), ny = Y(dpo(s));
      p.line(px, py, nx, ny);
      px = nx; py = ny;
    }
    p.stroke(255, 79, 31);
    p.strokeWeight(3);
    px = X(hMin); py = Y(Math.min(ipo(hMin), yMax));
    for (s = hMin + 0.05; s <= hMax + 0.001; s += 0.05) {
      nx = X(s); ny = Y(Math.min(ipo(s), yMax));
      p.line(px, py, nx, ny);
      px = nx; py = ny;
    }
    var yd = dpo(hVal), yi = ipo(hVal);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(X(hVal), T, X(hVal), B);
    p.noStroke();
    p.fill(36, 70, 216);
    p.circle(X(hVal), Y(yd), 10);
    p.fill(255, 79, 31);
    p.circle(X(hVal), Y(Math.min(yi, yMax)), 10);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("h = " + hVal.toFixed(2), L + 12, T + 12);
    p.fill(36, 70, 216);
    p.text("DPO loss: " + yd.toFixed(3), L + 12, T + 32);
    p.fill(255, 79, 31);
    p.text("IPO loss: " + yi.toFixed(3), L + 12, T + 52);
  };
}
```

## The idea

Each variant changes one piece of the DPO recipe while keeping the core idea of optimising the policy directly without a separate reward model.

**IPO** (Identity Preference Optimisation), from Azar et al. (2023), notices that DPO's logistic loss never stops rewarding a wider gap between the chosen response $y_w$ and the rejected response $y_l$. On deterministic pairs where one answer always wins, DPO pushes the policy away from the reference even when $\beta$ is large. IPO swaps the logistic loss for a squared error around a finite target gap, so the gradient vanishes once the margin hits its target.

**KTO** (Kahneman-Tversky Optimisation), from Ethayarajh et al. (2024), removes the requirement for paired comparisons. Real logs often carry only a thumbs-up or thumbs-down per reply. KTO scores each single example against a batch-level reference point and applies separate weights for desirable and undesirable outputs.

**ORPO** (Odds Ratio Preference Optimisation), from Hong et al. (2024), removes the frozen reference model and folds supervised fine-tuning and preference alignment into one stage. It adds a penalty on the log odds ratio between the chosen and rejected responses directly to the standard negative log-likelihood on the chosen response.

**SimPO** (Simple Preference Optimisation), from Meng et al. (2024), also drops the reference model. It defines the implicit reward as the length-normalised average log-probability of the sequence, and adds a target reward margin $\gamma$ so the policy must separate winner and loser clearly before the loss flattens.

## The formulas

Let $d(y) = \log \pi_\theta(y \mid x) - \log \pi_{\text{ref}}(y \mid x)$ be the log-ratio against the frozen reference $\pi_{\text{ref}}$, and let $h = d(y_w) - d(y_l)$ be the margin between chosen response $y_w$ and rejected response $y_l$. Let $\sigma(z) = 1 / (1 + e^{-z})$ be the sigmoid and $|y|$ be the token count of response $y$.

$$
\mathcal{L}_{\text{IPO}} = \left(h - \frac{1}{2\beta}\right)^2
$$

Here $\beta > 0$ sets the target margin $1/(2\beta)$. When $h$ exceeds that target, the squared penalty pulls it back down.

$$
\mathcal{L}_{\text{KTO}} = \begin{cases} 1 - \lambda_D\,\sigma\!\big(\beta\,d(y) - z_0\big) & \text{if } y \text{ is desirable} \\ 1 - \lambda_U\,\sigma\!\big(z_0 - \beta\,d(y)\big) & \text{if } y \text{ is undesirable} \end{cases}
$$

Here $z_0$ is a batch estimate of the expected implied reward under mismatched prompt-response pairs (approximating the KL divergence), and $\lambda_D, \lambda_U > 0$ weight desirable and undesirable examples.

$$
\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{SFT}}(y_w \mid x) - \lambda \log \sigma\!\left(\log \frac{\operatorname{odds}_\theta(y_w \mid x)}{\operatorname{odds}_\theta(y_l \mid x)}\right)
$$

Here $\operatorname{odds}_\theta(y \mid x) = p_\theta(y \mid x) / (1 - p_\theta(y \mid x))$, with $p_\theta(y \mid x) = \exp\!\big(\frac{1}{|y|}\log \pi_\theta(y \mid x)\big)$ as the geometric-mean per-token probability, $\mathcal{L}_{\text{SFT}}$ is the average negative log-likelihood on $y_w$, and $\lambda > 0$ weights the odds-ratio term.

$$
\mathcal{L}_{\text{SimPO}} = -\log \sigma\!\left(\frac{\beta}{|y_w|}\log \pi_\theta(y_w \mid x) - \frac{\beta}{|y_l|}\log \pi_\theta(y_l \mid x) - \gamma\right)
$$

Here $\beta > 0$ scales the length-normalised log-probabilities and $\gamma > 0$ is the target reward margin.

## The worked example

The numbers below are illustrative, made up to show every step of the arithmetic. Take one preference example with $|y_w| = 10$ tokens and $|y_l| = 20$ tokens:

| Quantity | Chosen $y_w$ | Rejected $y_l$ |
|---|---|---|
| $\log \pi_\theta(y \mid x)$ | $-12.0$ | $-26.0$ |
| $\log \pi_{\text{ref}}(y \mid x)$ | $-14.0$ | $-25.0$ |
| Log-ratio $d(y)$ | $+2.0$ | $-1.0$ |
| Average log-prob $\frac{1}{\|y\|}\log\pi_\theta$ | $-1.20$ | $-1.30$ |

With $\beta = 0.1$, the margin is $h = 2.0 - (-1.0) = 3.0$.

- **DPO (baseline).** $\beta h = 0.300$, $\sigma(0.300) = 0.574$, so the loss is $-\ln(0.574) = 0.554$.
- **IPO.** The target margin is $1 / (2 \times 0.1) = 5.000$. The gap is $3.0 - 5.0 = -2.0$, so the loss is $(-2.0)^2 = 4.000$. If $h$ kept rising to $20.0$, DPO would drop to $0.127$ while IPO would climb sharply to $225.000$.
- **KTO.** Use illustrative $z_0 = 0.08$ and $\lambda_D = \lambda_U = 1.0$. The implied rewards are $r_w = 0.200$ and $r_l = -0.100$. For the desirable example, $1 - \sigma(0.200 - 0.080) = 0.470$. For the undesirable example, $1 - \sigma(0.080 - (-0.100)) = 0.455$. Their mean is $0.463$.
- **ORPO.** With $\lambda = 0.1$, the geometric-mean token probabilities are $p_w = e^{-1.20} = 0.301$ and $p_l = e^{-1.30} = 0.273$. The odds are $0.431$ and $0.375$, giving log odds ratio $\ln(0.431 / 0.375) = 0.140$. The odds-ratio loss is $-\ln\sigma(0.140) = 0.626$. Adding $\mathcal{L}_{\text{SFT}} = 1.200$ gives $1.200 + 0.1 \times 0.626 = 1.263$.
- **SimPO.** Use $\beta = 2.0$ and $\gamma = 0.5$. The rewards are $2.0 \times (-1.20) = -2.400$ and $2.0 \times (-1.30) = -2.600$. Subtracting $\gamma$ gives margin $-2.400 - (-2.600) - 0.500 = -0.300$. The sigmoid is $0.426$, and the loss is $-\ln(0.426) = 0.854$.

## Code

This Python block reproduces every number above using only the standard library.

```python
import math

def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))

# Illustrative single example (made up, not measured)
len_w, len_l = 10, 20
logp_w_pol, logp_w_ref = -12.0, -14.0
logp_l_pol, logp_l_ref = -26.0, -25.0

beta = 0.1
d_w = logp_w_pol - logp_w_ref
d_l = logp_l_pol - logp_l_ref
h = d_w - d_l
print("d_w", round(d_w, 3), "d_l", round(d_l, 3), "h", round(h, 3))

# DPO vs IPO
dpo_loss = -math.log(sigmoid(beta * h))
ipo_target = 1.0 / (2.0 * beta)
ipo_loss = (h - ipo_target) ** 2
print("DPO loss:", round(dpo_loss, 3))
print("IPO target:", round(ipo_target, 3), "loss:", round(ipo_loss, 3))
for h_test in (3.0, 6.0, 20.0):
    print(f"h={h_test}: DPO={-math.log(sigmoid(beta * h_test)):.3f}, IPO={(h_test - ipo_target) ** 2:.3f}")

# KTO (unpaired, illustrative reference point z0 = 0.08)
z0, lam_d, lam_u = 0.08, 1.0, 1.0
loss_w = 1.0 - lam_d * sigmoid(beta * d_w - z0)
loss_l = 1.0 - lam_u * sigmoid(z0 - beta * d_l)
print("KTO loss_w:", round(loss_w, 3), "loss_l:", round(loss_l, 3), "mean:", round(0.5 * (loss_w + loss_l), 3))

# ORPO (reference-free, lambda = 0.1)
avg_w, avg_l = logp_w_pol / len_w, logp_l_pol / len_l
p_w, p_l = math.exp(avg_w), math.exp(avg_l)
odds_w, odds_l = p_w / (1.0 - p_w), p_l / (1.0 - p_l)
log_or = math.log(odds_w / odds_l)
or_loss = -math.log(sigmoid(log_or))
sft_loss = -avg_w
print("ORPO p_w:", round(p_w, 3), "p_l:", round(p_l, 3), "log_or:", round(log_or, 3))
print("ORPO or_loss:", round(or_loss, 3), "sft:", round(sft_loss, 3), "total:", round(sft_loss + 0.1 * or_loss, 3))

# SimPO (reference-free, beta = 2.0, gamma = 0.5)
beta_s, gamma = 2.0, 0.5
r_w_s, r_l_s = beta_s * avg_w, beta_s * avg_l
margin_s = r_w_s - r_l_s - gamma
simpo_loss = -math.log(sigmoid(margin_s))
print("SimPO r_w:", round(r_w_s, 3), "r_l:", round(r_l_s, 3), "margin:", round(margin_s, 3), "loss:", round(simpo_loss, 3))
```

## Where this shows up in LLMs

Teams pick among these losses based on data shape and memory budget. KTO fits feedback logs that only collect single thumbs-up or thumbs-down clicks instead of pairwise comparisons. ORPO and SimPO save the memory and forward-pass compute of loading a frozen reference model during fine-tuning, while IPO protects small or noisy preference sets from drifting too far when pairs are easy to separate.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which loss removes the need for paired chosen-and-rejected responses to the same prompt?",
      "options": ["IPO", "SimPO", "KTO", "ORPO"],
      "answer": 2,
      "explain": "KTO scores single desirable or undesirable replies against a batch-level reference point z0. IPO, ORPO and SimPO all compare a chosen response against a rejected response."
    },
    {
      "q": "In the worked example with beta = 0.1, what happens when the margin h rises from 6.0 to 20.0?",
      "options": [
        "Both DPO and IPO drop toward zero",
        "DPO keeps falling from 0.437 to 0.127 while IPO rises from 1.000 to 225.000",
        "IPO stays at 0.000 while DPO rises sharply",
        "Both losses remain constant after h = 5.0"
      ],
      "answer": 1,
      "explain": "IPO squares the distance from its target margin 1/(2*beta) = 5.0, so overshooting pushes the loss up quickly. DPO uses -log sigmoid, which decreases forever as h grows."
    },
    {
      "q": "Why do both ORPO and SimPO divide log-probabilities by the response length |y|?",
      "options": [
        "To match the vocabulary size of the tokenizer",
        "To make the reference model run twice as fast",
        "To remove dependence on total sequence length when comparing shorter and longer replies",
        "To turn negative log-probabilities into positive integers"
      ],
      "answer": 2,
      "explain": "Summing log-probabilities scales with sequence length, which can bias the model toward overly long or short replies. Dividing by |y| yields an average per-token score."
    },
    {
      "q": "What memory saving do ORPO and SimPO share compared with DPO, IPO and KTO?",
      "options": [
        "They do not need to keep a frozen reference model in memory",
        "They require no gradients during backward passes",
        "They remove the softmax layer from the transformer",
        "They eliminate the chosen response from the dataset"
      ],
      "answer": 0,
      "explain": "ORPO and SimPO compute their preference losses solely from the policy being trained, saving the memory and forward pass of the reference copy."
    }
  ]
}
```
