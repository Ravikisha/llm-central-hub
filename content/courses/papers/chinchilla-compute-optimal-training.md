---
title: "Training compute-optimal models (Chinchilla)"
summary: "Hoffmann et al. (2022) showed that, for a fixed compute budget, parameters and training tokens should grow together. Work the numbers, then reproduce the split."
---

Hoffmann, Borgeaud, Mensch and colleagues, "Training Compute-Optimal Large Language Models" (2022). The paper asks a question that sounds simple and was not being answered well: if you have a fixed amount of compute, how big should the model be, and how much data should it see? Earlier large models were built with a large parameter count and a modest amount of training data. This lesson works through the paper's answer, the arithmetic behind it, and a plan to test it on a small budget.

## The problem

Training a language model costs compute, and the budget is fixed in advance. Spend it on a bigger model and you can train that model on less data. Spend it on more data and you need a smaller model. The question is which split gives the lowest loss for the budget.

Before this paper, the common practice leaned towards large models trained on relatively few tokens. The paper argues that this leaves performance on the table, because those models are undertrained for their size.

## The contribution

The paper's main claim is that, for a given compute budget, model size and training tokens should scale in step. Double the compute, and both the parameter count and the token count should grow by a comparable factor. The paper fits this from many training runs and states it as a tradeoff, not a single fixed ratio.

A useful summary for practitioners is the rule of thumb that the number of training tokens should be about 20 times the number of parameters. Treat that as a rule of thumb. It is a summary of the paper's fits at the scales studied, and it is not a law of nature. The paper's own model, Chinchilla, has 70 billion parameters and was trained on 1.4 trillion tokens, which is almost exactly that ratio.

## The method

The compute of training a dense transformer is approximately

$$
C \approx 6\, N\, D
$$

Here $C$ is the total training compute in floating-point operations, $N$ is the number of parameters, and $D$ is the number of training tokens. The factor of 6 comes from roughly two operations per parameter per token in the forward pass and about four more in the backward pass. This is an approximation, and it ignores some costs such as attention over long contexts.

Now fix $C$ and ask which $N$ and $D$ are best. The picture below holds the budget at $10^{21}$ FLOPs. Drag the point along the blue curve. Each position spends the same compute, because $N$ times $D$ stays fixed. The teal line marks $D = 20 N$. Where the two cross is the balanced split.

```p5
// @title Equal compute, different splits
// @height 340
// @caption Drag the point along the blue curve. Every position spends 1e21 FLOPs, but the tokens per parameter change.
function sketch(p, size) {
  var C = 1e21;
  var t = 0.5;
  var LX0 = 8, LX1 = 12, LY0 = 7, LY1 = 13;
  var PL = 64, PR = 20, PT = 16, PB = 40;
  var k = Math.log10(C / 6);
  function xOf(l) { return PL + (l - LX0) / (LX1 - LX0) * (p.width - PL - PR); }
  function yOf(l) { return p.height - PB - (l - LY0) / (LY1 - LY0) * (p.height - PT - PB); }
  function fmt(n) { return n >= 1e9 ? (n / 1e9).toFixed(2) + "B" : (n / 1e6).toFixed(0) + "M"; }
  function inside() { return p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height; }
  function setT(mx) {
    t = (mx - PL) / (p.width - PL - PR);
    t = Math.max(0, Math.min(1, t));
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () { if (inside()) setT(p.mouseX); };
  p.mouseDragged = function () { setT(p.mouseX); };
  p.keyPressed = function () {
    if (!inside()) return;
    if (p.keyCode === p.LEFT_ARROW) { t = Math.max(0, t - 0.01); return false; }
    if (p.keyCode === p.RIGHT_ARROW) { t = Math.min(1, t + 0.01); return false; }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var a = LX0; a <= LX1; a++) p.line(xOf(a), PT, xOf(a), p.height - PB);
    for (var b = LY0; b <= LY1; b++) p.line(PL, yOf(b), p.width - PR, yOf(b));
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.CENTER, p.TOP);
    for (var c = LX0; c <= LX1; c++) p.text("1e" + c, xOf(c), p.height - PB + 6);
    p.textAlign(p.RIGHT, p.CENTER);
    for (var d = LY0; d <= LY1; d++) p.text("1e" + d, PL - 8, yOf(d));
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("N, parameters", p.width - PR, p.height - 2);
    p.textAlign(p.LEFT, p.TOP);
    p.text("D, tokens", PL + 8, PT + 2);
    // D = 20 N (teal)
    var top = Math.min(LX1, LY1 - 1.301);
    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    p.line(xOf(LX0), yOf(LX0 + 1.301), xOf(top), yOf(top + 1.301));
    // equal compute, D = C / (6N) (cobalt)
    p.stroke(36, 70, 216);
    p.line(xOf(LX0), yOf(k - LX0), xOf(LX1), yOf(k - LX1));
    // balanced point
    var lb = (k - 1.301) / 2;
    p.noStroke();
    p.fill(14, 140, 122);
    p.circle(xOf(lb), yOf(lb + 1.301), 10);
    // the draggable point
    var l = LX0 + t * (LX1 - LX0);
    var lD = k - l;
    p.fill(255, 79, 31);
    p.circle(xOf(l), yOf(lD), 14);
    // readouts
    var N = Math.pow(10, l), D = Math.pow(10, lD);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("N = " + fmt(N) + " parameters", PL + 8, p.height - PB - 58);
    p.text("D = " + fmt(D) + " tokens", PL + 8, p.height - PB - 40);
    p.text("D / N = " + (D / N).toFixed(1) + " tokens per parameter", PL + 8, p.height - PB - 22);
    // legend
    p.textAlign(p.RIGHT, p.TOP);
    p.fill(36, 70, 216);
    p.text("blue: 1e21 FLOPs", p.width - PR, PT + 2);
    p.fill(14, 140, 122);
    p.text("teal: D = 20 N", p.width - PR, PT + 20);
  };
}
```

The sketch is the whole idea in one picture. Every point on the blue curve is a valid way to spend the budget. The orange point shows what happens if you move along it. Moving left gives a model with fewer parameters and many more tokens. Moving right gives a bigger model that sees fewer tokens. The teal dot is where the tokens per parameter equal 20.

## The worked example

Take $C = 10^{21}$ FLOPs and assume the balanced rule $D = 20 N$. Substitute into the compute formula:

$$
C = 6 \cdot N \cdot 20 N = 120\, N^2
$$

Solve for $N$. Divide by 120 to get $N^2 = 10^{21} / 120 \approx 8.33 \times 10^{18}$, then take the square root, so $N \approx 2.89 \times 10^9$. That is about **2.9 billion parameters**. The token count is $D = 20 N \approx 5.77 \times 10^{10}$, about **58 billion tokens**. Check the product: $6 \times 2.89 \times 10^9 \times 5.77 \times 10^{10} \approx 1.0 \times 10^{21}$.

Now compare a different split at the same budget. Take a model twice as large, with $2N \approx 5.77$ billion parameters, and give it half the tokens, $D / 2 \approx 28.9$ billion. The compute is $6 \times 5.77 \times 10^9 \times 2.89 \times 10^{10} \approx 1.0 \times 10^{21}$, the same as before. The tokens per parameter are now $28.9 / 5.77 = 5$, not 20.

The arithmetic cannot say which of the two models is better. It only shows that they cost the same. The paper's fitted loss curves favour the split near 20 tokens per parameter for this budget, and that is the result to test, not the arithmetic.

## Try it in Python

This script solves the balanced split for any budget and ratio, checks the compute identity, and runs the twice-as-large comparison. It also checks the paper's own model, using the numbers quoted above.

```python
import numpy as np

C = 1e21  # training budget in FLOPs

def split(C, tokens_per_param=20.0):
    # C = 6 * N * D and D = r * N, so C = 6 * r * N^2 and N = sqrt(C / (6 r))
    N = np.sqrt(C / (6.0 * tokens_per_param))
    D = tokens_per_param * N
    return N, D

N, D = split(C)
print("balanced N (billions):", round(N / 1e9, 3))
print("balanced D (billions of tokens):", round(D / 1e9, 3))
print("check 6ND / C:", round(6 * N * D / C, 6))

N2, D2 = 2 * N, D / 2   # twice the parameters, half the tokens
print("alt N (billions):", round(N2 / 1e9, 3))
print("alt D (billions of tokens):", round(D2 / 1e9, 3))
print("alt check 6ND / C:", round(6 * N2 * D2 / C, 6))
print("alt tokens per parameter:", round(D2 / N2, 3))

for r in [5, 10, 20, 40]:
    n, d = split(C, r)
    print("ratio", r, "N (billions):", round(n / 1e9, 2), "D (billions):", round(d / 1e9, 1))

# Chinchilla itself: 70B parameters, 1.4T tokens
print("Chinchilla tokens per parameter:", round(1.4e12 / 70e9, 3))
print("Chinchilla 6ND (FLOPs):", f"{6 * 70e9 * 1.4e12:.3e}")
print("balanced N for that budget (billions):", round(split(6 * 70e9 * 1.4e12)[0] / 1e9, 1))
```

Run it and the ratio sweep shows the tradeoff directly. At a fixed budget, a higher tokens-per-parameter ratio gives a smaller model, and every row spends the same compute.

## What to reproduce

The paper's experiments used very large runs, so reproduce the method on a budget you can afford. The plan has four steps.

1. **Pick budgets.** Choose three or four budgets, spaced a factor of 10 apart, from about $10^{17}$ to $10^{19}$ FLOPs on a single GPU.
2. **Sweep splits.** For each budget, train models at four or five sizes. For each size, set the token count to budget divided by $6N$, so every run in a row costs the same.
3. **Find the optimum.** For each budget, find the size with the lowest validation loss. Plot those best sizes against budget on log-log axes.
4. **Read the slopes.** Fit a line to the best sizes and another to the best token counts. If the paper's conclusion holds on your setup, both slopes come out close to one half, so both parameters and tokens grow with the square root of the budget.

Use the same tokenizer and dataset for every run, and report the validation loss with its seed.

## Where the paper stops

The fits use a limited range of model sizes and budgets, and the conclusion is only as wide as that range. The compute formula $C \approx 6ND$ is an approximation that ignores some costs, so the optimal split depends on the approximation holding. The paper also says little about data quality. Ten trillion good tokens and ten trillion repeated or noisy tokens are not the same training signal.

Most important, the paper optimises training compute only. A model is trained once but used for every query after that. A smaller model trained on more tokens is cheaper to serve, so many later models were trained well past 20 tokens per parameter for that reason. The rule describes the cheapest way to reach a loss, not the cheapest way to deploy a model.

### Where this shows up in LLMs

Modern pretraining runs are planned with this kind of arithmetic. Teams pick a budget, choose a parameter count, and set the number of tokens from the budget. Later teams often plan runs this way, and the paper gave a clear reason to treat many earlier large models as undertrained for their size.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the paper's central claim about a fixed compute budget?",
      "options": [
        "Train the biggest model you can, on as little data as needed",
        "Keep the number of tokens fixed and grow only the learning rate",
        "Grow the number of parameters and training tokens together, in roughly equal proportion",
        "Always use exactly one token per parameter"
      ],
      "answer": 2,
      "explain": "The paper's point is that size and data should scale together. The first option describes the earlier practice the paper argues against, and the last one takes a rule of thumb too literally."
    },
    {
      "q": "For a budget of C = 1e21 FLOPs and the rule D = 20 N, roughly how many parameters should the model have?",
      "options": [
        "About 2.9 billion",
        "About 5.8 billion",
        "About 29 billion",
        "About 58 billion"
      ],
      "answer": 0,
      "explain": "Solving 6 times 20 N squared gives N squared equal to about 8.3 times 10^18, so N is about 2.9 billion. The 58 billion figure is the token count D, which is the tempting mix-up."
    },
    {
      "q": "Compared with the balanced model at the same budget, a model twice as large trained on half the tokens has how many tokens per parameter?",
      "options": [
        "10",
        "5",
        "40",
        "20"
      ],
      "answer": 1,
      "explain": "Doubling N and halving D gives a ratio of D over 4N, which is 20 divided by 4, so 5. The tempting answer of 20 assumes the ratio is unchanged, but the two changes do not cancel in that way."
    }
  ]
}
```
