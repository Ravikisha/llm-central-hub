---
title: "Chat templates and SFT data"
summary: "Chat templates turn structured messages into flat token streams with role markers, and loss masking ensures gradients only update assistant replies."
---

A pretrained language model sees one flat stream of tokens, not a list of messages labeled "user" or "assistant". During supervised fine-tuning (SFT), you have to flatten multi-turn conversations into a single token sequence without blurring who said what. You also have to mark which tokens the model should learn to predict, or it wastes most of its updates imitating user questions.

Click the three buttons in the sketch below to change the loss mask on a short two-turn conversation. Orange boxes mark tokens whose predictions enter the loss. Grey boxes are masked with the ignore label `-100`, so they pass through attention as context without producing a gradient.

```p5
// @title Loss masking on a templated two-turn chat
// @height 330
// @caption Click a masking mode to see which next-token targets receive gradient.
function sketch(p, size) {
  var mode = 1;
  var labels = ["Full sequence", "Assistant + stop", "Missing stop"];
  var losses = ["1.561", "0.721", "0.590"];
  var toks = [
    { t: "<|user|>", r: "start" }, { t: "Add", r: "user" },
    { t: "2", r: "user" }, { t: "+", r: "user" },
    { t: "2", r: "user" }, { t: "<|end|>", r: "user_end" },
    { t: "<|assistant|>", r: "asst_hdr" }, { t: "4", r: "asst" },
    { t: "<|end|>", r: "asst_end" }, { t: "<|user|>", r: "user_hdr" },
    { t: "Why?", r: "user" }, { t: "<|end|>", r: "user_end" },
    { t: "<|assistant|>", r: "asst_hdr" }, { t: "2+2", r: "asst" },
    { t: "equals", r: "asst" }, { t: "4", r: "asst" },
    { t: "<|end|>", r: "asst_end" }
  ];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function isActive(role) {
    if (role === "start") { return false; }
    if (mode === 0) { return true; }
    if (mode === 1) { return role === "asst" || role === "asst_end"; }
    return role === "asst";
  }
  function btnRect(i) {
    var gap = 10, bw = Math.min(165, (p.width - 40 - 2 * gap) / 3);
    var sx = (p.width - (bw * 3 + 2 * gap)) / 2;
    return { x: sx + i * (bw + gap), y: 20, w: bw, h: 32 };
  }
  p.mousePressed = function () {
    for (var i = 0; i < 3; i++) {
      var b = btnRect(i);
      if (p.mouseX >= b.x && p.mouseX <= b.x + b.w && p.mouseY >= b.y && p.mouseY <= b.y + b.h) {
        mode = i;
      }
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    p.textSize(13);
    for (var i = 0; i < 3; i++) {
      var b = btnRect(i);
      p.stroke(mode === i ? p.color(36, 70, 216) : p.color(20, 24, 31, 30));
      p.strokeWeight(1.5);
      p.fill(mode === i ? p.color(36, 70, 216) : p.color(250, 250, 251));
      p.rect(b.x, b.y, b.w, b.h, 6);
      p.noStroke();
      p.fill(mode === i ? p.color(250, 250, 251) : p.color(20, 24, 31));
      p.textAlign(p.CENTER, p.CENTER);
      p.text(labels[i], b.x + b.w / 2, b.y + b.h / 2);
    }
    var x = 20, y = 78, h = 30, pad = 10, active = 0;
    for (var k = 0; k < toks.length; k++) {
      var item = toks[k];
      var tw = Math.max(36, p.textWidth(item.t) + pad * 2);
      if (x + tw > p.width - 20) { x = 20; y += 40; }
      var act = isActive(item.r);
      if (act) { active++; }
      p.stroke(20, 24, 31, 30);
      p.strokeWeight(1);
      if (item.r === "start") {
        p.fill(14, 140, 122);
      } else if (act) {
        p.fill(255, 79, 31);
      } else {
        p.fill(20, 24, 31, 30);
      }
      p.rect(x, y, tw, h, 5);
      p.noStroke();
      p.fill(item.r === "start" || act ? p.color(250, 250, 251) : p.color(110, 118, 129));
      p.textAlign(p.CENTER, p.CENTER);
      p.text(item.t, x + tw / 2, y + h / 2);
      x += tw + 6;
    }
    var barY = p.height - 86;
    var frac = active / 16;
    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("Active targets: " + active + " / 16 (" + (frac * 100).toFixed(1) + "%)    Illustrative loss: " + losses[mode], 20, barY - 6);
    p.fill(20, 24, 31, 30);
    p.rect(20, barY, p.width - 40, 16, 4);
    p.fill(255, 79, 31);
    p.rect(20, barY, (p.width - 40) * frac, 16, 4);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(14, 140, 122);
    p.text("Start token (context only)", 20, barY + 28);
    p.textAlign(p.CENTER, p.TOP);
    p.fill(255, 79, 31);
    p.text("Loss active", p.width / 2, barY + 28);
    p.textAlign(p.RIGHT, p.TOP);
    p.fill(110, 118, 129);
    p.text("Masked (-100)", p.width - 20, barY + 28);
  };
}
```

## Chat templates and special tokens

A chat template is a deterministic function that converts a list of structured messages (each holding a role and text) into a single string before tokenization. Common roles are system, user, assistant, and tool. Role markers such as `<|user|>`, `<|assistant|>`, and `<|end|>` are added to the tokenizer vocabulary as special tokens so each marker maps to one fixed token ID rather than splitting into punctuation and letters.

Using the exact same template during training and inference matters. If a model is trained to expect `<|end|>` after every message and a serving wrapper omits it or substitutes plain text like `User:`, the model loses the boundary cue. Replies then drift, repeat the user's prompt, or fail to stop.

## Shift-by-one alignment and loss masking

Causal language models take input tokens $x_1, \dots, x_T$ and emit next-token probability distributions at positions $1, \dots, T-1$. Position $t$ sees $x_{\le t}$ and tries to predict $x_{t+1}$. In SFT, the loss multiplies each position's negative log-likelihood by a binary mask $m_t$:

$$
\mathcal{L}_{\text{SFT}} = \frac{\sum_{t=1}^{T-1} m_t \cdot \left(-\ln p_\theta(x_{t+1} \mid x_{\le t})\right)}{\sum_{t=1}^{T-1} m_t}
$$

Here $T$ is the sequence length in tokens, $x_t$ is the token at position $t$, $x_{\le t}$ is the prefix up to and including $x_t$, $p_\theta(x_{t+1} \mid x_{\le t})$ is the probability the model assigns to the true next token, and $m_t \in \{0, 1\}$ is the loss mask for predicting $x_{t+1}$.

Common training libraries implement this mask by setting unmasked positions in the target array to the token ID and masked positions to an ignore index, conventionally `-100`. Because the loss divides by the count of active tokens, an off-by-one bug is easy to miss:

- Starting the mask one token too early trains the model on the `<|assistant|>` header or user punctuation.
- Ending the mask one token too early drops the assistant's `<|end|>` stop token, so the model never receives gradient for learning when to stop generating.

For multi-turn examples, assistant-only masking usually covers every assistant turn plus its closing `<|end|>` token. Masking earlier assistant turns and keeping only the final turn is also used in some pipelines, though it throws away training signal on shorter intermediate replies.

## Common SFT data defects

Clean formatting prevents quiet failures that look like weak model quality:

- **Broken role alternation.** Two consecutive user messages or a conversation ending on a user message teach confused turn-taking.
- **Unstripped whitespace mismatches.** Trailing spaces or extra newlines after role headers split words into different token IDs between training and serving.
- **Empty or truncated replies.** An example cut off before its closing `<|end|>` token rewards rambling outputs that stop mid-sentence.

## The worked example

Consider the 17-token conversation from the sketch above. It produces 16 next-token prediction targets (positions 1 through 16). Below are illustrative probabilities assigned by a partially trained model to each true next token, along with the negative log-likelihood $-\ln(p)$:

| Target index | Next token | Role group | $p$ | $-\ln(p)$ | Assistant + stop mask |
|---|---|---|---|---|---|
| 1 | `Add` | user | 0.05 | 2.996 | 0 |
| 2 | `2` | user | 0.10 | 2.303 | 0 |
| 3 | `+` | user | 0.08 | 2.526 | 0 |
| 4 | `2` | user | 0.12 | 2.120 | 0 |
| 5 | `<|end|>` | user_end | 0.25 | 1.386 | 0 |
| 6 | `<|assistant|>` | asst_hdr | 0.20 | 1.609 | 0 |
| 7 | `4` | asst | 0.50 | 0.693 | 1 |
| 8 | `<|end|>` | asst_end | 0.40 | 0.916 | 1 |
| 9 | `<|user|>` | user_hdr | 0.15 | 1.897 | 0 |
| 10 | `Why?` | user | 0.05 | 2.996 | 0 |
| 11 | `<|end|>` | user_end | 0.20 | 1.609 | 0 |
| 12 | `<|assistant|>` | asst_hdr | 0.30 | 1.204 | 0 |
| 13 | `2+2` | asst | 0.45 | 0.799 | 1 |
| 14 | `equals` | asst | 0.60 | 0.511 | 1 |
| 15 | `4` | asst | 0.70 | 0.357 | 1 |
| 16 | `<|end|>` | asst_end | 0.35 | 1.050 | 1 |

Compare the three masking strategies:

- **Full-sequence loss.** All 16 targets are active. The total NLL sum is `24.972`, giving a mean loss of `1.561`. Of that sum, `20.646` (`82.7%`) comes from non-assistant targets and only `4.325` (`17.3%`) comes from assistant replies (individual rounded figures differ by `0.001`).
- **Assistant + stop mask.** Only the 6 assistant content and `<|end|>` targets are active (`37.5%` of targets). The mean loss is `4.325 / 6 = 0.721`.
- **Buggy mask missing `<|end|>`.** Dropping targets 8 and 16 leaves 4 active targets (`25.0%`). Because the two stop tokens had higher NLL (`0.916` and `1.050`), the reported mean loss falls to `0.590`. A lower loss number here hides a broken stop condition.

## Code

This script reproduces every count, share, and loss value from the worked example.

```python
import math

tokens = [
    "<|user|>", "Add", "2", "+", "2", "<|end|>",
    "<|assistant|>", "4", "<|end|>",
    "<|user|>", "Why?", "<|end|>",
    "<|assistant|>", "2+2", "equals", "4", "<|end|>",
]
target_roles = [
    "user", "user", "user", "user", "user_end",
    "asst_hdr", "asst", "asst_end",
    "user_hdr", "user", "user_end",
    "asst_hdr", "asst", "asst", "asst", "asst_end",
]
target_probs = [
    0.05, 0.10, 0.08, 0.12, 0.25,
    0.20, 0.50, 0.40,
    0.15, 0.05, 0.20,
    0.30, 0.45, 0.60, 0.70, 0.35,
]

nlls = [-math.log(p) for p in target_probs]
n = len(nlls)
masks = {
    "full_sequence": [1] * n,
    "assistant_plus_stop": [1 if r in ("asst", "asst_end") else 0 for r in target_roles],
    "missing_stop": [1 if r == "asst" else 0 for r in target_roles],
}

for name, mask in masks.items():
    active = sum(mask)
    loss = sum(l * m for l, m in zip(nlls, mask)) / active
    print(f"{name}: active={active}/{n} ({round(active / n * 100, 1)}%), loss={round(loss, 3)}")

full_sum = sum(nlls)
non_asst_sum = sum(l for l, m in zip(nlls, masks["assistant_plus_stop"]) if m == 0)
asst_sum = sum(l for l, m in zip(nlls, masks["assistant_plus_stop"]) if m == 1)
print(
    f"full_sum={round(full_sum, 3)}, "
    f"non_asst_sum={round(non_asst_sum, 3)} ({round(non_asst_sum / full_sum * 100, 1)}%), "
    f"asst_sum={round(asst_sum, 3)} ({round(asst_sum / full_sum * 100, 1)}%)"
)
```

## Where this shows up in LLMs

Production chat models store their chat template right inside the tokenizer configuration so fine-tuning, preference optimization, and inference share the same string formatting. Checking decoded token IDs alongside their `-100` masks on a handful of real rows is one of the fastest ways to catch silent SFT regressions before spending GPU hours.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, what share of the full-sequence NLL sum comes from non-assistant targets?",
      "options": ["17.3%", "37.5%", "82.7%", "50.0%"],
      "answer": 2,
      "explain": "Non-assistant targets sum to 20.646 out of 24.972, which is 82.7%. The figure 37.5% is the fraction of targets kept by assistant-only masking, and 17.3% is the assistant share of the full sum."
    },
    {
      "q": "Why must the assistant's closing <|end|> token stay unmasked in SFT?",
      "options": [
        "So the model learns when to stop generating a reply",
        "Because <|end|> always carries zero loss",
        "So the tokenizer can decode user messages",
        "To prevent the model from seeing earlier turns"
      ],
      "answer": 0,
      "explain": "If <|end|> is masked out, the model never gets a gradient rewarding it for ending its turn, so it may keep generating past the answer. It does not stay zero-loss, and masking only affects gradients, not attention."
    },
    {
      "q": "When masking dropped the two <|end|> tokens in the worked example, the mean loss fell from 0.721 to 0.590. Why is that misleading?",
      "options": [
        "The optimizer doubled the learning rate",
        "The two stop tokens had higher NLL than average assistant tokens, so dropping them hid harder errors",
        "The full sequence became shorter than 16 tokens",
        "Special tokens cannot be represented in cross-entropy"
      ],
      "answer": 1,
      "explain": "Stop-token predictions had NLL 0.916 and 1.050, above the assistant average. Removing harder targets shrinks the reported loss even though the training objective got worse."
    },
    {
      "q": "What happens if you train with one chat template format and serve with a different one?",
      "options": [
        "Training automatically adjusts the weights at serving time",
        "The context window doubles in length",
        "Only the first turn is affected",
        "The model loses expected turn-boundary cues, so replies can drift or fail to stop"
      ],
      "answer": 3,
      "explain": "During SFT the model learns to condition on exact role and end markers. Changing them at inference shifts the input out of distribution across every turn."
    }
  ]
}
```
