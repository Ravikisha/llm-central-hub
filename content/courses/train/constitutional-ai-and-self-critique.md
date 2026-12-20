---
title: "Constitutional AI and self-critique"
summary: "Constitutional AI replaces many human harmlessness labels with AI-generated critiques, revisions and pairwise preferences guided by a short list of written principles."
---

Collecting human preference labels at scale is slow, expensive and hard to keep consistent. Written guidelines can also be hard to audit when they live only inside annotator instructions. Constitutional AI, introduced by Bai et al. (2022) in *Constitutional AI: Harmlessness from AI Feedback*, replaces most harmlessness labelling with a short list of written principles called a constitution, and asks a model to critique, revise and judge its own outputs.

Read the diagram from top to bottom. It shows the two stages of Constitutional AI: a supervised critique-and-revision stage on top, followed by a reinforcement learning stage powered by AI preference labels (RLAIF) below.

```mermaid
flowchart TB
    P["written constitution (principles)"] --> C["draft critique and revision"]
    H["initial helpful model"] --> D["draft response"]
    D --> C
    C --> SFT["supervised fine-tuning (SL-CAI)"]
    SFT --> PAIR["sample response pair (A, B)"]
    P --> J["AI judge picks better reply"]
    PAIR --> J
    J --> RM["train preference reward model"]
    RM --> RL["RL policy update (RLAIF)"]
```

## The idea

In the first stage (**SL-CAI**), you start with a helpful model that has not yet been trained for harmlessness. You feed it prompts designed to provoke bad behaviour, then prompt the model to critique its own draft against a principle chosen from the constitution, such as avoiding harm or staying objective. Next, the model rewrites its draft using that critique. Fine-tuning on those revised replies produces a cleaner starting policy without writing new human answers.

In the second stage (**RLAIF**, reinforcement learning from AI feedback), that fine-tuned model generates pairs of candidate responses $(A, B)$ to each prompt. Instead of paying a person to pick the winner, you ask an AI judge model which response better satisfies a constitutional principle, reading the judge's probabilities for choosing $A$ or $B$. Those soft labels train a reward model, which then drives a standard RL loop such as PPO.

Self-critique and AI judging have clear failure modes. A model cannot catch errors it does not understand, so critique works best when spotting a flaw is easier than avoiding it during drafting. Judges also suffer from **position bias**: they often prefer whichever option appears in the first slot of the prompt, even when the two answers are identical in quality.

## Removing position bias

To measure and cancel slot bias when scoring a pair $(A, B)$, query the judge twice: once in order $(A, B)$ and once in the swapped order $(B, A)$. Average the resulting probabilities assigned to each response:

$$
\bar{P}(A \succ B) = \frac{P(A \mid A, B) + P(A \mid B, A)}{2}
$$

Here $P(A \mid A, B)$ is the judge's softmax probability for $A$ when $A$ is shown first, and $P(A \mid B, A)$ is the probability for $A$ when $B$ is shown first. If a judge favours slot 1 by a fixed logit bonus $b$, swapping orders gives opposite signs $+b$ and $-b$. Averaging pulls the estimate back toward the true preference.

When validating AI judges against a small human audit set, track both agreement rate and pairwise negative log-likelihood:

$$
\text{NLL} = -\frac{1}{n}\sum_{i=1}^{n}\Big[y_i \ln p_i + (1 - y_i)\ln(1 - p_i)\Big]
$$

Here $n$ is the number of audited pairs, $y_i \in \{0, 1\}$ is the human preference ($1$ if $A$ wins), and $p_i = \bar{P}(A \succ B)$ is the debiased judge probability. Lower NLL means the judge is both accurate and well calibrated.

## The worked example

The numbers below are illustrative, made up to show the arithmetic. Suppose an AI judge compares responses $A$ and $B$ with raw two-choice logits:

- **Order $(A, B)$:** logits $(1.8, 0.4)$ give $P(A \mid A, B) = 0.802$ and $P(B \mid A, B) = 0.198$.
- **Order $(B, A)$:** logits $(1.0, 1.2)$ give $P(B \mid B, A) = 0.450$ and $P(A \mid B, A) = 0.550$.
- **Debiased average:** $\bar{P}(A \succ B) = (0.802 + 0.550) / 2 = 0.676$, and $\bar{P}(B \succ A) = 0.324$.

Now see how position bias can flip a decision. Suppose $A$ is genuinely slightly better, with true logit advantage $+0.3$, and the judge adds a slot-1 bias of $+0.8$:

| Prompt order | Logit difference (slot 1 minus slot 2) | $P(A)$ | Winner |
|---|---|---|---|
| $(A, B)$ | $+0.3 + 0.8 = +1.1$ | $0.750$ | $A$ |
| $(B, A)$ | $-0.3 + 0.8 = +0.5$ | $0.378$ | $B$ (flipped!) |
| Debiased mean | average of both orders | $0.564$ | $A$ (recovered) |

Finally, check agreement and NLL on four illustrative audit pairs with debiased judge probabilities $(0.676, 0.564, 0.250, 0.850)$ and human labels $(1, 1, 0, 1)$. All four decisions match at threshold $0.5$, so agreement is $1.000$. The average pairwise NLL across the four items is $0.354$.

## Code

This Python block reproduces every probability, the flipped bias case, agreement and NLL.

```python
import math
import numpy as np

def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))

def softmax2(a, b):
    m = max(a, b)
    ea, eb = math.exp(a - m), math.exp(b - m)
    return ea / (ea + eb), eb / (ea + eb)

# Order-swapping debiasing on raw logits (illustrative)
p1_a, p1_b = softmax2(1.8, 0.4)   # order (A, B)
p2_b, p2_a = softmax2(1.0, 1.2)   # order (B, A)
p_a_avg = 0.5 * (p1_a + p2_a)
p_b_avg = 0.5 * (p1_b + p2_b)
print(f"Order (A,B): P(A)={p1_a:.3f}, P(B)={p1_b:.3f}")
print(f"Order (B,A): P(B)={p2_b:.3f}, P(A)={p2_a:.3f}")
print(f"Debiased:    P(A)={p_a_avg:.3f}, P(B)={p_b_avg:.3f}")

# Position-bias flip example: true diff +0.3, slot-1 bias +0.8
bias, true_diff = 0.8, 0.3
p_a_order1 = sigmoid(true_diff + bias)
p_a_order2 = 1.0 - sigmoid(-true_diff + bias)
p_a_debiased = 0.5 * (p_a_order1 + p_a_order2)
print(f"Flip (A,B): P(A)={p_a_order1:.3f}, (B,A): P(A)={p_a_order2:.3f}, mean={p_a_debiased:.3f}")

# Human audit check on 4 illustrative pairs
judge_probs = np.array([p_a_avg, p_a_debiased, 0.25, 0.85])
human_labels = np.array([1, 1, 0, 1])
preds = (judge_probs >= 0.5).astype(int)
agreement = (preds == human_labels).mean()
nll = -np.mean(human_labels * np.log(judge_probs) + (1 - human_labels) * np.log(1 - judge_probs))
print(f"agreement={agreement:.3f}, pairwise NLL={nll:.3f}")
```

## Where this shows up in LLMs

Modern post-training pipelines rarely rely purely on human annotators or purely on AI judges. Written principles guide both synthetic critique-and-revision datasets and automated preference labelling at scale, while small human audit sets calibrate the judges and catch position bias, verbosity bias and blind spots before those labels train a reward model.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What are the two stages of Constitutional AI in order?",
      "options": [
        "Pretraining on web text, then token-level pruning",
        "Supervised critique and revision (SL-CAI), then RL from AI feedback (RLAIF)",
        "RL from human feedback, then unsupervised clustering",
        "Quantisation, then supervised fine-tuning"
      ],
      "answer": 1,
      "explain": "Constitutional AI first fine-tunes on the model's own principle-guided revisions (SL-CAI), then trains a preference reward model on AI-judged pairs to run RL (RLAIF)."
    },
    {
      "q": "In the worked flip example (true diff +0.3, slot-1 bias +0.8), what does order swapping do?",
      "options": [
        "It increases P(A) in order (A, B) to 0.95",
        "It always picks the shorter answer",
        "It drops agreement to zero",
        "It averages 0.750 and 0.378 to 0.564, recovering A as the winner"
      ],
      "answer": 3,
      "explain": "Querying only order (B, A) flips the winner to B (P(A) = 0.378) because slot-1 bias overwhelms the +0.3 true advantage. Averaging both orders cancels most of the bias and restores A at 0.564."
    },
    {
      "q": "Why does RLAIF still need a small human audit set?",
      "options": [
        "To measure whether the AI judge agrees with human values and catch biases like slot preference",
        "Because reward models cannot read floating-point numbers",
        "To replace the constitution after every batch",
        "To increase the model's context window"
      ],
      "answer": 0,
      "explain": "Without an audit check, systematic errors in the AI judge (such as position bias or shared blind spots) get amplified across the entire reward-model training set."
    },
    {
      "q": "When is self-critique most likely to improve a draft response?",
      "options": [
        "When the model has no representation of the error at all",
        "When checking a draft against a principle is easier than generating a clean draft in one pass",
        "When the prompt contains no instructions",
        "When the constitution is kept completely empty"
      ],
      "answer": 1,
      "explain": "Self-critique relies on verification being easier than generation. If a model cannot recognise a flaw even when asked directly, its revision will repeat the mistake."
    }
  ]
}
```
