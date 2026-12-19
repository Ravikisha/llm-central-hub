---
title: "Masked language modelling and BERT"
summary: "BERT learns by hiding some words and predicting them from both sides. The same encoder then serves as a base for classifiers and sentence embeddings."
---

A language model that predicts the next word can only look left. Given "The cat sat on the", it sees the words before the blank and nothing after. But meaning often depends on what comes later. In "The bank raised its interest rate", the word "bank" is clearer once you read "interest rate". A model that reads in both directions at once can use that clue. **BERT** (Bidirectional Encoder Representations from Transformers) is a model built around this idea. It learns by hiding words and filling them back in.

## Masking instead of predicting the next word

In **masked language modelling** (MLM), some tokens in the input are replaced by a special `[MASK]` token. The model reads the whole sentence, with the masks in place, and tries to recover the original token at each masked position. Nothing is predicted from the left only.

The diagram shows the idea. The model reads the full sentence at once, and the loss is computed only at the masked positions.

```mermaid
flowchart LR
    IN["the [MASK] [MASK] on mat"] --> ENC["encoder reads all positions"]
    ENC --> P1["position 1: predict cat"]
    ENC --> P2["position 2: predict sat"]
    ENC --> P3["positions 0, 3, 4: no loss"]
```

Next-token training asks "what comes next?" at every position, which is natural for generating text. Masked training asks "what fills this gap?" at a few positions, using context from both sides. The first is the training signal of GPT-style decoders, and the second is the signal behind BERT.

## The 15 percent recipe

The BERT paper, Devlin et al. (2018), titled "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", describes a specific recipe. Each input token is selected for prediction with probability 15 percent. Each selected token is then handled in one of three ways:

- 80 percent of the time it is replaced by `[MASK]`,
- 10 percent of the time it is replaced by a random token from the vocabulary,
- 10 percent of the time it is left unchanged.

The loss is computed for every selected token, whichever of the three things happened to it. The reason for the 10 and 10 is that `[MASK]` never appears during fine-tuning, so a model trained only on masks could learn a shortcut that fails later. Random tokens and unchanged tokens force the model to build a useful representation for every position, not just the hidden ones.

## The loss

Let $M$ be the set of selected positions, $x_i$ the original token at position $i$, and $x_{\setminus M}$ the input with the selected positions hidden. The masked language model loss is

$$
\mathcal{L}_{\text{MLM}} = -\sum_{i \in M} \log p_\theta\big(x_i \mid x_{\setminus M}\big)
$$

Here $p_\theta$ is the model with parameters $\theta$, and $p_\theta(x_i \mid \cdot)$ is its probability for the correct token at position $i$. The loss is a sum of cross-entropy terms, one for each selected position. Each term is small when the model puts high probability on the true word. The positions that were not selected contribute nothing.

## Bidirectional context and the [CLS] token

Every token in a BERT encoder attends to every other token, in both directions. This is called **bidirectional context**. The encoder is a transformer that uses self-attention, so each position's representation depends on the whole sentence.

BERT also prepends a special `[CLS]` token to every input. Its final vector is not tied to any one word. The original pretraining also used it for a second task, predicting whether two sentences follow each other, so it becomes a convenient summary of the whole input. For classification, you add a small linear layer on top of that vector, followed by a softmax over the labels. This is **fine-tuning**: the pretrained encoder is updated together with the new head, using labelled examples such as positive and negative reviews. The head is only a few numbers per label, so most of the knowledge comes from pretraining.

## The worked example

Take the five-token sentence "the cat sat on mat", and mask two positions: position 1 ("cat") and position 2 ("sat"). The model sees "the [MASK] [MASK] on mat". For a real BERT, a special `[CLS]` token would also sit at the front, but it is left out here.

The model outputs a distribution over a small vocabulary for position 2: "cat" 0.10, "sat" 0.60, "ran" 0.15, "slept" 0.10, "mat" 0.03, "the" 0.02. The probabilities add to 1.

The correct token is "sat", with probability $0.60$. The cross-entropy for this one position is

$$
-\log(0.60) = 0.511
$$

The natural logarithm of 0.60 is about $-0.511$, so the loss is about $0.511$. If the model had given "sat" probability 0.10 instead, the loss would be $-\log(0.10) = 2.303$, which is much larger. The loss for the whole sentence adds the term for position 1 as well, and the code below checks the position 2 number.

## Try it

```python
import numpy as np

sentence = ["the", "cat", "sat", "on", "mat"]
masked = [1, 2]
inp = ["[MASK]" if i in masked else w for i, w in enumerate(sentence)]
print("input:", " ".join(inp))

# Predicted distribution for masked position 2 (true token "sat")
vocab = ["cat", "sat", "ran", "slept", "mat", "the"]
probs = np.array([0.10, 0.60, 0.15, 0.10, 0.03, 0.02])
one_hot = np.eye(len(vocab))[vocab.index("sat")]
loss = -np.sum(one_hot * np.log(probs))
print("p(sat) =", round(probs[vocab.index("sat")], 3))
print("cross-entropy loss =", round(loss, 3))

# 80/10/10 rule, checked on many draws (seeded)
rng = np.random.default_rng(0)
draws = rng.random(10000)
print("mask:", round(np.mean(draws < 0.8), 3),
      "random:", round(np.mean((draws >= 0.8) & (draws < 0.9)), 3),
      "keep:", round(np.mean(draws >= 0.9), 3))
```

The output is:

```
input: the [MASK] [MASK] on mat
p(sat) = 0.6
cross-entropy loss = 0.511
mask: 0.798 random: 0.104 keep: 0.098
```

The 80/10/10 numbers are close to, but not exactly, 0.8, 0.1 and 0.1, because 10,000 random draws are not perfectly even.

## Where this shows up in LLMs

Decoder models that generate text, such as GPT-style chat models, are trained with next-token prediction. BERT-style encoders are still widely used where the task is to understand text rather than write it. They turn a sentence into a fixed vector, which is useful for search, clustering and retrieval, and they serve as small, fast classifiers for spam, intent or sentiment. Many production systems still run an encoder of this kind for those tasks.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does masked language modelling let a model use words that come after the gap?",
      "options": [
        "The model reads the sentence backwards during training",
        "The masked token is revealed before prediction",
        "The encoder attends to every position in both directions",
        "The loss is computed on the unmasked tokens only"
      ],
      "answer": 2,
      "explain": "A BERT encoder attends to all positions at once, so the prediction for a masked slot can use words on both sides. The masked token is not revealed, and the loss is computed at the masked positions, not the unmasked ones."
    },
    {
      "q": "In the worked example, the model gives the correct word 'sat' probability 0.60. What is the cross-entropy for that position?",
      "options": [
        "0.600",
        "0.400",
        "2.303",
        "0.511"
      ],
      "answer": 3,
      "explain": "The loss is the negative natural log of 0.60, which is about 0.511. The value 2.303 is the loss when the probability is 0.10, which is what the model would have given if it had preferred another word."
    },
    {
      "q": "Of the tokens selected for prediction, what happens to 10 percent of them in the BERT recipe?",
      "options": [
        "They are replaced by a random token",
        "They are removed from the sentence",
        "They are replaced by [CLS]",
        "They are never included in the loss"
      ],
      "answer": 0,
      "explain": "The 80/10/10 split is: 80 percent become [MASK], 10 percent become a random token, and 10 percent stay unchanged. The loss is still computed for all three groups, so the last option is wrong."
    },
    {
      "q": "A team wants to label support tickets as 'billing' or 'technical'. What is the usual BERT approach?",
      "options": [
        "Train a new encoder from random weights for each label",
        "Add a small classifier layer on the [CLS] vector and fine-tune",
        "Use only the masked token loss with no labels",
        "Store every ticket as one-hot vectors"
      ],
      "answer": 1,
      "explain": "The pretrained encoder already gives a useful [CLS] summary, so a small linear head with fine-tuning on labelled tickets is the standard route. Training from random weights throws away the pretraining, and the masked loss does not use the labels."
    }
  ]
}
```
