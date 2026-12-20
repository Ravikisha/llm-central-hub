---
title: "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"
summary: "Devlin et al. (2019) trained a deep bidirectional transformer encoder with masked language modeling and next sentence prediction, then fine-tuned it with minimal task changes."
---

Devlin, Chang, Lee, and Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding" (2019, NAACL; first posted 2018). Before BERT, most pretrained language models read text in one direction at a time or combined separate left-to-right and right-to-left models only at a shallow layer. This walkthrough covers the problem, the pretraining objectives, a hand-verified parameter count and loss example, a reproduction plan, and where the paper stops.

## The problem

Downstream language understanding tasks such as question answering and natural language inference depend on context from both sides of a word. In "he went to the bank to fish", the word *bank* cannot be disambiguated properly if the encoder only sees "he went to the".

Unidirectional causal language models hide future tokens with a triangular mask, so each token only attends leftward. Earlier bidirectional attempts either trained separate left-to-right and right-to-left recurrent encoders and concatenated their top features, or built task-specific architectures on top of frozen word vectors. Neither let every layer mix left and right context together.

## The contribution

BERT (Bidirectional Encoder Representations from Transformers) keeps only the transformer encoder stack and removes the causal mask so every token attends to every other token in every layer. To stop a deep bidirectional model from trivially reading each target word directly from itself during pretraining, the paper masks out a random subset of input tokens and asks the model to recover them from surrounding context.

The paper pairs two pretraining objectives, masked language modeling (MLM) and next sentence prediction (NSP), on a single backbone that adapts to classification, tagging, and span-extraction tasks with only one small output layer added during fine-tuning. It introduces two model sizes: BERT-Base (12 layers, hidden width 768, 12 attention heads) and BERT-Large (24 layers, hidden width 1024, 16 attention heads).

## The method

Read the diagram from the bottom up. Two text segments enter as one sequence framed by special tokens `[CLS]` and `[SEP]`, receive summed embeddings, pass through stacked bidirectional encoder layers, and feed two pretraining heads.

```mermaid
flowchart TB
    X["Input: [CLS] segment A [SEP] segment B [SEP]"] --> E["Token + segment + position embeddings"]
    E --> ENC["L bidirectional transformer encoder layers"]
    ENC --> CLS["[CLS] vector"]
    ENC --> MSK["Masked token vectors"]
    CLS --> NSP["NSP binary head (IsNext / NotNext)"]
    MSK --> MLM["MLM vocabulary head (predict masked tokens)"]
```

For MLM, BERT selects 15% of input tokens at random for prediction. If every selected token became `[MASK]`, the model would see a mismatch because `[MASK]` never appears during fine-tuning. To soften that gap, BERT replaces 80% of selected tokens with `[MASK]`, replaces 10% with a random vocabulary token, and leaves 10% unchanged.

The total pretraining loss adds the two cross-entropy terms:

$$
\mathcal{L} = \mathcal{L}_{\text{MLM}} + \mathcal{L}_{\text{NSP}}
$$

$$
\mathcal{L}_{\text{MLM}} = -\frac{1}{|M|} \sum_{i \in M} \log P(x_i \mid \tilde{x})
$$

Here $M$ is the set of selected token positions, $\tilde{x}$ is the corrupted sequence, $x_i$ is the original token at position $i$, and $P(x_i \mid \tilde{x})$ is the softmax probability assigned by the MLM head to the true token. $\mathcal{L}_{\text{NSP}}$ is the binary cross-entropy predicting whether segment B actually follows segment A in the corpus.

## The worked example

First, count the parameters of BERT-Base using the standard BERT configuration: WordPiece vocabulary $V = 30{,}522$, maximum sequence length $512$, segment types $2$, layers $L = 12$, hidden width $H = 768$, and feed-forward width $d_{\text{ff}} = 3{,}072$ ($4H$). Count weights, biases, and layer norms, excluding the temporary pretraining MLM projection (which ties its weights to the input token table).

- **Embeddings:** $(30{,}522 + 512 + 2) \times 768 + 2 \times 768 = 23{,}837{,}184$ parameters (the extra $2H$ is the embedding LayerNorm).
- **One encoder layer:** attention $4H^2 + 4H = 2{,}362{,}368$; feed-forward $2 H d_{\text{ff}} + d_{\text{ff}} + H = 4{,}722{,}432$; two LayerNorms $4H = 3{,}072$. Sum: $7{,}087{,}872$ per layer.
- **Twelve layers:** $12 \times 7{,}087{,}872 = 85{,}054{,}464$ parameters.
- **Pooler on `[CLS]`:** $H^2 + H = 590{,}592$ parameters.
- **Total BERT-Base:** $23{,}837{,}184 + 85{,}054{,}464 + 590{,}592 = 109{,}482{,}240$ (about $109.48\text{M}$, commonly quoted as $110\text{M}$).

Running the same count for BERT-Large ($L = 24, H = 1024, d_{\text{ff}} = 4096$) gives $335{,}141{,}888$ parameters (about $335.14\text{M}$).

Next, trace the masking rule on a 200-token sequence: 15% selects $30$ tokens. Expected split: $24$ replaced with `[MASK]`, $3$ replaced with random tokens, and $3$ kept unchanged.

Finally, compute an illustrative MLM loss for 2 masked positions over a tiny 4-token vocabulary:

- Position 1 logits $(2.0, 0.5, 0.1, -0.4)$, true token index $0$: softmax gives $(0.683, 0.152, 0.102, 0.062)$. Loss is $-\ln(0.683) = 0.381$.
- Position 2 logits $(0.2, 1.0, 1.5, 0.0)$, true token index $2$: softmax gives $(0.130, 0.289, 0.476, 0.106)$. Loss is $-\ln(0.476) = 0.743$.
- Mean MLM loss: $(0.381 + 0.743) / 2 = 0.562$.

## Try it in Python

This script reproduces both parameter counts, the expected 200-token masking split, and the illustrative 2-position MLM loss.

```python
import numpy as np

def bert_params(layers, hidden, ffn, vocab=30522, max_pos=512, type_vocab=2):
    emb = vocab * hidden + max_pos * hidden + type_vocab * hidden + 2 * hidden
    attn = 4 * hidden * hidden + 4 * hidden
    mlp = 2 * hidden * ffn + ffn + hidden
    ln = 4 * hidden
    per_layer = attn + mlp + ln
    pooler = hidden * hidden + hidden
    return emb, per_layer, layers * per_layer, pooler, emb + layers * per_layer + pooler

base = bert_params(12, 768, 3072)
large = bert_params(24, 1024, 4096)
print("BERT-Base emb, per_layer, all_layers, pooler, total:", base)
print("BERT-Base M:", round(base[-1] / 1e6, 2))
print("BERT-Large M:", round(large[-1] / 1e6, 2))

n_sel = 200 * 0.15
print("200-token split (sel, mask, rand, keep):", n_sel, n_sel * 0.8, n_sel * 0.1, n_sel * 0.1)

def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)

logits = np.array([[2.0, 0.5, 0.1, -0.4], [0.2, 1.0, 1.5, 0.0]])
targets = [0, 2]
losses = []
for row, t in zip(logits, targets):
    p = softmax(row)
    nll = -np.log(p[t])
    losses.append(nll)
    print("probs:", np.round(p, 3), "p_true:", round(float(p[t]), 3), "nll:", round(float(nll), 3))
print("mean MLM loss:", round(float(np.mean(losses)), 3))
```

## What to reproduce

To verify BERT's core behavior on a small machine:

1. **Build a toy masked corpus.** Take a small public text collection, tokenize it into short sequences, and implement the 15% selection with the 80/10/10 corruption rule.
2. **Train a mini encoder.** Stack 2 to 4 bidirectional transformer encoder layers with $H = 128$ and train with MLM loss only first.
3. **Measure MLM loss and accuracy.** Track top-1 recovery accuracy on held-out masked tokens and verify it beats a unigram frequency baseline.
4. **Fine-tune on classification.** Add a single linear head on `[CLS]` and compare fine-tuning with full bidirectional context against adding a causal mask.

## Where the paper stops

The `[MASK]` token never appears during fine-tuning, creating a mismatch that the 80/10/10 rule reduces rather than removes. Subsequent work also questioned whether next sentence prediction helps once training runs longer on larger corpora.

Because BERT is an encoder-only model with a fixed 512-token position table, it is not suited for open-ended autoregressive text generation or long-document processing without modification.

### Where this shows up in LLMs

Large generative chat models use decoder-only causal transformers, but BERT-style bidirectional encoders still power embedding models, cross-encoder rerankers, spam and intent classifiers, and named-entity recognizers across production search and retrieval-augmented pipelines.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does BERT use masked language modeling instead of standard next-token prediction during pretraining?",
      "options": [
        "Next-token prediction cannot run on GPUs",
        "Standard causal masking blocks future tokens, whereas masking lets every layer attend in both directions without leaking the target",
        "Masked modeling eliminates all positional embeddings",
        "It reduces the vocabulary size to two tokens"
      ],
      "answer": 1,
      "explain": "Without masking, a bidirectional encoder could copy each token directly from the input. Masking forces the model to infer hidden tokens from both left and right context."
    },
    {
      "q": "In the 200-token worked example, how many selected tokens are replaced with a random vocabulary token on average?",
      "options": [
        "3",
        "24",
        "30",
        "20"
      ],
      "answer": 0,
      "explain": "15% of 200 is 30 selected tokens, and 10% of 30 is 3 random replacements. 24 is the 80% [MASK] share, and 30 is the total selected count."
    },
    {
      "q": "Which part of BERT-Base holds the largest share of its 109.48 million parameters?",
      "options": [
        "The [CLS] pooler",
        "The segment type embeddings",
        "The 12 stacked transformer encoder layers",
        "The LayerNorm scales and biases"
      ],
      "answer": 2,
      "explain": "The 12 encoder layers account for 85,054,464 parameters, roughly 78% of the model. Embeddings hold 23,837,184 and the pooler holds 590,592."
    },
    {
      "q": "Why does BERT leave 10% of selected MLM tokens unchanged during pretraining?",
      "options": [
        "To shorten the sequence length",
        "Because the tokenizer cannot mask punctuation",
        "To skip backpropagation on those layers",
        "To reduce the mismatch between pretraining (which sees [MASK]) and fine-tuning (which never sees [MASK])"
      ],
      "answer": 3,
      "explain": "Keeping some target tokens visible encourages the encoder to maintain faithful representations for observed tokens, matching fine-tuning inputs."
    }
  ]
}
```
