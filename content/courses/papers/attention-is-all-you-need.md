---
title: "Attention Is All You Need"
summary: "Vaswani et al. (2017) replaced recurrence with stacked attention layers. Read the method, count the parameters of one layer, then rebuild a small version."
---

Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser and Polosukhin, "Attention Is All You Need" (2017), published at NIPS 2017. It is the paper that introduced the transformer. Before it, the standard way to model a sentence was a recurrent network that read one token at a time. This lesson walks through the paper the way a researcher reads it: the problem, the claim, the method, one hand calculation, a reproduction plan, and the limits.

## The problem

A recurrent network carries a hidden state from one token to the next. To know what the fifth word means, the network must first process words one to four, in order. Two costs follow. Training cannot run in parallel across the positions of one sentence, which wastes modern hardware. And information from early tokens must survive many steps of compression to reach late ones, so long-range links are hard to learn.

Attention already existed as an add-on. A recurrent encoder-decoder could use attention to look back over its states when translating. The paper asked a sharper question: what if attention is the only mechanism for mixing information between positions?

## The contribution

The paper proposes the transformer, which has no recurrence and no convolution. Each layer lets every position attend to every other position in one step. Because all positions are computed together, a whole sequence goes through a layer in a few large matrix multiplications. Word order is then supplied separately, by adding a positional signal to each input vector.

The paper makes three concrete choices that became the template for later models. It uses scaled dot-product attention, it runs several attention heads in parallel, and it uses sinusoidal positions. The base configuration has 6 encoder layers and 6 decoder layers, a model width $d_{model} = 512$, 8 heads and a feed-forward width $d_{ff} = 2048$.

## The method

Each sublayer computes attention, and the input to each layer is a sequence of vectors, one per token. The diagram below shows one encoder layer. Follow it from the top. The two residual arrows skip past each sublayer and are added back in.

```mermaid
flowchart TB
    X["input x (n x 512)"] --> MHA["multi-head self-attention (8 heads)"]
    X --> ADD1["add and layer norm"]
    MHA --> ADD1
    ADD1 --> FFN["position-wise feed-forward (512 to 2048 to 512)"]
    ADD1 --> ADD2["add and layer norm"]
    FFN --> ADD2
    ADD2 --> Y["output (n x 512)"]
```

The core operation is scaled dot-product attention:

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^{\top}}{\sqrt{d_k}}\right) V
$$

$Q$, $K$ and $V$ are matrices with one row per token: the query, key and value vectors. $d_k$ is the length of a key vector, and the division by $\sqrt{d_k}$ stops the dot products from growing large as the dimension grows. The softmax turns each row of scores into weights that sum to one.

Multi-head attention runs this operation $h$ times on smaller projections and joins the results:

$$
\operatorname{MultiHead}(Q, K, V) = \operatorname{Concat}(\text{head}_1, \dots, \text{head}_h)\, W^{O}, \qquad \text{head}_i = \operatorname{Attention}(Q W_i^{Q}, K W_i^{K}, V W_i^{V})
$$

Each head has its own projection matrices $W_i^{Q}$, $W_i^{K}$ and $W_i^{V}$, and $W^{O}$ mixes the concatenated heads back to width $d_{model}$. With $d_{model} = 512$ and $h = 8$, each head works in $d_k = d_v = 64$ dimensions, so the total cost is about the same as one head of full width.

Each position also goes through a feed-forward network, applied to each position separately:

$$
\operatorname{FFN}(x) = \max(0,\; x W_1 + b_1)\, W_2 + b_2
$$

Here $W_1$ expands the width from 512 to 2048, the $\max(0, \cdot)$ is a ReLU, and $W_2$ projects back to 512. Every sublayer is wrapped as $\operatorname{LayerNorm}(x + \operatorname{Sublayer}(x))$, where the addition is a residual connection.

Because the model has no recurrence, it needs a signal for position. The paper adds fixed sinusoids to the input embeddings:

$$
PE_{(pos, 2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{model}}}\right), \qquad PE_{(pos, 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

$pos$ is the position in the sequence and $i$ indexes the pair of dimensions. Each pair is a sine and cosine at a different wavelength, from short to very long.

## The worked example

Count the parameters of one base encoder layer. Ignore the embeddings and count the weights first.

- Attention: four matrices of size $512 \times 512$, one each for $W^Q$, $W^K$, $W^V$ and $W^O$ across all heads. That is $4 \times 262{,}144 = 1{,}048{,}576$.
- Feed-forward: $W_1$ is $512 \times 2048 = 1{,}048{,}576$ and $W_2$ is $2048 \times 512 = 1{,}048{,}576$. Together, $2{,}097{,}152$.
- Weights total: $1{,}048{,}576 + 2{,}097{,}152 = 3{,}145{,}728$, about 3.1 million.

Now the small extras. The biases are $4 \times 512 = 2{,}048$ for attention and $2048 + 512 = 2{,}560$ for the feed-forward, a total of $4{,}608$. Each layer norm has a gain and an offset of length 512, so two layer norms give $2 \times 2 \times 512 = 2{,}048$. Adding everything gives $3{,}145{,}728 + 4{,}608 + 2{,}048 = 3{,}152{,}384$ parameters for one layer. Six layers give $18{,}914{,}304$. The embedding table is extra, and it depends on the vocabulary.

Notice where the parameters sit. The feed-forward block holds two thirds of the weights in each layer, and the attention block holds one third. Most of the capacity lives in the per-position networks, not in the attention itself.

## Try it in Python

The code below reproduces the parameter count and checks the head arithmetic. It also builds the sinusoidal positions and prints the first two values at position 1.

```python
import numpy as np

d_model, d_ff, h = 512, 2048, 8
d_k = d_model // h                      # 64 per head

# Weight matrices of one base encoder layer (biases are counted below)
attn_shapes = [(d_model, d_model)] * 4  # W_Q, W_K, W_V, W_O, all 512 x 512
ffn_shapes = [(d_model, d_ff), (d_ff, d_model)]  # W_1 and W_2

def count(shapes):
    return sum(rows * cols for rows, cols in shapes)

attn_w = count(attn_shapes)
ffn_w = count(ffn_shapes)
print("head size d_k:", d_k)
print("heads x per-head Q, K, V sizes == 3 * 512 * 512:", h * 3 * d_model * d_k == 3 * d_model * d_model)
print("attention weights:", attn_w)
print("feed-forward weights:", ffn_w)
print("weights total:", attn_w + ffn_w)

biases = 4 * d_model + (d_ff + d_model)  # attention biases + feed-forward biases
layer_norm = 2 * (d_model + d_model)     # two layer norms, each gain + offset
print("biases:", biases)
print("layer norm parameters:", layer_norm)
per_layer = attn_w + ffn_w + biases + layer_norm
print("one encoder layer, all parameters:", per_layer)
print("six encoder layers:", 6 * per_layer)

# Sinusoidal positions: PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(...)
def positional_encoding(n_pos, d):
    pos = np.arange(n_pos)[:, None]
    i = np.arange(d // 2)[None, :]
    angle = pos / np.power(10000.0, 2 * i / d)
    pe = np.zeros((n_pos, d))
    pe[:, 0::2] = np.sin(angle)
    pe[:, 1::2] = np.cos(angle)
    return pe

pe = positional_encoding(4, 512)
print("PE at position 1, first two dimensions:", pe[1, :2].round(3))
```

## What to reproduce

The full translation system takes large data and many GPU-days, so do not start there. Reproduce the mechanism on a task small enough to finish on a laptop. The plan has four steps.

1. **Build the task.** Generate sequences of 8 to 12 symbols from a vocabulary of about 10 tokens. The target is the same sequence, so the model must copy the input. Hold out 10 percent of the sequences for testing.
2. **Build the model.** Use one or two encoder layers with $d_{model} = 32$, 2 heads, a feed-forward width of 64, and the sinusoidal positions from this lesson. Keep the residual connections and layer norm as the paper describes them.
3. **Train and check.** Use Adam with a warm-up learning rate schedule and label smoothing of 0.1. Report the accuracy on the held-out sequences, not the training loss alone.
4. **Ablate.** Remove the positional encoding and see what breaks. Then reverse the task, so the target is the input read backwards. A model that only copies by position should fail, which shows the positions carry the order.

If the copy task reaches near-perfect accuracy, you have verified the mechanism. Only then is it worth scaling up.

## Where the paper stops

The paper leaves several limits open. The cost of attention grows with the square of the sequence length, because each position scores every other one. The paper tested translation on machine translation benchmarks, and its claims are about that setting. It does not show that a decoder alone can generate text well, though later models did exactly that.

The paper also uses post-layer-norm, where the norm sits after the residual addition. Many later models place the norm before each sublayer, which is more stable when models are deep.

### Where this shows up in LLMs

Modern language models such as GPT and Llama are decoder-only transformers. They keep this block, add a causal mask so each token sees only earlier tokens, and stack dozens of layers. Most of the ideas in this paper, including scaled attention, multi-head projections, residual streams and the feed-forward expansion, are still in use. What changed is the scale, the position encoding and the normalisation.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does the division by the square root of d_k appear in scaled dot-product attention?",
      "options": [
        "It makes the output shorter",
        "It stops the dot products growing with dimension, so the softmax does not saturate",
        "It normalises the input tokens",
        "It is needed to add the positional encoding"
      ],
      "answer": 1,
      "explain": "Dot products grow with the key dimension. Dividing keeps the softmax in a range where gradients still flow. The input normalisation option is tempting, but the scale acts on the scores, not the inputs."
    },
    {
      "q": "A base encoder layer has d_model 512, d_ff 2048 and 8 heads. Counting weight matrices only, roughly how many parameters does the attention block hold?",
      "options": [
        "About 2.1 million",
        "About 3.1 million",
        "About 6.3 million",
        "About 1.0 million"
      ],
      "answer": 3,
      "explain": "Four 512 by 512 matrices give 1,048,576, about 1.0 million. The 2.1 million figure is the feed-forward block, which is the tempting mistake because it is twice as large."
    },
    {
      "q": "Why does the transformer need positional encodings, when a recurrent network does not?",
      "options": [
        "Attention on its own treats the input as a set, so it has no sense of order without a position signal",
        "The softmax cannot handle more than two tokens",
        "Recurrent networks cannot use attention",
        "Positional encodings reduce the number of heads"
      ],
      "answer": 0,
      "explain": "Attention scores depend on content, so shuffling the tokens would only shuffle the outputs. The position signal breaks that symmetry. The recurrent network gets order for free from its step-by-step reading."
    },
    {
      "q": "Keeping d_model at 512, what would happen to the per-head key size d_k if you used 16 heads instead of 8?",
      "options": [
        "d_k would rise to 32",
        "d_k would stay at 64",
        "d_k would fall to 32",
        "d_k would rise to 128"
      ],
      "answer": 2,
      "explain": "d_k is d_model divided by the number of heads, so 512 divided by 16 is 32. The tempting answer of 64 assumes the head size is fixed, but the paper splits the width across heads."
    }
  ]
}
```
