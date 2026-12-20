---
title: "Retrieval-augmented generation, the paper"
summary: "Lewis and colleagues combined a document retriever with a sequence generator, treating the retrieved document as a hidden variable and summing over it in two different ways."
---

*Lewis et al. (2020), "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks."*

## The problem

A language model stores what it learned in its weights. That store is fixed when training ends, it can be wrong, and it is hard to inspect. Ask about a fact that changed last month, or a detail buried in one obscure page, and the model may answer confidently from memory anyway. The paper asks whether a model can look up evidence from an external collection of text while it writes, so that the knowledge lives in a document index that can be swapped out.

## The contribution

The paper combines two parts. A retriever finds documents relevant to the input. A generator, a sequence-to-sequence model, writes the answer while conditioning on those documents. Training adjusts both parts together, so the retriever learns to fetch what helps the generator. The headline result is qualitative: the system gave strong results on open-domain question answering, and it can be updated by changing the document index rather than retraining the whole model.

## The method

Drag across the canvas to change how much the retriever trusts document 1. Watch how the two likelihoods react.

```p5
// @title RAG-Sequence versus RAG-Token as retrieval shifts
// @height 340
// @caption Drag across the canvas to change the retrieval weight on document 1, and watch the two answer likelihoods diverge.
function sketch(p, size) {
  var q = 0.7;
  var seqDoc = [0.3, 0.18];
  var tokY1 = [0.6, 0.2];
  var tokY2 = [0.5, 0.9];
  var left = 40;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      q = Math.max(0, Math.min(1, (p.mouseX - left) / (p.width - 2 * left)));
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var pz = [q, 1 - q];
    var seq = pz[0] * seqDoc[0] + pz[1] * seqDoc[1];
    var y1 = pz[0] * tokY1[0] + pz[1] * tokY1[1];
    var y2 = pz[0] * tokY2[0] + pz[1] * tokY2[1];
    var tok = y1 * y2;
    var barW = p.width - 2 * left;
    p.noStroke();
    p.fill(20, 24, 31); p.textSize(13);
    p.text("retrieval probability p(z|x), drag to change", left, 40);
    p.fill(36, 70, 216);
    p.rect(left, 52, barW * q, 26);
    p.fill(14, 140, 122);
    p.rect(left + barW * q, 52, barW * (1 - q), 26);
    p.fill(20, 24, 31);
    p.text("doc 1: " + q.toFixed(2), left, 98);
    p.text("doc 2: " + (1 - q).toFixed(2), p.width - left - 90, 98);
    p.text("RAG-Sequence: " + seq.toFixed(3), left, 150);
    p.fill(36, 70, 216);
    p.rect(left, 160, barW * seq / 0.4, 16);
    p.fill(20, 24, 31);
    p.text("RAG-Token: " + tok.toFixed(3), left, 210);
    p.fill(255, 79, 31);
    p.rect(left, 220, barW * tok / 0.4, 16);
    p.fill(110, 118, 129);
    p.text("difference (token minus sequence): " + (tok - seq).toFixed(3), left, 280);
    p.text("bars share one scale, from 0 to 0.4", left, 302);
  };
}
```

The retriever is a dense retriever. It has a query encoder $q(x)$ and a document encoder $d(z)$, each of which turns text into a vector. A document scores highly when its vector has a large inner product with the query vector. The paper turns those scores into a distribution over documents and keeps only the top $k$:

$$
p_\eta(z \mid x) \propto \exp\big(d(z)^\top q(x)\big), \qquad z \in \text{top-}k
$$

Here $z$ is a document, $\eta$ stands for the retriever's parameters, and $\top$ marks the transpose, so the product is the inner product. The document is a latent variable: the model never observes which document it should have used, so it averages over the candidates.

The generator $p_\theta(y_i \mid x, z, y_{1:i-1})$ is a sequence-to-sequence model, BART in the paper. It predicts the answer $y$ one token at a time, conditioned on the input, one document, and the tokens so far. The paper gives two ways to combine the documents.

RAG-Sequence uses one document for the whole answer, then averages the answers:

$$
p(y \mid x) \approx \sum_{z \in \text{top-}k} p_\eta(z \mid x) \prod_{i} p_\theta(y_i \mid x, z, y_{1:i-1})
$$

RAG-Token lets a different document support each token. It averages over documents at every step, then multiplies the steps:

$$
p(y \mid x) \approx \prod_{i} \sum_{z \in \text{top-}k} p_\eta(z \mid x)\, p_\theta(y_i \mid x, z, y_{1:i-1})
$$

The only difference is where the sum sits. One sum wraps the whole product in the first formula. The other sits inside the product in the second.

## The worked example

Suppose the question has a two-token answer $y = (y_1, y_2)$. Retrieval returns two documents, and the illustrative retrieval probabilities are $p(z_1 \mid x) = 0.7$ and $p(z_2 \mid x) = 0.3$, which are the top-2 values renormalised. The generator gives these probabilities, also illustrative:

- Document 1: $p(y_1 \mid x, z_1) = 0.6$, and then $p(y_2 \mid x, z_1, y_1) = 0.5$.
- Document 2: $p(y_1 \mid x, z_2) = 0.2$, and then $p(y_2 \mid x, z_2, y_1) = 0.9$.

RAG-Sequence first multiplies within each document. Document 1 gives $0.6 \times 0.5 = 0.30$. Document 2 gives $0.2 \times 0.9 = 0.18$. Then it averages with the retrieval weights: $0.7 \times 0.30 + 0.3 \times 0.18 = 0.21 + 0.054 = 0.264$.

RAG-Token averages at each token first. For $y_1$, the mixture is $0.7 \times 0.6 + 0.3 \times 0.2 = 0.48$. For $y_2$, it is $0.7 \times 0.5 + 0.3 \times 0.9 = 0.62$. Multiply: $0.48 \times 0.62 = 0.2976$.

The two methods give 0.264 and 0.298. They differ because RAG-Token lets document 2 supply the strong second token while document 1 supplies the first, which RAG-Sequence cannot do.

## Try it in Python

```python
import numpy as np

# Illustrative retrieval probabilities over the top-2 documents
p_z = np.array([0.7, 0.3])

# Illustrative generator probabilities for a two-token answer (y1, y2)
p_y1_given_z = np.array([0.6, 0.2])      # p(y1 | x, z)
p_y2_given_y1_z = np.array([0.5, 0.9])   # p(y2 | x, z, y1)

# RAG-Sequence: marginalise over documents once, around the whole answer
p_y_given_z = p_y1_given_z * p_y2_given_y1_z
rag_sequence = np.sum(p_z * p_y_given_z)

# RAG-Token: marginalise over documents at every token, then multiply
p_y1 = np.sum(p_z * p_y1_given_z)
p_y2 = np.sum(p_z * p_y2_given_y1_z)
rag_token = p_y1 * p_y2

print("per-document answer probability:", np.round(p_y_given_z, 3))
print(f"RAG-Sequence: {rag_sequence:.3f}")
print(f"RAG-Token:    {rag_token:.3f}")
print(f"difference:   {rag_token - rag_sequence:.3f}")
```

## What to reproduce

You can rebuild the core of this paper at small scale, in four steps. Each step can be checked separately.

1. Build a small index. Split a corpus of a few thousand short passages, such as your own notes or a public encyclopedia extract, into chunks. Embed each chunk with a pretrained sentence encoder and store the vectors.
2. Build the retriever. For a set of questions, check that the top-k list contains a passage that answers the question. Measure this recall before you train anything.
3. Build the generator. Take a small pretrained seq2seq model and fine-tune it on question and answer pairs, with the top retrieved passage prepended to the input. Compare it with the same model without retrieval.
4. Compare the two marginalisations. Implement the RAG-Sequence and RAG-Token formulas from this lesson in code, and check that they agree with the Python above on a toy case before using them on real outputs.

## Where the paper stops

The paper keeps the document index fixed during training and adjusts the query side and the generator, so the index quality sets a ceiling on what the system can do. Top-k truncation is an approximation, because the true sum runs over every document. The retrieval step adds latency and another place where things can fail, and a retrieved document can be wrong or misleading while the generator still repeats it fluently. The paper's experiments are mostly on question answering and generation tasks where a fixed encyclopedia is a good memory, so the lessons do not carry over automatically to every domain.

What came after made retrieval a standard part of many systems. Modern pipelines add reranking, mix keyword and vector search, and manage what gets placed in a long context window. Some systems ask whether retrieval is needed at all for a given question. Much of the current debate is about how to balance a model's own memory against the evidence it retrieves.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, what is the RAG-Token likelihood for the two-token answer?",
      "options": ["0.264", "0.298", "0.480", "0.620"],
      "answer": 1,
      "explain": "Each token is averaged over documents, giving 0.48 for y1 and 0.62 for y2, and the product is 0.2976, about 0.298. The value 0.264 is the RAG-Sequence likelihood, and 0.48 and 0.62 are single-token steps."
    },
    {
      "q": "What is the key difference between RAG-Sequence and RAG-Token?",
      "options": [
        "RAG-Sequence uses no retriever",
        "RAG-Token uses a different generator",
        "RAG-Sequence keeps one document for the whole answer, while RAG-Token can change document at each token",
        "RAG-Token does not condition on the input"
      ],
      "answer": 2,
      "explain": "In RAG-Sequence the sum over documents wraps the whole product, so one document explains the full answer. In RAG-Token the sum sits inside the product, so the document can change from token to token. Both use the same retriever and generator."
    },
    {
      "q": "Why is the document treated as a latent variable?",
      "options": [
        "Because it is never stored in the index",
        "Because the training data does not say which document the answer should come from, so the model averages over the top-k candidates",
        "Because the generator cannot read documents",
        "Because the retrieval probabilities are always equal"
      ],
      "answer": 1,
      "explain": "The correct source document is not labelled, so the model sums over the candidates weighted by retrieval probability. Equal weights are one possible setting, not a requirement, and the generator does read documents."
    },
    {
      "q": "In the worked example, if the retrieval weights were 0.5 and 0.5, what would change in RAG-Sequence?",
      "options": [
        "It would stay at 0.264",
        "It would rise above 0.3",
        "It would fall to 0.24",
        "It would become zero"
      ],
      "answer": 2,
      "explain": "With equal weights RAG-Sequence is 0.5 times 0.30 plus 0.5 times 0.18, which is 0.24. The weights change the answer, so it does not stay at 0.264, and the second document's weaker answer pulls it below that value, not above 0.3. It is not zero, because both documents give the answer some probability."
    }
  ]
}
```
