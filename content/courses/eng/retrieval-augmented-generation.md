---
title: "Retrieval-augmented generation"
summary: "RAG fetches relevant text at question time and hands it to the model, so answers can be current, specific and checkable."
---

A language model's knowledge is frozen at its training cutoff and blurred by compression. Retrieval-augmented generation (RAG) keeps the model as a reasoning engine and moves the facts outside it: a search step finds relevant passages, and the model answers using them.

## The pipeline

Follow the arrows from the top. The question is turned into a vector, the vector is compared with a stored index, and the best passages travel into the prompt with the question.

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant A as App
    participant E as Embedding model
    participant D as Vector index
    participant L as LLM
    U->>A: question
    A->>E: embed(question)
    E-->>A: query vector
    A->>D: nearest neighbours of query vector
    D-->>A: top-k passages with sources
    A->>L: question + passages + instructions
    L-->>A: answer that cites the passages
    A-->>U: answer and sources
```

Two stages do different jobs:

- **Indexing (offline).** Split documents into chunks, embed each chunk into a vector, and store the vectors in an index.
- **Answering (online).** Embed the question, find the nearest chunks, and put them in the prompt.

The retrieval step is the vector-dot-product idea from the first math lesson, scaled up with an index that avoids comparing against every chunk. The model is never retrained. Only the index changes when the documents change.

## Choosing the chunks

Chunk size is the first design decision and it matters more than most people expect:

- Too small, and a chunk loses the sentence that gives it meaning.
- Too large, and the nearest chunk carries much irrelevant text that dilutes the answer and costs tokens.

Overlap helps at the edges. Neighbouring chunks share a few sentences, so a fact cut at a boundary still appears whole in one of them. Overlap also makes the index larger, because the same text is stored twice. A common starting point is a few hundred tokens with a small overlap, then measured against real questions.

## How retrieval scores a chunk

Each chunk and the question become vectors. The score most often used is cosine similarity, which measures the angle between two vectors:

$$
\cos(\theta) = \frac{\mathbf{q} \cdot \mathbf{v}}{\|\mathbf{q}\|\,\|\mathbf{v}\|}
$$

Here $\mathbf{q}$ is the query vector, $\mathbf{v}$ is a chunk vector, $\mathbf{q} \cdot \mathbf{v}$ is their dot product, and $\|\cdot\|$ is the length of a vector. The result is 1 when the two vectors point the same way and 0 when they are perpendicular. Dividing by the lengths means the score depends on direction, not on how large the numbers happen to be.

## The worked example

The vectors below are toy values that we set by hand. A real embedding model produces hundreds of numbers per text. Here each text gets three numbers that stand for three loose themes: refunds, shipping and account. Four chunks:

| Chunk | Text | Vector |
|---|---|---|
| A | Refunds are accepted within 30 days of delivery. | (0.8, 0.1, 0.1) |
| B | Standard shipping takes 3 to 5 working days. | (0.1, 0.9, 0.1) |
| C | Sale items can be returned for store credit only. | (0.7, 0.2, 0.3) |
| D | Reset your password from the account page. | (0.1, 0.1, 0.9) |

Suppose the question "Can I get a refund on a sale item?" embeds to $\mathbf{q} = (0.9, 0.2, 0.1)$.

1. **Length of the query.** $\|\mathbf{q}\| = \sqrt{0.81 + 0.04 + 0.01} = \sqrt{0.86} = 0.927$.
2. **Dot product and cosine for each chunk.** For chunk A, the dot product is $0.8 \cdot 0.9 + 0.1 \cdot 0.2 + 0.1 \cdot 0.1 = 0.750$. Its length is $\sqrt{0.66} = 0.812$. So the cosine is $0.750 / (0.812 \cdot 0.927) = 0.995$. The same steps give:
   - B: dot product 0.280, cosine 0.331.
   - C: dot product 0.700, length 0.787, cosine 0.959.
   - D: dot product 0.200, cosine 0.237.
3. **Top-k selection.** Sort the scores: A (0.995), C (0.959), B (0.331), D (0.237). With $k = 2$, we keep A and C. The shipping and password chunks are far from the query, so they never reach the model.
4. **Prompt assembly.** The sources are numbered so the model can cite them. The text in the prompt is the chunk text, not the vector:

```text
Answer using only the sources. Cite them as [n]. If they do not contain the answer, say so.

[1] Refunds are accepted within 30 days of delivery.
[2] Sale items can be returned for store credit only.

Question: Can I get a refund on a sale item?
```

A good answer quotes the evidence and points to it: "The sources say sale items can be returned for store credit only [2]." The numbers in brackets let the reader check the claim against the source. Without them, a plausible answer cannot be verified.

## Try it in Python

This reproduces the scores and the selected chunks above.

```python
import numpy as np

chunks = {
    "A": ("Refunds are accepted within 30 days of delivery.", [0.8, 0.1, 0.1]),
    "B": ("Standard shipping takes 3 to 5 working days.", [0.1, 0.9, 0.1]),
    "C": ("Sale items can be returned for store credit only.", [0.7, 0.2, 0.3]),
    "D": ("Reset your password from the account page.", [0.1, 0.1, 0.9]),
}
query = np.array([0.9, 0.2, 0.1])
print("query length:", round(np.linalg.norm(query), 3))

scores = {}
for name, (text, vec) in chunks.items():
    v = np.array(vec)
    scores[name] = v @ query / (np.linalg.norm(v) * np.linalg.norm(query))
    print(name, "length", round(np.linalg.norm(v), 3),
          "dot", round(v @ query, 3),
          "cosine", round(scores[name], 3))

ranked = sorted(scores, key=lambda n: scores[n], reverse=True)
top_k = ranked[:2]
print("ranked:", ranked)
print("top-2:", top_k)

lines = ["Answer using only the sources. Cite them as [n]. "
         "If they do not contain the answer, say so.", ""]
for i, name in enumerate(top_k, start=1):
    lines.append(f"[{i}] {chunks[name][0]}")
lines += ["", "Question: Can I get a refund on a sale item?"]
print("\n".join(lines))
```

## Where RAG fails

Most RAG failures are retrieval failures, not generation failures:

1. **The right passage is never retrieved.** The question and the passage use different words. Fixes: better chunking, hybrid keyword and vector search, query rewriting.
2. **The right passage is retrieved but ranked low.** A reranker on the top fifty results often recovers it.
3. **The passage is there but the model ignores it.** Instructions to answer only from the sources, and to say when they do not contain the answer, reduce this.

Measure each stage separately. If you only score the final answer, you cannot tell which stage to fix.

## Where this shows up in LLMs

Chat products that search company documents, and assistants that look things up before they answer, follow this same shape: embed, retrieve, then prompt with numbered sources. A long context window lets you paste more text, but you still have to choose which text goes in, and every extra token adds cost and latency.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the job of the retrieval step in RAG?",
      "options": [
        "To retrain the model on new documents",
        "To replace the tokenizer",
        "To find passages relevant to the question and place them in the prompt",
        "To compute the loss during training"
      ],
      "answer": 2,
      "explain": "Retrieval supplies the facts at question time. The model is not retrained, and the tokenizer and loss are not involved."
    },
    {
      "q": "In the worked example, the cosine scores are A 0.995, C 0.959, B 0.331 and D 0.237. Which two chunks go into the prompt when k = 2?",
      "options": [
        "A and C",
        "A and B, because shipping is the most common topic",
        "C and D, because they are the most recent",
        "A and D, because the query has the most weight on account"
      ],
      "answer": 0,
      "explain": "Top-k keeps the k highest scores, so A and C. B scores above D, but the k = 2 cut keeps only the top two. Recency and topic counts play no part in cosine ranking."
    },
    {
      "q": "Chunks are too large. What is the most likely effect?",
      "options": [
        "The model stops using the sources",
        "The question is embedded incorrectly",
        "The index becomes impossible to build",
        "Relevant chunks carry irrelevant text, which dilutes the answer and costs tokens"
      ],
      "answer": 3,
      "explain": "Large chunks make the retrieved text noisy. Chunk size is tuned by measuring answers, not by a fixed rule."
    },
    {
      "q": "Which change most directly helps when the right passage is never retrieved?",
      "options": [
        "A lower temperature",
        "Better chunking, hybrid search or query rewriting",
        "A bigger generation model",
        "Longer answers"
      ],
      "answer": 1,
      "explain": "If retrieval misses, the generator never sees the evidence. Fix retrieval first, because a bigger model cannot cite text it was never given."
    }
  ]
}
```
