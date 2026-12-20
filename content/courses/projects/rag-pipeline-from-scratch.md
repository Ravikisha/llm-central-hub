---
title: "Project: a RAG pipeline from scratch"
summary: "Build a tiny retrieval-augmented generator: chunk documents, embed them, retrieve by cosine similarity, and answer with numbered citations."
---

A language model can only use what it learned during training, so questions about your own documents often get a confident guess. Retrieval-augmented generation fixes this by searching the documents first and putting the matching text into the prompt. In this project you build the whole pipeline in about 80 lines of numpy. The generator is a stub, so the focus stays on the parts that decide whether an answer is right: chunking, embedding, retrieval and citation.

## What you will build

A small question-answering pipeline over three short documents about refunds, shipping and accounts. It will:

- split each document into sentences, which become the chunks,
- turn each chunk into a vector by counting words into hashed buckets,
- retrieve the top-k chunks for a question by cosine similarity,
- build a prompt that numbers the sources and asks for citations,
- return an answer from a stub generator that quotes the best-matching sentence with its citation.

The tests check that three test questions retrieve the right sentence, and that every citation in an answer points to a source that really appears in the prompt.

## The design

```mermaid
flowchart LR
    D["three documents"] --> C["split into sentence chunks"]
    C --> E["embed each chunk"]
    E --> I["index: one row per chunk"]
    Q["question"] --> EQ["embed question"]
    I --> R["cosine scores, top k"]
    EQ --> R
    R --> P["prompt with numbered sources"]
    P --> G["generator stub"]
    G --> A["answer with citation"]
```

The top half runs once, when the documents are loaded. The bottom half runs for every question. The generator is the only piece you would swap for a real language model. Everything before it stays the same.

## Step by step

1. Write the documents as plain strings and split each one into sentences on `.`, `!` or `?` followed by a space. Give every sentence a citation label such as `refunds:2`, which means the second sentence of the refunds document.
2. Tokenise each sentence. Lowercase it, take runs of letters and digits, drop a short list of stop words, and strip a final `s` from longer words so that "refunds" and "refund" match.
3. Embed each token by hashing it into one of 256 buckets and adding 1 to that bucket. Use `zlib.crc32` for the hash, because Python's built-in `hash` changes between runs and would make the index unstable. Divide the vector by its length, so every chunk vector has length 1.
4. Stack the chunk vectors into an index matrix. A question is embedded the same way, and its scores are one matrix-vector product. With unit-length rows, that product is the cosine similarity.
5. Keep the top k scores with `argsort`, and number the chunks in that order.
6. Build the prompt. Each source appears as `[n] (label) text`, followed by the instruction to cite with `[n]` and the question.
7. The stub generator takes the best-ranked sentence and returns it with the citation `[1]`, the number that sentence has in the prompt.
8. Test. For each of three questions, check that the expected sentence ranks first, then check that every number cited in the answer appears in the prompt as a source.

## The worked example

Take the question "Can I get a refund on a sale item?"

**Tokens.** The words "can", "i", "a" and "on" are stop words, so the question keeps four tokens: get, refund, sale, item. Its vector has four entries of 1, and its length is 2.

**Scores.** Only two of the nine sentences share a token with the question.

- Sentence refunds:2, "Sale items can be returned for store credit only." Its tokens are sale, item, be, returned, store, credit and only, which is seven tokens, so its length is $\sqrt{7}$. It shares sale and item with the question, so the dot product is 2. The cosine is $2 / (2\sqrt{7}) = 0.378$.
- Sentence refunds:1, "Refunds are accepted within 30 days of delivery." Its tokens are refund, accepted, within, 30, day and delivery, six in all, so its length is $\sqrt{6}$. It shares only refund, so the dot product is 1. The cosine is $1 / (2\sqrt{6}) = 0.204$.

The other seven sentences share nothing with the question, so each scores 0. The ranking is refunds:2 first and refunds:1 second. With $k = 2$, both pass to the prompt. The hashed code prints the same two numbers, 0.378 and 0.204, so no hash collision changed these scores.

**Prompt.** The builder numbers the two sources in ranked order:

```text
Answer using only the sources. Cite them as [n].

[1] (refunds:2) Sale items can be returned for store credit only.
[2] (refunds:1) Refunds are accepted within 30 days of delivery.

Question: Can I get a refund on a sale item?
```

**Answer.** The stub returns "Sale items can be returned for store credit only. [1]". The citation [1] matches the first source in the prompt, so the test passes. A real model would read both sources and might cite [2] as well, which is why the test checks every cited number and not only the first.

The example also shows what retrieval cannot do. The answer is correct because the sale sentence contains the word "sale". A question that uses different words, such as "Can I return discounted goods?", would score poorly with bag-of-words, and a learned embedding model would be needed to match it.

## The code

The code below is the complete pipeline. It prints the prompt and answer for the first question, prints the top scores for each test question, and then runs the tests.

```python
import re
import zlib
import numpy as np

DIM = 256
STOP = {"the", "a", "an", "is", "are", "to", "of", "on", "i", "can", "my", "do",
        "does", "how", "what", "from", "for", "your"}
DOCS = {
    "refunds": "Refunds are accepted within 30 days of delivery. Sale items can be "
               "returned for store credit only. Keep your receipt for every return.",
    "shipping": "Standard shipping takes 3 to 5 working days. Express shipping arrives "
                "the next business day. Orders over 50 dollars ship free.",
    "accounts": "Reset your password from the account page. Two-factor login protects "
                "your account. Delete an account by contacting support.",
}

def tokens(text):
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP:
            continue
        if len(w) > 3 and w.endswith("s"):
            w = w[:-1]                      # crude plural stripping
        out.append(w)
    return out

def embed(text):
    v = np.zeros(DIM)
    for w in tokens(text):
        v[zlib.crc32(w.encode()) % DIM] += 1.0   # stable hash, unlike Python's hash()
    n = np.linalg.norm(v)
    return v / n if n > 0 else v

CHUNKS = []
for name, text in DOCS.items():
    for i, s in enumerate(re.split(r"(?<=[.!?])\s+", text.strip()), 1):
        CHUNKS.append({"cite": f"{name}:{i}", "text": s})
INDEX = np.stack([embed(c["text"]) for c in CHUNKS])

def retrieve(question, k=2):
    scores = INDEX @ embed(question)        # unit rows, so this is cosine similarity
    order = np.argsort(-scores, kind="stable")[:k]
    return [(CHUNKS[i], float(scores[i])) for i in order]

def build_prompt(question, hits):
    lines = ["Answer using only the sources. Cite them as [n].", ""]
    for n, (chunk, _) in enumerate(hits, 1):
        lines.append(f"[{n}] ({chunk['cite']}) {chunk['text']}")
    lines += ["", f"Question: {question}"]
    return "\n".join(lines)

def generate(question, k=2):
    hits = retrieve(question, k)
    prompt = build_prompt(question, hits)
    best = hits[0][0]                       # stub: best sentence, cited as source [1]
    return prompt, f"{best['text']} [1]"

def cited_numbers(answer):
    return [int(n) for n in re.findall(r"\[(\d+)\]", answer)]

TESTS = [
    ("Can I get a refund on a sale item?", "refunds:2"),
    ("How long does standard shipping take?", "shipping:1"),
    ("How do I reset my password?", "accounts:1"),
]

prompt, answer = generate(TESTS[0][0])
print(prompt)
print("answer:", answer)
for q, want in TESTS:
    hits = retrieve(q)
    print(q, [(c["cite"], round(s, 3)) for c, s in hits])
    assert hits[0][0]["cite"] == want, (q, hits[0][0]["cite"])
    prompt, answer = generate(q)
    nums = cited_numbers(answer)
    assert nums, "answer has no citation"
    for n in nums:
        assert f"[{n}] (" in prompt, "citation does not exist"
print("all tests passed")
```

Running it prints the prompt for the first question, the answer, the top two scores for each test question, and `all tests passed`.

## Extend it

1. Replace the stub with a function that returns the sentence with the most words in common with the question, and check that the citation still resolves.
2. Add overlap between neighbouring chunks, so a fact split across two sentences can still be retrieved whole.
3. Add a question with no good match and make the pipeline answer "not in the sources" when the top score falls below a threshold you choose.

## Where this shows up in LLMs

Production RAG systems chain these same stages: chunking, indexing, top-$k$ retrieval, prompt assembly, and grounded generation. Keeping retrieval scoring separate from answer formatting makes it easier to swap in dense embeddings, hybrid search, or rerankers later.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does the code use zlib.crc32 instead of Python's built-in hash for the buckets?",
      "options": [
        "crc32 gives a larger number of buckets",
        "Python's hash for strings changes between runs, so the index would not be reproducible",
        "hash cannot take a string as input",
        "crc32 makes the vectors unit length"
      ],
      "answer": 1,
      "explain": "Python randomises string hashes per process, so bucket numbers would change between runs. A stable hash keeps the index and the printed scores the same each time."
    },
    {
      "q": "In the worked example, the sentence about sales scores 0.378 and the refund sentence scores 0.204. Which change would most likely make the refund sentence rank first?",
      "options": [
        "Dropping the plural stripping, so refunds and refund no longer match",
        "Adding the word sale to the refund sentence",
        "Setting k to 1 for the query",
        "Using 512 buckets instead of 256"
      ],
      "answer": 3,
      "explain": "Adding words that match the question to the refund sentence would raise its cosine. Removing the plural rule or changing k does not change which sentence has the higher score; more buckets only reduce collisions."
    },
    {
      "q": "Why does the test check every number cited in the answer, not only the first?",
      "options": [
        "Because the prompt can contain several sources, and a real model may cite any of them",
        "Because the stub always returns three citations",
        "Because citations must be sorted in the answer",
        "Because the cosine score is computed per citation"
      ],
      "answer": 0,
      "explain": "A real generator may cite any of the numbered sources, so every cited number must point to a source that was actually given. Checking only the first number would miss a bad citation later in the answer."
    },
    {
      "q": "A user asks 'Can I return discounted goods?' and the pipeline misses the sale sentence. What is the most direct explanation?",
      "options": [
        "The index was built before the documents were split",
        "The stop word list removed the question entirely",
        "Bag-of-words matching sees no shared words such as sale or item, so the score is near zero",
        "The prompt builder numbered the sources incorrectly"
      ],
      "answer": 2,
      "explain": "The question shares no words with the sale sentence, so the hashed count vectors have nothing in common. Only an embedding that understands meaning would connect discounted goods with sale items."
    }
  ]
}
```
