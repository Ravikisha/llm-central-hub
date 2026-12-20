---
title: "Project: build a BPE tokenizer"
summary: "Train byte-pair merges on a small corpus, encode text by replaying them, and verify lossless decoding."
---

A language model cannot read text. It reads integers, so every string has to be cut into pieces and each piece given an ID. In this project you build the cutting machinery yourself: a trainer that learns merges from a corpus, an encoder that applies them to new text, and a decoder that turns the IDs back into the original string.

By the end, one test will hold for every input you try: decoding the encoding gives back exactly what you started with.

## What you will build

A byte-pair encoding (BPE) tokenizer in about 60 lines of Python. It has three functions. `train_bpe` counts adjacent symbol pairs, merges the most frequent one, and repeats. `encode` splits a word into characters and replays the learned merges in order. `decode` joins the pieces and removes the end-of-word markers. The tests check the round trip on ordinary text, on words the trainer never saw, and on a character that never appeared in the corpus.

## The design

The trainer runs once, before any model exists. Its output, an ordered list of merges, is the tokenizer. Encoding and decoding only read that list.

```mermaid
flowchart LR
    A["corpus text"] --> B["word counts"]
    B --> C["symbol sequences with </w>"]
    C --> D["count adjacent pairs"]
    D --> E["merge the top pair"]
    E -->|repeat| D
    E --> F["ordered merge list"]
    G["new text"] --> H["split into characters"]
    H --> I["replay merges in order"]
    F --> I
    I --> J["token list"]
    J --> K["decode: join, split on </w>"]
```

Two design points matter. First, the end-of-word marker `</w>` is part of the symbols, so the word "lower" and the start of "lowest" never look alike. Second, merges are replayed in the order they were learned, because a later merge may depend on an earlier one. Merging `l` and `o` first makes `lo` available for the next merge to use.

## Step by step

1. **Count words.** Split the corpus on spaces and count how often each word appears.
2. **Make symbols.** Turn each word into its characters and append `</w>`.
3. **Count pairs.** For every adjacent pair of symbols $(a, b)$, add up the word counts $f_w$ of the words that contain it, weighted by how often the pair occurs in each word: $\text{count}(a, b) = \sum_w f_w \cdot n_{ab}(w)$, where $n_{ab}(w)$ is that number of occurrences.
4. **Merge.** Take the highest-scoring pair, record it, and rewrite every word so the two symbols become one.
5. **Repeat** for the requested number of merges.
6. **Encode.** For a new word, split it into characters, then apply each recorded merge in order.
7. **Decode.** Join all tokens into one string, split on `</w>`, and join the words with single spaces.

## The worked example

Take a corpus of four distinct words: "low" appears 5 times, "lower" 2 times, "newer" 3 times and "wide" 2 times. After splitting into characters and adding `</w>`, the symbol sequences are:

| symbols | count |
| --- | --- |
| l o w </w> | 5 |
| l o w e r </w> | 2 |
| n e w e r </w> | 3 |
| w i d e </w> | 2 |

**Merge 1.** The pair (l, o) appears in "low" and "lower", so it scores 5 + 2 = 7. The pair (o, w) also scores 7, because it sits in the same two words. The scores tie, and the tie rule says the pair seen first while scanning wins. "low" comes first, so (l, o) is merged into `lo`. The table becomes `lo w </w>` (5), `lo w e r </w>` (2), `n e w e r </w>` (3), `w i d e </w>` (2).

**Merge 2.** The pair (lo, w) is in the same two words as before, so it scores 7. No other pair reaches 7. Merge it into `low`. "low" is now `low </w>` (5), and "lower" is `low e r </w>` (2).

**Merge 3.** Three pairs score 5. (low, </w>) comes from "low" (5). (e, r) comes from "lower" (2) and "newer" (3). (r, </w>) also comes from "lower" and "newer". The first seen is (low, </w>), so it becomes `low</w>`.

After three merges the list is `[(l, o), (lo, w), (low, </w>)]`. Now encode "lower". It starts as `l o w e r </w>`. Merge 1 gives `lo w e r </w>`, merge 2 gives `low e r </w>`, and merge 3 does not apply because `low` and `</w>` are not adjacent. The result is `low`, `e`, `r`, `</w>`: four tokens for a six-symbol word. Decoding joins them into `lower</w>` and splits on `</w>`, which gives back "lower".

## The code

The block below is the whole project. Run it as it is. It prints the three merges, the encoding of a few words, and then runs the assertions. If every assertion passes, the last line says so.

```python
from collections import Counter

END = "</w>"

def word_to_symbols(word):
    return list(word) + [END]

def apply_merge(symbols, pair):
    a, b = pair
    out, i = [], 0
    while i < len(symbols):
        if i + 1 < len(symbols) and symbols[i] == a and symbols[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)

def train_bpe(text, num_merges):
    vocab = {tuple(word_to_symbols(w)): f for w, f in Counter(text.split()).items()}
    merges = []
    for _ in range(num_merges):
        counts = Counter()
        for symbols, freq in vocab.items():
            for pair in zip(symbols, symbols[1:]):
                counts[pair] += freq
        if not counts:
            break
        best = counts.most_common(1)[0][0]   # ties: first pair seen wins
        merges.append(best)
        vocab = {apply_merge(s, best): f for s, f in vocab.items()}
    return merges

def encode(text, merges):
    tokens = []
    for word in text.split():
        symbols = tuple(word_to_symbols(word))
        for pair in merges:
            symbols = apply_merge(symbols, pair)
        tokens.extend(symbols)
    return tokens

def decode(tokens):
    words = "".join(tokens).split(END)[:-1]
    return " ".join(words)

corpus = "low low low low low lower lower newer newer newer wide wide"
merges = train_bpe(corpus, 3)
print("first 3 merges:", merges)
print("encode 'lower' with 3 merges:", encode("lower", merges))

merges = train_bpe(corpus, 10)
print("10 merges:", merges)
for s in ["lower", "newest", "zzz"]:
    print(f"{s} -> {encode(s, merges)}")

# Tests
assert train_bpe(corpus, 3) == [("l", "o"), ("lo", "w"), ("low", "</w>")]
assert encode("lower", train_bpe(corpus, 3)) == ["low", "e", "r", "</w>"]
for s in ["low lower", "newer wide", "lowz newer", "wide", "zzz"]:
    assert decode(encode(s, merges)) == s, s     # round trip
assert len(encode("newer", merges)) < len("newer") + 1
assert encode("", merges) == [] and decode([]) == ""
print("all tests passed")
```

The round-trip test is the one that matters. `lowz` contains a letter that never appeared in the corpus. The encoder keeps it as a single-character token, so nothing is lost. A byte-level tokenizer would handle any character the same way, using its byte values instead of the letter itself.

## Extend it

1. Add a `max_vocab` argument that stops training once the number of distinct symbols reaches a limit.
2. Replace the whitespace split with a regular expression that keeps punctuation as its own word, and check that the round trip still holds.
3. Save the merge list to a JSON file and load it back, then confirm that a fresh process encodes text to the same IDs.

## Where this shows up in LLMs

Production tokenizers for large language models run this same greedy merge loop at byte level over massive corpora, producing vocabularies of tens or hundreds of thousands of subword tokens. Exact round-trip decoding and merge-order replay are what let a model turn arbitrary text or code into integers and back without losing characters.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In merge 1 of the worked example, (l, o) and (o, w) both score 7. Why does (l, o) win?",
      "options": [
        "It has fewer characters",
        "It is alphabetically earlier",
        "It is seen first while scanning the corpus, and ties go to the first pair seen",
        "The trainer merges both pairs in the same round"
      ],
      "answer": 2,
      "explain": "The tie rule is the first pair seen in the scan, and 'low' is the first word. Merging both at once is not part of BPE, and alphabetical order plays no role."
    },
    {
      "q": "After the three merges, which token list does encode produce for 'lower'?",
      "options": [
        "l, o, w, e, r, </w>",
        "lo, w, e, r, </w>",
        "lower</w>",
        "low, e, r, </w>"
      ],
      "answer": 3,
      "explain": "Merge 1 turns l o into lo, merge 2 turns lo w into low, and merge 3 needs low and </w> to be adjacent, which they are not here. Skipping merge 1 or 2 is the tempting mistake, but merges are replayed in order."
    },
    {
      "q": "Why does the decoder join all tokens before splitting on </w>?",
      "options": [
        "A token can contain </w> only inside the word, so the split must follow the join",
        "Joining first is faster than splitting first",
        "Tokens are stored as bytes that must be joined before use",
        "The split on </w> is the only step that needs the merge list"
      ],
      "answer": 0,
      "explain": "A merged token can hold the end marker in its middle, so the boundaries are only visible after joining. The decoder does not need the merge list, and speed is not the reason."
    },
    {
      "q": "The test encodes the text 'lowz newer', where z never appears in the corpus. What keeps the round trip correct?",
      "options": [
        "The trainer adds every letter of the alphabet automatically",
        "The encoder removes z before encoding and restores it after decoding",
        "The encoder keeps z as its own single-character token, and the decoder joins it back",
        "The test is skipped for unseen characters"
      ],
      "answer": 2,
      "explain": "No merge applies to z, so it stays a one-character token. Decoding joins every token in order, so the z returns to its place. Removing and restoring it would be extra work the code does not do."
    }
  ]
}
```
