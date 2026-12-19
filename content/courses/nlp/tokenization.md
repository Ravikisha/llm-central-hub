---
title: "Tokenization: text into pieces"
summary: "A model never sees letters or words. It sees integer IDs for pieces of text, chosen by an algorithm that was trained before the model was."
---

A language model reads a sequence of integers, not letters. Before any learning happens, text has to be cut into **tokens**, and each token is given an integer ID. Everything the model later learns about language is attached to those IDs, so the cutting rule matters a great deal.

A word split badly makes the model work harder for the same meaning, and it costs more to run.

## From characters to words to subwords

Three choices, each with a failure:

- **Characters** cover every string, but sequences get long and each character carries little meaning on its own.
- **Whole words** are meaningful, but the vocabulary grows huge, and any unseen word has no entry at all.
- **Subwords** sit between the two. Common words stay whole, and rare words split into pieces the tokenizer already knows.

Modern models use subwords, learned from data. The most common method is **byte-pair encoding (BPE)**. Start from single characters, count every adjacent pair of symbols in a corpus, merge the most frequent pair into one new symbol, and repeat. The list of merges, in order, is the tokenizer. The model is not involved yet.

```mermaid
flowchart LR
    A["corpus: low lower lowest newer"] --> B["split into characters, add end marker"]
    B --> C["count every adjacent pair"]
    C --> D["merge the most frequent pair"]
    D -->|repeat for more merges| C
    D -->|merges done| E["merge table is the tokenizer"]
    E --> F["encode new text by replaying the merges in order"]
```

## Hand-run the merges

The corpus has four words, each with the number of times it appears. Every word is split into characters, and `</w>` marks the end of a word, so that the ending of "lower" is not confused with the middle of "lowest".

| symbols | count |
| --- | --- |
| l o w </w> | 5 |
| l o w e r </w> | 2 |
| l o w e s t </w> | 2 |
| n e w e r </w> | 6 |

Each round scores every adjacent pair $(a, b)$ with

$$
\text{count}(a, b) = \sum_{w} f_w \cdot n_{ab}(w)
$$

where $f_w$ is how often word $w$ appears, and $n_{ab}(w)$ is how many times the pair sits next to each other inside that word. Here is round 1 in words.

**Round 1.** Count each adjacent pair, weighting it by its word's count. The pair (w, e) appears in "lower" (2), "lowest" (2) and "newer" (6), so it scores 10. The pair (l, o) scores 9, from "low" (5), "lower" (2) and "lowest" (2). No other pair reaches 10, so merge (w, e) into `we`.

**Round 2.** The pair (l, o) now scores 9 and is the most common. Merge it into `lo`.

**Round 3.** The pair (we, r) scores 8, tied with (r, </w>). Ties go to the pair seen first while scanning the corpus, so (we, r) wins and becomes `wer`.

**Round 4.** The pair (wer, </w>) scores 8. Merge it into `wer</w>`.

**Round 5.** (n, e) scores 6, tied with (e, wer</w>). Merge (n, e) into `ne`.

**Round 6.** (ne, wer</w>) scores 6. Merge it into `newer</w>`.

| round | pair merged | count | new symbol |
| --- | --- | --- | --- |
| 1 | w + e | 10 | we |
| 2 | l + o | 9 | lo |
| 3 | we + r | 8 | wer |
| 4 | wer + </w> | 8 | wer</w> |
| 5 | n + e | 6 | ne |
| 6 | ne + wer</w> | 6 | newer</w> |

After six rounds, "newer" is a single symbol, while "lowest" is still split into `lo`, `we`, `s`, `t`. Now replay the same merges, in the same order, on a word the tokenizer has never seen, such as "newest". It becomes `ne`, `we`, `s`, `t`, `</w>`. The pieces were learned from other words, so the unseen word is still representable. That is the whole point of subwords.

## Run the merges in Python

The first block trains the merge table and encodes words with it. The second block shows why text in some languages costs more tokens.

```python
from collections import Counter

corpus = {
    "l o w </w>": 5,
    "l o w e r </w>": 2,
    "l o w e s t </w>": 2,
    "n e w e r </w>": 6,
}

def pair_counts(corpus):
    counts = Counter()
    for word, freq in corpus.items():
        symbols = word.split()
        for a, b in zip(symbols, symbols[1:]):
            counts[(a, b)] += freq
    return counts

def merge_pair(corpus, pair):
    a, b = pair
    out = {}
    for word, freq in corpus.items():
        symbols, merged, i = word.split(), [], 0
        while i < len(symbols):
            if i + 1 < len(symbols) and symbols[i] == a and symbols[i + 1] == b:
                merged.append(a + b)
                i += 2
            else:
                merged.append(symbols[i])
                i += 1
        out[" ".join(merged)] = freq
    return out

# Learn the merge table
merges = []
for step in range(6):
    counts = pair_counts(corpus)
    pair, count = counts.most_common(1)[0]   # ties: first pair seen wins
    corpus = merge_pair(corpus, pair)
    merges.append(pair)
    print(f"round {step + 1}: {pair[0]} + {pair[1]} (count {count}) -> {pair[0] + pair[1]}")

# Encode a word by replaying the merges in learned order
def encode(word):
    symbols = list(word) + ["</w>"]
    for a, b in merges:
        i, out = 0, []
        while i < len(symbols):
            if i + 1 < len(symbols) and symbols[i] == a and symbols[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        symbols = out
    return symbols

for w in ["lowest", "newest", "newer"]:
    print(f"{w:>7} -> {encode(w)}")
```

```python
# Why token counts differ: BPE starts from characters or bytes.
# UTF-8 uses 1 byte for ASCII letters and 2 to 4 bytes for many other scripts.
samples = ["hello", "γειά", "你好", "नमस्ते"]
for s in samples:
    print(f"{s:<8} characters={len(s)}  utf-8 bytes={len(s.encode('utf-8'))}")
```

Each character in "नमस्ते" needs several bytes. A tokenizer whose merge table came mostly from English text has few merges for those bytes, so most of them stay as separate tokens. The exact count depends on the tokenizer, so measure it instead of guessing.

## Why token counts differ across languages

Byte-level tokenizers begin with the bytes of the text, not with letters. English letters are one byte each, so an English word starts cheap. Greek letters take two bytes, and most Indic and East Asian characters take three. The table above shows the gap: "नमस्ते" is six characters but eighteen bytes.

The merges can recover some of that cost, but only where the training text supplied the pairs. Merges learned from mostly English text give short English words whole tokens, while the same meaning in another script can need many more tokens. The same effect hits code, rare names and long numbers.

## What this costs you

Two practical effects follow directly:

1. **Context is measured in tokens, not words.** An English word is often one token, but code, rare names and non-English text can take several. Budgets and prices are per token.
2. **Arithmetic and spelling look odd.** If "1234" is split as "12" and "34", the model never receives the digits as separate units. The model is working from pieces it was given, not from the digits as such.

## Where this shows up in LLMs

Every LLM ships with a fixed tokenizer, and the model is trained against that exact vocabulary. Context windows, API prices and rate limits are all counted in its tokens, so two models with the same text can report very different lengths. Changing the tokenizer changes every ID the model sees, which is why it is set before training starts.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why do modern LLMs use subword tokens instead of whole words?",
      "options": [
        "They keep the vocabulary bounded and can spell out a new word from known pieces",
        "Subwords are always shorter in characters",
        "Whole words cannot be stored as integers",
        "Subwords remove the need for training"
      ],
      "answer": 0,
      "explain": "A bounded set of pieces can represent any string, so unseen words are still encodable. Subwords are not always shorter, and whole words can be stored as integers just as easily."
    },
    {
      "q": "In round 3 of the worked example, (we, r) and (r, </w>) both score 8. Which pair merges?",
      "options": [
        "(r, </w>), because it ends the word",
        "Both merge in the same round",
        "(we, r), because it is seen first while scanning the corpus",
        "Neither, because ties stop the procedure"
      ],
      "answer": 2,
      "explain": "The tie rule picks the pair seen first, so (we, r) becomes wer. Merging both at once is not part of BPE, and the procedure does not stop on ties."
    },
    {
      "q": "After the six rounds, how is 'lowest' encoded by replaying the merges?",
      "options": [
        "l, o, w, e, s, t, </w> (no merge applies)",
        "lowest</w> as one token",
        "lo, w, e, s, t, </w> (only the first merge applies)",
        "lo, we, s, t, </w>"
      ],
      "answer": 3,
      "explain": "Round 1 merges w and e, then round 2 merges l and o. No later merge matches lo, we, s, t, so those pieces stay. The tempting wrong answer skips the round 1 merge, which is applied first."
    },
    {
      "q": "A byte-level tokenizer trained mostly on English is given the Hindi word नमस्ते. Which statement is most accurate?",
      "options": [
        "It always uses one token per character",
        "It starts from eighteen bytes and merges only where its table has a matching pair, so it typically uses more tokens than an English word of similar meaning",
        "It cannot represent the word at all",
        "Its token count equals its character count"
      ],
      "answer": 1,
      "explain": "Byte-level tokenizers can represent any text, so 'cannot represent' is wrong. The word starts from its UTF-8 bytes, and the English-trained table has few matching pairs for them."
    }
  ]
}
```
