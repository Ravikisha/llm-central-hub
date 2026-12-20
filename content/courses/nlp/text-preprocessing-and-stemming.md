---
title: "Text preprocessing, stemming and lemmatization"
summary: "Preprocessing normalizes messy text, stemming strips word endings by rule, and lemmatization returns the dictionary base form."
---

Raw text arrives full of surface differences that carry little extra meaning for counting-based systems. `"Park!"`, `"park."` and `"park"` look like three different strings to a computer, even though a reader treats them as one word. Preprocessing reduces that noise so downstream models spend their capacity on meaning rather than punctuation and casing.

Click the four toggle buttons at the top of the sketch below to switch preprocessing steps on and off. Watch how the surviving tokens change and how the total count and vocabulary size drop across the same three sentences.

```p5
// @title Interactive text preprocessing pipeline
// @height 340
// @caption Click the toggles to turn lowercasing, punctuation removal, stopword filtering and stemming on or off.
function sketch(p, size) {
  var opts = [
    { label: "Lowercase", on: false }, { label: "No punct", on: false },
    { label: "No stopwords", on: false }, { label: "Stem", on: false }
  ];
  var raw = [
    "The", "dogs", "are", "running", "happily", "in", "the", "park!",
    "One", "dog", "studies", "running,", "and", "it", "loves", "the", "park.",
    "The", "cats", "are", "not", "running", "on", "the", "studies."
  ];
  var stops = { the: 1, a: 1, an: 1, is: 1, are: 1, was: 1, to: 1, of: 1, in: 1, and: 1, it: 1, for: 1, on: 1 };
  var btnRects = [];

  function stem(w) {
    if (w.length <= 3) return w;
    if (w.slice(-3) === "ing" && w.length > 5) {
      var b = w.slice(0, -3);
      return (b.length >= 2 && b[b.length - 1] === b[b.length - 2]) ? b.slice(0, -1) : b;
    }
    if (w.slice(-3) === "ies" && w.length > 4) return w.slice(0, -3) + "i";
    if (w.slice(-3) === "ily" && w.length > 4) return w.slice(0, -1) + "i";
    if (w.slice(-2) === "es" && w.length > 4) return w.slice(0, -2);
    if (w.slice(-1) === "s" && w.slice(-2) !== "ss") return w.slice(0, -1);
    return w;
  }

  function processTokens() {
    var out = [];
    for (var i = 0; i < raw.length; i++) {
      var t = raw[i];
      if (opts[0].on) t = t.toLowerCase();
      if (opts[1].on) t = t.replace(/[^a-zA-Z]/g, "");
      if (!t || (opts[2].on && stops[t.toLowerCase()])) continue;
      if (opts[3].on) t = stem(t);
      out.push(t);
    }
    return out;
  }

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  p.mousePressed = function () {
    for (var i = 0; i < btnRects.length; i++) {
      var r = btnRects[i];
      if (p.mouseX >= r.x && p.mouseX <= r.x + r.w && p.mouseY >= r.y && p.mouseY <= r.y + r.h) {
        opts[i].on = !opts[i].on;
      }
    }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    var pad = 20, gap = 10, bw = (p.width - pad * 2 - gap * 3) / 4, bh = 36;
    btnRects = [];
    p.textSize(13);
    for (var i = 0; i < opts.length; i++) {
      var bx = pad + i * (bw + gap), by = 16;
      btnRects.push({ x: bx, y: by, w: bw, h: bh });
      if (opts[i].on) { p.fill(36, 70, 216); p.stroke(36, 70, 216); }
      else { p.fill(250, 250, 251); p.stroke(20, 24, 31, 30); }
      p.strokeWeight(1.5);
      p.rect(bx, by, bw, bh, 6);
      p.noStroke();
      if (opts[i].on) { p.fill(250, 250, 251); } else { p.fill(20, 24, 31); }
      p.textAlign(p.CENTER, p.CENTER);
      p.text(opts[i].label, bx + bw / 2, by + bh / 2);
    }

    var toks = processTokens(), seen = {}, unique = 0;
    for (var k = 0; k < toks.length; k++) {
      if (!seen[toks[k]]) { seen[toks[k]] = 1; unique++; }
    }
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Output tokens:", pad, 70);

    var tx = pad, ty = 96;
    for (var j = 0; j < toks.length; j++) {
      var tw = p.textWidth(toks[j]) + 14;
      if (tx + tw > p.width - pad) { tx = pad; ty += 30; }
      p.fill(20, 24, 31, 30);
      p.noStroke();
      p.rect(tx, ty, tw, 22, 4);
      p.fill(20, 24, 31);
      p.textAlign(p.LEFT, p.CENTER);
      p.text(toks[j], tx + 7, ty + 11);
      tx += tw + 6;
    }

    var maxW = p.width - pad * 2 - 140, y1 = p.height - 82, y2 = p.height - 46;
    var ttr = toks.length ? unique / toks.length : 0;
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("Total tokens", pad, y1 + 10);
    p.text("Unique vocab", pad, y2 + 10);
    p.fill(20, 24, 31, 30);
    p.rect(pad + 120, y1, maxW, 20, 4);
    p.rect(pad + 120, y2, maxW, 20, 4);
    p.fill(14, 140, 122);
    p.rect(pad + 120, y1, maxW * (toks.length / raw.length), 20, 4);
    p.fill(255, 79, 31);
    p.rect(pad + 120, y2, maxW * (unique / raw.length), 20, 4);
    p.fill(20, 24, 31);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text(toks.length + " / " + raw.length, p.width - pad, y1 + 10);
    p.text(unique + "  (TTR " + ttr.toFixed(3) + ")", p.width - pad, y2 + 10);
  };
}
```

## The idea

Preprocessing is a sequence of small, reversible-looking decisions that each throw away a specific kind of variation. You keep the steps that erase noise for your task, and skip the ones that erase signal.

**Case folding and punctuation removal.** Turning all text lowercase merges `"The"` at the start of a sentence with `"the"` in the middle. Stripping punctuation merges `"park!"` and `"park."` with `"park"`. That usually helps topic search, though it hurts tasks where capitalization marks names (like `"Apple"` vs. `"apple"`) or punctuation marks sentiment (`"great!"` vs. `"great?"`).

**Stopword removal.** Very frequent function words such as `"the"`, `"are"`, `"in"` and `"and"` appear in nearly every document. Dropping them shrinks indexes and speeds up bag-of-words models. Be careful with negation words like `"not"` and `"never"`: dropping `"not"` turns `"not running"` into `"running"` and flips the meaning.

**Stemming.** A stemmer applies a fixed list of suffix-stripping rules without looking up words in a dictionary. The classic example is the Porter stemmer (Martin F. Porter, "An algorithm for suffix stripping", 1980). Stemmers are fast and simple, though their outputs are often truncated fragments rather than real words, such as turning `"studies"` into `"studi"` and `"happily"` into `"happili"`. Two common failure modes are *over-stemming* (merging unrelated words onto the same stem) and *under-stemming* (failing to merge related forms).

**Lemmatization.** A lemmatizer uses a vocabulary and morphological rules to return the dictionary base form, called the *lemma*. It turns `"studies"` into `"study"`, `"happily"` into `"happy"`, and `"are"` into `"be"`. When the same spelling can play two grammatical roles, a lemmatizer may also use the part of speech tag to pick the right base form (for instance, `"saw"` as a verb becomes `"see"`, whereas as a noun it stays `"saw"`).

## Measuring vocabulary compression

One quick way to track how much repetition a corpus shows after preprocessing is the **type-token ratio (TTR)**:

$$
\text{TTR} = \frac{|V|}{N}
$$

Here $N$ is the total number of token occurrences in the text, and $|V|$ is the number of unique tokens (called *types*) in the vocabulary $V$. A value close to 1 means almost every token is unique. Lowering TTR by merging variants means the model sees the same feature more often.

## The worked example

Start with the same three sentences from the sketch:

1. `"The dogs are running happily in the park!"`
2. `"One dog studies running, and it loves the park."`
3. `"The cats are not running on the studies."`

Run each stage in order and count total tokens ($N$), unique tokens ($|V|$) and TTR. Keep `"not"` out of the stopword list so the negation survives.

| Stage | Total $N$ | Vocab $\|V\|$ | TTR | What changed |
|---|---:|---:|---:|---|
| Raw whitespace | 25 | 20 | 0.800 | Punctuation stays glued to words; `"The"` and `"the"` differ |
| Lowercase + drop punctuation | 25 | 16 | 0.640 | `"The"`/`"the"`, `"park!"`/`"park."`, `"running,"`/`"running"` and `"studies."`/`"studies"` merge |
| Drop stopwords (keeping `"not"`) | 14 | 10 | 0.714 | 11 function words removed; remaining tokens carry more topic signal |
| Rule-based stemmer | 14 | 9 | 0.643 | `"dogs"` joins `"dog"`, dropping vocabulary from 10 to 9 |
| Lemmatization | 14 | 9 | 0.643 | Same vocabulary size, but real dictionary words |

Notice why TTR briefly rose from `0.640` to `0.714` after removing stopwords: stopwords repeat heavily, so dropping them removed 11 tokens ($N$) while only removing 6 unique types ($|V|$).

Compare the transformed words side by side. The simple suffix rules strip `"dogs"` and `"cats"` cleanly, turn `"running"` into `"run"`, and leave rough stems on `"happily"` (`"happili"`), `"studies"` (`"studi"`) and `"loves"` (`"lov"`). Lemmatization maps them to clean dictionary words: `"happy"`, `"study"` and `"love"`.

## Code

This script reproduces every stage, token list, count and TTR above using only the Python standard library.

```python
import re

STOPWORDS = {"the", "a", "an", "is", "are", "was", "to", "of", "in", "and", "it", "for", "on"}

CORPUS = [
    "The dogs are running happily in the park!",
    "One dog studies running, and it loves the park.",
    "The cats are not running on the studies.",
]

def rule_stem(word):
    if len(word) <= 3:
        return word
    if word.endswith("ing") and len(word) > 5:
        base = word[:-3]
        if len(base) >= 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "i"
    if word.endswith("ily") and len(word) > 4:
        return word[:-1] + "i"
    if word.endswith("es") and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word

LEMMAS = {
    "dogs": "dog",
    "cats": "cat",
    "running": "run",
    "happily": "happy",
    "studies": "study",
    "loves": "love",
    "are": "be",
}

def report(label, tokens):
    total = len(tokens)
    vocab = len(set(tokens))
    ttr = vocab / total if total else 0.0
    print(f"{label:18s} | total={total:2d} | vocab={vocab:2d} | TTR={ttr:.3f}")

raw = [w for s in CORPUS for w in s.split()]
clean = [w for s in CORPUS for w in re.sub(r"[^a-z\s]", "", s.lower()).split()]
no_stop = [w for w in clean if w not in STOPWORDS]
stemmed = [rule_stem(w) for w in no_stop]
lemmatized = [LEMMAS.get(w, w) for w in no_stop]

report("raw whitespace", raw)
report("lowercase + punct", clean)
report("drop stopwords", no_stop)
report("rule stemmer", stemmed)
report("lemmatized", lemmatized)

print("\nDistinct pairs (token -> stem | lemma):")
for t in sorted(set(no_stop)):
    st = rule_stem(t)
    lm = LEMMAS.get(t, t)
    if st != t or lm != t:
        print(f"  {t:8s} -> {st:8s} | {lm}")
```

## Where this shows up in LLMs

Modern language models train on subword tokens produced directly from lightly cleaned text, so they intentionally skip stopword removal, stemming and aggressive lowercasing. Keeping punctuation, casing and words like `"not"` lets a model distinguish code, proper nouns and negation. Classic preprocessing still shows up around LLMs: normalizing text before deduplicating training corpora, cleaning queries for keyword search indexes, and building fast, interpretable baselines.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why does TTR rise from 0.640 to 0.714 after removing stopwords?",
      "options": [
        "Stopwords were added to the vocabulary",
        "The stemmer created new fragments",
        "Dropping stopwords removes more repeated occurrences than unique types",
        "Lowercasing failed on the first sentence"
      ],
      "answer": 2,
      "explain": "Removing stopwords drops 11 total token occurrences (25 down to 14) but only 6 unique types (16 down to 10), so the ratio |V|/N rises from 0.640 to 0.714."
    },
    {
      "q": "How does stemming differ from lemmatization?",
      "options": [
        "Stemming strips suffixes by rule and may produce non-words; lemmatization returns a dictionary base form",
        "Stemming requires a part-of-speech tagger; lemmatization only removes spaces",
        "Lemmatization always produces a smaller vocabulary than stemming",
        "Stemming only handles punctuation while lemmatization handles casing"
      ],
      "answer": 0,
      "explain": "Rule-based stemmers chop endings without checking a dictionary, producing forms like 'studi' or 'lov'. Lemmatizers return valid dictionary entries like 'study' and 'love'."
    },
    {
      "q": "Why should you think twice before putting 'not' in a stopword list for sentiment analysis?",
      "options": [
        "It increases vocabulary size too much",
        "It is a punctuation mark rather than a word",
        "Stemmers already delete negation words",
        "Removing 'not' can flip the polarity of a sentence such as 'not good'"
      ],
      "answer": 3,
      "explain": "Generic stopword lists drop high-frequency function words blindly. Without 'not', a sentiment model sees 'not good' as identical to 'good'."
    },
    {
      "q": "Why do modern LLMs skip stemming and stopword removal before tokenization?",
      "options": [
        "Subword tokenizers cannot process lowercase letters",
        "Models learn useful signal from casing, punctuation, word endings and negation",
        "Stemming makes the context window longer",
        "Stopwords are already removed by the softmax layer"
      ],
      "answer": 1,
      "explain": "Modern neural models need exact surface cues for code, proper nouns, grammar and negation. Throwing those away early removes information the model could otherwise learn."
    }
  ]
}
```
