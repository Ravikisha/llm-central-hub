---
title: "Lists and dictionaries"
summary: "A list keeps items in order and finds them by position. A dictionary stores pairs and finds values by key. Text models use both every day."
---

Real data comes in groups. A sentence is a group of words, a dataset is a group of examples, and a vocabulary is a group of words paired with their IDs. Python has two containers for groups: the **list**, which keeps items in order and finds them by position, and the **dictionary**, which stores pairs of a key and a value and finds values by key.

## A list is a row of numbered boxes

Each box below holds one number and has an index. Indexes start at 0, which is the most common source of confusion for beginners. Click a box to add 1 to its value.

```p5
// @title A list is a row of numbered boxes
// @height 260
// @caption Click a box to add 1 to its value. Each box has an index, and the indexes start at 0.
function sketch(p, size) {
  var vals = [3, 1, 4, 1, 5];
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  function boxW() { return Math.min(70, (p.width - 40) / vals.length); }
  function left() { return (p.width - boxW() * vals.length) / 2; }
  p.mousePressed = function () {
    var w = boxW(), x0 = left(), y0 = p.height * 0.38, h = 60;
    for (var i = 0; i < vals.length; i++) {
      var x = x0 + i * w;
      if (p.mouseX > x + 4 && p.mouseX < x + w - 4 && p.mouseY > y0 && p.mouseY < y0 + h) vals[i] += 1;
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var w = boxW(), x0 = left(), y0 = p.height * 0.38, h = 60;
    var sum = 0;
    p.textAlign(p.CENTER, p.CENTER);
    for (var i = 0; i < vals.length; i++) {
      var x = x0 + i * w;
      sum += vals[i];
      var hot = p.mouseX > x && p.mouseX < x + w && p.mouseY > y0 && p.mouseY < y0 + h;
      p.stroke(20, 24, 31, 30); p.strokeWeight(1);
      p.fill(hot ? p.color(255, 79, 31) : p.color(255));
      p.rect(x + 4, y0, w - 8, h, 6);
      p.noStroke(); p.fill(20, 24, 31); p.textSize(20);
      p.text(vals[i], x + w / 2, y0 + h / 2);
      p.fill(110, 118, 129); p.textSize(13);
      p.text("index " + i, x + w / 2, y0 - 16);
    }
    p.fill(20, 24, 31); p.textSize(14);
    p.text("sum of the list: " + sum, p.width / 2, p.height * 0.75);
    p.fill(110, 118, 129); p.textSize(13);
    p.text("list = [" + vals.join(", ") + "]", p.width / 2, p.height * 0.85);
  };
}
```

Watch the sum change as you click. The list is one object, but each box can be read or changed on its own by its index.

## The idea

A list is ordered and can hold repeats. `words[0]` is the first item and `words[-1]` is the last, which is handy when you do not know the length. Adding is done with `append`, and `len(words)` counts the items.

A dictionary is a set of key-value pairs written with curly braces, such as `{"cat": 1}`. You look up a value by its key, not by its position, so `counts["cat"]` works no matter where "cat" was inserted. Keys must be unique. Dictionaries keep insertion order in modern Python, so printing them shows items in the order they were added.

## Worked example: counting words

Take the sentence "the cat sat on the mat", split into six words: `the`, `cat`, `sat`, `on`, `the`, `mat`. The first word is `the` at index 0. The last word is `mat` at index 5, which you can also reach with index `-1`. The list has length 6.

To count words, start with an empty dictionary. For each word, look up its current count, using 0 if the word is new, then add 1. After `the` the dictionary holds `{"the": 1}`. After `cat` it holds `{"the": 1, "cat": 1}`. When the second `the` arrives, its count goes from 1 to 2. The final dictionary is `{"the": 2, "cat": 1, "sat": 1, "on": 1, "mat": 1}`, and the total count is 2 + 1 + 1 + 1 + 1 = 6, which equals the list length.

## Try it

The block builds the word list, indexes into it and counts the words with a dictionary. It also builds a list of word lengths with a list comprehension, which is a short loop that produces a new list.

```python
words = ["the", "cat", "sat", "on", "the", "mat"]

print("first word:", words[0])
print("last word:", words[-1])
print("length:", len(words))

counts = {}
for w in words:
    counts[w] = counts.get(w, 0) + 1
print("counts:", counts)
print("count of 'the':", counts["the"])

lengths = [len(w) for w in words]
print("word lengths:", lengths)
print("total letters:", sum(lengths))
```

## Where this shows up in LLMs

A tokenizer is a dictionary from text pieces to integer IDs, and the reverse lookup is a second dictionary. A sentence becomes a list of IDs, and the model reads that list by position. Batches of training data are lists of examples, and each example is often a dictionary with keys such as `"text"` and `"label"`. Looking things up by key instead of by position is how most data pipelines stay readable.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "For a list of six words, what does words[-1] give you?",
      "options": ["The first word", "The last word", "The second word", "An error"],
      "answer": 1,
      "explain": "A negative index counts from the end, so -1 is the last item. The tempting first word is wrong because the index counts back from the end, not from the start."
    },
    {
      "q": "counts.get(\"cat\", 0) returns what when \"cat\" is not yet a key?",
      "options": ["An error", "None", "0", "\"cat\""],
      "answer": 2,
      "explain": "get returns the default value, here 0, when the key is missing. Indexing with counts[\"cat\"] would raise an error instead, which is why get is used when counting."
    },
    {
      "q": "In the worked example, how many times does \"the\" appear in the sentence?",
      "options": ["1", "2", "3", "6"],
      "answer": 1,
      "explain": "\"the\" appears at index 0 and index 4, so its count is 2. The 6 is the total number of words, not the count of one word."
    },
    {
      "q": "Why is a dictionary a better fit than a list for word counts?",
      "options": ["Dictionaries print faster", "You can look up a word by its key directly", "Lists cannot hold strings", "Dictionaries sort their items automatically"],
      "answer": 1,
      "explain": "A key lookup goes straight to the value you want. A list would need a search through every item. Dictionaries do not sort automatically, so the last option is false."
    }
  ]
}
```
