---
title: "Values, variables and types"
summary: "A value is a piece of data, a variable is a name that points to it, and the type decides what you can do with it."
---

Every program works with data: a number, a word, a yes or no. Python needs two things to hold that data: a **value**, which is the data itself, and a **variable**, which is a name you choose to refer to it. A model's learning rate, a sentence you feed it and the flag "is this a training run?" are all values stored under names.

The catch is that not every value behaves the same. You can add two numbers, but adding a number to a word needs an explicit conversion. The **type** of a value tells Python which operations make sense.

## Four types you will meet first

Click a box below. Each box is one value stored under a name. The panel shows its type and what happens when you add 1 to it.

```p5
// @title Values have types
// @height 300
// @caption Click a box. The text under it shows the type and what adding 1 does to that value.
function sketch(p, size) {
  var items = [
    { label: "age", v: 25, type: "int", note: "whole number, counts things", plus: "26" },
    { label: "height", v: 1.72, type: "float", note: "decimal number, measures things", plus: "2.72" },
    { label: "name", v: "Ada", type: "str", note: "text, always in quotes", plus: "error: can't add 1 to text" },
    { label: "is_student", v: true, type: "bool", note: "only True or False", plus: "2 (True counts as 1)" }
  ];
  var sel = 0;
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mousePressed = function () {
    var w = p.width / items.length;
    var i = Math.floor(p.mouseX / w);
    if (i >= 0 && i < items.length && p.mouseY < p.height * 0.5) sel = i;
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var w = p.width / items.length;
    p.noStroke();
    p.textAlign(p.CENTER, p.CENTER);
    for (var i = 0; i < items.length; i++) {
      var it = items[i];
      var on = i === sel;
      p.fill(on ? p.color(255, 79, 31) : p.color(20, 24, 31, 14));
      p.rect(i * w + 8, 16, w - 16, p.height * 0.42, 8);
      p.fill(on ? p.color(255) : p.color(20, 24, 31));
      p.textSize(13);
      p.text(it.label, i * w + w / 2, 34);
      p.textSize(20);
      p.text(String(it.v), i * w + w / 2, 62);
    }
    var cur = items[sel];
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31); p.textSize(15);
    p.text("type: " + cur.type, 24, p.height * 0.55);
    p.fill(110, 118, 129); p.textSize(13);
    p.text(cur.note, 24, p.height * 0.55 + 26);
    p.text("adding 1 gives: " + cur.plus, 24, p.height * 0.55 + 50);
  };
}
```

Click the name box and read the last line. Python refuses to guess what "Ada" plus 1 should mean, and it stops with an error. That refusal is useful: it catches mistakes early.

## Variables are names, not boxes

When you write `age = 25`, Python creates the value `25` and attaches the name `age` to it. Writing `age = 30` later attaches the name to a different value. The old value is simply dropped if nothing else uses it.

Names are case sensitive, so `Age` and `age` are two different variables. Use lowercase words joined by underscores, such as `learning_rate`.

## Arithmetic and the two kinds of division

Numbers support the usual operators: `+`, `-`, `*`, and `/`. Division has a trap. `/` always returns a decimal, even when the answer is whole, so `8 / 2` is `4.0`. The `//` operator does integer division and drops the remainder, so `7 // 2` is `3`.

## Worked example

Let `age = 25` and `height = 1.72`. Compute `age + 5` step by step. Start with the stored value 25. Add 5 and the result is 30. Python stores 30 under a new result name if you ask it to, and `age` still holds 25.

Now compute `7 / 2`. The true quotient is 3.5, so Python prints `3.5`, a float. Compute `7 // 2`. Python keeps only the whole part, 3, so it prints `3`, an int.

Compute `height * 2`. The value 1.72 is a float, and 2 is an int, so the result is a float: 3.44. Mixing int and float in arithmetic gives a float.

## Try it

Run the block. It checks each value's type with `type()` and repeats the calculations from the worked example.

```python
age = 25
height = 1.72
name = "Ada"
is_student = True

print(type(age).__name__, age)
print(type(height).__name__, height)
print(type(name).__name__, name)
print(type(is_student).__name__, is_student)

print("age plus 5:", age + 5)
print("7 / 2 =", 7 / 2, "and 7 // 2 =", 7 // 2)
print("height times 2:", round(height * 2, 3))
print("text times 3:", name * 3)
```

## Where this shows up in LLMs

A training run is configured with dozens of values: the learning rate is a float, the number of layers is an int, the model name is a string and "use mixed precision" is a bool. Libraries check these types before they start, so a learning rate passed as text fails loudly rather than training a broken model. Tokenizers also turn strings into integer IDs, and every number inside a model is a float.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the type of the result of 7 / 2 in Python 3?",
      "options": ["int", "str", "float", "bool"],
      "answer": 2,
      "explain": "The / operator always gives a decimal result, 3.5, which is a float. The tempting int is wrong because // is the operator that drops the decimal part."
    },
    {
      "q": "Which of these is a string, not a number?",
      "options": ["42", "4.2", "True", "42 with no quotes"],
      "answer": 0,
      "explain": "\"42\" is in quotes, so it is text. Without quotes, 42 would be an int, which is why the quotes matter."
    },
    {
      "q": "In the worked example, age is 25. After you run age + 5 and print it, what appears?",
      "options": ["25", "30", "5", "255"],
      "answer": 1,
      "explain": "The sum is 30. Tempting 25 is wrong because the addition creates a new value; it does not change the stored age."
    },
    {
      "q": "What does 7 // 2 give?",
      "options": ["3.5", "4", "3", "2"],
      "answer": 2,
      "explain": "Integer division keeps the whole part of 3.5, which is 3. The 4 is rounded up, and Python does not round for //."
    }
  ]
}
```
