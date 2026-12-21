---
title: "Functions and loops"
summary: "A loop repeats a step for each item, and a function packs a step under a name so you can reuse it with different inputs."
---

Most useful code does the same thing many times. You add up every score in a list, you apply the same preprocessing to every sentence in a dataset, you repeat a training step thousands of times. A **loop** repeats a block of code. A **function** wraps a block of code under a name, takes inputs and returns a result.

## One loop, one running total

Drag left and right across the canvas to choose how many steps `n` the loop runs, from 1 to 10. Each cell is one pass through the loop. The number under the cells is the running total after the last pass.

```p5
// @title A loop adds one step at a time
// @height 300
// @caption Drag left and right to change n. Each cell is one pass through the loop, and the total builds up step by step.
function sketch(p, size) {
  var n = 5;
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mouseDragged = function () {
    n = Math.max(1, Math.min(10, Math.round(p.mouseX / p.width * 9) + 1));
  };
  p.mousePressed = function () {
    n = Math.max(1, Math.min(10, Math.round(p.mouseX / p.width * 9) + 1));
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var total = 0;
    var cell = Math.min(54, (p.width - 60) / 10);
    var x0 = (p.width - cell * 10) / 2;
    p.textAlign(p.CENTER, p.CENTER);
    p.noStroke();
    for (var i = 1; i <= 10; i++) {
      var on = i <= n;
      if (on) total += i;
      p.fill(on ? p.color(36, 70, 216) : p.color(20, 24, 31, 14));
      p.rect(x0 + (i - 1) * cell + 3, p.height * 0.3, cell - 6, cell, 6);
      p.fill(on ? p.color(255) : p.color(110, 118, 129));
      p.textSize(14);
      p.text(i, x0 + (i - 1) * cell + cell / 2, p.height * 0.3 + cell / 2);
    }
    p.fill(20, 24, 31); p.textSize(16);
    p.text("for i in range(1, " + (n + 1) + "):  total += i", p.width / 2, p.height * 0.62);
    p.textSize(22);
    p.text("total = " + total, p.width / 2, p.height * 0.76);
    p.fill(110, 118, 129); p.textSize(13);
    p.text("drag to change how many passes the loop makes", p.width / 2, p.height * 0.9);
  };
}
```

Notice that the total is not computed by a formula. It grows one pass at a time, which is exactly what a loop does.

## The idea of a loop

A `for` loop walks through a sequence. On each pass, the loop variable takes the next value, and the indented block runs once. When the sequence ends, the loop ends. If you need both the position and the value inside the loop, `enumerate(items)` yields `(index, item)` pairs cleanly without a manual counter. A `while` loop is different: it keeps going as long as a condition stays true, which helps when you do not know how many steps you need ahead of time.

A function is a named recipe. You write `def`, a name, the inputs in brackets and then the indented body. Parameters can carry default values such as `scale=1.0` so callers only specify overrides when needed. Variables created inside a function are local to that call, which keeps one function from accidentally overwriting data elsewhere in your script. The `return` line sends a value back to whoever called the function and exits the function immediately. Once written, the function can be called with any inputs, which is the reason to write one.

Beginners often mix up `print` and `return`. A `print` call only displays text on screen and leaves the function returning `None`, which breaks any caller that tries to add or store the result. Use `return` when later code needs the value, and print the returned result at the call site. Also watch boundary cases in loops and helpers: in the `average` function below, passing an empty list `[]` makes `len(values)` zero and triggers a division-by-zero error unless you check `if not values:` first.

## Formula

The sum of the first $n$ whole numbers is

$$
S_n = \sum_{i=1}^{n} i = 1 + 2 + \cdots + n
$$

Here $i$ is the loop variable, the number on the current pass, and $n$ is how many passes you make. The loop computes $S_n$ by keeping a running total, which is the same idea as the formula's sum.

## Worked example

Take the numbers 2, 4, 6 and 8 and compute their average with a function. The function starts with `total = 0`. Pass one adds 2, so the total is 2. Pass two adds 4, giving 6. Pass three adds 6, giving 12. Pass four adds 8, giving 20. The loop stops because there are no more values. Divide the total 20 by the count 4 to get 5.0.

Now run the loop `for i in range(1, 6)` to sum 1 to 5. The running totals after each pass are 1, 3, 6, 10 and 15. The final total is 15, matching the formula $\frac{5 \cdot 6}{2} = 15$.

## Try it

The block defines `average`, runs the sum loop and then runs a `while` loop that halves a number until it reaches 1 or below. Calling `average([2, 4, 6, 8])` passes the list in, accumulates each item, and hands back the final float.

```python
def average(values):
    total = 0
    for v in values:
        total += v
    return total / len(values)

print("average of 2, 4, 6, 8:", average([2, 4, 6, 8]))

total = 0
for i in range(1, 6):
    total += i
    print("after pass", i, "the total is", total)

x = 100
steps = 0
while x > 1:
    x = x / 2
    steps += 1
print("halvings until x is 1 or less:", steps, "final x:", round(x, 3))
```

Check the output. The final value of `x` is 0.781 after 7 halvings, because 100 halved seven times is about 0.78.

## Where this shows up in LLMs

Training a model is a loop: for each batch of text, compute the error, adjust the weights and repeat for many epochs. A function such as `average` is the same shape as the loss averaging you will see in every training script. Libraries wrap these loops inside functions so that you can call `model.fit()` once and let the loop run underneath.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "After for i in range(1, 4), what values does i take?",
      "options": ["1, 2, 3", "1, 2, 3, 4", "0, 1, 2", "1, 3"],
      "answer": 0,
      "explain": "range(1, 4) starts at 1 and stops before 4, so it gives 1, 2 and 3. The option with 4 is tempting, but the stop value is excluded."
    },
    {
      "q": "What does average([10, 20]) return?",
      "options": ["15", "30", "15.0", "10"],
      "answer": 2,
      "explain": "The total is 30 and the division by 2 gives 15.0. The int 15 is wrong because / always returns a float in Python 3."
    },
    {
      "q": "In the worked example, the running total starts at 0 and adds 1 through 5. What is the total after the third pass?",
      "options": ["3", "4", "10", "6"],
      "answer": 3,
      "explain": "Passes add 1, then 2, then 3, so the total is 6. The 10 is the total after four passes, a common off-by-one slip."
    },
    {
      "q": "When does a while loop stop?",
      "options": ["After exactly 10 passes", "When its condition becomes False", "When the function returns", "Never"],
      "answer": 1,
      "explain": "A while loop checks its condition before each pass. Once the condition is False, the loop stops, and the number of passes depends on the data."
    }
  ]
}
```
