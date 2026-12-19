---
title: "Looking at data"
summary: "Before you train anything, summarise your data with a few numbers and a histogram. You can do this in plain Python, without a plotting library."
---

Before a model learns from data, you need to know what the data looks like. Is it centred near zero? Are there a few extreme values? Are the values spread out or bunched together? Plotting answers these questions, but in this site plots from matplotlib cannot be shown. Instead you will read the picture in two ways: a few **summary statistics** that describe the centre and the spread, and a **histogram** that counts how many values fall in each range. The histogram can be drawn as text in Python, and as a bar chart with p5 for the picture.

## The histogram as a bar chart

The data below are twelve small numbers. Split the range from 0 to 10 into five bins of width 2. Each bar counts how many values fall inside its bin. Hover a bar to read its count.

```p5
// @title Histogram of 12 values in five bins of width 2
// @height 320
// @caption Hover a bar. Its height is how many of the 12 values fall inside that range.
function sketch(p, size) {
  var counts = [1, 5, 3, 2, 1];
  var labels = ["0-2", "2-4", "4-6", "6-8", "8-10"];
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.draw = function () {
    p.background(250, 250, 251);
    var left = 60, right = p.width - 20, base = p.height - 50, top = 40;
    var bw = (right - left) / counts.length;
    var scale = (base - top) / 6;
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(left, base, right, base);
    p.line(left, top, left, base);
    var hot = -1;
    for (var i = 0; i < counts.length; i++) {
      var x = left + i * bw;
      if (p.mouseX > x && p.mouseX < x + bw && p.mouseY > top && p.mouseY < base) hot = i;
    }
    p.noStroke(); p.textAlign(p.CENTER, p.CENTER); p.textSize(13);
    for (var k = 0; k < counts.length; k++) {
      var x2 = left + k * bw, h = counts[k] * scale;
      p.fill(k === hot ? p.color(255, 79, 31) : p.color(36, 70, 216));
      p.rect(x2 + 8, base - h, bw - 16, h, 4);
      p.fill(110, 118, 129);
      p.text(labels[k], x2 + bw / 2, base + 16);
      p.fill(20, 24, 31);
      p.text(counts[k], x2 + bw / 2, base - h - 12);
    }
    p.textAlign(p.LEFT, p.TOP); p.textSize(14);
    p.text(hot >= 0 ? "bin " + labels[hot] + ": " + counts[hot] + " values" : "Hover a bar to read its count", left, 12);
  };
}
```

The tallest bar is the place where the data is most crowded. A histogram shows shape at a glance: a single tall bar in the middle is one kind of data, two peaks is another, and a long tail to the right is a skewed one.

## Summary statistics

A few numbers summarise the centre and the spread:

- The **mean** is the sum divided by the count. It is pulled toward large values.
- The **median** is the middle value when the data are sorted. With an even count, it is the average of the two middle values. It is not pulled by a few extreme values.
- The **standard deviation** measures typical distance from the mean. It is the square root of the average squared distance.
- The **minimum** and **maximum** show the range.

## Formula

The standard deviation of $n$ values $x_1, \ldots, x_n$ with mean $\bar{x}$ is

$$
\sigma = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(x_i - \bar{x}\right)^2}
$$

Here $\bar{x}$ is the mean, $x_i - \bar{x}$ is how far value $i$ sits from the mean, and squaring makes every distance positive before the average is taken. NumPy's `std` uses this form (the population version, with division by $n$).

## Worked example

Take the twelve values 1, 2, 2, 3, 3, 3, 4, 4, 5, 6, 7 and 9. Their sum is 49, so the mean is 49 divided by 12, about 4.083. Sorted, the sixth value is 3 and the seventh is 4, so the median is 3.5. The mean is larger than the median because the largest value, 9, pulls it upward.

Count the bins. The range 0 to 2 holds 1 value, the range 2 to 4 holds 5 values (2, 2, 3, 3, 3), the range 4 to 6 holds 3 values (4, 4, 5), the range 6 to 8 holds 2 values (6, 7) and the range 8 to 10 holds 1 value (9). The counts sum to 12, which is the number of values, so no value was lost.

For the spread, the squares of the values add to 259. Divide by 12 to get 21.583. Subtract the squared mean, 4.083 squared, which is 16.674. That leaves 4.910, and its square root is about 2.216.

## Try it

The block prints the summary statistics, then draws the histogram as text. Each `#` is one value in its bin. Read the output the same way you read the p5 bars.

```python
import numpy as np

data = np.array([1, 2, 2, 3, 3, 3, 4, 4, 5, 6, 7, 9])

print("count:", len(data))
print("mean:", round(data.mean(), 3))
print("median:", np.median(data))
print("min and max:", data.min(), data.max())
print("standard deviation:", round(data.std(), 3))

counts, edges = np.histogram(data, bins=[0, 2, 4, 6, 8, 10])
print("counts per bin:", counts.tolist())
for c, lo, hi in zip(counts, edges[:-1], edges[1:]):
    print(f"{int(lo):>2}-{int(hi):<2} | " + "#" * int(c) + f" {int(c)}")
```

## Where this shows up in LLMs

Before training a language model, engineers look at the distribution of sentence lengths, token counts and label frequencies, because a skewed dataset can teach a model the wrong habits. Statistics such as mean and standard deviation are also used to normalise inputs, which is the centring step from the broadcasting lesson. A histogram of model scores is one of the simplest ways to check whether a classifier is confident or hesitant.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, which bin is the tallest?",
      "options": ["0-2", "2-4", "4-6", "8-10"],
      "answer": 1,
      "explain": "The 2-4 bin holds five values, more than any other bin. The 4-6 bin holds three, so it is the next tallest, which is a tempting mistake if you forget to count the 2s."
    },
    {
      "q": "For an even number of values, what is the median?",
      "options": ["The 6th value", "The average of the two middle values", "The largest value", "The mean"],
      "answer": 1,
      "explain": "With 12 values the median is the average of the 6th and 7th sorted values, here 3 and 4, giving 3.5. The 6th value alone is only the lower of the two middle values."
    },
    {
      "q": "Why is the mean (about 4.083) larger than the median (3.5) in the worked example?",
      "options": ["The mean is always the middle value", "The median is pulled by outliers more than the mean", "The mean is pulled toward large values such as 9", "The two are always equal"],
      "answer": 2,
      "explain": "The mean uses every value's size, so the large 9 pulls it upward. The median only cares about position, so it stays at 3.5. The mean is not the middle value, and the median is the one resistant to outliers."
    },
    {
      "q": "Which NumPy call counts how many values fall into each bin?",
      "options": ["np.sum", "np.histogram", "np.median", "np.std"],
      "answer": 1,
      "explain": "np.histogram returns the counts and the bin edges. The other three calls summarise the values but do not count them into ranges."
    }
  ]
}
```
