---
title: "Vectors and the dot product"
summary: "A word becomes a list of numbers. Two words are alike when their lists point the same way, and the dot product measures that."
---

A language model cannot read words. It reads lists of numbers, and it has to decide whether two of those lists describe similar things. This lesson builds the one operation that answers that question: the dot product.

A **vector** is an ordered list of numbers. Read it as an arrow from the origin to a point. The list `[0.8, -0.5]` is one arrow in a plane. An **embedding** is a vector a model learns for each word or token, and real embeddings have hundreds or thousands of entries. The arithmetic is the same at any length.

## Two arrows, one number

Drag the orange arrow below. The blue arrow stays put. The thick teal segment is the shadow the orange arrow casts onto the blue one: the **projection**. Watch the number in the corner.

```p5
// @title Dot product as projection
// @height 340
// @caption Drag the orange vector. The thick teal segment is the shadow of a on b. Its length times the length of b is the dot product.
function sketch(p, size) {
  var a = { x: 0.8, y: -0.5 };
  var b = { x: 1.0, y: 0.25 };
  var drag = false;
  function unit() { return Math.min(p.width, p.height) * 0.21; }
  function X(v) { return p.width * 0.5 + v.x * unit(); }
  function Y(v) { return p.height * 0.52 - v.y * unit(); }
  function toWorld(mx, my) {
    return { x: (mx - p.width * 0.5) / unit(), y: (p.height * 0.52 - my) / unit() };
  }
  function arrow(x1, y1, x2, y2, r, g, b, w) {
    p.stroke(r, g, b); p.strokeWeight(w);
    p.line(x1, y1, x2, y2);
    var ang = Math.atan2(y2 - y1, x2 - x1), h = 11;
    p.noStroke(); p.fill(r, g, b);
    p.triangle(x2, y2,
      x2 - h * Math.cos(ang - 0.42), y2 - h * Math.sin(ang - 0.42),
      x2 - h * Math.cos(ang + 0.42), y2 - h * Math.sin(ang + 0.42));
  }
  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };
  p.mousePressed = function () {
    if (Math.hypot(p.mouseX - X(a), p.mouseY - Y(a)) < 30) drag = true;
  };
  p.mouseDragged = function () { if (drag) a = toWorld(p.mouseX, p.mouseY); };
  p.mouseReleased = function () { drag = false; };
  p.draw = function () {
    p.background(250, 250, 251);
    var dot = a.x * b.x + a.y * b.y;
    var t = dot / (b.x * b.x + b.y * b.y);
    var proj = { x: b.x * t, y: b.y * t };
    p.stroke(20, 24, 31, 28); p.strokeWeight(1);
    p.line(X({ x: -2, y: 0 }), Y({ x: -2, y: 0 }), X({ x: 2, y: 0 }), Y({ x: 2, y: 0 }));
    p.line(X({ x: 0, y: -2 }), Y({ x: 0, y: -2 }), X({ x: 0, y: 2 }), Y({ x: 0, y: 2 }));
    p.drawingContext.setLineDash([6, 6]);
    p.stroke(14, 140, 122, 170); p.strokeWeight(1.5);
    p.line(X(a), Y(a), X(proj), Y(proj));
    p.drawingContext.setLineDash([]);
    p.stroke(14, 140, 122); p.strokeWeight(5);
    p.line(X({ x: 0, y: 0 }), Y({ x: 0, y: 0 }), X(proj), Y(proj));
    arrow(X({ x: 0, y: 0 }), Y({ x: 0, y: 0 }), X(b), Y(b), 36, 70, 216, 3);
    arrow(X({ x: 0, y: 0 }), Y({ x: 0, y: 0 }), X(a), Y(a), 255, 79, 31, 3);
    p.noStroke(); p.fill(255, 79, 31); p.circle(X(a), Y(a), 12);
    p.fill(20, 24, 31); p.textSize(14); p.textAlign(p.LEFT, p.TOP);
    p.text("a · b = " + dot.toFixed(2), 14, 12);
    p.fill(110, 118, 129); p.textSize(12);
    p.text("orange a, blue b, teal shadow of a on b", 14, 34);
  };
}
```

Dragging the orange arrow shows the key fact. When it points close to blue, the teal shadow is nearly as long as the arrow itself, and the dot product is large. When it points at right angles to blue, the shadow shrinks to a point and the dot product is zero.

## The idea

The dot product takes two vectors and returns one number. It multiplies matching entries, then adds the products. Two things follow from that rule.

First, the number grows with length. Doubling one vector doubles the dot product. Second, the number depends on direction. Two arrows at right angles share no direction, so their dot product is zero, whatever their lengths.

Those two effects mix together, and that is the problem to solve. A model usually wants to compare direction and ignore length. The fix is the **cosine similarity**, which divides out the lengths. It is a value between $-1$ and $1$, and it depends only on the angle between the arrows.

## The formula

For two vectors with $n$ entries, the dot product is the sum of the products of matching entries:

$$
\mathbf{a}\cdot\mathbf{b} = \sum_{i=1}^{n} a_i\, b_i
$$

Here $a_i$ and $b_i$ are the $i$-th entries of $\mathbf{a}$ and $\mathbf{b}$, and $\sum$ means "add up over $i$ from 1 to $n$".

The second form ties the number to geometry:

$$
\mathbf{a}\cdot\mathbf{b} = \lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert\cos\theta
$$

Here $\lVert\mathbf{a}\rVert$ is the length of $\mathbf{a}$, and $\theta$ (theta) is the angle between the two arrows. Solving for the cosine gives the similarity measure:

$$
\cos\theta = \frac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert}
$$

If the arrows point the same way, $\cos\theta = 1$. At right angles it is $0$. Opposite, it is $-1$.

## The worked example

Three word-like vectors. These numbers are invented for this lesson, with three entries each, so you can check every step by hand. They are not taken from a real model.

| Word | Vector |
|------|--------|
| cat  | $(4, 3, 0)$ |
| dog  | $(3, 4, 1)$ |
| car  | $(0, 1, 4)$ |

**Step 1: the dot product of cat and dog.** Multiply matching entries and add: $4 \cdot 3 + 3 \cdot 4 + 0 \cdot 1 = 12 + 12 + 0 = 24$.

**Step 2: the lengths.** The length of cat is $\sqrt{4^2 + 3^2 + 0^2} = \sqrt{25} = 5$. The length of dog is $\sqrt{3^2 + 4^2 + 1^2} = \sqrt{26} \approx 5.099$.

**Step 3: the cosine.** Divide the dot product by the product of lengths: $24 / (5 \times 5.099) = 24 / 25.495 \approx 0.941$. The angle is about 19.7 degrees, so dog and cat point almost the same way.

**Step 4: cat and car.** The dot product is $4 \cdot 0 + 3 \cdot 1 + 0 \cdot 4 = 3$. The length of car is $\sqrt{17} \approx 4.123$. The cosine is $3 / (5 \times 4.123) \approx 0.146$, an angle of about 81.6 degrees. Car is far from cat.

**Step 5: the projection.** How much of dog points along cat? The length of the shadow is $(\mathbf{d}\cdot\mathbf{c}) / \lVert\mathbf{c}\rVert = 24 / 5 = 4.8$. As a vector, the shadow is $\frac{\mathbf{d}\cdot\mathbf{c}}{\mathbf{c}\cdot\mathbf{c}}\,\mathbf{c} = \frac{24}{25}(4, 3, 0) = (3.84, 2.88, 0)$. Its length is $\sqrt{3.84^2 + 2.88^2} = 4.8$, which matches.

**Step 6: what the projection leaves behind.** Subtract the shadow from dog: $(3, 4, 1) - (3.84, 2.88, 0) = (-0.84, 1.12, 1)$. Dot this with cat and you get $-3.36 + 3.36 + 0 = 0$. The leftover is perpendicular to cat. It is the part of dog that cat cannot explain, mostly the third entry, which cat lacks. Its length is $\sqrt{2.96} \approx 1.720$. Check the Pythagoras identity: $4.8^2 + 2.96 = 26 = \lVert\mathbf{d}\rVert^2$.

**Step 7: scaling changes nothing.** Double dog to $(6, 8, 2)$. The dot product with cat becomes 48, twice as big. The cosine is $48 / (5 \times 10.198) \approx 0.941$, exactly as before. This is why cosine similarity is the right tool when only direction should count.

So dog is closer to cat than car is, and the dot product says so too. But read the raw dot products carelessly and you get the wrong answer: 24 against 3 looks like "eight times more similar". The cosine, 0.941 against 0.146, gives the fair comparison.

## Try it in Python

This reproduces every number in the worked example. Press **Run**.

```python
import numpy as np

cat = np.array([4, 3, 0])
dog = np.array([3, 4, 1])
car = np.array([0, 1, 4])

def cosine(u, v):
    return (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))

print("cat . dog =", cat @ dog)
print("cat . car =", cat @ car)
print("|cat| =", round(np.linalg.norm(cat), 3), " |dog| =", round(np.linalg.norm(dog), 3))
print("cos(cat, dog) =", round(cosine(cat, dog), 3))
print("cos(cat, car) =", round(cosine(cat, car), 3))

# Projection of dog onto cat
shadow_len = (dog @ cat) / np.linalg.norm(cat)
shadow = (dog @ cat) / (cat @ cat) * cat
leftover = dog - shadow
print("shadow length =", round(shadow_len, 3))
print("shadow vector =", np.round(shadow, 3))
print("leftover =", np.round(leftover, 3), " dot with cat =", round(leftover @ cat, 10))

# Scaling dog does not change the cosine
print("cos(cat, 2*dog) =", round(cosine(cat, 2 * dog), 3), " dot =", (2 * dog) @ cat)
```

## Where this shows up in LLMs

Inside a transformer, attention computes a dot product between each query vector and every key vector, and the result sets how much one token attends to another. Retrieval systems that search by meaning often embed documents and queries into vectors, then rank documents by cosine similarity, which is a dot product of normalized vectors. Every similarity check in these systems is this one operation.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Dog has dot product 24 with cat, and car has dot product 3 with cat. A student says dog is eight times more similar. What is wrong with that claim?",
      "options": ["Nothing, 24 is eight times 3", "The dot product ignores the dimensions", "The dot product mixes length with direction, so the cosine (0.941 against 0.146) is the fair comparison", "Dog is not a vector"],
      "answer": 2,
      "explain": "The raw dot product grows with the lengths of the vectors. Cosine divides the lengths out, so it compares direction only. Option A is arithmetic, not similarity."
    },
    {
      "q": "Using cat = (4, 3, 0) and car = (0, 1, 4), what is cat · car?",
      "options": ["0", "3", "7", "25"],
      "answer": 1,
      "explain": "The products are 4 times 0, 3 times 1, and 0 times 4. They sum to 3. The answer 7 comes from adding 4 and 3 without multiplying."
    },
    {
      "q": "A vector v has length 5 and is perpendicular to w. What is v · w?",
      "options": ["0", "5", "-5", "25"],
      "answer": 0,
      "explain": "Perpendicular vectors have a cosine of zero, so the dot product is zero, whatever the length. The answer 25 would be v · v, which is only true when comparing a vector with itself."
    },
    {
      "q": "Dog is doubled to (6, 8, 2). How does its cosine similarity with cat change?",
      "options": ["It doubles", "It halves", "It becomes 2", "It does not change"],
      "answer": 3,
      "explain": "Doubling dog doubles the dot product and the length, so the ratio stays the same. The cosine stays at 0.941. The dot product itself does double, to 48."
    }
  ]
}
```
