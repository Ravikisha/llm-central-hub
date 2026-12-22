---
title: "Combinatorics and recurrence relations"
summary: "Count discrete structures with sum and product rules, permutations, combinations, the binomial theorem, the pigeonhole principle, and linear recurrence solutions."
---

How many hyperparameter grids do you need to test? How many pairs of tokens interact in self-attention? How fast does a recursive algorithm or state transition grow after $n$ steps? Combinatorics counts discrete possibilities exactly without listing them all, and recurrence relations turn step-by-step definitions into closed-form formulas.

Click any entry in Pascal's triangle below to inspect the binomial coefficient $\binom{n}{k}$. Watch the two orange parent entries directly above it add together to produce it, and watch the bar chart along the bottom display the full row $n$ whose sum is $2^n$.

```p5
// @title Pascal's triangle and binomial rows
// @height 360
// @caption Click any number in the triangle to inspect Pascal's rule and row n's distribution.
function sketch(p, size) {
  var rows = 7;
  var selN = 5;
  var selK = 3;
  var tri = [];
  for (var n = 0; n < rows; n++) {
    tri[n] = [];
    for (var k = 0; k <= n; k++) {
      tri[n][k] = (k === 0 || k === n) ? 1 : tri[n - 1][k - 1] + tri[n - 1][k];
    }
  }
  function layout() {
    var dx = Math.max(36, Math.min(54, Math.floor((p.width - 84) / rows)));
    var dy = 34;
    var topY = 46;
    var cx = p.width / 2 + 12;
    return { dx: dx, dy: dy, topY: topY, cx: cx };
  }
  function cellPos(g, r, c) {
    return { x: g.cx + (c - r / 2) * g.dx, y: g.topY + r * g.dy };
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () {
    var g = layout();
    var bestD = g.dx * 0.52;
    for (var r = 0; r < rows; r++) {
      for (var c = 0; c <= r; c++) {
        var pos = cellPos(g, r, c);
        var d = p.dist(p.mouseX, p.mouseY, pos.x, pos.y);
        if (d < bestD) { bestD = d; selN = r; selK = c; }
      }
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var g = layout();
    p.textSize(13);
    p.noStroke(); p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    var val = tri[selN][selK];
    var topMsg = "C(" + selN + ", " + selK + ") = " + val;
    if (selN > 0 && selK > 0 && selK < selN) {
      topMsg += " = " + tri[selN - 1][selK - 1] + " + " + tri[selN - 1][selK];
    }
    p.text(topMsg, 16, 12);
    p.fill(110, 118, 129); p.textAlign(p.RIGHT, p.TOP);
    p.text("Row sum = " + Math.pow(2, selN), p.width - 16, 12);

    // Connector lines for Pascal's identity
    if (selN > 0) {
      var cur = cellPos(g, selN, selK);
      p.stroke(255, 79, 31); p.strokeWeight(2);
      if (selK > 0) {
        var pL = cellPos(g, selN - 1, selK - 1);
        p.line(pL.x, pL.y, cur.x, cur.y);
      }
      if (selK < selN) {
        var pR = cellPos(g, selN - 1, selK);
        p.line(pR.x, pR.y, cur.x, cur.y);
      }
    }
    for (var r = 0; r < rows; r++) {
      p.noStroke(); p.textAlign(p.RIGHT, p.CENTER);
      p.fill(r === selN ? 36 : 110, r === selN ? 70 : 118, r === selN ? 216 : 129);
      p.text("n=" + r, Math.max(38, g.cx - (rows / 2) * g.dx - 10), g.topY + r * g.dy);
      for (var c = 0; c <= r; c++) {
        var pos = cellPos(g, r, c);
        var isSel = (r === selN && c === selK);
        var isPar = (r === selN - 1 && (c === selK - 1 || c === selK));
        if (isSel) {
          p.fill(36, 70, 216); p.stroke(36, 70, 216);
        } else if (isPar) {
          p.fill(255, 79, 31); p.stroke(255, 79, 31);
        } else if (r === selN) {
          p.fill(250, 250, 251); p.stroke(36, 70, 216);
        } else {
          p.fill(250, 250, 251); p.stroke(20, 24, 31, 30);
        }
        p.strokeWeight(1.5);
        p.circle(pos.x, pos.y, Math.min(30, g.dx - 6));
        p.noStroke();
        p.fill((isSel || isPar) ? 250 : 20, (isSel || isPar) ? 250 : 24, (isSel || isPar) ? 251 : 31);
        p.textAlign(p.CENTER, p.CENTER);
        p.text(tri[r][c], pos.x, pos.y);
      }
    }
    // Bottom bar chart for selected row
    var bL = 36, bR = p.width - 36, bBot = p.height - 26, bH = 54;
    var rowMax = 1;
    for (c = 0; c <= selN; c++) if (tri[selN][c] > rowMax) rowMax = tri[selN][c];
    var bw = Math.min(44, Math.floor((bR - bL) / (selN + 1)) - 8);
    var totalW = (selN + 1) * (bw + 8) - 8;
    var startX = p.width / 2 - totalW / 2;
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(bL, bBot, bR, bBot);
    for (c = 0; c <= selN; c++) {
      var bh = (tri[selN][c] / rowMax) * bH;
      var bx = startX + c * (bw + 8);
      p.noStroke();
      p.fill(c === selK ? 36 : 14, c === selK ? 70 : 140, c === selK ? 216 : 122);
      p.rect(bx, bBot - bh, bw, bh);
      p.fill(110, 118, 129); p.textAlign(p.CENTER, p.TOP);
      p.text("k=" + c, bx + bw / 2, bBot + 4);
    }
  };
}
```

## Counting rules

- **Product rule:** two independent stages with $m$ and $n$ choices give $m \cdot n$ outcomes (extends to any finite number of stages).
- **Sum rule:** disjoint option sets $A, B$ ($A \cap B = \emptyset$) give $|A| + |B|$ choices.
- **Inclusion-exclusion:** for overlapping finite sets, $|A \cup B| = |A| + |B| - |A \cap B|$.
- **Complement rule:** $|A| = |U| - |A^c|$ simplifies "at least one" counts.

## Permutations

A **permutation** orders $k$ distinct items from $n$ ($0 \le k \le n$), with $n! = n(n-1)\cdots 1$ and $0! = 1$:

$$
P(n, k) = \frac{n!}{(n - k)!} = n(n - 1)\cdots(n - k + 1)
$$

Here $n$ is the pool size and $k$ is the slot count. With indistinguishable groups of sizes $n_1, \dots, n_r$ summing to $n$, divide out duplicates: $n! / (n_1! \cdots n_r!)$.

## Combinations

A **combination** picks an unordered $k$-subset from $n$ distinct items ($0 \le k \le n$). Dividing $P(n,k)$ by the $k!$ orderings gives the **binomial coefficient**:

$$
\binom{n}{k} = \frac{P(n, k)}{k!} = \frac{n!}{k!(n - k)!}
$$

Two key identities: **symmetry** $\binom{n}{k} = \binom{n}{n-k}$, and **Pascal's identity** $\binom{n}{k} = \binom{n-1}{k-1} + \binom{n-1}{k}$ for $1 \le k \le n-1$ (a $k$-subset either includes or excludes one fixed item).

## The binomial theorem

For any real or complex $a, b$ and integer $n \ge 0$:

$$
(a + b)^n = \sum_{k=0}^{n} \binom{n}{k} a^{n-k} b^k
$$

Here $k$ counts how many factors supply $b$. Setting $a=b=1$ gives row sum $2^n$; setting $a=1, b=-1$ gives alternating sum $0$ for $n \ge 1$. For probability models using these coefficients, see [common distributions](/courses/math/common-distributions).

## The pigeonhole principle

**Theorem:** placing $n$ items into $m$ boxes ($m \ge 1$) puts at least $\lceil n/m \rceil$ items in some box (so $n > m$ forces a collision of two or more). Proof: if every box held at most $\lceil n/m \rceil - 1$, the total would be at most $m(\lceil n/m \rceil - 1) < n$, a contradiction.

## Recurrence relations

A **recurrence relation** defines $\{a_n\}$ from earlier terms and **initial conditions**. A constant-coefficient **linear recurrence** of order $k$ reads:

$$
a_n = c_1 a_{n-1} + c_2 a_{n-2} + \dots + c_k a_{n-k} + g(n)
$$

Here $c_1, \dots, c_k$ are constants ($c_k \ne 0$) and $g(n)$ is a forcing term. It is **homogeneous** when $g(n) = 0$, and **non-homogeneous** otherwise.

## Solving linear recurrences

For $a_n = c_1 a_{n-1} + c_2 a_{n-2}$, substitute $a_n = r^n$ ($r \ne 0$) to get the **characteristic equation** $r^2 - c_1 r - c_2 = 0$, the discrete analogue of [differential equations from first principles](/courses/math/differential-equations-intro):

- **Distinct roots ($r_1 \ne r_2$):** $a_n = \alpha_1 r_1^n + \alpha_2 r_2^n$.
- **Repeated root ($r_1 = r_2 = r$):** $a_n = (\alpha_1 + \alpha_2 n) r^n$.

Solve $\alpha_1, \alpha_2$ from $a_0, a_1$. For a non-homogeneous recurrence, add a **particular solution** $a_n^{(p)}$ to the homogeneous solution ($a_n = a_n^{(h)} + a_n^{(p)}$) before fitting initial conditions. For constant $g(n)$ when $r = 1$ is not a characteristic root, try $a_n^{(p)} = C$.

## The worked example

- **Counting:** $3$ templates, $4$ temperatures, $2$ models give $3 \times 4 \times 2 = 24$ GPU runs; adding $6$ disjoint CPU runs gives $30$. For sets of size $4, 5$ sharing $2$ items, $|A \cup B| = 4 + 5 - 2 = 7$.
- **Permutations and combinations:** Picking $3$ tools from $6$ gives $P(6,3)=120$ ordered pipelines and $\binom{6}{3}=20$ subsets. Also $\binom{6}{2}=\binom{6}{4}=15$ and $\binom{5}{2}+\binom{5}{3}=20$. "DATA" has $4!/2!=12$ distinct strings.
- **Binomial theorem:** Row 4 is $(1,4,6,4,1)$, summing to $16=2^4$, alternating sum $0$. $(2+1)^4 = 16+32+24+8+1 = 81$.
- **Pigeonhole:** $13$ requests across $4$ workers put at least $\lceil 13/4 \rceil = 4$ on some worker.
- **Distinct roots:** $a_n = 5a_{n-1}-6a_{n-2}$ ($a_0=2, a_1=5$). Roots of $r^2-5r+6=0$ are $2, 3$. Fitting $\alpha_1+\alpha_2=2$ and $2\alpha_1+3\alpha_2=5$ yields $a_n = 2^n + 3^n$: $2,5,13,35,97,275,793$ ($n=0..6$).
- **Repeated root:** $b_n = 4b_{n-1}-4b_{n-2}$ ($b_0=1, b_1=4$). Double root $r=2$ gives $b_n=(\alpha_1+\alpha_2 n)2^n$. Initial values yield $b_n=(1+n)2^n$: $1,4,12,32,80,192$ ($n=0..5$).
- **Non-homogeneous:** $t_n = 2t_{n-1}+1$ ($t_0=0$). Constant guess $C=2C+1$ gives $C=-1$, so $t_n=A2^n-1$; $t_0=0$ gives $t_n=2^n-1$: $0,1,3,7,15,31$ ($n=0..5$).

## Try it in Python

```python
import math
from itertools import permutations, combinations, product

# 1. Counting rules
gpu = list(product(["T1", "T2", "T3"], [0.0, 0.3, 0.7, 1.0], ["M1", "M2"]))
print("product rule (GPU):", len(gpu), "sum rule (+6 CPU):", len(gpu) + 6)
A, B = {1, 2, 3, 4}, {3, 4, 5, 6, 7}
print("inclusion-exclusion:", len(A) + len(B) - len(A & B), "direct:", len(A | B))

# 2. Permutations and combinations
items = list(range(6))
print("P(6,3):", math.perm(6, 3), "enum:", len(list(permutations(items, 3))))
print("C(6,3):", math.comb(6, 3), "enum:", len(list(combinations(items, 3))))
print("C(6,2), C(6,4):", math.comb(6, 2), math.comb(6, 4))
print("Pascal C(5,2)+C(5,3):", math.comb(5, 2) + math.comb(5, 3))
print("DATA words:", math.factorial(4) // math.factorial(2), "enum:", len(set(permutations("DATA"))))

# 3. Binomial theorem
n, a, b = 4, 2, 1
coeffs = [math.comb(n, k) for k in range(n + 1)]
terms = [math.comb(n, k) * (a ** (n - k)) * (b ** k) for k in range(n + 1)]
print("row 4:", coeffs, "sum:", sum(coeffs), "alt:", sum(((-1) ** k) * c for k, c in enumerate(coeffs)))
print("(2+1)^4 terms:", terms, "sum:", sum(terms))

# 4. Pigeonhole
print("pigeonhole ceil(13/4):", math.ceil(13 / 4))

# 5. Distinct-root recurrence: a_n = 5 a_{n-1} - 6 a_{n-2}
a_seq = [2, 5]
for _ in range(2, 7):
    a_seq.append(5 * a_seq[-1] - 6 * a_seq[-2])
a_closed = [2 ** k + 3 ** k for k in range(7)]
print("distinct:", a_seq, "match:", a_seq == a_closed)

# 6. Repeated-root recurrence: b_n = 4 b_{n-1} - 4 b_{n-2}
b_seq = [1, 4]
for _ in range(2, 6):
    b_seq.append(4 * b_seq[-1] - 4 * b_seq[-2])
b_closed = [(1 + k) * (2 ** k) for k in range(6)]
print("repeated:", b_seq, "match:", b_seq == b_closed)

# 7. Non-homogeneous recurrence: t_n = 2 t_{n-1} + 1
t_seq = [0]
for _ in range(1, 6):
    t_seq.append(2 * t_seq[-1] + 1)
t_closed = [2 ** k - 1 for k in range(6)]
print("non-homog:", t_seq, "match:", t_seq == t_closed)
```

## Where this shows up in AI and ML

The product rule measures the combinatorial explosion of hyperparameter grids and prompt permutations. Combinations explain why full pairwise comparisons (such as undirected token pairs $\binom{n}{2}$) scale quadratically with sequence length $n$. The pigeonhole principle guarantees hash collisions in fixed-size embedding tables and quantization buckets whenever inputs outnumber slots. Linear recurrences govern state evolution, stability, and receptive-field growth in RNNs, dilated convolutions, and linear state-space models, where characteristic roots with magnitude above $1$ cause exploding activations.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "How many distinct 4-letter strings can be formed from the letters of 'DATA'?",
      "options": ["24", "12", "6", "4"],
      "answer": 1,
      "explain": "There are 4! = 24 permutations if all letters were distinct, but swapping the two identical A's produces the same string, so divide by 2! to get 12."
    },
    {
      "q": "In the worked example, what is the closed form of b_n = 4 b_{n-1} - 4 b_{n-2} with b_0 = 1 and b_1 = 4?",
      "options": [
        "b_n = 2^n + 3^n",
        "b_n = 2^n - 1",
        "b_n = 2^n",
        "b_n = (1 + n) 2^n"
      ],
      "answer": 3,
      "explain": "The characteristic equation (r - 2)^2 = 0 has a repeated root r = 2, so the general form is (alpha_1 + alpha_2 n) 2^n. Plugging in b_0 = 1 and b_1 = 4 fixes both constants to 1."
    },
    {
      "q": "If 13 requests are distributed across 4 workers, what is the minimum possible load on the busiest worker?",
      "options": ["4", "3", "5", "13"],
      "answer": 0,
      "explain": "By the generalized pigeonhole principle, at least one worker gets at least ceil(13 / 4) = 4 requests. Placing 3 on each worker only handles 12 requests."
    },
    {
      "q": "Which formula equals the sum of all binomial coefficients in row n of Pascal's triangle?",
      "options": [
        "n!",
        "0",
        "2^n",
        "n(n + 1) / 2"
      ],
      "answer": 2,
      "explain": "Setting a = 1 and b = 1 in the binomial theorem gives (1 + 1)^n = sum_{k=0}^n C(n, k) = 2^n. Setting a = 1, b = -1 gives 0 for n >= 1."
    }
  ]
}
```
