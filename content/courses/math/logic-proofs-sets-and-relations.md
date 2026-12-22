---
title: "Logic, proofs, sets and relations"
summary: "Build discrete math foundations from propositional and predicate logic to proof methods, sets, relations, functions, equivalence classes, and partial orders."
---

Software and machine learning systems depend on precise claims: a model satisfies a constraint, a pipeline groups equivalent tokens, or a computation graph runs steps in a valid order. Informal English hides ambiguity about "or", "if", and "every". Formal logic, proof methods, sets, relations, and functions make those statements exact so you can check them without guessing.

Click cells in the 4×4 matrix below to add or remove ordered pairs $(a, b)$ in a relation $R$ on $\{1, 2, 3, 4\}$. Use the preset buttons along the top to load an equivalence relation, a partial order, or a total order, and watch the property checks update on the right.

```p5
// @title Relation matrix and property checker
// @height 340
// @caption Click cells to toggle (a, b) in R, or choose a preset along the top.
function sketch(p, size) {
  var N = 4;
  var mat = [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]];
  var presetLabels = ["Equivalence", "Partial", "Total", "Clear"];
  function setPreset(idx) {
    for (var r = 0; r < N; r++) {
      for (var c = 0; c < N; c++) {
        if (idx === 0) mat[r][c] = ((r < 2 && c < 2) || (r >= 2 && c >= 2)) ? 1 : 0;
        else if (idx === 1) mat[r][c] = ((c + 1) % (r + 1) === 0) ? 1 : 0;
        else if (idx === 2) mat[r][c] = (r <= c) ? 1 : 0;
        else mat[r][c] = 0;
      }
    }
  }
  function layout() {
    var pad = 16, btnW = (p.width - pad * 2 - 24) / 4;
    var cell = Math.max(26, Math.min(46, Math.floor((p.width * 0.48 - 44) / N), Math.floor((p.height - 118) / N)));
    return { pad: pad, btnW: btnW, btnY: 14, btnH: 28, cell: cell, gx: Math.max(38, pad + 24), gy: 84, gw: cell * N };
  }
  function checkProps() {
    var refl = true, sym = true, anti = true, trans = true, count = 0;
    for (var r = 0; r < N; r++) {
      if (!mat[r][r]) refl = false;
      for (var c = 0; c < N; c++) {
        if (mat[r][c]) count++;
        if (mat[r][c] !== mat[c][r]) sym = false;
        if (r !== c && mat[r][c] && mat[c][r]) anti = false;
        if (mat[r][c]) for (var k = 0; k < N; k++) if (mat[c][k] && !mat[r][k]) trans = false;
      }
    }
    return { refl: refl, sym: sym, anti: anti, trans: trans, count: count };
  }
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mousePressed = function () {
    var g = layout();
    if (p.mouseY >= g.btnY && p.mouseY <= g.btnY + g.btnH) {
      for (var i = 0; i < 4; i++) {
        var bx = g.pad + i * (g.btnW + 8);
        if (p.mouseX >= bx && p.mouseX <= bx + g.btnW) { setPreset(i); return; }
      }
    }
    var c = Math.floor((p.mouseX - g.gx) / g.cell);
    var r = Math.floor((p.mouseY - g.gy) / g.cell);
    if (r >= 0 && r < N && c >= 0 && c < N) mat[r][c] = 1 - mat[r][c];
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var g = layout();
    var pr = checkProps();
    p.textSize(13);
    for (var i = 0; i < 4; i++) {
      var bx = g.pad + i * (g.btnW + 8);
      p.stroke(20, 24, 31, 30); p.strokeWeight(1);
      p.fill(250, 250, 251);
      p.rect(bx, g.btnY, g.btnW, g.btnH, 4);
      p.noStroke(); p.fill(20, 24, 31);
      p.textAlign(p.CENTER, p.CENTER);
      p.text(presetLabels[i], bx + g.btnW / 2, g.btnY + g.btnH / 2);
    }
    p.noStroke(); p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.BOTTOM);
    for (var c = 0; c < N; c++) p.text(c + 1, g.gx + c * g.cell + g.cell / 2, g.gy - 6);
    p.textAlign(p.RIGHT, p.CENTER);
    for (var r = 0; r < N; r++) p.text(r + 1, g.gx - 10, g.gy + r * g.cell + g.cell / 2);
    for (r = 0; r < N; r++) {
      for (c = 0; c < N; c++) {
        var cx = g.gx + c * g.cell, cy = g.gy + r * g.cell;
        p.stroke(20, 24, 31, 30); p.strokeWeight(1);
        p.fill(mat[r][c] ? 36 : 250, mat[r][c] ? 70 : 250, mat[r][c] ? 216 : 251);
        p.rect(cx, cy, g.cell, g.cell);
        p.noStroke();
        p.fill(mat[r][c] ? 250 : 110, mat[r][c] ? 250 : 118, mat[r][c] ? 251 : 129);
        p.textAlign(p.CENTER, p.CENTER);
        p.text(mat[r][c] ? "1" : "0", cx + g.cell / 2, cy + g.cell / 2);
      }
    }
    var rx = g.gx + g.gw + Math.max(20, Math.floor(p.width * 0.06));
    var items = [
      ["Reflexive", pr.refl],
      ["Symmetric", pr.sym],
      ["Antisymmetric", pr.anti],
      ["Transitive", pr.trans]
    ];
    p.textAlign(p.LEFT, p.CENTER);
    for (i = 0; i < items.length; i++) {
      var iy = g.gy + 12 + i * 28;
      p.noStroke();
      p.fill(items[i][1] ? 14 : 255, items[i][1] ? 140 : 79, items[i][1] ? 122 : 31);
      p.circle(rx, iy, 10);
      p.fill(20, 24, 31);
      p.text(items[i][0] + ": " + (items[i][1] ? "yes" : "no"), rx + 12, iy);
    }
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    p.line(rx - 6, g.gy + 120, p.width - g.pad, g.gy + 120);
    var isEq = pr.refl && pr.sym && pr.trans;
    var isPo = pr.refl && pr.anti && pr.trans;
    p.noStroke();
    p.fill(isEq ? 36 : 110, isEq ? 70 : 118, isEq ? 216 : 129);
    p.text("Equivalence: " + (isEq ? "yes" : "no"), rx - 2, g.gy + 144);
    p.fill(isPo ? 36 : 110, isPo ? 70 : 118, isPo ? 216 : 129);
    p.text("Partial order: " + (isPo ? "yes" : "no"), rx - 2, g.gy + 170);
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("Row a, column b means (a, b) in R. Pairs: " + pr.count, g.gx - 22, p.height - 16);
  };
}
```

## Propositional logic

A **proposition** is either true ($1$) or false ($0$). From propositions $P, Q$, five connectives form compound statements:

- **Negation** $\neg P$: true when $P$ is false.
- **Conjunction** $P \land Q$: true when both hold.
- **Disjunction** $P \lor Q$: true when at least one holds (inclusive "or").
- **Implication** $P \to Q$: false only when $P$ is true and $Q$ is false ($\equiv \neg P \lor Q$).
- **Biconditional** $P \leftrightarrow Q$: true when $P, Q$ match.

Formulas are **logically equivalent** ($\equiv$) if their truth tables match on every row. A **tautology** is always true; a **contradiction** is always false. Key laws:

- **De Morgan:** $\neg(P \lor Q) \equiv \neg P \land \neg Q$ and $\neg(P \land Q) \equiv \neg P \lor \neg Q$.
- **Contrapositive:** $(P \to Q) \equiv (\neg Q \to \neg P)$. The **converse** $(Q \to P)$ is not equivalent.

## Predicate logic

**Predicate logic** adds a nonempty **domain** $U$, predicates $P(x)$ returning truth values for $x \in U$, and quantifiers:

- **Universal** $\forall x \in U, P(x)$: holds for every $x \in U$.
- **Existential** $\exists x \in U, P(x)$: holds for at least one $x \in U$.

Negation flips the quantifier and negates the predicate:

$$
\neg(\forall x \in U, P(x)) \equiv \exists x \in U, \neg P(x), \qquad \neg(\exists x \in U, P(x)) \equiv \forall x \in U, \neg P(x)
$$

Quantifier order matters: $\forall x\,\exists y\,R(x,y)$ lets $y$ depend on $x$, whereas $\exists y\,\forall x\,R(x,y)$ requires one fixed $y$ for all $x$.

## Proof methods and induction

Four core methods prove mathematical claims:

- **Direct:** assume $P$, deduce $Q$ to prove $P \to Q$.
- **Contrapositive:** assume $\neg Q$, deduce $\neg P$.
- **Contradiction:** assume $\neg P$, derive $C \land \neg C$.
- **Induction** (for $\forall n \ge n_0, P(n)$ on integers): prove the **base case** $P(n_0)$ and the **inductive step** $\forall k \ge n_0, (P(k) \to P(k+1))$. **Strong induction** assumes $P(n_0) \land \dots \land P(k)$ to prove $P(k+1)$.

Skipping the base case breaks induction and allows false claims such as $n = n + 1$.

## Sets

A **set** is an unordered collection of distinct elements. Write $x \in A$ for membership and $A \subseteq B$ for subsets. Inside a universal set $U$:

- **Union** $A \cup B = \{x : x \in A \lor x \in B\}$; **intersection** $A \cap B = \{x : x \in A \land x \in B\}$.
- **Difference** $A \setminus B = \{x : x \in A \land x \notin B\}$; **complement** $A^c = U \setminus A$.
- **Power set** $\mathcal{P}(A)$: all subsets of $A$, with $|\mathcal{P}(A)| = 2^{|A|}$ for finite $A$.
- **Cartesian product** $A \times B = \{(a,b) : a \in A, b \in B\}$, with size $|A||B|$.

Set De Morgan's laws read $(A \cup B)^c = A^c \cap B^c$ and $(A \cap B)^c = A^c \cup B^c$. Sample spaces and events in [probability axioms and joint distributions](/courses/math/probability-axioms-and-joint-distributions) use these operations directly.

## Relations

A **binary relation** from $A$ to $B$ is a subset $R \subseteq A \times B$ (write $a R b$ for $(a,b) \in R$). A relation on $A$ ($R \subseteq A \times A$) may be:

- **Reflexive:** $\forall a \in A, (a,a) \in R$.
- **Symmetric:** $(a,b) \in R \to (b,a) \in R$.
- **Antisymmetric:** $((a,b) \in R \land (b,a) \in R) \to a = b$.
- **Transitive:** $((a,b) \in R \land (b,c) \in R) \to (a,c) \in R$.

## Equivalence and order relations

An **equivalence relation** on $A$ is reflexive, symmetric, and transitive. Its **equivalence class** is $[a] = \{x \in A : (a,x) \in R\}$. **Theorem:** on any nonempty set $A$, the distinct equivalence classes form a **partition** (nonempty, pairwise disjoint, union equals $A$).

A **partial order** $\preceq$ is reflexive, antisymmetric, and transitive; $(A,\preceq)$ is a **poset**. Elements $a,b$ are **comparable** if $a \preceq b$ or $b \preceq a$. If all pairs are comparable, $\preceq$ is a **total order**. For a finite poset, dropping reflexive and transitive shortcuts gives a **Hasse diagram**, and extending $\preceq$ to a compatible total order gives a **topological sort**.

## Functions

A **function** $f: A \to B$ assigns each element of **domain** $A$ to exactly one element of **codomain** $B$. Its **image** is $\{f(a) : a \in A\}$, and the **preimage** of $S \subseteq B$ is $f^{-1}(S) = \{a \in A : f(a) \in S\}$.

- **Injective:** $f(a_1) = f(a_2) \implies a_1 = a_2$.
- **Surjective:** every $b \in B$ equals $f(a)$ for some $a \in A$.
- **Bijective:** both injective and surjective. A two-sided inverse $f^{-1}: B \to A$ exists if and only if $f$ is bijective.

For $f: A \to B$ and $g: B \to C$, **composition** is $(g \circ f)(a) = g(f(a))$. For real-valued calculus, see [functions, limits and derivatives](/courses/math/functions-limits-and-derivatives).

## The worked example

- **Logic:** Over all $4$ assignments of $(P,Q)$, $\neg(P \lor Q)$ and $\neg P \land \neg Q$ both produce $(1,0,0,0)$. The contrapositive matches $P \to Q$; the converse does not.
- **Quantifiers:** On $U = \{1,2,3,4\}$, $\forall x\,\exists y\,(x+y=5)$ is true, while $\exists y\,\forall x\,(x+y=5)$ is false (no single $y$ fits all $x$).
- **Induction:** Prove $\sum_{k=1}^n k = n(n+1)/2$ for integers $n \ge 1$. Base $n=1$: $1 = 1(2)/2$. Step: $k(k+1)/2 + (k+1) = (k+1)(k+2)/2$. At $n=6$, both sides give $21$.
- **Sets:** For $A=\{1,2,3\}$, $B=\{2,3,4\}$ in $U_s=\{1,2,3,4\}$: $A \cup B=\{1,2,3,4\}$, $A \cap B=\{2,3\}$, $A \setminus B=\{1\}$, $|\mathcal{P}(A)|=8$, $|A \times B|=9$, and $(A \cup B)^c = A^c \cap B^c = \emptyset$.
- **Relations:** On $\{0,1,2,3,4,5\}$, $a \equiv b \pmod 3$ is an equivalence relation with classes $\{0,3\},\{1,4\},\{2,5\}$. On $\{1,2,3,4,6\}$, divisibility $a \mid b$ has $12$ pairs and is a partial order, not total ($2$ and $3$ are incomparable).
- **Functions:** On $D=\{0,1,2,3\}$, $f(x)=(x+1)\bmod 4$ is bijective with inverse $f^{-1}(y)=(y-1)\bmod 4$. Meanwhile $h(x)=x\bmod 2$ has image $\{0,1\}$ and preimage $h^{-1}(\{0\})=\{0,2\}$, so it is neither injective nor surjective.

## Try it in Python

```python
from itertools import product

# 1. Propositional logic
print("De Morgan truth table (P, Q, lhs, rhs):")
all_eq = True
for P, Q in product([False, True], repeat=2):
    lhs = not (P or Q)
    rhs = (not P) and (not Q)
    all_eq = all_eq and (lhs == rhs)
    print(f"  P={int(P)} Q={int(Q)}  lhs={int(lhs)}  rhs={int(rhs)}")
print("De Morgan holds for all rows:", all_eq)

imp_eq_contra = all((not P or Q) == (Q or not P) for P, Q in product([False, True], repeat=2))
imp_eq_conv = all((not P or Q) == (not Q or P) for P, Q in product([False, True], repeat=2))
print("Implication == contrapositive:", imp_eq_contra)
print("Implication == converse:", imp_eq_conv)

# 2. Predicate logic on U = {1, 2, 3, 4}
U = {1, 2, 3, 4}
print("forall x exists y (x+y=5):", all(any(x + y == 5 for y in U) for x in U))
print("exists y forall x (x+y=5):", any(all(x + y == 5 for x in U) for y in U))

# 3. Induction check
print("Induction check sum_{k=1}^n k:")
for n in range(1, 7):
    print(f"  n={n}: sum={sum(range(1, n + 1))}, formula={n * (n + 1) // 2}")

# 4. Sets
U_s, A, B = {1, 2, 3, 4}, {1, 2, 3}, {2, 3, 4}
print("A union B:", sorted(A | B), "A intersect B:", sorted(A & B), "A minus B:", sorted(A - B))
print("|P(A)|:", 2 ** len(A), "|A x B|:", len(list(product(A, B))))
print("Set De Morgan holds:", (U_s - (A | B)) == ((U_s - A) & (U_s - B)))

# 5. Relations
def check_props(domain, rel):
    return {
        "refl": all((a, a) in rel for a in domain),
        "sym": all((b, a) in rel for (a, b) in rel),
        "antisym": all((a == b) for (a, b) in rel if (b, a) in rel),
        "trans": all((a, c) in rel for (a, b) in rel for (b2, c) in rel if b == b2),
    }

dom_eq = [0, 1, 2, 3, 4, 5]
rel_eq = {(a, b) for a in dom_eq for b in dom_eq if (a - b) % 3 == 0}
print("mod 3 props:", check_props(dom_eq, rel_eq))
classes = sorted({tuple(sorted(b for b in dom_eq if (a, b) in rel_eq)) for a in dom_eq})
print("mod 3 classes:", [list(c) for c in classes])

dom_po = [1, 2, 3, 4, 6]
rel_po = {(a, b) for a in dom_po for b in dom_po if b % a == 0}
is_total = all(((a, b) in rel_po) or ((b, a) in rel_po) for a in dom_po for b in dom_po)
print("divisibility props:", check_props(dom_po, rel_po), "pairs:", len(rel_po), "total:", is_total)

# 6. Functions
D = [0, 1, 2, 3]
f = {x: (x + 1) % 4 for x in D}
f_inv = {y: (y - 1) % 4 for y in D}
h = {x: x % 2 for x in D}
print("f bijective:", len(set(f.values())) == len(D) and set(f.values()) == set(D))
print("f_inv(f(x)) == x:", all(f_inv[f[x]] == x for x in D))
print("h image:", sorted(set(h.values())), "h^-1({0}):", sorted(x for x in D if h[x] == 0))
```

## Where this shows up in AI and ML

Formal logic underlies constraint checkers, symbolic verifiers, and neuro-symbolic tool validators that check whether an LLM's structured output satisfies required rules. Equivalence relations show up when grouping canonical forms (Unicode normalization, deduplication, or invariant states in symmetry-aware networks). Partial orders and topological sorts govern execution order in computation graphs during forward passes and reverse-mode automatic differentiation.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which statement is always logically equivalent to the implication P -> Q?",
      "options": [
        "Its converse, Q -> P",
        "Its negation, P and not Q",
        "Its contrapositive, not Q -> not P",
        "Its inverse, not P -> not Q"
      ],
      "answer": 2,
      "explain": "An implication is false only when P is true and Q is false, which matches not Q -> not P on every truth-table row. The converse and inverse can differ from P -> Q."
    },
    {
      "q": "On U = {1, 2, 3, 4}, why is 'exists y forall x (x + y = 5)' false while 'forall x exists y (x + y = 5)' is true?",
      "options": [
        "The first requires one fixed y that satisfies x + y = 5 for every x simultaneously",
        "Universal quantifiers cannot appear after existential quantifiers",
        "The domain U contains an even number of elements",
        "Because x = 1 has no matching y in U"
      ],
      "answer": 0,
      "explain": "Swapping quantifiers changes dependence. With forall first, y can vary with x (y = 5 - x). With exists first, a single y must equal 5 - x for all four values of x, which is impossible."
    },
    {
      "q": "In the worked example, why is divisibility on {1, 2, 3, 4, 6} a partial order rather than a total order?",
      "options": [
        "It is not reflexive",
        "It is symmetric instead of antisymmetric",
        "It fails transitivity on (1, 2) and (2, 4)",
        "The elements 2 and 3 are incomparable"
      ],
      "answer": 3,
      "explain": "Divisibility is reflexive, antisymmetric, and transitive, so it is a partial order. Because neither 2 | 3 nor 3 | 2 holds, not every pair is comparable, so it is not a total order."
    },
    {
      "q": "What condition guarantees that a function f: A -> B has a two-sided inverse f^{-1}: B -> A?",
      "options": [
        "f is injective only",
        "f is bijective (both injective and surjective)",
        "f is surjective only",
        "A and B are both finite sets"
      ],
      "answer": 1,
      "explain": "Injectivity prevents two inputs from mapping to the same output, and surjectivity ensures every element in B has an input to map back to. Both are required for a unique two-sided inverse."
    }
  ]
}
```
