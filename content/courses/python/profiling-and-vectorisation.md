---
title: "Profiling and vectorisation"
summary: "Measure where the time goes first, then replace the slow Python loop with a NumPy operation on the whole array at once."
---

Your code works, but it takes ten minutes to run and you do not know why. The temptation is to rewrite the parts that look slow. Experienced engineers measure first, because the slow part is often not the part they expected. Once you know where the time goes, you can often replace a Python loop with a single NumPy operation, a change called **vectorising**.

Follow the loop in the diagram. Each change is judged by a measurement, not by how the code looks.

```mermaid
flowchart LR
  A["Write working code"] --> B["Measure with timeit or cProfile"]
  B --> C["Find the slow part"]
  C --> D["Vectorise that part"]
  D --> E["Measure again"]
  E -->|"still slow"| C
```

## Measure before you optimise

Two standard tools answer the question "how long does this take?"

`timeit` runs a short piece of code many times and reports how long it took. Because a computer is busy with other work, single runs vary. Take the minimum over several repeats, since the fastest run is the one least disturbed by other work.

`cProfile` runs a whole program and reports, for each function, how many times it was called and how much time it spent there. Its two key columns are the time spent in the function itself, and the cumulative time including the functions it calls. Sort by cumulative time to find the call that dominates. Profiling a large program is the fastest way to find the one loop that matters.

Both tools cost a little time themselves, so use them to compare versions of the same task, not as a stopwatch on a single line.

## Why a Python loop is slow

Each pass through a Python loop does real work. The interpreter checks what type each value is, looks up names, creates a new object for each result, and moves on. That overhead is small for one step and large for a million steps.

A NumPy operation such as `arr * 2` hands the whole job to compiled code, which walks through the raw numbers in one pass with no per-element type checks. The arithmetic is the same, but the bookkeeping is gone. On the same data, a Python loop that doubles 100,000 numbers and sums them was roughly 70 times slower than `(arr * 2).sum()` in one test run. The exact ratio depends on your machine, your Python version and the size of the data, so treat it as a rough guide and measure your own case.

## Vectorising a distance computation

A common task in AI is comparing points. Given points $p_i = (x_i, y_i)$, the squared distance between two of them is

$$d_{ij} = (x_i - x_j)^2 + (y_i - y_j)^2$$

Here $d_{ij}$ is the squared distance between point $i$ and point $j$, and $x_i$, $y_i$ are the two coordinates of point $i$. Squared distance skips the square root, which is enough when you only need to compare distances.

A double loop computes every $d_{ij}$ in turn. Broadcasting computes all of them at once. Put the points in an array $P$ of shape $(n, 2)$. Then `P[:, None, :]` has shape $(n, 1, 2)$ and `P[None, :, :]` has shape $(1, n, 2)$. Subtracting them stretches both to $(n, n, 2)$, giving every difference $x_i - x_j$ and $y_i - y_j$. Squaring and summing over the last axis leaves an $(n, n)$ table of squared distances.

## Memory layout

A NumPy array stores its numbers in one continuous block of memory. By default, the last index changes fastest. In a $(4, 2)$ array, the two numbers in a row sit next to each other, and the next row follows after them. The processor reads memory in chunks and keeps recent chunks in a fast cache. Walking along memory in order means most reads hit the cache, and jumping around means more slow reads.

A transpose such as `A.T` does not move any numbers. It only changes how the indices map onto memory, so the result is no longer laid out row by row. Operations on a transposed view can therefore be slower than on a fresh copy. `np.ascontiguousarray(A.T)` makes that copy with the rows laid out in order again. You can check the layout with the `flags` attribute.

## The worked example

Take four points: $(0, 0)$, $(3, 4)$, $(1, 1)$ and $(6, 8)$.

Compute one entry by hand to see the formula work. Points 1 and 3 are $(3, 4)$ and $(6, 8)$. The differences are $3 - 6 = -3$ and $4 - 8 = -4$. The squared differences are $9$ and $16$, so $d_{13} = 9 + 16 = 25$.

The full $4 \times 4$ table of squared distances is:

| | point 0 | point 1 | point 2 | point 3 |
|---|---|---|---|---|
| point 0 | 0 | 25 | 2 | 100 |
| point 1 | 25 | 0 | 13 | 25 |
| point 2 | 2 | 13 | 0 | 74 |
| point 3 | 100 | 25 | 74 | 0 |

The diagonal is zero, since each point is at distance zero from itself, and the table is symmetric. The double loop and the broadcasting version must produce this same table. The code checks that they do.

For timing, use 500 random points in two dimensions. The loop does 250,000 pair computations, while the broadcast version builds one array of 500,000 differences and does the rest in compiled code. In our test runs, the loop took a fraction of a second and the broadcast version a few hundredths of a second, a ratio somewhere around 6 to 7. The ratio is smaller than in the plain sum case because broadcasting still builds a large temporary array. Expect a different number on your machine, and expect the ratio to vary from run to run, so read it as an approximate figure.

## Code

The block checks the four-point table, times both versions on 500 points, and prints the approximate ratio. It also shows the contiguity check for a transpose.

```python
import timeit
import numpy as np

P = np.array([[0.0, 0.0], [3.0, 4.0], [1.0, 1.0], [6.0, 8.0]])

def dist_loop(P):
    pts = P.tolist()                 # plain Python floats for the loop
    n = len(pts)
    D = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            dx = pts[i][0] - pts[j][0]
            dy = pts[i][1] - pts[j][1]
            D[i][j] = dx * dx + dy * dy
    return np.array(D)

def dist_broadcast(P):
    diff = P[:, None, :] - P[None, :, :]   # shape (n, n, 2)
    return (diff ** 2).sum(axis=2)

A = dist_loop(P)
B = dist_broadcast(P)
print("four-point table:")
print(A)
print("loop and broadcast match:", np.allclose(A, B))

rng = np.random.default_rng(0)
X = rng.random((500, 2))
t_loop = min(timeit.repeat(lambda: dist_loop(X), number=1, repeat=2))
t_bc = min(timeit.repeat(lambda: dist_broadcast(X), number=10, repeat=2)) / 10
print("loop seconds (approx):", round(t_loop, 3))
print("broadcast seconds (approx):", round(t_bc, 4))
print("loop / broadcast ratio (approx, machine dependent):", round(t_loop / t_bc))

T = np.arange(6.0).reshape(2, 3)
print("transpose is contiguous:", T.T.flags["C_CONTIGUOUS"])
print("copied transpose is contiguous:", np.ascontiguousarray(T.T).flags["C_CONTIGUOUS"])
```

Expected output: the four-point table from the worked example, `loop and broadcast match: True`, two timing lines whose values depend on your machine, a ratio that is roughly in the single digits to tens, then `False` for the transpose and `True` for the copy.

## Where this shows up in LLMs

Models are trained and run as large batched array operations, because a loop over tokens or examples in Python would be far too slow. Similarity search in retrieval systems compares a query embedding against a large matrix of document embeddings in one vectorised step. Profilers are how engineers find the one operation, often a data preparation step, that is starving a GPU.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why take the minimum of several timeit repeats rather than one run?",
      "options": [
        "The first run is always wrong",
        "Other work on the machine can slow a run, so the fastest run is the least disturbed",
        "timeit only reports averages above one second",
        "The minimum is the most accurate measure of the average speed"
      ],
      "answer": 1,
      "explain": "Background work adds time to some runs, so the fastest repeat is closest to the true cost of the code. The minimum is not the average, which is why the last option is wrong."
    },
    {
      "q": "In the four-point example, what does the broadcast version compute for the entry in row 1, column 3?",
      "options": [
        "100",
        "13",
        "25",
        "74"
      ],
      "answer": 2,
      "explain": "Points 1 and 3 are (3, 4) and (6, 8), with squared distance 9 + 16 = 25. The 13 is the entry for points 1 and 2, which is the tempting wrong row."
    },
    {
      "q": "A transpose such as A.T does not copy any numbers. What does that imply for speed?",
      "options": [
        "NumPy ignores the transpose when it runs",
        "The data is rounded to fewer digits",
        "The transposed view is always faster than the original",
        "Operations can be slower on the view because its memory order no longer matches its rows"
      ],
      "answer": 3,
      "explain": "The view reuses the same memory with different index mapping, so reading its rows can jump around memory. Copying with np.ascontiguousarray gives a row-ordered layout again."
    },
    {
      "q": "In a cProfile report, which figure shows that a small wrapper function is hiding expensive work in the functions it calls?",
      "options": [
        "The cumulative time, which includes the functions it calls",
        "The number of times the function was called only",
        "The line number of the function",
        "The size of the file it lives in"
      ],
      "answer": 0,
      "explain": "Cumulative time includes everything a function calls, so a small wrapper with large cumulative time is hiding a costly inner loop. The own-time figure alone would miss that, and call counts say nothing about how long each call takes."
    }
  ]
}
```
