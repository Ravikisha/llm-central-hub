---
title: "Iterators, generators and context managers"
summary: "Iterators hand out items one at a time, generators make them on demand, and context managers set up and clean up around a block."
---

Real datasets are often too large to hold in memory at once. A web crawl, a log file or a model's stream of output can be bigger than your computer's RAM, so code that first builds a full list of everything can fail. The fix is to handle one piece at a time. Python gives you three tools for this: iterators, generators and context managers.

## What an iterator is

An **iterator** is an object that produces values one at a time. Lists, strings and files are all iterable, which means you can ask them for an iterator. A `for` loop does this work for you. It calls `iter(obj)`, which runs the object's `__iter__` method and gets an iterator back. On each pass, it calls `next()` on that iterator, which runs the iterator's `__next__` method. When `__next__` has no value left, it raises `StopIteration`, and the loop ends.

Follow the arrows in the diagram. The loop asks for a value, runs its body with that value, and asks again until the iterator says it is finished.

```mermaid
flowchart TB
  A["for x in data"] --> B["iter(data) calls __iter__"]
  B --> C["iterator object"]
  C --> D["next() calls __next__"]
  D -->|"returns a value"| E["loop body runs with x"]
  E --> D
  D -->|"raises StopIteration"| F["loop ends"]
```

Nothing in this cycle needs the whole sequence to exist. An iterator only has to know how to produce the next value. You can write your own. The `Countdown` class in the code block has a `__iter__` method that returns itself and a `__next__` method that returns the next number down until it reaches zero.

## Generators with yield

Writing a class for every iterator is tedious. A **generator** is a function that uses `yield` where a normal function would use `return`. Each time the function reaches `yield`, it hands back one value and pauses, keeping its local variables. The next call resumes it right after the `yield`. When the function ends, Python raises `StopIteration` for you.

This is why generators save memory. A list of one million numbers stores all one million before anything uses them. A generator stores only its current state and computes each value when it is asked for. Reading a file with `for line in open(path)` works the same way: you get one line at a time, so a 10 GB log does not need 10 GB of RAM. Streaming model output works like this too. A token generator can show each token as soon as it exists instead of waiting for the full reply.

A **generator expression** is the short form. `(x * x for x in range(10))` looks like a list comprehension with round brackets, but it builds nothing up front.

## Worked example: batches of 3

Training code often groups items into batches. Take the list `[1, 2, 3, 4, 5, 6, 7, 8]` and the generator `batches(items, size)` from the code block, which keeps a list called `batch` and yields it whenever it reaches `size` items. Trace it by hand with `size` set to 3:

| Step | Item read | `batch` after adding the item | Action |
|---|---|---|---|
| 1 | 1 | [1] | length is 1, keep going |
| 2 | 2 | [1, 2] | length is 2, keep going |
| 3 | 3 | [1, 2, 3] | length is 3, yield it and reset to empty |
| 4 to 6 | 4, 5, 6 | [4, 5, 6] | yield it and reset to empty |
| 7 | 7 | [7] | length is 1, keep going |
| 8 | 8 | [7, 8] | the list is spent, so the final `if batch:` yields [7, 8] |

The output is three batches: [1, 2, 3], [4, 5, 6] and [7, 8]. The last batch has two items because 8 is not a multiple of 3. The final check is what catches that leftover.

In general, a list of $n$ items split into batches of size $b$ gives

$$
\lceil n / b \rceil
$$

batches, where $n$ is the item count, $b$ is the batch size, and $\lceil \cdot \rceil$ rounds up to the next whole number. For $n = 8$ and $b = 3$, $\lceil 8 / 3 \rceil = \lceil 2.67 \rceil = 3$, which matches the trace.

Now the memory comparison. The code builds a list and a generator, each over one million integers. On the machine that ran it (Windows, Python 3.12, 64-bit), `sys.getsizeof` reports 8,000,056 bytes for the list and 192 bytes for the generator. The list figure counts only the list's array of references. The integer objects it points to take extra space that `getsizeof` does not add up, so the real gap is larger. The generator's size stays the same whatever `n` is. Your numbers will differ a little on another machine or version.

## Context managers

A **context manager** runs setup code before a block and cleanup code after it, even when the block raises an error. You use one with a `with` statement. A class becomes a context manager by defining `__enter__`, which runs at the start and whose return value is bound after `as`, and `__exit__`, which runs at the end. Opening a file is the everyday example: `with open(path) as f:` closes the file when the block ends, so a crash in the middle does not leave it open.

The `Timer` class in the code block records the clock in `__enter__` and works out the elapsed time in `__exit__`. The `contextlib.contextmanager` decorator gives the same behaviour with a generator. The code before `yield` is the setup, and the code after it is the cleanup.

## Try it

The block implements the `Countdown` iterator, the `batches` generator, a memory comparison, a `Timer` context manager and a `contextlib` version of the same idea.

```python
import sys
import time
from contextlib import contextmanager


# 1. A custom iterator: a class with __iter__ and __next__
class Countdown:
    def __init__(self, start):
        self.current = start

    def __iter__(self):
        return self

    def __next__(self):
        if self.current <= 0:
            raise StopIteration
        self.current -= 1
        return self.current + 1


print("countdown from 3:", list(Countdown(3)))

# 2. A generator that yields batches of 3 from a list of 8 items
def batches(items, size):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


data = [1, 2, 3, 4, 5, 6, 7, 8]
for b in batches(data, 3):
    print("batch:", b)

# 3. Generator expression versus list, for one million integers
n = 1_000_000
as_list = list(range(n))
as_gen = (x for x in range(n))
print("list bytes:", sys.getsizeof(as_list))
print("generator bytes:", sys.getsizeof(as_gen))
print("same total from both:", sum(as_gen) == sum(as_list))
del as_list

# 4. A context manager class that times a block
class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.elapsed = time.perf_counter() - self.start
        return False  # do not swallow exceptions


with Timer() as t:
    total = sum(range(100_000))
print("sum of 0..99999:", total)
print("block took under 1 second:", t.elapsed < 1.0)


# 5. The same idea written with contextlib
@contextmanager
def labelled(name):
    print("start:", name)
    yield
    print("end:", name)


with labelled("load data"):
    print("working inside the block")
```

The first numbers you should see are `[3, 2, 1]` for the countdown and the three batches from the trace. The byte counts depend on your machine, but the list will be tens of thousands of times larger than the generator.

## Where this shows up in LLMs

Training pipelines usually read data in batches or shards through generator-style loaders, so the whole corpus does not have to sit in memory. Streaming APIs return tokens as the model produces them, and client code consumes them in a loop, which is the same pattern as a generator. A `with` statement keeps the connection and any GPU session closed even when a request fails.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "On each pass after the setup, which method does a for loop call on the iterator?",
      "options": ["__init__", "__enter__", "__exit__", "__next__"],
      "answer": 3,
      "explain": "A for loop calls __next__ to get each value, and __next__ raises StopIteration when it is done. __init__ runs once when the object is created, and __enter__ and __exit__ belong to with statements."
    },
    {
      "q": "Using batches with size 3 on the list 1 to 8, what is the last batch yielded?",
      "options": ["[1, 2, 3]", "[7, 8]", "[6, 7, 8]", "[8]"],
      "answer": 1,
      "explain": "Batches reset to empty after each yield, so 7 and 8 form the leftover batch, and the final if check yields it. [6, 7, 8] is tempting, but the batches do not slide along the list."
    },
    {
      "q": "Why does a generator use far less memory than a list of the same values?",
      "options": ["It stores the values in compressed form", "It runs on the GPU", "It stores only its current state and computes each value when asked", "It deletes each value after printing it"],
      "answer": 2,
      "explain": "A generator keeps its local state and makes the next value on request, so the full sequence never exists in memory. Compression would still store every value, which is the wrong reason."
    },
    {
      "q": "A block inside a with statement raises an error. What happens to the context manager's __exit__ method?",
      "options": ["It still runs and performs cleanup", "It is skipped, so the file stays open", "It runs __enter__ again", "The error is silently ignored"],
      "answer": 0,
      "explain": "Python calls __exit__ even when the block raises, which is why a with statement closes files and connections safely. Returning False from __exit__ lets the error continue, so it is not silently ignored."
    }
  ]
}
```
