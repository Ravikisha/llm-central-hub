---
title: "Batching and scheduling"
summary: "Serving requests together reuses each weight read across the batch, multiplying decode throughput until cache memory sets the limit."
---

A GPU serving one user spends most of its time waiting for memory. The weights are read, a few multiplications happen, and the chip waits again. If several users share the same step, the weights are read once and used for all of them. That is the whole idea of batching, and most of the engineering in an inference server is about keeping that shared step full.

Drag the handle to change the batch size. The bars show tokens produced per second if every step takes the same memory-bound time. Watch how far throughput rises, and what it costs each user.

```p5
// @title Batch size against throughput
// @height 340
// @caption Drag across the canvas to set the batch size from 1 to 64. Each step still reads the weights once.
function sketch(p, size) {
  var batch = 1;
  var stepMs = 14;          // illustrative: weight read time per step
  var maxBatch = 64;
  var left = 40;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function setFromX() {
    var f = p.constrain((p.mouseX - left) / (p.width - 2 * left), 0, 1);
    batch = Math.max(1, Math.round(1 + f * (maxBatch - 1)));
  }
  p.mousePressed = setFromX;
  p.mouseDragged = setFromX;
  p.draw = function () {
    p.background(250, 250, 251);
    var barW = p.width - 2 * left;
    var barH = 26;
    var gap = Math.min(90, Math.max(56, p.height * 0.27));
    var y1 = Math.round(p.height / 2 - (gap + barH) / 2);
    var y2 = y1 + gap;
    var tps = batch / (stepMs / 1000);
    var maxTps = maxBatch / (stepMs / 1000);
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.text("Batch size: " + batch + " sequences", left, 30);
    p.text("Tokens per second, all users: " + tps.toFixed(0), left, y1 - 12);
    p.fill(20, 24, 31, 30);
    p.rect(left, y1, barW, barH);
    p.fill(36, 70, 216);
    p.rect(left, y1, barW * tps / maxTps, barH);
    p.fill(20, 24, 31);
    p.text("Time per token, each user: " + stepMs + " ms (unchanged)", left, y2 - 12);
    p.fill(20, 24, 31, 30);
    p.rect(left, y2, barW, barH);
    p.fill(255, 79, 31);
    p.rect(left, y2, barW * batch / maxBatch, barH);
    p.fill(110, 118, 129);
    p.text("The step time stays flat until the arithmetic or the cache reads catch up.", left, p.height - 40);
  };
}
```

## Why batching works in decode

In the previous lesson, each decode step read every weight to produce one token. Suppose instead eight requests share the step. The weight matrix is still read once, but it is multiplied by eight token vectors instead of one. The memory traffic per step barely changes, while the number of tokens produced grows eightfold. The chip does a little more arithmetic per byte, and that arithmetic was sitting idle anyway.

This is why throughput, measured in tokens per second across all users, rises almost in proportion to batch size while decode stays memory-bound. Each individual user still waits for the same step, so their time per token does not improve. Batching trades a little per-user speed for a lot of total output.

## Static and continuous batching

**Static batching** groups requests, runs them together until every one has finished, then starts the next group. It is simple, but it wastes slots. A short answer sits idle while the longest answer in its group keeps going.

**Continuous batching** works on each step. When a request finishes, its slot is freed and a waiting request is admitted at the next step. The batch stays full, and nobody waits for a whole group to clear. Most modern serving engines work this way.

## The throughput and latency trade-off

Larger batches raise throughput, but they also make each step do more work. Once arithmetic or cache reads start to matter, the step time grows, and every user waits longer. Servers therefore pick a batch size that meets a latency target, and a queue absorbs the rest. Queueing adds to time to first token, so a busy server can feel slow even when each step is fast.

## The KV cache limits the batch

Each sequence in the batch keeps its own KV cache, as the cache lesson showed. Cache memory grows with the batch size, the context length and the model's shape. Weights take a fixed amount of memory, and the cache takes whatever is left. The number of sequences that fit is the free memory divided by the cache per sequence.

## The worked example

Two calculations, both with illustrative numbers.

First, the timeline. Four requests need 2, 6, 3 and 5 output tokens. The server has two slots. Each step, every occupied slot produces one token.

- **Static batching.** Group one is requests 1 and 2. They run until request 2 finishes at step 6, so group one takes 6 steps and request 1 sits idle from step 3. Group two is requests 3 and 4. It runs 5 steps, from step 7 to step 11, and request 3 sits idle from step 10. Total: 11 steps. Tokens produced: 16. Slot utilisation is $16 / (2 \times 11) = 72.7\%$.
- **Continuous batching.** Request 3 takes the slot freed by request 1 at step 3. Request 4 takes the slot freed by request 3 at step 6. Request 4 ends at step 10. Total: 10 steps. Tokens produced: 16. Slot utilisation is $16 / (2 \times 10) = 80\%$.

Second, the memory limit. Use the cache shape from the cache lesson: 128 KiB per token, which is $131{,}072$ bytes. An illustrative device with 80 GB of memory holds 14 GB of fp16 weights, leaving 66 GB for caches. One sequence of 4,096 tokens needs $4{,}096 \times 131{,}072 = 536{,}870{,}912$ bytes, about 512 MiB. So $66 \times 10^9 / 536{,}870{,}912 \approx 122.9$, and at most 122 such sequences fit. A 4,096-token context caps the batch near 122 before any scheduler decision is made.

## Code

```python
def static_steps(reqs, slots):
    steps, used = 0, 0
    for i in range(0, len(reqs), slots):
        batch = reqs[i:i + slots]
        steps += max(batch)
        used += sum(batch)
    return steps, used, round(used / (steps * slots) * 100, 1)

def continuous_steps(reqs, slots):
    queue = list(reqs)
    active, steps, used = [], 0, 0
    while queue or active:
        while queue and len(active) < slots:
            active.append(queue.pop(0))
        steps += 1
        used += len(active)
        active = [r - 1 for r in active if r - 1 > 0]
    return steps, used, round(used / (steps * slots) * 100, 1)

reqs = [2, 6, 3, 5]
print("static (steps, tokens, utilisation %):", static_steps(reqs, 2))
print("continuous (steps, tokens, utilisation %):", continuous_steps(reqs, 2))

# Timeline under continuous batching: which request holds each slot at each step
queue = [(k + 1, r) for k, r in enumerate(reqs)]
active, t = [], 0
while queue or active:
    while queue and len(active) < 2:
        name, r = queue.pop(0)
        active.append([name, r])
    t += 1
    print("step", t, "slots:", ["R%d" % a[0] for a in active])
    for a in active:
        a[1] -= 1
    active = [a for a in active if a[1] > 0]

# Throughput at a fixed 14 ms step (memory-bound, cache reads ignored)
for B in [1, 8, 64]:
    print("batch", B, "tokens per second:", round(B / 0.014, 1))

# Memory limit
per_token = 2 * 32 * 8 * 128 * 2          # 131072 bytes
per_seq = 4096 * per_token
free = 80e9 - 14e9
print("bytes per 4096-token sequence:", per_seq)
print("max sequences:", int(free // per_seq))
```

Expected output: static 11 steps, 16 tokens, 72.7 percent. Continuous 10 steps, 16 tokens, 80.0 percent. The timeline lines show R1 and R2 in steps 1 and 2, then R2 and R3 in steps 3 to 5, R2 and R4 in step 6, and R4 alone in steps 7 to 10. Throughput is 71.4, 571.4 and 4571.4 tokens per second. The sequence is 536870912 bytes and the maximum is 122.

## Where this shows up in LLMs

Every production serving engine combines these ideas: continuous batching at the step level, a memory manager that counts cache blocks, and an admission policy that decides which waiting request enters next. When a provider says a model is busy, the server has often reached its batch or cache limit, and new requests are queued until a slot frees up.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does batching raise total decode throughput without making each step much slower?",
      "options": [
        "The weights are read once per step and reused for every sequence in the batch",
        "Each user gets a smaller model",
        "The cache is skipped",
        "Requests are merged into one prompt"
      ],
      "answer": 0,
      "explain": "The memory traffic for weights is shared across the batch, so more tokens come out of the same read. The tempting answer about merging prompts describes prefill, not decode."
    },
    {
      "q": "Under static batching, four requests need 2, 6, 3 and 5 tokens with two slots. How many steps does the whole job take?",
      "options": [
        "6 steps",
        "10 steps",
        "11 steps",
        "16 steps"
      ],
      "answer": 2,
      "explain": "The first group runs 6 steps and the second runs 5, for 11 in total. Continuous batching finishes in 10 steps, and 16 is the number of tokens, not steps."
    },
    {
      "q": "Why does a longer context reduce the number of sequences a GPU can serve at once?",
      "options": [
        "Longer prompts need more weights",
        "The scheduler stops admitting requests after 100 tokens",
        "Longer contexts use a smaller batch size by design",
        "Each sequence's KV cache grows with its length, so fewer sequences fit in the memory left after the weights"
      ],
      "answer": 3,
      "explain": "Weights are a fixed cost. Each token adds to every sequence's cache, so a longer context means each sequence costs more memory and fewer fit."
    },
    {
      "q": "A server raises its batch size from 8 to 64 and keeps a 14 ms memory-bound step. What happens to time per token for one user?",
      "options": [
        "It falls by a factor of eight",
        "It stays about the same, while total tokens per second rises",
        "It rises by a factor of eight",
        "It becomes zero"
      ],
      "answer": 1,
      "explain": "Each user still waits one step per token. Total output rises with the batch, which is the trade-off batching makes. The factor-of-eight fall assumes the step got eight times faster, which the weight read does not allow."
    }
  ]
}
```
