---
title: "Prefill and decode"
summary: "A request has two phases: prompt processing is compute-bound, while token generation is memory-bound. Knowing which dominates explains latency."
---

A chat request feels like one job, but the GPU does two different jobs. First it reads your whole prompt. Then it writes the answer one token at a time. The two jobs stress the hardware in opposite ways, and that split explains why the first word can take a moment to arrive while the rest of the reply streams quickly.

Drag the orange handle to change the prompt length. The top bar is the time to do the arithmetic of prefill. The bottom bar is the time to read the model's weights once, which is the floor for every decoded token.

```p5
// @title Prefill cost against prompt length
// @height 340
// @caption Drag the orange handle. Prefill time grows with the prompt. The weight-read floor does not.
function sketch(p, size) {
  var maxTokens = 4000;
  var tokens = 1000;
  var peak = 300;          // illustrative peak, TFLOP/s
  var params = 7;          // billions
  var bwGBs = 1000;        // illustrative bandwidth, GB/s
  var left = 40;
  var barW;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function setFromX() {
    var f = p.constrain((p.mouseX - left) / (p.width - 2 * left), 0, 1);
    tokens = Math.max(10, Math.round(f * maxTokens / 10) * 10);
  }
  p.mousePressed = setFromX;
  p.mouseDragged = setFromX;
  p.draw = function () {
    p.background(250, 250, 251);
    barW = p.width - 2 * left;
    var prefillMs = 2 * params * tokens / (peak * 1000) * 1000;   // ms
    var readMs = params * 2 / bwGBs * 1000;                       // ms, 14 GB at 1000 GB/s
    var scale = 200;                                              // ms across the full bar
    var barH = 26;
    var gap = Math.min(90, Math.max(56, p.height * 0.27));
    var y1 = Math.round(p.height / 2 - (gap + barH) / 2);
    var y2 = y1 + gap;
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.text("Prompt length: " + tokens + " tokens", left, 30);
    p.fill(20, 24, 31, 30);
    p.rect(left, y1, barW, barH);
    p.fill(255, 79, 31);
    p.rect(left, y1, barW * p.constrain(prefillMs / scale, 0, 1), barH);
    p.fill(20, 24, 31);
    p.text("Prefill arithmetic: " + prefillMs.toFixed(1) + " ms", left, y1 - 6);
    p.fill(20, 24, 31, 30);
    p.rect(left, y2, barW, barH);
    p.fill(36, 70, 216);
    p.rect(left, y2, barW * p.constrain(readMs / scale, 0, 1), barH);
    p.fill(20, 24, 31);
    p.text("Reading all weights once (one decode step): " + readMs.toFixed(1) + " ms", left, y2 - 6);
    p.fill(110, 118, 129);
    p.text("Bars share one scale, 0 to 200 ms. Prefill becomes compute-bound at about 300 tokens.", left, p.height - 40);
  };
}
```

## Two phases, one model

**Prefill** processes every prompt token in a single parallel pass. The tokens are known in advance, so the GPU can multiply a large block of token vectors by each weight matrix at once. Each weight is loaded once and used for many tokens. The work is dominated by arithmetic, so prefill is **compute-bound**: the speed limit is how fast the chip can multiply numbers.

**Decode** produces the answer. The model predicts one token, appends it, and runs again. Each step needs only one new token, so each weight matrix is multiplied by a single vector. The arithmetic is small, but every weight still has to be read from memory. Decode is **memory-bound**: the speed limit is how fast the chip can fetch weights.

These two phases are the reason inference has two latency numbers. **Time to first token** (TTFT) is mostly prefill, plus the cost of queueing. **Time per output token** (TPOT) is the average time for each decode step after that. A long prompt makes TTFT large. It does not make the rest of the reply much slower.

## Why decode reads everything

A decode step must compute the next token from every layer. In each layer, the model multiplies the current vector by the attention and feed-forward weight matrices. Those matrices are stored in memory, and they do not fit in the processor's small on-chip caches. So each step streams the full set of weights from high-bandwidth memory into the compute units.

The same weights are read again for the next token and again for the one after that. This is what makes decode expensive per token. One step of a 7-billion-parameter model moves gigabytes of data to produce a handful of multiply-adds per weight.

## The worked example

Take a hypothetical 7-billion-parameter model stored in fp16, which uses 2 bytes per number.

- Weight bytes: $7 \times 10^9 \times 2 = 14 \times 10^9$, which is 14 GB.
- Illustrative memory bandwidth: 1,000 GB/s. This is an illustrative number, not a measured one.
- Lower bound on time per decoded token: $14 \text{ GB} / 1{,}000 \text{ GB/s} = 14$ ms.
- Upper bound on speed at batch size 1: $1{,}000 / 14 \approx 71.4$ tokens per second.

The real time per token is longer, because the cache and other work also need memory traffic. The bound says that no implementation can beat 14 ms per token with these weights and this bandwidth.

Now the prefill side. Multiplying a weight matrix by a block of tokens costs about 2 floating-point operations per weight per token. For a prompt of $L$ tokens the total is about $2 \times P \times L$, where $P$ is the number of parameters. Take an illustrative peak of 300 TFLOP/s:

| Prompt length | Arithmetic (ms) | Weight reads (ms) | Limit |
|---|---|---|---|
| 100 tokens | 4.7 | 14.0 | memory |
| 1,000 tokens | 46.7 | 14.0 | compute |
| 4,000 tokens | 186.7 | 14.0 | compute |

The crossover falls near 300 tokens. Below it, the weights are read faster than the arithmetic can use them. Above it, arithmetic is the slower part.

## Code

```python
params = 7e9              # parameters
bytes_per = 2             # fp16
bw = 1000e9               # illustrative bandwidth, bytes per second
peak = 300e12             # illustrative peak, FLOP per second

weights = params * bytes_per
print("weight GB:", weights / 1e9)
print("decode lower bound ms per token:", round(weights / bw * 1000, 1))
print("tokens per second upper bound:", round(bw / weights, 1))

for L in [100, 1000, 4000]:
    t_compute = 2 * params * L / peak * 1000
    t_read = weights / bw * 1000
    limit = "compute" if t_compute > t_read else "memory"
    print(f"prompt {L}: arithmetic {t_compute:.1f} ms, reads {t_read:.1f} ms, limit {limit}")

print("crossover tokens:", peak / bw)   # arithmetic equals weight reads when L = peak / bw
```

Expected output: 14.0 GB, 14.0 ms, and 71.4 tokens per second. The table rows are 4.7, 46.7 and 186.7 ms of arithmetic against 14.0 ms of reads, and the limit switches between 100 and 1,000 tokens. The crossover prints 300.0.

## Where this shows up in LLMs

Serving systems treat the two phases separately. Long prompts are often processed in chunks so they do not stall decode for other users, and some deployments run prefill and decode on different machines. When someone says a provider is "slow to start", they usually mean a large prefill. When they say the stream is "slow", they usually mean decode is memory-bound at small batch sizes.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why is prefill usually compute-bound while decode is memory-bound?",
      "options": [
        "Prefill multiplies each weight by many tokens at once, while decode multiplies each weight by one token",
        "Prefill runs on the CPU",
        "Decode never reads weights",
        "Prefill uses a smaller model"
      ],
      "answer": 0,
      "explain": "Reuse of each loaded weight across many tokens raises arithmetic per byte in prefill. Decode reuses each weight for only one token, so memory traffic dominates."
    },
    {
      "q": "A 7B model in fp16 needs 14 GB of weight reads per decoded token. With 1,000 GB/s of bandwidth, what is the lower bound on time per token?",
      "options": [
        "1.4 ms",
        "140 ms",
        "14 ms",
        "14 seconds"
      ],
      "answer": 2,
      "explain": "14 GB divided by 1,000 GB/s is 0.014 s, which is 14 ms. The 1.4 ms answer forgets a factor of ten in the byte count."
    },
    {
      "q": "Using the illustrative 300 TFLOP/s peak, at roughly what prompt length does prefill become compute-bound for this model?",
      "options": [
        "about 30 tokens",
        "about 300 tokens",
        "about 3,000 tokens",
        "about 30,000 tokens"
      ],
      "answer": 1,
      "explain": "Arithmetic time equals weight-read time when 2 x 7e9 x L / 300e12 equals 14 ms, which gives L near 300. The 3,000 answer is a tenfold error that appears if the read time is taken as 140 ms."
    },
    {
      "q": "A user says the first word takes two seconds but the rest of the reply streams quickly. Which phase is most likely responsible for the delay?",
      "options": [
        "Decode, because it runs one token at a time",
        "The tokenizer, because it runs after the reply",
        "Neither, the delay must come from the network",
        "Prefill, because the long prompt must be processed before the first token"
      ],
      "answer": 3,
      "explain": "Time to first token is mostly prefill and queueing. Decode sets the pace after the first token, so a slow start with a fast stream points to prefill."
    }
  ]
}
```
