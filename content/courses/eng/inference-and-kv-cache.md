---
title: "Inference and the KV cache"
summary: "Caching past attention keys and values speeds up token-by-token generation while setting the GPU memory budget."
---

When a chat model replies, the text appears a few tokens at a time. Each new token depends on everything before it. Inference is the cost of producing those tokens. The KV cache is the main reason that cost is manageable, and it is also the main thing that fills GPU memory during a conversation.

Drag across the picture below. It shows the cache growing as the context gets longer.

```p5
// @title KV cache growth per token
// @height 340
// @caption Drag across the canvas to set the context length. Each token adds the same slice of memory to the cache.
function sketch(p, size) {
  var maxTokens = 8192;
  var tokens = 1024;
  var perToken = 131072;   // bytes: 2 x 32 layers x 8 KV heads x 128 dim x 2 bytes
  var MiB = 1048576;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function setFromX() {
    tokens = Math.round(p.constrain(p.mouseX / p.width, 0, 1) * maxTokens);
  }
  p.mousePressed = setFromX;
  p.mouseDragged = setFromX;
  p.draw = function () {
    p.background(250, 250, 251);
    var left = 40;
    var barW = p.width - 80;
    var barH = 26;
    var gap = Math.min(90, Math.max(56, p.height * 0.27));
    var y1 = Math.round(p.height / 2 - (gap + barH) / 2);
    var y2 = y1 + gap;
    var oneMiB = tokens * perToken / MiB;
    var batchMiB = oneMiB * 8;
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.text("Context length: " + tokens + " tokens", left, 30);
    p.text("One sequence: " + oneMiB.toFixed(0) + " MiB (scale 1024 MiB)", left, y1 - 12);
    p.fill(20, 24, 31, 30);
    p.rect(left, y1, barW, barH);
    p.fill(36, 70, 216);
    p.rect(left, y1, barW * oneMiB / 1024, barH);
    p.fill(20, 24, 31);
    p.text("Batch of 8 sequences: " + batchMiB.toFixed(0) + " MiB (scale 8192 MiB)", left, y2 - 12);
    p.fill(20, 24, 31, 30);
    p.rect(left, y2, barW, barH);
    p.fill(255, 79, 31);
    p.rect(left, y2, barW * batchMiB / 8192, barH);
    p.fill(110, 118, 129);
    p.text("Each token adds 128 KiB to every sequence in the batch.", left, p.height - 40);
  };
}
```

## Decoding is a loop

A language model predicts one next token, appends it to the text, and repeats. This is called **autoregressive decoding**. Each step needs the context so far, so a long answer means many steps, and each step is a full pass through the network.

Inside attention, each token produces three vectors in every layer: a query, a key and a value. To predict the next token, the model compares the newest query against the keys of all earlier tokens, then mixes their values. The keys and values of old tokens never change, so recomputing them every step is wasted work.

## The cache

The **KV cache** stores the keys and values of every earlier token, for every layer. A new step computes only the new token's key and value, appends them to the cache, and attends over the stored ones. Without the cache, generating $T$ tokens needs $T(T+1)/2$ key and value computations in total. With it, the total is $T$. For 1,000 tokens that is 500,500 against 1,000.

The price is memory. The cache grows by a fixed amount for each token, and that amount is set by the model's shape:

$$\text{bytes per token} = 2 \times L \times H_{kv} \times d \times b$$

Here $2$ counts keys and values, $L$ is the number of layers, $H_{kv}$ is the number of key and value heads, $d$ is the size of each head, and $b$ is the number of bytes per number. Models that share key and value heads across several query heads, a design called grouped-query attention, have a smaller $H_{kv}$ and therefore a smaller cache.

## Prefill and decode

Serving a request has two phases. **Prefill** reads the whole prompt in one parallel pass and fills the cache. It does a lot of arithmetic at once, so it is limited mainly by compute. **Decode** then produces one token per step. Each step reads every weight and the whole cache from memory to do very little arithmetic, so decoding is usually limited by memory bandwidth. This is why a long prompt delays the first token, while the speed of the rest of the reply depends on how fast memory can be read.

## The worked example

Take a model with 32 layers, 8 key and value heads, a head size of 128, and 16-bit numbers, so $b = 2$ bytes.

- Per token: $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$ bytes, which is 128 KiB.
- One sequence of 4,096 tokens: $4{,}096 \times 131{,}072 = 536{,}870{,}912$ bytes, which is 512 MiB.
- A batch of 8 such sequences: $8 \times 512$ MiB $= 4{,}096$ MiB, which is 4 GiB.

The weights of a 7-billion-parameter model at 16 bits take $7 \times 10^9 \times 2 = 14$ GB, about 13 GiB. The cache for that batch of eight is therefore about 30 percent of the weight memory, and it keeps growing while the conversation runs.

Decoding speed has a simple bound. At batch size 1, each token step must read the weights once, which is 14 GB. On an illustrative accelerator with 1,000 GB/s of memory bandwidth, that takes 14 ms, so the speed is at most about 71 tokens per second, before cache reads are counted. Real systems do more work per step, so they come in below that bound.

## Code

This block reproduces the arithmetic and the decoding count.

```python
L, H_KV, D, BYTES = 32, 8, 128, 2   # layers, KV heads, head size, fp16 bytes

per_token = 2 * L * H_KV * D * BYTES
print("bytes per token:", per_token)
print("KiB per token:", per_token / 1024)

for ctx in [1024, 4096, 8192]:
    one = ctx * per_token / 2**20
    print(f"context {ctx}: one sequence {one:.0f} MiB, batch of 8 {8 * one / 1024:.2f} GiB")

weights_bytes = 7e9 * 2
print("weights GB:", weights_bytes / 1e9)
print("tokens per second upper bound at batch 1 (1000 GB/s):", round(1000e9 / weights_bytes, 1))

T = 1000
print("key and value computations without cache:", T * (T + 1) // 2)
print("key and value computations with cache:", T)
```

Expected output: 131072 bytes per token, 128.0 KiB, then 128, 512 and 1024 MiB for one sequence at the three lengths, with batch totals of 1.00, 4.00 and 8.00 GiB. The weights line is 14.0 GB, the bound is 71.4 tokens per second, and the counts are 500500 and 1000.

## Where this shows up in LLMs

Serving systems are designed around this cache. They decide how many sequences share a GPU by counting cache memory, they reuse cache for repeated prompt prefixes, and they choose model shapes with fewer key and value heads so the cache stays small. When a provider limits context length or batch size, the cache is usually the reason.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does the KV cache speed up generation?",
      "options": [
        "It makes the model smaller",
        "It stores the keys and values of earlier tokens, so they are not recomputed at every step",
        "It skips attention entirely",
        "It trains the model during the answer"
      ],
      "answer": 1,
      "explain": "Earlier keys and values never change, so storing them removes repeated work. The cache does not change the model's size or training."
    },
    {
      "q": "A model has 24 layers, 4 key and value heads, a head size of 128 and 16-bit numbers. How many bytes does each token add to the cache?",
      "options": [
        "24,576",
        "49,152",
        "98,304",
        "131,072"
      ],
      "answer": 2,
      "explain": "2 x 24 x 4 x 128 x 2 = 98,304 bytes. The tempting 131,072 is the earlier example with 32 layers and 8 heads."
    },
    {
      "q": "Why is decoding usually limited by memory bandwidth rather than arithmetic?",
      "options": [
        "Each step reads all the weights and the cache to do only a small amount of arithmetic",
        "Decoding uses no arithmetic at all",
        "The prompt is read again on every step",
        "The output must be sorted"
      ],
      "answer": 0,
      "explain": "A decode step moves a lot of data for little computation, so the time goes to reading memory."
    },
    {
      "q": "Using the 32-layer example, one sequence of 4,096 tokens takes 512 MiB. What does a batch of 8 of those sequences take?",
      "options": [
        "512 MiB, because the batch shares one cache",
        "1 GiB",
        "4 GiB",
        "8 GiB"
      ],
      "answer": 2,
      "explain": "Each sequence keeps its own cache, so 8 times 512 MiB is 4,096 MiB, which is 4 GiB."
    }
  ]
}
```
