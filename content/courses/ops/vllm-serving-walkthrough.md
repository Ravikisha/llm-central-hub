---
title: "vLLM serving walkthrough"
summary: "Simulate PagedAttention block tables and continuous batching in Python to see how vLLM cuts KV-cache waste and raises throughput."
---

Serving a large language model is usually limited by GPU memory, not raw arithmetic. Every active request stores a growing key-value (KV) cache for past tokens, and pre-allocating the maximum sequence length for each request leaves large slabs of VRAM empty. vLLM is an open-source serving engine that solves this with PagedAttention and continuous batching.

Click a block size button (4, 8, 16 or 32) in the sketch below to switch the KV block size. Compare the top section, which reserves 64 slots per request up front, against the bottom section, where paged blocks hold only what each request uses. Watch the orange unused slots shrink as the block size decreases.

```p5
// @title PagedAttention block waste explorer
// @height 340
// @caption Click a block size button (4, 8, 16, 32) to compare contiguous vs paged KV allocation.
function sketch(p, size) {
  var sizes = [4, 8, 16, 32];
  var sel = 2; // default B = 16
  var lens = [19, 34, 53];
  var names = ["R1 (19 tok)", "R2 (34 tok)", "R3 (53 tok)"];
  var maxLen = 64;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function btnRect(i) {
    var x0 = 150, w = 52, gap = 10;
    return { x: x0 + i * (w + gap), y: 14, w: w, h: 28 };
  }

  p.mousePressed = function () {
    for (var i = 0; i < sizes.length; i++) {
      var r = btnRect(i);
      if (p.mouseX >= r.x && p.mouseX <= r.x + r.w && p.mouseY >= r.y && p.mouseY <= r.y + r.h) {
        sel = i;
      }
    }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    var B = sizes[sel];
    var L = 112, R = p.width - 28, W = R - L;
    p.textSize(13);

    p.noStroke();
    p.fill(110, 118, 129);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("Block size B:", 28, 28);
    for (var i = 0; i < sizes.length; i++) {
      var r = btnRect(i);
      if (i === sel) {
        p.stroke(36, 70, 216);
        p.fill(36, 70, 216);
      } else {
        p.stroke(20, 24, 31, 30);
        p.fill(250, 250, 251);
      }
      p.rect(r.x, r.y, r.w, r.h, 5);
      p.noStroke();
      if (i === sel) { p.fill(250, 250, 251); } else { p.fill(20, 24, 31); }
      p.textAlign(p.CENTER, p.CENTER);
      p.text(String(sizes[i]), r.x + r.w / 2, r.y + r.h / 2);
    }

    var usedTot = 0, pagedTot = 0;
    for (var j = 0; j < lens.length; j++) {
      usedTot += lens[j];
      pagedTot += Math.ceil(lens[j] / B) * B;
    }
    var staticTot = lens.length * maxLen;
    var staticWastePct = ((staticTot - usedTot) / staticTot) * 100;
    var pagedWastePct = ((pagedTot - usedTot) / pagedTot) * 100;

    p.textAlign(p.LEFT, p.CENTER);
    p.fill(20, 24, 31);
    p.text("Contiguous (64 slots each): waste " + (staticTot - usedTot) + "/" + staticTot + " (" + staticWastePct.toFixed(1) + "%)", 28, 66);
    for (var k = 0; k < lens.length; k++) {
      var y = 84 + k * 28;
      var uw = (lens[k] / maxLen) * W;
      p.noStroke();
      p.fill(36, 70, 216);
      p.rect(L, y, uw, 18, 3);
      p.fill(255, 79, 31);
      p.rect(L + uw, y, W - uw, 18, 3);
      p.fill(110, 118, 129);
      p.text(names[k], 28, y + 9);
    }

    p.fill(20, 24, 31);
    p.text("PagedAttention (B = " + B + "): waste " + (pagedTot - usedTot) + "/" + pagedTot + " (" + pagedWastePct.toFixed(1) + "%)", 28, 192);
    for (var m = 0; m < lens.length; m++) {
      var yp = 210 + m * 28;
      var nb = Math.ceil(lens[m] / B);
      var alloc = nb * B;
      var uwp = (lens[m] / maxLen) * W;
      var awp = (alloc / maxLen) * W;
      p.noStroke();
      p.fill(36, 70, 216);
      p.rect(L, yp, uwp, 18, 3);
      p.fill(255, 79, 31);
      p.rect(L + uwp, yp, Math.max(0, awp - uwp), 18, 3);
      p.stroke(250, 250, 251);
      p.strokeWeight(1.5);
      for (var b = 1; b <= nb; b++) {
        var bx = L + ((b * B) / maxLen) * W;
        p.line(bx, yp, bx, yp + 18);
      }
      p.noStroke();
      p.fill(110, 118, 129);
      p.text(names[m], 28, yp + 9);
    }

    var saved = (1 - pagedTot / staticTot) * 100;
    p.fill(14, 140, 122);
    p.text("Memory saved vs contiguous: " + saved.toFixed(1) + "%  (" + pagedTot + " vs " + staticTot + " slots)", 28, 312);
    p.fill(36, 70, 216);
    p.rect(p.width - 210, 304, 12, 12, 2);
    p.fill(110, 118, 129);
    p.text("Used", p.width - 193, 310);
    p.fill(255, 79, 31);
    p.rect(p.width - 138, 304, 12, 12, 2);
    p.fill(110, 118, 129);
    p.text("Wasted", p.width - 121, 310);
  };
}
```

## Two ideas behind vLLM

**PagedAttention.** Introduced by Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (2023), this method borrows virtual memory paging from operating systems. Instead of storing each request's KV cache in one contiguous chunk sized for the maximum output length, vLLM splits the KV cache into fixed-size **blocks** of $B$ tokens. A per-request **block table** maps logical token positions to non-adjacent physical blocks on the GPU. Only the final block of a sequence can stay partly empty.

**Continuous batching.** Under static batching, a batch waits until its longest sequence finishes before starting new work, so completed slots sit idle emitting padding. Continuous (iteration-level) batching checks finished requests after every decode step and immediately admits waiting requests into freed slots.

## The formulas

For request $i$ with total token length $L_i$ and block size $B$, the number of allocated blocks $b_i$ and wasted slots $w_i$ are:

$$b_i = \left\lceil \frac{L_i}{B} \right\rceil, \qquad w_i = b_i \cdot B - L_i$$

Here $\lceil \cdot \rceil$ rounds up to the next integer, $b_i$ is the number of blocks allocated for request $i$, and $w_i$ is the unused space in its final block. Notice that $w_i$ is always less than $B$.

Across $N$ active requests, the overall internal waste fraction is:

$$\text{Waste} = \frac{\sum_{i=1}^{N} w_i}{\sum_{i=1}^{N} b_i \cdot B}$$

Here the numerator sums unused slots in every final block and the denominator sums all allocated KV slots.

## The worked example

Take three illustrative requests with lengths $L = [19, 34, 53]$ tokens (`106` tokens total), a maximum sequence limit of `64`, and block size `B = 16`. To express slots in kilobytes, assume an illustrative small model with 2 layers, 4 KV heads, head dimension 64, and 2 bytes per fp16 element: $2 \times 2 \times 4 \times 64 \times 2 = 2048$ bytes (`2.0 KiB`) per token.

With contiguous reservation, all three requests reserve `64` slots each, totaling `192` slots (`384.0 KiB`). Only `106` are used, so `86` slots (`44.8%`) are wasted.

With PagedAttention at `B = 16`:

| Request | Tokens | Blocks ($b_i$) | Block table | Allocated slots | Wasted slots ($w_i$) |
|---|---|---|---|---|---|
| `R1` | 19 | 2 | `[0, 1]` | 32 | 13 |
| `R2` | 34 | 3 | `[2, 3, 4]` | 48 | 14 |
| `R3` | 53 | 4 | `[5, 6, 7, 8]` | 64 | 11 |

Paged allocation uses `144` slots (`288.0 KiB`), wasting `38` slots (`26.4%`) and saving `25.0%` memory compared with contiguous reservation. Shrinking `B` reduces waste further (`11.7%` at `B = 8`, `5.4%` at `B = 4`), though real engines keep blocks moderately sized to maintain efficient GPU kernel reads and smaller block tables.

Now compare batching for four illustrative requests with decode lengths `[2, 5, 3, 2]` and maximum batch size `2`. Static batching runs `[2, 5]` (`5` steps) then `[3, 2]` (`3` steps) for `8` total steps. Continuous batching finishes the first request at step 2, immediately admits the third request at step 3 so both remaining requests finish at step 5, and completes the final request at step 7 (`1.14x` speedup, `+14.3%` throughput). In real workloads with mixed short chat turns and long code generations, freeing finished slots right away yields larger gains because no slot sits idle emitting padding tokens.

## Code

This standard-library script reproduces the KV-cache bytes per token, contiguous versus paged allocation, block-size sweep, and batching step counts.

```python
import math

requests = [
    {"id": "R1", "tokens": 19},
    {"id": "R2", "tokens": 34},
    {"id": "R3", "tokens": 53},
]
max_seq_len = 64
block_size = 16

# Illustrative small model geometry: 2 layers, 4 KV heads, head_dim 64, fp16 (2 bytes)
n_layers, n_kv_heads, head_dim, bytes_per_elem = 2, 4, 64, 2
bytes_per_token = 2 * n_layers * n_kv_heads * head_dim * bytes_per_elem
kib_per_token = bytes_per_token / 1024
print(f"kv_bytes_per_token: {bytes_per_token} ({kib_per_token:.1f} KiB)")

used_total = sum(r["tokens"] for r in requests)
static_slots = len(requests) * max_seq_len
static_waste = static_slots - used_total
print(f"contiguous: used={used_total}, allocated={static_slots}, wasted={static_waste} ({static_waste / static_slots * 100:.1f}%)")
print(f"contiguous_kib: {static_slots * kib_per_token:.1f}")

next_phys = 0
paged_slots = 0
paged_waste = 0
for r in requests:
    blocks = math.ceil(r["tokens"] / block_size)
    phys_ids = list(range(next_phys, next_phys + blocks))
    next_phys += blocks
    alloc = blocks * block_size
    waste = alloc - r["tokens"]
    paged_slots += alloc
    paged_waste += waste
    print(f"{r['id']}: tokens={r['tokens']}, blocks={blocks}, block_table={phys_ids}, allocated={alloc}, wasted={waste}")

print(f"paged: used={used_total}, allocated={paged_slots}, wasted={paged_waste} ({paged_waste / paged_slots * 100:.1f}%)")
print(f"paged_kib: {paged_slots * kib_per_token:.1f}, saved_vs_contiguous={(1 - paged_slots / static_slots) * 100:.1f}%")

for bs in [4, 8, 16, 32]:
    alloc = sum(math.ceil(r["tokens"] / bs) * bs for r in requests)
    waste = alloc - used_total
    print(f"sweep B={bs}: allocated={alloc}, wasted={waste} ({waste / alloc * 100:.1f}%)")

# Static batching vs continuous batching (batch size = 2)
decode_lens = [2, 5, 3, 2]
static_steps = max(decode_lens[0], decode_lens[1]) + max(decode_lens[2], decode_lens[3])

def simulate_continuous(lens, max_batch=2):
    queue, active, steps = list(lens), [], 0
    while active or queue:
        while len(active) < max_batch and queue:
            active.append(queue.pop(0))
        steps += 1
        active = [rem - 1 for rem in active if rem - 1 > 0]
    return steps

cont_steps = simulate_continuous(decode_lens, max_batch=2)
print(f"static_steps: {static_steps}, continuous_steps: {cont_steps}, speedup: {static_steps / cont_steps:.2f}x (+{(static_steps / cont_steps - 1) * 100:.1f}%)")
```

Expected output: `contiguous: allocated=192, wasted=86 (44.8%)`, `paged: allocated=144, wasted=38 (26.4%)`, `saved_vs_contiguous=25.0%`, `sweep B=4: 5.4%`, `sweep B=8: 11.7%`, `sweep B=32: 33.8%`, and `static_steps: 8, continuous_steps: 7, speedup: 1.14x (+14.3%)`.

## Where this shows up in LLMs

Production LLM endpoints serve requests with wildly varying prompt and output lengths, plus shared system prefixes. vLLM's paged KV blocks let more concurrent requests fit on the same GPU, and continuous batching keeps decode utilization high without forcing short answers to wait on long essays.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In PagedAttention, what is the maximum number of wasted KV slots inside a single request with block size B?",
      "options": ["B squared", "max_seq_len minus 1", "B minus 1", "0 slots always"],
      "answer": 2,
      "explain": "Only the final block can be partially empty, so waste is always between 0 and B - 1 tokens. Earlier blocks are completely full."
    },
    {
      "q": "In the worked example (R1=19, R2=34, R3=53, B=16), how many physical KV blocks are allocated in total?",
      "options": ["9 blocks", "7 blocks", "12 blocks", "3 blocks"],
      "answer": 0,
      "explain": "R1 needs ceil(19/16) = 2 blocks, R2 needs ceil(34/16) = 3 blocks, and R3 needs ceil(53/16) = 4 blocks, totaling 9 blocks (144 slots)."
    },
    {
      "q": "Why do real serving engines avoid setting the KV block size to B = 1 even though it gives zero internal waste?",
      "options": [
        "Continuous batching requires B >= 64",
        "fp16 tensors cannot store single tokens",
        "The model must re-read the prompt for every token",
        "Tiny blocks inflate block tables and hurt GPU memory read efficiency"
      ],
      "answer": 3,
      "explain": "Each block adds metadata overhead and fragments memory accesses. A moderate block size balances low waste against fast vectorized GPU kernels."
    },
    {
      "q": "What makes continuous batching finish decode_lens = [2, 5, 3, 2] faster than static batching at batch size 2?",
      "options": [
        "It reduces the number of tokens each request generates",
        "When the 2-step request finishes, the waiting 3-step request enters the freed slot immediately",
        "It runs all 4 requests in one batch of size 4",
        "It skips attention on the shorter request"
      ],
      "answer": 1,
      "explain": "Continuous batching schedules at the iteration level, refilling freed slots right away instead of idling until the longest request in the batch finishes."
    }
  ]
}
```
