---
title: "Continuous batching internals"
summary: "Iteration-level scheduling swaps finished requests out at every step, while chunked prefill splits long prompts to protect decode latency."
---

A single long prompt can freeze every other user on a server. While the GPU spends tens of milliseconds running prefill for one arriving request, all active decode requests sit idle and stutter. Continuous batching solves slot waste, and two internal mechanisms keep it responsive under mixed traffic: **chunked prefill** and **preemption**.

Drag across the canvas below to adjust the **token budget** per step. Watch how splitting a 600-token prompt into smaller chunks lowers the longest pause felt by active decode users, while keeping the total work the same.

```p5
// @title Chunked prefill token budget vs decode pause
// @height 340
// @caption Drag left and right to change the step token budget from 64 to 600 tokens.
function sketch(p, size) {
  var budget = 256;
  var left = 48;
  var promptLen = 600;
  var activeDecode = 2;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateBudget() {
    var f = p.constrain((p.mouseX - left) / (p.width - 2 * left), 0, 1);
    budget = Math.round(64 + f * (600 - 64));
  }
  p.mousePressed = updateBudget;
  p.mouseDragged = updateBudget;
  p.draw = function () {
    p.background(250, 250, 251);
    var barW = p.width - 2 * left;
    var chunkCap = Math.max(1, budget - activeDecode);
    var chunks = Math.ceil(promptLen / chunkCap);
    var firstTokens = Math.min(promptLen, chunkCap) + activeDecode;
    var stepMs = 8 + 0.05 * firstTokens;
    var unchunkedMs = 8 + 0.05 * promptLen;
    var maxMs = 42;

    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.text("Token budget per step: " + budget + " tokens", left, 32);
    p.fill(110, 118, 129);
    p.text("Prefill split into " + chunks + " step(s), up to " + chunkCap + " prompt tokens each", left, 54);

    p.fill(20, 24, 31);
    p.text("Unchunked prefill step (600 tokens): " + unchunkedMs.toFixed(1) + " ms", left, 108);
    p.fill(20, 24, 31, 30);
    p.rect(left, 120, barW, 24);
    p.fill(255, 79, 31);
    p.rect(left, 120, barW * unchunkedMs / maxMs, 24);

    p.fill(20, 24, 31);
    p.text("Chunked step with " + activeDecode + " decodes (" + firstTokens + " tokens): " + stepMs.toFixed(1) + " ms", left, 186);
    p.fill(20, 24, 31, 30);
    p.rect(left, 198, barW, 24);
    p.fill(36, 70, 216);
    p.rect(left, 198, barW * stepMs / maxMs, 24);

    var saved = ((unchunkedMs - stepMs) / unchunkedMs) * 100;
    p.fill(14, 140, 122);
    p.text("Longest prefill-induced pause cut by " + Math.max(0, saved).toFixed(1) + "%", left, 260);

    // Budget slider track
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(4);
    p.line(left, p.height - 36, left + barW, p.height - 36);
    var knobX = left + ((budget - 64) / (600 - 64)) * barW;
    p.noStroke();
    p.fill(36, 70, 216);
    p.circle(knobX, p.height - 36, 14);
  };
}
```

## The iteration-level loop

Static batching decides membership once per batch. **Iteration-level scheduling**, introduced by Yu et al. in *Orca: A Distributed Serving System for Transformer-Based Generative Models* (2022), decides membership before every single forward pass.

The scheduler tracks each request across four states:

- **Waiting:** arrived and queued, no KV blocks allocated yet.
- **Running:** holds KV blocks in GPU memory and joins the next forward pass.
- **Swapped:** paused and temporarily evicted to make room for other running requests.
- **Finished:** emitted an end token or reached its length limit, with all blocks returned to the free pool.

At each iteration, the scheduler does three things: retire finished requests, check whether running requests have enough free KV blocks to grow by one token, and fill the remaining token budget from the waiting queue.

## Chunked prefill and the token budget

Mixing a long prefill with ongoing decodes inside the same forward pass works because attention treats every token as one row in a flattened sequence tensor. The risk is step duration. A 600-token prefill adds heavy compute work that slows down every decode sharing that step.

**Chunked prefill** caps the total tokens processed in one iteration at a **token budget** $B$. Decode requests get priority and reserve 1 token each. Whatever budget remains is granted to waiting prefill requests, slicing a long prompt across several steps. This idea was analysed in Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve* (2024).

With a linear illustrative step-time model:

$$
T(t) = t_0 + \alpha \, t
$$

Here $T(t)$ is the step duration in milliseconds, $t$ is the total number of tokens in the step (decode plus prefill), $t_0$ is the fixed overhead of reading model weights, and $\alpha$ is the added compute time per token.

## Preemption when KV memory runs dry

Unlike static batching, continuous batching admits requests whose output length is unknown. Midway through generation, every active sequence can grow at once and exhaust the free KV block pool.

To avoid deadlock, the scheduler **preempts** one or more running requests (typically the most recently admitted one) and frees its blocks so the others can finish. Two recovery policies exist:

- **Recomputation:** discard the preempted request's KV blocks and treat it as a waiting prefill when memory opens up. This uses no host RAM and works well for short prompts.
- **Swapping:** copy the preempted blocks from GPU memory to CPU memory and copy them back later. This avoids repeating prefill compute, at the cost of PCIe transfer time.

## The worked example

Use the illustrative step model $T(t) = 8 + 0.05 \, t$ milliseconds and a token budget $B = 256$. Two decode requests (A and B) each need 4 more output tokens. One arriving request (C) needs 600 prefill tokens followed by 2 decode tokens. For simplicity, C begins decoding on the step after its prefill finishes.

- **Unchunked (prefill-first).** Step 1 processes all 600 prompt tokens of C alone, taking $8 + 0.05 \times 600 = 38.0$ ms while A and B wait. Step 2 runs A, B and C together (3 tokens, $8.15$ ms), step 3 runs 3 tokens ($8.15$ ms), and steps 4 and 5 run A and B (2 tokens, $8.10$ ms each). Total time is $70.50$ ms.
- **Chunked ($B = 256$).** Decode takes 2 slots first, leaving 254 tokens per step for C. Step 1 takes 256 tokens ($20.80$ ms, 346 prompt tokens left), step 2 takes 256 tokens ($20.80$ ms, 92 left), step 3 takes 94 tokens ($12.70$ ms), step 4 decodes A, B and C ($8.15$ ms), and step 5 finishes C ($8.05$ ms). Total time is still $70.50$ ms.

| Metric (illustrative) | Unchunked | Chunked ($B = 256$) |
|---|---|---|
| Total steps | 5 | 5 |
| Total time (ms) | 70.50 | 70.50 |
| Max inter-token gap for A and B (ms) | 46.15 | 20.80 |
| C time to first output token (ms) | 46.15 | 62.45 |

Splitting the prompt cuts the worst pause between tokens for A and B by 54.9 percent (from 46.15 ms to 20.80 ms). The price is higher time to first token for C (62.45 ms instead of 46.15 ms).

For preemption, suppose a server holds 10 KV blocks in total. Requests R1, R2 and R3 hold 4, 3 and 3 blocks respectively, leaving 0 free. If R3 needs 1 extra block to continue, the scheduler preempts R3, frees its 3 blocks, and continues R1 and R2 safely.

## Code

```python
def step_time(tokens, t0=8.0, alpha=0.05):
    return t0 + alpha * tokens

# Unchunked: C prefill runs alone first, then A, B, C decode
unchunked_steps = [
    ("C-prefill", 600, 0),
    ("A,B,C-dec", 3, 3),
    ("A,B,C-dec", 3, 3),
    ("A,B-dec", 2, 2),
    ("A,B-dec", 2, 2),
]
u_times = [step_time(tok) for _, tok, _ in unchunked_steps]
print("unchunked step times:", [round(x, 2) for x in u_times])
print("unchunked total ms:", round(sum(u_times), 2))
u_max_itl = u_times[0] + u_times[1]   # A and B stall during step 1, emit at end of step 2
u_c_ttft = u_times[0] + u_times[1]
print("unchunked A/B max ITL:", round(u_max_itl, 2), "C TTFT:", round(u_c_ttft, 2))

# Chunked prefill: token budget B = 256, decode gets priority
B = 256
rem_prefill = 600
dec_left = {"A": 4, "B": 4, "C": 0}
c_times = []
c_step = 0
c_ttft = None
while rem_prefill > 0 or any(v > 0 for v in dec_left.values()):
    c_step += 1
    active_dec = [k for k, v in dec_left.items() if v > 0]
    dec_tokens = len(active_dec)
    prefill_take = min(rem_prefill, B - dec_tokens) if rem_prefill > 0 else 0
    total_tok = dec_tokens + prefill_take
    t = step_time(total_tok)
    c_times.append(t)
    print(f"chunked step {c_step}: dec={dec_tokens}, prefill={prefill_take}, tokens={total_tok}, ms={round(t, 2)}")
    for k in active_dec:
        dec_left[k] -= 1
    if "C" in active_dec and c_ttft is None:
        c_ttft = sum(c_times)
    if rem_prefill > 0:
        rem_prefill -= prefill_take
        if rem_prefill == 0:
            dec_left["C"] = 2

print("chunked total ms:", round(sum(c_times), 2))
print("chunked A/B max ITL:", round(max(c_times[:4]), 2), "C TTFT:", round(c_ttft, 2))
print("ITL reduction %:", round((u_max_itl - max(c_times[:4])) / u_max_itl * 100, 1))

# Simple preemption check: 10 KV blocks total
total_blocks = 10
held = {"R1": 4, "R2": 3, "R3": 3}
free = total_blocks - sum(held.values())
print("free blocks before R3 grows:", free)
if free < 1:
    evicted = "R3"
    free += held.pop(evicted)
print("preempted:", evicted, "free blocks after:", free, "running:", list(held.keys()))
```

Notice that total time stays 70.50 ms in both schedules because the number of steps and total tokens are unchanged, while the maximum pause for A and B drops from 46.15 ms to 20.80 ms.

## Where this shows up in LLMs

Production inference engines implement iteration-level scheduling, chunked prefill and KV preemption as their core control loop. Tuning the token budget lets operators trade time to first token for smooth streaming across concurrent chat sessions.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is the main advantage of iteration-level scheduling over static batching?",
      "options": [
        "It eliminates the need for KV cache memory",
        "Finished requests free their slots at the very next step instead of waiting for the whole batch",
        "It guarantees every prompt has the same length",
        "It disables attention across tokens"
      ],
      "answer": 1,
      "explain": "Checking batch membership before every forward pass removes the idle tail left by short requests. KV memory is still required, and requests still vary in length."
    },
    {
      "q": "In the worked example, why did chunked prefill cut A and B's max inter-token gap from 46.15 ms to 20.80 ms?",
      "options": [
        "It skipped half of C's prompt tokens",
        "It capped each step at 256 tokens so A and B kept emitting during C's prefill",
        "It reduced the model's weight size",
        "It doubled the number of GPUs"
      ],
      "answer": 1,
      "explain": "All 600 prompt tokens are still processed, but splitting them across steps lets active decode requests emit a token every step within a bounded duration."
    },
    {
      "q": "What trade-off does chunked prefill introduce for the arriving request C in the worked example?",
      "options": [
        "Lower accuracy on the answer",
        "Higher time to first token (62.45 ms instead of 46.15 ms)",
        "Higher total compute time across all five steps",
        "Zero memory usage for the prompt"
      ],
      "answer": 1,
      "explain": "Because C's prefill is stretched across three steps instead of finishing in step 1, C emits its first decode token later. Total time across all steps stays 70.50 ms."
    },
    {
      "q": "When KV blocks run out during continuous batching, how does recomputation preemption differ from swapping?",
      "options": [
        "Recomputation drops the evicted KV blocks and re-runs prefill later, saving host RAM",
        "Recomputation doubles the KV block size automatically",
        "Swapping deletes the request permanently",
        "Swapping requires no PCIe bandwidth"
      ],
      "answer": 0,
      "explain": "Recomputation frees GPU blocks immediately without copying to CPU memory, paying extra compute later. Swapping moves blocks over PCIe to CPU RAM to avoid re-prefilling."
    }
  ]
}
```
