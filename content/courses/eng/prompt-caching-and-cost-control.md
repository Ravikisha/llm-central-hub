---
title: "Prompt caching and cost control"
summary: "Reusing KV cache states for matching prompt prefixes cuts input cost and latency, while output caps and routing handle the remaining bill."
---

Production LLM apps rarely send unique prompts from scratch. Most requests start with the same long system instructions, tool schemas, policy documents or few-shot examples, followed by a short user message. Without caching, the model reads and pays for that shared prefix on every single call.

Drag left and right across the chart below to change the cache hit rate for 100 illustrative requests. Notice how caching actually costs more than plain input when the hit rate sits below the teal break-even line, because every miss pays a write surcharge.

```p5
// @title Prompt cache cost across hit rates
// @height 340
// @caption Drag left and right to vary the hit rate for 100 illustrative requests.
function sketch(p, size) {
  var hitRate = 0.8;
  var plainCost = 0.93;
  var writeCost = 1.13;
  var readCost = 0.21;
  var yMax = 1.3;
  var breakEven = (1.25 - 1.0) / (1.25 - 0.1);
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateHit() {
    var L = 58, R = p.width - 24;
    hitRate = p.constrain((p.mouseX - L) / (R - L), 0, 1);
  }
  p.mousePressed = updateHit;
  p.mouseDragged = updateHit;
  function costAt(h) {
    return (1 - h) * writeCost + h * readCost;
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 58, R = p.width - 24, T = 36, B = p.height - 46;
    function X(h) { return L + h * (R - L); }
    function Y(c) { return B - (c / yMax) * (B - T); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 1.2; g += 0.3) {
      p.line(L, Y(g), R, Y(g));
    }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (var gy = 0; gy <= 1.2; gy += 0.3) {
      p.text(gy.toFixed(1), L - 8, Y(gy));
    }
    p.textAlign(p.CENTER, p.TOP);
    for (var hx = 0; hx <= 100; hx += 25) {
      p.text(hx + "%", X(hx / 100), B + 6);
    }
    p.text("cache hit rate (100 requests)", (L + R) / 2, B + 24);
    p.stroke(110, 118, 129);
    p.strokeWeight(1.5);
    for (var d = L; d < R; d += 12) {
      p.line(d, Y(plainCost), Math.min(d + 6, R), Y(plainCost));
    }
    p.stroke(14, 140, 122);
    p.strokeWeight(1.5);
    p.line(X(breakEven), T, X(breakEven), B);
    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    p.line(X(0), Y(writeCost), X(1), Y(readCost));
    var cur = costAt(hitRate);
    var delta = (cur / plainCost - 1) * 100;
    var label = delta <= 0
      ? Math.abs(delta).toFixed(1) + "% saved"
      : delta.toFixed(1) + "% extra";
    var px = X(hitRate), py = Y(cur);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(px, py, 10);
    p.fill(20, 24, 31);
    p.textAlign(hitRate > 0.65 ? p.RIGHT : p.LEFT, p.BOTTOM);
    var ox = hitRate > 0.65 ? -10 : 10;
    p.text(cur.toFixed(3) + " units (" + label + ")", px + ox, py - 8);
    p.fill(14, 140, 122);
    p.textAlign(p.LEFT, p.TOP);
    p.text("break-even 21.7%", X(breakEven) + 6, T + 4);
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("plain input: 0.930", R, Y(plainCost) - 5);
  };
}
```

## How prefix caching works

During prefill, a transformer reads the prompt and builds the **KV cache** (the stored attention keys and values for every layer). If a later request starts with the exact same sequence of tokens, the serving engine skips recomputing those keys and values and loads them directly from cache. That lowers both the prefill compute cost and the time to first token.

Matching is strict from token zero onward. One changed character near the start invalidates every token after it. That is why prompt layout decides your hit rate:

- Put static blocks first: system prompt, tool definitions, shared reference text and fixed examples.
- Put dynamic blocks last: current timestamp, request ID, retrieved snippets and the newest user message.

Cached prefixes expire after a time-to-live (TTL) window or get evicted under memory pressure. A busy traffic stream keeps entries warm, while sparse traffic misses often.

## The cost model

Many inference APIs bill prefix caching with four rates per million tokens: standard input $c_{\text{in}}$, cache write $c_{\text{write}}$ (often a modest surcharge above standard input), cache read $c_{\text{read}}$ (a steep discount), and output $c_{\text{out}}$. Output tokens are always generated fresh, so caching never discounts them.

For $N$ requests sharing a static prefix of $P$ tokens, with $D$ dynamic input tokens and $O$ output tokens per request, assume one write followed by $N - 1$ hits:

$$
C_{\text{cached}}(N) = \frac{P\bigl(c_{\text{write}} + (N - 1)\,c_{\text{read}}\bigr) + N\bigl(D\,c_{\text{in}} + O\,c_{\text{out}}\bigr)}{10^6}
$$

Without caching, every request pays standard input for both $P$ and $D$:

$$
C_{\text{plain}}(N) = \frac{N\bigl((P + D)\,c_{\text{in}} + O\,c_{\text{out}}\bigr)}{10^6}
$$

Here $P$, $D$ and $O$ are token counts, $N$ is the number of requests within the cache window, and the four $c$ values are prices per million tokens. Comparing the two gives two break-even rules. First, for a single shared prefix reused $N$ times, caching beats plain input whenever:

$$
N > \frac{c_{\text{write}} - c_{\text{read}}}{c_{\text{in}} - c_{\text{read}}}
$$

Second, across many requests with a steady hit rate $h$ (the fraction that read the cache, while $1 - h$ pay a write), caching breaks even at:

$$
h^* = \frac{c_{\text{write}} - c_{\text{in}}}{c_{\text{write}} - c_{\text{read}}}
$$

Here $h^*$ is the minimum hit rate needed to beat plain input.

## The worked example

All numbers below are **illustrative**. Take an assistant with $P = 8{,}000$ static prefix tokens, $D = 500$ dynamic suffix tokens and $O = 200$ output tokens. Use relative cost units per million tokens: $c_{\text{in}} = 1.00$, $c_{\text{write}} = 1.25$, $c_{\text{read}} = 0.10$ and $c_{\text{out}} = 4.00$.

One request costs:

- Plain input: $(8{,}500 \times 1.00 + 200 \times 4.00) / 10^6 = 0.0093$ units.
- Cache write (miss): $(8{,}000 \times 1.25 + 500 \times 1.00 + 200 \times 4.00) / 10^6 = 0.0113$ units.
- Cache read (hit): $(8{,}000 \times 0.10 + 500 \times 1.00 + 200 \times 4.00) / 10^6 = 0.0021$ units.

Now compare three runs of $N = 20$ requests:

| Scenario | Total cost (units) | Prefix share | Suffix share | Output share |
|---|---|---|---|---|
| Plain (no caching) | 0.186 | 86.0% | 5.4% | 8.6% |
| Cached (1 write, 19 hits) | 0.0512 | 49.2% | 19.5% | 31.3% |
| Broken prefix (20 writes) | 0.226 | 88.5% | 4.4% | 7.1% |

Working prefix caching cuts the bill from 0.186 to 0.0512 units, a **72.5% savings**. Placing a dynamic timestamp at token zero forces 20 cache writes and raises the bill to 0.226 units, a **21.5% penalty** over not caching at all.

The reuse break-even is $(1.25 - 0.10) / (1.00 - 0.10) = 1.278$, so just 2 requests already save money. Over 100 requests with a steady 80% hit rate (20 writes, 80 hits), cost drops from 0.93 to 0.394 units (a 57.6% savings). The hit-rate break-even is $(1.25 - 1.00) / (1.25 - 0.10) = 21.7\%$.

## Cost control beyond caching

Look at the cost shares once caching works: the prefix falls from 86.0% of the bill to 49.2%, while output tokens jump from 8.6% to 31.3%. Caching solves repeated reads, not long generations or oversized models. Three other levers close the rest of the gap:

- **Output caps:** set concise format rules and strict maximum token limits, because each output token costs several times an input token.
- **Model routing:** send simple classification or extraction calls to a smaller, cheaper model, and reserve large models for hard reasoning.
- **Prompt trimming:** drop unused tool schemas and prune stale conversation history so dynamic tokens $D$ stay small.

## Code

This script reproduces every cost, break-even and share from the worked example.

```python
def req_cost(prefix, suffix, output, c_prefix, c_in, c_out):
    return (prefix * c_prefix + suffix * c_in + output * c_out) / 1_000_000

P, D, O = 8000, 500, 200
c_in, c_write, c_read, c_out = 1.00, 1.25, 0.10, 4.00

plain_one = req_cost(P, D, O, c_in, c_in, c_out)
write_one = req_cost(P, D, O, c_write, c_in, c_out)
read_one = req_cost(P, D, O, c_read, c_in, c_out)
print("one plain/write/read:", round(plain_one, 5), round(write_one, 5), round(read_one, 5))

N = 20
plain_20 = N * plain_one
cached_20 = write_one + (N - 1) * read_one
broken_20 = N * write_one
print("20 plain/cached/broken:", round(plain_20, 4), round(cached_20, 4), round(broken_20, 4))
print("saved pct:", round((1 - cached_20 / plain_20) * 100, 1))
print("broken penalty pct:", round((broken_20 / plain_20 - 1) * 100, 1))

prefix_c = P * (c_write + (N - 1) * c_read) / 1_000_000
suffix_c = N * D * c_in / 1_000_000
output_c = N * O * c_out / 1_000_000
print("cached shares %:", round(prefix_c / cached_20 * 100, 1),
      round(suffix_c / cached_20 * 100, 1),
      round(output_c / cached_20 * 100, 1))

plain_prefix_c = N * P * c_in / 1_000_000
print("plain shares %:", round(plain_prefix_c / plain_20 * 100, 1),
      round(suffix_c / plain_20 * 100, 1),
      round(output_c / plain_20 * 100, 1))

broken_prefix_c = N * P * c_write / 1_000_000
print("broken shares %:", round(broken_prefix_c / broken_20 * 100, 1),
      round(suffix_c / broken_20 * 100, 1),
      round(output_c / broken_20 * 100, 1))

breakeven_n = (c_write - c_read) / (c_in - c_read)
h_star = (c_write - c_in) / (c_write - c_read)
print("breakeven N:", round(breakeven_n, 3), "h* %:", round(h_star * 100, 1))

plain_100 = 100 * plain_one
mixed_100 = 20 * write_one + 80 * read_one
print("100 plain/mixed80:", round(plain_100, 4), round(mixed_100, 4),
      "saved pct:", round((1 - mixed_100 / plain_100) * 100, 1))
```

## Where this shows up in LLMs

Long-context agents, coding assistants and multi-turn support bots all lean heavily on prefix caching because every tool call resends the same system prompt and conversation history. Self-hosted serving engines apply the same idea with prefix-aware KV block sharing across concurrent requests. Monitoring cache hit rate alongside output tokens per request catches silent regressions before they turn into surprise bills.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Which change is most likely to drop a prompt cache hit rate toward zero?",
      "options": [
        "Moving the user question to the end of the prompt",
        "Shortening the assistant's max output tokens",
        "Putting the current timestamp in the first line of the system prompt",
        "Sending 20 requests inside the same TTL window"
      ],
      "answer": 2,
      "explain": "Prefix caching matches strictly from token zero onward. A changing timestamp at the start invalidates every token after it, forcing repeated cache writes."
    },
    {
      "q": "In the worked example, why does the broken-prefix run cost 0.226 units instead of 0.186 units?",
      "options": [
        "Every request misses the cache and pays the 1.25 cache write rate on the prefix",
        "Cache reads cost more than plain input tokens",
        "Output tokens are charged twice on a miss",
        "The dynamic suffix grows when the cache is enabled"
      ],
      "answer": 0,
      "explain": "When every request misses, caching adds no read savings and charges the write surcharge (1.25 vs 1.00) on the 8,000-token prefix every time, causing a 21.5% penalty."
    },
    {
      "q": "With illustrative rates of 1.00 input, 1.25 write and 0.10 read, what happens at a 10% hit rate over 100 requests?",
      "options": [
        "Cost falls by about 57.6%",
        "Cost breaks even with plain input",
        "Cost is reduced because output tokens are cached",
        "Cost is higher than plain input because 10% is below the 21.7% break-even"
      ],
      "answer": 3,
      "explain": "The hit-rate break-even is (1.25 - 1.00) / (1.25 - 0.10) = 21.7%. At only 10% hits, write surcharges outweigh read discounts."
    },
    {
      "q": "Once prefix caching cuts the prefix bill, which cost share rises sharply in the worked example?",
      "options": [
        "Cache lookup metadata",
        "Output tokens, jumping from 8.6% to 31.3% of total cost",
        "The system prompt text file size",
        "Model weight download fees"
      ],
      "answer": 1,
      "explain": "Caching does not discount generated tokens. As the prefix drops from 0.160 to 0.0252 units, output stays at 0.016 units and becomes nearly a third of the bill."
    }
  ]
}
```
