---
title: "Serving APIs and token streaming"
summary: "How chat APIs take requests, stream tokens as events, and limit traffic with token buckets, with a worked bucket example."
---

A chat model can take several seconds to write a long answer. If the server waits until the whole answer is finished before it replies, the user stares at a blank screen for that time. Serving a model well means two things. It sends tokens while they are being made, and it turns away requests it cannot serve yet, so one busy user cannot slow everyone else.

The diagram shows one streamed request. The client sends a single request, and the server sends back a series of small events, one for each chunk of text, until the model finishes.

```mermaid
sequenceDiagram
    participant C as Client
    participant S as API server
    participant M as Model
    C->>S: POST chat request, stream true
    S->>M: Run the prompt
    M-->>S: Token 1
    S-->>C: event with chunk 1
    M-->>S: Token 2
    S-->>C: event with chunk 2
    M-->>S: Final token, finish reason
    S-->>C: event with done marker
```

## The request and the response

A chat completion request is a JSON object. Its main fields are the model name, a list of messages, and a few settings. Each message has a role, such as system, user or assistant, and some content. The values below are illustrative and not from a real provider.

```json
{
  "model": "example-chat-model",
  "messages": [
    {"role": "system", "content": "Answer in one sentence."},
    {"role": "user", "content": "What is a token?"}
  ],
  "max_tokens": 200,
  "temperature": 0.7,
  "stream": true
}
```

The `max_tokens` field caps the length of the answer. The `temperature` field controls how random the choice of each next token is, with higher values giving more varied text. The `stream` flag asks for the answer as events instead of one final object.

Without streaming, the response is one object. It holds the generated message, a finish reason such as "stop" when the model ended on its own, and a usage block that counts prompt tokens and completion tokens. Those counts drive cost, so they are logged on every request.

## Streaming: one event per chunk

With streaming, the server uses server-sent events, a standard way for a server to push text over one open HTTP response. Each event is a short line that starts with `data:`, followed by a blank line. A chunk is usually one token or a few characters. The client reads each event as it arrives and appends its text to the screen. The last event says the stream is done.

Streaming does not make the model faster. It changes when the user sees the output. The first words appear while the rest are still being generated, so the answer feels responsive even when it is long.

## Time to first token and total time

Two timings describe a streamed answer. Time to first token, or TTFT, is the delay from sending the request to receiving the first chunk. Total time is the delay until the last chunk arrives. If the first token takes $T_{\text{first}}$ seconds, the answer has $N$ tokens, and the model produces $r$ tokens per second after the first, then

$$T_{\text{total}} = T_{\text{first}} + \frac{N - 1}{r}$$

Here $T_{\text{first}}$ is the TTFT, $N$ is the number of tokens, and $r$ is the rate after the first token. Streaming leaves $T_{\text{total}}$ unchanged. It cuts the wait the user feels, which is closer to TTFT.

## Backpressure and cancellation

Two problems appear once a stream is open. The first is backpressure. If the client reads slowly, data piles up between the model and the client. The server must either slow the model down or keep a bounded buffer. An unbounded buffer grows until the server runs out of memory.

The second is cancellation. If the user closes the tab in the middle of an answer, the server should notice the closed connection and stop the model call. Otherwise it keeps spending compute on tokens that nobody will read.

## Rate limits as token buckets

A rate limit stops one client from using more than its share. A common design is the token bucket. A bucket holds up to $C$ tokens, and it refills at $r$ tokens per second. Each accepted request takes one token. When the bucket is empty, the server rejects the request, usually with status 429. Before each check, the bucket refills by $r$ times the time since the last check, capped at $C$:

$$\text{tokens} \leftarrow \min\left(C,\ \text{tokens} + r \cdot \Delta t\right)$$

Here $C$ is the capacity, which sets the largest burst a client can send at once. The refill rate $r$ sets the long-run average. The symbol $\Delta t$ is the elapsed time in seconds.

## The worked example

Use a bucket with capacity $C = 10$ and refill $r = 2$ tokens per second. It starts full. At time 0, 14 requests arrive together. The first 10 take the 10 tokens, and the bucket is empty. The last four find no token, so they are rejected. A rejected request takes no token.

Then one request arrives each second, at times 1 to 5. At time 1, the refill adds 2 tokens, so the bucket holds 2. The request takes one, leaving 1. At time 2, the refill gives $1 + 2 = 3$, the request takes one, and 2 are left. The same pattern repeats at times 3, 4 and 5, and every request is accepted. The refill of 2 per second is faster than the demand of 1 per second, so the bucket never runs dry again.

In total, 15 of the 19 requests are accepted. If the demand were 3 requests per second, the bucket would lose a token every second. The steady state would accept 2 requests and reject 1 each second, which matches the refill rate.

The code below simulates the same sequence. It uses only the standard library.

```python
CAPACITY = 10.0   # the bucket holds at most 10 tokens
REFILL = 2.0      # tokens added per second

def simulate(events):
    """events is a list of (label, time) pairs, in order of arrival."""
    tokens = CAPACITY   # the bucket starts full
    last_t = 0.0
    results = []
    for label, t in events:
        # refill for the time since the last check, capped at capacity
        tokens = min(CAPACITY, tokens + REFILL * (t - last_t))
        last_t = t
        if tokens >= 1.0:
            tokens -= 1.0
            results.append((label, t, "accepted", round(tokens, 3)))
        else:
            results.append((label, t, "rejected", round(tokens, 3)))
    return results

events = [(f"burst {i}", 0.0) for i in range(1, 15)]
events += [(f"t={s}s", float(s)) for s in range(1, 6)]

results = simulate(events)
for label, t, status, left in results:
    print(f"{label:<9} t={t:<4} {status:<9} tokens left {left}")
accepted = sum(1 for r in results if r[2] == "accepted")
print("accepted:", accepted, "of", len(results))
```

Expected output: the first ten burst requests are accepted, leaving 0 tokens. Burst requests 11 to 14 are rejected. The requests at t=1 to t=5 are accepted, leaving 1, 2, 3, 4 and 5 tokens. The final line reads `accepted: 15 of 19`.

## Where this shows up in LLMs

Chat interfaces use streamed responses so the first words appear quickly. Model providers set limits on requests and on tokens per minute, and many implement them with buckets like this one. Cancellation matters for cost, because a long answer that nobody reads still uses accelerator time. The same ideas apply to any service that sends one long answer in pieces.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What does streaming change for the user, compared with waiting for the full answer?",
      "options": [
        "The model writes the answer faster",
        "The total number of tokens falls",
        "The user sees early tokens while later tokens are still being generated",
        "The answer becomes more accurate"
      ],
      "answer": 2,
      "explain": "Streaming changes when output appears, not how fast the model runs or how many tokens it makes. The first words show up while the rest are still being generated."
    },
    {
      "q": "A user closes the browser tab in the middle of a long answer. What should the server do?",
      "options": [
        "Stop the model call, so no tokens are generated for nobody",
        "Keep generating, since the request was already paid for",
        "Restart the model with a larger bucket capacity",
        "Send the rest of the answer as one final event"
      ],
      "answer": 0,
      "explain": "Cancellation stops wasted compute. Continuing would spend capacity on text no one will read, and the bucket size has nothing to do with a closed connection."
    },
    {
      "q": "Using the streaming formula with a first token at 0.5 seconds, a 120-token answer and a rate of 40 tokens per second after the first, what is the total time?",
      "options": [
        "3.000 s",
        "3.475 s",
        "2.975 s",
        "0.5 s"
      ],
      "answer": 1,
      "explain": "The total is 0.5 + 119 / 40 = 0.5 + 2.975 = 3.475 seconds. The 2.975 is only the time after the first token, and 0.5 is the TTFT alone."
    },
    {
      "q": "In the worked example, how many of the 19 requests are accepted?",
      "options": [
        "10",
        "14",
        "19",
        "15"
      ],
      "answer": 3,
      "explain": "The first 10 burst requests take the full bucket, and the next four are rejected. The five one-per-second requests are all accepted, so 10 plus 5 gives 15. The 19 is the number sent, not the number accepted."
    }
  ]
}
```
