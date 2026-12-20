---
title: "Networking, HTTP and TCP"
summary: "TCP turns unreliable packets into ordered byte streams with handshakes and flow control, while HTTP structures requests, responses and streamed tokens on top."
---

Every prompt sent to a hosted model crosses cables, switches and routers as small chunks of bytes called packets. Packets can arrive late, out of order or not at all. Reliable web traffic works because layered protocols cooperate: IP routes packets between addresses, TCP turns those packets into an ordered byte stream, TLS encrypts it, and HTTP frames requests and responses on top.

Read the sequence diagram from top to bottom. A brand-new connection pays one round trip for the TCP three-way handshake and another for TLS 1.3 before any HTTP request leaves the client. Once the tunnel is open, the server can stream partial chunks back as soon as each token is ready, avoiding a long silent pause.

```mermaid
sequenceDiagram
    participant C as Client
    participant S as API server
    C->>S: "TCP SYN"
    S-->>C: "TCP SYN-ACK"
    C->>S: "TCP ACK + TLS 1.3 ClientHello"
    S-->>C: "TLS 1.3 ServerHello + Finished"
    C->>S: "HTTP POST /generate (prompt)"
    S-->>C: "HTTP 200 (SSE chunk: token 1)"
    S-->>C: "SSE chunk: token 2"
    S-->>C: "SSE chunk: token N [DONE]"
```

## The idea

Before sending application bytes, TCP establishes shared state with a **three-way handshake**: the client sends `SYN`, the server replies `SYN-ACK`, and the client answers `ACK`. That confirms both sides are reachable and agrees on initial sequence numbers. Because the client can piggyback its first TLS message onto the final `ACK`, TCP setup adds one **round-trip time (RTT)** before higher-layer negotiation begins.

TLS 1.3 completes its key exchange in one additional RTT (older TLS 1.2 took two). Only then does the HTTP request travel to the server and return a response, adding a third RTT plus server processing time. Keeping connections alive with **HTTP keep-alive** and **connection pooling** skips the TCP and TLS handshakes on later requests.

TCP guarantees ordering and delivery using sequence numbers, acknowledgements and retransmissions. That reliability introduces two constraints engineers feel immediately. First, **flow control** limits how many unacknowledged bytes may be in flight to the receiver's advertised window $W$. If the window is smaller than the data that fits on the wire during one RTT, the sender sits idle waiting for acknowledgements. Second, **head-of-line blocking** stalls an ordered byte stream whenever one lost packet holds back newer packets sitting behind it.

At the HTTP layer, responses normally arrive as one message or as a stream. For slow generators, **Server-Sent Events (SSE)** or chunked transfer encoding send each piece over an open HTTP response the moment it is produced. The user sees the first bytes much sooner, even though the total generation time does not shrink.

## The formula

For a link with bandwidth $R$ (bits per second), round-trip time $\text{RTT}$ (seconds) and TCP receive window $W$ (bytes), the **bandwidth-delay product (BDP)** and maximum single-connection throughput are:

$$
\text{BDP} = R \times \text{RTT}, \qquad T_{\max} = \min\!\left(R,\; \frac{8W}{\text{RTT}}\right)
$$

Here $\text{BDP}$ is the number of bits in flight needed to keep the link full (divide by 8 for bytes), and $T_{\max}$ is the achievable throughput in bits per second. The factor of 8 converts window bytes to bits. For **time to first byte (TTFB)** with server processing time $L_{\text{proc}}$, a cold TCP + TLS 1.3 + HTTP request pays $3 \cdot \text{RTT} + L_{\text{proc}}$, while a warm pooled connection pays $1 \cdot \text{RTT} + L_{\text{proc}}$.

## The worked example

Take an illustrative regional link with $R = 100$ Mbps ($100{,}000{,}000$ bits/s) and $\text{RTT} = 50$ ms ($0.05$ s).

$$\text{BDP} = 100{,}000{,}000 \times 0.05 = 5{,}000{,}000\text{ bits} = 625{,}000\text{ bytes}$$

That is $625.0$ KB decimal (or $610.352$ KiB binary). Compare three receive windows on this same link:

| Receive window $W$ | Window (bytes) | Max throughput (Mbps) | Link utilisation |
|---|---|---|---|
| 64 KiB | 65,536 | 10.486 | 0.105 (10.5%) |
| 512 KiB | 524,288 | 83.886 | 0.839 (83.9%) |
| 1024 KiB | 1,048,576 | 100.000 | 1.000 (100.0%) |

With a classic 64 KiB window, throughput caps at $65{,}536 \times 8 / 0.05 = 10.486$ Mbps, leaving almost 90% of the link idle. Only once the window exceeds the BDP (such as 1024 KiB) does the connection saturate the 100 Mbps pipe.

Now add a request where the server takes $L_{\text{proc}} = 80$ ms to produce the first token. A cold connection pays $3 \times 50 + 80 = 230$ ms to first byte. A warm keep-alive connection pays $1 \times 50 + 80 = 130$ ms. Suppose the model then streams 200 tokens total with 10 ms between tokens. The remaining 199 tokens take $199 \times 10 = 1{,}990$ ms. With streaming, TTFB is $130$ ms and total time is $2{,}120$ ms. Without streaming (buffered until finished), the client waits the full $2{,}120$ ms before seeing a single byte.

## Code

This script reproduces the BDP, throughput caps, cold versus warm TTFB and streaming latency numbers.

```python
link_bps = 100_000_000
rtt_s = 0.050

bdp_bits = link_bps * rtt_s
bdp_bytes = bdp_bits / 8
print("bdp_bits:", int(bdp_bits), "bdp_bytes:", int(bdp_bytes))
print("bdp_kb:", round(bdp_bytes / 1000, 3), "bdp_kib:", round(bdp_bytes / 1024, 3))

for w_kib in (64, 512, 1024):
    w_bytes = w_kib * 1024
    max_bps = min(link_bps, (w_bytes * 8) / rtt_s)
    print(f"W={w_kib} KiB: max_mbps={round(max_bps / 1_000_000, 3)}, util={round(max_bps / link_bps, 3)}")

rtt_ms, server_proc_ms = 50, 80
cold_ttfb = 3 * rtt_ms + server_proc_ms
warm_ttfb = 1 * rtt_ms + server_proc_ms
gen_tail_ms = (200 - 1) * 10
print("cold_ttfb_ms:", cold_ttfb, "warm_ttfb_ms:", warm_ttfb)
print("stream_ttfb_ms:", warm_ttfb, "stream_total_ms:", warm_ttfb + gen_tail_ms)
print("buffered_ttfb_ms:", warm_ttfb + gen_tail_ms)
```

## Where this shows up in LLMs

Hosted LLM APIs stream generated tokens over Server-Sent Events so users judge responsiveness by time to first token (TTFT) rather than total completion time. Inside an AI backend, keeping pooled HTTP connections warm between the API gateway, retrieval service and model server cuts repeated TCP and TLS handshakes from every request. When teams transfer multi-gigabyte model weights across regions, window scaling and large socket buffers keep transfers from stalling well below the link rate.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "How many round trips occur before an HTTP request completes on a brand-new TCP plus TLS 1.3 connection (excluding server processing)?",
      "options": [
        "1 RTT total",
        "3 RTTs total (TCP, TLS 1.3, then HTTP)",
        "5 RTTs total",
        "0 RTTs because TCP is connectionless"
      ],
      "answer": 1,
      "explain": "TCP setup takes 1 RTT, TLS 1.3 takes 1 RTT, and the HTTP request-response exchange takes 1 RTT, giving 3 RTTs before server compute is added."
    },
    {
      "q": "In the worked example (100 Mbps link, 50 ms RTT), why does a 64 KiB receive window only reach about 10.5 Mbps?",
      "options": [
        "TLS encryption removes 90% of the link bandwidth",
        "HTTP headers fill 60 KiB of every packet",
        "DNS lookups repeat on every packet",
        "The window is smaller than the 625,000-byte bandwidth-delay product, so the sender waits on acknowledgements"
      ],
      "answer": 3,
      "explain": "Only 65,536 bytes can be in flight per 50 ms RTT, which limits throughput to 8 * 65,536 / 0.05 = 10.486 Mbps even though the link can carry 100 Mbps."
    },
    {
      "q": "What does streaming tokens over SSE change in the 200-token example?",
      "options": [
        "It drops time to first byte from 2,120 ms to 130 ms while keeping total time at 2,120 ms",
        "It cuts total generation time in half",
        "It eliminates the need for TCP acknowledgements",
        "It removes the server processing time"
      ],
      "answer": 0,
      "explain": "Streaming sends each token as soon as it is generated, improving perceived responsiveness (TTFB), but the model still needs the same time to emit all 200 tokens."
    },
    {
      "q": "What is head-of-line blocking in TCP?",
      "options": [
        "A server refusing new connections during a restart",
        "A client caching stale DNS entries",
        "One lost packet stalling delivery of newer packets waiting behind it in the ordered byte stream",
        "Encrypting payload bytes twice"
      ],
      "answer": 2,
      "explain": "Because TCP promises an in-order byte stream, the receiver cannot pass later packets to the application until the missing earlier packet is retransmitted."
    }
  ]
}
```
