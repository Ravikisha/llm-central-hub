---
title: "Distributed systems basics"
summary: "Multiple machines add fault tolerance and scale, at the cost of partial failures, network latency, replication lag and consistency trade-offs."
---

A single server eventually hits a wall in memory, compute or availability. Splitting work across machines solves those limits, yet introduces a harder problem: some machines or network links can fail while others keep running. Distributed systems are built around those **partial failures**, trading extra coordination and latency for durability and uptime.

Click the **W** and **R** buttons in the sketch below to change the write quorum and read quorum across $N = 5$ replicas. Blue squares received the latest write, teal squares were checked by the read, and orange squares overlap. Whenever $W + R > 5$, at least one orange replica guarantees the read sees the latest write.

```p5
// @title Quorum overlap across 5 replicas
// @height 310
// @caption Click the minus and plus buttons to adjust W and R.
function sketch(p, size) {
  var N = 5;
  var W = 3;
  var R = 3;
  var btnSize = 26;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function ctrlX() {
    var cw = p.width > 420 ? 420 : 192;
    return Math.max(24, (p.width - cw) / 2);
  }
  function buttons() {
    var bx = ctrlX();
    return [
      { id: "w-", x: bx + 114, y: 205 },
      { id: "w+", x: bx + 166, y: 205 },
      { id: "r-", x: bx + 114, y: 245 },
      { id: "r+", x: bx + 166, y: 245 }
    ];
  }
  p.mousePressed = function () {
    var bs = buttons();
    for (var i = 0; i < bs.length; i++) {
      var b = bs[i];
      if (p.mouseX >= b.x && p.mouseX <= b.x + btnSize && p.mouseY >= b.y && p.mouseY <= b.y + btnSize) {
        if (b.id === "w-") W = Math.max(1, W - 1);
        if (b.id === "w+") W = Math.min(N, W + 1);
        if (b.id === "r-") R = Math.max(1, R - 1);
        if (b.id === "r+") R = Math.min(N, R + 1);
      }
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 24;
    var overlap = Math.max(0, W + R - N);
    var guaranteed = W + R > N;

    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("N = " + N + " replicas   |   W + R = " + (W + R) + "   |   Min overlap: " + overlap, L, 20);
    p.fill(guaranteed ? 14 : 255, guaranteed ? 140 : 79, guaranteed ? 122 : 31);
    p.text(guaranteed ? "Quorum overlaps: reads see the latest write" : "No guaranteed overlap: stale read is possible", L, 44);

    // Place W from left, R from right to show worst-case overlap
    var boxW = Math.min(82, (p.width - 2 * L - 40) / N);
    var gap = 10;
    var startX = (p.width - (N * boxW + (N - 1) * gap)) / 2;
    var by = 88, bh = 74;
    for (var i = 0; i < N; i++) {
      var inW = i < W;
      var inR = i >= N - R;
      var x = startX + i * (boxW + gap);
      p.stroke(20, 24, 31, 30);
      p.strokeWeight(1);
      if (inW && inR) { p.fill(255, 79, 31); }
      else if (inW) { p.fill(36, 70, 216); }
      else if (inR) { p.fill(14, 140, 122); }
      else { p.fill(250, 250, 251); }
      p.rect(x, by, boxW, bh, 6);
      p.noStroke();
      p.fill((inW || inR) ? 250 : 20, (inW || inR) ? 250 : 24, (inW || inR) ? 251 : 31);
      p.textAlign(p.CENTER, p.CENTER);
      p.text("R" + (i + 1), x + boxW / 2, by + bh / 2 - 10);
      var tag = (inW && inR) ? "W+R" : (inW ? "W" : (inR ? "R" : "idle"));
      p.text(tag, x + boxW / 2, by + bh / 2 + 12);
    }

    var baseX = ctrlX();
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("Write quorum W", baseX, 218);
    p.text("Read quorum R", baseX, 258);
    p.textAlign(p.CENTER, p.CENTER);
    p.text(W, baseX + 153, 218);
    p.text(R, baseX + 153, 258);

    var bs = buttons();
    for (var j = 0; j < bs.length; j++) {
      var b = bs[j];
      p.stroke(20, 24, 31, 30);
      p.fill(250, 250, 251);
      p.rect(b.x, b.y, btnSize, btnSize, 4);
      p.noStroke();
      p.fill(20, 24, 31);
      p.textAlign(p.CENTER, p.CENTER);
      p.text(b.id.charAt(1), b.x + btnSize / 2, b.y + btnSize / 2);
    }

    var tx = baseX + 210;
    if (p.width > 420) {
      p.fill(110, 118, 129);
      p.textAlign(p.LEFT, p.CENTER);
      p.text("Write failure tolerance: " + (N - W) + " node(s)", tx, 218);
      p.text("Read failure tolerance: " + (N - R) + " node(s)", tx, 258);
    }
  };
}
```

## The idea

Over a network, a **timeout** cannot tell a slow server apart from a dead one or a dropped reply. If a client retries blindly, the server might execute the same write twice. Designing operations to be **idempotent** (repeating the same request key produces the same effect) makes retries safe. When failures cluster, retrying immediately creates a storm; **exponential backoff with jitter** doubles the maximum wait after each failure and picks a random delay inside that range so clients spread out.

To survive machine crashes, systems replicate data across nodes. In **leader-follower replication**, one node accepts writes and streams updates to followers; followers can serve reads, though slightly behind (replication lag). In **quorum replication** with $N$ replicas, each write waits for $W$ acknowledgements and each read contacts $R$ nodes, keeping the version with the highest timestamp or version number.

When a network link breaks into two isolated groups (a **network partition**), the **CAP theorem** (formalised by Gilbert and Lynch, "Brewer's Conjecture and the Feasibility of Consistent, Available, Partition-Tolerant Web Services", 2002) states a system cannot guarantee both strict consistency (every read reflects the latest write) and full availability (every non-failing node answers). It must reject writes on the minority side or risk returning stale or diverging data. Consensus protocols such as Raft (Ongaro and Ousterhout, "In Search of an Understandable Consensus Algorithm", 2014) pick consistency using majority quorums so only one leader can commit changes at a time.

## The formula

For independent components each with availability $a$, a chain of $n$ required services in **series** and a pool of $n$ redundant replicas in **parallel** have availabilities:

$$
P_{\text{series}} = a^n, \qquad P_{\text{parallel}} = 1 - (1 - a)^n
$$

Here $a$ is the fraction of time a single component is up ($0 \le a \le 1$), and $n$ is the component count. For quorum overlap across $N$ replicas with write quorum $W$ and read quorum $R$, guaranteed intersection requires:

$$
W + R > N
$$

If that holds, any write quorum and read quorum share at least $W + R - N$ replicas. For exponential backoff at retry attempt $k \ge 0$, the delay cap is $d_k = \min(d_{\max},\; d_0 \cdot 2^k)$.

## The worked example

Assume each server independently has availability $a = 0.99$ (illustrative; $0.01 \times 365 = 3.65$ days or $315{,}360.0$ seconds of downtime per year).

- A request that requires **5 services in series** drops to $0.99^5 = 0.95099$, or $17.889$ days ($1{,}545{,}577.8$ seconds) of downtime per year.
- Placing **3 replicas in parallel** (any one can serve) lifts availability to $1 - (1 - 0.99)^3 = 0.999999$, or $31.5$ seconds of downtime per year.

Next, test quorum choices for $N = 5$ replicas:

| $W$ | $R$ | $W + R$ | Guaranteed overlap | Write fault tolerance | Read fault tolerance |
|---|---|---|---|---|---|
| 3 | 3 | 6 | 1 | 2 nodes | 2 nodes |
| 4 | 2 | 6 | 1 | 1 node | 3 nodes |
| 5 | 1 | 6 | 1 | 0 nodes | 4 nodes |
| 3 | 2 | 5 | 0 | 2 nodes | 3 nodes |
| 2 | 2 | 4 | 0 | 3 nodes | 3 nodes |

Balanced quorums ($W = 3, R = 3$) tolerate two dead nodes for both reads and writes. Shifting to $W = 5, R = 1$ makes reads fast and resilient, yet a single dead node blocks every write. Dropping to $W = 2, R = 2$ leaves $W + R - N = -1$, meaning no overlap is guaranteed and a read can miss the latest write entirely.

Finally, for retry backoff with $d_0 = 100$ ms and $d_{\max} = 2{,}000$ ms, the delay caps for attempts $k = 0 \dots 5$ are 100, 200, 400, 800, 1,600 and 2,000 ms. Drawing a uniform random wait in $[0, \text{cap}]$ (full jitter) spreads simultaneous retries cleanly.

## Code

This script reproduces the availability, quorum and seeded backoff numbers.

```python
import random

seconds_per_year = 365 * 24 * 60 * 60
a = 0.99
for label, avail in [
    ("single", a),
    ("series_5", a ** 5),
    ("parallel_3", 1 - (1 - a) ** 3),
]:
    down_s = (1 - avail) * seconds_per_year
    print(label, round(avail, 6), "down_days:", round(down_s / 86400, 3), "down_s:", round(down_s, 1))

N = 5
for W, R in [(3, 3), (4, 2), (5, 1), (3, 2), (2, 2)]:
    print(f"W={W}, R={R}: sum={W+R}, min_overlap={max(0, W+R-N)}, tol_w={N-W}, tol_r={N-R}")

rng = random.Random(0)
for k in range(6):
    cap = min(2000, 100 * (2 ** k))
    print(f"attempt k={k}: cap={cap} ms, jitter={round(rng.uniform(0, cap), 1)} ms")
```

## Where this shows up in LLMs

Large model inference often runs across multiple GPUs or machines, where one slow node (a straggler) stalls an entire parallel batch just like a series chain hurts uptime. Clients calling hosted model APIs rely on idempotency keys and exponential backoff with jitter to ride out transient overload and rate-limit responses without causing retry storms. Replicated vector databases also trade quorum consistency against latency, so a freshly indexed document may briefly be absent from a follower replica.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Five independent services must all succeed to answer a request, and each has availability 0.99. Roughly what is the combined availability?",
      "options": [
        "0.999999",
        "0.99",
        "0.951",
        "0.90"
      ],
      "answer": 2,
      "explain": "Series availability multiplies: 0.99^5 = 0.95099, nearly 18 days of downtime per year. Redundant parallel replicas are needed to raise availability above 0.99."
    },
    {
      "q": "With N = 5 replicas, which quorum setting guarantees overlap while tolerating up to 2 node failures for both reads and writes?",
      "options": [
        "W = 2, R = 2",
        "W = 3, R = 3",
        "W = 5, R = 1",
        "W = 3, R = 2"
      ],
      "answer": 1,
      "explain": "W = 3, R = 3 satisfies W + R = 6 > 5 and tolerates N - 3 = 2 failures for both reads and writes. W = 5, R = 1 tolerates zero write failures, and W = 3, R = 2 can miss overlap."
    },
    {
      "q": "Why does retry logic add random jitter on top of exponential backoff?",
      "options": [
        "To encrypt the retry payload",
        "To lower the network bandwidth-delay product",
        "To guarantee strong consistency without quorums",
        "To spread out failing clients so they do not retry in synchronised waves"
      ],
      "answer": 3,
      "explain": "Without jitter, clients that failed together wait identical intervals and hit the recovering service simultaneously, extending the outage."
    },
    {
      "q": "According to the CAP trade-off, what must a distributed store choose between during a network partition?",
      "options": [
        "Strict consistency and full availability",
        "CPU speed and disk capacity",
        "Indexes and caches",
        "TCP and HTTP"
      ],
      "answer": 0,
      "explain": "When nodes cannot communicate across a partition, the store must either refuse requests on an isolated side (preserving consistency) or serve potentially stale or conflicting data (preserving availability)."
    }
  ]
}
```
