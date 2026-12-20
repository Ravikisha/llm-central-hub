---
title: "CPU cache hierarchy and NUMA"
summary: "CPUs bridge the gap between fast cores and slow RAM with layered caches, while NUMA adds latency when threads cross socket boundaries."
---

Modern processor cores execute instructions far faster than main memory can deliver data. Waiting on RAM for every value would leave a core idle most of the time. CPUs hide that gap with a stack of small, fast caches, and multi-socket servers add a second layer called NUMA where some RAM is physically closer than the rest.

Drag left and right in the sketch below to change the remote NUMA fraction, the share of main-memory reads that must cross to another socket. The two stacked bars compare a cache-friendly workload (1.5% of reads reach RAM) against a streaming workload (24% reach RAM) using illustrative latencies.

```p5
// @title Cache hierarchy and NUMA latency breakdown
// @height 330
// @caption Drag left and right to change the remote NUMA share from 0% to 100%.
function sketch(p, size) {
  var r = 0.0;
  var tL1 = 1, tL2 = 4, tL3 = 15, tLocal = 80, tRemote = 140;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      r = p.constrain((p.mouseX - 48) / (p.width - 96), 0, 1);
    }
  };
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      r = p.constrain((p.mouseX - 48) / (p.width - 96), 0, 1);
    }
  };
  function breakdown(m1, m2, m3) {
    var l1 = tL1;
    var l2 = m1 * tL2;
    var l3 = m1 * m2 * tL3;
    var ramLocal = m1 * m2 * m3 * (1 - r) * tLocal;
    var ramRemote = m1 * m2 * m3 * r * tRemote;
    return {
      l1: l1, l2: l2, l3: l3,
      ramLocal: ramLocal, ramRemote: ramRemote,
      total: l1 + l2 + l3 + ramLocal + ramRemote
    };
  }
  function drawBar(x, y, w, h, b, maxNs, label) {
    p.noStroke();
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text(label + "  (" + b.total.toFixed(2) + " ns)", x, y - 6);
    p.fill(20, 24, 31, 30);
    p.rect(x, y, w, h, 4);
    var scale = w / maxNs;
    var cur = x;
    var segs = [
      { v: b.l1 + b.l2 + b.l3, c: [14, 140, 122] },
      { v: b.ramLocal, c: [36, 70, 216] },
      { v: b.ramRemote, c: [255, 79, 31] }
    ];
    for (var i = 0; i < segs.length; i++) {
      var sw = segs[i].v * scale;
      if (sw > 0.5) {
        p.fill(segs[i].c[0], segs[i].c[1], segs[i].c[2]);
        p.rect(cur, y, sw, h);
        cur += sw;
      }
    }
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 48, R = p.width - 48, maxNs = 45;
    p.textSize(13);
    // Axis ticks
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= maxNs; g += 10) {
      var gx = L + (g / maxNs) * (R - L);
      p.line(gx, 46, gx, 200);
      p.noStroke();
      p.fill(110, 118, 129);
      p.textAlign(p.CENTER, p.TOP);
      p.text(g + " ns", gx, 204);
      p.stroke(20, 24, 31, 30);
    }
    var friendly = breakdown(0.10, 0.30, 0.50);
    var stream = breakdown(0.50, 0.60, 0.80);
    drawBar(L, 76, R - L, 34, friendly, maxNs, "Cache-friendly (1.5% RAM reads)");
    drawBar(L, 148, R - L, 34, stream, maxNs, "Streaming (24.0% RAM reads)");
    // Legend
    var lx = L, ly = 238;
    var items = [
      { label: "L1, L2, L3 cache", c: [14, 140, 122] },
      { label: "Local DRAM", c: [36, 70, 216] },
      { label: "Remote NUMA DRAM", c: [255, 79, 31] }
    ];
    for (var j = 0; j < items.length; j++) {
      p.noStroke();
      p.fill(items[j].c[0], items[j].c[1], items[j].c[2]);
      p.rect(lx, ly, 12, 12, 2);
      p.fill(20, 24, 31);
      p.textAlign(p.LEFT, p.CENTER);
      p.text(items[j].label, lx + 18, ly + 6);
      lx += p.textWidth(items[j].label) + 40;
    }
    // Slider
    var sy = 282, sx = L + r * (R - L);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(4);
    p.line(L, sy, R, sy);
    p.stroke(255, 79, 31);
    p.line(L, sy, sx, sy);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(sx, sy, 14);
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("Remote NUMA fraction: " + Math.round(r * 100) + "%", L, sy - 12);
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text("Effective DRAM: " + ((1 - r) * tLocal + r * tRemote).toFixed(0) + " ns", R, sy - 12);
  };
}
```

## The idea

A CPU memory hierarchy trades size for speed. **L1 cache** sits next to each core, holds tens of kilobytes, and responds in a few clock cycles. **L2 cache** is larger and slightly slower, usually private to one core. **L3 cache** (often called the last-level cache, or LLC) is shared across the cores on a socket and holds tens to hundreds of megabytes. Main memory (**DRAM**) holds gigabytes to terabytes, but takes far longer to answer.

Caches move data in fixed chunks called **cache lines**, commonly 64 bytes on modern server and desktop CPUs. Reading a single 4-byte float fetches the entire 64-byte line into cache. This rewards two patterns: **spatial locality** (reading neighboring elements in order, such as scanning a row-major array) and **temporal locality** (reusing the same value before it gets evicted).

Two traps undermine caches in multi-threaded code. First, random or column-major strides waste most of each fetched cache line. Second, **false sharing** happens when two cores repeatedly write different variables that happen to sit on the same 64-byte cache line. The cache-coherence hardware bounces that line back and forth between cores even though the variables are logically independent.

Multi-socket servers add **NUMA** (Non-Uniform Memory Access). Each CPU socket has its own memory controller and directly attached DRAM sticks, forming a **NUMA node**. A core reading DRAM on its own node pays the local latency. A core reading DRAM on the opposite socket must traverse an inter-socket link, paying higher latency and sharing finite link bandwidth. When you pin a worker thread to a socket, you also want its memory allocated on that same socket.

## The formula

The **average memory access time** (AMAT) adds the lookup time of each level weighted by the probability of missing all earlier levels:

$$
\text{AMAT} = t_{\text{L1}} + m_{\text{L1}} \cdot \bigl(t_{\text{L2}} + m_{\text{L2}} \cdot \bigl(t_{\text{L3}} + m_{\text{L3}} \cdot t_{\text{RAM}}\bigr)\bigr)
$$

Here $t_{\text{L1}}$, $t_{\text{L2}}$ and $t_{\text{L3}}$ are the incremental latencies of checking L1, L2 and L3. The miss rates $m_{\text{L1}}$, $m_{\text{L2}}$ and $m_{\text{L3}}$ are conditional: $m_{\text{L2}}$ is the fraction of L1 misses that also miss L2, and $m_{\text{L3}}$ is the fraction of L2 misses that also miss L3.

Under NUMA, the effective DRAM latency blends local and remote accesses:

$$
t_{\text{RAM}} = (1 - r) \cdot t_{\text{local}} + r \cdot t_{\text{remote}}
$$

Here $r$ is the fraction of DRAM accesses sent to a remote NUMA node, $t_{\text{local}}$ is local DRAM latency, and $t_{\text{remote}}$ is remote DRAM latency.

## The worked example

Use illustrative textbook-scale latencies: $t_{\text{L1}} = 1\text{ ns}$, $t_{\text{L2}} = 4\text{ ns}$, $t_{\text{L3}} = 15\text{ ns}$, $t_{\text{local}} = 80\text{ ns}$ and $t_{\text{remote}} = 140\text{ ns}$. Compare two workloads as $r$ moves from 0 (all local) to 1 (all remote):

- **Cache-friendly workload:** $m_{\text{L1}} = 0.10$, $m_{\text{L2}} = 0.30$, $m_{\text{L3}} = 0.50$. Only $0.10 \times 0.30 \times 0.50 = 1.50\%$ of reads reach DRAM.
- **Streaming workload:** $m_{\text{L1}} = 0.50$, $m_{\text{L2}} = 0.60$, $m_{\text{L3}} = 0.80$. Here $0.50 \times 0.60 \times 0.80 = 24.00\%$ of reads reach DRAM.

| Workload | Remote share $r$ | $t_{\text{RAM}}$ (ns) | AMAT (ns) |
|---|---|---|---|
| Cache-friendly (1.50% RAM) | 0.0 | 80.0 | 3.050 |
| Cache-friendly (1.50% RAM) | 0.5 | 110.0 | 3.500 |
| Cache-friendly (1.50% RAM) | 1.0 | 140.0 | 3.950 |
| Streaming (24.00% RAM) | 0.0 | 80.0 | 26.700 |
| Streaming (24.00% RAM) | 0.5 | 110.0 | 33.900 |
| Streaming (24.00% RAM) | 1.0 | 140.0 | 41.100 |

Going from all local to all remote adds $0.90\text{ ns}$ to the cache-friendly workload (a $1.30\times$ slowdown), because the caches absorb 98.5% of accesses. On the streaming workload, the same NUMA mistake adds $14.40\text{ ns}$ (a $1.54\times$ slowdown) on top of an already much larger base latency.

## Code

This Python block reproduces every value in the table and matches the interactive sketch.

```python
t_l1, t_l2, t_l3 = 1.0, 4.0, 15.0
t_local, t_remote = 80.0, 140.0

def amat(m_l1, m_l2, m_l3, r):
    t_ram = (1.0 - r) * t_local + r * t_remote
    value = t_l1 + m_l1 * (t_l2 + m_l2 * (t_l3 + m_l3 * t_ram))
    return t_ram, value

workloads = [
    ("cache_friendly", (0.10, 0.30, 0.50)),
    ("streaming", (0.50, 0.60, 0.80)),
]

for name, (m1, m2, m3) in workloads:
    ram_frac = m1 * m2 * m3
    print(f"{name}: RAM fraction = {ram_frac * 100:.2f}%")
    for r in (0.0, 0.5, 1.0):
        t_ram, avg = amat(m1, m2, m3, r)
        print(f"  r={r:.1f}  t_ram={t_ram:.1f} ns  AMAT={avg:.3f} ns")
    _, a0 = amat(m1, m2, m3, 0.0)
    _, a1 = amat(m1, m2, m3, 1.0)
    print(f"  slowdown (r=1 vs r=0): {a1 / a0:.2f}x")
```

## Where this shows up in LLMs

Even when GPUs run the matrix multiplications, CPUs still drive tokenization, dataset shuffling, KV-cache offloading and host-to-device staging. A CPU thread that sits on socket 0 while staging batches from DRAM on socket 1 or driving a GPU plugged into socket 1 pays extra latency on every transfer and clogs the inter-socket link. For CPU-only inference of quantized LLMs, reading weights is a classic streaming workload where memory channel bandwidth and strict NUMA placement directly decide tokens per second.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why does a 100% remote NUMA share slow down the streaming workload more severely than the cache-friendly workload?",
      "options": [
        "The streaming workload runs on fewer CPU cores",
        "Remote DRAM is only used for L1 cache misses",
        "A much larger fraction of streaming accesses miss all caches and hit DRAM",
        "Cache-friendly code disables inter-socket links"
      ],
      "answer": 2,
      "explain": "Only 1.50% of cache-friendly accesses reach DRAM, versus 24.00% for streaming. Raising DRAM latency from 80 ns to 140 ns adds 0.90 ns to the first case but 14.40 ns to the second."
    },
    {
      "q": "What is false sharing?",
      "options": [
        "Two cores writing separate variables located on the same cache line, causing coherence traffic",
        "Two sockets sharing the same DRAM stick without a memory controller",
        "Two threads reading the same read-only constant from L3 cache",
        "A compiler placing loop counters in CPU registers"
      ],
      "answer": 0,
      "explain": "Cache coherence tracks ownership per cache line (commonly 64 bytes), not per variable. Simultaneous writes to different fields on the same line force the line to bounce between cores; read-only sharing does not."
    },
    {
      "q": "If m_L1 = 0.20, m_L2 = 0.50 and m_L3 = 0.25, what fraction of all memory accesses reach DRAM?",
      "options": [
        "95.0%",
        "5.0%",
        "10.0%",
        "2.5%"
      ],
      "answer": 3,
      "explain": "The miss rates are conditional, so you multiply them: 0.20 * 0.50 * 0.25 = 0.025, or 2.5%. Adding them instead of multiplying is the common mistake."
    },
    {
      "q": "A server has two CPU sockets and two GPUs, one wired to each socket. How should you launch each GPU's data-loading process?",
      "options": [
        "Pin both loaders to socket 0 so they share one L3 cache",
        "Pin each loader's threads and memory allocation to the socket attached to its GPU",
        "Spread every loader's threads evenly across both sockets",
        "Disable L2 cache to keep memory coherent"
      ],
      "answer": 1,
      "explain": "Matching thread affinity and memory allocation to the GPU's local NUMA node avoids crossing the inter-socket link for host RAM reads and GPU DMA transfers."
    }
  ]
}
```
