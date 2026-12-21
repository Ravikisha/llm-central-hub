---
title: "Capstone: distributed KV cache"
summary: "Build a simulated multi-node KV cache with chained prefix hashing, prefix-aware routing, LRU eviction, and fetch-versus-recompute latency accounting."
---

Serving a language model across several workers creates a painful trade-off. If every worker keeps its own isolated key-value (KV) cache, requests that share a long system prompt or reference document recompute the same prefix on different machines. If workers share cached blocks over a network link, slow transfers can take longer than recomputing the prompt locally. In this capstone, you build a local multi-node KV cache simulator that hashes prefix blocks, routes requests toward warm workers, evicts stale blocks safely, and tests when remote KV transfer actually beats recomputation.

## Interactive break-even explorer

Drag left and right across the canvas to change the network link bandwidth from 128 MiB/s to 1,536 MiB/s. The sketch compares the total time to fetch an 8.0 MiB shared prefix (32 blocks of 16 tokens each, with a 2.0 ms round-trip delay) against recomputing 512 tokens locally at 0.05 ms per token (25.6 ms). Watch which option wins as the link crosses the break-even speed.

```p5
// @title Remote KV fetch versus local recompute
// @height 300
// @caption Drag left and right to adjust link bandwidth and see where remote fetch beats recompute.
function sketch(p, size) {
  var bw = 1024;
  var prefixMib = 8.0;
  var rttMs = 2.0;
  var recomputeMs = 25.6;
  var maxMs = 70;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      bw = p.constrain(p.map(p.mouseX, 40, p.width - 40, 128, 1536), 128, 1536);
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 44, R = p.width - 36, T = 56;
    var barW = R - L;
    var fetchMs = rttMs + (prefixMib / bw) * 1000.0;
    var wins = fetchMs < recomputeMs;
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Link bandwidth: " + Math.round(bw) + " MiB/s (prefix: 8.0 MiB, RTT: 2.0 ms)", L, 18);
    // Remote fetch bar
    var fetchW = p.constrain((fetchMs / maxMs) * barW, 6, barW);
    p.fill(wins ? 14 : 255, wins ? 140 : 79, wins ? 122 : 31);
    p.rect(L, T + 26, fetchW, 38, 4);
    p.fill(20, 24, 31);
    p.text("Remote KV fetch: " + fetchMs.toFixed(1) + " ms", L, T + 6);
    // Local recompute bar
    var recW = (recomputeMs / maxMs) * barW;
    p.fill(36, 70, 216);
    p.rect(L, T + 106, recW, 38, 4);
    p.fill(20, 24, 31);
    p.text("Local recompute (512 tokens): " + recomputeMs.toFixed(1) + " ms", L, T + 86);
    // Axis line and break-even marker
    var axisY = T + 166;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var tick = 0; tick <= maxMs; tick += 10) {
      var tx = L + (tick / maxMs) * barW;
      p.line(tx, T + 20, tx, axisY);
      p.noStroke();
      p.fill(110, 118, 129);
      p.textAlign(p.CENTER, p.TOP);
      p.text(tick + " ms", tx, axisY + 6);
      p.stroke(20, 24, 31, 30);
    }
    p.noStroke();
    p.fill(wins ? 14 : 255, wins ? 140 : 79, wins ? 122 : 31);
    p.textAlign(p.LEFT, p.TOP);
    var delta = Math.abs(recomputeMs - fetchMs).toFixed(1);
    var msg = wins
      ? "Faster choice: remote fetch saves " + delta + " ms"
      : "Faster choice: recompute saves " + delta + " ms";
    p.text(msg, L, axisY + 34);
    p.fill(110, 118, 129);
    p.text("Break-even bandwidth is about 339 MiB/s at 2.0 ms RTT.", L, axisY + 56);
  };
}
```

## Project scope

Build a deterministic Python simulator that models a pool of worker nodes holding fixed-size KV cache blocks. Running everything locally lets you test prefix collisions, eviction bugs, and routing policies without a GPU cluster or high-speed interconnect hardware.

Your system must:

- Compute content-addressed block keys using chained cryptographic hashing, where each block's key depends on both its own token IDs and the previous block's hash.
- Model fixed per-node block capacity with least-recently-used (LRU) eviction and track every eviction and hit type (local hit, remote hit, or full miss).
- Compare round-robin routing against prefix-aware routing (sending each request to the worker holding the longest matching prefix).
- Implement the fetch-versus-recompute decision rule so workers never pay a slow network transfer when local prefill is faster.

Out of scope for this capstone: real RDMA or socket networking, model-weight tensor storage, multi-replica cache coherence protocols, and asynchronous prefetch threads.

## Milestones

Work through these four stages in order, verifying each stage with unit assertions before moving on.

1. **Block memory and link model.** Implement the KV block byte formula and the fetch-versus-recompute cost comparison across at least two link speeds. Confirm that bytes scale linearly with layers, key-value heads, head dimension, and block size.
2. **Chained prefix hasher.** Split token sequences into fixed-size blocks and hash each block together with its parent hash. Assert that two requests sharing a prefix produce identical leading keys, while a divergence in block 1 changes block 1 and every block after it.
3. **Node cache with LRU eviction.** Build a bounded block store per worker with `has` and `touch_or_insert` methods using an ordered map. Test that filling the cache evicts the least-recently-used block and never exceeds capacity.
4. **Routing comparison.** Run round-robin and prefix-aware routing over the same request trace, recording local hits, remote hits, misses, evictions, and total latency. Test at least one trace with skewed prefix popularity and one where capacity is too small to hold the working set (cache thrashing).

## Formulas and worked example

For a transformer storing key and value tensors in fixed-size blocks of $B_{\text{tok}}$ tokens, one block consumes:

$$
M_{\text{block}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot B_{\text{tok}} \cdot b
$$

Here the factor of $2$ counts both keys and values, $L$ is the number of layers, $n_{\text{kv}}$ is the number of key-value heads per layer, $d_{\text{head}}$ is the dimension per head, and $b$ is bytes per element.

To decide whether to fetch $M_{\text{miss}}$ bytes over a network link or recompute $S_{\text{miss}}$ prompt tokens locally, compare:

$$
T_{\text{fetch}} = \text{RTT} + \frac{M_{\text{miss}}}{BW_{\text{link}}}, \qquad T_{\text{recompute}} = c_{\text{prefill}} \cdot S_{\text{miss}}
$$

Here $\text{RTT}$ is round-trip network delay, $BW_{\text{link}}$ is effective transfer bandwidth, and $c_{\text{prefill}}$ is local prefill time per token. Remote fetch wins whenever $T_{\text{fetch}} < T_{\text{recompute}}$.

Consider an illustrative model with $L = 16$, $n_{\text{kv}} = 4$, $d_{\text{head}} = 64$, $b = 2$ bytes, and block size $B_{\text{tok}} = 16$ tokens. One token uses $2 \times 16 \times 4 \times 64 \times 2 = 16{,}384$ bytes ($16.0\text{ KiB}$), and one block uses $262{,}144$ bytes ($256.0\text{ KiB}$). A shared prefix of 512 tokens fills 32 blocks, totaling $8{,}388{,}608$ bytes ($8.0\text{ MiB}$). With $\text{RTT} = 2.0\text{ ms}$ and illustrative local prefill cost $c_{\text{prefill}} = 0.05\text{ ms}$ per token, recomputing takes $25.600\text{ ms}$:

| Link bandwidth | Transfer time (ms) | Total fetch (ms) | Recompute (ms) | Time saved (ms) | Winner |
|---|---:|---:|---:|---:|---|
| 1024 MiB/s | 7.812 | 9.812 | 25.600 | 15.788 | `remote_fetch` |
| 256 MiB/s | 31.250 | 33.250 | 25.600 | -7.650 | `recompute` |

On a fast link, fetching wins by 15.788 ms (using Python's `.3f` rounding for $7.8125$). On a slow link, fetching loses by 7.650 ms, so the worker should discard the remote hit and recompute locally.

Now simulate a 2-node cluster with capacity 4 blocks per node, block size 2 tokens, and illustrative per-block costs of 0.1 ms (local hit), 2.0 ms (remote hit), and 5.0 ms (miss). Six requests arrive in order: `R1`, `R2`, and `R4` share prefix `(S0, S1)`, `R3` and `R5` share `(X0, X1)`, and `R6` shares only `S0` before diverging:

| Policy | Local hits | Remote hits | Misses | Local hit rate | Any hit rate | Evictions | Total ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Round-robin | 5 | 2 | 11 | 0.278 | 0.389 | 5 | 59.5 |
| Prefix-aware | 7 | 0 | 11 | 0.389 | 0.389 | 3 | 55.7 |

Both policies achieve the same overall hit rate (0.389, or 7 of 18 block lookups), yet prefix-aware routing keeps matching prefixes pinned to the node that already cached them. That turns 2 remote hits into local hits, lowers evictions from 5 to 3, and cuts total latency from 59.5 ms to 55.7 ms.

## Evaluation rubric

| Criterion | Meets expectations | Strong submission |
|---|---|---|
| Prefix hashing | Chained block hashes match on shared prefixes and split on edits | Unit tests cover single-token edits and partial tail blocks |
| Memory and LRU | Bounded per-node cache enforces capacity with LRU eviction | Tracks per-node utilization and prevents duplicate active entries |
| Cost model | Implements fetch-versus-recompute formula with break-even output | Sweeps link bandwidth and prompt length to map the winner boundary |
| Routing analysis | Compares round-robin and prefix-aware routing on identical traces | Evaluates load imbalance and thrashing under skewed traffic |

## What to hand in

Submit a self-contained repository containing:

- The prefix hasher, bounded LRU node cache, link cost model, and routing simulator.
- Automated tests checking chained hash sensitivity, capacity enforcement, and break-even switching.
- A short report comparing round-robin and prefix-aware routing across at least two traffic patterns, noting when hot prefixes overload a single node.

## Common pitfalls and stretch goals

Distributed caches fail quietly when identity or load balancing is sloppy. The first trap is hashing each block independently without chaining the parent hash: two documents that happen to share the same second paragraph would collide even though their causal attention states depend on different earlier tokens. The second trap is pinning every request with a hot prefix to one worker without a load limit, trading cache misses for severe queueing delay. The third trap is fetching remote KV blocks unconditionally without checking link latency against recompute speed.

Once the starter assertions pass, try one stretch goal:

- Add a queue-depth penalty to prefix-aware routing so requests spill to a second worker when the warm worker gets overloaded.
- Track partial final blocks that contain fewer than $B_{\text{tok}}$ tokens, ensuring they are excluded from shared prefix keys until full.
- Model a central tier-2 cache pool with higher latency than local memory but larger capacity than each worker.

## Python starter with assertions

This standard-library starter verifies the block memory math, break-even network rule, chained SHA-256 prefix hashing, and the 2-node LRU routing comparison.

```python
import hashlib
from collections import OrderedDict

# Part A: Block memory and fetch vs recompute break-even (illustrative model)
layers = 16
n_kv_heads = 4
d_head = 64
bytes_per_elem = 2
block_tokens = 16

bytes_per_token = 2 * layers * n_kv_heads * d_head * bytes_per_elem
bytes_per_block = bytes_per_token * block_tokens
prefix_tokens = 512
prefix_blocks = prefix_tokens // block_tokens
prefix_bytes = bytes_per_block * prefix_blocks
mib = 1024 * 1024
kib = 1024

print(f"bytes_per_token={bytes_per_token} ({bytes_per_token / kib:.1f} KiB)")
print(f"bytes_per_block={bytes_per_block} ({bytes_per_block / kib:.1f} KiB)")
print(f"prefix_blocks={prefix_blocks} prefix_bytes={prefix_bytes} ({prefix_bytes / mib:.1f} MiB)")

rtt_ms = 2.0
recompute_ms_per_tok = 0.05
recompute_ms = prefix_tokens * recompute_ms_per_tok
prefix_mib = prefix_bytes / mib

for bw_mib_s in (1024.0, 256.0):
    transfer_ms = (prefix_mib / bw_mib_s) * 1000.0
    fetch_ms = rtt_ms + transfer_ms
    delta_ms = recompute_ms - fetch_ms
    winner = "remote_fetch" if fetch_ms < recompute_ms else "recompute"
    print(
        f"bw={bw_mib_s:.0f} MiB/s: transfer={transfer_ms:.3f} ms "
        f"fetch={fetch_ms:.3f} ms recompute={recompute_ms:.3f} ms "
        f"saved={delta_ms:.3f} ms winner={winner}"
    )

# Part B: Chained prefix hashing (SHA-256)
def hash_prefix_blocks(token_ids, bsize):
    hashes = []
    parent = "GENESIS"
    for i in range(0, len(token_ids), bsize):
        chunk = token_ids[i : i + bsize]
        payload = f"{parent}|{','.join(str(t) for t in chunk)}".encode("utf-8")
        parent = hashlib.sha256(payload).hexdigest()[:12]
        hashes.append(parent)
    return hashes

trace = [
    ("R1", [1, 2, 3, 4, 11, 12]),
    ("R2", [1, 2, 3, 4, 13, 14]),
    ("R3", [5, 6, 7, 8, 15, 16]),
    ("R4", [1, 2, 3, 4, 17, 18]),
    ("R5", [5, 6, 7, 8, 19, 20]),
    ("R6", [1, 2, 9, 10, 21, 22]),
]

h1 = hash_prefix_blocks(trace[0][1], 2)
h2 = hash_prefix_blocks(trace[1][1], 2)
h6 = hash_prefix_blocks(trace[5][1], 2)
assert h1[0] == h2[0] == h6[0]
assert h1[1] == h2[1] and h1[1] != h6[1]

# Part C: 2-node LRU cache simulation
class NodeCache:
    def __init__(self, cap):
        self.cap = cap
        self.lru = OrderedDict()
        self.evictions = 0

    def has(self, key):
        return key in self.lru

    def touch_or_insert(self, key):
        if key in self.lru:
            self.lru.move_to_end(key)
            return True
        if len(self.lru) >= self.cap:
            self.lru.popitem(last=False)
            self.evictions += 1
        self.lru[key] = True
        return False

def simulate(mode, cap=4, bsize=2, hit_ms=0.1, remote_ms=2.0, miss_ms=5.0):
    nodes = [NodeCache(cap), NodeCache(cap)]
    local_hits, remote_hits, misses = 0, 0, 0
    total_ms = 0.0
    for idx, (rid, toks) in enumerate(trace):
        bhashes = hash_prefix_blocks(toks, bsize)
        if mode == "round_robin":
            chosen = idx % len(nodes)
        else:
            scores = []
            for n_idx, node in enumerate(nodes):
                prefix_match = 0
                for bh in bhashes:
                    if node.has(bh):
                        prefix_match += 1
                    else:
                        break
                scores.append((prefix_match, -len(node.lru), -n_idx, n_idx))
            chosen = max(scores)[3]

        target = nodes[chosen]
        other = nodes[1 - chosen]
        for bh in bhashes:
            if target.has(bh):
                target.touch_or_insert(bh)
                local_hits += 1
                total_ms += hit_ms
            elif other.has(bh):
                other.touch_or_insert(bh)
                target.touch_or_insert(bh)
                remote_hits += 1
                total_ms += remote_ms
            else:
                target.touch_or_insert(bh)
                misses += 1
                total_ms += miss_ms
    total_blocks = local_hits + remote_hits + misses
    return {
        "mode": mode,
        "local_hits": local_hits,
        "remote_hits": remote_hits,
        "misses": misses,
        "local_rate": local_hits / total_blocks,
        "any_hit_rate": (local_hits + remote_hits) / total_blocks,
        "evictions": sum(n.evictions for n in nodes),
        "total_ms": total_ms,
    }

rr = simulate("round_robin")
pa = simulate("prefix_aware")
for r in (rr, pa):
    print(
        f"{r['mode']:12s}: local={r['local_hits']} remote={r['remote_hits']} miss={r['misses']} "
        f"local_rate={r['local_rate']:.3f} any_hit_rate={r['any_hit_rate']:.3f} "
        f"evictions={r['evictions']} total_ms={r['total_ms']:.1f}"
    )

assert bytes_per_token == 16384
assert bytes_per_block == 262144
assert prefix_bytes == 8388608
assert pa["local_hits"] > rr["local_hits"]
assert pa["total_ms"] < rr["total_ms"]
print("Distributed KV cache starter assertions passed.")
```

## Where this shows up in LLMs

Large-scale LLM serving clusters run prefix-aware load balancers in front of worker pools so shared system prompts, tool definitions, and multi-turn conversation histories stay warm in GPU or host memory. Disaggregated prefill and decode deployments also rely on the exact fetch-versus-recompute balance modeled here when streaming KV tensors between specialized nodes.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why must each KV cache block hash include the hash of the preceding block?",
      "options": [
        "Because causal attention states depend on all earlier tokens, not only the current block",
        "Because SHA-256 requires at least two inputs",
        "To make every block key half as long",
        "So LRU eviction deletes older documents first"
      ],
      "answer": 0,
      "explain": "Identical text placed after different earlier tokens yields different keys and values under causal attention. Chaining the parent hash prevents false cache hits."
    },
    {
      "q": "In the worked example with an 8.0 MiB prefix, 2.0 ms RTT, and 25.600 ms recompute time, what happens at 256 MiB/s link bandwidth?",
      "options": [
        "Remote fetch wins by 15.788 ms",
        "Remote fetch takes 33.250 ms, so local recompute wins by 7.650 ms",
        "Both options tie at 25.600 ms",
        "The prefix no longer fits in 32 blocks"
      ],
      "answer": 1,
      "explain": "At 256 MiB/s, transferring 8.0 MiB takes 31.250 ms plus 2.0 ms RTT equals 33.250 ms, which is 7.650 ms slower than recomputing locally."
    },
    {
      "q": "Why did prefix-aware routing beat round-robin in the 2-node simulation even though both had the same 0.389 overall hit rate?",
      "options": [
        "It increased total cluster block capacity",
        "It skipped hashing the final block",
        "It kept shared prefixes on the warm worker, turning 2 remote hits into local hits",
        "It lowered the cost of a full miss"
      ],
      "answer": 2,
      "explain": "Prefix-aware routing raised local hits from 5 to 7, cut remote hits from 2 to 0, reduced evictions from 5 to 3, and lowered total latency from 59.5 ms to 55.7 ms."
    },
    {
      "q": "What is the main operational risk of naive prefix-aware routing when one system prompt receives most of the traffic?",
      "options": [
        "All blocks become unhashable",
        "The KV cache formula stops scaling linearly",
        "Evictions drop to zero across all workers",
        "Queueing builds up on the single warm worker while other workers sit idle"
      ],
      "answer": 3,
      "explain": "Without a load or queue-depth limit, strict prefix pinning funnels heavy traffic onto one node and hurts tail latency."
    }
  ]
}
```
