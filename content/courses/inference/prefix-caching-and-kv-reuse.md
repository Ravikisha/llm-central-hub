---
title: "Prefix caching and KV reuse"
summary: "Content-addressed block hashing lets requests reuse already-computed KV blocks for shared system prompts and conversation turns, cutting prefill work."
---

Many requests sent to an LLM server start the exact same way. A support bot attaches the same system prompt and tool definitions to every call. A coding assistant sends the entire previous chat history on each turn. Recomputing the KV vectors for those repeated tokens wastes both compute and time to first token. **Prefix caching** keeps those blocks alive in GPU memory so later requests skip them.

Read the prefix tree below. Two requests share the first two system blocks and split on the third block, while a fourth request begins with a different first block and cannot reuse any cached keys or values.

```mermaid
flowchart LR
    R["Root"] --> B0["b0: tokens 1,2,3,4"]
    B0 --> B1["b1: tokens 5,6,7,8"]
    B1 --> B2["b2: tokens 10,11,12,13 (R1, R2)"]
    B1 --> B3["b3: tokens 99,100,101,102 (R3)"]
    R --> B0P["b0': tokens 9,9,9,9"]
    B0P --> B1P["b1': tokens 5,6,7,8 (miss)"]
    B1P --> B2P["b2': tokens 10,11,12,13 (miss)"]
```

## Why prefixes must match from token zero

In a causal transformer, each token attends to every token before it. That means the key and value vectors for tokens 5 through 8 depend on tokens 1 through 4. Reusing a cached block for `(5, 6, 7, 8)` after a different prefix would feed wrong attention states into the model.

To prevent false hits, serving engines identify each full KV block (of fixed size $B$ tokens, building on the block tables in Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, 2023) using a **chained content hash**:

$$
h_i = H(h_{i-1} \,\|\, t_{iB},\, t_{iB+1},\, \dots,\, t_{(i+1)B - 1})
$$

Here $h_i$ is the hash key for logical block $i$, $h_{i-1}$ is the hash of the preceding block (with a fixed sentinel for block 0), $H$ is a hash function, and $t_{iB}, \dots, t_{(i+1)B-1}$ are the $B$ token IDs inside block $i$. Because every block's key commits to its parent, two blocks match if and only if the entire prefix from token zero matches identically.

Only **full** blocks of $B$ tokens enter the cache. Partial tail blocks change as more tokens arrive, so they stay private to the active request until they fill up.

## Hit rate and compute savings

When a request of $L$ prompt tokens hits $L_{\text{hit}}$ cached prefix tokens, the server computes prefill only for the remaining $L - L_{\text{hit}}$ tokens. Across a workload, the **token hit rate** is:

$$
h = \frac{\sum L_{\text{hit}}}{\sum L}
$$

Here $h$ is the fraction of prompt tokens served from cache, $\sum L_{\text{hit}}$ is total cached tokens matched, and $\sum L$ is total prompt tokens received. Projection and MLP compute drops by about the fraction $h$, and KV writes vanish for cached blocks. Note that attention still reads the cached keys and values, so very long prefixes still carry memory-bandwidth cost.

## Reference counting and leaf-first eviction

GPU memory is finite, so cached blocks eventually must be evicted. Every block carries two metadata fields: a **reference count** (how many active requests currently point to it) and a **last-used timestamp**.

A block with a non-zero reference count cannot be evicted. When free memory runs low, the cache drops unreferenced blocks in least-recently-used (LRU) order. In a prefix tree (often called a radix tree), eviction removes **leaves first**: a child block is always evicted before its parent so no orphan block remains without its prefix chain.

## The worked example

Use an illustrative block size of $B = 4$ tokens and four sequential requests (each finishes before the next starts):

- **R1** (14 tokens): `1,2,3,4 | 5,6,7,8 | 10,11,12,13 | 21,22`
- **R2** (15 tokens): `1,2,3,4 | 5,6,7,8 | 10,11,12,13 | 31,32,33`
- **R3** (12 tokens): `1,2,3,4 | 5,6,7,8 | 99,100,101,102`
- **R4** (12 tokens): `9,9,9,9 | 5,6,7,8 | 10,11,12,13`

| Request | Prompt tokens | Hit tokens | Computed tokens | New cached blocks |
|---|---|---|---|---|
| R1 | 14 | 0 | 14 | 3 (`b0`, `b1`, `b2`) |
| R2 | 15 | 12 | 3 | 0 |
| R3 | 12 | 8 | 4 | 1 (`b3`) |
| R4 | 12 | 0 | 12 | 3 (`b0'`, `b1'`, `b2'`) |
| **Total** | **53** | **20** | **33** | **7** |

R2 reuses 12 of 15 tokens (80.0 percent). R3 reuses the first two blocks (8 of 12 tokens). R4 shares the token values `(5, 6, 7, 8)` and `(10, 11, 12, 13)`, yet hits **0 tokens** because its first block `(9, 9, 9, 9)` breaks the hash chain. Across all four requests, the token hit rate is $20 / 53 = 37.7$ percent, cutting computed prefill tokens from 53 down to 33.

Now suppose the cache holds at most 5 blocks. Before R4 arrives, the tree holds 4 blocks: `b0 -> b1 -> b2` (last used by R2) and `b0 -> b1 -> b3` (last used by R3). Adding `b0'` fills the cache to 5 blocks. Adding `b1'` triggers leaf-first LRU eviction, dropping leaf `b2` (older than `b3`). Adding `b2'` evicts leaf `b3`. The final cache retains 5 blocks: `b0 -> b1` and `b0' -> b1' -> b2'`.

## Code

```python
import hashlib

BLOCK = 4
ROOT = "ROOT"

def block_hash(parent, chunk):
    raw = f"{parent}:{','.join(map(str, chunk))}".encode()
    return hashlib.sha256(raw).hexdigest()[:12]

class PrefixCache:
    def __init__(self, capacity=None):
        self.capacity = capacity
        self.nodes = {}      # key -> {"parent": ..., "children": set(), "last_used": int}
        self.clock = 0

    def _evict_if_needed(self):
        while self.capacity is not None and len(self.nodes) > self.capacity:
            leaves = [k for k, v in self.nodes.items() if not v["children"]]
            victim = min(leaves, key=lambda k: self.nodes[k]["last_used"])
            parent = self.nodes[victim]["parent"]
            if parent in self.nodes:
                self.nodes[parent]["children"].remove(victim)
            del self.nodes[victim]
            print("  evicted leaf:", victim[:6])

    def process(self, name, tokens):
        self.clock += 1
        parent = ROOT
        hits = 0
        added = 0
        full_count = len(tokens) // BLOCK
        for i in range(full_count):
            chunk = tokens[i * BLOCK:(i + 1) * BLOCK]
            h = block_hash(parent, chunk)
            if h in self.nodes:
                hits += BLOCK
                self.nodes[h]["last_used"] = self.clock
            else:
                self.nodes[h] = {"parent": parent, "children": set(), "last_used": self.clock}
                if parent in self.nodes:
                    self.nodes[parent]["children"].add(h)
                added += 1
                self._evict_if_needed()
            parent = h
        computed = len(tokens) - hits
        return hits, computed, added

requests = [
    ("R1", [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 21, 22]),
    ("R2", [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 31, 32, 33]),
    ("R3", [1, 2, 3, 4, 5, 6, 7, 8, 99, 100, 101, 102]),
    ("R4", [9, 9, 9, 9, 5, 6, 7, 8, 10, 11, 12, 13]),
]

print("--- Unbounded cache ---")
cache = PrefixCache(capacity=None)
total_prompt = total_hits = total_added = 0
for name, toks in requests:
    hits, comp, added = cache.process(name, toks)
    total_prompt += len(toks)
    total_hits += hits
    total_added += added
    print(f"{name}: prompt={len(toks)}, hits={hits}, computed={comp}, new_blocks={added}")

print("totals: prompt", total_prompt, "hits", total_hits,
      "computed", total_prompt - total_hits, "blocks", total_added)
print("hit rate %:", round(total_hits / total_prompt * 100, 1))
print("R2 reduction %:", round(12 / 15 * 100, 1))

print("\n--- Bounded cache (capacity = 5 blocks, leaf-first LRU) ---")
bounded = PrefixCache(capacity=5)
for name, toks in requests:
    hits, comp, added = bounded.process(name, toks)
    print(f"{name}: hits={hits}, blocks_stored={len(bounded.nodes)}")
```

The unbounded run prints 53 prompt tokens, 20 hit tokens, 33 computed tokens, 7 distinct blocks and a 37.7 percent hit rate. The bounded run evicts two leaves during R4 (`b2` first, then `b3`) and finishes with 5 blocks stored.

## Where this shows up in LLMs

Automatic prefix caching turns multi-turn chat, shared agent system prompts and repeated document queries into cheap incremental prefills. One practical pitfall is cache busting: putting a live timestamp or user ID at the start of a system prompt changes block 0 on every call and drops the hit rate to zero. Place dynamic fields at the end of the prompt.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does prefix caching hash the parent block's hash together with the current block's token IDs?",
      "options": [
        "Because causal attention makes a block's KV values depend on all earlier tokens",
        "To compress the KV vectors by half",
        "To sort blocks alphabetically",
        "So partial blocks can share memory with full blocks"
      ],
      "answer": 0,
      "explain": "Identical tokens produce different KV vectors if the preceding context differs. Chaining the parent hash guarantees a hit only when the full prefix matches from token zero."
    },
    {
      "q": "In the worked example, why does R4 get 0 cache hits even though it contains the blocks (5, 6, 7, 8) and (10, 11, 12, 13)?",
      "options": [
        "R4 is shorter than 16 tokens",
        "Its first block (9, 9, 9, 9) differs, changing every downstream hash in the chain",
        "The cache was cleared after R3",
        "Block size changed to 8 tokens"
      ],
      "answer": 1,
      "explain": "R4 breaks the prefix chain at block 0, so its hashes for blocks 1 and 2 do not match the cached entries created by R1."
    },
    {
      "q": "In the bounded cache of 5 blocks, which leaf is evicted first during R4?",
      "options": [
        "b0, because it was inserted first",
        "b1, because it has two children",
        "b2, because it is the least recently used leaf",
        "b3, because it belongs to R3"
      ],
      "answer": 2,
      "explain": "Leaf-first LRU only evicts blocks with no children. Between leaves b2 (last used by R2) and b3 (last used by R3), b2 is older and gets evicted first."
    },
    {
      "q": "Which prompt change will silently destroy prefix caching hit rate in production?",
      "options": [
        "Moving the user's question to the end of the prompt",
        "Keeping tool definitions in a fixed order",
        "Using a larger KV cache pool",
        "Putting the current timestamp at the very beginning of the system prompt"
      ],
      "answer": 3,
      "explain": "A changing timestamp at position 0 alters block 0's hash on every request, invalidating every downstream block in the hash chain."
    }
  ]
}
```
