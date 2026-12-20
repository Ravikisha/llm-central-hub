---
title: "Project: build a KV cache manager"
summary: "Build a paged KV cache manager with block tables, reference-counted prefix sharing, and atomic rollback, then measure slot waste against contiguous reservation."
---

Serving one prompt with a KV cache is simple: append keys and values to a growing array. Serving many prompts at once breaks that approach because you do not know each sequence's final length in advance. Reserving the maximum context length contiguously for every request wastes most of GPU memory on empty slots. A paged KV cache manager borrows virtual memory paging from operating systems: it splits the cache into fixed-size blocks and gives each request a block table mapping logical positions to physical blocks anywhere in the pool.

## What you will build

A pure-NumPy paged KV cache manager operating over a fixed pool of `num_blocks` physical blocks, each holding `block_size` token slots of dimension `head_dim`. It tracks free block IDs, per-request block tables, and reference counts so multiple requests with the exact same full prompt blocks share physical memory safely. It also supports token appends with automatic new-block allocation, defensive copy-on-write, atomic rollback when the pool runs out of blocks, exact logical KV reconstruction, and waste comparisons against contiguous reservation.

## The design

Each request owns a block table that translates logical block numbers (`0, 1, 2, ...`) into physical block indices inside a shared pool. Full immutable blocks are also indexed by their prefix chain and token tuple so later requests reuse them instead of copying keys and values.

```mermaid
flowchart LR
    R["request prompt tokens"] --> C["split into blocks of size B"]
    C --> H{"full block in prefix index?"}
    H -->|"yes"| S["reuse phys_id, ref_count + 1"]
    H -->|"no"| A["pop free block, write K and V"]
    S --> T["request block table"]
    A --> T
    T --> D["append token or read_kv"]
    D --> F["free_request: ref_count - 1"]
    F --> P["return phys_id if ref_count = 0"]
```

Separating logical order from physical placement removes external fragmentation completely. Any free block can serve any request, and internal waste is capped at fewer than `block_size` unused slots in each sequence's final tail block.

## Step by step

1. **Allocate the physical pool.** Create `k_pool` and `v_pool` arrays with shape `(num_blocks, block_size, head_dim)`. Initialize `free_blocks` to `[0, 1, ..., num_blocks - 1]`, plus empty dictionaries for `ref_counts`, `prefix_index`, `phys_to_key`, `block_tables`, and `seq_tokens`.
2. **Build prefix keys for full blocks.** Walk a prompt in steps of `block_size`. For each full block, form the chained key `(prev_key, chunk)` where `prev_key` identifies all preceding blocks and `chunk` is the tuple of token IDs in this block. Chaining guarantees two requests only share block `i` when blocks `0` through `i` all match identically. Partial tail blocks are never cached because they are still mutable.
3. **Share or allocate with atomic rollback.** If a full block key exists in `prefix_index`, increment `ref_counts[phys_id]` and append `phys_id` to the request's table. Otherwise pop a free block, copy its slice of `k_vecs` and `v_vecs` into the pool, and register full blocks in `prefix_index`. Wrap the loop in `try`/`except MemoryError` so a failed allocation releases every block it touched before re-raising.
4. **Append new tokens during decode.** Compute `logical_idx = pos // block_size` and `offset = pos % block_size`. When `logical_idx == len(table)`, allocate a new physical block. If a target tail block ever had `ref_counts[phys_id] > 1`, allocate a private copy first (copy-on-write) before writing. When `offset == block_size - 1`, register the newly completed block in `prefix_index`.
5. **Reconstruct and free safely.** `read_kv` gathers each physical block in logical table order into contiguous arrays for attention. `free_request` decrements `ref_counts` for every block in the table and returns a block to `free_blocks` (and clears its prefix-index entry) only when its count hits zero.
6. **Measure slot overhead.** Define internal waste as total unused slots inside allocated tail blocks:
   $$W_{\text{int}} = \sum_{r} \left(|T_r| \cdot B - L_r\right)$$
   Here $r$ runs over active requests, $|T_r|$ is the number of blocks in request $r$'s block table, $B$ is `block_size`, and $L_r$ is request $r$'s current token count.

## The worked example

Use an illustrative pool of `8` physical blocks with `block_size = 4`, `head_dim = 4`, and a contiguous baseline ceiling of `max_seq_len = 16` tokens per request. Both requests begin with the same 8-token system prompt `[10, 11, 12, 13, 14, 15, 16, 17]`, which fills exactly two blocks.

- **Request `r1` arrives (10 tokens).** It has 2 full prefix blocks plus `[20, 21]`. With an empty index, it gets `hits = 0`, block table `[0, 1, 2]`, and uses `3/8` blocks. Its tail block holds 2 tokens and 2 empty slots (`waste = 2`).
- **Request `r2` arrives (13 tokens).** It has the same 8-token prefix plus `[30, 31, 32, 33, 34]`. Both prefix blocks hit (`hits = 2`), so `r2` reuses blocks `0` and `1` and allocates only blocks `3` and `4`. Its table is `[0, 1, 3, 4]`. Reference counts become `{0: 2, 1: 2, 2: 1, 3: 1, 4: 1}`, total blocks used is `5/8`, and total internal tail waste is `5` (`2` in block 2 plus `3` in block 4).

Compare the physical token slots reserved for those `23` active logical tokens:

| Allocation policy | Physical slots used | Net delta vs 23 active tokens |
| --- | --- | --- |
| Contiguous (`max_seq_len = 16`) | 32 | +9 |
| Paged, no prefix sharing (7 blocks) | 28 | +5 |
| Paged, with prefix sharing (5 blocks) | 20 | -3 |

Prefix sharing actually stores `23` logical tokens inside `20` physical slots (`-3` net delta) because the 8 shared system-prompt tokens live in memory once rather than twice.

- **Decode 3 tokens on `r1`.** Tokens `22` and `23` fill block `2`, and token `24` opens block `5`. The table becomes `[0, 1, 2, 5]`, using `6/8` blocks with `[6, 7]` free.
- **Overflow test.** Request `r3` asks for 16 unshared tokens (4 blocks) when only `2` blocks are free. Allocation raises `MemoryError` and rolls back atomically, leaving `free_after = 2` with zero leaked blocks.
- **Free `r1`, then `r2`.** Freeing `r1` returns unique blocks `2` and `5` (`free = [6, 7, 2, 5]`), while shared blocks `0` and `1` drop from ref count `2` to `1` and stay intact for `r2` (`used = 4/8`). Freeing `r2` drops every remaining block to zero, restoring `used = 0/8` and `free = 8`.

## The code

Run the block below to execute the full lifecycle, verify exact non-contiguous K/V reconstruction, test atomic rollback, and confirm every assertion passes.

```python
import numpy as np


class PagedKVCacheManager:
    def __init__(self, num_blocks, block_size, head_dim):
        if num_blocks <= 0 or block_size <= 0 or head_dim <= 0:
            raise ValueError("num_blocks, block_size, and head_dim must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.head_dim = head_dim

        self.k_pool = np.zeros((num_blocks, block_size, head_dim), dtype=np.float32)
        self.v_pool = np.zeros((num_blocks, block_size, head_dim), dtype=np.float32)

        self.free_blocks = list(range(num_blocks))
        self.ref_counts = {}        # phys_id -> reference count
        self.prefix_index = {}      # (prev_key, block_tokens) -> phys_id
        self.phys_to_key = {}       # phys_id -> (prev_key, block_tokens)

        self.block_tables = {}      # req_id -> list[phys_id]
        self.seq_tokens = {}        # req_id -> list[int]

    @property
    def num_free(self):
        return len(self.free_blocks)

    @property
    def num_used(self):
        return self.num_blocks - len(self.free_blocks)

    def _alloc_block(self):
        if not self.free_blocks:
            raise MemoryError("KV cache pool exhausted")
        phys_id = self.free_blocks.pop(0)
        self.ref_counts[phys_id] = 1
        return phys_id

    def _release_block(self, phys_id):
        self.ref_counts[phys_id] -= 1
        if self.ref_counts[phys_id] == 0:
            del self.ref_counts[phys_id]
            key = self.phys_to_key.pop(phys_id, None)
            if key is not None:
                self.prefix_index.pop(key, None)
            self.free_blocks.append(phys_id)

    def allocate_request(self, req_id, prompt_tokens, k_vecs, v_vecs):
        if req_id in self.block_tables:
            raise ValueError(f"request {req_id} already allocated")
        n = len(prompt_tokens)
        if k_vecs.shape != (n, self.head_dim) or v_vecs.shape != (n, self.head_dim):
            raise ValueError("k_vecs and v_vecs must have shape (len(prompt_tokens), head_dim)")

        table = []
        prev_key = None
        shared_hits = 0

        try:
            for start in range(0, n, self.block_size):
                chunk = tuple(prompt_tokens[start : start + self.block_size])
                is_full = len(chunk) == self.block_size
                key = (prev_key, chunk) if is_full else None

                if is_full and key in self.prefix_index:
                    phys_id = self.prefix_index[key]
                    self.ref_counts[phys_id] += 1
                    table.append(phys_id)
                    shared_hits += 1
                else:
                    phys_id = self._alloc_block()
                    table.append(phys_id)
                    length = len(chunk)
                    self.k_pool[phys_id, :length] = k_vecs[start : start + length]
                    self.v_pool[phys_id, :length] = v_vecs[start : start + length]
                    if is_full:
                        self.prefix_index[key] = phys_id
                        self.phys_to_key[phys_id] = key
                prev_key = key
        except MemoryError:
            for phys_id in table:
                self._release_block(phys_id)
            raise

        self.block_tables[req_id] = table
        self.seq_tokens[req_id] = list(prompt_tokens)
        return shared_hits

    def append_token(self, req_id, token_id, k_vec, v_vec):
        table = self.block_tables[req_id]
        tokens = self.seq_tokens[req_id]
        pos = len(tokens)
        logical_idx = pos // self.block_size
        offset = pos % self.block_size

        if logical_idx == len(table):
            phys_id = self._alloc_block()
            table.append(phys_id)
        else:
            phys_id = table[logical_idx]
            if self.ref_counts[phys_id] > 1:
                new_phys = self._alloc_block()
                self.k_pool[new_phys, :offset] = self.k_pool[phys_id, :offset]
                self.v_pool[new_phys, :offset] = self.v_pool[phys_id, :offset]
                self._release_block(phys_id)
                table[logical_idx] = new_phys
                phys_id = new_phys

        self.k_pool[phys_id, offset] = k_vec
        self.v_pool[phys_id, offset] = v_vec
        tokens.append(token_id)

        if offset == self.block_size - 1:
            prev_key = None
            for b in range(logical_idx):
                start = b * self.block_size
                chunk = tuple(tokens[start : start + self.block_size])
                prev_key = (prev_key, chunk)
            start = logical_idx * self.block_size
            chunk = tuple(tokens[start : start + self.block_size])
            key = (prev_key, chunk)
            if key not in self.prefix_index:
                self.prefix_index[key] = phys_id
                self.phys_to_key[phys_id] = key

    def read_kv(self, req_id):
        table = self.block_tables[req_id]
        n = len(self.seq_tokens[req_id])
        k_out = np.zeros((n, self.head_dim), dtype=np.float32)
        v_out = np.zeros((n, self.head_dim), dtype=np.float32)
        for logical_idx, phys_id in enumerate(table):
            start = logical_idx * self.block_size
            count = min(self.block_size, n - start)
            k_out[start : start + count] = self.k_pool[phys_id, :count]
            v_out[start : start + count] = self.v_pool[phys_id, :count]
        return k_out, v_out

    def free_request(self, req_id):
        table = self.block_tables.pop(req_id)
        self.seq_tokens.pop(req_id)
        for phys_id in table:
            self._release_block(phys_id)

    def internal_waste(self):
        return sum(
            len(table) * self.block_size - len(self.seq_tokens[req_id])
            for req_id, table in self.block_tables.items()
        )


rng = np.random.default_rng(0)
NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM, MAX_SEQ = 8, 4, 4, 16
mgr = PagedKVCacheManager(NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM)

shared_prefix = [10, 11, 12, 13, 14, 15, 16, 17]
kp = rng.normal(0, 1, (len(shared_prefix), HEAD_DIM)).astype(np.float32)
vp = rng.normal(0, 1, (len(shared_prefix), HEAD_DIM)).astype(np.float32)

p1 = shared_prefix + [20, 21]
k1 = np.vstack([kp, rng.normal(0, 1, (2, HEAD_DIM)).astype(np.float32)])
v1 = np.vstack([vp, rng.normal(0, 1, (2, HEAD_DIM)).astype(np.float32)])

p2 = shared_prefix + [30, 31, 32, 33, 34]
k2 = np.vstack([kp, rng.normal(0, 1, (5, HEAD_DIM)).astype(np.float32)])
v2 = np.vstack([vp, rng.normal(0, 1, (5, HEAD_DIM)).astype(np.float32)])

hits1 = mgr.allocate_request("r1", p1, k1, v1)
print(f"after r1: hits={hits1}, table={mgr.block_tables['r1']}, used={mgr.num_used}/{NUM_BLOCKS}, waste={mgr.internal_waste()}")

hits2 = mgr.allocate_request("r2", p2, k2, v2)
print(f"after r2: hits={hits2}, table={mgr.block_tables['r2']}, used={mgr.num_used}/{NUM_BLOCKS}, waste={mgr.internal_waste()}")
print(f"ref_counts={mgr.ref_counts}")

active_tokens = len(p1) + len(p2)
contiguous_slots = 2 * MAX_SEQ
paged_no_share_slots = ((len(p1) + BLOCK_SIZE - 1) // BLOCK_SIZE + (len(p2) + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
paged_shared_slots = mgr.num_used * BLOCK_SIZE
print(f"slots: active={active_tokens}, contiguous={contiguous_slots}, paged_no_share={paged_no_share_slots}, paged_shared={paged_shared_slots}")
print(f"net delta vs active: contiguous={contiguous_slots - active_tokens}, paged_no_share={paged_no_share_slots - active_tokens}, paged_shared={paged_shared_slots - active_tokens}")

extra_k = rng.normal(0, 1, (3, HEAD_DIM)).astype(np.float32)
extra_v = rng.normal(0, 1, (3, HEAD_DIM)).astype(np.float32)
for i, tok in enumerate([22, 23, 24]):
    mgr.append_token("r1", tok, extra_k[i], extra_v[i])
print(f"after r1 decode 3: table={mgr.block_tables['r1']}, used={mgr.num_used}/{NUM_BLOCKS}, free={mgr.free_blocks}")

k1_full = np.vstack([k1, extra_k])
v1_full = np.vstack([v1, extra_v])
k1_read, v1_read = mgr.read_kv("r1")
k2_read, v2_read = mgr.read_kv("r2")

# Overflow test: 16 unshared tokens need 4 blocks when only 2 blocks are free
p3 = [90 + i for i in range(16)]
k3 = rng.normal(0, 1, (16, HEAD_DIM)).astype(np.float32)
v3 = rng.normal(0, 1, (16, HEAD_DIM)).astype(np.float32)
free_before = mgr.num_free
oom_caught = False
try:
    mgr.allocate_request("r3", p3, k3, v3)
except MemoryError:
    oom_caught = True
print(f"overflow rollback: oom_caught={oom_caught}, free_before={free_before}, free_after={mgr.num_free}")

mgr.free_request("r1")
print(f"after freeing r1: used={mgr.num_used}/{NUM_BLOCKS}, free={mgr.free_blocks}, ref_counts={mgr.ref_counts}")
k2_after, v2_after = mgr.read_kv("r2")

mgr.free_request("r2")
print(f"after freeing r2: used={mgr.num_used}/{NUM_BLOCKS}, free={mgr.num_free}")

assert hits1 == 0 and hits2 == 2
assert mgr.num_used == 0 and mgr.num_free == NUM_BLOCKS
assert mgr.ref_counts == {} and mgr.prefix_index == {}
assert np.allclose(k1_read, k1_full) and np.allclose(v1_read, v1_full)
assert np.allclose(k2_read, k2) and np.allclose(v2_read, v2)
assert np.allclose(k2_after, k2) and np.allclose(v2_after, v2)
assert oom_caught and free_before == 2
assert contiguous_slots == 32 and paged_no_share_slots == 28 and paged_shared_slots == 20
print("all tests passed")
```

## Extend it

1. Add a separate prefix-eviction cache (LRU list) so blocks with `ref_counts == 0` can stay cached until a new allocation needs the physical slot, enabling prefix reuse across sequential requests.
2. Expand `k_pool` and `v_pool` to include a `num_layers` dimension so one block table manages every transformer layer of a request together.
3. Add a preemption method that evicts the lowest-priority active request to reclaim blocks and lets `r3` succeed instead of raising `MemoryError`.

## Where this shows up in LLMs

Production LLM serving engines allocate KV memory in fixed-size pages so concurrent prompts of wildly different lengths can share a single GPU memory pool without wasting reserved gaps. Reference-counted prefix sharing cuts both memory use and prefill compute whenever requests share system prompts, tool definitions, or few-shot examples.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does the prefix index key chain each block with prev_key instead of hashing the block's tokens alone?",
      "options": [
        "Because Python dictionaries only accept nested tuples",
        "Because attention keys and values depend on all earlier tokens, so identical later tokens after a different prefix cannot share cached KV vectors",
        "To make partial tail blocks immutable",
        "To keep block IDs sorted in ascending order"
      ],
      "answer": 1,
      "explain": "Causal attention makes each token's key and value depend on its entire prefix. Matching only the current 4 tokens without matching earlier blocks would serve wrong cached vectors."
    },
    {
      "q": "In the worked example after r1 and r2 are allocated, how many physical blocks are used and what happens when r1 is freed?",
      "options": [
        "7 blocks used; freeing r1 returns all 3 of its blocks",
        "5 blocks used; freeing r1 returns blocks 0, 1, 2, and 5",
        "5 blocks used (6 after r1 decodes 3 tokens); freeing r1 returns blocks 2 and 5 while keeping shared blocks 0 and 1 alive for r2",
        "8 blocks used; freeing r1 resets the prefix index completely"
      ],
      "answer": 2,
      "explain": "Shared blocks 0 and 1 start at reference count 2 after r2 arrives. Freeing r1 decrements them to 1 so r2 stays valid, and only r1's private blocks 2 and 5 return to the free list."
    },
    {
      "q": "How does atomic rollback protect the cache manager during the overflow test for r3?",
      "options": [
        "It releases the blocks r3 already claimed before re-raising MemoryError, so no blocks leak",
        "It doubles num_blocks automatically on overflow",
        "It silently truncates r3 to fit the remaining 2 blocks",
        "It deletes r2's prefix blocks without checking reference counts"
      ],
      "answer": 0,
      "explain": "Without the except handler releasing table entries, r3 would claim the last 2 free blocks before failing on the 3rd, leaving the pool permanently stuck at zero free blocks."
    },
    {
      "q": "What caps internal fragmentation in a paged KV cache with block size B (without prefix sharing)?",
      "options": [
        "At most B slots per token",
        "At most max_seq_len slots per request",
        "Exactly zero slots for every sequence",
        "At most B - 1 unused slots per active request"
      ],
      "answer": 3,
      "explain": "Every full block holds B tokens with zero waste. Only the final tail block can be partially empty, and it always contains at least 1 token, leaving at most B - 1 unused slots."
    }
  ]
}
```
