---
title: "Paged attention and KV memory"
summary: "Paged attention splits the KV cache into small blocks allocated on demand, avoiding wasted GPU memory."
---

A server that reserves one long, unbroken cache for every request runs out of memory long before it runs out of compute. Most of each reservation sits empty, and the empty space cannot be lent to a request that needs it. The fix borrows an old idea from operating systems: cut the memory into small pieces and give out only the pieces in use.

Read the picture first. Each request has a block table, a short list that says which physical blocks hold its tokens. Two requests can point at the same block.

```mermaid
flowchart LR
  TA["Block table, request A"] --> P0["Physical block 0: tokens 0 to 9"]
  TB["Block table, request B"] --> P1["Physical block 1: tokens 0 to 15"]
  TB --> P2["Physical block 2: tokens 16 to 31"]
  TB --> P3["Physical block 3: tokens 32 to 36"]
  TD["Block table, request D"] --> P1
  TD --> P2
  TD --> P5["Physical block 5: tokens 32 to 34"]
```

## The KV cache and its waste

During decoding, the model stores a key and a value vector for every earlier token in every layer. This **KV cache** is read again at each new step, so it must stay in GPU memory until the request finishes. Its size grows with the length of the sequence.

Servers do not know how long an answer will be, so the simple allocator reserves the maximum length up front. A request that ends after 10 tokens still holds space for 64. That leftover space is **internal fragmentation**: memory inside a reserved region that nobody uses. Reserved regions of different sizes also leave awkward gaps between them, which is **external fragmentation**. Both waste memory that could serve more requests.

## Blocks and block tables

Paged allocation cuts the cache into fixed-size **blocks**, each holding a set number of tokens, such as 16. A request receives blocks only as it grows. Token number $t$ lives in logical block $\lfloor t / 16 \rfloor$, at offset $t \bmod 16$ inside that block. The **block table** maps each logical block index to a physical block somewhere in GPU memory. The physical blocks do not need to sit next to each other, and the attention kernel reads through the table to find them.

This is the central idea of *Efficient Memory Management for Large Language Model Serving with PagedAttention* (2023) by Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang and Ion Stoica, the paper that introduced paged attention in the vLLM serving system. The name borrows from virtual memory in operating systems, where a page table does the same job for programs.

## Internal fragmentation, now small

Blocks remove most of the waste, but the last block of a sequence is usually partly full. If the block size is $B$ and a sequence has $L$ tokens, the unused slots are the empty part of the last block. That is at most $B - 1$ slots per request, however long the request is. With $B = 16$, no request wastes more than 15 slots.

## Prefix sharing

Block tables bring a useful side effect. Two requests that begin with the same system prompt can point their first logical blocks at the same physical blocks. Nothing is copied, so the shared prefix is stored once. If one request later changes a shared block, the server copies that block first, a step called copy-on-write. Prefix sharing is a consequence of the indirection, not a separate feature.

## The worked example

Three requests have 10, 37 and 4 tokens. The block size is $B = 16$. For the naive allocator, assume the server reserves room for a 64-token maximum per request.

- **Naive allocator.** Reserved: $3 \times 64 = 192$ slots. Used: $10 + 37 + 4 = 51$ slots. Wasted: $192 - 51 = 141$ slots. Utilisation: $51 / 192 = 26.6$ percent.
- **Paged allocator.** Blocks needed: $\lceil 10/16 \rceil = 1$, $\lceil 37/16 \rceil = 3$, $\lceil 4/16 \rceil = 1$. That is 5 blocks, so 80 slots are reserved. Used: still 51. Wasted: $80 - 51 = 29$ slots, all inside last blocks. Request A wastes 6, request B wastes 11 and request C wastes 12. Utilisation: $51 / 80 = 63.7$ percent.

The paged figure is not 100 percent, because each last block is partly empty. But the waste fell from 141 slots to 29, and the freed memory can now hold more requests. Request D, which shares the first two blocks of request B, needs only one new block.

## Code

```python
import math

BLOCK = 16          # tokens per block
MAX_LEN = 64        # longest context the naive allocator reserves for
lengths = {"A": 10, "B": 37, "C": 4}

# Naive allocator: reserve MAX_LEN slots per request up front
naive_reserved = len(lengths) * MAX_LEN
used = sum(lengths.values())
print("naive: reserved", naive_reserved, "used", used,
      "wasted", naive_reserved - used,
      "utilisation", round(used / naive_reserved * 100, 1), "percent")

# Paged allocator: blocks handed out on demand, one block table per request
free_blocks = list(range(20))
block_table = {}
for name, n in lengths.items():
    needed = math.ceil(n / BLOCK)
    block_table[name] = [free_blocks.pop(0) for _ in range(needed)]
paged_reserved = sum(len(t) for t in block_table.values()) * BLOCK
print("paged: reserved", paged_reserved, "used", used,
      "wasted", paged_reserved - used,
      "utilisation", round(used / paged_reserved * 100, 1), "percent")
for name, table in block_table.items():
    last_fill = (lengths[name] - 1) % BLOCK + 1
    print("request", name, "block table", table, "last block holds", last_fill, "of", BLOCK)

# Prefix sharing: request D repeats the first 32 tokens of request B
shared = block_table["B"][:2]          # physical blocks reused, not copied
d_table = shared + [free_blocks.pop(0)]
print("request D block table", d_table, "shares blocks", shared)
```

Expected output: naive reserved 192, used 51, wasted 141, utilisation 26.6 percent. Paged reserved 80, wasted 29, utilisation 63.7 percent. Request A has block table [0] with 10 of 16 slots used. Request B has [1, 2, 3] with 5 of 16 in its last block. Request C has [4] with 4 of 16. Request D has [1, 2, 5] and shares blocks [1, 2].

## Where this shows up in LLMs

Modern serving engines allocate the KV cache in blocks, usually with a free list and a block table per sequence. The number of free blocks is the real capacity limit for a server, and it is why the batch size from the scheduling lesson is set by cache memory. Prefix sharing is what makes repeated system prompts and shared few-shot examples cheap to serve.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does the naive allocator waste so much memory in the worked example?",
      "options": [
        "It stores the weights twice",
        "It reserves 64 slots for every request, even when the request uses 4 or 10",
        "It refuses to store tokens past position 16",
        "It shares blocks between unrelated requests"
      ],
      "answer": 1,
      "explain": "Every request holds a full maximum-length reservation, so the unused tail is wasted. The weights are not part of the KV cache, and sharing blocks is what the paged allocator does on purpose."
    },
    {
      "q": "With block size 16, request B has 37 tokens. How many slots of its last block are empty?",
      "options": [
        "0",
        "5",
        "11",
        "16"
      ],
      "answer": 2,
      "explain": "Three blocks hold 48 slots and 37 are used, so 11 are empty. The 5 is the number of tokens in the last block, not the empty count, and 16 would be an empty block that is never allocated."
    },
    {
      "q": "Two requests share the same first 32 tokens with block size 16. What does the paged allocator do with those tokens?",
      "options": [
        "Stores one set of blocks that both block tables point to",
        "Stores two full copies, one per request",
        "Drops the shared tokens and recomputes them at each step",
        "Moves the tokens into the weights"
      ],
      "answer": 0,
      "explain": "Block tables are pointers, so two requests can reference the same physical blocks. Copy-on-write copies a block only if one request changes it later."
    },
    {
      "q": "Why is internal fragmentation bounded in a paged cache but not in the naive one?",
      "options": [
        "Paged blocks never hold any tokens",
        "The naive cache has no block size at all",
        "Paged caches store only the last token",
        "A paged request wastes at most one partly filled block, while the naive one can waste nearly its whole maximum length"
      ],
      "answer": 3,
      "explain": "A paged request wastes at most B minus 1 slots in its last block. The naive reservation wastes everything above the actual length, which can be most of the maximum."
    }
  ]
}
```
