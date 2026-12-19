---
title: "Grouped-query attention and the KV budget"
summary: "Grouped-query attention lets several query heads share one key and value head, which cuts the KV cache that every generated token must keep in memory."
---

Generating text one token at a time means the model re-reads everything it has already seen. To avoid recomputing keys and values for each old token, the model stores them in a cache. For a long conversation this cache can grow larger than the model weights, and the bottleneck becomes memory, not arithmetic. Grouped-query attention (GQA) is a design that shrinks this cache by letting several query heads share one key and value head.

The diagram shows the idea with 8 query heads. In grouped-query attention, the eight query heads split into two groups of four, and each group reads from one shared key and value head. Only the two shared heads go into the cache.

```mermaid
flowchart LR
    A["Query heads Q1 to Q4"] --> K1["KV head 1, cached"]
    B["Query heads Q5 to Q8"] --> K2["KV head 2, cached"]
    K1 --> C["Attention output for Q1 to Q4"]
    K2 --> D["Attention output for Q5 to Q8"]
```

## Where the memory goes

In multi-head attention (MHA), every query head has its own key head and value head. A model with 8 heads keeps 8 keys and 8 values for each token, at every layer. The keys and values for one token form that token's slice of the KV cache. The cache holds one slice per token, for every layer.

The cache size per token follows directly from the shape of the model:

$$
\text{bytes per token} = 2 \times L \times H_{kv} \times d_h \times b
$$

Here $L$ is the number of layers, $H_{kv}$ is the number of key-value heads, $d_h$ is the width of one head, and $b$ is the bytes per number. The factor 2 counts keys and values together. The formula uses $H_{kv}$, not the number of query heads, because the query heads are never stored. Only keys and values are cached.

## Three designs on one axis

Multi-query attention (MQA) is the extreme case, with a single key-value head shared by all query heads. It gives the smallest cache, but every query head must read the same keys and values, which can limit how much the heads can specialise.

Grouped-query attention sits between the two. The query heads are split into $G$ groups, and each group shares one key-value head. With $G$ equal to the number of query heads, GQA is MHA. With $G = 1$, it is MQA. The cache shrinks by the factor $H_{q} / G$, where $H_q$ is the number of query heads, because only $G$ key-value heads are stored.

The trade-off is quality against memory. Fewer key-value heads mean less memory per token and less data to move on each decoding step, but less independent information for the attention heads to use. The right point depends on the model and must be measured, not assumed.

## The worked example

This configuration is hypothetical. The numbers are illustrative and do not describe any particular published model. Take 32 layers, head width $d_h = 128$, 2 bytes per number (fp16), and 8 query heads.

- MHA with 8 key-value heads: $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$ bytes per token, which is 128 KiB.
- GQA with 2 key-value heads: $2 \times 32 \times 2 \times 128 \times 2 = 32{,}768$ bytes per token, which is 32 KiB.

The GQA cache is one quarter of the MHA cache, which matches the ratio of 8 query heads to 2 KV heads. At a context of 4,096 tokens, the MHA cache for one sequence is 512 MiB and the GQA cache is 128 MiB. Those are the memory figures that decide how many sequences fit on a GPU at once.

The code below reproduces these numbers and adds the MQA case with one key-value head.

```python
layers, head_dim, bytes_fp16 = 32, 128, 2
query_heads = 8

def kv_bytes_per_token(kv_heads):
    return 2 * layers * kv_heads * head_dim * bytes_fp16

for name, kv in [("MHA", 8), ("GQA", 2), ("MQA", 1)]:
    b = kv_bytes_per_token(kv)
    print(f"{name}: kv heads {kv}, {b} bytes/token = {b / 1024:.1f} KiB")

ctx = 4096
mha, gqa = kv_bytes_per_token(8), kv_bytes_per_token(2)
print("MHA cache at 4096 tokens:", round(mha * ctx / 2**20, 1), "MiB")
print("GQA cache at 4096 tokens:", round(gqa * ctx / 2**20, 1), "MiB")
print("ratio MHA / GQA:", mha / gqa)
print("query heads per KV head in GQA:", query_heads // 2)
```

## Why it helps during decoding

Each generated token reads the whole cache. When the cache is smaller, less memory traffic is needed per step, and the GPU spends less time waiting on memory. The saving also raises the number of sequences a server can hold, because each sequence needs less cache space. Both effects are why GQA became a common choice for serving large models, though speed gains depend on hardware and implementation.

## Where this shows up in LLMs

Many recent large language models use grouped-query attention or a close variant, since the KV cache is one of the largest serving costs for long contexts. When you read a model card, the key-value head count is the number to check next to the query head count, because it fixes the cache size per token.

```quiz
{
  "questions": [
    {
      "q": "Which quantity does the KV cache formula use instead of the number of query heads?",
      "options": [
        "The number of key-value heads",
        "The vocabulary size",
        "The number of query heads times the batch size",
        "The feed-forward width"
      ],
      "answer": 0,
      "explain": "Only keys and values are stored, so the formula counts key-value heads. Query heads are recomputed for each token and never cached."
    },
    {
      "q": "A hypothetical model has 8 query heads and 2 key-value heads, with 32 layers, width 128 and fp16. How many bytes per token does its cache use?",
      "options": [
        "131,072",
        "65,536",
        "32,768",
        "16,384"
      ],
      "answer": 2,
      "explain": "The formula gives 2 times 32 times 2 times 128 times 2, which is 32,768. The 131,072 value is the MHA answer with 8 KV heads, and 16,384 is the MQA answer with one KV head."
    },
    {
      "q": "What does grouped-query attention become if the number of groups equals the number of query heads?",
      "options": [
        "Multi-query attention",
        "Multi-head attention",
        "A recurrent network",
        "Sparse attention"
      ],
      "answer": 1,
      "explain": "Each group then holds one query head with its own key-value head, which is MHA. Setting the groups to one gives MQA, the opposite extreme."
    },
    {
      "q": "A model switches from 8 KV heads to 2 KV heads with everything else unchanged. Roughly how does its cache per token change?",
      "options": [
        "It doubles",
        "It stays the same",
        "It falls to one eighth",
        "It falls to about one quarter"
      ],
      "answer": 3,
      "explain": "The cache is proportional to the KV head count, so 2 out of 8 is one quarter. The one-eighth answer confuses the KV head count with the ratio of MQA, which would need 1 KV head."
    }
  ]
}
```
