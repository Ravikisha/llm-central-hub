---
title: "AI storage and model artifacts"
summary: "Model weights, datasets, metadata, and checkpoints belong on different storage tiers. Precision and sharding determine how fast systems move and serve them."
---

An AI product reads and writes very different kinds of data: multi-gigabyte model weight files, columnar document shards, small relational records tracking lineage, and fast indexes for live search. Putting all of them in a single database slows down both training and serving. Choosing the right storage tier and artifact layout keeps deployments reproducible and predictable.

Drag left and right across the sketch below to change the model parameter count from 1 billion to 70 billion. Watch how the four numeric precisions scale in gigabytes and how many 5 GB shards a BF16 release requires.

```p5
// @title Model weight size by precision
// @height 340
// @caption Drag left and right to change model size from 1B to 70B parameters.
function sketch(p, size) {
  var paramsB = 7;
  var precisions = [
    { name: "FP32 (32 bits)", bits: 32, col: [110, 118, 129] },
    { name: "BF16 (16 bits)", bits: 16, col: [36, 70, 216] },
    { name: "INT8 (8 bits)", bits: 8, col: [14, 140, 122] },
    { name: "INT4 (4 bits)", bits: 4, col: [255, 79, 31] }
  ];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    paramsB = Math.round(p.constrain(p.map(p.mouseX, 120, p.width - 40, 1, 70), 1, 70));
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 132, R = p.width - 96, T = 52, B = p.height - 62;
    var maxGB = 280;
    function X(gb) { return L + Math.min(1, gb / maxGB) * (R - L); }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) {
      var gx = X(g * 70);
      p.line(gx, T, gx, B);
    }
    var rowH = (B - T) / precisions.length;
    var bf16GB = paramsB * 2;
    for (var i = 0; i < precisions.length; i++) {
      var pr = precisions[i];
      var gb = paramsB * pr.bits / 8;
      var y = T + i * rowH + rowH * 0.5;
      p.noStroke();
      p.fill(20, 24, 31);
      p.textSize(13);
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(pr.name, L - 12, y);
      p.fill(pr.col[0], pr.col[1], pr.col[2]);
      var bw = Math.max(3, X(gb) - L);
      p.rect(L, y - 12, bw, 24, 3);
      p.fill(110, 118, 129);
      p.textAlign(p.LEFT, p.CENTER);
      p.text(gb.toFixed(1) + " GB", L + bw + 8, y);
    }
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Parameters: " + paramsB + "B", L, 18);
    p.fill(36, 70, 216);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("BF16 shards (5 GB cap): " + Math.ceil(bf16GB / 5), R + 76, 18);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (var k = 0; k <= 4; k++) {
      p.text((k * 70) + " GB", X(k * 70), B + 8);
    }
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("1 GB/s download time (BF16): " + bf16GB.toFixed(1) + " s", L, p.height - 28);
  };
}
```

## The idea

Most production AI stacks separate storage into four tiers, each matched to its access pattern:

- **Object storage.** Stores large, immutable binary blobs: model weight shards, training checkpoints, raw documents, and columnar dataset files (such as Parquet). You pay less per gigabyte and read sequentially at high throughput, without mutating bytes in place.
- **Metadata store.** Usually a relational database holding small, structured facts: dataset versions, prompt templates, evaluation scores, user permissions, and pointers (URIs plus SHA-256 digests) into object storage.
- **Serving indexes.** Search engines, keyword inverted indexes, and approximate nearest-neighbor vector indexes that stay warm in memory or fast solid-state drives (SSD) to answer queries in milliseconds.
- **Local scratch and cache.** Ephemeral disk or memory on compute nodes for caching downloaded weights and temporary preprocessing files.

Model artifacts require one more discipline: **immutability and content addressing**. Saving weights to a mutable path such as `model_latest.bin` destroys reproducibility, because a rollback or audit cannot tell which exact bytes answered yesterday's request. Instead, registries store artifacts under immutable digests or version IDs alongside a manifest listing the weights, tokenizer files, configuration JSON, and quantization metadata. Large weight files are also split into fixed-size **shards** so interrupted downloads resume one shard at a time and loaders can stream shards in parallel.

For weight serialization, modern ecosystems avoid arbitrary code-execution formats like Python `pickle` when distributing untrusted weights. Tensor-only binary formats store raw tensor data plus a small JSON header, allowing safe loading and memory mapping without executing code.

## The formula

For a model with $P$ parameters stored at $b$ bits per parameter (excluding minor header bytes), the raw weight size $S$ in bytes is:

$$
S = \frac{P \cdot b}{8}
$$

Here $P$ is the parameter count, $b$ is the bit width (for example $32$ for FP32, $16$ for BF16 or FP16, $8$ for INT8, or $4$ for INT4), and dividing by $8$ converts bits to bytes. Note the unit convention: decimal gigabytes divide by $10^9$ bytes, while binary gibibytes (GiB) divide by $2^{30} = 1{,}073{,}741{,}824$ bytes. Cloud billing and networking speeds usually quote decimal units, while operating systems and GPU memory tools often report binary GiB.

To split a model of size $G$ (in GB) into shards no larger than $C$ GB, the shard count is $\lceil G / C \rceil$, where the ceiling brackets round up to the next whole shard.

## The worked example

Take an illustrative 7-billion-parameter model ($P = 7 \times 10^9$). Compare its raw weight footprint across four precisions, using a 5 GB shard limit and an illustrative network download speed of 1 GB/s (8 Gbps):

| Precision | Bits per param | Bytes | Size (GB) | Size (GiB) | 5 GB shards | Download time (s) |
|---|---|---|---|---|---|---|
| FP32 | 32 | 28,000,000,000 | 28.0 | 26.08 | 6 | 28.0 |
| BF16 | 16 | 14,000,000,000 | 14.0 | 13.04 | 3 | 14.0 |
| INT8 | 8 | 7,000,000,000 | 7.0 | 6.52 | 2 | 7.0 |
| INT4 | 4 | 3,500,000,000 | 3.5 | 3.26 | 1 | 3.5 |

Notice how each halving of precision cuts both storage and network transfer time in half. A BF16 serving release weighs 14.0 GB (13.04 GiB) and splits into 3 shards (two 5 GB shards and one 4 GB shard). Moving to INT4 drops it to 3.5 GB (3.26 GiB), a single shard that downloads in 3.5 seconds.

Training checkpoints are much larger than inference weights. In standard mixed-precision training with AdamW, each parameter typically stores 2 bytes for BF16 weights, 2 bytes for BF16 gradients, 4 bytes for FP32 master weights, and 8 bytes for two FP32 optimizer moment estimates ($m$ and $v$), totaling 16 bytes per parameter. For 7B parameters, one checkpoint holds $7 \times 10^9 \times 16 = 112.0$ GB (104.31 GiB), which is 8.0 times larger than the BF16 inference weights alone.

Finally, a complete serving bundle might list three artifacts in its manifest: BF16 weights (14.0 GB), a tokenizer file (0.01 GB), and a RAG embedding Parquet shard (2.49 GB), totaling 16.5 GB and downloading in 16.5 seconds at 1 GB/s.

## Code

This Python block reproduces every byte count, shard count, checkpoint size, and transfer time.

```python
import math

params = 7_000_000_000
formats = [("FP32", 32), ("BF16", 16), ("INT8", 8), ("INT4", 4)]
shard_limit_gb = 5.0
link_bytes_per_sec = 1_000_000_000  # 1 GB/s illustrative

for name, bits in formats:
    total_bytes = params * bits // 8
    gb = total_bytes / 1e9
    gib = total_bytes / (1024 ** 3)
    shards = math.ceil(gb / shard_limit_gb)
    dl_sec = total_bytes / link_bytes_per_sec
    print(f"{name}: bytes={total_bytes}, GB={round(gb, 2)}, GiB={round(gib, 2)}, shards={shards}, dl_s={round(dl_sec, 1)}")

# Mixed-precision AdamW checkpoint: 2B weights + 2B grads + 4B master + 4B m + 4B v
train_bpp = 2 + 2 + 4 + 4 + 4
ckpt_bytes = params * train_bpp
print("train_ckpt_bytes_per_param:", train_bpp)
print("train_ckpt_GB:", round(ckpt_bytes / 1e9, 2), "train_ckpt_GiB:", round(ckpt_bytes / (1024 ** 3), 2))
print("train_vs_bf16_ratio:", round(ckpt_bytes / (params * 2), 1))

manifest = [("weights-bf16", 14.0), ("tokenizer-json", 0.01), ("rag-embeddings-parquet", 2.49)]
bundle_gb = sum(sz for _, sz in manifest)
print("bundle_GB:", round(bundle_gb, 2), "bundle_dl_s:", round(bundle_gb / (link_bytes_per_sec / 1e9), 2))
```

## Where this shows up in LLMs

Open-weight model repositories publish sharded tensor-only weight files alongside config and tokenizer manifests so serving engines can verify digests and stream shards in parallel. Distributed training jobs write multi-terabyte checkpoints asynchronously to object storage while keeping recent runs referenced in a metadata catalog. In RAG products, keeping raw documents and columnar embedding backups in object storage lets teams rebuild a vector index cleanly whenever they swap embedding models.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why should model weights be saved under immutable digests or version IDs rather than overwriting 'model_latest.bin'?",
      "options": [
        "Object stores cannot overwrite files larger than 1 GB",
        "Immutable references keep deployments reproducible and allow safe rollbacks and audits",
        "Immutable files require half as many bits per parameter",
        "Tokenizers only load files named with SHA-256 strings"
      ],
      "answer": 1,
      "explain": "Overwriting a single mutable path destroys the link between a past prediction and the exact weights that generated it."
    },
    {
      "q": "In the worked example, why is a 7B mixed-precision AdamW checkpoint 112.0 GB instead of 14.0 GB?",
      "options": [
        "Because object stores automatically duplicate every file eight times",
        "Because Parquet headers add 98 GB of metadata",
        "Because decimal GB is eight times smaller than binary GiB",
        "Because training stores gradients, FP32 master weights, and two FP32 optimizer states alongside BF16 weights"
      ],
      "answer": 3,
      "explain": "Counting BF16 weights (2 B), BF16 grads (2 B), FP32 master weights (4 B), and AdamW moments m and v (8 B) yields 16 bytes per parameter, which is 8 times the 2 bytes per parameter needed for BF16 inference."
    },
    {
      "q": "Using the 5 GB shard limit in the worked example, how many shards does a 7B BF16 weight file need?",
      "options": [
        "3 shards",
        "2 shards",
        "4 shards",
        "1 shard"
      ],
      "answer": 0,
      "explain": "14.0 GB divided by 5.0 GB is 2.8, and rounding up with the ceiling function gives 3 shards (5 GB, 5 GB, and 4 GB)."
    },
    {
      "q": "Which storage tier best fits dataset version history, evaluation metrics, and pointers to object storage blobs?",
      "options": [
        "GPU local scratch memory",
        "Unindexed log files inside the container image",
        "A relational metadata store",
        "An in-memory embedding cache"
      ],
      "answer": 2,
      "explain": "Small, structured records that need queries, joins, and transactions belong in a relational metadata database, while large immutable blobs belong in object storage."
    }
  ]
}
```
