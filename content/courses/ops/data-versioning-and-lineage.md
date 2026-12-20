---
title: "Data versioning and lineage"
summary: "Hash every file, record them in a manifest, and connect datasets to models in a lineage graph so changes never slip past unnoticed."
---

A training run can fail to reproduce even when the code and random seed stay the same. Often someone filtered a file, replaced a prompt template, or appended rows under the old filename `dataset-v2`. Data versioning fixes this by identifying data from its exact bytes instead of its filename, and lineage records every step connecting source files to finished models.

Read the diagram from left to right. Raw inputs are cleaned into versioned files, frozen inside a manifest, and linked forward to the training run, model checkpoint and evaluation report that depend on them.

```mermaid
flowchart LR
    R["Raw sources"] --> C["Cleaning script"]
    C --> F1["train.jsonl"]
    C --> F2["val.jsonl"]
    C --> F3["prompts.txt"]
    F1 --> M["Dataset manifest (hashes)"]
    F2 --> M
    F3 --> M
    M --> T["Training run"]
    T --> K["Model checkpoint"]
    K --> E["Eval report"]
```

## Content hashes and dataset manifests

A filename is a label you can overwrite, and a timestamp changes whenever a file is copied. Neither proves that two copies hold the same bytes. A content hash does. A cryptographic hash function such as SHA-256 reads any sequence of bytes and produces a fixed-length digest of 256 bits, normally written as 64 hexadecimal characters.

Two properties make SHA-256 useful for datasets. First, it is deterministic: identical bytes always give the exact same digest. Second, it is sensitive to change: flipping a single bit anywhere in a file produces an unrelated digest. In practice, if two files share a SHA-256 digest, you can treat their contents as identical.

A dataset rarely consists of one file. A dataset manifest is a small structured file (often JSON) that lists every file path in the dataset alongside its byte size and SHA-256 digest. To give the whole dataset a single identifier, you serialise the manifest in a canonical order (sorted keys, fixed spacing) and hash the manifest itself. Sorting keys matters because reordering fields in JSON changes the raw bytes even when the meaning is unchanged, which would create a false version mismatch.

Content hashing also saves storage. In a content-addressed store, each unique file blob is saved once under its own hash. When a new dataset version edits one file and leaves the others untouched, the new manifest points to the existing blobs for the unchanged files and stores only the edited bytes.

## Lineage graphs

A dataset manifest tells you what a dataset contains, while a lineage graph tells you where it came from and where it went. It is a directed acyclic graph whose nodes are artifacts (raw files, manifests, checkpoints, evaluation reports) and jobs (cleaning scripts, training runs). Edges point from inputs to outputs.

Lineage answers two operational questions fast. Backward lineage traces from a model back to its inputs: if a production model starts behaving strangely, you walk backward to see the exact manifest, prompt file and cleaning commit that produced it. Forward lineage traces from a source forward to its outputs: if a legal or privacy request requires removing a source document, you walk forward to find every manifest and model built from it that needs retraining.

## The worked example

Consider a tiny illustrative dataset called `support-eval` made of three ASCII files: `train.jsonl`, `val.jsonl` and `prompts.txt`. Version 1 contains a short prompt saying `"Be brief.\n"`. Version 2 edits that single word in place to `"Be clear.\n"`, leaving the other two files untouched.

| File | Version 1 bytes | Version 2 bytes | Changed? |
|---|---|---|---|
| `train.jsonl` | 33 | 33 | No |
| `val.jsonl` | 13 | 13 | No |
| `prompts.txt` | 10 | 10 | Yes |
| Total | 56 | 56 | Manifest differs |

Notice that every file keeps the exact same byte count between versions: `prompts.txt` is 10 bytes in both v1 and v2, and the total dataset stays 56 bytes. A check based only on filenames or file sizes would miss the edit completely.

When you hash the three files with SHA-256, `train.jsonl` and `val.jsonl` keep identical digests, while `prompts.txt` gets a completely new digest. Because the manifest includes every file's digest, the combined manifest hash also changes. Run the Python block below to see the exact SHA-256 prefixes produced for each file.

The storage math shows the benefit of deduplication. Saving both versions naively stores $56 + 56 = 112$ bytes. A content-addressed store keeps the unchanged 33-byte and 13-byte blobs once and stores both 10-byte versions of `prompts.txt`, holding $33 + 13 + 10 + 10 = 66$ unique bytes and saving 46 bytes.

## Code

This script hashes the three illustrative files in memory, builds canonical manifests for v1 and v2, verifies determinism on a repeated v1 build, measures deduplicated storage, and checks which model depends on the changed manifest.

```python
import hashlib
import json

def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()

def build_manifest(files):
    entries = {}
    for name in sorted(files):
        raw = files[name]
        entries[name] = {
            "bytes": len(raw),
            "sha256": sha256_hex(raw),
        }
    canonical = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "files": entries,
        "total_bytes": sum(item["bytes"] for item in entries.values()),
        "manifest_sha256": sha256_hex(canonical),
    }

v1_files = {
    "train.jsonl": b"q: hi\na: hello\nq: bye\na: goodbye\n",
    "val.jsonl": b"q: ok\na: yes\n",
    "prompts.txt": b"Be brief.\n",
}
v2_files = {
    "train.jsonl": b"q: hi\na: hello\nq: bye\na: goodbye\n",
    "val.jsonl": b"q: ok\na: yes\n",
    "prompts.txt": b"Be clear.\n",
}

m1 = build_manifest(v1_files)
m2 = build_manifest(v2_files)
m1_repeat = build_manifest(dict(v1_files))

print("v1 file digests (first 12 hex):")
for name, info in m1["files"].items():
    print(f"  {name}: {info['bytes']} bytes, {info['sha256'][:12]}")

print("v2 file digests (first 12 hex):")
for name, info in m2["files"].items():
    print(f"  {name}: {info['bytes']} bytes, {info['sha256'][:12]}")

changed = [n for n in m1["files"] if m1["files"][n]["sha256"] != m2["files"][n]["sha256"]]
unchanged = [n for n in m1["files"] if m1["files"][n]["sha256"] == m2["files"][n]["sha256"]]

print("total bytes v1:", m1["total_bytes"])
print("total bytes v2:", m2["total_bytes"])
print("unchanged files:", len(unchanged))
print("changed files:", changed)
print("manifest match v1 vs v2:", m1["manifest_sha256"] == m2["manifest_sha256"])
print("manifest match v1 vs repeat:", m1["manifest_sha256"] == m1_repeat["manifest_sha256"])

blob_store = {}
for version in (v1_files, v2_files):
    for raw in version.values():
        blob_store[sha256_hex(raw)] = raw

unique_bytes = sum(len(b) for b in blob_store.values())
naive_bytes = m1["total_bytes"] + m2["total_bytes"]
print("unique bytes stored:", unique_bytes)
print("naive two copies bytes:", naive_bytes)
print("bytes saved:", naive_bytes - unique_bytes)

lineage = {
    "model-v1": {"manifest": m1["manifest_sha256"][:12], "files": list(m1["files"].keys())},
    "model-v2": {"manifest": m2["manifest_sha256"][:12], "files": list(m2["files"].keys())},
}
affected = [
    model for model, info in lineage.items()
    if info["manifest"] == m2["manifest_sha256"][:12]
]
print("models built from changed manifest:", affected)
```

The script prints 56 total bytes for both versions, 2 unchanged files, `['prompts.txt']` as the single changed file, `False` for the v1 versus v2 manifest check, `True` for the repeated v1 check, 66 unique bytes versus 112 naive bytes (46 bytes saved), and `['model-v2']` as the model tied to the updated manifest. Run it to inspect the exact SHA-256 prefixes for each file.

## Where this shows up in LLMs

Large language model pipelines mix raw web dumps, filtered subsets, synthetic answers, system prompts and evaluation sets. Changing one small prompt file or deduplication rule can shift benchmark scores with no change to model weights. Linking manifests to training runs and evaluation suites lets teams explain score jumps, detect train-test overlap and handle data-removal requests without guessing which checkpoint saw which files.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, prompts.txt changed from 'Be brief.' to 'Be clear.' yet remained 10 bytes. Which check catches the edit?",
      "options": [
        "Comparing total dataset byte counts",
        "Checking whether the filename stayed the same",
        "Comparing the SHA-256 digest of each file and the manifest",
        "Checking whether the number of files stayed equal to three"
      ],
      "answer": 2,
      "explain": "Byte count, filename and file count all stay identical after the edit. SHA-256 depends on every bit of content, so the digest of prompts.txt and the manifest both change immediately."
    },
    {
      "q": "Why should you sort JSON keys before hashing a dataset manifest?",
      "options": [
        "So identical manifest entries always serialise to the same bytes and produce the same hash",
        "Because SHA-256 refuses to hash unsorted text",
        "To compress the manifest into fewer than 64 characters",
        "To make the manifest run faster on GPUs"
      ],
      "answer": 0,
      "explain": "If two manifests contain the same entries in different key orders, hashing the raw text yields different digests. Canonical sorting guarantees a stable manifest hash."
    },
    {
      "q": "In the worked example, how many bytes does a content-addressed store hold across both v1 and v2?",
      "options": [
        "56 bytes",
        "46 bytes",
        "112 bytes",
        "66 bytes"
      ],
      "answer": 3,
      "explain": "The store keeps train.jsonl (33 bytes) and val.jsonl (13 bytes) once, plus both 10-byte versions of prompts.txt, giving 66 bytes total. Saving both versions naively takes 112 bytes, so 46 bytes are saved."
    },
    {
      "q": "A compliance team asks which trained models used a specific corrupted source file. Which lineage traversal answers this?",
      "options": [
        "Backward lineage from one evaluation report to its prompt",
        "Forward lineage from the source file to downstream manifests and models",
        "Checking the random seed of the latest training run",
        "Recomputing the file timestamp on disk"
      ],
      "answer": 1,
      "explain": "Forward lineage follows edges from an input artifact to every artifact built from it. Backward lineage traces from a model back to its inputs, and seeds or timestamps do not record data dependencies."
    }
  ]
}
```
