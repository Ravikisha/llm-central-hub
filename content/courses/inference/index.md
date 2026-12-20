---
title: "Inference Engineering"
code: "INF 270"
subject: "eng"
order: 10
level: "Advanced"
summary: "How a trained model is served fast and cheap: prefill and decode, batching, attention kernels, speculative decoding and the hardware limits behind them."
lessons:
  - slug: prefill-and-decode
    title: "Prefill and decode"
    minutes: 16
  - slug: batching-and-scheduling
    title: "Batching and scheduling"
    minutes: 16
  - slug: roofline-and-gpu-memory
    title: "The roofline model and GPU memory"
    minutes: 18
  - slug: flash-attention
    title: "FlashAttention and IO-aware attention"
    minutes: 18
  - slug: speculative-decoding
    title: "Speculative decoding"
    minutes: 16
  - slug: paged-attention-and-kv-memory
    title: "Paged attention and KV memory"
    minutes: 18
  - slug: quantization-formats
    title: "Quantization formats"
    minutes: 18
  - slug: "continuous-batching-internals"
    title: "Continuous batching internals"
    minutes: 18
  - slug: "speculative-decoding-math"
    title: "Speculative decoding math"
    minutes: 18
  - slug: "prefix-caching-and-kv-reuse"
    title: "Prefix caching and KV reuse"
    minutes: 16
  - slug: "tensor-and-pipeline-parallel-inference"
    title: "Tensor and pipeline parallel inference"
    minutes: 18

---
