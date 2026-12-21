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
  - slug: request-scheduling-policies
    title: "Request scheduling policies"
    minutes: 16
  - slug: disaggregated-prefill-and-decode
    title: "Disaggregated prefill and decode"
    minutes: 18
  - slug: moe-expert-parallel-inference
    title: "MoE expert-parallel inference"
    minutes: 18
  - slug: cuda-graph-capture-in-serving
    title: "CUDA graph capture in serving"
    minutes: 16
  - slug: cost-per-token-estimation
    title: "Cost per token estimation"
    minutes: 16
  - slug: kv-cache-quantization
    title: "KV cache quantization"
    minutes: 16
  - slug: kv-cache-offloading-and-tiers
    title: "KV cache offloading and tiers"
    minutes: 16
  - slug: weight-quantization-gptq-and-awq
    title: "Weight quantization: GPTQ and AWQ"
    minutes: 18
  - slug: constrained-decoding-and-sampling-controls
    title: "Constrained decoding and sampling controls"
    minutes: 16
  - slug: latency-slos-ttft-and-tpot
    title: "Latency SLOs: TTFT and TPOT"
    minutes: 16
  - slug: continuous-batching-internals
    title: "Continuous batching internals"
    minutes: 8
  - slug: prefix-caching-and-kv-reuse
    title: "Prefix caching and KV reuse"
    minutes: 8
  - slug: speculative-decoding-math
    title: "Speculative decoding math"
    minutes: 8
  - slug: tensor-and-pipeline-parallel-inference
    title: "Tensor and pipeline parallel inference"
    minutes: 8
---
