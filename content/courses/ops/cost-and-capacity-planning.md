---
title: "Cost and capacity planning"
summary: "Estimate tokens per second, GPU count, headroom and monthly token budgets using simple arithmetic before you deploy an LLM service."
---

Before launching a language model service, you need two rough numbers: how many GPUs keep up with peak traffic, and how many tokens the system will consume each month. Under-sizing GPUs leaves users waiting in growing queues; ignoring average traffic produces a surprise bill. Short back-of-the-envelope arithmetic puts you in the right range before you run a load test.

Read the diagram from left to right. Peak requests drive GPU count after applying headroom, while average requests over a 30-day month drive the token budget.

```mermaid
flowchart LR
    T["Traffic: avg and peak RPS"] --> P["Peak output tokens/s"]
    P --> G["Single-GPU throughput (est.)"]
    G --> H["Add headroom (u = 0.70)"]
    H --> N["GPU count (round up)"]
    T --> A["Avg requests per 30 days"]
    A --> B["Monthly token budget"]
```

## Peak throughput versus monthly volume

Traffic is never flat. A service might average 5 requests per second across a full day yet spike to 15 requests per second during busy hours. Peak traffic and average traffic answer two separate questions:

- **Peak requests per second** ($\text{RPS}_{\text{peak}}$) sets how many GPUs you need so latency stays low during surges.
- **Average requests per second** ($\text{RPS}_{\text{avg}}$) sets your monthly token volume and total request spend.

When sizing GPUs for interactive generation, engineers commonly focus on **output tokens per second** rather than total tokens. Reading a prompt (prefill) processes tokens in parallel and is largely compute-bound, while generating new tokens (decode) steps through memory bandwidth one token at a time and usually limits serving throughput. Always treat any single-GPU throughput figure as an estimate until you benchmark your exact model, quantization, context length and latency target.

## The capacity and budget formulas

For peak output throughput, multiply peak requests per second by average output tokens per request ($T_{\text{out}}$):

$$\text{TPS}_{\text{peak}} = \text{RPS}_{\text{peak}} \cdot T_{\text{out}}$$

Next, divide by the effective output throughput of one GPU after leaving headroom, and round up to a whole GPU:

$$N_{\text{GPU}} = \left\lceil \frac{\text{TPS}_{\text{peak}}}{u \cdot \text{TPS}_{\text{GPU}}} \right\rceil$$

Here $\text{TPS}_{\text{GPU}}$ is the estimated steady output tokens per second from one GPU, $u$ is the target maximum utilization fraction (for instance 0.70, leaving 30% headroom), and $\lceil \cdot \rceil$ means round up to the next integer. Headroom matters because queue delays rise sharply as utilization approaches 100%, breaking p95 latency targets during minor bursts.

For a 30-day monthly token budget, note that 30 days contain $30 \times 24 \times 3600 = 2{,}592{,}000$ seconds:

$$\text{Tokens}_{\text{month}} = \text{RPS}_{\text{avg}} \cdot 2{,}592{,}000 \cdot (T_{\text{in}} + T_{\text{out}})$$

Here $T_{\text{in}}$ is average input tokens per request and $T_{\text{out}}$ is average output tokens per request. Multiply the resulting input and output token counts separately by your own API or infrastructure rates, because output tokens typically cost more per token than input tokens.

## The worked example

All figures below are **illustrative estimates** to keep the arithmetic transparent, not benchmarks of any specific model or GPU:

| Parameter | Illustrative value |
|---|---|
| Average input tokens per request ($T_{\text{in}}$) | 400 |
| Average output tokens per request ($T_{\text{out}}$) | 200 |
| Average traffic ($\text{RPS}_{\text{avg}}$) | 5 requests/s |
| Peak traffic ($\text{RPS}_{\text{peak}}$) | 15 requests/s (3x average) |
| Estimated throughput per GPU ($\text{TPS}_{\text{GPU}}$) | 1,000 output tokens/s |
| Target utilization ($u$) | 0.70 (30% headroom) |

1. **Peak output tokens per second:** $15 \times 200 = 3{,}000$ output tokens/s.
2. **Effective capacity per GPU:** $0.70 \times 1{,}000 = 700$ output tokens/s.
3. **GPU count:** without headroom, $3{,}000 / 1{,}000 = 3$ GPUs would run completely saturated at peak. With 30% headroom, $3{,}000 / 700 = 4.286$, which rounds up to **5 GPUs**. At peak load, those 5 GPUs run at $3{,}000 / 5{,}000 = 60.0\%$ utilization.
4. **Monthly requests (30 days):** $5 \times 2{,}592{,}000 = 12{,}960{,}000$ requests (12.96 million).
5. **Monthly token budget:** input tokens are $12{,}960{,}000 \times 400 = 5.184\text{ billion}$; output tokens are $12{,}960{,}000 \times 200 = 2.592\text{ billion}$; total tokens are $5.184 + 2.592 = 7.776\text{ billion}$.
6. **GPU-hours and off-peak gap:** running all 5 GPUs continuously for $30 \times 24 = 720$ hours uses $5 \times 720 = 3{,}600$ GPU-hours per month. Because average output traffic is only $5 \times 200 = 1{,}000$ output tokens/s against a 5,000 output tokens/s fleet, average utilization is just $1{,}000 / 5{,}000 = 20.0\%$. That large idle gap explains why teams autoscale replicas down off-peak or schedule offline batch jobs in spare capacity.

## Code

This script reproduces every capacity, utilization and monthly token calculation above.

```python
import math

# Illustrative workload and hardware estimates (not vendor benchmarks)
t_in = 400
t_out = 200
rps_avg = 5
rps_peak = 15
tps_gpu_est = 1000   # illustrative output tokens/s per GPU
target_util = 0.70   # leave 30% headroom

seconds_per_month = 30 * 24 * 3600
hours_per_month = 30 * 24

peak_output_tps = rps_peak * t_out
avg_output_tps = rps_avg * t_out
effective_tps = target_util * tps_gpu_est

gpus_no_headroom = math.ceil(peak_output_tps / tps_gpu_est)
raw_gpus = peak_output_tps / effective_tps
gpus_needed = math.ceil(raw_gpus)

peak_util = peak_output_tps / (gpus_needed * tps_gpu_est)
avg_util = avg_output_tps / (gpus_needed * tps_gpu_est)
gpu_hours_month = gpus_needed * hours_per_month

monthly_requests = rps_avg * seconds_per_month
monthly_in_tokens = monthly_requests * t_in
monthly_out_tokens = monthly_requests * t_out
monthly_total_tokens = monthly_in_tokens + monthly_out_tokens

print("peak output tok/s:", peak_output_tps)
print("avg output tok/s:", avg_output_tps)
print("effective tok/s per GPU:", round(effective_tps, 1))
print("GPUs without headroom:", gpus_no_headroom)
print("raw GPUs with headroom:", round(raw_gpus, 3))
print("GPUs needed (ceil):", gpus_needed)
print("peak utilization on fleet:", round(peak_util, 3))
print("avg utilization on fleet:", round(avg_util, 3))
print("GPU-hours per 30-day month:", gpu_hours_month)
print("seconds per 30-day month:", seconds_per_month)
print("monthly requests:", monthly_requests)
print("monthly input tokens (B):", round(monthly_in_tokens / 1e9, 3))
print("monthly output tokens (B):", round(monthly_out_tokens / 1e9, 3))
print("monthly total tokens (B):", round(monthly_total_tokens / 1e9, 3))
```

The script prints 3,000 peak output tok/s, 1,000 avg output tok/s, 700.0 effective tok/s per GPU, 3 GPUs without headroom, 4.286 raw GPUs, 5 GPUs needed, 0.6 peak utilization, 0.2 average utilization, 3,600 GPU-hours per month, 2,592,000 seconds per month, 12,960,000 monthly requests, 5.184 billion input tokens, 2.592 billion output tokens and 7.776 billion total tokens.

## Where this shows up in LLMs

Every serving decision trades cost against latency. Adding prompt caching reduces effective input tokens when users share long system prompts. Quantization raises per-GPU throughput at a small quality cost, lowering the required GPU count. Running the arithmetic first shows which lever matters most: if average utilization is low, autoscaling saves more than micro-optimizing a kernel; if output tokens dominate cost, shortening verbose replies cuts both GPU load and monthly spend.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why should you size a serving cluster using peak RPS instead of average RPS?",
      "options": [
        "Average RPS does not include input tokens",
        "Monthly token budgets always use peak RPS",
        "Headroom only applies to offline batch jobs",
        "Traffic arrives in bursts, and a cluster sized only for the average builds queues during busy periods"
      ],
      "answer": 3,
      "explain": "Average RPS tells you monthly volume, whereas peak RPS determines whether the fleet can serve surges without blowing past latency targets."
    },
    {
      "q": "In the worked example, why does the estimate call for 5 GPUs instead of 3?",
      "options": [
        "Leaving 30% headroom cuts effective capacity to 700 tok/s per GPU, so 3,000 / 700 = 4.286 rounds up to 5",
        "Each GPU can only serve one request per second",
        "Input tokens double the peak output throughput",
        "The monthly budget divides evenly by 5"
      ],
      "answer": 0,
      "explain": "Three GPUs would run at 100% capacity at peak with zero room for bursts. Applying u = 0.70 requires 4.286 GPUs, which rounds up to 5 whole GPUs."
    },
    {
      "q": "In the worked example, what is the monthly total token budget over a 30-day month?",
      "options": [
        "2.592 billion tokens",
        "5.184 billion tokens",
        "7.776 billion tokens",
        "23.328 billion tokens"
      ],
      "answer": 2,
      "explain": "Monthly volume uses average RPS (5), giving 12.96 million requests times 600 total tokens = 7.776 billion tokens. 2.592B is output only, 5.184B is input only, and 23.328B mistakenly multiplies by peak RPS (15)."
    },
    {
      "q": "On 5 always-on GPUs (5,000 output tok/s total), average traffic is 1,000 output tok/s. What is the average utilization and what does it suggest?",
      "options": [
        "60%, so buy more GPUs immediately",
        "20%, so consider autoscaling off-peak or using spare capacity for batch jobs",
        "70%, which matches the exact headroom target",
        "100%, so latency will stall continuously"
      ],
      "answer": 1,
      "explain": "1,000 / 5,000 = 0.20 (20%). While 60% peak utilization is healthy, 80% of the always-on fleet sits idle on average, making autoscaling or batch backfilling worthwhile."
    }
  ]
}
```
