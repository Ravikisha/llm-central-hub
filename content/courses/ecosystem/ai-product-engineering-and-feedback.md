---
title: "AI product engineering and feedback loops"
summary: "Shipping an LLM feature means designing for uncertainty: graceful fallbacks, latency budgets, explicit and implicit feedback signals, and evaluation flywheels."
---

Traditional software fails loudly: a request either returns the expected record or throws an error. A language model almost always returns plausible text, even when it guesses wrong or misses the user's intent. Building a dependable AI product therefore requires two things classical UI design rarely needed: interfaces that handle uncertain outputs gracefully, and feedback loops that catch silent failures in production.

Follow the loop in the diagram below from the user prompt on the left. Notice that raw clicks and edits do not go straight back into model weights. They pass through filtering and offline evaluation first, so noise does not poison future releases.

```mermaid
flowchart LR
    U["User prompt"] --> G["Confidence gate and model"]
    G --> UI["Streamed UI with citations"]
    UI --> FB["Explicit and implicit signals"]
    FB --> TR["Triage and deduplication"]
    TR --> EV["Offline eval set"]
    EV --> UP["Prompt or model update"]
    UP --> G
```

## The idea

Good AI product engineering assumes the model will sometimes be wrong or slow, and shapes the user experience around that fact.

**Designing for uncertainty.** Stream tokens as soon as they arrive so perceived latency drops while the full answer finishes. Ground factual answers with clickable citations so users can verify claims in seconds. For consequential actions (sending emails, issuing refunds, modifying records), keep edits reversible with preview steps or human approval rather than firing autonomously.

**Explicit versus implicit feedback.** Explicit signals come from deliberate actions such as thumbs up, thumbs down, or issue reports. They carry high precision when a user explains what broke, but coverage is low because most users never click a rating button. Implicit signals come from normal behavior: accepting a draft as written, heavily rewriting it, copying the output, opening a cited source, abandoning the task, or rephrasing the prompt immediately. Implicit signals cover far more traffic, though they are noisier and must be interpreted in context (a quick copy could mean satisfaction or moving text elsewhere to fix it).

**Selective automation and fallbacks.** Not every query deserves the same path. A router using retrieval scores, rule checks, or calibrated model uncertainty can answer clear cases automatically and fall back to deterministic search, templates, or human review when confidence drops.

**Avoiding selection bias and Goodhart's law.** Users who click ratings are rarely representative of everyone else. Worse, optimizing a product solely to raise thumbs-up clicks can reward confident tone over factual accuracy. Turning real failures and heavy user edits into curated offline evaluation cases keeps updates honest.

## The formula

To inspect whether explicit ratings mirror real behavior, compare the explicit approval rate among rated sessions with the implicit acceptance rate across all $N$ sessions:

$$
\text{approval}_{\text{exp}} = \frac{D_{\text{up}}}{D_{\text{up}} + D_{\text{down}}}, \qquad \text{accept}_{\text{imp}} = \frac{A}{N}
$$

Here $D_{\text{up}}$ and $D_{\text{down}}$ are counts of thumbs-up and thumbs-down ratings, and $A$ is the count of sessions where the output was accepted without heavy editing or abandonment.

For a confidence-gated workflow that automates a fraction $\alpha \in [0, 1]$ of traffic and escalates $1 - \alpha$ to a fallback (such as a human agent), overall accuracy and mean cost per session are weighted averages:

$$
p_{\text{sys}} = \alpha \cdot p_{\text{auto}} + (1 - \alpha) \cdot p_{\text{fallback}}, \qquad C_{\text{sys}} = \alpha \cdot C_{\text{auto}} + (1 - \alpha) \cdot C_{\text{fallback}}
$$

Here $p_{\text{auto}}$ and $C_{\text{auto}}$ are the accuracy and cost of the automated LLM path on the high-confidence slice, while $p_{\text{fallback}}$ and $C_{\text{fallback}}$ apply to escalated sessions.

## The worked example

Consider an illustrative customer-support drafting assistant across $N = 10{,}000$ sessions.

1. **Explicit ratings look reassuring.** Only $500$ users click a feedback button (rating coverage $500 / 10{,}000 = 5.0\%$). Of those, $400$ click thumbs up and $100$ click thumbs down. The explicit approval rate is $400 / 500 = 80.0\%$, and the thumbs-down rate is $20.0\%$.
2. **Implicit behavior exposes the gap.** Looking across all $10{,}000$ drafts: $5{,}200$ are sent with minor or no edits ($52.0\%$), $2{,}800$ are heavily rewritten ($28.0\%$), and $2{,}000$ are discarded ($20.0\%$). The gap between explicit approval ($80.0\%$) and implicit acceptance ($52.0\%$) is $28.0$ percentage points. Most unhappy agents simply rewrite or discard the draft instead of rating it.
3. **Confidence-gated routing.** Suppose the ungated LLM averages $72.0\%$ accuracy at $\$0.02$ per session ($\$200.00$ total), while human-only handling achieves $98.0\%$ accuracy at $\$1.50$ per session ($\$15{,}000.00$ total). Now add a confidence gate that automates $\alpha = 0.60$ of sessions (where the model reaches $p_{\text{auto}} = 0.90$) and routes the remaining $0.40$ to human agents ($p_{\text{fallback}} = 0.98$):

| Strategy | Effective accuracy | Cost per session | Total cost (10,000 sessions) |
|---|---|---|---|
| All automated LLM | 72.0% | $0.020 | $200.00 |
| All human | 98.0% | $1.500 | $15,000.00 |
| Gated ($\alpha = 0.60$) | 93.2% | $0.612 | $6,120.00 |

With gating, $p_{\text{sys}} = 0.60 \times 0.90 + 0.40 \times 0.98 = 0.932$ ($93.2\%$), and $C_{\text{sys}} = 0.60 \times 0.02 + 0.40 \times 1.50 = \$0.612$ per session. That cuts cost by $\$8{,}880.00$ ($59.2\%$) compared with all-human handling while avoiding the $72.0\%$ accuracy of ungated automation. Sampling from the $2{,}800$ heavily rewritten drafts supplies high-value cases for the offline evaluation set.

## Code

This Python block reproduces the explicit-versus-implicit gap and the confidence-gated routing table.

```python
sessions = 10000
thumbs_up, thumbs_down = 400, 100
rated = thumbs_up + thumbs_down

accepted_minor = 5200
heavily_edited = 2800
discarded = 2000

rating_coverage = rated / sessions
explicit_up = thumbs_up / rated
explicit_down = thumbs_down / rated
implicit_accept = accepted_minor / sessions
gap_pp = (explicit_up - implicit_accept) * 100

print("rating_coverage:", round(rating_coverage * 100, 1), "%")
print("explicit_up:", round(explicit_up * 100, 1), "%  explicit_down:", round(explicit_down * 100, 1), "%")
print("implicit_accept:", round(implicit_accept * 100, 1), "%")
print("heavily_edited:", round(heavily_edited / sessions * 100, 1), "%  discarded:", round(discarded / sessions * 100, 1), "%")
print("gap_pp:", round(gap_pp, 1))

alpha = 0.60
p_auto, c_auto = 0.90, 0.02
p_human, c_human = 0.98, 1.50
p_ungated = 0.72

p_sys = alpha * p_auto + (1 - alpha) * p_human
c_sys = alpha * c_auto + (1 - alpha) * c_human
total_gated = c_sys * sessions
total_human = c_human * sessions

print(f"all_llm: acc={p_ungated * 100:.1f}%, total=${c_auto * sessions:.2f}")
print(f"all_human: acc={p_human * 100:.1f}%, total=${total_human:.2f}")
print(f"gated: acc={round(p_sys * 100, 1)}%, cost=${round(c_sys, 3):.3f}/session, total=${total_gated:.2f}")
print(f"savings_vs_human: ${total_human - total_gated:.2f} ({round((total_human - total_gated) / total_human * 100, 1)}%)")
```

## Where this shows up in LLMs

Production assistants in coding, writing, and customer support rely heavily on implicit telemetry such as accepted suggestions, immediate rewrites, and reverted changes, because explicit rating buttons see only a thin slice of traffic. Rather than retraining blindly on raw logs, mature teams triage those edit signals into curated regression benchmarks and human-verified preference pairs that gate every new prompt or model release.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why is the explicit thumbs-up rate (80.0%) misleading on its own?",
      "options": [
        "Because thumbs-up clicks are always bots",
        "Because only 5.0% of sessions are rated, while implicit logs show only 52.0% of drafts are accepted without heavy edits or discarding",
        "Because 80.0% is lower than the random baseline of 90.0%",
        "Because discarded drafts are counted as thumbs up"
      ],
      "answer": 1,
      "explain": "Explicit ratings suffer from low coverage and selection bias. Most dissatisfied users rewrite or discard the draft instead of clicking thumbs down, creating a 28.0 percentage point gap."
    },
    {
      "q": "Which of the following is an implicit feedback signal?",
      "options": [
        "Clicking a thumbs-down button",
        "Submitting a written bug report",
        "Choosing 4 out of 5 stars in a modal",
        "Heavily rewriting a generated draft before sending it"
      ],
      "answer": 3,
      "explain": "Edits, copies, citation clicks, and task abandonment occur naturally during work without asking the user to fill out a rating control."
    },
    {
      "q": "Using the worked example's routing numbers, what happens when a confidence gate sends 60% of requests to the LLM (90% accurate, $0.02) and 40% to humans (98% accurate, $1.50)?",
      "options": [
        "Effective accuracy reaches 93.2% at $0.612 per session",
        "Effective accuracy drops to 72.0% at $0.020 per session",
        "Effective accuracy reaches 98.0% at $0.612 per session",
        "Effective accuracy reaches 90.0% at $1.500 per session"
      ],
      "answer": 0,
      "explain": "The weighted average is 0.60 x 0.90 + 0.40 x 0.98 = 0.932 (93.2%) and 0.60 x 0.02 + 0.40 x 1.50 = $0.612 per session."
    },
    {
      "q": "Why should production feedback pass through triage and offline evaluation before driving model updates?",
      "options": [
        "Because offline evaluation reduces GPU clock speeds",
        "Because language models cannot read JSON logs",
        "Because raw user logs contain noise, selection bias, and unverified answers that can degrade quality or memorize mistakes",
        "Because streaming UI disables gradient computation"
      ],
      "answer": 2,
      "explain": "Filtering out duplicates, noisy signals, and bad user edits keeps the evaluation flywheel grounded in verified failure modes rather than reinforcing bad patterns."
    }
  ]
}
```
