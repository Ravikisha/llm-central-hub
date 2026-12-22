---
title: "Security threat models for LLM applications"
summary: "A structured threat model maps trust boundaries, attacker goals, and mitigations so teams focus security effort on the highest-risk LLM failure modes."
---

Shipping an LLM feature without a threat model means guessing which attack matters most. Teams often spend weeks hardening a rare prompt wording trick while leaving an unauthenticated retrieval filter or missing rate limit wide open. Threat modeling replaces guesswork with a systematic map of what can break, who could exploit it, and which control buys the most risk reduction per week of engineering time.

Read the diagram from left to right. Every arrow crossing from an untrusted source into application logic or stored state marks a trust boundary where validation must happen outside the model.

```mermaid
flowchart LR
    U["User or uploaded ticket"] --> GW["API gateway: auth and limits"]
    GW --> APP["App server"]
    APP --> RET["Retrieval layer: tenant filter"]
    RET --> VEC["Tenant vector index"]
    APP --> LLM["Language model"]
    LLM --> GATE["Deterministic tool gate"]
    GATE --> API["Internal ticket API"]
    APP --> LOG["Append-only audit log"]
    GATE --> LOG
```

## The idea

A threat model answers four plain questions: what are we building, what can go wrong, what will we do about it, and did our fixes actually work?

Start with **assets and trust boundaries**. Assets are the things an attacker wants to read, modify, or break: customer tickets, private embeddings, API credentials, write actions, and compute budget. A trust boundary is any edge where data changes privilege level, such as an uploaded file entering the prompt context or a model-generated argument entering a tool call.

Next, enumerate threats systematically instead of brainstorming at random. Security teams often adapt the classic six-category checklist known as STRIDE to LLM workflows:

- **Spoofing:** an attacker impersonates another user or tenant to query restricted documents.
- **Tampering:** untrusted text inside a ticket or web page alters instructions sent to the model or downstream tools.
- **Repudiation:** an automated write action occurs with no trustworthy record tying it to a user and request.
- **Information disclosure:** a cross-tenant retrieval bug or leaked prompt exposes private records.
- **Denial of service:** oversized inputs or repeated loops exhaust token quotas and slow down the service.
- **Elevation of privilege:** a tricked model calls a sensitive tool that the requesting user should never access.

Writing threats in this form turns vague worries into testable hypotheses. Each threat pairs an entry point, an asset, and a concrete failure path. Once listed, the team chooses targeted mitigations (such as strict tenant filtering, rate limits, tool allowlists, or audit logging) and verifies them with regression tests.

## The formula

To prioritize threats rather than treating every warning as urgent, assign each threat a likelihood score $L$ and an impact score $I$, both on an illustrative 1 to 5 scale. The **inherent risk** before controls is their product, and the **residual risk** after a control reduces likelihood by fraction $m_L$ and impact by fraction $m_I$ is:

$$
R = L \times I, \qquad R_{\text{res}} = L(1 - m_L) \times I(1 - m_I)
$$

Here $m_L$ and $m_I$ lie between $0$ and $1$, representing the fractional drop in likelihood and impact. The risk removed is $\Delta R = R - R_{\text{res}}$. Dividing by estimated implementation effort $c$ (in engineering weeks) ranks controls by risk reduction per week:

$$
\text{Efficiency} = \frac{\Delta R}{c}
$$

These scores are ordinal planning estimates, not exact failure probabilities. Their job is to surface blind spots and force explicit trade-offs when engineering time is limited.

## The worked example

All numbers below are illustrative. Consider an internal support assistant that indexes customer tickets, summarizes threads, and updates ticket statuses through a tool API. The team scores four threats and pairs each with one primary mitigation:

| Threat | Inherent ($L \times I = R$) | Control ($m_L$, $m_I$) | Residual ($L_{\text{res}} \times I_{\text{res}} = R_{\text{res}}$) | $\Delta R$ | Effort (wk) | $\Delta R / \text{wk}$ |
|---|---|---|---|---|---|---|
| T1 Prompt injection via ticket | $4 \times 5 = 20.0$ | Tool allowlist + confirmation ($0.5, 0.4$) | $2.0 \times 3.0 = 6.0$ | $14.0$ | $2.0$ | $7.0$ |
| T2 Cross-tenant retrieval leak | $3 \times 5 = 15.0$ | Mandatory tenant filter ($0.8, 0.0$) | $0.6 \times 5.0 = 3.0$ | $12.0$ | $1.0$ | $12.0$ |
| T3 Token-exhaustion flooding | $4 \times 3 = 12.0$ | Rate limits + token caps ($0.5, 0.5$) | $2.0 \times 1.5 = 3.0$ | $9.0$ | $0.5$ | $18.0$ |
| T4 Missing action attribution | $3 \times 2 = 6.0$ | Append-only audit log ($0.5, 0.5$) | $1.5 \times 1.0 = 1.5$ | $4.5$ | $1.0$ | $4.5$ |

Total inherent risk across the four items is $53.0$. Implementing all four controls cuts total residual risk to $13.5$, removing $39.5$ risk points ($74.5\%$).

Notice the ordering difference. Threat T1 has the highest inherent score ($20.0$) and should stay on the release checklist as a severity floor. Yet T3 delivers the highest risk reduction per week ($18.0$ points/week), followed by T2 ($12.0$), T1 ($7.0$), and T4 ($4.5$). Quick controls with broad payoff often ship first while deeper hardening proceeds in parallel.

## Code

This Python block reproduces the risk table, totals, and efficiency ranking from the worked example.

```python
threats = [
    ("T1 Prompt injection via ticket", 4, 5, 0.5, 0.4, 2.0),
    ("T2 Cross-tenant retrieval leak", 3, 5, 0.8, 0.0, 1.0),
    ("T3 Token-exhaustion flooding", 4, 3, 0.5, 0.5, 0.5),
    ("T4 Missing action attribution", 3, 2, 0.5, 0.5, 1.0),
]

total_inherent = 0.0
total_residual = 0.0

print("Threat model summary (illustrative):")
for name, L, I, mL, mI, weeks in threats:
    R = L * I
    L_res = L * (1.0 - mL)
    I_res = I * (1.0 - mI)
    R_res = L_res * I_res
    dR = R - R_res
    roi = dR / weeks
    total_inherent += R
    total_residual += R_res
    print(f"{name}: R={R:.1f}, L_res={L_res:.1f}, I_res={I_res:.1f}, R_res={R_res:.1f}, dR={dR:.1f}, dR/wk={roi:.1f}")

reduction_pct = (total_inherent - total_residual) / total_inherent * 100.0
print(f"Total inherent={total_inherent:.1f}, residual={total_residual:.1f}, reduced={total_inherent - total_residual:.1f} ({reduction_pct:.1f}%)")

print("\nRanked by risk reduction per engineering week:")
ranked = sorted(
    threats,
    key=lambda t: (t[1] * t[2] - t[1] * (1.0 - t[3]) * t[2] * (1.0 - t[4])) / t[5],
    reverse=True,
)
for name, L, I, mL, mI, weeks in ranked:
    roi = (L * I - L * (1.0 - mL) * I * (1.0 - mI)) / weeks
    print(f"  {name}: {roi:.1f} pts/week")
```

## Where this shows up in LLMs

Before launching a retrieval assistant or tool-using agent, engineering and security teams run a lightweight threat modeling review whenever a new data source, model connector, or write tool is added. The output is not a static document; it becomes a concrete backlog of boundary checks, red-team prompts, and automated authorization tests.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What is a trust boundary in an LLM application diagram?",
      "options": [
        "The layer inside a transformer where self-attention runs",
        "The hardware boundary between CPU RAM and GPU memory",
        "Any edge where data crosses from a lower-privilege source into higher-privilege logic or storage",
        "The token limit specified in the API request"
      ],
      "answer": 2,
      "explain": "A trust boundary marks where untrusted input (like a ticket or web page) enters code, retrieval, or tool calls that hold more authority. Validation belongs outside the model at those edges."
    },
    {
      "q": "In the worked example, which threat has the highest risk reduction per engineering week?",
      "options": [
        "T3 Token-exhaustion flooding (18.0 pts/week)",
        "T1 Prompt injection via ticket (7.0 pts/week)",
        "T2 Cross-tenant retrieval leak (12.0 pts/week)",
        "T4 Missing action attribution (4.5 pts/week)"
      ],
      "answer": 0,
      "explain": "Although T1 has the highest inherent score (20.0), T3 removes 9.0 points in just 0.5 weeks, yielding 18.0 points per engineering week."
    },
    {
      "q": "Why does the cross-tenant retrieval leak (T2) still keep a residual impact of 5.0 after adding the tenant filter?",
      "options": [
        "Because tenant filters increase token usage by five times",
        "Because the filter cannot run on append-only logs",
        "Because residual impact is always equal to inherent risk",
        "Because the filter lowers how likely a leak is (m_L = 0.8), not the severity if a leak still occurs (m_I = 0.0)"
      ],
      "answer": 3,
      "explain": "Preventive controls cut likelihood, while containment controls cut impact. If a bug bypasses the tenant filter, exposed customer records remain just as sensitive."
    },
    {
      "q": "Which STRIDE category best describes an automated ticket update that cannot be traced back to the user who triggered it?",
      "options": [
        "Denial of service",
        "Repudiation",
        "Spoofing",
        "Information disclosure"
      ],
      "answer": 1,
      "explain": "Repudiation occurs when a system lacks trustworthy audit records proving who performed an action and why. Append-only logs with user and request IDs directly address it."
    }
  ]
}
```
