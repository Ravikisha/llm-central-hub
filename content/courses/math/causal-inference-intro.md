---
title: "Causal inference and do-calculus"
summary: "Causal graphs separate correlation from causation, using the do-operator and backdoor adjustment to predict the effect of interventions."
---

Standard machine learning answers questions about what you *observe*: given that a user picked a new prompt template, how likely is the answer to succeed? Decision-making asks a different question about what happens if you *intervene*: if we force every user onto that new template, will success go up or down? Those two numbers can point in completely opposite directions when a hidden factor drives both the choice and the outcome.

Read the two causal graphs side by side. On the left, observed data shows **task difficulty** ($Z$) sending arrows into both **prompt choice** ($X$) and **success** ($Y$). That creates a sneaky backdoor path $X \leftarrow Z \to Y$ that mixes correlation into our estimate. On the right, the intervention $do(X = 1)$ forces $X$ to a value and cuts the arrow coming into $X$, breaking the backdoor path so only the true causal effect $X \to Y$ remains.

```mermaid
flowchart LR
    subgraph Obs["Observational data"]
        Z1["Difficulty Z"] --> X1["Prompt X"]
        Z1 --> Y1["Success Y"]
        X1 --> Y1
    end
    subgraph Do["Intervention do(X = x)"]
        Z2["Difficulty Z"] --> Y2["Success Y"]
        X2["Prompt X forced"] --> Y2
    end
```

## The idea

In Judea Pearl's causal framework (*Causality*, 2000; 2nd edition 2009), a **directed acyclic graph (DAG)** draws arrows from causes to effects. Seeing a variable $X = 1$ in logged data tells you about $X$ *and* about whatever caused $X$. That is why conditional probability $P(Y \mid X)$ mixes the direct effect of $X$ with indirect associations travelling backward along arrows into $X$.

A variable like difficulty $Z$ that points into both $X$ and $Y$ is a **confounder**. When a confounder steers easier cases toward one prompt and harder cases toward another, naive averages flip the true ranking. That reversal is called **Simpson's paradox**.

The **$do$-operator** separates seeing from doing. Writing $P(Y \mid do(X = x))$ asks for the distribution of $Y$ in the mutilated graph where every arrow pointing into $X$ is erased and $X$ is held fixed at $x$. A randomised A/B test creates that exact cut physically by assigning $X$ with a coin flip. When you only have observational logs, **backdoor adjustment** simulates the same cut mathematically by holding $Z$ fixed and averaging over $Z$'s natural mix.

One caution: not every variable pointing to two others should be conditioned on. If two independent causes point *into* a third variable ($X \to C \leftarrow Y$), then $C$ is a **collider**. Conditioning on a collider *opens* a spurious link between $X$ and $Y$ instead of closing one. You should only block backdoor paths, never condition blindly on every column in your table.

## The formula

When a set of variables $Z$ blocks every backdoor path from $X$ to $Y$ and contains no descendants of $X$, the **backdoor adjustment formula** turns observational probabilities into an interventional prediction:

$$
P(Y = y \mid do(X = x)) = \sum_{z} P(Y = y \mid X = x, Z = z)\,P(Z = z)
$$

Here $P(Y = y \mid X = x, Z = z)$ is the outcome rate inside stratum $z$ of the confounder, and $P(Z = z)$ is the overall share of stratum $z$ in the population.

The **average treatment effect (ATE)** compares forcing $X = 1$ against forcing $X = 0$:

$$
\text{ATE} = P(Y = 1 \mid do(X = 1)) - P(Y = 1 \mid do(X = 0))
$$

## The worked example

Consider an **illustrative** evaluation of $1{,}000$ queries comparing a baseline prompt ($X = 0$) with a new prompt ($X = 1$), split evenly into 500 Easy queries ($Z = 0$) and 500 Hard queries ($Z = 1$). Suppose logged traffic routed most Easy queries to the new prompt and most Hard queries to the baseline:

| Difficulty ($Z$) | Baseline ($X = 0$) success | New prompt ($X = 1$) success | Difference ($X=1$ minus $X=0$) |
|---|---|---|---|
| Easy ($Z = 0$, 500 total) | $90 / 100 = 0.900$ | $340 / 400 = 0.850$ | $-0.050$ |
| Hard ($Z = 1$, 500 total) | $160 / 400 = 0.400$ | $35 / 100 = 0.350$ | $-0.050$ |
| **Combined (naive)** | **$250 / 500 = 0.500$** | **$375 / 500 = 0.750$** | **$+0.250$** |

Look at the paradox. The new prompt loses by $5.0$ percentage points on Easy queries *and* loses by $5.0$ percentage points on Hard queries. Yet if you pool the table and ignore $Z$, the new prompt looks wildly better ($0.750$ versus $0.500$, a deceptive $+0.250$ gain) only because $400$ of its $500$ queries were Easy.

Now apply backdoor adjustment using $P(Z = \text{easy}) = 0.500$ and $P(Z = \text{hard}) = 0.500$:

- $P(Y = 1 \mid do(X = 0)) = 0.500 \times 0.900 + 0.500 \times 0.400 = 0.450 + 0.200 = 0.650$.
- $P(Y = 1 \mid do(X = 1)) = 0.500 \times 0.850 + 0.500 \times 0.350 = 0.425 + 0.175 = 0.600$.
- $\text{ATE} = 0.600 - 0.650 = -0.050$.

The adjusted estimate recovers the true drop of $5.0$ percentage points that a randomised A/B test would measure.

## Code

This script reproduces the pooled observational trap, the stratum-by-stratum rates, and the backdoor-adjusted ATE.

```python
# Illustrative dataset: evaluating a new prompt (X=1) vs baseline (X=0)
data = {
    "easy": {"x0_ok": 90,  "x0_n": 100, "x1_ok": 340, "x1_n": 400},
    "hard": {"x0_ok": 160, "x0_n": 400, "x1_ok": 35,  "x1_n": 100},
}

total_n = sum(d["x0_n"] + d["x1_n"] for d in data.values())
print("Total queries:", total_n)

for z, d in data.items():
    r0 = d["x0_ok"] / d["x0_n"]
    r1 = d["x1_ok"] / d["x1_n"]
    print(f"{z:4s}: P(Y=1|X=0,Z)={r0:.3f}, P(Y=1|X=1,Z)={r1:.3f}, diff={r1 - r0:+.3f}")

x0_ok = sum(d["x0_ok"] for d in data.values())
x0_n  = sum(d["x0_n"]  for d in data.values())
x1_ok = sum(d["x1_ok"] for d in data.values())
x1_n  = sum(d["x1_n"]  for d in data.values())
obs0, obs1 = x0_ok / x0_n, x1_ok / x1_n
print(f"Observational: X=0 {obs0:.3f} ({x0_ok}/{x0_n}), X=1 {obs1:.3f} ({x1_ok}/{x1_n}), diff={obs1 - obs0:+.3f}")

do0, do1 = 0.0, 0.0
for z, d in data.items():
    pz = (d["x0_n"] + d["x1_n"]) / total_n
    do0 += (d["x0_ok"] / d["x0_n"]) * pz
    do1 += (d["x1_ok"] / d["x1_n"]) * pz
    print(f"P(Z={z})={pz:.3f}")

print(f"Interventional: do(X=0)={do0:.3f}, do(X=1)={do1:.3f}, ATE={do1 - do0:+.3f}")
```

## Where this shows up in LLMs

Next-token prediction learns conditional correlations $P(y \mid x)$ from text, not interventional effects $P(y \mid do(x))$, so models can parrot spurious links that break when you intervene. Product teams evaluating prompts, retrieval pipelines, or model routers on logged traffic run straight into confounding whenever users send harder tasks to one system than another. Inside the network itself, mechanistic interpretability uses activation patching as a literal $do$-intervention, overwriting a hidden state to test which layers actually cause a predicted token.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "What does the intervention operator do(X = 1) change in the causal graph?",
      "options": [
        "It adds an arrow from Y back into X",
        "It multiplies every probability by the sample size",
        "It removes all incoming arrows into X and fixes X to 1",
        "It deletes the outcome variable Y"
      ],
      "answer": 2,
      "explain": "Intervening on X forces its value regardless of its usual causes, which breaks backdoor paths like X <- Z -> Y while leaving the outgoing causal effect X -> Y intact."
    },
    {
      "q": "In the worked example, why did the pooled observational data favour the new prompt by +0.250?",
      "options": [
        "The new prompt received mostly Easy queries (400 out of 500) while the baseline received mostly Hard queries",
        "The new prompt beat the baseline on Hard queries",
        "Backdoor adjustment added a bonus to the baseline",
        "There were fewer than 500 queries in total"
      ],
      "answer": 0,
      "explain": "On Easy queries the new prompt scored 0.850 versus 0.900, and on Hard queries it scored 0.350 versus 0.400. Pooling reversed the sign because task difficulty Z confounded which prompt was used."
    },
    {
      "q": "Using the backdoor adjustment formula on the worked example, what is the average treatment effect (ATE)?",
      "options": [
        "+0.250",
        "-0.050",
        "+0.050",
        "0.600"
      ],
      "answer": 1,
      "explain": "Weighting both difficulty strata equally (0.5 each) gives P(Y=1 | do(X=1)) = 0.600 and P(Y=1 | do(X=0)) = 0.650. Their difference is -0.050, matching the loss seen inside both strata."
    },
    {
      "q": "Which causal structure becomes biased when you wrongly condition on the middle variable C?",
      "options": [
        "A confounder X <- C -> Y",
        "Two disconnected variables X and Y",
        "A randomised coin flip feeding only into X",
        "A collider X -> C <- Y"
      ],
      "answer": 3,
      "explain": "Conditioning on a common effect (collider) opens a spurious correlation between its independent causes X and Y. By contrast, conditioning on a confounder closes a backdoor path."
    }
  ]
}
```
