---
title: "Human-in-the-loop approvals"
summary: "Risk-based approval gates pause irreversible agent actions for review while letting low-risk reads run automatically to prevent reviewer fatigue."
---

An autonomous agent can send emails, modify records, or trigger refunds in milliseconds. Asking a person to confirm every single read-only search slows the workflow down and causes **approval fatigue**, where tired reviewers click approve without reading. Skipping confirmation before irreversible writes invites costly mistakes. Tiered approval gates put human attention where risk is actually high.

Drag left and right across the chart below to change how many risk tiers require human review, from reviewing none (`0`) to reviewing all four tiers (`4`). Watch the blue review cost, the orange expected auto-error cost, and the total cost per 100 actions.

```p5
// @title Expected cost by approval policy (100 actions)
// @height 340
// @caption Drag or click across the chart to move the review cutoff between 0 and 4 tiers.
function sketch(p, size) {
  var m = 2; // number of highest-risk tiers sent to human review
  var labels = ["None", "High", "Top 2", "Top 3", "All 4"];
  var revCounts = [0, 8, 20, 40, 100];
  var revCosts = [0, 16, 40, 80, 200];
  var errCosts = [627, 147, 27, 3, 0];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateM() {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      m = p.constrain(Math.round(p.map(p.mouseX, 76, p.width - 44, 0, 4)), 0, 4);
    }
  }
  p.mouseDragged = updateM;
  p.mousePressed = updateM;
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 60, R = p.width - 28, T = 62, B = p.height - 52;
    var plotW = R - L, plotH = B - T, yMax = 700;
    function Y(v) { return B - (v / yMax) * plotH; }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 700; g += 175) { p.line(L, Y(g), R, Y(g)); }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 700; g += 175) { p.text("$" + g, L - 8, Y(g)); }

    var slot = plotW / 5;
    var bw = Math.min(46, slot * 0.52);
    for (var i = 0; i < 5; i++) {
      var cx = L + (i + 0.5) * slot;
      var rc = revCosts[i], ec = errCosts[i], tot = rc + ec;
      p.noStroke();
      p.fill(36, 70, 216);
      p.rect(cx - bw / 2, Y(rc), bw, B - Y(rc));
      p.fill(255, 79, 31);
      p.rect(cx - bw / 2, Y(tot), bw, Y(rc) - Y(tot));

      if (i === m) {
        p.noFill();
        p.stroke(20, 24, 31);
        p.strokeWeight(2);
        p.rect(cx - bw / 2 - 4, Y(tot) - 4, bw + 8, B - Y(tot) + 8, 4);
      }

      p.noStroke();
      p.fill(i === m ? 20 : 110, i === m ? 24 : 118, i === m ? 31 : 129);
      p.textAlign(p.CENTER, p.BOTTOM);
      p.text("$" + tot, cx, Y(tot) - 8);
      p.textAlign(p.CENTER, p.TOP);
      p.text(labels[i], cx, B + 8);
      p.text(revCounts[i] + " rev", cx, B + 26);
    }

    var selTot = revCosts[m] + errCosts[m];
    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("Policy: " + labels[m] + " (" + revCounts[m] + "% reviewed)   |   Total $" + selTot, 24, 22);
    p.fill(36, 70, 216);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text("Review cost", R - 104, 22);
    p.fill(255, 79, 31);
    p.text("Auto-error cost", R, 22);
  };
}
```

## Tiered approval policies

A practical approval policy sorts every proposed tool call by reversibility and blast radius, using two cutoffs to form three paths:

- **Auto-run.** Read-only lookups, search queries, and reversible local drafts run without waiting.
- **Human review.** Actions with external or financial impact (customer emails, scoped refunds, configuration updates) pause until a reviewer decides.
- **Block or escalate.** Destructive bulk deletes or out-of-policy requests are refused immediately or routed to a senior owner.

Keeping low-risk calls automatic preserves reviewer attention for the small fraction of actions that can genuinely cause harm.

## Designing safe review steps

When a run pauses for approval, show the reviewer the exact facts needed for a fast, accurate choice: a short summary of the intent, the exact structured arguments (or a before/after diff), and the reason the policy flagged the call. Avoid dumping long chains of model reasoning as the primary evidence, because fluent text can sound convincing even when an argument is wrong.

Two technical safeguards close common gaps:

- **Bind approval to an argument hash.** Compute a cryptographic digest (such as SHA-256) over the canonical tool name and arguments when requesting approval. Before executing, recompute the digest and verify it matches. That stops a bug or retry from silently changing a `$45` refund into a `$450` refund after a human approves it.
- **Fail closed on timeouts.** Unanswered approval requests expire. When a timer runs out, cancel or park the action safely rather than approving it automatically.

When a reviewer rejects a proposal, return the rejection note to the agent as a tool observation so it can revise its arguments or stop cleanly.

## The formula

Suppose a batch of actions is grouped into risk tiers. Each action in tier $i$ has an error probability $p_i$ if run automatically, a harm cost $H_i$ when an error occurs, and there is a fixed human review cost $R$ per checked action. Assuming attentive review catches errors before execution, placing the cutoff at threshold $t$ gives:

$$
C(t) = \sum_{i:\, r_i \ge t} n_i R \;+\; \sum_{i:\, r_i < t} n_i p_i H_i
$$

Here $n_i$ is the number of actions in tier $i$ and $r_i$ is that tier's risk rank. An action belongs in the review queue whenever its expected auto-error cost $p_i H_i$ exceeds the review cost $R$. Notice the hidden constraint: if you flood reviewers with low-risk items, fatigue lowers the chance they catch real errors, so real total cost rises even faster than this simple model predicts.

## The worked example

Consider an illustrative batch of 100 proposed support-agent actions with a fixed review cost of $R = \$2.00$ per checked action:

| Tier | Actions ($n_i$) | Error prob ($p_i$) | Harm if wrong ($H_i$) | Expected error/action | Bucket error cost |
|---|---:|---:|---:|---:|---:|
| Low | 60 | 0.01 | \$5.00 | \$0.05 | \$3.00 |
| Medium-low | 20 | 0.03 | \$40.00 | \$1.20 | \$24.00 |
| Medium-high | 12 | 0.05 | \$200.00 | \$10.00 | \$120.00 |
| High | 8 | 0.10 | \$600.00 | \$60.00 | \$480.00 |

Compare every possible cutoff that reviews the top $m$ tiers:

- **Review none ($m = 0$):** \$0 reviewed + \$627 expected auto-error = **\$627**.
- **High only ($m = 1$, 8 reviewed):** \$16 review + \$147 auto-error = **\$163**.
- **High + Medium-high ($m = 2$, 20 reviewed):** \$40 review + \$27 auto-error = **\$67**. This is the lowest cost because both tiers have expected error above \$2.00 per action (\$60 and \$10).
- **Top 3 tiers ($m = 3$, 40 reviewed):** \$80 review + \$3 auto-error = **\$83**. Reviewing Medium-low costs \$2.00 to avoid only \$1.20 of expected harm.
- **Review all ($m = 4$, 100 reviewed):** \$200 review + \$0 auto-error = **\$200**. That is nearly three times costlier than the 20% policy and gives reviewers five times the volume.

## Code

This Python script evaluates all five policies and checks argument-digest binding for a refund tool call.

```python
import hashlib
import json

# Illustrative batch of 100 proposed agent actions across 4 risk tiers
tiers = [
    ("Low", 60, 0.01, 5.0),
    ("Medium-low", 20, 0.03, 40.0),
    ("Medium-high", 12, 0.05, 200.0),
    ("High", 8, 0.10, 600.0),
]
review_cost_each = 2.0
total_actions = sum(c for _, c, _, _ in tiers)

print("per-tier expected auto-error cost:")
for name, count, p_err, harm in tiers:
    per_action = p_err * harm
    bucket_err = count * per_action
    print(f"  {name:>11}: {count:2d} actions, ${round(per_action, 2):5.2f}/action, bucket ${round(bucket_err, 2):6.2f}")

print("\npolicy comparison (review top m tiers, fixed $2/review):")
best = None
for m in range(len(tiers) + 1):
    cutoff = len(tiers) - m
    auto_tiers = tiers[:cutoff]
    rev_tiers = tiers[cutoff:]
    rev_count = sum(c for _, c, _, _ in rev_tiers)
    rev_cost = rev_count * review_cost_each
    auto_err = sum(c * p_err * harm for _, c, p_err, harm in auto_tiers)
    total = rev_cost + auto_err
    label = "None" if m == 0 else "+".join(t[0] for t in reversed(rev_tiers))
    print(f"  {m} ({rev_count:3d} reviewed, {label:<30}): review ${rev_cost:5.1f}, auto-err ${auto_err:5.1f}, total ${total:5.1f}")
    if best is None or total < best[0]:
        best = (total, rev_count, label)

print(f"\noptimal: {best[2]} ({best[1]}/{total_actions} = {round(100 * best[1] / total_actions)}%) at ${best[0]:.1f}")

# Argument binding check: approve hash of exact payload before execution
def payload_digest(tool, args):
    canonical = json.dumps({"tool": tool, "args": args}, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]

approved = payload_digest("issue_refund", {"order_id": "ORD-77", "amount": 45})
same = payload_digest("issue_refund", {"amount": 45, "order_id": "ORD-77"})
tampered = payload_digest("issue_refund", {"order_id": "ORD-77", "amount": 450})
print("\ndigest check:")
print("  approved:", approved)
print("  reordered match:", same == approved)
print("  tampered match:", tampered == approved)
```

## Where this shows up in LLMs

Agent frameworks expose approval hooks or interrupt gates right before tool execution. When a flagged call fires, the runtime saves state to durable storage, notifies a reviewer with the structured payload, verifies the argument digest on resume, and executes only after explicit approval.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, why is reviewing Medium-low actions worse than auto-running them?",
      "options": [
        "Each Medium-low action costs $2.00 to review but only prevents $1.20 of expected error",
        "Medium-low actions never contain errors",
        "Reviewing Medium-low actions disables SHA-256 hashing",
        "Review cost drops to $0 for Medium-low actions"
      ],
      "answer": 0,
      "explain": "At p = 0.03 and harm = $40, expected auto-error is $1.20 per action, below the $2.00 review cost. Including that tier lifts total cost from $67 to $83."
    },
    {
      "q": "What should happen when a human approval request expires with no response?",
      "options": [
        "Automatically approve the action so the queue stays empty",
        "Retry the model turn until it drops the tool call",
        "Fail closed by cancelling or parking the action safely",
        "Switch the action to the Low-risk tier"
      ],
      "answer": 2,
      "explain": "Approval gates protect against irreversible harm. Defaulting to approve on silence defeats the gate completely."
    },
    {
      "q": "Why should execution check a digest of the canonical tool name and arguments against the approved request?",
      "options": [
        "To compress large JSON outputs before sending them back to the model",
        "To verify that the exact arguments the human reviewed have not changed before execution",
        "To avoid storing trace IDs on approved calls",
        "To make read-only queries run in parallel"
      ],
      "answer": 1,
      "explain": "Canonicalizing and hashing binds the approval to the exact payload. If a bug or retry mutates amount from 45 to 450, the digest check fails and blocks execution."
    },
    {
      "q": "What is the main operational risk of routing every agent action, including low-risk reads, to human reviewers?",
      "options": [
        "It prevents the model from calling any tools at all",
        "It eliminates all token usage on later turns",
        "It turns deterministic tools into random ones",
        "It inflates review cost and triggers approval fatigue, lowering catch rates on high-risk actions"
      ],
      "answer": 3,
      "explain": "In the worked example, reviewing all 100 actions raises cost to $200 (nearly 3x the $67 optimal policy) and floods reviewers with low-risk checks."
    }
  ]
}
```
