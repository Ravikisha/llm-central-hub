---
title: "Tool use reliability"
summary: "Multi-step agents multiply per-step failure rates, so schema checks, bounded retries, timeouts and partial-failure reports keep chains dependable."
---

A single tool call that succeeds 90% of the time sounds fine. Put six of those calls in a row, and the chain succeeds barely half the time. Real agent runs hit network timeouts, rate limits, malformed JSON and missing fields. Reliability engineering turns fragile sequences into predictable workflows.

Drag left and right in the sketch below to change the per-step failure rate from 1% to 30%. The cobalt bars show the probability that the chain is still alive after each step with no retries. The teal bars show the same chain with one independent retry per step.

```p5
// @title How per-step failure compounds across a chain
// @height 340
// @caption Drag left and right to change the per-step failure rate. Default is 10%.
function sketch(p, size) {
  var failRate = 0.10;
  var steps = 6;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    failRate = p.constrain(p.map(p.mouseX, 40, p.width - 20, 0.01, 0.30), 0.01, 0.30);
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 56, R = p.width - 24, T = 52, B = p.height - 48;
    var plotW = R - L;
    var plotH = B - T;
    function Y(prob) { return B - prob * plotH; }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var g = 0; g <= 4; g++) {
      var gv = g * 0.25;
      p.line(L, Y(gv), R, Y(gv));
    }
    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (g = 0; g <= 4; g++) {
      p.text(Math.round(g * 25) + "%", L - 8, Y(g * 0.25));
    }

    var slot = plotW / steps;
    var bw = Math.min(26, slot * 0.32);
    for (var k = 1; k <= steps; k++) {
      var pNoRetry = Math.pow(1 - failRate, k);
      var pOneRetry = Math.pow(1 - failRate * failRate, k);
      var cx = L + (k - 0.5) * slot;

      p.noStroke();
      p.fill(36, 70, 216);
      p.rect(cx - bw - 2, Y(pNoRetry), bw, B - Y(pNoRetry));
      p.fill(14, 140, 122);
      p.rect(cx + 2, Y(pOneRetry), bw, B - Y(pOneRetry));

      p.fill(110, 118, 129);
      p.textAlign(p.CENTER, p.TOP);
      p.text("Step " + k, cx, B + 8);

      if (k === steps) {
        p.fill(255, 79, 31);
        p.circle(cx - bw / 2 - 2, Y(pNoRetry), 8);
        var labelGap = Math.abs(Y(pNoRetry) - Y(pOneRetry)) < 18 ? 14 : 0;
        p.fill(20, 24, 31);
        p.textAlign(p.CENTER, p.BOTTOM);
        p.text(Math.round(pNoRetry * 100) + "%", cx - bw / 2 - 2, Y(pNoRetry) - 6);
        p.text(Math.round(pOneRetry * 100) + "%", cx + bw / 2 + 2, Y(pOneRetry) - 6 - labelGap);
      }
    }

    p.textAlign(p.LEFT, p.CENTER);
    p.fill(20, 24, 31);
    p.text("Per-step failure rate: " + (failRate * 100).toFixed(1) + "%", L, 20);
    p.textAlign(p.RIGHT, p.CENTER);
    p.fill(14, 140, 122);
    p.text("1 retry", R, 20);
    p.fill(36, 70, 216);
    p.text("No retries", R - 64, 20);
  };
}
```

## Four layers of tool reliability

**Schema validation.** Never execute a tool call until its arguments match the expected keys, types and value ranges. If the model drops a required field or passes text where a number is required, reject the call locally before hitting any outside service. That catches permanent errors immediately instead of wasting retries.

**Bounded retries.** Retry only transient errors such as temporary network drops or rate-limit responses. Set a small cap on attempts, and pause longer between tries (exponential backoff with random jitter) so a struggling service is not flooded. Repeating a call with bad arguments produces the same error every time.

**Timeouts.** Every external call needs a hard deadline. Without a timeout, one hung socket stalls the entire agent run and holds open memory and worker slots. Treat a timeout as a failed attempt, and retry only if the tool is safe to repeat.

**Partial failure.** When step 4 of 6 fails after steps 1 to 3 succeeded, do not pretend nothing happened. Return a structured status showing which steps completed, which step failed, and whether earlier writes were left in place or rolled back. That lets a caller or human reviewer recover cleanly.

**Transient versus permanent errors.** Treat these two classes differently in your wrapper code. Transient failures include timeouts, brief network resets and rate-limit responses; waiting briefly and trying again often works. Permanent failures include missing required arguments, invalid types, unknown IDs and permission denials; retrying them wastes time and budget. Return permanent errors straight to the caller so the model can correct its call or escalate to a person.

**Retries and side effects.** Before enabling automatic retries on any tool, ask whether repeating the call is safe. Read-only lookups can be retried freely. Calls that send messages, write records or move money should carry an idempotency key so a retried call after a timeout does not perform the action twice.

## The formula

Suppose a chain has $n$ sequential steps, each failing independently with probability $p$. With no retries, every step must succeed on its first try:

$$
P_{\text{chain}} = (1 - p)^n
$$

With up to $r$ independent retries per step, each step gets $r + 1$ total attempts. It fails only if every attempt fails:

$$
P_{\text{retry}} = \left(1 - p^{r+1}\right)^n
$$

Here $p$ is the per-step failure rate, $n$ is the number of sequential steps, and $r$ is the maximum number of retries per step. This formula assumes failures are independent across attempts. When an error is permanent (such as an invalid schema), retries share the same failure and the formula overstates reliability.

## The worked example

Take an illustrative 6-step chain ($n = 6$) with a per-step failure rate of $p = 0.10$ (so each attempt succeeds with probability $0.90$).

First, compute step-by-step survival with no retries ($r = 0$):

| After step | Calculation | Success probability |
|---|---|---|
| 1 | $0.90^1$ | 0.900 (90.0%) |
| 2 | $0.90^2$ | 0.810 (81.0%) |
| 3 | $0.90^3$ | 0.729 (72.9%) |
| 4 | $0.90^4$ | 0.656 (65.6%) |
| 5 | $0.90^5$ | 0.590 (59.0%) |
| 6 | $0.90^6$ | 0.531 (53.1%) |

Nearly half of all runs fail before finishing step 6. Now allow 1 independent retry ($r = 1$, two attempts max per step). A single step fails only if both attempts fail: $0.10^2 = 0.01$, so step success rises to $0.99$. Across 6 steps, $(1 - 0.01)^6 = 0.99^6 = 0.941$ (94.1%).

With 2 independent retries ($r = 2$, three attempts max), per-step failure drops to $0.10^3 = 0.001$, and chain success rises to $0.999^6 = 0.994$ (99.4%).

Lower failure rates behave the same way, just less dramatically. At $p = 0.05$, a 6-step chain succeeds $0.95^6 = 0.735$ of the time with no retries, and $0.9975^6 = 0.985$ with one retry.

What is the extra cost of 1 retry when $p = 0.10$? On any step that is reached, the first attempt runs with probability $1$ and the retry runs only if the first failed (probability $0.10$), so each step averages $1.10$ attempts. Over 6 steps, that is at most $6 \times 1.10 = 6.60$ calls on average, a modest overhead for jumping from 53.1% to 94.1%.

## Code

The Python block reproduces every probability above and demonstrates a tiny local validator that rejects a bad schema without wasting a retry.

```python
def chain_success(p, steps, retries=0):
    step_fail = p ** (retries + 1)
    return (1.0 - step_fail) ** steps

p = 0.10
n = 6

print("no-retry survival by step (p=0.10):")
for k in range(1, n + 1):
    print(f"  step {k}: {round(chain_success(p, k, 0), 3)}")

for r in (0, 1, 2):
    prob = chain_success(p, n, r)
    print(f"p={p}, n={n}, retries={r}: {round(prob, 3)}")

for r in (0, 1):
    prob = chain_success(0.05, n, r)
    print(f"p=0.05, n={n}, retries={r}: {round(prob, 3)}")

# Expected calls per step with 1 retry when p=0.10
expected_per_step = 1.0 + p
print("expected attempts per step (r=1):", round(expected_per_step, 2))
print("upper-bound calls for 6 steps:", round(n * expected_per_step, 2))

# Schema validation stops permanent errors before any retry runs
def validate_args(args):
    if not isinstance(args.get("order_id"), str) or not args["order_id"].strip():
        return False, "missing or invalid order_id"
    if not isinstance(args.get("limit"), int) or args["limit"] <= 0:
        return False, "limit must be a positive int"
    return True, "ok"

def call_with_guard(args, max_retries=2):
    ok, msg = validate_args(args)
    if not ok:
        return {"status": "schema_error", "attempts": 0, "reason": msg}
    return {"status": "ok", "attempts": 1, "reason": "validated"}

print("bad args:", call_with_guard({"order_id": "A1", "limit": -3}))
print("good args:", call_with_guard({"order_id": "A1", "limit": 5}))
```

Expected output:

```text
no-retry survival by step (p=0.10):
  step 1: 0.9
  step 2: 0.81
  step 3: 0.729
  step 4: 0.656
  step 5: 0.59
  step 6: 0.531
p=0.1, n=6, retries=0: 0.531
p=0.1, n=6, retries=1: 0.941
p=0.1, n=6, retries=2: 0.994
p=0.05, n=6, retries=0: 0.735
p=0.05, n=6, retries=1: 0.985
expected attempts per step (r=1): 1.1
upper-bound calls for 6 steps: 6.6
bad args: {'status': 'schema_error', 'attempts': 0, 'reason': 'limit must be a positive int'}
good args: {'status': 'ok', 'attempts': 1, 'reason': 'validated'}
```

## Where this shows up in LLMs

Agent runtimes wrap every model-generated tool call in these guards. A schema validator rejects malformed arguments locally and passes the error text back to the model so it can fix its call. Timeouts, bounded retries and partial-failure reports keep external API glitches from turning a multi-step task into silent corruption.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example with p = 0.10 and no retries, what is the probability that a 6-step chain succeeds?",
      "options": [
        "0.900",
        "0.531",
        "0.400",
        "0.941"
      ],
      "answer": 1,
      "explain": "Chain success multiplies each step's success probability: 0.90 to the sixth power equals 0.531. The value 0.941 applies only after adding one independent retry per step."
    },
    {
      "q": "Why should a tool call that fails schema validation not be retried automatically?",
      "options": [
        "Schema errors always require restarting the entire server",
        "JSON parsers refuse to run twice",
        "Retrying adds extra latency only on the first step",
        "Sending the exact same invalid arguments fails the exact same way every time"
      ],
      "answer": 3,
      "explain": "Retries help only when a failure is transient and independent across attempts. An invalid argument must be rejected locally so the caller or model can fix it."
    },
    {
      "q": "Adding one independent retry when p = 0.10 raises 6-step success from 0.531 to which value?",
      "options": [
        "0.941",
        "0.735",
        "0.810",
        "0.994"
      ],
      "answer": 0,
      "explain": "With one retry, each step fails only if both attempts fail (0.01). Across 6 steps, 0.99 to the sixth power is 0.941. The value 0.994 requires two retries."
    },
    {
      "q": "When step 4 of a 6-step workflow times out after steps 1 to 3 wrote changes, what should the tool wrapper return?",
      "options": [
        "An empty success message so the agent keeps going",
        "Only the raw timeout string with no step history",
        "A structured partial-failure status listing completed steps and the failed step",
        "A reset signal that hides steps 1 to 3"
      ],
      "answer": 2,
      "explain": "Recording which steps already finished lets the caller decide whether to resume from step 4 or roll back earlier writes, preventing duplicate side effects or silent loss."
    }
  ]
}
```
