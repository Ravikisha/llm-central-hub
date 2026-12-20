---
title: "Load testing and capacity"
summary: "Model queuing delay near saturation, link concurrency to arrival rate with Little's Law, and run open-loop load tests that catch real latency spikes."
---

An LLM server that answers one request in 100 milliseconds does not answer ten concurrent requests per second in 100 milliseconds. As arrival rate approaches serving capacity, requests stop going straight to the GPU and wait in a queue. Latency stays nearly flat at low utilization, then climbs steeply near saturation. Load testing finds that knee before users hit it during a traffic spike.

Drag left and right in the sketch below to move the arrival rate $\lambda$ from 1.0 to 9.6 requests per second against a service capacity of $\mu = 10$ requests per second. Watch the orange marker on the cobalt queue-wait curve and compare how quickly wait time and concurrency $L$ jump once utilization passes 80%.

```p5
// @title Queue delay and concurrency near saturation
// @height 340
// @caption Drag left and right to change arrival rate and watch wait time explode near 10 req/s.
function sketch(p, size) {
  var mu = 10.0;
  var lam = 8.0;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function updateLam() {
    var L = 58, R = p.width - 28;
    lam = p.constrain(p.map(p.mouseX, L, R, 1.0, 9.6), 1.0, 9.6);
  }

  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateLam();
    }
  };

  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateLam();
    }
  };

  function waitQ(rate) {
    var rho = rate / mu;
    return rho / (mu * (1.0 - rho));
  }

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 58, R = p.width - 28, T = 44, B = p.height - 54;
    var yMax = 2.5;
    function X(r) { return L + ((r - 0) / 10.0) * (R - L); }
    function Y(s) { return B - (Math.min(s, yMax) / yMax) * (B - T); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    for (var gy = 0; gy <= 2.5; gy += 0.5) {
      p.line(L, Y(gy), R, Y(gy));
    }
    for (var gx = 2; gx <= 10; gx += 2) {
      p.line(X(gx), T, X(gx), B);
    }

    p.stroke(20, 24, 31);
    p.line(L, B, R, B);
    p.line(L, T, L, B);

    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.RIGHT, p.CENTER);
    for (var yl = 0; yl <= 2.5; yl += 0.5) {
      p.text(yl.toFixed(1) + " s", L - 8, Y(yl));
    }
    p.textAlign(p.CENTER, p.TOP);
    for (var xl = 0; xl <= 10; xl += 2) {
      p.text(xl, X(xl), B + 6);
    }
    p.text("arrival rate lambda (req/s), capacity mu = 10 req/s", (L + R) / 2, B + 26);

    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    p.line(L, Y(0.1), R, Y(0.1));

    p.stroke(36, 70, 216);
    p.strokeWeight(3);
    var px = X(0.2), py = Y(waitQ(0.2));
    for (var r = 0.3; r <= 9.61; r += 0.1) {
      var nx = X(r), ny = Y(waitQ(r));
      p.line(px, py, nx, ny);
      px = nx;
      py = ny;
    }

    var rho = lam / mu;
    var wq = waitQ(lam);
    var w = wq + 0.1;
    var conc = lam * w;

    var mx = X(lam), my = Y(wq);
    p.stroke(255, 79, 31);
    p.strokeWeight(1.5);
    p.line(mx, B, mx, my);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(mx, my, 11);

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("lambda " + lam.toFixed(1) + "  rho " + rho.toFixed(2) + "  Wq " + wq.toFixed(3) + " s  W " + w.toFixed(3) + " s  L " + conc.toFixed(2), L, T - 10);

    p.fill(14, 140, 122);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text("mean service time: 0.1 s", L + 8, Y(0.1) - 6);
  };
}
```

## Arrival rate, concurrency and Little's Law

Load engineers track three quantities: arrival rate ($\lambda$, requests per second), total time a request spends in the system ($W$, seconds) and average number of in-flight requests ($L$). In any stable system where arrivals match completions, Little's Law ties all three together:

$$L = \lambda W$$

Here $L$ is the average concurrency, $\lambda$ is the request arrival rate and $W$ is the mean end-to-end latency (queue wait plus service time). If a service gets twice as slow while keeping the same traffic rate, twice as many requests sit in flight at once, consuming twice as much memory and KV-cache space.

## Why latency shoots up near capacity

To build intuition before running a real benchmark, look at a classic single-server analytical model (an M/M/1 queue, where arrivals are random and service times vary exponentially). Real batched GPU servers behave differently at fine detail, yet they share the same sharp knee as utilization approaches 1. With service capacity $\mu$ (requests per second) and utilization $\rho = \lambda / \mu < 1$:

$$W_q = \frac{\rho}{\mu (1 - \rho)}, \qquad W = W_q + \frac{1}{\mu}$$

Here $W_q$ is mean wait time in the queue, $\rho$ is utilization, $\mu$ is maximum service rate and $1 / \mu$ is mean service time with no queuing. The $(1 - \rho)$ term in the denominator explains why the curve bends violently upward: cutting remaining headroom in half doubles the wait time.

## Open-loop versus closed-loop load tests

A **closed-loop** load generator keeps a fixed number of virtual workers $C$. Each worker sends one request, waits for the reply, then sends the next. By Little's Law, its actual arrival rate is $\lambda = C / W$. If the server slows down and $W$ doubles, the test generator silently halves the incoming traffic, hiding the pileup that real users would trigger.

An **open-loop** load generator schedules requests on a fixed clock regardless of how slow the server gets. Use open-loop step ramps (holding each arrival rate steady for several minutes) to measure where time to first token (TTFT), inter-token latency (ITL) and queue depth cross your service targets.

## The worked example

Take an illustrative service with effective capacity $\mu = 10$ requests per second (mean service time $1/\mu = 0.100$ s):

| Arrival rate $\lambda$ (req/s) | Utilization $\rho$ | Queue wait $W_q$ (s) | Total time $W$ (s) | Concurrency $L$ |
|---|---|---|---|---|
| 2.0 | 0.20 | 0.025 | 0.125 | 0.250 |
| 5.0 | 0.50 | 0.100 | 0.200 | 1.000 |
| 7.0 | 0.70 | 0.233 | 0.333 | 2.333 |
| 8.0 | 0.80 | 0.400 | 0.500 | 4.000 |
| 9.0 | 0.90 | 0.900 | 1.000 | 9.000 |
| 9.5 | 0.95 | 1.900 | 2.000 | 19.000 |

Notice the jump between 80% and 95% utilization. Traffic rises from 8.0 to 9.5 requests per second, an increase of 18.75%. Yet mean queue wait grows from 0.400 s to 1.900 s (4.75 times longer), and in-flight concurrency jumps from 4.0 to 19.0 requests.

Now compare a closed-loop test pinned at $C = 4$ workers. When total latency is $W = 0.500$ s, the test sends $4 / 0.500 = 8.0$ requests per second. If a bad model release slows responses to $W = 1.000$ s, the closed-loop generator drops to $4 / 1.000 = 4.0$ requests per second instead of stressing the server at 8.0.

## Code

This script reproduces the table, the 80% to 95% jump and the closed-loop traffic drop.

```python
mu = 10.0  # requests per second
service_time = 1.0 / mu
rates = [2.0, 5.0, 7.0, 8.0, 9.0, 9.5]

print("rate  rho    Wq_s   W_s    L_conc")
for lam in rates:
    rho = lam / mu
    wq = rho / (mu * (1.0 - rho))
    w = wq + service_time
    conc = lam * w
    print(f"{lam:4.1f}  {rho:5.2f}  {wq:5.3f}  {w:5.3f}  {conc:6.3f}")

wq_80 = 0.80 / (mu * (1.0 - 0.80))
wq_95 = 0.95 / (mu * (1.0 - 0.95))
print("traffic_gain_80_to_95", round((9.5 - 8.0) / 8.0, 4))
print("wait_ratio_95_over_80", round(wq_95 / wq_80, 3))

# Closed-loop load generator pinned at 4 virtual users
fixed_concurrency = 4
print("closed_rps_fast", round(fixed_concurrency / 0.500, 3))
print("closed_rps_slow", round(fixed_concurrency / 1.000, 3))
```

Expected output matches the table row by row, followed by `traffic_gain_80_to_95 0.1875`, `wait_ratio_95_over_80 4.75`, `closed_rps_fast 8.0` and `closed_rps_slow 4.0`.

## Where this shows up in LLMs

LLM serving engines use continuous batching, so throughput rises with concurrency until compute or KV-cache memory runs out. After that ceiling, new prompts queue before prefill, spiking TTFT, while overly large batches stretch ITL for every streaming user. Always run open-loop load tests with realistic prompt and output length distributions, because long outputs hold KV-cache slots much longer than short replies.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, moving arrival rate from 8.0 to 9.5 req/s adds 18.75% more traffic. By what factor does mean queue wait grow?",
      "options": [
        "1.19 times",
        "2.00 times",
        "4.75 times",
        "9.50 times"
      ],
      "answer": 2,
      "explain": "Queue wait rises from 0.400 s to 1.900 s, which is 4.75 times longer. Near saturation, wait time grows far faster than arrival rate because of the (1 - rho) denominator."
    },
    {
      "q": "Why can a closed-loop load test hide a latency collapse during an incident simulation?",
      "options": [
        "When responses slow down, fixed virtual users automatically send fewer requests per second",
        "Closed-loop tests cannot send HTTP POST requests",
        "Closed-loop tests measure throughput in tokens rather than requests",
        "Virtual users always time out before the server sees a queue"
      ],
      "answer": 0,
      "explain": "With fixed concurrency C, arrival rate equals C / W. Doubling latency W cuts the offered load in half, preventing the queue from growing the way real open-loop traffic would."
    },
    {
      "q": "A service receives 9.0 req/s and averages 1.0 s end-to-end latency. By Little's Law, what is the average number of in-flight requests?",
      "options": [
        "1.0",
        "9.0",
        "10.0",
        "0.9"
      ],
      "answer": 1,
      "explain": "Little's Law gives L = lambda * W = 9.0 * 1.0 = 9.0 concurrent requests on average."
    },
    {
      "q": "Why should LLM load tests vary prompt and output lengths instead of replaying one short prompt?",
      "options": [
        "Short prompts bypass the tokenizer",
        "Longer sequences are always faster due to caching",
        "Load generators only support variable-length payloads",
        "Long outputs hold KV-cache memory and decode slots longer, triggering queuing sooner"
      ],
      "answer": 3,
      "explain": "Realistic length distributions expose KV-cache exhaustion, prefill stalls and inter-token latency spikes that uniform short prompts miss."
    }
  ]
}
```
