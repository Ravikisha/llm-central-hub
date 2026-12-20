---
title: "Cloud and Kubernetes for AI"
summary: "AI workloads mix CPU services with scarce GPU memory. Cluster scheduling, bin-packing, and autoscaling decide utilization and how fast traffic spikes recover."
---

Running an AI product in the cloud looks different from running a standard web API. A typical web pod asks for a fraction of a CPU core and a few hundred megabytes of RAM, so many fit easily on one machine. An LLM inference pod asks for tens of gigabytes of dedicated GPU memory, and it takes tens of seconds to boot and load weights. Poor scheduling strands expensive memory and leaves users waiting during traffic spikes.

Drag left and right in the sketch below to change how much GPU memory each of 6 inference replicas requests (from 10 GB to 50 GB) on a cluster of 80 GB GPU nodes (illustrative). Watch how many nodes the scheduler must allocate and how much GPU memory is left stranded as unusable fragments.

```p5
// @title GPU node bin-packing and stranded memory
// @height 340
// @caption Drag left and right to change per-pod VRAM request (6 replicas on 80 GB nodes).
function sketch(p, size) {
  var podGB = 30;
  var nodeCap = 80;
  var replicas = 6;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    podGB = Math.round(p.constrain(p.map(p.mouseX, 60, p.width - 60, 10, 50), 10, 50));
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var nodes = [];
    for (var r = 0; r < replicas; r++) {
      var placed = false;
      for (var i = 0; i < nodes.length; i++) {
        if (nodes[i] + podGB <= nodeCap) {
          nodes[i] += podGB;
          placed = true;
          break;
        }
      }
      if (!placed) { nodes.push(podGB); }
    }
    var nNodes = nodes.length;
    var totalCap = nNodes * nodeCap;
    var totalUsed = replicas * podGB;
    var stranded = totalCap - totalUsed;
    var util = (totalUsed / totalCap) * 100;
    var L = 40, R = p.width - 40, T = 58, B = p.height - 62;
    var gap = 14;
    var barW = Math.min(82, (R - L - gap * (nNodes - 1)) / Math.max(1, nNodes));
    var startX = (p.width - (barW * nNodes + gap * (nNodes - 1))) / 2;
    for (var j = 0; j < nNodes; j++) {
      var x = startX + j * (barW + gap);
      p.stroke(20, 24, 31, 30);
      p.strokeWeight(1);
      p.fill(250, 250, 251);
      p.rect(x, T, barW, B - T, 4);
      var countHere = Math.round(nodes[j] / podGB);
      for (var k = 0; k < countHere; k++) {
        var ph = (podGB / nodeCap) * (B - T);
        var py = B - (k + 1) * ph;
        p.fill(36, 70, 216);
        p.stroke(250, 250, 251);
        p.rect(x + 2, py + 1, barW - 4, ph - 2, 3);
      }
      var freeGB = nodeCap - nodes[j];
      if (freeGB > 0) {
        var fh = (freeGB / nodeCap) * (B - T);
        p.noStroke();
        p.fill(255, 79, 31);
        p.textSize(13);
        p.textAlign(p.CENTER, p.CENTER);
        if (fh > 18) { p.text(freeGB + " GB free", x + barW / 2, T + fh / 2); }
      }
      p.noStroke();
      p.fill(110, 118, 129);
      p.textSize(13);
      p.textAlign(p.CENTER, p.TOP);
      p.text("Node " + (j + 1), x + barW / 2, B + 8);
    }
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Pod request: " + podGB + " GB  |  Nodes needed: " + nNodes, L, 18);
    p.fill(14, 140, 122);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("Utilization: " + util.toFixed(1) + "%  (" + stranded + " GB stranded)", R, 18);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    p.text("Capacity per node: 80 GB (illustrative)  |  Pods per node: " + Math.floor(nodeCap / podGB), p.width / 2, p.height - 26);
  };
}
```

## The idea

Container orchestrators such as Kubernetes manage fleets of machines using **node pools**. In an AI stack, you split CPU-only node pools (running API gateways, retrieval clients, and ETL jobs) from GPU node pools (running model inference and fine-tuning). That separation stops lightweight stateless code from holding onto expensive GPU hosts.

Inside the cluster, each workload runs as one or more **pods**, with explicit resource **requests** (what the scheduler reserves) and **limits** (the ceiling enforced at runtime). Unlike CPU time, which can be sliced smoothly across many pods, GPU memory is usually allocated as a rigid chunk per replica. That creates **bin-packing fragmentation**: if a node has 80 GB of GPU memory and each replica needs 30 GB, two pods fit (60 GB used) and the remaining 20 GB sits stranded because no third replica fits inside it.

Autoscaling adds a second constraint: **cold-start latency**. A stateless web pod starts in a second or two. A GPU inference pod often needs to pull a node from the cloud provider, download multi-gigabyte weight shards, initialize GPU kernels, and pass readiness probes. If traffic surges abruptly, horizontal pod autoscaling (HPA) lags behind until new replicas finish warming up. Scale-to-zero saves money for idle batch jobs or low-traffic internal tools, but user-facing APIs usually keep a warm minimum replica count (and use cached local images or node-level weight caches) to absorb bursts.

## The formula

To size how many replicas a serving pool needs for steady traffic, start with Little's Law from queueing theory:

$$
L = \lambda \cdot W
$$

Here $L$ is the average number of concurrent in-flight requests, $\lambda$ is the request arrival rate (requests per second), and $W$ is the mean end-to-end latency per request (seconds). If each replica handles at most $c$ concurrent requests safely and you keep a headroom factor $h$ (such as $1.2$ for 20% slack), the target replica count is:

$$
R = \left\lceil \frac{h \cdot L}{c} \right\rceil
$$

Once $R$ replicas are packed onto $M$ nodes of capacity $C$ each, cluster memory utilization is $U = \frac{\sum_{i=1}^{R} r_i}{M \cdot C}$, where $r_i$ is the memory requested by replica $i$. The stranded memory is $M \cdot C - \sum r_i$.

## The worked example

Consider an illustrative inference API serving steady traffic of $\lambda = 12$ requests/second with mean latency $W = 1.5$ seconds. Each replica handles up to $c = 4$ concurrent requests, and you configure 20% headroom ($h = 1.2$).

1. **In-flight concurrency.** By Little's Law, $L = 12 \times 1.5 = 18.0$ concurrent requests.
2. **Replica count.** Without headroom, you need $\lceil 18.0 / 4 \rceil = 5$ replicas. With 20% headroom, $R = \lceil (1.2 \times 18.0) / 4 \rceil = \lceil 5.4 \rceil = 6$ replicas.
3. **Bin-packing at 30 GB per replica (BF16).** On 80 GB GPU nodes, each node fits $\lfloor 80 / 30 \rfloor = 2$ replicas (60 GB used, 20 GB free). Six replicas require 3 nodes: 180 GB used out of 240 GB total, leaving 60 GB stranded (75.0% utilization).
4. **Bin-packing at 24 GB per replica (quantized).** Each 80 GB node now fits $\lfloor 80 / 24 \rfloor = 3$ replicas (72 GB used, 8 GB free). Six replicas fit on just 2 nodes: 144 GB used out of 160 GB total, leaving only 16 GB stranded (90.0% utilization). Quantization cut the node bill by one third here not only by reducing memory, but by packing cleanly into 80 GB.
5. **Cold-start spike gap.** Six replicas at $c = 4$ and $W = 1.5$ s sustain $6 \times 4 / 1.5 = 16.0$ requests/second. If traffic suddenly jumps to 20.0 requests/second, there is a deficit of 4.0 requests/second. During an illustrative 45-second cold start for new replicas to load weights, $4.0 \times 45 = 180.0$ extra requests pile up in the queue (or time out if the queue is capped).

## Code

This Python block reproduces Little's Law sizing, First-Fit GPU bin-packing, and the cold-start backlog.

```python
import math

arrival_rate = 12.0       # requests/s (illustrative)
mean_latency = 1.5        # seconds
concurrency_per_pod = 4
headroom = 1.2

in_flight = arrival_rate * mean_latency
min_replicas = math.ceil(in_flight / concurrency_per_pod)
target_replicas = math.ceil(in_flight * headroom / concurrency_per_pod)
print("in_flight_L:", round(in_flight, 2))
print("min_replicas:", min_replicas, "target_replicas:", target_replicas)

def pack_first_fit(replicas, pod_vram, cap=80):
    nodes = []
    for _ in range(replicas):
        for i, used in enumerate(nodes):
            if used + pod_vram <= cap:
                nodes[i] += pod_vram
                break
        else:
            nodes.append(pod_vram)
    total_cap = len(nodes) * cap
    total_used = sum(nodes)
    stranded = total_cap - total_used
    return nodes, len(nodes), total_used, stranded, round(total_used / total_cap * 100, 1)

for label, vram in [("BF16_30GB", 30), ("Quantized_24GB", 24)]:
    nodes, count, used, stranded, util = pack_first_fit(target_replicas, vram)
    print(f"{label}: pods_per_node={80 // vram}, nodes={nodes}, count={count}, used_GB={used}, stranded_GB={stranded}, util_pct={util}")

spike_rate = 20.0
current_cap = target_replicas * concurrency_per_pod / mean_latency
deficit = spike_rate - current_cap
cold_start_sec = 45
print("current_cap_rps:", round(current_cap, 2), "deficit_rps:", round(deficit, 2))
print("queued_during_cold_start:", round(deficit * cold_start_sec, 1))
```

## Where this shows up in LLMs

Production LLM platforms run separate Kubernetes node pools for CPU API gateways, embedding workers, and GPU inference engines. Teams often pair autoscaling on GPU queue depth or KV-cache occupancy (rather than raw CPU percentage, which stays flat during GPU inference) with pre-warmed image caches to shrink cold starts. Batch evaluation and offline indexing jobs run on preemptible or scale-to-zero GPU pools where startup delay costs far less than idle hardware.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example, how many 80 GB nodes does the scheduler need for 6 replicas requesting 30 GB each, and why?",
      "options": [
        "2 nodes, because 6 x 30 is 180 and close to 160",
        "4 nodes, because GPU pods must run one per node",
        "6 nodes, because headroom doubles the node count",
        "3 nodes, because each 80 GB node fits only 2 replicas of 30 GB and leaves 20 GB stranded"
      ],
      "answer": 3,
      "explain": "Two 30 GB pods use 60 GB, leaving 20 GB free on each node. That 20 GB is too small for a third 30 GB pod, so 6 pods require 3 nodes."
    },
    {
      "q": "Why is raw CPU utilization usually a poor autoscaling trigger for LLM inference pods?",
      "options": [
        "Because Kubernetes does not measure CPU inside containers",
        "Because the bottleneck is usually GPU compute, KV-cache memory, or request queue depth rather than CPU saturation",
        "Because CPU usage drops to zero whenever weights are quantized",
        "Because Little's Law only applies to disk storage"
      ],
      "answer": 1,
      "explain": "A GPU serving worker can have a huge backlog of waiting prompts while its host CPU stays mostly idle. Scaling on queue depth or GPU memory occupancy tracks real pressure."
    },
    {
      "q": "According to the worked example, dropping a replica's VRAM request from 30 GB to 24 GB reduces cluster node count from 3 to 2. What happens to cluster memory utilization?",
      "options": [
        "It drops from 90.0% to 75.0%",
        "It stays at 75.0%",
        "It rises from 75.0% to 90.0%",
        "It rises to 100.0%"
      ],
      "answer": 2,
      "explain": "Three 24 GB pods fit on one 80 GB node (72 GB used, 8 GB stranded), giving 144 / 160 = 90.0% utilization across 2 nodes."
    },
    {
      "q": "Which workload is the best candidate for scale-to-zero GPU nodes despite 45-second cold starts?",
      "options": [
        "An overnight offline document-embedding batch job",
        "A live autocomplete API with a 300 ms latency target",
        "An interactive customer-support chat endpoint during peak hours",
        "A synchronous health-check proxy"
      ],
      "answer": 0,
      "explain": "Batch jobs tolerate a startup delay in exchange for paying nothing while idle. Live user-facing APIs usually keep a warm minimum replica pool."
    }
  ]
}
```
