---
title: "LoRA: Low-Rank Adaptation of Large Language Models"
summary: "Hu et al. (2021) froze pretrained weights and trained tiny low-rank adapter matrices alongside them, merging them back with zero inference overhead."
---

Hu, Shen, Wallis, Allen-Zhu, Li, Wang, Wang and Chen, "LoRA: Low-Rank Adaptation of Large Language Models" (2021). Full fine-tuning of a large language model updates every weight and requires storing a complete copy of the model and optimizer state for each task. This paper freezes the pretrained model and learns a compact low-rank update instead.

## The problem

Suppose you want to adapt a large pretrained model to ten different tasks. Full fine-tuning produces ten full-sized model checkpoints, and each training run needs GPU memory not just for the weights, but also for gradients and Adam's moving averages across every parameter.

Earlier adapter methods inserted small extra layers sequentially inside each transformer block, which reduced trainable parameters but added extra steps to the forward pass and increased inference latency.

## The contribution

LoRA (Low-Rank Adaptation) builds on the hypothesis that weight updates during downstream adaptation have low intrinsic rank. Instead of updating a full weight matrix $W_0 \in \mathbb{R}^{d \times k}$ directly, LoRA freezes $W_0$ and learns two much thinner matrices, $B \in \mathbb{R}^{d \times r}$ and $A \in \mathbb{R}^{r \times k}$, with rank $r \ll \min(d, k)$.

The update is simply $\Delta W = B A$. Because $B A$ has the exact same shape as $W_0$, once training finishes you can add it straight into $W_0$ before serving. That means zero extra latency at inference time, and you can switch tasks by keeping one frozen base model and swapping tiny $(A, B)$ files.

## The method

Read the diagram from the bottom up. The input $x$ passes through both the frozen pretrained matrix $W_0$ and the thin low-rank path ($A$ followed by $B$). Their outputs add together at the top.

```mermaid
flowchart TB
    Y["output h = W_0 x + (alpha / r) B A x"]
    W0["frozen pretrained W_0 (d x k)"] --> Y
    SC["scale by alpha / r"] --> Y
    B["trainable B (d x r), init zero"] --> SC
    A["trainable A (r x k), init random"] --> B
    X["input x"] --> W0
    X --> A
```

Written as an equation, the modified linear layer computes

$$
h = W_0 x + \frac{\alpha}{r}\, B A x
$$

Here $W_0$ is the frozen $d \times k$ pretrained weight matrix, $x$ is the input vector, $r$ is the chosen rank, $A$ is a trainable $r \times k$ matrix, $B$ is a trainable $d \times r$ matrix, and $\alpha$ is a constant scaling factor. Keeping $\alpha / r$ explicit reduces the need to retune the learning rate whenever you change $r$.

Initialization is important: $A$ starts with random Gaussian entries and $B$ starts at exact zero. That makes $\Delta W = B A = 0$ at step zero, so the adapted model begins at the exact pretrained behavior without disrupting it.

After training, the update merges into a single matrix:

$$
W = W_0 + \frac{\alpha}{r}\, B A
$$

During serving, computing $W x$ costs the exact same time and memory as the original model.

## The worked example

Start with a parameter count for a single square layer of size $d = 1024$ by $k = 1024$ using rank $r = 4$:

- **Full weight matrix $W_0$:** $1024 \times 1024 = 1{,}048{,}576$ trainable parameters.
- **LoRA matrix $A$ ($4 \times 1024$):** $4{,}096$ parameters.
- **LoRA matrix $B$ ($1024 \times 4$):** $4{,}096$ parameters.
- **Total LoRA parameters:** $4{,}096 + 4{,}096 = 8{,}192$, which is $8{,}192 / 1{,}048{,}576 = 1/128 = 0.0078125$ (about **0.78%**, a **128x** reduction).

Now trace the explicit matrix math on a tiny $2 \times 2$ layer ($d = 2, k = 2, r = 1$) with scaling $\alpha = 2$, so $\alpha / r = 2$:

$$
W_0 = \begin{bmatrix} 1 & 0 \\ 0 & 2 \end{bmatrix}, \quad A = \begin{bmatrix} 1 & 2 \end{bmatrix}, \quad B = \begin{bmatrix} 3 \\ 1 \end{bmatrix}, \quad x = \begin{bmatrix} 1 \\ 1 \end{bmatrix}
$$

1. **Unmerged forward pass.** $W_0 x = [1, 2]$. Then $A x = [1 \cdot 1 + 2 \cdot 1] = [3]$. Next $B (A x) = [9, 3]$. Scaling by $2$ gives $[18, 6]$. Adding to $W_0 x$ gives $h = [19, 8]$.
2. **Low-rank update matrix.** $\Delta W = B A = \begin{bmatrix} 3 & 6 \\ 1 & 2 \end{bmatrix}$. Scaling by $2$ gives $\begin{bmatrix} 6 & 12 \\ 2 & 4 \end{bmatrix}$.
3. **Merged weight matrix.** $W = W_0 + 2 B A = \begin{bmatrix} 7 & 12 \\ 2 & 6 \end{bmatrix}$.
4. **Merged forward pass.** $W x = [7 + 12, 2 + 6] = [19, 8]$, matching the unmerged output identically.

If $B$ were initialized to $[0, 0]^{\top}$, the adapter branch would output $[0, 0]$ and $h$ would equal $W_0 x = [1, 2]$ exactly.

## Try it in Python

This script verifies the $1024 \times 1024$ parameter ratio, checks zero initialization, and confirms that merged and unmerged forward passes agree.

```python
import numpy as np

# Parameter count: 1024 x 1024 layer at rank 4
d, k, r = 1024, 1024, 4
full = d * k
lora = r * k + d * r
print("full params:", full, "lora params:", lora)
print("fraction:", round(lora / full, 5), "reduction x:", full // lora)

# Tiny 2 x 2 explicit check with rank 1 and alpha = 2
W0 = np.array([[1.0, 0.0], [0.0, 2.0]])
A = np.array([[1.0, 2.0]])
B = np.array([[3.0], [1.0]])
x = np.array([1.0, 1.0])
scale = 2.0 / 1.0

unmerged = W0 @ x + scale * (B @ (A @ x))
delta = scale * (B @ A)
W_merged = W0 + delta
merged = W_merged @ x

print("delta (scaled BA):\n", delta)
print("W_merged:\n", W_merged)
print("unmerged:", unmerged, "merged:", merged, "match:", np.allclose(unmerged, merged))

# Zero initialization check
B_zero = np.zeros_like(B)
print("zero-init output equals W0 @ x:", np.allclose(W0 @ x + scale * (B_zero @ (A @ x)), W0 @ x))
```

Running it confirms `full params: 1048576`, `lora params: 8192`, `fraction: 0.00781`, `reduction x: 128`, exact output `[19. 8.]`, and `True` for both checks.

## What to reproduce

To test LoRA directly on a small language or vision model:

1. **Wrap a linear layer.** Freeze the original weight matrix, add trainable matrices $A$ (random Gaussian) and $B$ (zeros), and return `W0(x) + (alpha / r) * B(A(x))`.
2. **Apply to attention projections.** Attach LoRA to the query and value projections ($W_Q$ and $W_V$), the starting choice explored in the paper.
3. **Train and compare parameter counts.** Verify that optimizer states are created only for $A$ and $B$, lowering trainable parameter count and memory sharply.
4. **Sweep rank $r$ and merge.** Test small ranks such as $r = 1, 4, 8, 16$ on a small adaptation task, then merge $B A$ into $W_0$ and assert outputs match before and after merging.

## Where the paper stops

A low-rank update restricts $\Delta W$ to a small subspace. When a task differs radically from pretraining data (for example learning a brand-new language or heavy domain knowledge), low rank can underfit compared with full fine-tuning.

LoRA also still needs the full frozen base model in memory during training unless combined with quantization. Choosing which layers to adapt and which rank $r$ is large enough remains largely empirical.

### Where this shows up in LLMs

LoRA is the default parameter-efficient fine-tuning method across open-weight LLMs. Teams pair it with quantized base weights (such as QLoRA) to fine-tune multi-billion-parameter models on a single consumer GPU, and serving engines can load one base model while dynamically swapping dozens of small LoRA adapters per request.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why does LoRA initialize matrix A randomly and matrix B to zero?",
      "options": [
        "So that B A is zero at step 0, starting training from the exact pretrained weights",
        "Because zero matrices use less GPU memory",
        "So that gradients can never reach matrix A",
        "To force the rank of W_0 to become zero"
      ],
      "answer": 0,
      "explain": "At initialization, B = 0 makes delta W = B A = 0, so the model begins identically to W_0 while still letting gradients update B first and then A."
    },
    {
      "q": "For a 1024 x 1024 linear layer with rank r = 4, how many trainable parameters do LoRA matrices A and B contain together?",
      "options": [
        "4,096",
        "16,384",
        "8,192",
        "262,144"
      ],
      "answer": 2,
      "explain": "A is 4 x 1024 (4,096) and B is 1024 x 4 (4,096), totaling 8,192 parameters, which is 1/128 of the full 1,048,576 matrix."
    },
    {
      "q": "How does LoRA avoid adding extra latency at inference time?",
      "options": [
        "By dropping matrix A after training",
        "By merging the learned update (alpha / r) B A directly into W_0",
        "By deleting the attention layers",
        "By shrinking the input sequence length"
      ],
      "answer": 1,
      "explain": "Because (alpha / r) B A has the same dimensions as W_0, adding it once produces a single weight matrix W with identical inference cost."
    },
    {
      "q": "In the 2 x 2 worked example, if W_0 x = [1, 2] and (alpha / r) B A x = [18, 6], what must the merged product W x equal?",
      "options": [
        "[17, 4]",
        "[18, 12]",
        "[19, 6]",
        "[19, 8]"
      ],
      "answer": 3,
      "explain": "Matrix multiplication distributes over addition: (W_0 + (alpha / r) B A) x = [1, 2] + [18, 6] = [19, 8]."
    }
  ]
}
```
