---
title: "Assembly basics for performance"
summary: "Read just enough x86-64 assembly to spot stack spills, branch checks, scalar fallbacks, and fused multiply-add loops in compiler output."
---

You rarely need to write assembly by hand, yet reading ten lines of compiler output tells you immediately whether an optimisation actually took effect. Instead of guessing whether a loop vectorised, inlined a helper, or spilled variables to the stack, you can inspect the emitted instructions directly.

Click the three mode buttons in the sketch below to inspect illustrative x86-64 dot-product loop bodies across `-O0`, `-O2`, and `-O3` with 256-bit fused multiply-add (FMA). Watch the instruction count per element drop and see stack spills (`[rbp-...]`) disappear once variables live in registers.

```p5
// @title Comparing illustrative x86-64 dot-product loops
// @height 340
// @caption Click O0 scalar, O2 scalar, or O3 AVX FMA to inspect the inner loop clues.
function sketch(p, size) {
  var mode = 0;
  var names = ["O0 scalar (stack)", "O2 scalar (regs)", "O3 AVX FMA (ymm)"];
  var meta = [
    { w: 1, k: 11, stack: 5, note: "Spills sum and i to [rbp-...]; scalar mulss/addss." },
    { w: 1, k: 6, stack: 0, note: "Variables in registers; still 1 float per iteration (ss)." },
    { w: 8, k: 5, stack: 0, note: "8 floats per vfmadd231ps (ymm); 8x fewer iterations." }
  ];
  var lines = [
    [
      "mov   rax, [rbp-16]          ; stack read i",
      "movss xmm0, [rdi + rax*4]    ; load a[i]",
      "mulss xmm0, [rsi + rax*4]    ; scalar mul",
      "movss xmm1, [rbp-4]          ; stack read sum",
      "addss xmm1, xmm0             ; scalar add",
      "movss [rbp-4], xmm1          ; stack write sum",
      "mov   rax, [rbp-16]          ; stack read i",
      "add   rax, 1 / mov [rbp-16], rax ; stack write i",
      "cmp   rax, rdx / jl .loop    ; loop check"
    ],
    [
      "vmovss xmm1, [rdi + rax*4]   ; load 1 float",
      "vmulss xmm1, xmm1, [rsi+rax*4] ; scalar mul",
      "vaddss xmm0, xmm0, xmm1      ; sum in xmm0",
      "add    rax, 1                ; step by 1",
      "cmp    rax, rdx              ; compare n",
      "jne    .loop                 ; branch"
    ],
    [
      "vmovups     ymm1, [rdi + rax*4]      ; 8 floats",
      "vfmadd231ps ymm0, ymm1, [rsi+rax*4]  ; 8 FMAs",
      "add         rax, 8                   ; step by 8",
      "cmp         rax, rdx                 ; compare n",
      "jne         .loop                    ; branch"
    ]
  ];

  function btnRect(i) { return { x: 24 + i * 160, y: 18, w: 148, h: 32 }; }
  function inR(mx, my, r) { return mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h; }

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  p.mousePressed = function () {
    for (var i = 0; i < 3; i++) {
      if (inR(p.mouseX, p.mouseY, btnRect(i))) { mode = i; return; }
    }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    p.textSize(13);

    for (var i = 0; i < 3; i++) {
      var r = btnRect(i), sel = i === mode;
      var colR = i === 0 ? 255 : (i === 1 ? 36 : 14);
      var colG = i === 0 ? 79 : (i === 1 ? 70 : 140);
      var colB = i === 0 ? 31 : (i === 1 ? 216 : 122);
      p.stroke(sel ? colR : 20, sel ? colG : 24, sel ? colB : 31, sel ? 255 : 30);
      p.strokeWeight(sel ? 2 : 1);
      p.fill(sel ? colR : 250, sel ? colG : 250, sel ? colB : 251, sel ? 24 : 255);
      p.rect(r.x, r.y, r.w, r.h, 6);
      p.noStroke();
      p.fill(sel ? colR : 20, sel ? colG : 24, sel ? colB : 31);
      p.textAlign(p.CENTER, p.CENTER);
      p.text(names[i], r.x + r.w / 2, r.y + r.h / 2);
    }

    var m = meta[mode], y = 76;
    p.stroke(20, 24, 31, 30); p.strokeWeight(1); p.fill(250, 250, 251);
    p.rect(24, 64, p.width - 48, 206, 6);

    p.textAlign(p.LEFT, p.CENTER);
    var body = lines[mode];
    var stepY = mode === 0 ? 21 : 28;
    for (var j = 0; j < body.length; j++) {
      var txt = body[j];
      if (txt.indexOf("rbp") >= 0) { p.fill(255, 79, 31); }
      else if (txt.indexOf("ymm") >= 0) { p.fill(14, 140, 122); }
      else if (txt.indexOf("ss ") >= 0 || txt.indexOf("vmovss") >= 0) { p.fill(36, 70, 216); }
      else { p.fill(20, 24, 31); }
      p.text(txt, 38, y + j * stepY + 6);
    }

    var ipe = (m.k / m.w).toFixed(3);
    p.noStroke(); p.fill(20, 24, 31);
    p.text("Static K = " + m.k + "   |   Lanes W = " + m.w + "   |   Inst/elem = " + ipe + "   |   Stack ops/iter = " + m.stack, 24, p.height - 48);
    p.fill(110, 118, 129);
    p.text(m.note, 24, p.height - 24);
  };
}
```

## Four clues to scan for

Using Intel syntax (destination on the left), you only need a few x86-64 landmarks to diagnose hot loops. On typical Unix-like x86-64 systems, the first three integer or pointer arguments arrive in `rdi`, `rsi`, and `rdx`, while floating-point values live in `xmm` (128-bit) and `ymm` (256-bit) vector registers.

1. **Stack spills (`[rbp-...]` or `[rsp+...]`).** Memory operands pointing into the stack frame mean a local variable was not kept in a register. That happens constantly at `-O0`, and occasionally inside over-unrolled loops that run out of registers.
2. **Scalar vs packed suffixes.** In x86 floating-point instructions, `ss` means *scalar single* (one `float32`, such as `mulss` or `vaddss`). `ps` means *packed single* (4 floats in `xmm`, or 8 floats in `ymm`), as in `vfmadd231ps` (fused multiply-add).
3. **Unexpected `call` instructions.** If a small helper function still shows up as `call` inside an inner loop, the compiler did not inline it.
4. **Loop branches (`cmp`, `jne`, `jl`).** Every branch checks the exit condition. Unrolling processes more elements per branch check.

ARM64 uses different names for the exact same ideas: integer arguments start in `x0` to `x2`, 4-lane `float32` vectors use `v0.4s` registers, and fused multiply-add appears as `fmla`. You can inspect output locally with a disassembler or in an online disassembly explorer.

## Remember the runtime caveat

Fewer instructions does not automatically equal faster wall-clock time. A short SIMD loop can still stall waiting on main-memory bandwidth or on a single accumulator's latency chain. Instruction counts tell you whether the compiler emitted the loop shape you intended; benchmarks confirm whether it actually ran faster.

## The instruction-density formula

For an inner loop with $K$ static instructions per iteration processing $W$ elements per vector register and unroll factor $U$:

$$
\text{inst/elem} = \frac{K}{W \cdot U}, \qquad D = \left(\frac{n}{W \cdot U}\right) K
$$

Here $n$ is the array length (assumed divisible by $W \cdot U$ with no tail), $\text{inst/elem}$ is the amortised dynamic instruction count per element, and $D$ is the total dynamic instructions executed inside the loop body.

## The worked example

Compare four illustrative loop bodies for a `float32` dot product of length $n = 1{,}024$ (exact counts vary by compiler and CPU target):

- **`O0 scalar (stack)`:** `K = 11`, `W = 1`, `U = 1`, with 5 stack memory accesses per iteration (`[rbp-16]` and `[rbp-4]` reloaded and stored each step).
- **`O2 scalar (regs)`:** `K = 6`, `W = 1`, `U = 1`, zero stack accesses.
- **`O3 AVX FMA (ymm)`:** `K = 5`, `W = 8`, `U = 1`, using one `vfmadd231ps` over 8 floats.
- **`O3 AVX FMA unroll 2`:** `K = 7`, `W = 8`, `U = 2`, adding a second independent accumulator (`ymm1`) and a second load/FMA pair while sharing one `add rax, 16`, `cmp`, and `jne`.

```text
; Illustrative unroll-2 inner loop (Intel syntax, not runnable here)
.loop:
  vmovups     ymm2, [rdi + rax*4]
  vfmadd231ps ymm0, ymm2, [rsi + rax*4]
  vmovups     ymm3, [rdi + rax*4 + 32]
  vfmadd231ps ymm1, ymm3, [rsi + rax*4 + 32]
  add         rax, 16
  cmp         rax, rdx
  jne         .loop
```

| Loop variant | $W$ | $U$ | $K$ | Loop iterations | Dynamic instructions $D$ | Inst / elem | Stack ops |
|---|---|---|---|---|---|---|---|
| `O0 scalar (stack)` | 1 | 1 | 11 | 1,024 | 11,264 | 11.000 | 5,120 |
| `O2 scalar (regs)` | 1 | 1 | 6 | 1,024 | 6,144 | 6.000 | 0 |
| `O3 AVX FMA (ymm)` | 8 | 1 | 5 | 128 | 640 | 0.625 | 0 |
| `O3 AVX FMA unroll 2` | 8 | 2 | 7 | 64 | 448 | 0.438 | 0 |

From `O0` to `O3 AVX FMA`, dynamic loop instructions drop by `17.6x` (`11,264 / 640`), and unrolling by 2 cuts them further to `448` (`25.14x` fewer than `O0`, `1.43x` fewer than non-unrolled `O3`) while also giving the CPU two independent FMA accumulator chains.

## Reproducing the instruction counts in Python

This script calculates the dynamic instruction totals, stack-access counts, instructions per element, and reduction ratios for all four loop variants.

```python
n = 1024
modes = [
    ("O0 scalar (stack)", 1, 1, 11, 5),
    ("O2 scalar (regs)",  1, 1,  6, 0),
    ("O3 AVX FMA (ymm)",  8, 1,  5, 0),
    ("O3 AVX FMA unroll2",8, 2,  7, 0),
]

print(f"n = {n} float32 dot product:")
results = {}
for name, w, u, k_inst, stack_ops in modes:
    iters = n // (w * u)
    dyn_inst = iters * k_inst
    inst_per_elem = k_inst / (w * u)
    dyn_stack = iters * stack_ops
    results[name] = dyn_inst
    print(f"{name:<20} W={w} U={u} K={k_inst:>2} iters={iters:>4} dyn_inst={dyn_inst:>5} inst/elem={inst_per_elem:.3f} stack_ops={dyn_stack}")

o0 = results["O0 scalar (stack)"]
o2 = results["O2 scalar (regs)"]
o3 = results["O3 AVX FMA (ymm)"]
o3u2 = results["O3 AVX FMA unroll2"]
print(f"ratio O0/O2 = {round(o0 / o2, 2)}x")
print(f"ratio O0/O3 = {round(o0 / o3, 2)}x")
print(f"ratio O2/O3 = {round(o2 / o3, 2)}x")
print(f"ratio O0/O3_unroll2 = {round(o0 / o3u2, 2)}x")
print(f"ratio O3/O3_unroll2 = {round(o3 / o3u2, 2)}x")
```

## Where this shows up in LLMs

When tuning CPU inference kernels such as quantised matrix-vector multiplies, RMSNorm, or rotary embeddings, engineers inspect the inner loop assembly to confirm `vfmadd231ps` (or ARM `fmla`) appears with zero stray `call` instructions and zero stack spills. Unrolling with multiple vector accumulators also hides FMA latency inside tight reduction loops, as long as registers do not spill back to `[rsp+...]`.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Seeing mulss and addss instead of vfmadd231ps inside an x86-64 dot-product loop tells you what?",
      "options": [
        "The loop is running scalar single-float arithmetic instead of packed SIMD",
        "The compiler enabled 256-bit AVX vectors",
        "The loop has been completely eliminated at compile time",
        "The function is running on a GPU"
      ],
      "answer": 0,
      "explain": "The suffix 'ss' stands for scalar single (one float32 at a time), whereas 'ps' stands for packed single across 4 or 8 lanes in xmm/ymm registers."
    },
    {
      "q": "What do repeated [rbp-...] or [rsp+...] operands inside a hot loop usually indicate?",
      "options": [
        "Automatic loop unrolling succeeded",
        "The loop was parallelised across threads",
        "Variables are spilling to or reloading from the stack instead of staying in registers",
        "The CPU hardware prefetcher is disabled"
      ],
      "answer": 2,
      "explain": "rbp and rsp point into the stack frame. Repeated stack reads and writes in an inner loop are typical of -O0 builds or register pressure when too many accumulators are live."
    },
    {
      "q": "In the worked example for n = 1,024, how many dynamic loop instructions does the O3 AVX FMA unroll-2 variant execute?",
      "options": ["640", "448", "6,144", "11,264"],
      "answer": 1,
      "explain": "Each iteration covers W * U = 8 * 2 = 16 floats across 64 iterations, executing 7 instructions per iteration: 64 * 7 = 448 total instructions (0.438 per element)."
    },
    {
      "q": "Why does cutting dynamic instruction count by 17.6x not guarantee a 17.6x wall-clock speedup?",
      "options": [
        "Compilers charge a runtime penalty for ymm registers",
        "Dynamic instructions are never executed on real CPUs",
        "Branch instructions always take longer than memory loads",
        "Runtime can still be capped by main-memory bandwidth or data-dependency latency"
      ],
      "answer": 3,
      "explain": "On large arrays, reading floats from DRAM is often slower than running the arithmetic. Instruction counts confirm loop shape, while benchmarks measure actual speed."
    }
  ]
}
```
