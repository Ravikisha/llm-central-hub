---
title: "Compiler flags and optimisation levels"
summary: "Compiler flags trade compile time, binary size, and debuggability for faster machine code through inlining, loop transformations, and target-specific instructions."
---

The exact same C++ kernel can run slowly in a debug build and dramatically faster in a release build without changing a single line of source code. The difference comes from the flags you pass to the compiler, which tell it whether to preserve line-by-line debugging state, emit warnings, target newer CPU instructions, or aggressively transform loops.

Click the optimisation buttons in the sketch below (`-O0`, `-O1`, `-O2`, `-O3`) and toggle `-march=native` to inspect which compiler transformations activate at each level. Notice how `-O0` skips nearly all optimisation passes so a debugger can inspect every variable, while higher levels turn on inlining, unrolling, and vector instructions.

```p5
// @title Compiler passes enabled by optimisation flags
// @height 340
// @caption Click -O0, -O1, -O2, or -O3 and toggle -march=native to compare active passes.
function sketch(p, size) {
  var level = 0;
  var marchNative = false;
  var passes = [
    { name: "Dead-code elimination", min: 1 },
    { name: "Register promotion", min: 1 },
    { name: "Function inlining", min: 2 },
    { name: "Loop unrolling", min: 3 },
    { name: "Auto-vectorisation", min: 3 }
  ];
  var notes = [
    "-O0: direct translation. Keeps variables on the stack for easy stepping.",
    "-O1: basic cleanup. Trims dead code and reduces stack traffic quickly.",
    "-O2: standard release default. Balances speed, compile time, and code size.",
    "-O3: aggressive loops. Can grow binary size if hot code is over-inlined."
  ];

  function lvlRect(i) { return { x: 24 + i * 76, y: 20, w: 66, h: 32 }; }
  function marchRect() { return { x: p.width - 168, y: 20, w: 144, h: 32 }; }
  function inR(mx, my, r) { return mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h; }

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  p.mousePressed = function () {
    for (var i = 0; i < 4; i++) {
      if (inR(p.mouseX, p.mouseY, lvlRect(i))) { level = i; return; }
    }
    if (inR(p.mouseX, p.mouseY, marchRect())) { marchNative = !marchNative; }
  };

  p.draw = function () {
    p.background(250, 250, 251);
    p.textSize(13);

    for (var i = 0; i < 4; i++) {
      var r = lvlRect(i), sel = i === level;
      if (sel) { p.stroke(36, 70, 216); p.strokeWeight(2); p.fill(36, 70, 216, 28); }
      else { p.stroke(20, 24, 31, 30); p.strokeWeight(1); p.fill(250, 250, 251); }
      p.rect(r.x, r.y, r.w, r.h, 6);
      p.noStroke();
      if (sel) { p.fill(36, 70, 216); } else { p.fill(20, 24, 31); }
      p.textAlign(p.CENTER, p.CENTER);
      p.text("-O" + i, r.x + r.w / 2, r.y + r.h / 2);
    }

    var mr = marchRect();
    if (marchNative) { p.stroke(14, 140, 122); p.strokeWeight(2); p.fill(14, 140, 122, 28); }
    else { p.stroke(110, 118, 129); p.strokeWeight(1); p.fill(250, 250, 251); }
    p.rect(mr.x, mr.y, mr.w, mr.h, 6);
    p.noStroke();
    if (marchNative) { p.fill(14, 140, 122); } else { p.fill(110, 118, 129); }
    p.text("-march=native", mr.x + mr.w / 2, mr.y + mr.h / 2);

    var y0 = 78, rowH = 34;
    for (var k = 0; k < passes.length; k++) {
      var pass = passes[k], on = level >= pass.min, y = y0 + k * rowH;
      p.stroke(20, 24, 31, 30); p.strokeWeight(1);
      if (on) { p.fill(14, 140, 122, 18); } else { p.fill(250, 250, 251); }
      p.rect(24, y, p.width - 48, 26, 4);
      p.noStroke(); p.fill(20, 24, 31); p.textAlign(p.LEFT, p.CENTER);
      p.text(pass.name, 36, y + 13);
      if (on) { p.fill(14, 140, 122); } else { p.fill(110, 118, 129); }
      p.textAlign(p.RIGHT, p.CENTER);
      p.text(on ? "active" : "off", p.width - 36, y + 13);
    }

    var uy = y0 + passes.length * rowH, hostOn = marchNative;
    p.stroke(20, 24, 31, 30); p.strokeWeight(1);
    if (hostOn) { p.fill(36, 70, 216, 18); } else { p.fill(250, 250, 251); }
    p.rect(24, uy, p.width - 48, 26, 4);
    p.noStroke(); p.fill(20, 24, 31); p.textAlign(p.LEFT, p.CENTER);
    p.text("Host-specific SIMD instructions (not portable to older CPUs)", 36, uy + 13);
    if (hostOn) { p.fill(36, 70, 216); } else { p.fill(110, 118, 129); }
    p.textAlign(p.RIGHT, p.CENTER);
    p.text(hostOn ? "active" : "baseline only", p.width - 36, uy + 13);

    p.textAlign(p.LEFT, p.CENTER);
    p.fill(20, 24, 31);
    p.text(notes[level], 24, p.height - 46);
    p.fill(110, 118, 129);
    var portable = marchNative
      ? "Warning: binary may crash with illegal instruction on older CPUs."
      : "Portable baseline target. Enable -march=native only for matching hardware.";
    p.text(portable, 24, p.height - 22);
  };
}
```

## What optimisation levels actually do

Major POSIX C++ compilers share a common ladder of flags (MSVC provides analogous options such as `/Od` and `/O2`):

- **`-O0`**: turns off most optimisations. Every variable stays predictable on the stack, so debuggers step accurately and compile times stay short. Never benchmark `-O0` binaries, because you end up measuring debug scaffolding rather than your algorithm.
- **`-O1`**: removes obvious dead code and keeps hot variables in CPU registers instead of repeatedly spilling to memory.
- **`-O2`**: the usual production default. Adds broader function inlining, common subexpression elimination, and instruction scheduling without heavily inflating binary size.
- **`-O3`**: adds aggressive loop transformations, loop unrolling, and auto-vectorisation. It often speeds up numeric kernels, though over-inlining can occasionally hurt instruction-cache hit rates.
- **`-Os`**: optimises for smaller executable size rather than maximum loop speed.

Note that exact pass placement varies slightly by compiler family and release; the sketch shows the general progression from debugging to aggressive numeric loops.

## Useful companion flags

Optimisation levels work alongside four groups of flags:

- **Warnings (`-Wall -Wextra`)**: flag unused variables, signed/unsigned mismatches, and suspicious branches at compile time.
- **Debug symbols (`-g`)**: embed source line mappings so debuggers and profilers can name functions even when combined with `-O2`.
- **Target flags (`-march=native`)**: tell the compiler it may use every vector instruction supported by the build CPU. That boosts numeric throughput locally, but binaries shipped to older servers can fail with an illegal-instruction error.
- **Sanitisers (`-fsanitize=address,undefined`)**: instrument memory accesses and arithmetic in test builds to catch out-of-bounds reads, dangling pointers, and integer overflow immediately.

One flag deserves extra caution: **`-ffast-math`**. It lets the compiler assume floating-point arithmetic is associative and that `NaN` or infinity never occur. Reordering additions can change rounding, and skipping `NaN` checks can mask numerical blow-ups.

## Loop iteration formula

When auto-vectorisation processes $W$ elements per vector register and loop unrolling issues $U$ vector chunks per iteration, the number of loop iterations for a dot product of length $N$ is:

$$
I = \left\lceil \frac{N}{W \cdot U} \right\rceil
$$

Here $N$ is the vector length, $W$ is the SIMD lane count (`float32` values per register: 1 scalar, 4 for 128-bit registers, 8 for 256-bit registers), and $U$ is the unroll factor. Fewer iterations mean fewer loop-counter updates and branch checks, though real runtime also depends on memory bandwidth and execution ports.

## The worked example

First, take an illustrative `float32` dot product of length $N = 1{,}024$:

| Configuration | Lanes `W` | Unroll `U` | Loop iterations `I` | Iteration reduction |
|---|---|---|---|---|
| Scalar | 1 | 1 | 1024 | 1.0x |
| 128-bit SIMD | 4 | 1 | 256 | 4.0x |
| 256-bit SIMD | 8 | 1 | 128 | 8.0x |
| 256-bit SIMD, unroll 4 | 8 | 4 | 32 | 32.0x |

Going from scalar to 256-bit SIMD with unroll factor 4 cuts loop-control checks from `1024` down to `32` (a 32.0x drop in iterations, not necessarily a 32x wall-clock speedup).

Second, see why `-ffast-math` can alter numerical outputs using three `float32` values: $a = 10^8$, $b = -10^8$, and $c = 1.0$. Because `float32` carries only about 7 decimal digits of precision:

- **Strict order**: $(a + b) + c = (10^8 + (-10^8)) + 1.0 = 0.0 + 1.0 = 1.0$.
- **Reordered** (permitted by `-ffast-math`): $a + (b + c) = 10^8 + (-10^8 + 1.0) = 10^8 + (-10^8) = 0.0$.

Adding `1.0` to `-100000000.0` vanishes in single precision, so reordering changes the answer from `1.0` to `0.0`.

```bash
# Typical build presets (not runnable in the browser):
# Debug + safety checks:  g++ -std=c++20 -O0 -g -Wall -Wextra -fsanitize=address,undefined app.cpp
# Portable release:       g++ -std=c++20 -O2 -g -Wall -Wextra app.cpp
# Local numeric kernel:   g++ -std=c++20 -O3 -march=native -Wall -Wextra kernel.cpp
```

## Verify iteration counts and rounding in Python

This block computes the iteration-count table for $N = 1{,}024$, reproduces the exact `float32` reordering discrepancy, and checks how a single `NaN` propagates through a sum.

```python
import math
import numpy as np

N = 1024
configs = [
    ("scalar", 1, 1),
    ("128-bit SIMD", 4, 1),
    ("256-bit SIMD", 8, 1),
    ("256-bit SIMD, unroll 4", 8, 4),
]
print(f"N={N} float32 dot product:")
for name, w, u in configs:
    iters = math.ceil(N / (w * u))
    ratio = N / iters
    print(f"  {name:<24} W={w} U={u} iters={iters:>4} reduction={ratio:.1f}x")

a = np.float32(1e8)
b = np.float32(-1e8)
c = np.float32(1.0)

strict = np.float32(np.float32(a + b) + c)
reordered = np.float32(a + np.float32(b + c))
inner_bc = np.float32(b + c)
print(f"a + b = {np.float32(a + b)}, strict (a + b) + c = {strict}")
print(f"b + c = {inner_bc}, reordered a + (b + c) = {reordered}")
print(f"equal? {bool(strict == reordered)}")

bad = np.array([1.0, np.nan, 2.0], dtype=np.float32)
print("sum with NaN:", float(bad.sum()), "is_finite:", bool(np.isfinite(bad.sum())))
```

Expected output: iteration counts `1024`, `256`, `128`, and `32` (reductions `1.0x`, `4.0x`, `8.0x`, `32.0x`), `strict (a + b) + c = 1.0`, `reordered a + (b + c) = 0.0`, `equal? False`, and `sum with NaN: nan is_finite: False`.

## Where this shows up in LLMs

CPU inference engines and custom C++ extensions compile hot matrix, quantisation, and attention kernels with `-O3` (and careful target flags) so loops vectorise instead of spilling to the stack. Keeping `-ffast-math` off around softmax, normalisation, and loss reductions prevents subtle rounding shifts and silent `NaN` handling issues, while `-O0 -g` with sanitisers catches memory errors during development.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why should you never benchmark code compiled with -O0?",
      "options": [
        "-O0 automatically enables -ffast-math and changes answers",
        "-O0 refuses to compile loops over arrays",
        "-O0 disables SIMD instructions only on GPUs",
        "-O0 keeps variables on the stack and skips optimisations, so you measure debug scaffolding"
      ],
      "answer": 3,
      "explain": "-O0 exists so debuggers can map every source line cleanly. Benchmarks run at -O0 do not reflect how the compiler optimises your algorithm in production."
    },
    {
      "q": "For a dot product of length N = 1024, how many loop iterations remain with 256-bit SIMD (W = 8) and unroll factor U = 4?",
      "options": ["128", "32", "256", "8"],
      "answer": 1,
      "explain": "Each iteration covers W * U = 8 * 4 = 32 floats, so ceil(1024 / 32) = 32 iterations. 128 is the non-unrolled U = 1 case."
    },
    {
      "q": "What is the main portability risk of compiling a server binary with -march=native?",
      "options": [
        "It strips all C++ standard library symbols",
        "It forces single-threaded execution",
        "It can emit instructions absent on older CPUs, causing illegal-instruction crashes",
        "It disables all floating-point arithmetic"
      ],
      "answer": 2,
      "explain": "-march=native targets the exact CPU doing the build. Deploying that binary to a machine lacking those instruction extensions can crash at startup or inside hot loops."
    },
    {
      "q": "Why did reordering (a + b) + c into a + (b + c) change the float32 result from 1.0 to 0.0 in the worked example?",
      "options": [
        "Floating-point addition is not associative, so 1.0 vanished when added to -1e8",
        "The compiler converted the floats to integers before adding",
        "Negative floats cannot be added to positive floats in float32",
        "Loop unrolling skipped element c"
      ],
      "answer": 0,
      "explain": "Because float32 only holds about 7 decimal digits of precision, -1e8 + 1.0 rounds back to -1e8. Flags like -ffast-math allow this reordering even when it alters results."
    }
  ]
}
```
