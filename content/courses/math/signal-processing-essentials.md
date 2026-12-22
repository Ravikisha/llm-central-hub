---
title: "Signal processing essentials: sampling, convolution, and the STFT"
summary: "Nyquist sampling, aliasing, and LTI convolution connect continuous waves to discrete sequences, setting up filters and the STFT."
---

Audio waveforms, sensor streams, and pixel rows begin as continuous functions of time or space. Before a neural network or a discrete algorithm can process them, they must be sampled into finite sequences and combined with linear operators. Signal processing provides the theorems that tell you when sampling loses no information and how convolution acts in frequency space. For filtering, windowing, and time-frequency spectrograms, continue to [Filters, windowing, and the short-time Fourier transform](/courses/math/filters-and-stft).

Drag left and right across the sketch below to change the true frequency $f_0$ of a continuous cosine wave from 0 to 10 Hz while the sample rate stays fixed at $f_s = 8$ Hz. The cobalt curve is the true wave, the dark dots are the eight samples taken each second, and the orange dashed curve is the lowest-frequency cosine that fits those exact same samples. Watch the orange wave separate from the cobalt wave once $f_0$ crosses the Nyquist limit of 4 Hz.

```p5
// @title Sampling and aliasing at fs = 8 Hz
// @height 340
// @caption Drag left and right to sweep the true cosine frequency from 0 to 10 Hz. Above 4 Hz, a lower-frequency alias matches every sample.
function sketch(p, size) {
  var fs = 8;
  var f0 = 2.5;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateFreq() {
    var L = Math.max(44, p.width * 0.07);
    var R = p.width - 24;
    f0 = p.constrain(p.map(p.mouseX, L, R, 0, 10), 0, 10);
  }
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateFreq();
    }
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateFreq();
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = Math.max(44, p.width * 0.07);
    var R = p.width - 24;
    var T = 66;
    var B = p.height - 54;
    var midY = (T + B) * 0.5;
    var amp = (B - T) * 0.42;
    var dur = 1.0;
    function X(t) { return L + (t / dur) * (R - L); }
    function Y(v) { return midY - v * amp; }

    var k = Math.round(f0 / fs);
    var fAlias = Math.abs(f0 - k * fs);
    var aliased = f0 > fs * 0.5 + 0.01;

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(L, midY, R, midY);
    p.line(L, T, L, B);
    for (var n = 0; n <= fs; n++) {
      var sx = X(n / fs);
      p.line(sx, T, sx, B);
    }

    // True continuous cosine (cobalt)
    p.noFill();
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.beginShape();
    for (var i = 0; i <= 240; i++) {
      var t = (i / 240) * dur;
      p.vertex(X(t), Y(Math.cos(2 * Math.PI * f0 * t)));
    }
    p.endShape();

    // Alias cosine (signal orange) when above Nyquist
    if (aliased) {
      p.stroke(255, 79, 31);
      p.strokeWeight(2);
      for (var j = 0; j < 180; j += 2) {
        var t1 = (j / 180) * dur;
        var t2 = ((j + 1) / 180) * dur;
        p.line(
          X(t1), Y(Math.cos(2 * Math.PI * fAlias * t1)),
          X(t2), Y(Math.cos(2 * Math.PI * fAlias * t2))
        );
      }
    }

    // Discrete samples (ink)
    p.noStroke();
    p.fill(20, 24, 31);
    for (var s = 0; s < fs; s++) {
      var ts = s / fs;
      p.circle(X(ts), Y(Math.cos(2 * Math.PI * f0 * ts)), 9);
    }

    // Readout labels
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(36, 70, 216);
    p.text("True cosine: " + f0.toFixed(2) + " Hz   (fs = 8 Hz, Nyquist = 4 Hz)", L, 12);
    if (aliased) {
      p.fill(255, 79, 31);
      p.text("Aliased to: " + fAlias.toFixed(2) + " Hz  (matches every sample)", L, 34);
    } else {
      p.fill(14, 140, 122);
      p.text("No aliasing: frequency lies within [0, 4] Hz", L, 34);
    }

    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (var tk = 0; tk <= 4; tk++) {
      var tv = tk * 0.25;
      p.text(tv.toFixed(2) + " s", X(tv), B + 10);
    }
    p.text("time (1 second window, 8 uniform samples)", (L + R) * 0.5, B + 30);
  };
}
```

## Signals

A **continuous-time signal** is a function $x(t)$ defined for every real time $t \in \mathbb{R}$. A **discrete-time signal** is a sequence $x[n]$ indexed by integers $n \in \mathbb{Z}$, typically obtained by uniform sampling $x[n] = x(n T_s)$, where $T_s > 0$ is the sampling period and $f_s = 1 / T_s$ is the sample rate in hertz (cycles per second).

A signal's continuous-time Fourier transform is $X(f) = \int_{-\infty}^{\infty} x(t) e^{-i 2\pi f t}\,dt$, where $f$ is frequency in hertz and $i = \sqrt{-1}$. The signal is **bandlimited** with bandwidth $B > 0$ if $X(f) = 0$ for all $|f| \ge B$ (meaning it carries no energy at or above $B$ Hz). For finite-length discrete sequences, the discrete Fourier transform (DFT) and fast Fourier transform (FFT) appear in [Fourier transform and the FFT](/courses/math/fourier-transform-and-fft).

## Sampling and the Nyquist condition

Sampling $x(t)$ at interval $T_s$ creates copies of its spectrum $X(f)$ shifted to every integer multiple of $f_s$:

$$
X_s(f) = f_s \sum_{k=-\infty}^{\infty} X(f - k f_s)
$$

Here $X_s(f)$ is the spectrum of the sampled signal and $k \in \mathbb{Z}$ indexes the spectral replicas. Each replica spans $(-B, B)$ around $k f_s$. Replicas stay separated if and only if $f_s - B \ge B$ (so $f_s \ge 2B$). The **Nyquist condition** is usually written strictly as $f_s > 2B$ to prevent boundary ambiguity for sinusoids exactly at $B$, such as $\sin(2\pi B t)$, which equals zero at every sample when $f_s = 2B$. The threshold $f_N = f_s / 2$ is the **Nyquist frequency**.

**Whittaker-Shannon-Nyquist sampling theorem.** Let $x(t)$ be a finite-energy continuous-time signal bandlimited to $|f| < B$. If $x(t)$ is sampled uniformly at rate $f_s > 2B$ (with $T_s = 1/f_s$), then $x(t)$ is uniquely determined by the samples $\{x(nT_s)\}_{n \in \mathbb{Z}}$ and reconstructed exactly by:

$$
x(t) = \sum_{n=-\infty}^{\infty} x(n T_s)\,\operatorname{sinc}(f_s t - n), \qquad \operatorname{sinc}(u) = \begin{cases} \dfrac{\sin(\pi u)}{\pi u}, & u \ne 0 \\ 1, & u = 0 \end{cases}
$$

Here $\operatorname{sinc}(f_s t - n)$ equals $1$ at $t = nT_s$ and $0$ at every other sample instant, acting as an ideal low-pass interpolator.

## Aliasing

When a signal contains energy above $f_N = f_s / 2$, the shifted copies $X(f - k f_s)$ overlap and sum together. That distortion is **aliasing**, and once samples are recorded, no post-processing can separate the folded high frequency from genuine low-frequency content.

For a real cosine $\cos(2\pi f_0 t)$ sampled at $f_s$, shifting $f_0$ by any integer multiple $k f_s$ yields identical sample values because $\cos(2\pi (f_0 - k f_s) n / f_s) = \cos(2\pi f_0 n / f_s)$ for all $n \in \mathbb{Z}$, and $\cos$ is even. The apparent **alias frequency** inside $[0, f_s / 2]$ is:

$$
f_{\text{alias}} = \left|f_0 - k f_s\right|, \qquad k = \operatorname{round}\!\left(\frac{f_0}{f_s}\right)
$$

Here $k$ is the nearest integer to $f_0 / f_s$. For a sine wave $\sin(2\pi f_0 t)$, frequencies in $(f_s/2, f_s)$ fold to $f_s - f_0$ with a sign flip (phase reversal). Real hardware applies an analog **anti-aliasing low-pass filter** before sampling to remove energy above $f_s / 2$.

## Linear time-invariant systems

A discrete-time system is an operator $\mathcal{H}$ mapping an input sequence $x$ to an output sequence $y = \mathcal{H}(x)$. It is **linear** if for all inputs $x_1, x_2$ and scalars $a, b$, $\mathcal{H}(a x_1 + b x_2) = a \mathcal{H}(x_1) + b \mathcal{H}(x_2)$. It is **time-invariant** (or shift-invariant) if shifting the input by any integer $k$ shifts the output by the same $k$: if $x_k[n] = x[n - k]$, then $\mathcal{H}(x_k)[n] = y[n - k]$.

Let $\delta[n]$ be the **unit impulse**, equal to $1$ at $n = 0$ and $0$ elsewhere, and define the **impulse response** $h[n] = \mathcal{H}(\delta)[n]$. Any sequence decomposes as a sum of shifted impulses, $x[n] = \sum_{k=-\infty}^{\infty} x[k]\,\delta[n - k]$. By linearity and time invariance, a linear time-invariant (LTI) system is completely determined by $h$:

$$
y[n] = \mathcal{H}(x)[n] = \sum_{k=-\infty}^{\infty} x[k]\,h[n - k] = (x * h)[n]
$$

Here $y[n]$ is the output at index $n$, $k$ is the summation index, and $*$ denotes **linear discrete convolution**.

## Convolution and the convolution theorem

For finite sequences $x$ of length $L_x$ and $h$ of length $L_h$, linear convolution $(x * h)$ has length $L_x + L_h - 1$. By contrast, the length-$N$ **circular convolution** wraps indices modulo $N$:

$$
(x \circledast_N h)[n] = \sum_{k=0}^{N-1} x[k]\,h[(n - k) \bmod N], \qquad n = 0, 1, \ldots, N - 1
$$

Here $\bmod$ is the remainder operator into $\{0, \dots, N-1\}$.

**Discrete convolution theorem.** For any two length-$N$ sequences $x$ and $h$ with length-$N$ DFTs $X = \operatorname{DFT}_N(x)$ and $H = \operatorname{DFT}_N(h)$:

$$
\operatorname{DFT}_N(x \circledast_N h)[k] = X[k]\,H[k], \qquad k = 0, 1, \ldots, N - 1
$$

Here multiplication is element-wise across frequency bins $k$. To compute **linear** convolution using the FFT without wrap-around errors, zero-pad both $x$ and $h$ to length $N \ge L_x + L_h - 1$ before transforming, then take the inverse FFT. That cuts cost from $O(L_x L_h)$ to $O(N \log N)$. Note that layers in [Convolutional networks](/courses/dl/convolutional-networks) usually compute cross-correlation, $\sum_k x[n + k] w[k]$, which equals convolution with a time-reversed kernel $h[m] = w[-m]$.

## Worked example

1. **Aliasing at $f_s = 8$ Hz.** With $f_N = 4$ Hz and $t_n = n/8$ for $n = 0, \dots, 7$, a cosine at $f_0 = 5.5$ Hz gives $k = \operatorname{round}(5.5/8) = 1$, so $f_{\text{alias}} = |5.5 - 8| = 2.5$ Hz. Both $5.5$ Hz and $2.5$ Hz (and $10.5$ Hz) yield the identical eight samples $[1.0, -0.383, -0.707, 0.924, 0.0, -0.924, 0.707, 0.383]$ (maximum numerical difference $4.88 \times 10^{-15}$).
2. **Linear vs circular convolution.** Take $x = [1, 2, 1, 2]$ ($L_x = 4$) and the two-point average $h = [0.5, 0.5]$ ($L_h = 2$). The true linear convolution has length $5$: $[0.5, 1.5, 1.5, 1.5, 1.0]$. Running a length-4 FFT without padding produces circular convolution $[1.5, 1.5, 1.5, 1.5]$: the final sample $1.0$ wrapped around into index $0$ and corrupted $0.5$ into $1.5$. Zero-padding to $N = 4 + 2 - 1 = 5$ recovers $[0.5, 1.5, 1.5, 1.5, 1.0]$ exactly.

## Code

```python
import numpy as np

print("=== 1. Sampling and aliasing (fs = 8 Hz, Nyquist = 4 Hz) ===")
fs = 8.0
n = np.arange(8)
t = n / fs
for f0 in (2.5, 5.5, 10.5):
    k = round(f0 / fs)
    f_alias = abs(f0 - k * fs)
    x_true = np.cos(2 * np.pi * f0 * t)
    x_alias = np.cos(2 * np.pi * f_alias * t)
    max_diff = float(np.max(np.abs(x_true - x_alias)))
    print(f"f0={f0:.1f} Hz -> k={k}, f_alias={f_alias:.1f} Hz, max|diff|={max_diff:.2e}")

x55 = np.cos(2 * np.pi * 5.5 * t)
x25 = np.cos(2 * np.pi * 2.5 * t)
print("samples at 5.5 Hz:", np.round(x55, 3).tolist())
print("samples at 2.5 Hz:", np.round(x25, 3).tolist())

print("\n=== 2. Linear vs circular convolution and FFT theorem ===")
x = np.array([1.0, 2.0, 1.0, 2.0])
h = np.array([0.5, 0.5])
y_lin = np.convolve(x, h)
print("linear conv (len 5):", np.round(y_lin, 3).tolist())

N_short = 4
h_short = np.pad(h, (0, N_short - len(h)))
y_circ4 = np.fft.ifft(np.fft.fft(x, N_short) * np.fft.fft(h_short, N_short)).real
print("circular conv N=4:", np.round(y_circ4, 3).tolist())

N_pad = len(x) + len(h) - 1
y_fft5 = np.fft.ifft(np.fft.fft(x, N_pad) * np.fft.fft(h, N_pad)).real
print("FFT conv N=5:     ", np.round(y_fft5, 3).tolist())
print("max|y_lin - y_fft5|:", f"{np.max(np.abs(y_lin - y_fft5)):.2e}")
```

## Where this shows up in AI systems

Multimodal LLMs that accept speech or audio rely on anti-aliased sampling before slicing waveforms into frame tokens. Long-context sequence models, including state-space and implicit convolutional layers, apply the zero-padded FFT convolution theorem to compute causal convolutions over tens of thousands of tokens in $O(N \log N)$ time. The next lesson, [Filters, windowing, and the short-time Fourier transform](/courses/math/filters-and-stft), shows how LTI systems shape frequency content and how windowed DFTs capture time-varying spectra.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example with fs = 8 Hz, why do 5.5 Hz and 2.5 Hz cosines produce identical samples?",
      "options": [
        "Because 5.5 Hz has zero amplitude at every integer second",
        "Because the DFT rounds all frequencies to 2.5 Hz",
        "Because |5.5 - 1 * 8| = 2.5, so shifting by fs produces the same cosine values at every sample index",
        "Because the Nyquist frequency at fs = 8 Hz is 6 Hz"
      ],
      "answer": 2,
      "explain": "Sampling at fs shifts the spectrum by multiples of fs. Because 5.5 Hz exceeds the Nyquist limit of 4 Hz, it aliases to |5.5 - 8| = 2.5 Hz, and cos(2*pi*5.5*n/8) equals cos(2*pi*2.5*n/8) for every integer n."
    },
    {
      "q": "In the worked example, why did length-4 FFT convolution turn index 0 from 0.5 into 1.5?",
      "options": [
        "Without zero-padding to at least L_x + L_h - 1 = 5, the FFT computes circular convolution and wraps the fifth sample (1.0) onto index 0",
        "The moving-average filter amplifies DC signals by a factor of three",
        "The FFT only works on prime-length arrays",
        "The input array x was shifted left by one sample"
      ],
      "answer": 0,
      "explain": "The discrete convolution theorem turns element-wise DFT multiplication into circular convolution of length N. Padding both sequences to N >= 4 + 2 - 1 = 5 leaves room for the full linear tail without wrap-around."
    },
    {
      "q": "Why is the Nyquist condition usually written strictly as fs > 2B rather than fs >= 2B?",
      "options": [
        "Because sampling rates must be prime numbers",
        "Because a sine wave at frequency B hits zero at every sample when fs = 2B",
        "Because the sinc function is undefined at all integers",
        "Because linear convolution requires twice the sequence length"
      ],
      "answer": 1,
      "explain": "At fs = 2B, sin(2*pi*B*n / (2B)) = sin(pi*n) = 0 for every integer n, so that component becomes invisible to uniform sampling. Requiring fs > 2B avoids that boundary ambiguity."
    }
  ]
}
```
