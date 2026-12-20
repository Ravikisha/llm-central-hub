---
title: "Fourier transform and the FFT"
summary: "The discrete Fourier transform breaks a signal into sine and cosine waves, and the FFT computes it in near-linear time."
---

A recording of speech, a stock chart, or a row of pixel intensities looks tangled when you plot it against time or position. Most of the structure hides inside which repeating frequencies sit inside that signal and how strong each one is. The Fourier transform turns a signal from time (or space) into frequencies, and the Fast Fourier Transform (FFT) computes that conversion fast enough to use on millions of samples.

Drag left and right across the sketch below to sweep the probe frequency $f$ from 0 to 4 cycles per second. The cobalt wave is a fixed test signal made by adding two cosines, one at 1 Hz and a smaller one at 3 Hz. The teal wave is the probe cosine at your chosen frequency. The orange bar at the bottom measures how strongly the signal and the probe agree. Watch it jump sharply when the probe hits 1 Hz and 3 Hz, and stay near zero almost everywhere else.

```p5
// @title Sweeping a probe frequency against a signal
// @height 360
// @caption Drag left and right to tune the probe cosine from 0 to 4 Hz.
function sketch(p, size) {
  var freq = 1.0;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    freq = p.constrain(p.map(p.mouseX, 44, p.width - 24, 0, 4), 0, 4);
  };
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      freq = p.constrain(p.map(p.mouseX, 44, p.width - 24, 0, 4), 0, 4);
    }
  };
  function sig(t) {
    return Math.cos(2 * Math.PI * 1 * t) + 0.5 * Math.cos(2 * Math.PI * 3 * t);
  }
  function probe(t, f) {
    return Math.cos(2 * Math.PI * f * t);
  }
  function score(f) {
    var steps = 200;
    var sum = 0;
    for (var i = 0; i < steps; i++) {
      var t = i / steps;
      sum += sig(t) * probe(t, f);
    }
    return 2 * sum / steps;
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 44, R = p.width - 24, T = 26, midY = 128, amp = 56;
    var specT = 236, specB = p.height - 40;
    function X(t) { return L + t * (R - L); }
    function FX(f) { return L + (f / 4) * (R - L); }

    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(L, midY, R, midY);
    p.line(L, specB, R, specB);

    // Signal wave
    p.noFill();
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.beginShape();
    for (var i = 0; i <= 160; i++) {
      var t = i / 160;
      p.vertex(X(t), midY - sig(t) * amp * 0.65);
    }
    p.endShape();

    // Probe cosine
    p.stroke(14, 140, 122);
    p.strokeWeight(2);
    p.beginShape();
    for (var j = 0; j <= 160; j++) {
      var tp = j / 160;
      p.vertex(X(tp), midY - probe(tp, freq) * amp * 0.65);
    }
    p.endShape();

    // Faint reference spectrum curve
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1.5);
    p.beginShape();
    for (var k = 0; k <= 120; k++) {
      var fk = (k / 120) * 4;
      var sk = Math.max(0, score(fk));
      p.vertex(FX(fk), specB - (sk / 1.15) * (specB - specT));
    }
    p.endShape();

    // Current probe bar
    var val = score(freq);
    var barH = (Math.max(0, val) / 1.15) * (specB - specT);
    var bx = FX(freq);
    p.stroke(255, 79, 31);
    p.strokeWeight(4);
    p.line(bx, specB, bx, specB - barH);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(bx, specB - barH, 10);

    // Labels
    p.textSize(13);
    p.fill(36, 70, 216);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Signal: cos(2pi t) + 0.5 cos(6pi t)", L, 8);
    p.fill(14, 140, 122);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("Probe: " + freq.toFixed(2) + " Hz", R, 8);

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Agreement (correlation): " + val.toFixed(2), L, specT - 20);

    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    for (var f = 0; f <= 4; f++) {
      p.text(f + " Hz", FX(f), specB + 8);
    }
  };
}
```

## The idea

What you just did with the mouse is a dot product between two waves. Two waves at different whole-number frequencies spend equal time agreeing (both positive or both negative) and disagreeing (opposite signs), so their product averages to zero. Only the component whose frequency matches the probe survives the sum.

Real signals also have phase shifts, meaning a wave might start as a sine instead of a cosine, or anywhere in between. Complex exponentials handle both amplitude and phase at once. By Euler's formula, $e^{-i\theta} = \cos\theta - i\sin\theta$, where $i = \sqrt{-1}$. Multiplying a signal by a complex exponential measures its match with a cosine (the real part) and a sine (the imaginary part) simultaneously.

Computing every frequency bin one by one requires a separate sum over all $N$ samples for each of the $N$ frequencies, which costs $O(N^2)$ work. The FFT, introduced in its modern recursive form by J. W. Cooley and J. W. Tukey in 1965 ("An algorithm for the machine calculation of complex Fourier series"), avoids repeating that work. It splits a signal of length $N$ into its even-indexed and odd-indexed samples, transforms each half, and stitches the two halves together with a simple butterfly step. Repeating that split down to length 1 cuts the cost to $O(N \log_2 N)$.

## The formulas

For a discrete signal $x_0, x_1, \ldots, x_{N-1}$ of length $N$, the discrete Fourier transform (DFT) produces $N$ complex frequency bins:

$$
X_k = \sum_{n=0}^{N-1} x_n \, e^{-i 2\pi k n / N}, \qquad k = 0, 1, \ldots, N-1
$$

Here $x_n$ is the signal value at sample index $n$, $X_k$ is the complex coefficient for frequency bin $k$, $N$ is the total number of samples, and $i$ is the imaginary unit. The magnitude $|X_k|$ tells you how strong frequency $k$ is, and the angle $\arg(X_k)$ tells you its phase shift.

Define the twiddle factor $W_N = e^{-i 2\pi / N}$. When $N$ is even, let $E_k$ be the $(N/2)$-point DFT of the even samples $(x_0, x_2, \ldots)$ and let $O_k$ be the $(N/2)$-point DFT of the odd samples $(x_1, x_3, \ldots)$. The radix-2 Cooley-Tukey butterfly combines them:

$$
X_k = E_k + W_N^k O_k, \qquad X_{k + N/2} = E_k - W_N^k O_k, \qquad k = 0, \ldots, \frac{N}{2} - 1
$$

Notice that each pair $(X_k, X_{k+N/2})$ shares the single product $W_N^k O_k$, which is where half the multiplications vanish at every recursion level.

## The worked example

Take a four-sample real signal $x = [3, 1, 1, -1]$, so $N = 4$. Here the base twiddle factor is $W_4 = e^{-i 2\pi / 4} = e^{-i\pi/2} = -i$.

Split $x$ into even and odd indices and take each two-point DFT (sum and difference):

| Half | Samples | First bin (sum) | Second bin (difference) |
|---|---|---|---|
| Even | $[x_0, x_2] = [3, 1]$ | $E_0 = 3 + 1 = 4$ | $E_1 = 3 - 1 = 2$ |
| Odd | $[x_1, x_3] = [1, -1]$ | $O_0 = 1 + (-1) = 0$ | $O_1 = 1 - (-1) = 2$ |

Now run the butterfly for $k = 0$ and $k = 1$:

- For $k = 0$, $W_4^0 = 1$ and $W_4^0 O_0 = 1 \cdot 0 = 0$. That gives $X_0 = 4 + 0 = 4$ and $X_2 = 4 - 0 = 4$.
- For $k = 1$, $W_4^1 = -i$ and $W_4^1 O_1 = (-i)(2) = -2i$. That gives $X_1 = 2 - 2i$ and $X_3 = 2 + 2i$.

Check two classic properties on this result:

- **Magnitudes and phase.** $|X_0| = 4$, $|X_1| = \sqrt{2^2 + (-2)^2} = \sqrt{8} \approx 2.828$ (phase $-45^\circ$), $|X_2| = 4$, and $|X_3| = 2.828$ (phase $+45^\circ$). Because $x$ is real-valued, $X_3$ is the complex conjugate of $X_1$.
- **Energy conservation (Parseval's theorem).** In time, $\sum |x_n|^2 = 9 + 1 + 1 + 1 = 12$. In frequency, $\frac{1}{4}\sum |X_k|^2 = \frac{1}{4}(16 + 8 + 16 + 8) = 12$.

The speedup grows dramatic with size. For $N = 1024$, a direct DFT takes $N^2 = 1{,}048{,}576$ complex multiplications. By comparison, $N \log_2 N = 10{,}240$ (about 102.4 times fewer operations), and counting the shared butterfly factor gives $(N/2)\log_2 N = 5{,}120$ multiplications (a ratio of 204.8).

## Code

This script checks the direct DFT, the four-point butterfly, the built-in NumPy FFT, Parseval's energy balance, and the operation counts for $N = 1024$.

```python
import numpy as np

x = np.array([3.0, 1.0, 1.0, -1.0])
N = len(x)

# Direct DFT from definition
n = np.arange(N)
k = n[:, None]
W = np.exp(-2j * np.pi * k * n / N)
X_dft = W @ x

# One-step radix-2 Cooley-Tukey FFT
def fft_4(sig):
    e0, e1 = sig[0] + sig[2], sig[0] - sig[2]
    o0, o1 = sig[1] + sig[3], sig[1] - sig[3]
    tw0, tw1 = 1.0, -1j
    return np.array([e0 + tw0 * o0, e1 + tw1 * o1, e0 - tw0 * o0, e1 - tw1 * o1])

X_fft = fft_4(x)
X_np = np.fft.fft(x)

print("even DFT:", [float(x[0] + x[2]), float(x[0] - x[2])])
print("odd  DFT:", [float(x[1] + x[3]), float(x[1] - x[3])])
print("DFT X:", np.round(X_dft, 3))
print("FFT X:", np.round(X_fft, 3))
print("all match np.fft.fft:", np.allclose(X_dft, X_np) and np.allclose(X_fft, X_np))
print("magnitudes:", np.round(np.abs(X_fft), 3))
print("phases deg:", np.round(np.degrees(np.angle(X_fft)), 1))

energy_time = float(np.sum(np.abs(x) ** 2))
energy_freq = float(np.sum(np.abs(X_fft) ** 2) / N)
print("Parseval time:", round(energy_time, 3), "freq:", round(energy_freq, 3))

N_big = 1024
dft_ops = N_big ** 2
fft_ops = N_big * int(np.log2(N_big))
fft_half = (N_big // 2) * int(np.log2(N_big))
print(f"N={N_big}: N^2={dft_ops}, Nlog2N={fft_ops}, ratio={round(dft_ops / fft_ops, 1)}")
print(f"N={N_big}: (N/2)log2N={fft_half}, ratio={round(dft_ops / fft_half, 1)}")
```

## Where this shows up in LLMs

Transformers encode token positions using sinusoidal waves across a geometric bank of frequencies, and rotary position embeddings apply those rotations directly to queries and keys so attention scores depend on relative distance. On the architecture side, long-context state-space and convolutional sequence layers use the FFT to turn expensive long convolutions into element-wise multiplications in frequency space, cutting runtime from $O(N^2)$ to $O(N \log N)$. Audio front-ends for speech-capable language models also rely on short-time FFT spectrograms to turn raw waveforms into tokenisable frames.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the interactive sketch, why does the agreement bar drop near zero when the probe frequency is 2 Hz?",
      "options": [
        "The test signal only contains energy at 1 Hz and 3 Hz, so a 2 Hz cosine cancels out over one period",
        "The test signal has zero amplitude everywhere",
        "The FFT ignores even frequencies by definition",
        "Cosines cannot be multiplied by other cosines"
      ],
      "answer": 0,
      "explain": "Whole-number frequencies that do not match a component in the signal spend equal time agreeing and opposing over a full cycle, so their inner product sums to zero. The signal is cos(2pi t) + 0.5 cos(6pi t), which only holds energy at 1 Hz and 3 Hz."
    },
    {
      "q": "In the worked example with x = [3, 1, 1, -1], why is X_3 equal to 2 + 2i while X_1 is 2 - 2i?",
      "options": [
        "Because X_3 uses a different input signal",
        "Because every DFT bin has the same magnitude",
        "Because a real-valued input produces conjugate-symmetric frequency bins",
        "Because the butterfly drops imaginary parts on odd indices"
      ],
      "answer": 2,
      "explain": "For any real-valued signal, bin N - k is the complex conjugate of bin k so that the imaginary parts cancel when transforming back. Here X_1 = 2 - 2i and X_3 = 2 + 2i have the same magnitude 2.828 and opposite phases (-45 and +45 degrees)."
    },
    {
      "q": "What is the key trick that lowers the FFT's cost from O(N^2) to O(N log N)?",
      "options": [
        "Dropping half of the input samples before computing the sum",
        "Splitting into even and odd samples and reusing the product W_N^k * O_k for two outputs",
        "Replacing all complex exponentials with integer rounding",
        "Sorting the input signal from smallest to largest"
      ],
      "answer": 1,
      "explain": "The butterfly computes X_k = E_k + W_N^k O_k and X_{k+N/2} = E_k - W_N^k O_k from the same twiddle product. No samples are dropped, and recursion halves the problem size at each level."
    },
    {
      "q": "According to Parseval's theorem, what happens to the total energy of x = [3, 1, 1, -1] after taking the 4-point DFT?",
      "options": [
        "It quadruples from 12 to 48 when you forget to divide by N",
        "It drops to zero because of the negative sample",
        "It depends only on the DC bin X_0",
        "Sum of |X_k|^2 divided by N equals 12, matching sum of |x_n|^2"
      ],
      "answer": 3,
      "explain": "The DFT preserves total signal energy up to the factor 1/N: (16 + 8 + 16 + 8)/4 = 12, matching 9 + 1 + 1 + 1 = 12. Forgetting the 1/N factor gives 48 rather than the conserved energy."
    }
  ]
}
```
