---
title: "Filters, windowing, and the short-time Fourier transform"
summary: "Frequency responses, FIR and IIR filters, Hann windowing, and the STFT turn LTI convolution into practical time-frequency analysis."
---

Once a continuous wave has been sampled without aliasing and we know how linear time-invariant (LTI) systems act by convolution (see [Signal processing essentials: sampling, convolution, and the STFT](/courses/math/signal-processing-essentials)), the next question is how to shape a signal's frequencies and see how those frequencies change over time. Filters attenuate unwanted frequency bands, and the short-time Fourier transform (STFT) slices long recordings into smooth overlapping windows so we can track spectra frame by frame.

Drag left and right across the sketch below to sweep the normalised frequency $\omega$ from $0$ to $\pi$ radians per sample. The top plot shows an input cosine (cobalt) and its output (teal) after passing through the two-point moving average $h = [0.5, 0.5]$. The bottom plot shows the filter's gain $|H(e^{i\omega})| = |\cos(\omega / 2)|$. Watch the teal output stay at full height at $\omega = 0$ and flatten to zero at the Nyquist frequency $\omega = \pi$.

```p5
// @title Two-point moving-average filter response
// @height 340
// @caption Drag left and right to sweep normalised frequency omega from 0 to pi.
function sketch(p, size) {
  var omega = Math.PI / 3;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateOmega() {
    var L = Math.max(48, p.width * 0.08);
    var R = p.width - 24;
    omega = p.constrain(p.map(p.mouseX, L, R, 0, Math.PI), 0, Math.PI);
  }
  p.mousePressed = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateOmega();
    }
  };
  p.mouseDragged = function () {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      updateOmega();
    }
  };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = Math.max(48, p.width * 0.08);
    var R = p.width - 24;
    var waveT = 56, waveB = p.height * 0.48;
    var waveMid = (waveT + waveB) * 0.5;
    var amp = (waveB - waveT) * 0.42;
    var respT = p.height * 0.60, respB = p.height - 42;
    var maxN = 18;
    var gain = Math.abs(Math.cos(omega * 0.5));
    var phase = -omega * 0.5;

    function Xn(n) { return L + (n / maxN) * (R - L); }
    function Xw(w) { return L + (w / Math.PI) * (R - L); }
    function Yr(g) { return respB - g * (respB - respT); }

    // Reference axes
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.line(L, waveMid, R, waveMid);
    p.line(L, respB, R, respB);
    p.line(L, respT, L, respB);
    p.line(L, respT, R, respT);

    // Input cosine (cobalt)
    p.noFill();
    p.stroke(36, 70, 216);
    p.strokeWeight(2);
    p.beginShape();
    for (var i = 0; i <= 180; i++) {
      var n = (i / 180) * maxN;
      p.vertex(Xn(n), waveMid - Math.cos(omega * n) * amp);
    }
    p.endShape();

    // Filtered output cosine (teal)
    p.stroke(14, 140, 122);
    p.strokeWeight(2.5);
    p.beginShape();
    for (var j = 0; j <= 180; j++) {
      var m = (j / 180) * maxN;
      p.vertex(Xn(m), waveMid - gain * Math.cos(omega * m + phase) * amp);
    }
    p.endShape();

    // Magnitude response curve (cobalt)
    p.stroke(36, 70, 216);
    p.strokeWeight(2.5);
    p.beginShape();
    for (var k = 0; k <= 120; k++) {
      var wk = (k / 120) * Math.PI;
      p.vertex(Xw(wk), Yr(Math.abs(Math.cos(wk * 0.5))));
    }
    p.endShape();

    // Current frequency marker (signal orange)
    var mx = Xw(omega);
    var my = Yr(gain);
    p.stroke(255, 79, 31);
    p.strokeWeight(2);
    p.line(mx, respB, mx, my);
    p.noStroke();
    p.fill(255, 79, 31);
    p.circle(mx, my, 10);

    // Labels
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.fill(36, 70, 216);
    p.text("Input cos(omega n)", L, 12);
    p.fill(14, 140, 122);
    p.text("Output via h = [0.5, 0.5]", L + 145, 12);
    p.fill(20, 24, 31);
    p.text(
      "omega = " + omega.toFixed(2) + " rad   |H| = " + gain.toFixed(3) + "   phase = " + phase.toFixed(3) + " rad",
      L, 32
    );

    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.CENTER);
    p.text("1.0", L - 8, respT);
    p.text("0.0", L - 8, respB);
    p.textAlign(p.CENTER, p.TOP);
    p.text("0", Xw(0), respB + 6);
    p.text("pi/2", Xw(Math.PI * 0.5), respB + 6);
    p.text("pi", Xw(Math.PI), respB + 6);
    p.text("normalised frequency omega (radians per sample)", (L + R) * 0.5, respB + 22);
  };
}
```

## Filters

Applying a complex exponential $x[n] = e^{i\omega n}$ (where $\omega \in [-\pi, \pi]$ is normalised angular frequency in radians per sample, related to hertz by $\omega = 2\pi f / f_s$) to an LTI system gives $y[n] = H(e^{i\omega}) e^{i\omega n}$. Complex exponentials are eigenfunctions of LTI systems, with eigenvalue equal to the **frequency response**:

$$
H(e^{i\omega}) = \sum_{n=-\infty}^{\infty} h[n]\,e^{-i\omega n}
$$

Here $|H(e^{i\omega})|$ is the gain (magnitude response) and $\arg H(e^{i\omega})$ is the phase shift. Filters fall into two families:

- **Finite impulse response (FIR):** $h[n]$ has finite support. Every FIR filter is bounded-input bounded-output (BIBO) stable because $\sum |h[n]| < \infty$. A causal $M$-point moving average $h[n] = 1/M$ for $0 \le n < M$ is a simple low-pass FIR filter.
- **Infinite impulse response (IIR):** $y[n]$ feeds back past outputs, creating an infinite tail. A causal IIR filter is BIBO stable if all poles of its transfer function lie strictly inside the unit circle $|z| < 1$.

A **low-pass** filter keeps small $|\omega|$ and suppresses large $|\omega|$; a **high-pass** filter does the opposite; a **band-pass** filter preserves a middle interval of frequencies.

## Windowing and the short-time Fourier transform

A single global DFT over an entire recording tells you which frequencies occurred, not *when* they occurred. The **short-time Fourier transform (STFT)** slices the signal into overlapping frames of length $M$ spaced by hop size $H$, multiplies each frame by a smooth **window function** $w[m]$, and takes the DFT of each frame:

$$
X[r, k] = \sum_{m=0}^{M-1} x[rH + m]\,w[m]\,e^{-i 2\pi k m / M}
$$

Here $r$ is the frame index, $k \in \{0, \dots, M-1\}$ is the frequency bin (representing $f_k = k f_s / M$ for $k \le M/2$), and $w[m]$ tapers frame edges toward zero.

Truncating a signal abruptly corresponds to a rectangular window $w[m] = 1$, which creates discontinuities at the edges and causes **spectral leakage**: energy from a tone sitting between DFT bins spreads into distant bins. A smooth taper such as the periodic **Hann window**, $w[m] = 0.5(1 - \cos(2\pi m / M))$, suppresses distant sidelobes sharply at the cost of a slightly wider main peak.

Window length sets a fundamental **time-frequency trade-off**: increasing $M$ narrows the frequency bin spacing $\Delta f = f_s / M$ (better frequency resolution) while widening the frame duration $\Delta t = M / f_s$ (coarser time localization). See [Audio and spectrograms](/courses/multimodal/audio-and-spectrograms) for how STFT magnitudes map onto mel spectrograms for speech models.

## Worked example

1. **Frequency response of $h = [0.5, 0.5]$.** Factoring gives $H(e^{i\omega}) = \frac{1}{2}(1 + e^{-i\omega}) = e^{-i\omega/2}\cos(\omega/2)$, so $|H(e^{i\omega})| = |\cos(\omega/2)|$:

| $\omega$ | $\|H(e^{i\omega})\|$ | Phase (rad) | Effect |
|---|---|---|---|
| $0$ | $1.000$ | $0.000$ | DC passes unchanged |
| $\pi/3$ | $0.866$ | $-0.524$ | Gentle attenuation |
| $\pi/2$ | $0.707$ | $-0.785$ | Half-power cutoff |
| $\pi$ | $0.000$ | $-1.571$ | Nyquist completely nulled |

2. **Windowing leakage and STFT resolution.** Sample a non-bin-centered cosine at $2.5$ cycles inside $M = 16$ samples. Under a rectangular window, the peak sits at bin 3 ($5.437$) and bin 2 ($4.772$), while distant bin 6 still leaks $1.146$ (ratio `bin6 / bin2` = $0.2402$). Under a periodic Hann window, bins 2 and 3 carry $3.409$ and $3.388$, while bin 6 drops to $0.031$ (ratio $0.009$). At $f_s = 16{,}000$ Hz, $M = 256$ gives $\Delta t = 16.0$ ms and $\Delta f = 62.50$ Hz, whereas $M = 1024$ gives $\Delta t = 64.0$ ms and $\Delta f = 15.62$ Hz.

## Code

```python
import numpy as np

h = np.array([0.5, 0.5])

print("=== 1. Moving-average filter h = [0.5, 0.5] ===")
for label, w in [("0", 0.0), ("pi/3", np.pi / 3), ("pi/2", np.pi / 2), ("pi", np.pi)]:
    H_def = h[0] + h[1] * np.exp(-1j * w)
    mag_formula = abs(np.cos(w / 2.0))
    print(f"omega={label:>4}: |H|={abs(H_def):.3f}, |cos(w/2)|={mag_formula:.3f}, phase={np.angle(H_def):.3f} rad")

print("\n=== 2. Windowing leakage and STFT ===")
M = 16
m = np.arange(M)
sig = np.cos(2 * np.pi * 2.5 * m / M)
w_rect = np.ones(M)
w_hann = 0.5 * (1.0 - np.cos(2 * np.pi * m / M))

spec_rect = np.abs(np.fft.rfft(sig * w_rect))
spec_hann = np.abs(np.fft.rfft(sig * w_hann))
print("rect |X| bins 0..8:", np.round(spec_rect, 3).tolist())
print("hann |X| bins 0..8:", np.round(spec_hann, 3).tolist())
print("rect bin6/bin2:", round(float(spec_rect[6] / spec_rect[2]), 4))
print("hann bin6/bin2:", round(float(spec_hann[6] / spec_hann[2]), 4))

fs_stft = 16000
for win in (256, 1024):
    print(f"fs={fs_stft}, M={win}: dt={win / fs_stft * 1000:.1f} ms, df={fs_stft / win:.2f} Hz")
```

## Where this shows up in AI systems

Multimodal LLMs that accept speech or audio rely on Hann-windowed STFTs and mel filterbanks to convert raw waveforms into frame tokens. Vision backbones apply low-pass anti-aliasing filters before strided downsampling so high-frequency textures do not fold into false spatial artifacts. Both applications build directly on the sampling and convolution theorems from [Signal processing essentials: sampling, convolution, and the STFT](/courses/math/signal-processing-essentials).

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example with h = [0.5, 0.5], what happens to an input cosine at the Nyquist frequency omega = pi?",
      "options": [
        "Its magnitude is multiplied by 0.000, cancelling it completely",
        "It passes through unchanged with gain 1.000",
        "It is amplified by a factor of two",
        "It becomes unstable because the filter has a pole outside the unit circle"
      ],
      "answer": 0,
      "explain": "For h = [0.5, 0.5], |H(e^(i*omega))| = |cos(omega/2)|, which equals cos(pi/2) = 0 at omega = pi. Alternating samples (+1, -1, +1, -1) average to zero."
    },
    {
      "q": "What happens to the time-frequency resolution of an STFT when you quadruple the window length M from 256 to 1024 at a fixed sample rate?",
      "options": [
        "Both time and frequency resolution improve by a factor of four",
        "Time resolution improves by a factor of four and frequency resolution stays unchanged",
        "Nyquist frequency increases by a factor of four",
        "Frequency bin spacing becomes four times finer, while each frame spans four times longer in time"
      ],
      "answer": 3,
      "explain": "Bin spacing is df = fs / M and frame duration is dt = M / fs. At 16,000 Hz, moving from M = 256 to M = 1024 sharpens df from 62.50 Hz to 15.62 Hz while stretching dt from 16.0 ms to 64.0 ms."
    },
    {
      "q": "Why does applying a Hann window before the DFT reduce spectral leakage compared with a rectangular window?",
      "options": [
        "It increases the sample rate above the Nyquist limit",
        "It tapers frame edges smoothly to zero, removing the sharp boundary jump that spreads energy into distant bins",
        "It deletes all frequencies below bin 2",
        "It turns circular convolution into linear convolution automatically"
      ],
      "answer": 1,
      "explain": "A rectangular window cuts the wave abruptly at frame boundaries, creating wide sidelobes when a tone does not fall exactly on a bin. In the worked example, the Hann window cuts the bin 6 to bin 2 ratio from 0.2402 down to 0.009."
    }
  ]
}
```
