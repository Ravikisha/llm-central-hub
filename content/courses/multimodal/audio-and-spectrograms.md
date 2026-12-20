---
title: "Audio and spectrograms"
summary: "Sound becomes a list of samples, and a spectrogram turns short windows of those samples into frequency patterns a model can read."
---

A sound wave is a pressure that changes smoothly over time, and a model cannot read a smooth curve directly. It needs a list of numbers. The problem is to turn a continuous sound into a grid of values that keeps the pitch and rhythm of speech or music, and that a neural network can process like any other input.

The picture below shows the two steps. The top band is a waveform, one value per sample. The window slides along it, and the bars underneath show the frequencies inside the window. Drag left and right to move the window. Notice that the bars stay the same from frame to frame, because the tone does not change. Two peaks appear, one for each sine wave in the signal.

```p5
// @title Framing a signal and taking its spectrum
// @height 360
// @caption Drag left and right to slide a 256-sample frame along the signal. The bars show that frame's spectrum: two peaks, at bins 14 and 32.
function sketch(p, size) {
  var fs = 8000, N = 256, hop = 128, nFrames = 61;
  var x = [];
  var f = 0, lastF = -1, mags = [];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
    for (var n = 0; n < fs; n++) {
      x.push(Math.sin(2 * Math.PI * 440 * n / fs) + Math.sin(2 * Math.PI * 1000 * n / fs));
    }
  };
  function spectrum(start) {                 // DFT magnitude of one frame, normalised
    var out = [];
    for (var k = 0; k <= N / 2; k++) {
      var re = 0, im = 0;
      for (var n = 0; n < N; n++) {
        var ang = 2 * Math.PI * k * n / N;
        re += x[start + n] * Math.cos(ang);
        im -= x[start + n] * Math.sin(ang);
      }
      out.push(Math.sqrt(re * re + im * im) / (N / 2));
    }
    return out;
  }
  p.mousePressed = function () { setF(); };
  p.mouseDragged = function () { setF(); return false; };
  function setF() {
    var i = Math.floor(p.mouseX / p.width * nFrames);
    f = Math.max(0, Math.min(nFrames - 1, i));
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var W = p.width, H = p.height;
    var wy = 16, wh = H * 0.36, mid = wy + wh / 2;
    var start = f * hop;
    if (f !== lastF) { mags = spectrum(start); lastF = f; }
    // waveform, one point per pixel column
    p.stroke(20, 24, 31); p.strokeWeight(1);
    for (var px = 0; px < W; px++) {
      var n = Math.floor(px * fs / W);
      p.point(px, mid - x[n] * wh / 4.5);
    }
    // the frame window
    p.noFill(); p.stroke(255, 79, 31); p.strokeWeight(2);
    p.rect(start / fs * W, wy, N / fs * W, wh);
    // spectrum bars, bins 0 to 128
    var by = H - 14, bh = H * 0.36, x0 = 30, bw = (W - 60) / 129;
    p.noStroke(); p.fill(36, 70, 216);
    for (var k = 0; k <= N / 2; k++) {
      var h = Math.min(1, mags[k]) * bh;
      p.rect(x0 + k * bw, by - h, Math.max(1, bw - 1), h);
    }
    p.fill(20, 24, 31); p.textSize(13); p.textAlign(p.LEFT, p.TOP);
    p.text("frame " + f + " starts at sample " + start + " (" + (start / fs).toFixed(3) + " s)", 30, wy + wh + 8);
    p.fill(110, 118, 129);
    p.text("bins 14 and 32 carry the peaks (437.5 Hz and 1000 Hz)", 30, wy + wh + 28);
  };
}
```

## The idea

A microphone records the wave many times per second. Each reading is a sample, and the number of readings per second is the sample rate $f_s$. Telephone speech is often sampled at 8000 samples per second. Music is usually sampled at 44100 or 48000. The sample rate sets the highest frequency that can be represented. That limit is the Nyquist frequency, half the sample rate. At 8000 Hz the limit is 4000 Hz. Any tone above that folds back and appears as a false lower tone.

A single frame of samples is too long to describe one pitch, so the signal is cut into short overlapping windows. Each window is a frame. The frame length is the number of samples in it, and the hop is how far the window moves before the next frame starts. A hop shorter than the frame length makes the frames overlap, so no part of the signal is missed at a boundary.

For each frame, the discrete Fourier transform (DFT) measures how much of each frequency is present. Its output is a set of bins, and bin $k$ corresponds to the frequency $k f_s / N$, where $N$ is the frame length. The magnitude of each bin is the strength of that frequency. Stacking the magnitudes of all frames in time order gives a spectrogram, a picture with time on one axis and frequency on the other.

Frequency is not heard on a linear scale. Human pitch perception is closer to a logarithm, so the mel scale stretches low frequencies and compresses high ones. Mel-spaced filters are a common way to summarise each spectrum before a model sees it.

## The formula

The mel scale maps a frequency $f$ in hertz to a mel value $m$:

$$
m = 2595 \log_{10}\left(1 + \frac{f}{700}\right)
$$

Here $f$ is the frequency in hertz, $\log_{10}$ is the base-10 logarithm, and $m$ is the pitch in mels. The constant 700 sets where the scale bends from roughly linear to logarithmic. Equal steps in $m$ sound like roughly equal steps in pitch.

The number of frames for a signal of $L$ samples, with frame length $N$ and hop $H$, is

$$
\text{frames} = 1 + \left\lfloor \frac{L - N}{H} \right\rfloor
$$

Here $\lfloor \cdot \rfloor$ rounds down, so the last incomplete frame is dropped.

## The worked example

Take a 1-second signal sampled at 8000 Hz that is the sum of a 440 Hz sine and a 1000 Hz sine. It has $L = 8000$ samples. The frames are $N = 256$ samples long with a hop of $H = 128$.

The number of frames is $1 + \lfloor (8000 - 256) / 128 \rfloor = 1 + \lfloor 60.5 \rfloor = 61$.

The frequency resolution is $f_s / N = 8000 / 256 = 31.25$ Hz, so neighbouring bins are 31.25 Hz apart. The Nyquist limit is 4000 Hz, which gives $256 / 2 + 1 = 129$ useful bins from 0 Hz up to 4000 Hz.

Now find where each tone lands. The 440 Hz tone is at bin $440 / 31.25 = 14.08$, so it falls in bin 14, which is centred at 437.5 Hz. The 1000 Hz tone is at bin $1000 / 31.25 = 32$ exactly. Taking the FFT of frame 0 and keeping the two largest magnitudes gives bins 14 and 32. Bin 14 is slightly off the true tone, so some energy leaks into neighbouring bins. The peaks still sit at those two positions.

On the mel scale, $m(440) = 2595 \log_{10}(1 + 440/700) \approx 549.6$, and $m(1000) = 2595 \log_{10}(1 + 1000/700) \approx 1000.0$. The 1000 Hz tone is 2.27 times the frequency of the 440 Hz tone, but only 1.82 times its mel value, because the mel scale compresses high pitches.

The code below computes each of these numbers.

```python
import numpy as np

fs = 8000                       # sample rate in hertz
duration = 1.0                  # seconds
t = np.arange(int(fs * duration)) / fs
signal = np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 1000 * t)

N, hop = 256, 128               # frame length and hop, in samples
n_frames = 1 + (len(signal) - N) // hop
print("samples:", len(signal))
print("frames:", n_frames)
print("nyquist (Hz):", fs / 2)
print("frequency resolution (Hz):", fs / N)

frames = np.stack([signal[i * hop : i * hop + N] for i in range(n_frames)])
spectra = np.abs(np.fft.rfft(frames, axis=1))
print("spectrogram shape:", spectra.shape)

peaks = np.sort(np.argsort(spectra[0])[-2:])
print("peak bins in frame 0:", peaks.tolist())
print("peak frequencies (Hz):", (peaks * fs / N).tolist())

def mel(f):
    return 2595 * np.log10(1 + f / 700)

print("mel(440) =", round(mel(440.0), 1))
print("mel(1000) =", round(mel(1000.0), 1))
```

The script prints `frames: 61`, `frequency resolution (Hz): 31.25`, `spectrogram shape: (61, 129)`, and `peak bins in frame 0: [14, 32]`. The peak frequencies are 437.5 and 1000.0 Hz. The last two lines print `mel(440) = 549.6` and `mel(1000) = 1000.0`.

## Where this shows up in LLMs

Speech recognition and text-to-speech models often start from mel spectrogram frames, one vector per frame, and treat them much like patch tokens from an image. Other audio models compress the waveform with a learned neural codec, which produces discrete codes that behave like a vocabulary. A language model can then predict those audio codes the same way it predicts words, so speech and text share one sequence.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "A signal is sampled at 8000 Hz. What is the highest frequency it can represent without aliasing?",
      "options": [
        "8000 Hz",
        "1000 Hz",
        "4000 Hz",
        "16000 Hz"
      ],
      "answer": 2,
      "explain": "The Nyquist limit is half the sample rate, 8000 divided by 2, which is 4000 Hz. Choosing 8000 Hz confuses the sample rate with the limit that follows from it."
    },
    {
      "q": "In the worked example, which bin holds the 1000 Hz tone in each frame's FFT?",
      "options": [
        "Bin 14",
        "Bin 1000",
        "Bin 128",
        "Bin 32"
      ],
      "answer": 3,
      "explain": "The 1000 Hz tone is bin 32 because 1000 divided by 31.25 is exactly 32. Bin 14 is the tempting wrong answer: it holds the 440 Hz tone, which lands at 437.5 Hz after rounding to the grid."
    },
    {
      "q": "The frame length is 256 samples and the hop is 128. What does the hop control?",
      "options": [
        "How many bins each frame's FFT returns",
        "How far the window moves between frames, so consecutive frames overlap",
        "The sample rate of the audio",
        "The highest frequency in the mel scale"
      ],
      "answer": 1,
      "explain": "The hop sets the step between frame starts. Because the hop is half the frame length, each frame shares half its samples with the next one. The bin count depends only on the frame length."
    },
    {
      "q": "Why does the mel scale spread low frequencies more widely than high ones?",
      "options": [
        "Human pitch perception is closer to a logarithm than to a straight line",
        "Low frequencies are louder in every recording",
        "The DFT cannot measure low frequencies accurately",
        "Mel values are always whole numbers"
      ],
      "answer": 0,
      "explain": "The formula takes a logarithm of frequency, so equal steps in mels match roughly equal steps in perceived pitch. Loudness and DFT accuracy are unrelated to this design choice."
    }
  ]
}
```
