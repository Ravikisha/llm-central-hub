---
title: "Text-to-speech and neural vocoders"
summary: "Text-to-speech pipelines map characters to mel spectrograms, then a neural vocoder turns those compressed frames back into a waveform."
---

Speech synthesis reverses speech recognition. Given a short string of text, the system must output tens of thousands of air-pressure samples per second with natural rhythm, pitch, and pronunciation. Generating 24,000 raw audio samples directly from a sentence is hard because the model has to predict tiny wave oscillations and long-range prosody at the same time. Modern text-to-speech (TTS) systems break the job in half.

Read the pipeline diagram from left to right. Raw text is normalized into spoken words and mapped to phonemes. An acoustic model predicts how long each phoneme lasts and builds a compressed time-frequency grid called a mel spectrogram. Finally, a neural vocoder upsamples those frames back into a playable waveform.

```mermaid
flowchart LR
    TXT["Raw text"] --> NORM["Text normalization"]
    NORM --> G2P["Phonemes (G2P)"]
    G2P --> DUR["Duration predictor"]
    DUR --> AC["Acoustic model"]
    SPK["Speaker embedding"] --> AC
    AC --> MEL["Mel spectrogram"]
    MEL --> VOC["Neural vocoder"]
    VOC --> WAV["Audio waveform"]
```

## The idea

Splitting synthesis into two stages keeps each network focused on one timescale.

**Front-end text processing.** Raw text contains ambiguous strings such as `"Dr. Lee paid $42"`. **Text normalization** spells those out as `"doctor lee paid forty two dollars"`. Next, a **grapheme-to-phoneme (G2P)** step converts written letters into **phonemes** (the distinct speech sounds in a language), so `"cat"` and `"kite"` share the initial `/k/` sound and irregular words get spoken properly.

**Acoustic model.** Rather than predicting raw waveform samples, the acoustic model predicts a **mel spectrogram** (introduced in the audio and spectrograms lesson). Each frame summarizes a short window of audio frequencies on the human-perceived mel scale. In non-autoregressive designs, a **duration predictor** estimates how many mel frames each phoneme spans, and a length regulator repeats each phoneme vector that many times. Scaling those durations up or down changes speaking rate without changing pitch.

**Neural vocoder.** A mel spectrogram discards phase information and moves at a slow frame rate, so you cannot play it directly through a speaker. A **neural vocoder** learns to reconstruct the fast oscillating waveform from mel frames. Early neural vocoders such as *WaveNet: A Generative Model for Raw Audio* (van den Oord et al., 2016) generated one sample at a time autoregressively; *Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions* (Shen et al., 2018) paired that vocoder with a mel-predicting acoustic model. Later parallel vocoders such as *HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis* (Kong et al., 2020) apply stacked transposed convolutions to upsample all mel frames in one forward pass, running many times faster than real time.

## The formulas

With sample rate $f_s$ (samples per second) and hop length $H$ (samples between consecutive mel frames), the frame rate and total waveform length for $T$ mel frames are:

$$
r_f = \frac{f_s}{H}, \qquad N_{\text{samples}} = T \cdot H, \qquad d = \frac{N_{\text{samples}}}{f_s}
$$

Here $r_f$ is the mel frame rate in frames per second, $N_{\text{samples}}$ is the number of output audio samples, and $d$ is the clip duration in seconds. Because each mel frame must expand to $H$ waveform samples, the product of a parallel vocoder's upsampling strides $u_i$ must equal $H$:

$$
\prod_{i} u_i = H
$$

To check whether synthesis is fast enough for live conversation, compute the **Real-Time Factor (RTF)**:

$$
\text{RTF} = \frac{t_{\text{gen}}}{d}
$$

Here $t_{\text{gen}}$ is the wall-clock time spent generating the clip and $d$ is the duration of the generated audio. An RTF below 1.0 means the system generates audio faster than it plays back.

## The worked example

Take an illustrative TTS setup with $f_s = 24{,}000$ Hz, hop length $H = 256$ samples, and $M = 80$ mel bins.

1. **Frame rate.** Each second holds $r_f = 24{,}000 / 256 = 93.75$ mel frames, so one frame step is $1000 \times 256 / 24{,}000 = 10.667$ ms.
2. **Phoneme durations.** Suppose the word `"cats"` (`/k ae t s/`) receives illustrative base durations of 8, 16, 8, and 12 mel frames. The total is $T = 44$ frames.
3. **Waveform size vs mel grid.** The vocoder expands 44 frames by $H = 256$ to produce $44 \times 256 = 11{,}264$ audio samples, lasting $11{,}264 / 24{,}000 = 0.469$ seconds (469.333 ms). The mel spectrogram holds $44 \times 80 = 3{,}520$ numbers, which is $3.2$ times fewer values than the raw waveform and 256 times shorter along the time axis.
4. **Upsampling stages.** A parallel vocoder with strides `[8, 8, 2, 2]` expands sequence length from $T \to 8T \to 64T \to 128T \to 256T$, hitting $H = 256$ exactly.
5. **Speaking rate control.** Multiplying each phoneme duration by 0.75 (faster) gives `[6, 12, 6, 9]` frames (33 frames, 8,448 samples, 0.352 s). Multiplying by 1.25 (slower) gives `[10, 20, 10, 15]` frames (55 frames, 14,080 samples, 0.587 s).

| Rate scale | Phoneme frames (k, ae, t, s) | Total frames $T$ | Samples $N_{\text{samples}}$ | Duration (s) |
|---|---|---|---|---|
| 0.75 (faster) | 6, 12, 6, 9 | 33 | 8,448 | 0.352 |
| 1.00 (base) | 8, 16, 8, 12 | 44 | 11,264 | 0.469 |
| 1.25 (slower) | 10, 20, 10, 15 | 55 | 14,080 | 0.587 |

6. **Real-Time Factor.** If the acoustic model and vocoder finish the 0.469-second clip in $t_{\text{gen}} = 0.05$ seconds, then $\text{RTF} = 0.05 / 0.469 = 0.107$. Inverting gives a speedup of $9.387$ times faster than real time.

## Code

This standard-library block reproduces every number above, plus an illustrative bitrate comparison against a discrete neural audio codec (50 frames per second, 8 codebooks, 10 bits per code).

```python
sr = 24000
hop = 256
n_mels = 80

frame_rate = sr / hop
frame_ms = 1000 * hop / sr
print(f"frame_rate={round(frame_rate, 3)} frames/s, step={round(frame_ms, 3)} ms")

phonemes = [("k", 8), ("ae", 16), ("t", 8), ("s", 12)]
base_frames = sum(d for _, d in phonemes)
base_samples = base_frames * hop
base_dur_s = base_samples / sr
mel_values = base_frames * n_mels
print(f"base_frames={base_frames}, samples={base_samples}, dur_s={round(base_dur_s, 3)}")
print(f"mel_values={mel_values}, compression_ratio={round(base_samples / mel_values, 3)}")

stages = [8, 8, 2, 2]
prod = 1
cumulative = []
for s in stages:
    prod *= s
    cumulative.append(prod)
print("upsample_stages:", stages, "cumulative:", cumulative)

for rate in [0.75, 1.0, 1.25]:
    scaled = [(ph, max(1, round(d * rate))) for ph, d in phonemes]
    total_f = sum(d for _, d in scaled)
    print(f"rate={rate}: {scaled}, frames={total_f}, samples={total_f * hop}, dur_s={round(total_f * hop / sr, 3)}")

gen_time_s = 0.05
rtf = gen_time_s / base_dur_s
print(f"RTF={round(rtf, 3)}, speedup={round(1 / rtf, 3)}")

codec_fps, codebooks, bits_per_code = 50, 8, 10
tokens_for_clip = round(base_dur_s * codec_fps * codebooks)
pcm_bps = sr * 16
codec_bps = codec_fps * codebooks * bits_per_code
print(f"codec_tokens={tokens_for_clip}, pcm_kbps={round(pcm_bps / 1000, 3)}, codec_kbps={round(codec_bps / 1000, 3)}, ratio={round(pcm_bps / codec_bps, 3)}")
```

## Where this shows up in LLMs

Voice assistants and multimodal language models increasingly replace mel spectrograms with **discrete audio tokens** from a neural audio codec. With illustrative settings of 50 frames per second, 8 codebooks, and 10 bits per code, speech compresses from 384.0 kbps (16-bit PCM at 24 kHz) to 4.0 kbps, a 96-fold reduction. A transformer can predict those tokens directly using the same next-token loop as text (only 188 tokens for the 0.469-second clip above), then hand them to a neural codec decoder or vocoder to render live speech.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why do classic neural TTS pipelines predict a mel spectrogram first instead of raw waveform samples?",
      "options": [
        "Mel spectrograms run at a much slower time rate, separating prosody from fine waveform oscillations",
        "Speakers can play mel spectrograms directly without decoding",
        "Raw waveforms do not contain pitch information",
        "Text normalization only works on mel frames"
      ],
      "answer": 0,
      "explain": "At 24 kHz with hop 256, the mel spectrogram is 256 times shorter in time than the waveform. A vocoder then focuses solely on reconstructing the fast wave and phase."
    },
    {
      "q": "In the worked example (24,000 Hz, hop 256), how many waveform samples correspond to 55 mel frames at rate 1.25?",
      "options": [
        "4,400 samples",
        "11,264 samples",
        "14,080 samples",
        "24,000 samples"
      ],
      "answer": 2,
      "explain": "Each mel frame expands by the hop length of 256 samples, so 55 * 256 = 14,080 samples (0.587 s). 11,264 is the base rate with 44 frames."
    },
    {
      "q": "A parallel vocoder uses upsampling strides [8, 8, 2, 2]. Which hop length does it match?",
      "options": [
        "20",
        "256",
        "80",
        "512"
      ],
      "answer": 1,
      "explain": "The product of the strides equals the hop length: 8 * 8 * 2 * 2 = 256. Adding them (20) is a common mistake."
    },
    {
      "q": "A TTS system generates 2.0 seconds of audio in 0.4 seconds of compute. What is its Real-Time Factor (RTF)?",
      "options": [
        "5.0, which is slower than real time",
        "1.6, which is near real time",
        "0.4, which is fixed regardless of clip length",
        "0.2, which is 5 times faster than real time"
      ],
      "answer": 3,
      "explain": "RTF is generation time divided by audio duration: 0.4 / 2.0 = 0.2. Because it is below 1.0, the system runs 5 times faster than playback."
    }
  ]
}
```
