---
title: "Video understanding and frame sampling"
summary: "Video models turn sampled frames into visual tokens, so sampling rate and spatial resolution control both temporal detail and context cost."
---

A single image already takes hundreds of visual tokens in a multimodal language model. A short video recorded at 30 frames per second contains hundreds or thousands of images, most of them nearly identical to their neighbours. Feeding every frame directly into a transformer blows past the context window and wastes compute on repeated background pixels.

Drag left and right in the sketch below to change the frame sampling rate for a 20-second clip (illustrative numbers: 144 visual tokens per frame, 220 prompt tokens, and a 4,096-token budget). The orange ticks mark when each frame is grabbed. The cobalt bar shows visual tokens, the teal bar adds the prompt tokens, and the vertical orange line marks the budget ceiling.

```p5
// @title Frame sampling rate and token budget
// @height 360
// @caption Drag left and right to change frames per second on a 20-second clip and watch the token bar cross the 4,096 budget.
function sketch(p, size) {
  var rates = [0.25, 0.5, 1, 2, 4];
  var idx = 2; // starts at 1 fps
  var duration = 20;
  var tokensPerFrame = 144;
  var textTokens = 220;
  var budget = 4096;
  var barMax = 12000;
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function pickRate() {
    var i = Math.floor(p.mouseX / p.width * rates.length);
    idx = Math.max(0, Math.min(rates.length - 1, i));
  }
  p.mousePressed = function () { pickRate(); };
  p.mouseDragged = function () { pickRate(); return false; };
  p.draw = function () {
    p.background(250, 250, 251);
    var r = rates[idx];
    var frames = Math.floor(duration * r);
    var vis = frames * tokensPerFrame;
    var total = vis + textTokens;
    var gap = 1 / r;
    var L = 40, R = p.width - 28, barW = R - L;
    // Timeline of sampled frames
    var ty = 74;
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.noStroke();
    p.text("Sampled timeline (20 s clip): " + r + " fps, " + frames + " frames, gap " + gap.toFixed(2) + " s", L, 24);
    p.stroke(20, 24, 31);
    p.strokeWeight(2);
    p.line(L, ty, R, ty);
    p.stroke(255, 79, 31);
    p.strokeWeight(2);
    for (var f = 0; f < frames; f++) {
      var x = L + (f / Math.max(1, frames)) * barW;
      p.line(x, ty - 16, x, ty + 16);
    }
    p.noStroke();
    p.fill(110, 118, 129);
    p.text("0 s", L, ty + 22);
    p.textAlign(p.RIGHT, p.TOP);
    p.text("20 s", R, ty + 22);
    // Token budget bar
    var by = 186, bh = 36;
    p.textAlign(p.LEFT, p.TOP);
    p.fill(20, 24, 31);
    p.text("Token budget (scale 0 to 12,000 tokens)", L, by - 26);
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.noFill();
    p.rect(L, by, barW, bh);
    var visW = Math.min(vis, barMax) / barMax * barW;
    var txtW = Math.min(textTokens, Math.max(0, barMax - vis)) / barMax * barW;
    p.noStroke();
    p.fill(36, 70, 216);
    p.rect(L, by, visW, bh);
    p.fill(14, 140, 122);
    p.rect(L + visW, by, txtW, bh);
    var bx = L + (budget / barMax) * barW;
    p.stroke(255, 79, 31);
    p.strokeWeight(2);
    p.line(bx, by - 10, bx, by + bh + 10);
    p.noStroke();
    p.fill(255, 79, 31);
    p.text("4,096 limit", bx + 6, by + bh + 6);
    // Legend and totals
    p.fill(36, 70, 216);
    p.text("Visual: " + vis + " tokens (" + (r * tokensPerFrame) + " tok/s)", L, by + bh + 38);
    p.fill(14, 140, 122);
    p.text("Prompt + text: " + textTokens + " tokens", L, by + bh + 62);
    var over = total - budget;
    if (over > 0) {
      p.fill(255, 79, 31);
      p.text("Total: " + total + " tokens (over budget by " + over + ")", L, by + bh + 86);
    } else {
      p.fill(20, 24, 31);
      p.text("Total: " + total + " tokens (fits with " + (-over) + " left)", L, by + bh + 86);
    }
  };
}
```

## The idea

Most multimodal language models treat a video as an ordered list of still images, sometimes paired with an audio transcript or audio tokens. Each selected frame passes through the same vision encoder and projector as a single photo, producing $c$ visual tokens per frame.

The first knob is the **sampling rate** $r$, measured in frames per second (fps). Lowering $r$ cuts token count linearly, because consecutive frames in a slow scene carry almost the same information. The risk is temporal blind spots: when the gap between sampled frames ($1 / r$ seconds) is longer than an action, that action can start and finish completely between two ticks on the timeline.

The second knob is **per-frame token cost** $c$, controlled by image resolution or spatial token merging (such as the $2 \times 2$ merge from the vision-language models lesson). With a fixed token budget, video systems always trade **time resolution** (more frames per second) against **spatial detail** (more tokens per frame). Answering "what text is written on the whiteboard?" favours fewer, sharper frames. Answering "in what order did the player touch the three cones?" favours more frames per second with fewer tokens each.

Sampling does not have to be evenly spaced. Three common strategies are:

- **Uniform sampling.** Pick frames at a fixed interval, such as 1 fps. Simple and predictable in cost.
- **Change-based (keyframe) sampling.** Keep frames where the picture changes sharply, such as camera cuts, and skip static stretches.
- **Coarse-to-fine sampling.** Scan the clip cheaply at a low rate to find the relevant moments, then re-sample those short segments at a higher rate.

## The formula

For a video of duration $T$ seconds, sampled at $r$ frames per second, with $c$ visual tokens per frame, a non-visual token count $L_{\text{text}}$ (prompt plus optional transcript), and a total budget $B$:

$$
N_{\text{frames}} = \lfloor T \cdot r \rfloor, \qquad \text{rate}_{\text{tok}} = r \cdot c, \qquad N_{\text{video}} = N_{\text{frames}} \cdot c
$$

$$
N_{\text{max}} = \left\lfloor \frac{B - L_{\text{text}}}{c} \right\rfloor
$$

Here $N_{\text{frames}}$ is the number of sampled frames (rounded down), $\text{rate}_{\text{tok}}$ is the visual token cost per second of video, $N_{\text{video}}$ is the total visual token count, and $N_{\text{max}}$ is the maximum number of frames that fit inside the budget $B$.

## The worked example

Use illustrative values matching the sketch: a $T = 20$-second clip, $c = 144$ visual tokens per frame (the same count as a $2 \times 2$ merged $336 \times 336$ image), $L_{\text{text}} = 220$ prompt tokens, and a total context budget of $B = 4{,}096$ tokens.

| Rate $r$ (fps) | Gap $1/r$ (s) | Frames $N_{\text{frames}}$ | Tokens/sec ($r \cdot c$) | Visual tokens $N_{\text{video}}$ | Total tokens | Fits 4,096? |
|---|---|---|---|---|---|---|
| 0.25 | 4.0 | 5 | 36 | 720 | 940 | Yes |
| 0.5 | 2.0 | 10 | 72 | 1,440 | 1,660 | Yes |
| 1 | 1.0 | 20 | 144 | 2,880 | 3,100 | Yes |
| 2 | 0.5 | 40 | 288 | 5,760 | 5,980 | No |
| 4 | 0.25 | 80 | 576 | 11,520 | 11,740 | No |
| 30 (native) | 0.033 | 600 | 4,320 | 86,400 | 86,620 | No |

Look at three concrete takeaways from the numbers:

- **Native video explodes the budget.** Taking every frame at 30 fps costs $30 \times 144 = 4{,}320$ visual tokens per single second, so 20 seconds requires 86,400 visual tokens (plus 220 prompt tokens), over 21 times the budget.
- **Exact budget ceiling.** Subtracting the 220 prompt tokens leaves $4{,}096 - 220 = 3{,}876$ tokens for video. Dividing by 144 gives $\lfloor 3{,}876 / 144 \rfloor = 26$ frames maximum, because $26 \times 144 + 220 = 3{,}964 \le 4{,}096$, while 27 frames need $4{,}108$. Over 20 seconds, 26 frames is $26 / 20 = 1.3$ fps.
- **Time versus detail trade-off.** If you compress each frame by a factor of 4, from $c = 144$ down to $c = 36$ tokens per frame, then sampling at 4 fps (80 frames) costs $80 \times 36 = 2{,}880$ visual tokens and 3,100 total tokens. That matches the exact budget of 1 fps at 144 tokens per frame, trading spatial sharpness for four times finer timing.

## Code

This script reproduces the table, the budget ceiling, and the compression trade-off.

```python
duration = 20
tokens_per_frame = 144
text_tokens = 220
budget = 4096

for r in (0.25, 0.5, 1, 2, 4, 30):
    frames = int(duration * r)
    vis = frames * tokens_per_frame
    total = vis + text_tokens
    tok_per_sec = int(r * tokens_per_frame)
    gap = round(1 / r, 3)
    print(f"r={r}: gap={gap}s, frames={frames}, tok/s={tok_per_sec}, vis={vis}, total={total}, fits={total <= budget}")

max_frames = (budget - text_tokens) // tokens_per_frame
max_fps = round(max_frames / duration, 3)
print("max frames in budget:", max_frames)
print("max uniform fps:", max_fps)

# Same visual budget with 4x fewer tokens per frame at 4 fps
c_small = 36
frames_4fps = int(duration * 4)
vis_small = frames_4fps * c_small
print("4 fps at 36 tok/frame: vis =", vis_small, "total =", vis_small + text_tokens)
```

The script prints each row from `r=0.25: gap=4.0s, frames=5, tok/s=36, vis=720, total=940, fits=True` through `r=30: gap=0.033s, frames=600, tok/s=4320, vis=86400, total=86620, fits=False`, followed by `max frames in budget: 26`, `max uniform fps: 1.3`, and `4 fps at 36 tok/frame: vis = 2880 total = 3100`.

## Where this shows up in LLMs

Long-context multimodal models commonly sample around 1 frame per second by default and let callers adjust both rate and resolution depending on the task. Systems that handle hour-long recordings combine frame sampling with temporal pooling (merging tokens across adjacent frames) or index the spoken transcript first so visual frames are only loaded for candidate clips.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "For a 20-second clip at 144 tokens per frame and a 220-token prompt, what is the maximum number of frames that fit in a 4,096-token budget?",
      "options": [
        "28",
        "27",
        "26",
        "20"
      ],
      "answer": 2,
      "explain": "After reserving 220 prompt tokens, 3,876 tokens remain. Dividing by 144 and rounding down gives 26 frames (3,964 total tokens). Frame 27 pushes the total to 4,108, which exceeds 4,096."
    },
    {
      "q": "Why can sampling at 0.25 frames per second miss a 2-second hand gesture?",
      "options": [
        "The model drops the audio track below 1 fps",
        "The gap between sampled frames is 4 seconds, so the gesture can finish between two frames",
        "Visual tokens become negative at low rates",
        "The prompt tokens erase the first frame"
      ],
      "answer": 1,
      "explain": "At 0.25 fps, one frame is taken every 4 seconds. An event lasting 2 seconds can occur entirely inside that 4-second gap without appearing in any sampled frame."
    },
    {
      "q": "With the visual budget fixed at 2,880 tokens for a 20-second clip, what changes when you switch from 1 fps at 144 tokens/frame to 4 fps at 36 tokens/frame?",
      "options": [
        "Total visual tokens drop by half",
        "Both time resolution and spatial detail improve",
        "The clip shrinks to 5 seconds",
        "Time resolution improves by 4 times, while per-frame spatial detail decreases"
      ],
      "answer": 3,
      "explain": "Both settings spend 2,880 visual tokens (20 times 144 equals 80 times 36). Moving to 4 fps captures shorter events, but each frame carries four times fewer tokens of visual detail."
    },
    {
      "q": "At 30 frames per second and 144 tokens per frame, how many visual tokens does one second of video require?",
      "options": [
        "4,320",
        "2,880",
        "576",
        "86,400"
      ],
      "answer": 0,
      "explain": "One second holds 30 frames, and 30 times 144 equals 4,320 visual tokens. The number 86,400 is the cost for the full 20-second clip."
    }
  ]
}
```
