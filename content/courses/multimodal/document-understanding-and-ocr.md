---
title: "Document understanding and OCR"
summary: "Pages combine text, layout, and tables, so models pair OCR reading order with bounding boxes, or decode markdown directly from pixels."
---

A plain text file stores words in one clean line. A scanned invoice, a tax form, or a two-column research paper does not. On a page, meaning depends on where text sits: a number next to "Total" means something different from the same number in a page footer, and jumping across columns scrambles every sentence. Document understanding turns page images back into structured text that a language model can read without losing that spatial meaning.

Drag left and right across the page below to move the orange column split line. When the line sits between the two columns (near $x = 500$), boxes read down the left column first and then the right column (`A -> C -> E -> B -> D -> F`). Push the line to either edge so all boxes fall on one side, and top-to-bottom sorting interleaves both columns (`A -> B -> C -> D -> E -> F`).

```p5
// @title Column split and reading order on a two-column page
// @height 360
// @caption Drag left and right to move the orange column split line and watch the reading order change.
function sketch(p, size) {
  var splitX = 500;
  var blocks = [
    { id: "A", x1: 60, y1: 80, x2: 440, y2: 150, text: "Summary" },
    { id: "B", x1: 540, y1: 90, x2: 920, y2: 160, text: "Totals" },
    { id: "C", x1: 60, y1: 210, x2: 440, y2: 280, text: "Item one" },
    { id: "D", x1: 540, y1: 220, x2: 920, y2: 290, text: "Tax 4.50" },
    { id: "E", x1: 60, y1: 340, x2: 440, y2: 410, text: "Item two" },
    { id: "F", x1: 540, y1: 350, x2: 920, y2: 420, text: "Due 42.50" }
  ];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  function updateSplit() {
    var L = 40, R = p.width - 40;
    if (R > L) {
      splitX = Math.round(p.constrain((p.mouseX - L) / (R - L) * 1000, 0, 1000));
    }
  }
  p.mousePressed = function () { updateSplit(); };
  p.mouseDragged = function () { updateSplit(); return false; };
  p.draw = function () {
    p.background(250, 250, 251);
    var L = 40, R = p.width - 40, T = 26, B = p.height - 64;
    var pw = R - L, ph = B - T;
    function X(v) { return L + (v / 1000) * pw; }
    function Y(v) { return T + (v / 500) * ph; }
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.noFill();
    p.rect(L, T, pw, ph);
    var ordered = blocks.slice().sort(function (a, b) {
      var ca = (a.x1 + a.x2) / 2 < splitX ? 0 : 1;
      var cb = (b.x1 + b.x2) / 2 < splitX ? 0 : 1;
      if (ca !== cb) return ca - cb;
      return a.y1 - b.y1;
    });
    for (var i = 0; i < ordered.length; i++) {
      var blk = ordered[i];
      var col = (blk.x1 + blk.x2) / 2 < splitX ? 0 : 1;
      var bx = X(blk.x1), by = Y(blk.y1), bw = X(blk.x2) - bx, bh = Y(blk.y2) - by;
      p.strokeWeight(2);
      if (col === 0) {
        p.stroke(36, 70, 216);
        p.fill(36, 70, 216, 26);
      } else {
        p.stroke(14, 140, 122);
        p.fill(14, 140, 122, 26);
      }
      p.rect(bx, by, bw, bh, 4);
      p.noStroke();
      p.fill(20, 24, 31);
      p.textSize(13);
      p.textAlign(p.LEFT, p.CENTER);
      p.text((i + 1) + ". " + blk.id + ": " + blk.text, bx + 10, by + bh / 2);
    }
    var sx = X(splitX);
    p.stroke(255, 79, 31);
    p.strokeWeight(2.5);
    p.line(sx, T - 6, sx, B + 6);
    var seq = ordered.map(function (b) { return b.id; }).join(" -> ");
    var mode = (splitX > 250 && splitX < 730) ? "column-aware order" : "interleaved row order";
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Split x = " + splitX + "   |   Order: " + seq + " (" + mode + ")", L, B + 16);
    p.fill(110, 118, 129);
    p.text("Cobalt = left of split, teal = right of split. Coordinates scaled to 0..1000.", L, B + 36);
  };
}
```

## The idea

There are two main designs for reading a document image.

The **two-stage OCR pipeline** separates geometry from language. First, a text detector draws a **bounding box** (a rectangle marking a word or line) around each region of ink. Second, a text recognizer crops each box and predicts its characters. Third, a layout step groups boxes into lines, tables, and columns to choose a **reading order**. Because pixel sizes differ across scans, layout-aware models such as *LayoutLM: Pre-training of Text and Layout for Document Image Understanding* (Xu et al., 2020) normalize every bounding box onto a fixed integer grid from 0 to 1000 and add those coordinates as embeddings alongside each text token.

The **OCR-free pipeline** skips separate boxes and feeds the page image straight into a vision-language encoder-decoder model. An early example is *OCR-free Document Understanding Transformer* (Kim et al., 2022), which reads raw pixels with a vision encoder and generates structured output (such as JSON or Markdown) directly. Skipping OCR removes cascading box errors, though fine-print text still demands high image resolution and therefore many visual tokens.

In practice, teams judge both approaches on two distinct error types: whether the boxes landed in the right places, and whether the predicted characters match the page.

## The formulas

To compare box coordinates across pages of different resolutions, normalize a pixel box $(x_1, y_1, x_2, y_2)$ on a page of width $W$ and height $H$:

$$
x'_i = \operatorname{round}\!\left(1000 \cdot \frac{x_i}{W}\right), \qquad y'_i = \operatorname{round}\!\left(1000 \cdot \frac{y_i}{H}\right)
$$

Here $x_1, y_1$ are the top-left corner, $x_2, y_2$ are the bottom-right corner, and the primed values lie on the 0 to 1000 scale.

To evaluate a predicted text box $B_p$ against a ground-truth box $B_g$, use **Intersection over Union (IoU)**:

$$
\operatorname{IoU}(B_g, B_p) = \frac{\operatorname{area}(B_g \cap B_p)}{\operatorname{area}(B_g) + \operatorname{area}(B_p) - \operatorname{area}(B_g \cap B_p)}
$$

Here $B_g \cap B_p$ is the overlapping rectangle. IoU is 0 when the boxes do not touch and 1 when they match exactly.

To evaluate recognized text, use the **Levenshtein edit distance**: the minimum number of single-step edits needed to turn the prediction into the reference. Counting substitutions $S$, deletions $D$, and insertions $I$ against reference length $N$:

$$
\text{CER} = \frac{S + D + I}{N_{\text{chars}}}, \qquad \text{WER} = \frac{S + D + I}{N_{\text{words}}}
$$

Here CER is **Character Error Rate**, WER is **Word Error Rate**, $N_{\text{chars}}$ is the number of characters in the reference string (including spaces), and $N_{\text{words}}$ is the number of words.

## The worked example

Consider an illustrative scanned page of size $W = 1000$ by $H = 1200$ pixels. One line has ground-truth box $B_g = (100, 240, 500, 360)$ and a detector predicts $B_p = (120, 250, 480, 370)$.

1. **Normalize coordinates.** Dividing $x$ by $1000$ and $y$ by $1200$ and scaling by $1000$ maps $B_g$ to $(100, 200, 500, 300)$. The prediction $B_p$ maps to $(120, 208, 480, 308)$.
2. **Compute IoU.** The overlap spans $x$ from $120$ to $480$ (width $360$) and $y$ from $250$ to $360$ (height $110$), so its area is $360 \times 110 = 39{,}600$. Ground truth has area $400 \times 120 = 48{,}000$, and the prediction has area $360 \times 120 = 43{,}200$. The union is $48{,}000 + 43{,}200 - 39{,}600 = 51{,}600$. Thus $\text{IoU} = 39{,}600 / 51{,}600 = 0.767$.
3. **Measure CER and WER.** Suppose the reference text is `"TOTAL DUE 42.50"` (15 characters, 3 words) and OCR outputs `"T0TAL DUE 4250"`. The letter `O` became the digit `0` (one substitution) and the decimal point disappeared (one deletion). That gives 2 character edits, so $\text{CER} = 2 / 15 = 0.133$. At the word level, both `"TOTAL"` and `"42.50"` differ from the prediction (2 substitutions out of 3 words), so $\text{WER} = 2 / 3 = 0.667$. Adding a single extra space (`"T0TAL  DUE 4250"`) adds one insertion, pushing character edits to 3 and CER to $3 / 15 = 0.2$.

| Metric | Reference | Prediction | Edits / Area | Value |
|---|---|---|---|---|
| Box IoU | (100, 240, 500, 360) | (120, 250, 480, 370) | 39,600 / 51,600 | 0.767 |
| CER | `"TOTAL DUE 42.50"` | `"T0TAL DUE 4250"` | 2 / 15 chars | 0.133 |
| WER | `"TOTAL DUE 42.50"` | `"T0TAL DUE 4250"` | 2 / 3 words | 0.667 |

Notice why CER alone can mislead on invoices and forms: two tiny character errors leave 86.7% of characters right, yet corrupt two-thirds of the words and turn $42.50 into $4250.

## Code

This standard-library script reproduces the normalized boxes, IoU, reading orders, CER, and WER from the worked example.

```python
page_w, page_h = 1000, 1200
gt = (100, 240, 500, 360)
pred = (120, 250, 480, 370)

def normalize_box(box, w, h):
    x1, y1, x2, y2 = box
    return (
        round(1000 * x1 / w),
        round(1000 * y1 / h),
        round(1000 * x2 / w),
        round(1000 * y2 / h),
    )

def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter, union, inter / union

print("gt normalized (0..1000):", normalize_box(gt, page_w, page_h))
print("pred normalized (0..1000):", normalize_box(pred, page_w, page_h))
inter, union, score = iou(gt, pred)
print(f"inter={inter}, union={union}, iou={round(score, 3)}")

blocks = [
    ("A", 60, 80, 440, 150, "Summary"),
    ("B", 540, 90, 920, 160, "Totals"),
    ("C", 60, 210, 440, 280, "Item one"),
    ("D", 540, 220, 920, 290, "Tax 4.50"),
    ("E", 60, 340, 440, 410, "Item two"),
    ("F", 540, 350, 920, 420, "Due 42.50"),
]
naive = [b[0] for b in sorted(blocks, key=lambda b: (b[2], b[1]))]
col_aware = [b[0] for b in sorted(blocks, key=lambda b: (0 if (b[1] + b[3]) / 2 < 500 else 1, b[2]))]
print("naive order:", " -> ".join(naive))
print("column-aware order:", " -> ".join(col_aware))

def edit_distance(ref, hyp):
    m, n = len(ref), len(hyp)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[m][n]

ref_text = "TOTAL DUE 42.50"
hyp_text = "T0TAL DUE 4250"
c_dist = edit_distance(list(ref_text), list(hyp_text))
w_dist = edit_distance(ref_text.split(), hyp_text.split())
print(f"char edits={c_dist}, CER={round(c_dist / len(ref_text), 3)}")
print(f"word edits={w_dist}, WER={round(w_dist / len(ref_text.split()), 3)}")

hyp_text_2 = "T0TAL  DUE 4250"
c_dist_2 = edit_distance(list(ref_text), list(hyp_text_2))
print(f"with extra space: char edits={c_dist_2}, CER={round(c_dist_2 / len(ref_text), 3)}")
```

## Where this shows up in LLMs

Most retrieval-augmented generation (RAG) pipelines ingest PDFs, slide decks, and reports. If the parser interleaves two columns or drops table borders before chunking, even a strong language model retrieves broken sentences and hallucinates numbers. Many production systems pair a fast layout-aware OCR parser for clean text indexing with a multimodal vision-language model for tricky charts, handwritten notes, or dense tables.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why do layout-aware document models normalize bounding box coordinates to a 0 to 1000 scale?",
      "options": [
        "To encrypt the text inside each box",
        "To make character recognition run without a GPU",
        "So positions share the same scale regardless of page pixel resolution",
        "Because IoU only works on integer coordinates"
      ],
      "answer": 2,
      "explain": "Scans arrive at different widths and heights. Mapping every box onto 0..1000 lets the model represent relative page layout consistently across resolutions."
    },
    {
      "q": "In the worked example, why is WER (0.667) much higher than CER (0.133) for 'T0TAL DUE 4250'?",
      "options": [
        "Just two character errors each corrupt a separate word, affecting 2 of the 3 words",
        "WER counts spaces as separate words",
        "CER ignores numbers and punctuation",
        "The denominator for WER is always 3"
      ],
      "answer": 0,
      "explain": "One substitution ('O' to '0') breaks 'TOTAL' and one deletion ('.') breaks '42.50'. That is only 2 of 15 characters, yet 2 of the 3 words become wrong."
    },
    {
      "q": "What happens in the interactive sketch when you drag the split line to x = 100?",
      "options": [
        "Only the left column is displayed",
        "The right column is read before the left column",
        "Boxes are sorted by text length",
        "All six boxes lie right of the split, so sorting interleaves both columns by row"
      ],
      "answer": 3,
      "explain": "Every box center sits past x = 100, so every box gets the same column index and falls back to top-to-bottom order (A -> B -> C -> D -> E -> F)."
    },
    {
      "q": "What does an OCR-free document model replace in the classic two-stage pipeline?",
      "options": [
        "The evaluation metric CER",
        "The separate text detector and recognizer stages, decoding structured text straight from pixels",
        "The language model's tokenizer",
        "The need for high-resolution input images"
      ],
      "answer": 1,
      "explain": "OCR-free models encode the page image directly and generate text or JSON tokens. They still need high resolution so small printed characters stay readable."
    }
  ]
}
```
