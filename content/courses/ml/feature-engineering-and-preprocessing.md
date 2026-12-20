---
title: "Feature engineering and preprocessing"
summary: "Models only see numbers, so raw columns need scaling, encoding, and transforms fitted on training data alone to avoid leakage."
---

Raw datasets mix incompatible columns: a floor area in hundreds of square metres, a room count from one to five, a city name, and occasional missing cells. Feed them straight into a distance-based model or gradient descent and the biggest column dominates while text values break the math. Feature engineering and preprocessing turn messy tables into clean numeric arrays without leaking information from the test set.

Drag the orange outlier point left and right in the sketch below. Five normal training values sit at 40, 60, 80, 100, and 120. Watch how the three tracks rescale those five points when the sixth value moves toward 320.

```p5
// @title How one outlier squeezes scaled features
// @height 340
// @caption Drag left and right to move the orange outlier between 120 and 320.
function sketch(p, size) {
  var outlier = 200;
  var base = [40, 60, 80, 100, 120];
  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };
  p.mouseDragged = function () {
    outlier = p.constrain(p.map(p.mouseX, 90, p.width - 40, 120, 320), 120, 320);
  };
  function stats(arr) {
    var sum = 0, i;
    for (i = 0; i < arr.length; i++) sum += arr[i];
    var mu = sum / arr.length;
    var v = 0;
    for (i = 0; i < arr.length; i++) v += (arr[i] - mu) * (arr[i] - mu);
    var sd = Math.sqrt(v / arr.length);
    var mn = arr[0], mx = arr[0];
    for (i = 1; i < arr.length; i++) {
      if (arr[i] < mn) mn = arr[i];
      if (arr[i] > mx) mx = arr[i];
    }
    return { mu: mu, sd: sd, mn: mn, mx: mx };
  }
  function drawTrack(label, vals, lo, hi, y, note) {
    var L = 96, R = p.width - 36, i, x;
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(2);
    p.line(L, y, R, y);
    p.noStroke();
    p.fill(20, 24, 31);
    p.textSize(13);
    p.textAlign(p.LEFT, p.BOTTOM);
    p.text(label, L, y - 16);
    p.fill(110, 118, 129);
    p.textAlign(p.RIGHT, p.BOTTOM);
    p.text(note, R, y - 16);
    p.textAlign(p.CENTER, p.TOP);
    p.text(lo.toFixed(1), L, y + 10);
    p.text(hi.toFixed(1), R, y + 10);
    for (i = 0; i < vals.length; i++) {
      x = L + ((vals[i] - lo) / (hi - lo)) * (R - L);
      if (i === vals.length - 1) {
        p.fill(255, 79, 31);
        p.circle(x, y, 13);
      } else {
        p.fill(36, 70, 216);
        p.circle(x, y, 10);
      }
    }
  }
  p.draw = function () {
    p.background(250, 250, 251);
    var arr = base.concat([outlier]);
    var s = stats(arr);
    var mm = [], zz = [], i;
    for (i = 0; i < arr.length; i++) {
      mm.push((arr[i] - s.mn) / (s.mx - s.mn));
      zz.push((arr[i] - s.mu) / s.sd);
    }
    var mmSpan = mm[4] - mm[0];
    var zSpan = zz[4] - zz[0];
    p.noStroke();
    p.fill(110, 118, 129);
    p.textSize(13);
    p.textAlign(p.LEFT, p.TOP);
    p.text("Orange outlier value: " + outlier.toFixed(0), 20, 16);
    drawTrack("Raw scale", arr, 0, 340, 86, "normal span: 80.0");
    drawTrack("Min-max [0, 1]", mm, 0, 1, 178, "normal span: " + mmSpan.toFixed(3));
    drawTrack("Z-score", zz, -2, 2.5, 270, "normal span: " + zSpan.toFixed(3));
  };
}
```

## The idea

Preprocessing prepares each column so the learning algorithm sees useful geometry instead of arbitrary units.

**Imputation** fills missing entries before fitting. Replacing a blank numeric cell with the column mean or median keeps the row usable. Median is less sensitive to extreme values than the mean.

**Scaling** puts numeric columns on comparable ranges. Without it, a column measured in hundreds stretches gradient descent into narrow valleys and swamps Euclidean distance. Min-max scaling compresses the training range to $[0, 1]$, which looks tidy until a single outlier squashes every normal point into a sliver. At an outlier of 320 in the sketch above, the five normal points cover only 0.286 of the min-max interval. Standardisation (z-score) centres the column at zero with unit variance, so those same points still span 0.859 standard deviations.

**Encoding** converts categories into numbers. Assigning `east = 0`, `north = 1`, `south = 2` invents a fake order where south is twice north. One-hot encoding avoids that by giving each category its own binary indicator column, set to 1 when that category is present and 0 otherwise.

**Skew transforms** tame long-tailed counts such as clicks or page visits. Taking $\log(1 + x)$ pulls huge spikes inward while keeping zero mapped to zero.

**Data leakage** is the most common preprocessing bug. Every fitted statistic (median, mean, standard deviation, min, max, category list) must come from the training split only. Compute them on the combined dataset and information from the test set leaks into training, making evaluation look better than real deployment.

## The formulas

Three numeric transforms cover most tabular pipelines:

$$
z = \frac{x - \mu}{\sigma}, \qquad x_{\text{mm}} = \frac{x - x_{\min}}{x_{\max} - x_{\min}}, \qquad x_{\text{log}} = \ln(1 + x)
$$

Here $x$ is a raw feature value, $\mu$ is the training mean, $\sigma$ is the training standard deviation, $x_{\min}$ and $x_{\max}$ are the training minimum and maximum, and $\ln$ is the natural logarithm. Adding 1 inside $\ln(1 + x)$ prevents $\ln(0)$, which is undefined, when a count feature equals zero.

For test rows, plug the new value into the exact same formula using the training $\mu$, $\sigma$, $x_{\min}$, and $x_{\max}$. A test value above $x_{\max}$ legitimately produces $x_{\text{mm}} > 1$.

## The worked example

Consider an illustrative table with four training rows and one held-out test row:

| Split | `area_sqm` | `rooms` | `city` | `visits` |
|---|---|---|---|---|
| Train 1 | 60 | 2 | north | 0 |
| Train 2 | 80 | 3 | south | 2 |
| Train 3 | 100 | missing | north | 10 |
| Train 4 | 120 | 4 | east | 98 |
| Test 1 | 150 | 5 | south | 20 |

Every preprocessing parameter is fitted on the four training rows alone:

- **Median imputation for `rooms`.** The observed training values are $[2, 3, 4]$, so the median is $3.0$. Train 3 becomes $3.0$. The filled training column is $[2, 3, 3, 4]$, with mean $\mu = 3.0$ and population standard deviation $\sigma = 0.707$.
- **Standardisation for `area_sqm`.** The training values $[60, 80, 100, 120]$ have mean $\mu = 90.0$ and population standard deviation $\sigma = 22.361$. Subtracting 90 and dividing by 22.361 maps training rows to $[-1.342, -0.447, 0.447, 1.342]$. Applying the same $\mu$ and $\sigma$ to the test row gives $(150 - 90) / 22.361 = 2.683$.
- **Min-max scaling for `area_sqm`.** With $x_{\min} = 60$ and $x_{\max} = 120$, the training rows map to $[0.0, 0.333, 0.667, 1.0]$. The test value of 150 lies outside the training range, so it maps to $(150 - 60) / 60 = 1.5$.
- **One-hot encoding for `city`.** Using the sorted training vocabulary `["east", "north", "south"]`, `"north"` becomes `[0, 1, 0]`, `"south"` becomes `[0, 0, 1]`, and `"east"` becomes `[1, 0, 0]`.
- **Log transform for `visits`.** Applying $\ln(1 + x)$ turns $[0, 2, 10, 98]$ into $[0.0, 1.099, 2.398, 4.595]$. The raw gap between 10 and 98 was 88; after the transform it is 2.197, closer to the gap between 2 and 10 (1.299).

Notice what goes wrong if you leak the test row into the scaler. Including `150` raises the area mean from $90.0$ to $102.0$ and the standard deviation from $22.361$ to $31.241$, shifting every training feature before training even starts.

## Try it in Python

This script reproduces every value in the worked example, the outlier span from the sketch, and the leakage check.

```python
import numpy as np

train_area = np.array([60.0, 80.0, 100.0, 120.0])
test_area = np.array([150.0])

# Median imputation fitted on observed training rooms
train_rooms_obs = np.array([2.0, 3.0, 4.0])
rooms_median = float(np.median(train_rooms_obs))
train_rooms = np.array([2.0, 3.0, rooms_median, 4.0])
test_rooms = np.array([5.0])

# Standardisation (z-score) fitted on training data only
area_mean, area_std = train_area.mean(), train_area.std()
train_area_z = (train_area - area_mean) / area_std
test_area_z = (test_area - area_mean) / area_std

rooms_mean, rooms_std = train_rooms.mean(), train_rooms.std()
train_rooms_z = (train_rooms - rooms_mean) / rooms_std
test_rooms_z = (test_rooms - rooms_mean) / rooms_std

# Min-max scaling fitted on training data only
area_min, area_max = train_area.min(), train_area.max()
train_area_mm = (train_area - area_min) / (area_max - area_min)
test_area_mm = (test_area - area_min) / (area_max - area_min)

# One-hot encoding with fixed training vocabulary
vocab = ["east", "north", "south"]
train_city = ["north", "south", "north", "east"]
test_city = ["south"]

def one_hot(values, categories):
    return np.array([[1 if v == c else 0 for c in categories] for v in values])

# Log transform for skewed counts
train_visits = np.array([0.0, 2.0, 10.0, 98.0])
train_visits_log = np.log1p(train_visits)

print("rooms_median:", round(rooms_median, 3))
print("area_mean:", round(float(area_mean), 3), "area_std:", round(float(area_std), 3))
print("train_area_z:", np.round(train_area_z, 3).tolist())
print("test_area_z:", np.round(test_area_z, 3).tolist())
print("rooms_mean:", round(float(rooms_mean), 3), "rooms_std:", round(float(rooms_std), 3))
print("train_rooms_z:", np.round(train_rooms_z, 3).tolist())
print("test_rooms_z:", np.round(test_rooms_z, 3).tolist())
print("train_area_mm:", np.round(train_area_mm, 3).tolist())
print("test_area_mm:", np.round(test_area_mm, 3).tolist())
print("train_city_oh:", one_hot(train_city, vocab).tolist())
print("test_city_oh:", one_hot(test_city, vocab).tolist())
print("train_visits_log1p:", np.round(train_visits_log, 3).tolist())

# Outlier span comparison for [40, 60, 80, 100, 120, outlier]
for outlier in [120.0, 320.0]:
    arr = np.array([40.0, 60.0, 80.0, 100.0, 120.0, outlier])
    mm = (arr - arr.min()) / (arr.max() - arr.min())
    zz = (arr - arr.mean()) / arr.std()
    print(f"outlier={outlier}: mm_span={round(float(mm[4]-mm[0]), 3)}, z_span={round(float(zz[4]-zz[0]), 3)}")

# Leakage comparison: fitting on train + test shifts both parameters
all_area = np.concatenate([train_area, test_area])
print("leaked_area_mean:", round(float(all_area.mean()), 3), "leaked_area_std:", round(float(all_area.std()), 3))
```

## Where this shows up in LLMs

Transformers apply the same centring and scaling idea inside the network itself. Layer normalisation standardises each token vector to zero mean and unit variance before learned scale and shift parameters run, keeping activations steady across deep layers. Meanwhile, tokenisation and embedding lookups play the role of categorical encoding for text, turning discrete strings into dense vectors using a fixed vocabulary learned from training data alone. The same leakage rule also governs evaluation: benchmark decontamination and preprocessing statistics must never look at held-out test sets.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "Why should mean and standard deviation for standardisation be computed on the training set only?",
      "options": [
        "Standard deviation is undefined on test data",
        "Test rows always have a larger mean than training rows",
        "Using test rows leaks evaluation information into training",
        "One-hot encoding stops working otherwise"
      ],
      "answer": 2,
      "explain": "Fitting scaler statistics on combined data lets the test distribution shape the training features, inflating offline scores. Computing them on training rows alone keeps the test set genuinely unseen."
    },
    {
      "q": "In the worked example, what is the min-max scaled value of Test 1's area_sqm (150)?",
      "options": [
        "1.5",
        "1.0",
        "0.75",
        "2.683"
      ],
      "answer": 0,
      "explain": "Training min and max are 60 and 120, so (150 - 60) / (120 - 60) = 1.5. The value 2.683 is the z-score, not the min-max result, and clamping at 1.0 is a separate optional choice."
    },
    {
      "q": "Why is one-hot encoding preferred over mapping categories to 0, 1, and 2 for a linear model?",
      "options": [
        "It reduces the number of columns",
        "It guarantees zero missing values",
        "It automatically scales numeric features to [0, 1]",
        "It avoids imposing an artificial numerical order between categories"
      ],
      "answer": 3,
      "explain": "Integer labels force a linear model to treat category 2 as twice category 1. One-hot indicators give each category an independent weight with no implied ordering."
    },
    {
      "q": "What happens when a single extreme outlier is added to a feature scaled with min-max scaling?",
      "options": [
        "The outlier maps to zero",
        "All normal points get compressed into a narrow part of [0, 1]",
        "Missing values are imputed with the median",
        "The normal points expand beyond [0, 1]"
      ],
      "answer": 1,
      "explain": "Because min-max divides by (x_max - x_min), one huge value stretches the denominator and squashes typical values together. Z-score standardisation is still affected, but less severely."
    }
  ]
}
```
