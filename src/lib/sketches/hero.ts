/**
 * Hero sketch: words as vectors in a 2-D embedding plane. Press anywhere to
 * aim the query arrow; the three words whose direction is closest (highest
 * cosine similarity) light up. This is the core retrieval idea of embeddings
 * in one picture. Plain string so it can be passed to <P5Sketch>.
 */
export const HERO_SKETCH = `
// @title Words as directions
// @height 340
function sketch(p, size) {
  var W = [
    ["king", 0.92, 0.38], ["queen", 0.84, 0.52], ["man", 0.70, 0.22], ["woman", 0.62, 0.36],
    ["apple", -0.62, 0.72], ["pear", -0.74, 0.50], ["run", -0.25, -0.75], ["walk", -0.42, -0.62],
    ["paris", 0.10, 0.88], ["tokyo", -0.12, 0.98], ["jump", -0.05, -0.92]
  ];
  var q = { x: 0.8, y: 0.45 };
  var dragging = false;

  function scale() { return Math.min(p.width, p.height) * 0.42; }
  function px(x) { return p.width * 0.5 + x * scale(); }
  function py(y) { return p.height * 0.5 - y * scale(); }
  function cosine(a, b) {
    var d = a.x * b.x + a.y * b.y;
    return d / (Math.hypot(a.x, a.y) * Math.hypot(b.x, b.y) + 1e-9);
  }

  p.setup = function () { p.createCanvas(size.width(), size.height()); p.textFont("sans-serif"); };

  p.mousePressed = function () { dragging = true; setQ(); };
  p.mouseDragged = function () { if (dragging) setQ(); };
  p.mouseReleased = function () { dragging = false; };
  function setQ() {
    var x = (p.mouseX - p.width * 0.5) / scale();
    var y = (p.height * 0.5 - p.mouseY) / scale();
    var r = Math.hypot(x, y);
    if (r > 1.25) { x = x / r * 1.25; y = y / r * 1.25; }
    q = { x: x, y: y };
  }

  p.draw = function () {
    p.background(250, 250, 251);

    p.stroke(20, 24, 31, 28);
    p.strokeWeight(1);
    for (var g = -1; g <= 1; g += 0.5) {
      p.line(px(g), py(-1), px(g), py(1));
      p.line(px(-1), py(g), px(1), py(g));
    }

    var ranked = W.map(function (w, i) {
      return { i: i, name: w[0], v: { x: w[1], y: w[2] }, s: cosine(q, { x: w[1], y: w[2] }) };
    }).sort(function (a, b) { return b.s - a.s; });
    var top = {};
    for (var k = 0; k < 3; k++) top[ranked[k].i] = true;

    p.strokeWeight(1.5);
    for (var t = 0; t < 3; t++) {
      var r = ranked[t];
      p.stroke(255, 79, 31, 170);
      p.line(px(0), py(0), px(r.v.x), py(r.v.y));
    }

    W.forEach(function (w, i) {
      var hit = top[i];
      p.noStroke();
      p.fill(hit ? "#ff4f1f" : "#2446d8");
      p.circle(px(w[1]), py(w[2]), hit ? 11 : 7);
      p.fill(hit ? "#ff4f1f" : "#6e7681");
      p.textSize(12);
      p.textAlign(p.LEFT, p.CENTER);
      p.text(w[0], px(w[1]) + 9, py(w[2]));
    });

    p.stroke("#2446d8");
    p.strokeWeight(2.5);
    p.line(px(0), py(0), px(q.x), py(q.y));
    p.noStroke();
    p.fill("#2446d8");
    p.circle(px(q.x), py(q.y), 9);

    p.fill(20, 24, 31);
    p.textSize(12);
    p.textAlign(p.LEFT, p.TOP);
    p.text("closest by direction: " + ranked.slice(0, 3).map(function (r) { return r.name; }).join(", "), 14, 12);
    p.fill(110, 118, 129);
    p.text("press and drag to aim the query", 14, 30);
  };
}
`;
