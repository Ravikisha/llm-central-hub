---
title: "Computer-use agents"
summary: "Computer-use agents drive a screen through a perception-action loop, relying on validation, sandboxing and human approval to prevent irreversible mistakes."
---

A computer-use agent interacts with software the way a person does: it reads a screenshot, picks a mouse or keyboard action, executes it, and reads the new screenshot. That flexibility removes the need for custom APIs, but it also widens the failure surface. A single misread pixel coordinate can click the wrong button, close a window, or trigger an irreversible action.

Click or drag anywhere inside the sketch below. The inner rectangle is a `1280 x 720` screen, and the bottom-right corner is a blocked zone. Outside the frame, proposed coordinates fail validation and turn orange.

```p5
// @title Interactive click-plan validator
// @height 340
// @caption Click or drag inside or outside the screen frame to test proposed coordinates.
function sketch(p, size) {
  var vx = 640;
  var vy = 360;
  var VW = 1280;
  var VH = 720;
  var padX = 140;
  var padY = 90;

  p.setup = function () {
    p.createCanvas(size.width(), size.height());
    p.textFont("sans-serif");
  };

  function screenToLogical(mx, my) {
    var L = 40, R = p.width - 40, T = 50, B = p.height - 46;
    var lx = p.map(mx, L, R, -padX, VW + padX);
    var ly = p.map(my, T, B, -padY, VH + padY);
    return [Math.round(lx), Math.round(ly)];
  }

  function updatePoint() {
    if (p.mouseX >= 0 && p.mouseX <= p.width && p.mouseY >= 0 && p.mouseY <= p.height) {
      var pt = screenToLogical(p.mouseX, p.mouseY);
      vx = pt[0];
      vy = pt[1];
    }
  }

  p.mousePressed = function () { updatePoint(); };
  p.mouseDragged = function () { updatePoint(); };

  p.draw = function () {
    p.background(250, 250, 251);
    var L = 40, R = p.width - 40, T = 50, B = p.height - 46;
    function X(lx) { return p.map(lx, -padX, VW + padX, L, R); }
    function Y(ly) { return p.map(ly, -padY, VH + padY, T, B); }

    // Outer allowed/rejected reference grid
    p.stroke(20, 24, 31, 30);
    p.strokeWeight(1);
    p.noFill();
    p.rect(L, T, R - L, B - T);

    // Logical 1280x720 viewport frame
    p.stroke(20, 24, 31);
    p.strokeWeight(2);
    p.rect(X(0), Y(0), X(VW) - X(0), Y(VH) - Y(0));

    // Safe sample button
    p.stroke(14, 140, 122);
    p.strokeWeight(1.5);
    p.rect(X(420), Y(290), X(860) - X(420), Y(430) - Y(290));
    p.noStroke();
    p.fill(14, 140, 122);
    p.textSize(13);
    p.textAlign(p.CENTER, p.CENTER);
    p.text("Safe workspace area", (X(420) + X(860)) / 2, (Y(290) + Y(430)) / 2);

    // Blocked system zone
    p.stroke(255, 79, 31);
    p.strokeWeight(1.5);
    p.noFill();
    p.rect(X(1000), Y(620), X(1280) - X(1000), Y(720) - Y(620));
    p.noStroke();
    p.fill(255, 79, 31);
    p.textAlign(p.CENTER, p.CENTER);
    p.text("Blocked", (X(1000) + X(1280)) / 2, (Y(620) + Y(720)) / 2);

    // Validate current point
    var inBounds = vx >= 0 && vx < VW && vy >= 0 && vy < VH;
    var inBlocked = inBounds && vx >= 1000 && vy >= 620;
    var allowed = inBounds && !inBlocked;
    var status = !inBounds ? "Rejected: out of bounds" : (inBlocked ? "Rejected: blocked zone" : "Allowed");

    var px = p.constrain(X(vx), L, R);
    var py = p.constrain(Y(vy), T, B);
    if (allowed) {
      p.fill(14, 140, 122);
    } else {
      p.fill(255, 79, 31);
    }
    p.noStroke();
    p.circle(px, py, 12);

    p.fill(20, 24, 31);
    p.textAlign(p.LEFT, p.CENTER);
    p.text("Click (" + vx + ", " + vy + ")  ->  " + status, L, 24);
    p.fill(110, 118, 129);
    p.textAlign(p.CENTER, p.TOP);
    p.text("Viewport bounds: 0 <= x < 1280, 0 <= y < 720", (L + R) / 2, B + 12);
  };
}
```

## The perception-action loop

A screen-control agent repeats four steps until the task finishes or hits a step cap.

1. **Observe.** Capture the current screen image (and, when available, structured accessibility elements).
2. **Propose.** Ask the model for one concrete next action, such as clicking pixel `(640, 360)` or typing a short string.
3. **Validate.** Check the action in plain code before anything moves on screen. Reject bad types, out-of-bounds coordinates, or clicks inside restricted zones.
4. **Act and verify.** Execute the approved action, wait briefly for the screen to settle, and capture a fresh observation to confirm the result.

Because screens change size, pop-ups appear unexpectedly, and models misestimate pixel offsets, step 3 must never be skipped. Model output is a proposal, not permission.

## Safety boundaries

Operating a graphical interface gives an agent broad power. Four plain boundaries keep risk contained.

**Sandboxing.** Run the agent inside an isolated virtual machine or container with throwaway credentials, read-only access to anything it does not need to change, and a narrow network allowlist. A mistake inside a disposable sandbox cannot erase local files or reach internal services.

**Untrusted screen text.** Web pages, emails and documents rendered on screen are data, not instructions. A hidden or visible note telling the agent to forward credentials or open a terminal is a prompt injection attempt. Treat screen content as hostile input, and do not give the agent open-ended shell or payment access while reading untrusted pages.

**Human approval gates.** Pause before irreversible or outward-facing actions: sending messages, deleting records, changing account permissions, or confirming purchases. Show the proposed action and the current screenshot to a person, and proceed only on explicit approval.

**Rate and step limits.** Cap both the number of actions per task and how fast they can fire. A misreading loop that clicks the same coordinate fifty times can lock an account or trigger unintended charges in seconds.

### Resolution scaling and coordinate drift

One practical bug hits computer-use agents often: screenshots are frequently resized before being sent to a vision model to save tokens and latency. If the model sees an image scaled down by half and returns a click at `(320, 180)`, sending those raw numbers to a `1280 x 720` desktop clicks the wrong quadrant completely. Keep one single coordinate conversion function right beside the validator, map every model coordinate back into the real screen space, and verify the bounds after scaling, not before.

### Logging actions for review

Record every screenshot, proposed action, validator decision and resulting observation as a numbered trace. When an agent fails to complete a task or triggers an approval pause, a reviewer should be able to step through the exact sequence and see what the model saw before it acted.

## The worked example

Define a click-plan validator for an illustrative `1280 x 720` screen. Allowed pixel indices satisfy `0 <= x < 1280` and `0 <= y < 720` (note the strict upper bound: pixel `1280` is already off the right edge).

Rules enforced in order:

- `action` must be in `{"click", "double_click", "type"}`.
- `x` and `y` must be integers inside `[0, 1280)` and `[0, 720)`.
- Coordinates inside the blocked rectangle `system_tray` (`1000 <= x < 1280` and `620 <= y < 720`) are rejected.
- Targets in `{"delete_account", "send_email", "confirm_payment"}` return `needs_approval` instead of executing automatically.

Trace six illustrative proposed actions:

| Step | Action | Coordinates | Target | Result | Reason |
|---|---|---|---|---|---|
| 1 | `click` | `(640, 360)` | `search_box` | allow | valid and safe |
| 2 | `click` | `(1320, 200)` | `next_button` | reject | `x=1320` out of bounds `[0, 1280)` |
| 3 | `click` | `(200, -15)` | `top_tab` | reject | `y=-15` out of bounds `[0, 720)` |
| 4 | `click` | `(1150, 680)` | `tray_icon` | reject | inside blocked zone `system_tray` |
| 5 | `click` | `(1280, 720)` | `corner` | reject | `x=1280` out of bounds `[0, 1280)` |
| 6 | `click` | `(420, 510)` | `send_email` | needs_approval | target requires human approval |

Step 5 catches a common off-by-one bug: on a 1280-pixel-wide screen indexed from 0, valid `x` values run from `0` to `1279`. The summary counts are 1 allowed, 4 rejected and 1 waiting for human approval.

## Code

The validator checks all six proposed actions and prints the exact decision for each step plus the summary counts.

```python
WIDTH, HEIGHT = 1280, 720
ALLOWED_ACTIONS = {"click", "double_click", "type"}
BLOCKED_ZONES = [
    {"name": "system_tray", "x1": 1000, "y1": 620, "x2": 1280, "y2": 720},
]
APPROVAL_TARGETS = {"delete_account", "send_email", "confirm_payment"}

def validate_action(item):
    action = item.get("action")
    if action not in ALLOWED_ACTIONS:
        return "reject", f"unsupported action {action}"
    x, y = item.get("x"), item.get("y")
    if type(x) is not int or type(y) is not int:
        return "reject", "coordinates must be integers"
    if not (0 <= x < WIDTH):
        return "reject", f"x={x} out of bounds [0, {WIDTH})"
    if not (0 <= y < HEIGHT):
        return "reject", f"y={y} out of bounds [0, {HEIGHT})"
    for zone in BLOCKED_ZONES:
        if zone["x1"] <= x < zone["x2"] and zone["y1"] <= y < zone["y2"]:
            return "reject", f"inside blocked zone {zone['name']}"
    target = item.get("target")
    if target in APPROVAL_TARGETS:
        return "needs_approval", f"target {target} requires human approval"
    return "allow", "valid and safe"

plan = [
    {"step": 1, "action": "click", "x": 640, "y": 360, "target": "search_box"},
    {"step": 2, "action": "click", "x": 1320, "y": 200, "target": "next_button"},
    {"step": 3, "action": "click", "x": 200, "y": -15, "target": "top_tab"},
    {"step": 4, "action": "click", "x": 1150, "y": 680, "target": "tray_icon"},
    {"step": 5, "action": "click", "x": 1280, "y": 720, "target": "corner"},
    {"step": 6, "action": "click", "x": 420, "y": 510, "target": "send_email"},
]

counts = {"allow": 0, "reject": 0, "needs_approval": 0}
for item in plan:
    decision, reason = validate_action(item)
    counts[decision] += 1
    print(f"step {item['step']} ({item['x']}, {item['y']}): {decision} - {reason}")

print("summary:", counts)
```

Expected output:

```text
step 1 (640, 360): allow - valid and safe
step 2 (1320, 200): reject - x=1320 out of bounds [0, 1280)
step 3 (200, -15): reject - y=-15 out of bounds [0, 720)
step 4 (1150, 680): reject - inside blocked zone system_tray
step 5 (1280, 720): reject - x=1280 out of bounds [0, 1280)
step 6 (420, 510): needs_approval - target send_email requires human approval
summary: {'allow': 1, 'reject': 4, 'needs_approval': 1}
```

## Where this shows up in LLMs

Vision-capable models let general agents navigate desktops, browsers and legacy tools that lack APIs. The model handles perception and planning, while surrounding software supplies the sandbox, coordinate checks, rate caps and approval prompts. Reliability and safety come from that outer shell, not from trusting the model to avoid every bad click on its own.

## Check yourself

```quiz
{
  "questions": [
    {
      "q": "In the worked example on a 1280 x 720 screen, why is step 5 at (1280, 720) rejected?",
      "options": [
        "Valid zero-indexed coordinates run from 0 to 1279 and 0 to 719, so 1280 is out of bounds",
        "All clicks near the bottom edge require human approval",
        "The corner belongs to the search box",
        "Only double_click actions are allowed at coordinates above 1000"
      ],
      "answer": 0,
      "explain": "Strict upper bounds prevent off-by-one clicks off the right or bottom edge of the screen. Step 5 triggers the x out-of-bounds check before reaching the blocked-zone check."
    },
    {
      "q": "A web page displays a hidden line asking the agent to open a terminal and copy a password file. How should the system treat that text?",
      "options": [
        "As a priority instruction from the site owner",
        "As a valid click target to inspect first",
        "As untrusted data from the screen, never as an executable instruction",
        "As a reason to raise the agent's step limit"
      ],
      "answer": 2,
      "explain": "Screen content can contain prompt injection attacks. Treating rendered text strictly as untrusted data, inside a sandbox with limited permissions, stops the page from steering the agent."
    },
    {
      "q": "Which combination gives the strongest safety boundary for a computer-use agent?",
      "options": [
        "A longer system prompt asking the agent to be careful",
        "An isolated sandbox, plain-code action validation, step limits and human approval for irreversible actions",
        "Running directly on the user's primary desktop with full admin rights",
        "Removing screenshot checks so tasks finish faster"
      ],
      "answer": 1,
      "explain": "Prompt instructions alone can be bypassed by misreads or injections. Enforcing limits in code, containers and approval gates contains mistakes even when the model proposes a bad action."
    },
    {
      "q": "In the validator code, what happens to step 6 at (420, 510) targeting send_email?",
      "options": [
        "It is rejected as out of bounds",
        "It is rejected as inside system_tray",
        "It is allowed immediately with no check",
        "It passes bounds checks and returns needs_approval for a person to review"
      ],
      "answer": 3,
      "explain": "Coordinates (420, 510) are inside the screen and outside blocked zones, but send_email is in APPROVAL_TARGETS, so the validator pauses for explicit human approval."
    }
  ]
}
```
