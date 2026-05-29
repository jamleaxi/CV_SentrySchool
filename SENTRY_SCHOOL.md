# Sentry-School Pipeline — Full Explanation

This document walks you through every part of `sentry_school_ui_pipeline.py`,
explains what was built from the design, what was left out and why,
and teaches you the "how" behind each piece of code.

> **Note:** The original headless pipeline is `sentry_school_pipeline.py`.
> `sentry_school_ui_pipeline.py` is the GUI-enhanced version that adds a
> split-pane display, an on-screen event log strip, vehicle counters, and a
> demo mode for quick alert testing.

---

## Table of Contents

1. [What the system does (big picture)](#1-what-the-system-does)
2. [What was implemented vs. not implemented](#2-implemented-vs-not-implemented)
3. [How to run it](#3-how-to-run-it)
4. [Code walkthrough — section by section](#4-code-walkthrough)
   - [4.1 Imports and class constants](#41-imports-and-class-constants)
   - [4.2 Alert severity (the three-tier system)](#42-alert-severity)
   - [4.3 Data structures](#43-data-structures)
   - [4.4 SessionManager](#44-sessionmanager)
   - [4.5 AlertManager and Taglish SMS](#45-alertmanager-and-taglish-sms)
   - [4.6 GUI layout and drawing functions](#46-gui-layout-and-drawing-functions)
   - [4.7 Utility helpers](#47-utility-helpers)
   - [4.8 SentryVlmEngine (Q&A)](#48-sentryvlmengine-qa)
   - [4.9 Zone definitions](#49-zone-definitions)
   - [4.10 The main pipeline loop](#410-the-main-pipeline-loop)
5. [Output files explained](#5-output-files-explained)
6. [End-to-end scenario walkthrough](#6-end-to-end-scenario-walkthrough)
7. [How this maps to the objectives](#7-how-this-maps-to-the-objectives)
8. [Key concepts explained for learning](#8-key-concepts-explained-for-learning)

---

## 1. What the system does

The pipeline is a **simulated** version of the Sentry-School design. It reads
one camera feed (your webcam or a video file), runs YOLOv8 object detection and
ByteTrack multi-object tracking on every frame, and then applies the
Sentry-School logic on top:

```
Camera frame
    │
    ▼
YOLOv8 detection + ByteTrack tracking
    │  (persons, bags, vehicles identified with stable track IDs)
    ▼
Line-crossing events
    │  (person / bag / vehicle crosses the entry or exit line)
    ▼
Session management
    │  (PersonSession created on entry, closed on exit, bag fingerprinted)
    ▼
Zone tracking
    │  (which named zone is each person currently in?)
    ▼
Rule engine (AlertManager)
    │  (loitering? missing bag? vehicle mismatch? after-hours?)
    ▼
Dashboard HUD  +  JSON state file  +  Q&A engine
```

---

## 2. Implemented vs. Not Implemented

### What IS implemented (software simulation)

| Feature | How it works in code |
|---|---|
| Person entry/exit sessions | `PersonSession` + `SessionManager.open/close_person_session()` |
| Bag fingerprinting | `find_person_bag()` — checks if a bag overlaps the person's bounding box at the moment of crossing |
| Missing bag alert | On exit: if `session.entry_bag != None` and `session.exit_bag == None` → LOW alert |
| Named zone tracking | `ZoneDefinition` + `zone_at()` — divides the frame into named rectangles |
| Loitering in restricted zones | Per-session dwell timer; fires HIGH alert when threshold exceeded |
| Vehicle entry/exit occupancy | Count of persons whose center falls inside the vehicle bbox at crossing |
| Vehicle occupancy mismatch | Entry occupancy > exit occupancy → MEDIUM alert |
| Alert severity tiers | `AlertSeverity.HIGH / MEDIUM / LOW` enum with color coding |
| Taglish SMS messages | Each alert type has a `taglish_sms` field formatted for Philippine guards |
| Guard dashboard HUD | Split-pane GUI: camera on left, stats+alerts panel on right, event log strip below |
| After-hours detection | If `gate_close_hour` passed and someone is still inside → HIGH alert |
| DPA data lifecycle | `mark_confidential_expired()` — sessions flagged after 1 hour |
| Anonymized IDs | Persons shown as `Person_001`, `Person_002`; vehicles as `Vehicle_001` |
| Daily counters | `DailyCounter` resets at midnight; shows entries/exits/still inside |
| Interactive Q&A | `SentryVlmEngine.answer()` reads the state snapshot to answer questions |
| JSON logging | `sentry_events.jsonl`, `sentry_alerts.jsonl`, `sentry_state.json` |

### What is NOT implemented (requires real hardware or heavy ML)

| Feature | Why it was left out |
|---|---|
| Thermal camera for vehicle occupancy | Needs actual thermal sensor hardware; can't simulate with a regular webcam |
| Real SMS dispatch | Needs a 4G USB dongle + Semaphore.co / Smart API account. The Taglish message text IS generated — only the actual send is skipped |
| CO2 trunk sensor | Physical sensor hardware |
| Cross-camera re-identification | Needs at least 2 cameras and a re-ID model (e.g. StrongSORT). Out of scope for a single-camera simulation |
| Real face recognition / face hashing | Would require a face recognition library (DeepFace, InsightFace) and raises strong DPA concerns without consent signage |
| License plate hashing | Needs a separate license plate OCR model (e.g. EasyOCR + plate detector) |

---

## 3. How to run it

### Prerequisites

```bash
pip install ultralytics opencv-python
```

The first run will automatically download `yolov8n.pt` (~6 MB).

### Basic (webcam, no window)

```bash
python sentry_school_ui_pipeline.py
```

### With live GUI window

```bash
python sentry_school_ui_pipeline.py --show
```

### With a video file

```bash
python sentry_school_ui_pipeline.py --source path/to/video.mp4 --show
```

### With interactive Q&A (type questions in the terminal while it runs)

```bash
python sentry_school_ui_pipeline.py --show --vlm-interactive
```

Example questions to type:
- `Any active alerts?`
- `Is there loitering?`
- `How many people still inside?`
- `Any missing bag?`
- `Show SMS message`

### Demo mode — trigger alerts immediately for testing

Use `--demo` to lower all zone loitering thresholds to **10 seconds** and the
alert cooldown to **5 seconds**. This lets you demonstrate loitering alerts
simply by standing in a restricted zone for a few seconds:

```bash
python sentry_school_ui_pipeline.py --show --demo
```

### Adjust the entry line position

The yellow line is placed at 55 % of the frame height by default.
Move it up or down with `--line-y`:

```bash
python sentry_school_ui_pipeline.py --show --line-y 0.4
```

### Windows camera backend

If the webcam does not open, force DirectShow:

```bash
python sentry_school_ui_pipeline.py --show --camera-backend dshow
```

### All CLI flags

| Flag | Default | Description |
|---|---|---|
| `--source` | `0` | Webcam index or path to video file |
| `--camera-backend` | `auto` | `auto`, `dshow`, `msmf`, or `any` |
| `--model` | `yolov8n.pt` | YOLOv8 weights file |
| `--conf` | `0.25` | Detection confidence threshold |
| `--iou` | `0.45` | NMS IOU threshold |
| `--line-y` | `0.55` | Entry/exit line as a fraction of frame height |
| `--direction-in` | `top_to_bottom` | Which crossing direction counts as "entering" |
| `--save-dir` | `artifacts` | Output folder for JSON and snapshots |
| `--show` | off | Open the live GUI window |
| `--window-scale` | `1.5` | Scale factor for the display window |
| `--demo` | off | Lower thresholds for quick alert demos |
| `--gate-close-hour` | `18` | Hour (24h) the gate is considered closed |
| `--gate-close-minute` | `0` | Minute the gate is considered closed |
| `--action-cooldown` | `60` | Seconds between repeat alerts of the same type |
| `--vlm-interactive` | off | Enable terminal Q&A while the pipeline runs |
| `--qa-log` | `artifacts/sentry_qa.jsonl` | Q&A log file path |
| `--max-frames` | `0` | Stop after N frames (0 = run until `q`) |
| `--snapshot-interval` | `1.0` | Seconds between saved frame snapshots |

---

## 4. Code Walkthrough

### 4.1 Imports and class constants

```python
PERSON_CLASS = "person"
VEHICLE_CLASSES = {"car", "bus", "truck", "motorcycle"}
BAG_CLASSES = {"backpack", "handbag", "suitcase"}
```

These are the **COCO class names** that YOLOv8 uses. YOLOv8 was trained on the
COCO dataset which has 80 classes. We only care about three groups. A `set`
is used for `VEHICLE_CLASSES` and `BAG_CLASSES` so membership tests (`if x in
BAG_CLASSES`) run in O(1) time instead of O(n).

---

### 4.2 Alert Severity

```python
class AlertSeverity(Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
```

A Python `Enum` gives us named constants that are type-safe. We can't
accidentally write `"HIHG"` as a typo. The `SEVERITY_COLOR_BGR` dict maps each
level to an OpenCV BGR color (note: OpenCV uses Blue-Green-Red, not RGB):

- `HIGH`   → Red `(0, 0, 200)`
- `MEDIUM` → Orange `(0, 140, 255)`
- `LOW`    → Yellow `(0, 215, 255)`

---

### 4.3 Data structures

There are five main `@dataclass` types. Python's `@dataclass` decorator
auto-generates `__init__`, `__repr__`, etc., so we don't have to write
boilerplate constructors.

#### `ZoneDefinition`
Describes a named rectangular region of the frame.
```python
@dataclass
class ZoneDefinition:
    name: str
    ratio_box: Tuple[float, float, float, float]  # (x1, y1, x2, y2) as 0–1 ratios
    restricted: bool = False
    loiter_threshold_sec: int = 300
    color_bgr: Tuple[int, int, int] = (0, 200, 100)
```
The `ratio_box` stores coordinates as **fractions of the frame size** (0.0 to
1.0). This means the zones scale correctly regardless of camera resolution.
To convert to actual pixels: `pixel_x = int(frame_width * ratio_x)`.

#### `PersonSession`
One person's entire campus visit, stored without any real identity:
```python
@dataclass
class PersonSession:
    anon_id: str                # "Person_001" — the only identifier stored
    track_id: int               # YOLO internal ID, not shown to users
    entry_time: float           # Unix timestamp
    entry_bag: Optional[str]    # "backpack", "handbag", "suitcase", or None
    zone_visits: List[ZoneVisit]
    current_zone: Optional[str]
    current_zone_entry: Optional[float]
    loitering_alerted: Dict[str, bool]  # zone_name → already_alerted?
    exited: bool
    exit_time: Optional[float]
    exit_bag: Optional[str]
    confidential: bool          # True after 1-hour DPA purge window
```

The `loitering_alerted` dictionary prevents the same loitering alert from
firing every frame once the threshold is crossed. It is keyed by zone name and
reset when the person leaves that zone.

#### `VehicleSession`
Records a vehicle's entry occupancy so it can be compared on exit:
```python
@dataclass
class VehicleSession:
    anon_id: str           # "Vehicle_001"
    track_id: int
    entry_time: float
    entry_occupancy: int   # how many persons were inside the vehicle bbox on entry
    exit_occupancy: Optional[int]
    mismatch_alerted: bool
```

#### `AlertRecord`
A single alert with its message, Taglish SMS text, and acknowledgement status:
```python
@dataclass
class AlertRecord:
    severity: AlertSeverity
    alert_type: str         # "loitering", "missing_bag", "vehicle_occupancy_mismatch"
    message: str            # English description for the dashboard
    taglish_sms: str        # Short Filipino-English message for the guard
    timestamp: float
    details: Dict
    acknowledged: bool = False
```

The `taglish_sms` field is what would actually be sent via SMS in a real
deployment. For example:
```
"ALERT: Faculty Office – Person_003, 8m 12s. Walang appointment. Paki-check po."
```

#### `CounterState`
Holds cumulative crossing counts for the entire session. All fields start at zero
and increment each time an object crosses the entry/exit line:

```python
@dataclass
class CounterState:
    people_in:    int = 0
    people_out:   int = 0
    bags_in:      int = 0
    bags_out:     int = 0
    vehicles_in:  int = 0   # added in GUI version
    vehicles_out: int = 0   # added in GUI version
```

These are **cumulative** — they never decrease. The live in-frame counts
(`current_people`, `current_bags`) are separate variables computed fresh each
frame from the YOLO detections, not from `CounterState`.

#### `DailyCounter`
Tracks entries/exits for the current day and resets at midnight:
```python
@dataclass
class DailyCounter:
    entries: int = 0
    exits: int = 0
    date: str = ""

    def tick(self) -> None:
        today = datetime.now().strftime("%Y-%m-%d")
        if self.date != today:      # midnight reset
            self.entries = 0
            self.exits = 0
            self.date = today
```

---

### 4.4 SessionManager

The `SessionManager` is the central brain of the person lifecycle. It owns the
`active_sessions` dictionary, which maps a YOLO `track_id` to a `PersonSession`.

#### `open_person_session(track_id, bag_class)`
Called when a person crosses the entry line. Assigns an anonymized ID and
records what bag they brought in:
```python
session = PersonSession(
    anon_id=self._next_person_id(),   # "Person_001", "Person_002", ...
    track_id=track_id,
    entry_time=time.time(),
    entry_bag=bag_class,              # None if no bag detected
)
self.active_sessions[track_id] = session
```

#### `close_person_session(track_id, exit_bag)`
Called when the same person crosses the exit line. Removes them from
`active_sessions`, sets `exited=True`, and records the exit bag. The caller
then compares `entry_bag` vs `exit_bag` to decide if a missing-bag alert fires.

#### `update_zone(track_id, new_zone, now)`
Called every frame for each tracked person. Only does work when the zone
actually **changes**:
```python
if session.current_zone == new_zone:
    return  # still in the same zone, dwell time keeps accumulating
# Zone changed — close the old visit, open the new one
```
The dwell time is simply `now - session.current_zone_entry`. Because we only
update `current_zone_entry` when the zone changes, it acts as a "stopwatch
start time" for the current zone.

#### `mark_confidential_expired()`
Implements the DPA data lifecycle. Any closed
session whose `exit_time` is more than 3600 seconds ago gets its `confidential`
flag set to `True`. In a real system, this would trigger encryption or deletion.

---

### 4.5 AlertManager and Taglish SMS

The `AlertManager` handles three things:
1. **Cooldown** — prevents the same alert from firing every frame
2. **Storage** — keeps the 30 most recent alerts in memory and writes all to a JSONL file
3. **Convenience methods** — `fire_loitering()`, `fire_vehicle_mismatch()`, `fire_missing_bag()`

The cooldown system uses a simple dictionary:
```python
def _cooldown_ok(self, key: str) -> bool:
    now = time.time()
    if now - self._last_fired.get(key, 0.0) < self.cooldown_sec:
        return False    # too soon, skip
    self._last_fired[key] = now
    return True
```
The key is unique per person/zone combination, e.g., `"loiter_Person_003_Faculty Office"`,
so different people or different zones get independent cooldowns.

#### Taglish SMS format
The system design shows these exact message formats. The code generates
them programmatically:

```python
# Loitering
f"ALERT: {zone} – {session.anon_id}, {dur_str}. Walang appointment. Paki-check po."

# Vehicle mismatch
f"ALERT: {vsession.anon_id} – {vsession.entry_occupancy} persons pumasok ({entry_t}), "
f"{exit_occupancy} lumabas. May {diff} tao pa nasa loob. Imbestigahan po."

# Missing bag
f"ALERT: {session.anon_id} – pumasok na may {session.entry_bag}, "
f"lumabas na walang bag. Huling nakita sa {last_seen}. Check lost and found po."
```

---

### 4.6 GUI layout and drawing functions

The GUI version replaces the single-frame overlay of the original with a
**three-region composite display** built fresh every frame:

```
┌──────────────────────────────┬─────────────────────┐
│                              │  SENTRY-SCHOOL       │
│   Camera feed (annotated)    │  2026-05-29 14:32:01 │
│                              │  GATE OPEN  Live:2p 0b│
│   • Zone boxes               ├─────────────────────┤
│   • Entry / exit line        │  COUNTERS           │
│   • Detection bboxes         │  Entries  │  Exits  │
│   • Person_001 ID labels     │    3      │    1    │
│                              │  People In│People Out│
│                              │    3      │    1    │
│                              │  Bags In  │ Bags Out │
│                              │    2      │    2    │
│                              │  Cars In  │ Cars Out │
│                              │    0      │    0    │
│                              │  Inside Now: 2       │
│                              ├─────────────────────┤
│                              │  ACTIVE ALERTS (1)  │
│                              │ ▌HIGH  Loitering    │
│                              │   Person_002, 8m…   │
│                              │   ALERT: Faculty… ← SMS│
│                              │   14:30:05          │
└──────────────────────────────┴─────────────────────┘
│ [14:32:01] [ENTRY] Person_003 entered with backpack  │
│ [14:32:09] [EXIT]  Person_001 exited (no bag)        │
│ [14:32:09] [ALERT-LOW] Missing bag – Person_001…     │
│ [14:32:09] [SMS]  ALERT: Person_001 – pumasok na…   │
└──────────────────────────────────────────────────────┘
```

#### Camera feed (left pane)

Three drawing helpers annotate the raw camera frame before compositing:

**`draw_zones(frame, zones)`** — Iterates over all `ZoneDefinition` objects,
converts ratio coordinates to pixel coordinates, and draws labeled rectangles.
Restricted zones (`[R]`) get a thicker border and a different color.

**`draw_entry_line(frame, line_y)`** — Draws the yellow horizontal line that
acts as the virtual gate sensor. Anything crossing this line top-to-bottom (or
bottom-to-top, depending on `--direction-in`) triggers an entry or exit event.

**`draw_detections(frame, detections, active_sessions)`** — Draws bounding boxes
for all detected objects. For persons, it looks up their `PersonSession` in
`active_sessions` and shows `Person_001` instead of `person`. This is the
anonymization in action — no face images, just an ID number.

#### Right info panel — `_build_right_panel()`

Builds a standalone dark `(height × 340)` NumPy image containing:

1. **Header bar** — `SENTRY-SCHOOL` title, live timestamp (`HH:MM:SS`).
2. **Gate/live badge row** — a coloured pill showing `GATE OPEN` (green) or
   `GATE CLOSED` (red), and a live count badge showing how many people and bags
   YOLO can see in the current frame (updates every frame).
3. **Counters section** — labelled pairs, one per row:

   | Left column | Right column |
   |---|---|
   | Entries | Exits |
   | People In | People Out |
   | Bags In | Bags Out |
   | Cars In | Cars Out |
   | Inside Now (full-width, large) | |

   Each pair is drawn by `_stat_pair()`, a small helper that places a dim label
   line above a larger coloured value line, 36 px row height so nothing overlaps.
   Thin horizontal rules (`cv2.line`) separate the rows.

4. **Active Alerts section** — stacked alert cards, ordered HIGH → MEDIUM → LOW.
   Each card shows:
   - A coloured left stripe (5 px wide) matching the severity colour
   - `SEVERITY  Alert Type` in the severity colour
   - The English message (truncated to fit panel width)
   - The **Taglish SMS text** (green) — the exact message that would be sent to
     the guard's phone
   - Timestamp (`HH:MM:SS`)

   If more alerts exist than will fit, a `+N more` indicator appears at the bottom.

5. **Footer** — `[R]=Restricted   Q=quit` legend.

#### Log strip — `_build_log_strip()`

A 120 px dark strip that spans the full window width (camera + panel).
It reads from `log_buf`, a `collections.deque(maxlen=60)` maintained in
`run_pipeline`. Every event — entries, exits, alerts, SMS texts, VLM answers —
is appended to the deque by the `_log(msg, kind)` helper, which also prints
to the terminal simultaneously. Log lines are colour-coded by kind:

| Kind | Colour |
|---|---|
| `entry` | Green |
| `exit` | Blue |
| `vehicle` | Purple |
| `alert` | Orange-red |
| `sms` | Soft green |
| `vlm` | Yellow |
| `info` | Grey |

#### Compositing — `build_display_frame()`

```
camera_frame   ──hstack──►  top row
    + sep (3px)
    + right_panel

top row   ──vstack──►  final frame
    + sep (2px)
    + log_strip
```

Uses `np.hstack` for the side-by-side layout and `np.vstack` to attach the
log strip below. The window is resized at startup to fit
`(camera_w + 343) × (camera_h + 122)` scaled by `--window-scale`.

---

### 4.7 Utility helpers

#### `find_person_bag(person_det, all_detections)`
This is the **bag fingerprinting** function. When a person crosses the entry
line, we want to know if they're carrying a bag and what type it is.

```python
# Strategy 1: Is the bag center inside the person's bounding box?
px1, py1, px2, py2 = person_det["bbox"]
for det in all_detections:
    if det["class"] not in BAG_CLASSES:
        continue
    cx, cy = det["center"]
    if px1 <= cx <= px2 and py1 <= cy <= py2:
        return det["class"]   # found it!

# Strategy 2: Nearest bag within 120 pixels
```

Strategy 1 works when the person is wearing a backpack (the backpack bbox
often overlaps with the person bbox). Strategy 2 is a fallback for when bags
are carried at arm's length.

#### `zone_at(center, zones, frame_shape)`
Converts ratio coordinates to pixel coordinates and checks which zone the
given (x, y) center point falls into. Returns the first matching `ZoneDefinition`
or `None`.

#### `crossing_direction(prev, curr, direction_in)`
Determines if a tracked object moved "in" or "out" based on which side of the
line it was on the previous frame vs. the current frame. The `direction_in`
parameter allows you to flip the logic for cameras mounted differently:
- `top_to_bottom`: going from top of frame to bottom = "entering"
- `bottom_to_top`: reverse (for a camera at the exit side)

---

### 4.8 SentryVlmEngine (Q&A)

The `SentryVlmEngine` is a **rules-based Q&A engine** — not a real AI language
model. It reads the `state_payload` dictionary (which is updated every frame)
and answers questions by pattern-matching on keywords.

```python
def answer(self, question: str, state: Dict) -> str:
    q = question.lower().strip()
    
    if any(w in q for w in ("still inside", "how many people")):
        n = len(sessions)
        return f"{n} person(s) currently inside campus."
    
    if any(w in q for w in ("loiter", "restricted")):
        loiter = [a for a in alerts if a.get("type") == "loitering"]
        ...
```

The `any(w in q for w in (...))` pattern checks if any of several keyword
variations appear in the question. This handles different phrasings of the
same question.

In the original `school_cctv_pipeline.py`, this was `MockVlmEngine`. The
`SentryVlmEngine` adds:
- Awareness of `active_sessions` (not just counts)
- Awareness of the `active_alerts` list with severity filtering
- Taglish/bilingual responses
- Daily summary queries
- SMS message preview queries

To upgrade to a real language model (like LLaVA), you would replace `answer()`
with a call that sends `json.dumps(state)` and the question as a prompt to the
model. The state JSON already has all the structured data the model needs.

---

### 4.9 Zone definitions

```python
DEFAULT_ZONES: List[ZoneDefinition] = [
    ZoneDefinition(
        name="Hallway",
        ratio_box=(0.0, 0.57, 1.0, 0.80),   # full width, middle strip of frame
        restricted=False,
        loiter_threshold_sec=300,
        color_bgr=(0, 200, 80),              # green
    ),
    ZoneDefinition(
        name="Faculty Office",
        ratio_box=(0.0, 0.25, 0.40, 0.57),  # left side, upper area
        restricted=True,
        loiter_threshold_sec=480,            # 8-minute threshold
        color_bgr=(60, 60, 220),             # red-ish
    ),
    ...
]
```

These four zones map to the camera layout:
- **Hallway** (Cam 2): main movement corridor, not restricted
- **Faculty Office** (Cam 3): restricted, 8-minute loitering threshold
- **Principal's Office** (Cam 4): restricted, 5-minute threshold
- **Storage Room** (Cam 2 lateral): restricted, 60-second threshold (strictest)

**To customize zones for your own camera**, adjust the `ratio_box` values. For
example, if your Faculty Office area occupies the left 40% of the frame and the
top 30% to 55% of height, use `(0.0, 0.30, 0.40, 0.55)`.

---

### 4.10 The main pipeline loop

The `run_pipeline()` function is the heart of the script. Every iteration of
the `while True:` loop processes exactly one video frame. Here is the order
of operations:

```
1. cap.read()              ← grab next frame from camera / video file
2. model.track()           ← YOLO detection + ByteTrack tracking
3. Parse detections        ← extract class, bbox, center, track_id, conf
4. For each detection:
   a. Update TrackState (which side of the line?)
   b. Check line crossing → entry/exit events → open/close sessions
      - person in  → counters.people_in++, daily.entries++, open session
      - person out → counters.people_out++, daily.exits++, close session,
                     check missing bag
      - bag in/out → counters.bags_in/out++
      - vehicle in → counters.vehicles_in++, open vehicle session
      - vehicle out→ counters.vehicles_out++, check occupancy mismatch
   c. Zone tracking → update_zone()
   d. Loitering check → fire_loitering() if threshold exceeded
   e. Vehicle occupancy → count persons inside vehicle bbox
5. After-hours check       ← gate closed and someone still inside?
6. Stale track cleanup     ← remove tracks not seen for 3+ seconds
7. DPA lifecycle           ← mark_confidential_expired()
8. Write sentry_state.json
9. Save frame snapshot (periodic)
10. Answer Q&A question if one was typed
11. Compose and show GUI frame:
    draw_zones → draw_entry_line → draw_detections → build_display_frame
    (camera left, panel right, log strip below)
```

#### Demo mode

When `--demo` is passed, `run_pipeline` replaces `DEFAULT_ZONES` with
copies that have `loiter_threshold_sec=10`, and sets the `AlertManager`
cooldown to `5` seconds. This means you will see a loitering alert fire just
by standing in any restricted zone for 10 seconds, which is practical for
classroom or presentation demos without needing to wait 5–8 minutes.

#### The `_log()` helper

All event messages in the loop are sent through `_log(msg, kind)` instead of
`print()`. This function:
1. Prepends a `[HH:MM:SS]` timestamp.
2. Prints the line to the terminal (so the original terminal output still works).
3. Appends `(line, color)` to `log_buf`, the rolling `deque(maxlen=60)` that
   feeds the on-screen log strip.

#### Real-time log updates — zone transitions and heartbeat

Two mechanisms keep the log strip and counters visually alive even when nobody
is crossing the entry/exit line:

**Zone transition logging** — every time a tracked person moves from one named
zone to another (or enters/leaves a zone), the pipeline immediately logs it:
```
[14:32:05] [ZONE] Person_002 → Faculty Office
[14:35:11] [ZONE] Person_002 → Hallway
[14:35:11] [ZONE] Person_002 → out of zone
```

**2-second heartbeat** — every 2 seconds a status line is appended to the log
buffer (not printed to terminal, only on-screen). The heartbeat shows:
- The current frame number, person count, bag count, and vehicle count in view
- One indented line per active session showing which zone they are in and how
  long they have been there

```
[14:32:06] Frame 180  |  2 person(s)  1 bag(s)  0 vehicle(s) in view
[14:32:06]   Person_001  in Hallway  (12s dwell)
[14:32:06]   Person_002  in Faculty Office  (47s dwell)
```

The heartbeat is written directly to `log_buf` (bypassing `_log`) so it does
not clutter the terminal output.

**Frame counter in panel header** — the right panel header displays the current
frame index (`#1234`) in the top-right corner of the header bar. This number
ticks up every frame and provides immediate visual proof that the pipeline is
actively processing, even during quiet periods with no detections.

#### Why `persist=True` in `model.track()`?
This tells ByteTrack to maintain its internal state between frames. Without it,
each frame is tracked independently and track IDs restart at every frame —
which would break the session system entirely. With `persist=True`, the same
person keeps the same `track_id` across the whole video.

#### Why `ByteTrack`?
ByteTrack is an efficient multi-object tracker that comes bundled with
Ultralytics. It handles cases where a person is temporarily occluded (hidden
behind something). It uses a two-stage association: first tries to match
high-confidence detections, then low-confidence ones — hence the name "Byte".

#### Stale track cleanup
```python
stale = [tid for tid, ts in track_states.items() if now - ts.last_seen > 3.0]
for tid in stale:
    track_states.pop(tid, None)
```
If a tracked object hasn't been seen for 3 seconds, we assume it left the frame.
This prevents `track_states` from growing indefinitely. Note: we do NOT close
the `PersonSession` here — that only happens when they cross the exit line. If
they disappear from frame without crossing, the session stays open (which is
correct — they might still be inside).

---

## 5. Output Files Explained

After running, the `artifacts/` folder contains:

| File | Contents |
|---|---|
| `sentry_state.json` | Live snapshot of the full system state (overwritten every frame) |
| `sentry_events.jsonl` | Append-only log of every crossing, zone entry, vehicle event |
| `sentry_alerts.jsonl` | Append-only log of every alert that fired |
| `sentry_qa.jsonl` | Log of all Q&A interactions |
| `frame_latest.jpg` | Most recent frame snapshot |

### Example `sentry_events.jsonl` entries

```json
{"timestamp": "2026-05-28T08:07:01Z", "type": "session_open", "anon_id": "Person_001", "track_id": 3, "entry_bag": "backpack"}
{"timestamp": "2026-05-28T08:07:35Z", "type": "vehicle_entry", "anon_id": "Vehicle_001", "track_id": 7, "entry_occupancy": 4}
{"timestamp": "2026-05-28T08:15:42Z", "type": "session_close", "anon_id": "Person_001", "entry_bag": "backpack", "exit_bag": null, "duration_sec": 521.3}
```

### Example `sentry_alerts.jsonl` entry

```json
{
  "timestamp": "2026-05-28T08:09:15Z",
  "severity": "LOW",
  "type": "missing_bag",
  "message": "Missing bag – Person_001: entered with backpack, exited without bag. Last seen: Hallway.",
  "taglish_sms": "ALERT: Person_001 – pumasok na may backpack, lumabas na walang bag. Huling nakita sa Hallway. Check lost and found po.",
  "details": {"anon_id": "Person_001", "entry_bag": "backpack", "exit_bag": null, "last_zone": "Hallway"}
}
```

---

## 6. End-to-end Scenario Walkthrough

Let's trace what happens when a student walks in, goes to the Faculty Office,
and walks out without their bag:

### 7:00 AM — Student enters

1. YOLO detects `person` (track_id=5) + `backpack` (track_id=6) near the entry line.
2. The person crosses the line top-to-bottom → `direction == "in"`.
3. `find_person_bag()` finds the backpack center is inside the person's bbox → returns `"backpack"`.
4. `session_mgr.open_person_session(5, "backpack")` creates `Person_001` session.
5. `_log()` outputs `[07:00:00] [ENTRY] Person_001 entered with backpack` to both the terminal and the on-screen log strip.
6. Event logged to `sentry_events.jsonl`: `{"type": "session_open", "anon_id": "Person_001", "entry_bag": "backpack"}`

### 7:05 AM — Student enters Faculty Office zone

1. `zone_at(center, zones, frame.shape)` returns the `Faculty Office` zone.
2. `session_mgr.update_zone(5, "Faculty Office", now)` sets `current_zone_entry = now`.
3. Each subsequent frame checks: `dwell = now - session.current_zone_entry`.

> **With `--demo`:** the threshold is 10 s instead of 480 s, so the alert fires
> almost immediately.

### 7:13 AM — 8 minutes pass in Faculty Office (threshold = 480 seconds)

1. `dwell = 480` seconds, `dwell >= current_zone_def.loiter_threshold_sec (480)`.
2. `session.loitering_alerted.get("Faculty Office")` is False (not yet alerted).
3. `alert_mgr.fire_loitering(session, "Faculty Office", 480)` fires.
4. `_log()` outputs (and adds to log strip):
   ```
   [07:13:00] [ALERT-HIGH] Loitering – Faculty Office: Person_001, 8m 0s. No appointment.
   [07:13:00] [SMS] ALERT: Faculty Office – Person_001, 8m 0s. Walang appointment. Paki-check po.
   ```
5. The alert card appears in the right panel with the HIGH red stripe, the English
   message, and the Taglish SMS text in green.
6. `session.loitering_alerted["Faculty Office"] = True` — won't fire again for 60 seconds.

### 3:00 PM — Student exits without bag

1. Person (track_id=5) crosses line bottom-to-top → `direction == "out"`.
2. `find_person_bag()` finds NO bag near the person → returns `None`.
3. `session_mgr.close_person_session(5, None)` → `session.exit_bag = None`.
4. Check: `session.entry_bag = "backpack"` ≠ None, `session.exit_bag = None` → missing bag!
5. `last_z = session.zone_visits[-1].zone_name` → `"Hallway"`.
6. `alert_mgr.fire_missing_bag(session, "Hallway")` fires:
   ```
   [15:00:00] [ALERT-LOW] Missing bag – Person_001: entered with backpack, exited without bag. Last seen: Hallway.
   [15:00:00] [SMS] ALERT: Person_001 – pumasok na may backpack, lumabas na walang bag. Huling nakita sa Hallway. Check lost and found po.
   ```

### 4:00 PM (1 hour later) — DPA cleanup

1. `mark_confidential_expired()` checks: `now - session.exit_time > 3600` → True.
2. `session.confidential = True`.
3. In a real deployment, this would trigger encryption or deletion of the record.

---

## 7. How this maps to the objectives

| Objective | Implementation in `sentry_school_ui_pipeline.py` |
|---|---|
| Track vehicle occupancy | `VehicleSession.entry_occupancy` vs `exit_occupancy`; occupancy = count of persons whose center falls inside vehicle bbox |
| Vehicle in/out counts | `counters.vehicles_in` / `counters.vehicles_out` — shown in GUI as "Cars In / Cars Out" |
| Detect loitering in restricted zones | `zone_at()` + dwell timer in `SessionManager.update_zone()` + `alert_mgr.fire_loitering()` |
| Bag in/out discrepancy | `find_person_bag()` at entry and exit; `fire_missing_bag()` on mismatch |
| Person movement tracking | `SessionManager` + `zone_visits` list per session |
| Anonymized IDs (DPA compliance) | `Person_001`, `Vehicle_001` used everywhere; no real names stored |
| Data lifecycle (Figure 1) | `mark_confidential_expired()` sets `session.confidential = True` after 1 hour |
| SMS alerts in Taglish | `AlertRecord.taglish_sms` field in every alert type; shown in green on each alert card |
| Dashboard with severity levels | Right panel alert cards with HIGH/MEDIUM/LOW colour-coded left stripe |
| Daily summary (entries/exits/inside) | `DailyCounter` counters shown in the Counters section of the right panel |
| Gate close / after-hours detection | `gate_closed` check + `fire_after_hours()` + gate status pill in panel header |
| Guard Q&A interface | `SentryVlmEngine.answer()` reads live state snapshot; answers appear in log strip |
| On-screen event log | Rolling `deque` fed by `_log()`; rendered as colour-coded log strip below the frame |
| Demo/testing mode | `--demo` flag: 10 s loiter threshold, 5 s alert cooldown |
| Edge processing (no cloud) | Everything runs locally with YOLO; no external API calls |

---

## 8. Key concepts explained for learning

### What is YOLOv8?
YOLO (You Only Look Once) is a real-time object detection algorithm. Version 8
from Ultralytics detects objects in a single forward pass through a neural
network — it "looks once" at the image rather than proposing regions first.
It outputs bounding boxes, class labels, and confidence scores.

In this code: `model.track(frame, ...)` runs detection + tracking in one call.

### What is ByteTrack?
ByteTrack is a multi-object tracker that assigns consistent IDs to detected
objects across frames. Without a tracker, YOLO gives a different detection
every frame with no identity. ByteTrack solves the "who is who" problem using
the Hungarian algorithm to match detections to existing tracks based on IoU
(Intersection over Union) of bounding boxes.

In this code: `persist=True` in `model.track()` activates ByteTrack.

### What is IOU (Intersection over Union)?
A measure of how much two bounding boxes overlap. IOU = 1.0 means perfect
overlap. IOU = 0.0 means no overlap. It's used in:
1. **NMS (Non-Maximum Suppression)**: remove duplicate detections of the same object
2. **Tracking**: match a detection in frame N to an existing track from frame N-1

### What is JSONL?
JSON Lines — one JSON object per line in a text file. Unlike regular JSON (which
is one big object), JSONL can be appended to without reading the whole file.
This makes it ideal for logging events in real time. Each `append_jsonl()` call
adds one line without touching previous data.

### Why ratio coordinates instead of pixel coordinates for zones?
If you define a zone as `x1=320, y1=100` and then run on a different camera
with a different resolution, those pixel values are wrong. Ratio coordinates
like `x1=0.5` always mean "the horizontal center", no matter the resolution.

### What is the `@dataclass` decorator?
A Python convenience that automatically generates `__init__`, `__repr__`, and
`__eq__` methods from the class's field annotations. Without it, you'd need:

```python
class PersonSession:
    def __init__(self, anon_id, track_id, entry_time, ...):
        self.anon_id = anon_id
        self.track_id = track_id
        ...
```

With `@dataclass`, you just declare the fields and Python writes that code
for you. The `field(default_factory=list)` is needed for mutable defaults —
you can't write `zone_visits: List = []` directly in a dataclass because that
would share the same list across all instances.

### What is the `Optional[str]` type hint?
`Optional[str]` means the value is either a `str` or `None`. It's equivalent
to `Union[str, None]`. In this codebase:
- `entry_bag: Optional[str]` — might be `None` if no bag was detected
- `exit_bag: Optional[str]` — might be `None` if person left without a bag

The comparison `session.entry_bag is not None and session.exit_bag is None`
is the core of the missing-bag detection logic.
