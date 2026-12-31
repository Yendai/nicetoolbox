# Live loop (proof of concept)

Runs feature detectors frame by frame on a webcam or video, prints a cue when a behaviour starts
and stops, and measures how long each frame takes. Three detectors so far, each reusing the batch
toolbox's own scoring function:

- **Eye closure** (default): the batch `eye_closure_ear` Eye Aspect Ratio on six points per eye.
  A cue starts when both eyes have stayed closed for `--eye-min-duration` (default 1 s), which
  ignores ordinary blinks.
- **Hand closure**: the batch `hand_closure` finger extension ratio. A cue starts when a fist has
  been held for `--hand-min-duration` (default 0.5 s).
- **Arm and leg crossing** (`--detect arms`, `legs`, or both): the batch `body_crossing` score, which
  turns positive when any one wrist (arms), or any knee or ankle (legs), comes within half a
  shoulder width of the opposite shoulder. One arm held across the body counts.
  A cue starts when the limbs have stayed crossed for `--crossing-min-duration` (default 2 s).

The loop flags observable behaviour only (eyes or a hand held closed, limbs held crossed). It does not infer emotions.

## Setup

The live loop has its own small environment, separate from the batch toolbox's pinned one:

```bash
python -m venv envs/live
envs/live/bin/pip install -r nicetoolbox/live/requirements.txt
```

On a headless Linux machine MediaPipe also needs `libegl1` and `libgles2` from the system packages.

## Run

From the repository root:

```bash
envs/live/bin/python -m nicetoolbox.live --source 0 --show                     # webcam 0, eyes, overlay (q quits)
envs/live/bin/python -m nicetoolbox.live --source 0 --detect eyes,hands        # both detectors
envs/live/bin/python -m nicetoolbox.live --source 0 --detect arms --show       # crossed arms, overlay
envs/live/bin/python -m nicetoolbox.live --source 0 --detect arms --ui         # web page + wristband
envs/live/bin/python -m nicetoolbox.live --source clip.mp4 --out-dir out       # video, writes logs
envs/live/bin/python -m nicetoolbox.live --source 0 --face-roi 400,100,500,500 # wide room camera
envs/live/bin/python -m nicetoolbox.live --backend rtmlib --device cuda --source 0
```

MediaPipe model files (`face_landmarker.task` about 4 MB, `hand_landmarker.task` about 8 MB,
`pose_landmarker_lite.task` about 6 MB) are downloaded to `assets/live/` on first run. See `--help` for all options.

With `--out-dir` the loop writes `latency.csv` (one row per frame), `cues.jsonl` (one line per
cue start or end) and `summary.json`.

## Camera framing matters for eyes

MediaPipe's face detector is a short-range model. On the toolbox's seated-subject photo it missed
the face when the face filled about 7% of the frame width and found it at 16%. With a wide room
camera, either point a second camera at the client's face, or pass `--face-roi x,y,width,height`
around where the client sits so the face model only looks there (hands still use the whole frame).

## Arm crossing

Stand or sit facing the camera with both shoulders and both wrists in view. With `--show`, the
overlay prints the arm score next to the left shoulder: about -0.5 with the arms at the sides,
above 0 once a wrist has passed the body's midline, about +0.45 with the arms folded, and
`CROSSED` once that has lasted `--crossing-min-duration`. Things to know:

- A webcam preview that looks like a mirror may still deliver unmirrored frames. Crossing does
  not depend on it: swapping left and right swaps both the shoulders and the wrists, and the
  score stays the same.
- Folded arms often hide a wrist under the other arm. Each wrist is judged on its own, so the
  other wrist keeps the crossing seen, even when the hidden one is lost or guessed back on its own
  side. If both are lost, `--crossing-max-gap` (default 0.5 s) bridges the dropout.
- `--crossing-end-hold` (default 0.5 s): the arms must look uncrossed for this long before a
  crossing ends, so one jittery frame does not split it. The end cue arrives that much later.
  If the cue still drops, try `--pose-model full`.
- A person turned side-on (shoulders much narrower than the torso is long) is unknown.
- The margin (`--crossing-margin`, default 0.05: crossed within 0.45 shoulder widths of the opposite shoulder) and durations are starting guesses.

## Eye threshold

Open-eye EAR depends on the person, the camera and the landmark model: on that same photo
MediaPipe measured open eyes at 0.10-0.19, so a fixed threshold such as 0.15 would call them
closed. By default each eye is judged against its own recent past instead: closed below
`--eye-relative` (default 0.6) times the 90th percentile of its EAR over the last 60 s. The state is
unknown for the first second, while that history builds up. Pass `--eye-relative 0` to use the
fixed `--eye-threshold` (default 0.1, as in the batch config). If someone keeps their eyes closed
for most of a minute, the baseline drifts down with them and the cue ends; tune on annotated clips.

## Web page and wristband (`--ui`)

```bash
envs/live/bin/python -m nicetoolbox.live --source 0 --detect all --ui
```

This prints `Web page: http://127.0.0.1:8765/`. Open it in **Chrome or Edge** on the same computer.
The page shows the camera with the overlay, the band's 2 x 3 grid of cues (lit while on), frame
rate and delay, and a log. **Connect band** pairs with the wristband over Bluetooth LE; after that
every cue change is sent to the band. Click a cell to feel its pattern; **Test all motors** runs
dots 1 to 6 in turn, **Test status motor** buzzes the status motor.

How the pieces talk:

```
camera -> Python live loop --(Server-Sent Events, 127.0.0.1)--> page in Chrome --(Web Bluetooth)--> XIAO nRF52840 -> 6 motors
```

- **The cue matrix** (`cue_matrix.py`, laid out by [`cue_matrix.toml`](cue_matrix.toml), or your own
  file with `--cue-config`) decides which detector cues light which cell and what pattern a cell
  plays when it turns on. The default grid:

  | | Column 1 | Column 2 | Column 3 |
  |---|---|---|---|
  | **Row 1** | 11 Eyes closed | 12 Arms crossed | 13 Hand closed |
  | **Row 2** | 21 Gaze broken | 22 Legs crossed | 23 Fidgeting |

  Gaze and fidgeting have no live detector yet, so cells 21 and 23 stay off until one exists.
- A cell is on while any of its cues is active (any person, any matching part). When it turns
  on, its pattern goes to the band as one packet (`P...`); when anything changes, the new state of
  all cells follows (`M...`). Turning off sends no buzz (change-only). Optional reminders replay a
  pattern while a cell stays on (`repeat_every` in the config).
- Python needs no Bluetooth library. The page writes each command, ending in a newline, to the
  band's Nordic UART service in 20-byte pieces (phone apps such as nRF Connect can send test
  commands too).
- While connected the page sends a heartbeat `H` every 10 s as long as frames are arriving; if the
  band hears nothing for 30 s, or the page disappears without saying goodbye, it buzzes the status
  motor three times and turns its LED red, so a stalled system is never silent.
- The server listens on 127.0.0.1 only: the video shows clients and must not reach the network.

Band firmware: [`band/band_receiver/band_receiver.ino`](band/band_receiver/band_receiver.ino)
(Arduino IDE, board "Seeed XIAO nRF52840" from the non-mbed "Seeed nRF52 Boards" package). The
band plays whatever pattern it is sent, so new patterns need no new firmware. The same commands
work from the Serial Monitor at 115200 baud with the line ending set to "Newline".

| Command (one line) | Band does |
|---|---|
| `P010000:200,150;010000:200,0` | Play a pattern. Each step: 6 dots (row 1 then row 2, `1` = on) for *on* ms, then all off for *off* ms. Up to 16 steps; up to 4 patterns wait their turn |
| `M010000` | The current state of all cells (no buzz) |
| `T` / `S` | Test dots 1 to 6 in turn / the status motor |
| `H` | Heartbeat; after the first one, 30 s of silence is a fault |
| `X` | The page disconnects on purpose: no fault buzz |
| `?` | Print state |

Dots 1 to 6 (cells 11, 12, 13, 21, 22, 23) are pins D0, D1, D3, D4, D5, D8; the status motor is D9.

## Recording stand-in training data

`nicetoolbox.live.record` saves keypoints from the webcam as labelled takes, for training and
testing detectors later. You set the label first, then record as many takes as you like:

```
python -m nicetoolbox.live.record --label arms_crossed --person p01
```

In the window, SPACE starts a take after a 3 s countdown and stops it, D deletes the last take
and Q quits. To record hands-free, let the takes run by themselves:

```
python -m nicetoolbox.live.record --label arms_crossed --person p01 --takes 10 --take-seconds 8
```

Each take is one file, `recordings/<label>/<person>_<date>-<time>.npz`, and `recordings/takes.csv`
lists every take with its length and how often the pose and hands were found. Read one back with
`load_take(path)` from `nicetoolbox.live.record`: it gives a `meta` dict and one array per part,
frames first, with NaN where a point was not seen.

| Array | Shape per frame | Contents |
|---|---|---|
| `timestamps` | scalar | Seconds from the take's first frame |
| `pose` | 33 x 4 | MediaPipe pose points: x, y in pixels, z depth, visibility |
| `pose_world` | 33 x 3 | The same points in metres, centred on the hips |
| `left_hand`, `right_hand` | 21 x 3 | Hand points: x, y in pixels, z depth |
| `left_hand_world`, `right_hand_world` | 21 x 3 | Hand points in metres |
| `hand_score` | 2 | Left and right hand confidence, 0 = not seen |
| `face`, `face_blendshapes` | 478 x 3, 52 | Only with `--parts bodies,hands,faces` |

Tips:

- The whole take carries one label, so get into the behaviour during the countdown and hold it
  until the take stops.
- Record `--label none` takes too: sitting naturally, talking, moving your hands. A model learns a
  behaviour from the contrast with everything else.
- Use a different `--person` id for each volunteer, so later tests can be run on people the model
  never saw. Ask each volunteer's consent before recording, even for keypoints only.
- Vary what changes in real sessions: clothing, lighting, chair, distance, which arm is on top.
  `--notes "long sleeves, lamp off"` saves a note with each take.
- `--save-video` also keeps each take's video, so labels can be checked or refined in ELAN.
  Frame n of the video is row n of the take.
- The file is never mirrored, so left and right are the person's own; `--mirror-preview` flips
  only the window.

### Scoring takes

`python -m nicetoolbox.live.score_takes --dir recordings --plot` plays every take through the live
arms-crossed detector with the live loop's settings (`--margin`, `--min-duration`, `--end-hold`
change them). It prints a row per take (share of frames seen, share crossed, whether and when a
cue fired, score percentiles), then per label: how many `arms_crossed` takes were caught and how
many takes of every other label raised a false cue, and whether any margin would separate the
two groups. The table goes to `recordings/score_report.csv` and the plot of every take's score
to `recordings/score_plot.png`. Takes labelled `session` are skipped until they have ELAN times.

## What the latency numbers mean

| Column | Meaning |
|---|---|
| `capture_ms` | Reading the frame from the camera or file |
| `keypoints_ms` | Landmark models (face and/or hands) |
| `features_ms` | Scores and cue logic |
| `total_ms` | From frame captured to cue ready: the delay the loop adds |

`total_ms` leaves out the camera's own exposure and transfer time and the time to deliver a cue
to the therapist. A cue also waits its min duration by design, so it reaches the therapist about
`min_duration + total_ms` after the behaviour starts.

Measured on a 4-core cloud CPU (no GPU), 30 fps clips made from the toolbox's docs images:

| Run | total p50 | total p95 |
|---|---|---|
| Eyes, face filling the frame (640x640) | 11.7 ms | 14.1 ms |
| Eyes, room view (720x960) with `--face-roi` | 11.7 ms | 14.0 ms |
| Eyes and hands, room view with `--face-roi` | 32.2 ms | 38.5 ms |
| Arms, room view (720x960), `--pose-model lite` | 21.0 ms | 24.3 ms |
| Arms, room view (720x960), `--pose-model full` | 24.5 ms | 29.9 ms |

## Backends

| Backend | Model | Hardware | Notes |
|---|---|---|---|
| `mediapipe` (default) | MediaPipe Face Landmarker (478 points), Hand Landmarker and Pose Landmarker (33 body points), Apache-2.0 | CPU real time | Dedicated face, hand and body models, tracked between frames. Short-range face detector (see above). |
| `rtmlib` | RTMW whole-body via rtmlib + ONNX Runtime, Apache-2.0 | GPU (`onnxruntime-gpu`) | One model for body, face (68 points) and hands, for several people. Same 133-point layout as the batch `rtmpose_l_wholebody`, so live and batch features match. Eye points are coarser when people are far away. |

## Differences from the batch detectors

The batch detectors keep runs that last at least their min duration, judged after the fact, so a
kept run is marked from its first frame. Live, the state turns on once the behaviour has already
lasted that long, and turns off on the first frame it stops or is not seen. A face or hand that
drops out of tracking for one frame therefore ends the cue. The crossing detector is the
exception: like the batch detector's gap filling, it holds a crossing through up to
`--crossing-max-gap` seconds of unseen limbs, and through up to `--crossing-end-hold` seconds of
limbs that look uncrossed. The batch detector has no end hold of its own: its gap filling and
min duration play that role after the fact.
