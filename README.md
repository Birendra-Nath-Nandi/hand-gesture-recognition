# Real-Time Hand Gesture Recognition

Webcam gesture recognition that runs on a plain CPU. MediaPipe extracts 21 hand
landmarks per frame, a small scikit-learn classifier names the pose, and a
debounced dispatcher turns held gestures into desktop actions (play/pause,
volume, track skip).

Suggested requirements for a default setup: a laptop webcam (~30 FPS at 640x480),
any x86-64 CPU, no GPU. See [Performance](#performance) for measured numbers.

---

## Quick start

**Double-click `start.bat`.** It sets up the environment on first run (a few
minutes), then opens a menu:

```text
1. Record gesture data        [collect_data.py]
2. Train the model            [train_model.py]
3. Run recognition - DRY RUN  - safe, no key presses
4. Run recognition - ACTIONS ON
5. Test pipeline without a camera
6. Open the README
0. Exit
```

First time through, pick **1**, then **2**, then **3**. Option 3 shows you what the
model thinks without sending a single keypress.

The launcher also takes a command, which is handy from a terminal or a shortcut:

```bat
start.bat collect                REM record gesture data
start.bat train                  REM train the classifier
start.bat dry                    REM recognise only, no key presses
start.bat run                    REM recognise + trigger desktop actions
start.bat test                   REM full pipeline check, no camera needed
start.bat collect --target 400   REM extra flags pass through to the script
```

### Without the launcher

```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

python src\collect_data.py          REM 1. record your gestures (~5 min)
python src\train_model.py           REM 2. train the classifier
python src\inference.py --dry-run   REM 3. recognise only, no key presses
python src\inference.py             REM 4. enable real desktop actions
```

The MediaPipe model (`models/hand_landmarker.task`, ~8 MB) downloads automatically
on first run.

---

## The two-stage pipeline

```text
webcam 640x480 --> MediaPipe HandLandmarker --> normalize to 63 features --> classifier
                       21 landmarks              wrist-centered,               Random Forest
                       (x,y,z) per hand          scale-invariant               + smoothing
                                                                                      |
                                                        confidence + 5-frame majority vote
                                                                                      |
                                                                       0.8 s debounce --> action
```

1. **Capture** - `cv2.VideoCapture` at 640x480, mirrored for a natural view.
2. **Landmarks** - 21 points per hand via `mp.tasks.vision.HandLandmarker`.
3. **Normalization** (`src/utils.py`) - subtract the wrist, divide by the largest
   wrist distance, so a gesture looks nearly identical anywhere in frame.
4. **Classification** - 63 numbers into a Random Forest; `predict_proba` gives confidence.
5. **Stabilization** - predictions below `confidence_threshold` become "no hand",
   then a majority vote over the last 5 frames removes flicker.
6. **Dispatch** - a held gesture fires once, then waits for release before firing again.

## Project layout

```text
start.bat                   launcher: menu + first-time setup
config.json                 gestures, their actions, thresholds
data/raw_landmarks.csv      collected samples (63 features + label)
data/gesture_labels.json    class id -> gesture name
models/gesture_classifier.pkl
src/hand_tracker.py         MediaPipe wrapper (the only file that touches the MP API)
src/utils.py                normalization, smoothing, debounce, drawing, config I/O
src/collect_data.py         webcam recorder
src/train_model.py          training + evaluation
src/inference.py            live recognition + action dispatch
src/synthetic_data.py       fake data for testing the pipeline without a camera
tests/smoke_test.py         end-to-end check on a real photo
```

---

## Recording gestures

```bat
python src\collect_data.py --target 250 --countdown 3
```

| Key | Action |
|-----|--------|
| `0`-`7` | select gesture |
| `SPACE` | start / pause recording |
| `R` | reset the current gesture's count |
| `Q` | save and quit |

Recording auto-advances to the next gesture when one reaches its target. Samples
are appended to `data/raw_landmarks.csv`, so you can run it several times.

**Data quality matters more than anything else here.** Vary hand distance, tilt,
rotation and lighting while recording - a model trained on near-identical frames
classifies those exact frames well and nothing else.

---

## Training

```bat
python src\train_model.py                    REM Random Forest (default)
python src\train_model.py --model mlp        REM MLP(64,32)
python src\train_model.py --model svm
python src\train_model.py --augment          REM + mirrored & jittered copies
```

Prints accuracy, a per-class report, a confusion matrix and 5-fold CV, and writes
`models/evaluation.txt`. The test split is a stratified 80/20 hold-out.

---

## Mapping gestures to actions

Edit `config.json`:

```json
"0": { "name": "Open_Palm",  "action": "play_pause" },
"1": { "name": "Fist",       "action": "mute" },
"2": { "name": "Peace",      "action": "next_track" },
"3": { "name": "Thumbs_Up",  "action": "volume_up" },
"4": { "name": "Pointing",   "action": "prev_track" }
```

Available actions: `play_pause`, `volume_up`, `volume_down`, `mute`, `next_track`,
`prev_track`, `scroll_up`, `scroll_down`, `none`.

Run `inference.py --dry-run` (or press `A` while running) to test recognition
without sending keystrokes. pyautogui's failsafe is on: slam the mouse into a
screen corner to abort.

> `playpause`/`nexttrack` media keys work in most Windows players, but some apps
> (Spotify desktop, certain browsers) ignore synthetic media keys. If a binding
> does nothing, map it to a plain key instead, e.g. `"space"` for play/pause.

---

## Performance

| Setup | Time per frame | Notes |
|-------|----------------|-------|
| 640x480, 1 hand, Media Foundation | ~33 ms end-to-end (**30 FPS**) | matches the camera's native rate |
| 640x480, 1 hand, DirectShow | ~67 ms end-to-end (15 FPS) | many webcams cap at half rate on this backend |
| MediaPipe landmarker alone (640x480) | ~11 ms (~90 FPS) | the tracker is not the bottleneck |
| 960x640, 2 hands | ~81 ms (~12 FPS) | bigger frame + second-hand tracking costs real time |

**The camera, not the model, is the bottleneck.** `open_camera()` therefore tries
Media Foundation first and falls back to DirectShow; with DirectShow the same
webcam often stalls at 15 FPS. If you see ~15 FPS, something is holding the camera
open (see Troubleshooting).

The classifier itself is negligible (sub-millisecond). Keep `num_hands=1`
(`--max-hands 1`, the default) and stay at 640x480 for smooth frame rates.

---

## Implementation notes

Choices made while building this, and why:

| Typical tutorial approach | Here | Why |
|-----------|-------|-----|
| `mp.solutions.hands` | `mp.tasks.vision.HandLandmarker` | MediaPipe 1.x removed the legacy `solutions` API. The Tasks API needs a `.task` model file, which is auto-downloaded. |
| Python 3.10/3.11 | Python 3.10+ | MediaPipe 0.10.x has no wheels for newer Pythons; MediaPipe 1.3 does. |
| tracking inline in each script | `src/hand_tracker.py` | Keeps the MediaPipe API in one place. |
| `utils.py` | also holds config/label I/O and drawing | Avoids duplicating HUD code across three scripts. |

## Limitations

* **No trained model ships with this repo.** Only synthetic sample data is
  provided, so you can verify the wiring before recording. The synthetic data
  trains to ~100% accuracy, which says nothing about real-world accuracy.
  **Record your own data before trusting predictions.**
* Only static poses are supported. Dynamic gestures (swipes, circles) would need
  a short landmark sequence or velocity features.
* Left and right hands are treated identically; mirrored gestures are not
  distinguished.
* Works best with one hand in frame, well lit, against a reasonably plain background.

## Troubleshooting

**"Could not open webcam"** - another app is using the camera (Teams, Zoom, a
browser tab, or a previous run of this script). Close it and retry, or try
`--camera 1`.

**Frame rate is stuck near 15 FPS** - a leftover process is holding the camera,
so Media Foundation failed and it fell back to the slower DirectShow path. Check
with `Get-Process python` and stop the stragglers.

**No hand detected** - too dark (turn on a light), or the hand is too close/far.
The camera's auto-exposure takes a couple of seconds after start-up to settle.

**Gestures fire the wrong action** - usually a data problem. Record more varied
samples per gesture and check the confusion matrix in `models/evaluation.txt`.

**Actions fire but nothing happens** - try `--dry-run` first to confirm detection
is correct, then see the media-key note above.

## Testing without a camera

```bat
python src\synthetic_data.py --samples 300
python src\train_model.py --data data\synthetic_landmarks.csv --augment
python tests\smoke_test.py
```

`smoke_test.py` needs no webcam and no downloads. It checks that normalization is
translation- and scale-invariant, that the majority-vote smoother rejects a stray
frame, that one held gesture fires exactly once, and - if you have trained a
model - that it predicts all five synthetic poses correctly.

---

## License

MIT - see [LICENSE](LICENSE).
