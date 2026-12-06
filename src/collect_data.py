"""Interactive webcam tool for recording custom gesture landmark samples.

Usage:
    python src/collect_data.py                # record every gesture in config.json
    python src/collect_data.py --target 300   # frames per gesture
    python src/collect_data.py --camera 1

Controls:
    0-7    select the gesture to record
    SPACE  start / pause automatic recording of the selected gesture
    R      reset the sample count of the selected gesture
    Q      quit and save

Samples are appended to data/raw_landmarks.csv as 63 normalized features plus
a class id and gesture name. data/gesture_labels.json is written on exit.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hand_tracker import HandTracker, open_camera  # noqa: E402
from utils import (  # noqa: E402
    NUM_FEATURES,
    draw_hand_skeleton,
    draw_progress_bar,
    draw_text_panel,
    landmarks_to_pixels,
    load_config,
    normalize_landmarks,
    write_gesture_labels,
)

ROOT = Path(__file__).resolve().parent.parent


def feature_columns() -> list[str]:
    return [f"f{i}" for i in range(NUM_FEATURES)]


def load_existing(csv_path: Path) -> pd.DataFrame:
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return pd.DataFrame(columns=feature_columns() + ["label", "gesture"])


def save(out_df: pd.DataFrame, csv_path: Path, labels_path: Path, cfg: dict) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(csv_path, index=False)
    write_gesture_labels(cfg, labels_path)
    print(f"[save] {len(out_df)} total samples -> {csv_path}")
    if not out_df.empty:
        print(out_df["gesture"].value_counts().to_string())


def main() -> int:
    parser = argparse.ArgumentParser(description="Record hand gesture landmarks from a webcam.")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "raw_landmarks.csv")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--target", type=int, default=250, help="samples to capture per gesture")
    parser.add_argument(
        "--countdown",
        type=float,
        default=3.0,
        help="seconds to get your hand ready before each new gesture starts",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    gestures = {int(k): v for k, v in cfg["gestures"].items()}
    if not gestures:
        print("No gestures configured in", args.config)
        return 1

    labels_path = args.output.parent / "gesture_labels.json"
    data = load_existing(args.output)

    # Per-gesture remaining counts, seeded from any previously collected rows.
    remaining = {
        cid: max(0, args.target - int((data["label"] == cid).sum())) for cid in gestures
    }

    cam_cfg = cfg.get("camera", {})
    cap = open_camera(args.camera, cam_cfg.get("width", 640), cam_cfg.get("height", 480))
    tracker = HandTracker()

    order = sorted(gestures)
    current = next((c for c in order if remaining[c] > 0), order[0])
    recording = False
    deadline = 0.0  # countdown gate before capture starts
    rows: list[dict] = []
    new_counts = {cid: 0 for cid in gestures}
    fps_hist: list[float] = []
    last_t = time.perf_counter()

    print("Ready. Hold SPACE to record the highlighted gesture. Q to save and quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[warn] camera frame dropped, stopping.")
                break

            frame = cv2.flip(frame, 1)  # mirror view feels natural
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hands = tracker.detect(rgb)
            h, w = frame.shape[:2]

            if hands:
                draw_hand_skeleton(frame, landmarks_to_pixels(hands[0].landmarks, w, h))

            now = time.perf_counter()

            # --- capture logic -------------------------------------------------
            can_capture = recording and bool(hands) and now >= deadline
            if can_capture:
                feats = normalize_landmarks(hands[0].landmarks)
                row = dict(zip(feature_columns(), [float(v) for v in feats]))
                row["label"] = current
                row["gesture"] = gestures[current]["name"]
                rows.append(row)
                remaining[current] -= 1
                new_counts[current] += 1
                if remaining[current] <= 0:
                    recording = False
                    nxt = next((c for c in order if remaining[c] > 0), None)
                    if nxt is None:
                        print("[done] all gestures reached their target. Press Q to save.")
                    else:
                        current = nxt
                        deadline = now + args.countdown
                        print(f"[next] {gestures[current]['name']}: get ready...")

            total_new = sum(new_counts.values())

            # --- HUD ------------------------------------------------------------
            fps_hist.append(1.0 / max(now - last_t, 1e-6))
            last_t = now
            fps = sum(fps_hist[-30:]) / len(fps_hist[-30:])
            name = gestures[current]["name"]
            countdown_left = max(0.0, deadline - now)
            status_color = (80, 220, 120) if can_capture else (90, 90, 230)
            hand_txt = "yes" if hands else "none"

            if can_capture:
                status = "REC"
            elif recording:
                status = "SHOW HAND"
            else:
                status = "PAUSED"

            lines = [
                (f"Gesture {current}: {name}   [{new_counts[current]}/{args.target}]", (255, 255, 255)),
                (status, status_color),
                (f"Hand: {hand_txt}   FPS {fps:4.1f}", (200, 200, 200)),
            ]
            if countdown_left > 0:
                lines.append((f"Starting in {countdown_left:0.1f}s", (60, 200, 255)))
            lines.append((f"Session samples: {total_new}", (180, 180, 180)))
            draw_text_panel(frame, lines)

            done_frac = new_counts[current] / max(args.target, 1)
            draw_progress_bar(frame, done_frac, (10, h - 26), (w - 20, 12))
            cv2.putText(
                frame,
                "0-7 select | SPACE record | R reset | Q save+quit",
                (10, h - 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow("Collect gesture data", frame)

            # --- keys -----------------------------------------------------------
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord(" "):
                recording = not recording
                if recording:
                    deadline = now + (args.countdown if new_counts[current] == 0 else 0.0)
                    print(f"[rec] recording {gestures[current]['name']}")
            elif key == ord("r"):
                data = data[data["label"] != current]
                dropped = new_counts[current]
                rows = [r for r in rows if r["label"] != current]
                new_counts[current] = 0
                remaining[current] = args.target
                recording = False
                print(f"[reset] removed {dropped} new samples for {gestures[current]['name']}")
            elif ord("0") <= key <= ord("9"):
                cid = key - ord("0")
                if cid in gestures:
                    current = cid
                    recording = False
                    print(f"[select] {cid}: {gestures[cid]['name']}")

    except KeyboardInterrupt:
        print("\n[interrupt] saving collected samples...")
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()

    if rows:
        combined = pd.concat([data, pd.DataFrame(rows)], ignore_index=True)
        save(combined, args.output, labels_path, cfg)
    else:
        write_gesture_labels(cfg, labels_path)
        print("[save] no new samples recorded; labels file refreshed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
