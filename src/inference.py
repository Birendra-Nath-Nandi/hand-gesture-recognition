"""Real-time webcam gesture recognition with desktop action dispatch.

Usage:
    python src/inference.py                # recognise + trigger actions
    python src/inference.py --dry-run      # recognise only, never press keys
    python src/inference.py --camera 1 --confidence 0.85

Controls:
    Q  quit
    A  toggle actions on/off (start in dry-run mode)
    S  screenshot of the current annotated frame -> data/snapshots/

The action layer is deliberately gated: gestures must clear the confidence
threshold and survive majority-vote smoothing before the debounced trigger
fires, so a stray pose does not spam keyboard shortcuts.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Optional

import cv2
import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hand_tracker import HandTracker, open_camera  # noqa: E402
from utils import (  # noqa: E402
    CooldownTrigger,
    MajorityVoteSmoother,
    draw_hand_skeleton,
    draw_text_panel,
    landmarks_to_pixels,
    load_config,
    normalize_landmarks,
)

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Action dispatch
# ---------------------------------------------------------------------------
class ActionDispatcher:
    """Maps action names from config.json onto pyautogui key presses.

    pyautogui is imported lazily and every call is guarded so the program keeps
    running (in recognition-only mode) if the dependency is unavailable.
    """

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._gui = None
        self.last_action: str = ""
        self.last_action_at: float = 0.0
        if enabled:
            try:
                import pyautogui

                pyautogui.FAILSAFE = True  # slam the mouse into a corner to abort
                pyautogui.PAUSE = 0.01
                self._gui = pyautogui
            except Exception as exc:  # pragma: no cover - environment dependent
                print(f"[warn] pyautogui unavailable ({exc}); running in dry-run mode.")
                self.enabled = False

    def _press(self, key: str) -> None:
        self._gui.press(key)

    def _volume(self, direction: int, steps: int = 4) -> None:
        key = "volumeup" if direction > 0 else "volumedown"
        for _ in range(steps):
            self._gui.press(key)

    def _mute(self) -> None:
        self._gui.press("volumemute")

    def _play_pause(self) -> None:
        self._gui.press("playpause")

    def _next_track(self) -> None:
        self._gui.press("nexttrack")

    def _prev_track(self) -> None:
        self._gui.press("prevtrack")

    # Registry of supported action names -> bound callables.
    def _registry(self) -> Dict[str, Callable[[], None]]:
        return {
            "play_pause": self._play_pause,
            "volume_up": lambda: self._volume(+1),
            "volume_down": lambda: self._volume(-1),
            "mute": self._mute,
            "next_track": self._next_track,
            "prev_track": self._prev_track,
            "scroll_up": lambda: self._gui.scroll(400),
            "scroll_down": lambda: self._gui.scroll(-400),
            "none": lambda: None,
        }

    def trigger(self, action: str) -> bool:
        """Execute an action by name. Returns True if something was dispatched."""
        if action in ("", "none", None):
            return False
        if not self.enabled:
            self.last_action = action
            self.last_action_at = time.perf_counter()
            return False
        fn = self._registry().get(action)
        if fn is None:
            print(f"[warn] unknown action '{action}'")
            return False
        try:
            fn()
        except Exception as exc:  # pragma: no cover - OS dependent
            print(f"[warn] action '{action}' failed: {exc}")
            return False
        self.last_action = action
        self.last_action_at = time.perf_counter()
        return True


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def load_bundle(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(
            f"Model not found: {path}\nRun src/collect_data.py, then src/train_model.py first."
        )
    return joblib.load(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Real-time hand gesture recognition.")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument(
        "--model", type=Path, default=ROOT / "models" / "gesture_classifier.pkl"
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--confidence", type=float, default=None,
                        help="override inference.confidence_threshold from config.json")
    parser.add_argument("--dry-run", action="store_true",
                        help="recognise gestures but never press keys (recommended first run)")
    parser.add_argument("--max-hands", type=int, default=1)
    args = parser.parse_args()

    cfg = load_config(args.config)
    inf_cfg = cfg.get("inference", {})
    threshold = args.confidence if args.confidence is not None else inf_cfg.get(
        "confidence_threshold", 0.80
    )
    smoothing_window = int(inf_cfg.get("smoothing_window", 5))
    cooldown_s = float(inf_cfg.get("cooldown_s", 0.8))

    # class id -> (gesture name, action name)
    gestures = {
        int(k): (v["name"], v.get("action", "none")) for k, v in cfg["gestures"].items()
    }
    name_to_action = {name: action for name, action in gestures.values()}

    bundle = load_bundle(args.model)
    model = bundle["model"]
    labels = {int(k): v for k, v in bundle["class_names"].items()}
    print(f"[model] type={bundle.get('model_type')} classes={labels} "
          f"train_acc={bundle.get('accuracy', float('nan')):.3f}")
    print(f"[config] threshold={threshold:.2f} window={smoothing_window} "
          f"cooldown={cooldown_s:.2f}s actions={'off (dry-run)' if args.dry_run else 'ON'}")

    cam_cfg = cfg.get("camera", {})
    cap = open_camera(args.camera, cam_cfg.get("width", 640), cam_cfg.get("height", 480))
    tracker = HandTracker(num_hands=max(1, args.max_hands))

    smoother = MajorityVoteSmoother(window=smoothing_window)
    trigger = CooldownTrigger(cooldown_s=cooldown_s)
    dispatcher = ActionDispatcher(enabled=not args.dry_run)
    snap_dir = ROOT / "data" / "snapshots"

    fps_hist: list[float] = []
    last_t = time.perf_counter()
    stable_label: Optional[str] = None
    fired_flash_until = 0.0
    last_fired_action = ""

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[warn] camera frame dropped, stopping.")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hands = tracker.detect(rgb)
            h, w = frame.shape[:2]
            now = time.perf_counter()

            raw_label: Optional[str] = None
            confidence = 0.0

            if hands:
                hand = hands[0]
                draw_hand_skeleton(frame, landmarks_to_pixels(hand.landmarks, w, h))
                feats = normalize_landmarks(hand.landmarks).reshape(1, -1)
                probs = model.predict_proba(feats)[0]
                best = int(np.argmax(probs))
                confidence = float(probs[best])
                class_id = int(model.classes_[best]) if hasattr(model, "classes_") else best
                if confidence >= threshold:
                    raw_label = labels.get(class_id, f"class_{class_id}")

            stable_label = smoother.update(raw_label)

            if trigger.update(stable_label, now):
                action = name_to_action.get(stable_label, "none")
                performed = dispatcher.trigger(action)
                last_fired_action = f"{stable_label} -> {action}" + ("" if performed else " (dry)")
                fired_flash_until = now + 0.5
                print(f"[action] {last_fired_action}")

            # --- HUD ------------------------------------------------------------
            fps_hist.append(1.0 / max(now - last_t, 1e-6))
            last_t = now
            fps = sum(fps_hist[-30:]) / len(fps_hist[-30:])

            mode = "ACTIONS ON" if dispatcher.enabled else "DRY RUN"
            lines = [
                (f"Gesture: {stable_label or '-'}", (255, 255, 255)),
                (f"Raw: {raw_label or '-'}  {confidence:0.2f}", (200, 200, 200)),
                (f"Min conf {threshold:0.2f}   FPS {fps:4.1f}", (200, 200, 200)),
                (f"{mode}   hands {len(hands)}",
                 (80, 220, 120) if dispatcher.enabled else (60, 200, 255)),
            ]
            if last_fired_action and now - dispatcher.last_action_at < 2.0:
                lines.append((f"Triggered: {last_fired_action}", (60, 120, 255)))
            lines.append(("Q quit | A toggle actions | S snapshot", (170, 170, 170)))
            draw_text_panel(frame, lines)

            if now < fired_flash_until:
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 220, 120), 4)

            cv2.imshow("Hand Gesture Recognition", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("a"):
                dispatcher.enabled = not dispatcher.enabled
                if dispatcher.enabled and dispatcher._gui is None:
                    dispatcher = ActionDispatcher(enabled=True)
                print(f"[toggle] actions {'ON' if dispatcher.enabled else 'OFF'}")
            if key == ord("s"):
                snap_dir.mkdir(parents=True, exist_ok=True)
                path = snap_dir / f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(str(path), frame)
                print(f"[snapshot] {path}")

    except KeyboardInterrupt:
        print("\n[interrupt] exiting.")
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
