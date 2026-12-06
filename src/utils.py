"""Shared helpers: landmark normalization, temporal smoothing, and HUD drawing."""

from __future__ import annotations

import json
from collections import Counter, deque
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Dataset constants
# ---------------------------------------------------------------------------

NUM_LANDMARKS = 21
NUM_FEATURES = NUM_LANDMARKS * 3  # 63

# MediaPipe hand skeleton topology (index pairs into the 21 landmarks).
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                  # palm base
)


def normalize_landmarks(landmarks: Sequence[Sequence[float]]) -> np.ndarray:
    """Convert 21 (x, y, z) landmarks into a position/scale invariant 63-vector.

    The wrist (landmark 0) becomes the origin and every coordinate is divided by
    the largest wrist distance, so the same gesture yields nearly the same vector
    regardless of where the hand sits in frame or how far it is from the camera.
    """
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (NUM_LANDMARKS, 3):
        raise ValueError(f"expected landmarks of shape (21, 3), got {pts.shape}")

    centered = pts - pts[0]
    scale = float(np.max(np.linalg.norm(centered, axis=1)))
    if scale < 1e-6:
        # Degenerate input (all points collapsed); return zeros rather than NaN.
        return np.zeros(NUM_FEATURES, dtype=np.float32)

    return (centered / scale).reshape(NUM_FEATURES)


class MajorityVoteSmoother:
    """Temporal stabilizer: reports the most common label in a sliding window.

    Single-frame predictions flicker between neighbouring classes; requiring a
    majority over the last ``window`` predictions removes most of that jitter.
    """

    def __init__(self, window: int = 5) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        self._history: deque = deque(maxlen=window)

    def update(self, label: Optional[str]) -> Optional[str]:
        """Add a prediction (``None`` = no confident hand) and return the winner."""
        self._history.append(label)
        if not self._history:
            return None
        label, count = Counter(self._history).most_common(1)[0]
        # Ignore "no hand" votes unless they dominate the window.
        if label is None and count <= len(self._history) // 2:
            others = [(c, l) for l, c in Counter(self._history).items() if l is not None]
            if others:
                return max(others)[1]
        return label

    def reset(self) -> None:
        self._history.clear()


class CooldownTrigger:
    """Debounces repeated actions for the same gesture.

    A held gesture fires once, then stays locked until it has been released for
    ``release_frames`` frames *and* the cooldown has elapsed. This prevents a
    single pose from spamming keyboard shortcuts.
    """

    def __init__(self, cooldown_s: float = 0.8, release_frames: int = 5) -> None:
        self.cooldown_s = cooldown_s
        self.release_frames = release_frames
        self._last_fire = float("-inf")
        self._armed: Optional[str] = None
        self._absent = 0

    def update(self, label: Optional[str], now: float) -> bool:
        """Return True exactly once per confirmed gesture hold."""
        if label is None:
            self._absent += 1
            if self._absent >= self.release_frames:
                self._armed = None
            return False

        self._absent = 0
        if label == self._armed:
            return False
        if now - self._last_fire < self.cooldown_s:
            return False

        self._armed = label
        self._last_fire = now
        return True


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def draw_hand_skeleton(frame, landmarks_px: Iterable[Tuple[int, int, int]],
                       connections: Sequence[Tuple[int, int]] = HAND_CONNECTIONS) -> None:
    """Draw the 21-point skeleton onto a BGR frame in place."""
    import cv2

    pts = list(landmarks_px)
    if len(pts) != NUM_LANDMARKS:
        return
    for a, b in connections:
        cv2.line(frame, pts[a][:2], pts[b][:2], (0, 200, 255), 2, cv2.LINE_AA)
    for i, (x, y, _) in enumerate(pts):
        color = (0, 0, 255) if i in (4, 8, 12, 16, 20) else (255, 255, 255)
        cv2.circle(frame, (x, y), 5 if i in (4, 8, 12, 16, 20) else 3, color, -1, cv2.LINE_AA)


def draw_text_panel(frame, lines: Sequence[Tuple[str, Tuple[int, int, int]]],
                    origin: Tuple[int, int] = (10, 26), line_height: int = 26) -> None:
    """Draw left-aligned coloured text lines with an outline for readability."""
    import cv2

    x0, y0 = origin
    for i, (text, color) in enumerate(lines):
        pos = (x0, y0 + i * line_height)
        cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 1, cv2.LINE_AA)


def draw_progress_bar(frame, fraction: float, origin: Tuple[int, int], size: Tuple[int, int],
                      color: Tuple[int, int, int] = (80, 220, 120)) -> None:
    """Draw a horizontal progress bar (used for per-gesture recording progress)."""
    import cv2

    x, y = origin
    w, h = size
    fraction = max(0.0, min(1.0, fraction))
    cv2.rectangle(frame, (x, y), (x + w, y + h), (70, 70, 70), 1)
    if fraction > 0:
        cv2.rectangle(frame, (x, y), (x + int(w * fraction), y + h), color, -1)


def landmarks_to_pixels(landmarks: Sequence[Sequence[float]], width: int, height: int,
                        depth_scale: float = 1.0) -> List[Tuple[int, int, int]]:
    """Project normalized (x, y, z) landmarks onto pixel coordinates."""
    return [
        (int(np.clip(x, 0, 1) * width), int(np.clip(y, 0, 1) * height), int(z * width * depth_scale))
        for x, y, z in landmarks
    ]


# ---------------------------------------------------------------------------
# Config / label persistence
# ---------------------------------------------------------------------------

def load_config(path: Path) -> dict:
    """Load the project config, or return sensible defaults if it is missing."""
    defaults = {
        "gestures": {
            "0": {"name": "Open_Palm", "action": "play_pause"},
            "1": {"name": "Fist", "action": "mute"},
            "2": {"name": "Peace", "action": "next_track"},
            "3": {"name": "Thumbs_Up", "action": "volume_up"},
            "4": {"name": "Pointing", "action": "prev_track"},
        },
        "camera": {"width": 640, "height": 480},
        "inference": {"confidence_threshold": 0.80, "smoothing_window": 5, "cooldown_s": 0.8},
    }
    if not path.exists():
        return defaults
    with path.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    defaults.update(cfg)
    return defaults


def write_gesture_labels(cfg: dict, path: Path) -> None:
    """Persist the class-id -> gesture-name mapping next to the dataset."""
    labels = {cid: meta["name"] for cid, meta in sorted(cfg["gestures"].items(), key=lambda kv: int(kv[0]))}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(labels, fh, indent=2)


def read_gesture_labels(path: Path) -> dict:
    """Read the class-id -> gesture-name mapping saved by the collector."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)