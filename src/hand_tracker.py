"""Thin wrapper around the MediaPipe Tasks HandLandmarker (v1.x API).

MediaPipe 1.x removed the legacy ``mp.solutions.hands`` API in favour of the
``mp.tasks.vision`` API, which needs a downloadable ``.task`` model bundle.
This module keeps that detail in one place so the rest of the project only
deals with plain numpy landmark arrays.
"""

from __future__ import annotations

import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path("models/hand_landmarker.task")


@dataclass
class HandResult:
    """One detected hand: 21 (x, y, z) landmarks normalized to [0, 1]."""

    landmarks: np.ndarray  # shape (21, 3), float32
    handedness: str        # "Left" or "Right"
    score: float


def ensure_model(path: Path = DEFAULT_MODEL_PATH, url: str = MODEL_URL) -> Path:
    """Download the hand landmarker model bundle if it is not on disk yet."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[models] downloading hand landmarker -> {path}")
    tmp = path.with_suffix(".download")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    except Exception as exc:  # pragma: no cover - network dependent
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download the MediaPipe model from {url}: {exc}\n"
            f"Download hand_landmarker.task manually and place it at {path}."
        ) from exc
    print(f"[models] saved {path.stat().st_size / 1e6:.1f} MB")
    return path


class HandTracker:
    """Detect up to ``num_hands`` hands per frame in VIDEO mode."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH, num_hands: int = 1,
                 detection_confidence: float = 0.7, tracking_confidence: float = 0.6) -> None:
        import mediapipe as mp

        model_path = ensure_model(model_path)
        self._mp = mp
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._last_ts_ms = -1

    def _next_timestamp(self) -> int:
        """MediaPipe VIDEO mode requires strictly increasing timestamps."""
        import time

        ts = int(time.perf_counter() * 1000)
        if ts <= self._last_ts_ms:
            ts = self._last_ts_ms + 1
        self._last_ts_ms = ts
        return ts

    def detect(self, rgb_frame: np.ndarray) -> List[HandResult]:
        """Run landmark detection on an RGB uint8 frame."""
        mp = self._mp
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame))
        result = self._landmarker.detect_for_video(image, self._next_timestamp())

        hands: List[HandResult] = []
        for idx, landmarks in enumerate(result.hand_landmarks):
            pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
            handedness, score = "Right", 0.0
            if idx < len(result.handedness) and result.handedness[idx]:
                cat = result.handedness[idx][0]
                handedness, score = cat.category_name or "Right", float(cat.score)
            hands.append(HandResult(landmarks=pts, handedness=handedness, score=score))
        return hands

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:  # pragma: no cover - defensive
            pass

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def open_camera(index: int = 0, width: int = 640, height: int = 480, warmup: int = 5):
    """Open a webcam with the requested resolution, or raise a clear error."""
    import cv2

    # On Windows, Media Foundation (MSMF) delivers the camera's native 30 FPS,
    # while DirectShow often stalls at 15 FPS on the same hardware (measured on
    # an Intel laptop webcam). Try MSMF first, then fall back to DirectShow.
    #
    # Each attempt must be fully released before the next one opens: webcams are
    # exclusive-access devices, and a leaked handle makes every later open fail.
    backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]

    cap = None
    for backend in backends:
        candidate = cv2.VideoCapture(index, backend)
        try:
            if candidate.isOpened():
                ok, frame = candidate.read()
                if ok and frame is not None:
                    cap = candidate
                    break
        except Exception:
            pass
        candidate.release()

    if cap is None:
        raise RuntimeError(f"Could not open webcam index {index}. Is it in use by another app?")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    for _ in range(warmup):  # first frames are often dark while auto-exposure settles
        cap.read()
    return cap