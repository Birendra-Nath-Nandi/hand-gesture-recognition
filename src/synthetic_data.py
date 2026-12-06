"""Generate synthetic landmark data so the pipeline can be tested without a camera.

This is a *smoke-test utility*, not a substitute for real recordings: it builds
plausible 21-point hands for the gestures in config.json, applies small random
rotations (roll + yaw), scaling and translation, and writes the same CSV format
that src/collect_data.py produces.

    python src/synthetic_data.py --samples 300
    python src/train_model.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import load_config, normalize_landmarks, write_gesture_labels  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# Canonical open right hand in a wrist-relative frame (x right, y up, z forward).
_THUMB = np.array([0.55, 0.45, 0.55]) / np.linalg.norm([0.55, 0.45, 0.55])
_FINGERS = {
    "index": (np.array([-0.33, 0.36, 0.0]), np.array([0.0, 1.0, 0.0]), [0.34, 0.21, 0.17]),
    "middle": (np.array([-0.10, 0.39, 0.0]), np.array([0.0, 1.0, 0.0]), [0.36, 0.23, 0.18]),
    "ring": (np.array([0.13, 0.37, 0.0]), np.array([0.0, 1.0, 0.0]), [0.34, 0.21, 0.17]),
    "pinky": (np.array([0.34, 0.32, 0.0]), np.array([0.05, 1.0, 0.0]), [0.27, 0.17, 0.15]),
}
_THUMB_LENGTHS = [0.30, 0.26, 0.21]

# 1.0 = fully extended finger, 0.0 = folded into the palm.
_GESTURE_POSE = {
    "Open_Palm": {"index": 1.0, "middle": 1.0, "ring": 1.0, "pinky": 1.0, "thumb": 1.0},
    "Fist": {"index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0, "thumb": 0.0},
    "Peace": {"index": 1.0, "middle": 1.0, "ring": 0.0, "pinky": 0.0, "thumb": 0.0},
    "Thumbs_Up": {"index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0, "thumb": 1.0},
    "Pointing": {"index": 1.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0, "thumb": 0.0},
}


def curl_chain(start, direction, lengths, extension: float) -> np.ndarray:
    """Build a finger chain whose joints curl progressively as extension drops."""
    pts = [np.asarray(start, dtype=float)]
    cur = pts[0].copy()
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    for i, seg_len in enumerate(lengths):
        fold = (1.0 - extension) * (0.9 if i == 0 else 1.6)
        ang = min(fold, np.pi)
        axis = np.cross(d, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(axis) < 1e-6:
            axis = np.array([1.0, 0.0, 0.0])
        axis = axis / np.linalg.norm(axis)
        c, s = np.cos(ang), np.sin(ang)
        d = d * c + np.cross(axis, d) * s + axis * np.dot(axis, d) * (1 - c)
        d = d / np.linalg.norm(d)
        cur = cur + d * seg_len
        pts.append(cur.copy())
    return np.array(pts)


def build_hand(gesture: str, rng: np.random.Generator) -> np.ndarray:
    """Return 21 (x, y, z) landmarks in normalized [0, 1] image space."""
    pose = _GESTURE_POSE[gesture]
    lm = np.zeros((21, 3), dtype=np.float64)

    thumb_dir = _THUMB.copy()
    if pose["thumb"] < 0.5:
        thumb_dir = np.array([-0.1, 0.4, 0.9])
        thumb_dir = thumb_dir / np.linalg.norm(thumb_dir)
    thumb_cmc = np.array([-0.10, 0.03, 0.0])
    # landmarks 1..4 = CMC base + the three thumb segments
    thumb_pts = curl_chain(thumb_cmc, thumb_dir, _THUMB_LENGTHS, pose["thumb"])
    lm[1:5] = thumb_pts[0:4]

    for finger, base_index in (("index", 5), ("middle", 9), ("ring", 13), ("pinky", 17)):
        start, direction, lengths = _FINGERS[finger]
        # landmarks base..base+3 = MCP + PIP + DIP + TIP
        chain = curl_chain(start, direction, lengths, pose[finger])
        lm[base_index : base_index + 4] = chain[0:4]

    lm = lm * rng.uniform(0.75, 1.3)
    roll = rng.uniform(-0.35, 0.35)
    yaw = rng.uniform(-0.6, 0.6)
    cro, sro = np.cos(roll), np.sin(roll)
    cya, sya = np.cos(yaw), np.sin(yaw)
    rot = np.array([[cya, 0.0, sya], [0.0, 1.0, 0.0], [-sya, 0.0, cya]]) @ np.array(
        [[cro, -sro, 0.0], [sro, cro, 0.0], [0.0, 0.0, 1.0]]
    )
    lm = lm @ rot.T
    lm = lm + rng.normal(0, 0.008, size=lm.shape)
    lm = lm + rng.uniform(-0.3, 0.3, size=3)
    return lm.astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic gesture landmark data.")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "synthetic_landmarks.csv")
    parser.add_argument("--samples", type=int, default=250, help="samples per gesture")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    cfg = load_config(args.config)
    rng = np.random.default_rng(args.seed)

    rows = []
    for cid, meta in sorted(cfg["gestures"].items(), key=lambda kv: int(kv[0])):
        name = meta["name"]
        if name not in _GESTURE_POSE:
            print(f"[skip] no synthetic pose defined for '{name}'")
            continue
        for _ in range(args.samples):
            feats = normalize_landmarks(build_hand(name, rng))
            row = {f"f{i}": float(v) for i, v in enumerate(feats)}
            row["label"] = int(cid)
            row["gesture"] = name
            rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        print("[error] no gestures matched the synthetic poses.")
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    write_gesture_labels(cfg, ROOT / "data" / "gesture_labels.json")
    print(f"[save] {len(df)} rows -> {args.output}")
    print(df["gesture"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
