"""Offline checks for the recognition pipeline - no webcam, no downloads.

Exercises the parts that can be verified without a camera: feature
normalization, the majority-vote smoother, the debounce trigger, and the
trained classifier (if one has been built).

    python tests/smoke_test.py

Exit code 0 means every check passed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from utils import (  # noqa: E402
    NUM_FEATURES,
    CooldownTrigger,
    MajorityVoteSmoother,
    load_config,
    normalize_landmarks,
)


def check_normalization() -> bool:
    """Translation and scale must not change the feature vector."""
    rng = np.random.default_rng(0)
    hand = rng.normal(0.0, 0.1, size=(21, 3)).astype(np.float32)
    base = normalize_landmarks(hand)

    moved = hand + np.array([3.0, -2.0, 0.5], dtype=np.float32)
    scaled = hand * 7.5

    ok_shape = base.shape == (NUM_FEATURES,)
    ok_move = np.allclose(base, normalize_landmarks(moved), atol=1e-5)
    ok_scale = np.allclose(base, normalize_landmarks(scaled), atol=1e-5)
    ok_centered = np.allclose(base[:3], 0.0, atol=1e-5)
    passed = ok_shape and ok_move and ok_scale and ok_centered
    print("[normalize] shape %s, translation-invariant %s, scale-invariant %s (%s)"
          % (ok_shape, ok_move, ok_scale, "OK" if passed else "FAIL"))
    return passed


def check_smoother() -> bool:
    """A single stray frame must not change the majority label."""
    smoother = MajorityVoteSmoother(window=5)
    result = None
    for label in ["Peace", "Fist", "Peace", "Peace", "Peace"]:
        result = smoother.update(label)
    ok = result == "Peace"
    print("[smoother] 5-frame majority vote -> %s (%s)" % (result, "OK" if ok else "FAIL"))
    return ok


def check_trigger() -> bool:
    """One held gesture fires exactly once, not once per frame."""
    trig = CooldownTrigger(cooldown_s=0.8, release_frames=3)
    fires = sum(trig.update("Peace", t) for t in np.arange(0.0, 0.5, 0.033))
    ok = fires == 1
    print("[trigger] one 0.5s hold fired %d time(s) (%s)" % (fires, "OK" if ok else "FAIL"))
    return ok


def check_classifier() -> "bool | None":
    """If a model exists, confirm it loads and predicts on synthetic hands."""
    from synthetic_data import _GESTURE_POSE, build_hand

    model_path = ROOT / "models" / "gesture_classifier.pkl"
    if not model_path.exists():
        print("[classifier] skipped - no trained model (run train_model.py first)")
        return None

    import joblib

    bundle = joblib.load(model_path)
    model = bundle["model"]
    names = {int(k): v for k, v in bundle["class_names"].items()}
    print("[classifier] %s | classes %s" % (bundle.get("model_type"), sorted(names.values())))

    rng = np.random.default_rng(1)
    hits = 0
    for gesture in _GESTURE_POSE:
        feats = normalize_landmarks(build_hand(gesture, rng)).reshape(1, -1)
        best = int(np.argmax(model.predict_proba(feats)[0]))
        predicted = names.get(int(model.classes_[best]), "?")
        hits += predicted == gesture
        print("  %-11s -> %s" % (gesture, predicted))
    ok = hits == len(_GESTURE_POSE)
    print("[classifier] %d/%d synthetic poses predicted correctly (%s)"
          % (hits, len(_GESTURE_POSE), "OK" if ok else "FAIL"))
    return ok


def main() -> int:
    load_config(ROOT / "config.json")

    results = [check_normalization(), check_smoother(), check_trigger()]
    classifier = check_classifier()
    if classifier is not None:
        results.append(classifier)

    passed = all(results)
    print("\n[result] %s" % ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())