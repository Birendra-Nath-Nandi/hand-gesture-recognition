"""Train the gesture classifier from data/raw_landmarks.csv.

Usage:
    python src/train_model.py
    python src/train_model.py --model mlp       # RandomForest (default) or MLP
    python src/train_model.py --augment         # add mirrored-landmark samples

Outputs:
    models/gesture_classifier.pkl   trained sklearn model + metadata
    models/evaluation.txt           accuracy, per-class report, confusion matrix
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import NUM_FEATURES  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def feature_columns() -> list[str]:
    return [f"f{i}" for i in range(NUM_FEATURES)]


def mirror_landmarks(X: np.ndarray) -> np.ndarray:
    """Return the left-right flipped version of each 63-vector.

    Mirroring x means negating even indices; MediaPipe reports a consistent
    handedness-independent coordinate frame, so a simple x negation is enough.
    MediaPipe's x axis is image-relative, so a mirrored hand has -x.
    """
    out = X.copy()
    out[:, 0::3] *= -1.0
    return out


def augment(X: np.ndarray, y: np.ndarray, seed: int = 0):
    """Add mirrored copies plus small Gaussian jitter to improve robustness."""
    rng = np.random.default_rng(seed)
    mirrored = mirror_landmarks(X)
    jitter = X + rng.normal(0, 0.01, size=X.shape).astype(np.float32)
    X_aug = np.vstack([X, mirrored, jitter])
    y_aug = np.concatenate([y, y, y])
    return X_aug, y_aug


def build_model(kind: str, seed: int) -> Pipeline:
    if kind == "rf":
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=None, min_samples_leaf=2, n_jobs=-1, random_state=seed
        )
    elif kind == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=1500, early_stopping=True, random_state=seed
        )
    elif kind == "svm":
        from sklearn.svm import SVC

        clf = SVC(C=10, gamma="scale", probability=True, random_state=seed)
    else:
        raise ValueError(f"unknown model kind: {kind}")
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a hand gesture classifier.")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "raw_landmarks.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "gesture_classifier.pkl")
    parser.add_argument("--model", choices=["rf", "mlp", "svm"], default="rf")
    parser.add_argument("--augment", action="store_true", help="add mirrored + jittered samples")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.data.exists():
        print(f"[error] dataset not found: {args.data}\nRun src/collect_data.py first.")
        return 1

    df = pd.read_csv(args.data)
    missing = [c for c in feature_columns() if c not in df.columns]
    if missing:
        print(f"[error] dataset is missing {len(missing)} feature columns (expected f0..f{63 - 1})")
        return 1

    df = df.dropna(subset=["label"])
    counts = df["label"].value_counts().sort_index()
    print("[data] samples per class:")
    print(counts.to_string())
    if counts.min() < 30:
        print("[warn] some classes have fewer than 30 samples; accuracy will be unreliable.")
    if counts.size < 2:
        print("[error] need at least two gesture classes to train.")
        return 1

    X = df[feature_columns()].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=int)
    names = (
        df.groupby("label")["gesture"].first().to_dict() if "gesture" in df.columns else {}
    )

    if args.augment:
        X, y = augment(X, y, seed=args.seed)
        print(f"[augment] training set expanded to {len(X)} samples")

    stratify = y if np.bincount(y).min() >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=args.seed, stratify=stratify
    )

    model = build_model(args.model, args.seed)
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)

    acc = accuracy_score(y_te, y_pred)
    class_ids = sorted(np.unique(y))
    target_names = [f"{cid}:{names.get(cid, 'gesture')}" for cid in class_ids]

    report = classification_report(
        y_te, y_pred, labels=class_ids, target_names=target_names, digits=4, zero_division=0
    )
    cm = confusion_matrix(y_te, y_pred, labels=class_ids)

    print(f"\n[result] held-out accuracy: {acc * 100:.2f}%  ({len(y_te)} test samples)")
    print("\n" + report)
    print("[confusion matrix] rows = true, cols = predicted")
    header = "".join(f"{cid:>6}" for cid in class_ids)
    print(f"{'':>18}{header}")
    for cid, row in zip(class_ids, cm):
        print(f"{target_names[class_ids.index(cid)]:>18}" + "".join(f"{v:>6}" for v in row))

    if acc < 0.97:
        print(f"\n[warn] accuracy {acc:.2%} is below the 97% target; record more varied samples.")

    # Cross-validation gives a more trustworthy estimate on small datasets.
    if counts.min() >= 5:
        cv = cross_val_score(build_model(args.model, args.seed), X, y, cv=5, n_jobs=-1)
        print(f"\n[5-fold CV] {cv.mean() * 100:.2f}% +/- {cv.std() * 100:.2f}%")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "classes": class_ids,
        "class_names": {int(c): names.get(c, f"class_{c}") for c in class_ids},
        "model_type": args.model,
        "accuracy": float(acc),
        "feature_columns": feature_columns(),
    }
    joblib.dump(bundle, args.out)
    print(f"\n[saved] model -> {args.out}")

    eval_path = args.out.parent / "evaluation.txt"
    eval_path.write_text(
        f"model: {args.model}\naccuracy: {acc:.4f}\n\n{report}\nconfusion matrix:\n{cm}\n",
        encoding="utf-8",
    )
    print(f"[saved] evaluation -> {eval_path}")

    labels_path = ROOT / "data" / "gesture_labels.json"
    if names:
        labels_path.parent.mkdir(parents=True, exist_ok=True)
        labels_path.write_text(
            json.dumps({str(int(c)): names[c] for c in class_ids}, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
