#!/usr/bin/env python3
# train_model.py
# Trains a chord classifier on the landmarks CSV produced by collect_data.py.
# Tries three models, picks the best one, and saves it as chord_model.pkl.
#
# Usage:
#   python3 train_model.py
#
# Output:
#   chord_model.pkl   — trained classifier (loaded at runtime by chord_mapper.py)
#   label_classes.txt — one class name per line, in model order

import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

from sklearn.ensemble         import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm              import SVC
from sklearn.preprocessing    import LabelEncoder
from sklearn.model_selection  import StratifiedKFold, cross_val_score
from sklearn.metrics          import classification_report, confusion_matrix
from sklearn.pipeline         import Pipeline
from sklearn.preprocessing    import StandardScaler

MODEL_PATH   = Path("chord_model.pkl")
CLASSES_PATH = Path("label_classes.txt")
DATA_PATH    = Path("training_data.csv")

FEATURE_COLS = [f"lm{i}_{ax}" for i in range(21) for ax in ("x", "y", "z")]


# ── Load data ──────────────────────────────────────────────────────────────────

def load_data():
    if not DATA_PATH.exists():
        print(f"[ERROR] {DATA_PATH} not found. Run collect_data.py first.")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} samples from {DATA_PATH}\n")

    counts = Counter(df["label"])
    print("Class distribution:")
    for chord, n in sorted(counts.items()):
        bar = "█" * (n // 2)
        print(f"  {chord:4}  {n:3} samples  {bar}")
    print()

    X = df[FEATURE_COLS].values.astype(float)
    y = df["label"].values
    return X, y


# ── Model candidates ───────────────────────────────────────────────────────────

def build_candidates():
    """Three lightweight classifiers — all work well with small datasets."""
    return {
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    RandomForestClassifier(
                n_estimators=200,
                max_depth=None,
                min_samples_leaf=2,
                random_state=42,
            )),
        ]),
        "GradientBoosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=0.1,
                max_depth=4,
                random_state=42,
            )),
        ]),
        "SVM_RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    SVC(
                kernel="rbf",
                C=10,
                gamma="scale",
                probability=True,
                random_state=42,
            )),
        ]),
    }


# ── Cross-validation ───────────────────────────────────────────────────────────

def evaluate_candidates(candidates: dict, X, y) -> str:
    """
    5-fold stratified CV on each candidate.
    Returns the name of the best-performing model.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_name  = None
    best_score = -1.0

    print("Cross-validation results (5-fold):")
    print(f"  {'Model':<22}  {'Mean Acc':>9}  {'Std':>6}")
    print(f"  {'─'*22}  {'─'*9}  {'─'*6}")

    for name, pipeline in candidates.items():
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")
        mean, std = scores.mean(), scores.std()
        print(f"  {name:<22}  {mean*100:>8.2f}%  ±{std*100:.2f}%")
        if mean > best_score:
            best_score = mean
            best_name  = name

    print(f"\n  ✓ Best model: {best_name}  ({best_score*100:.2f}% CV accuracy)\n")
    return best_name


# ── Final training & evaluation ────────────────────────────────────────────────

def train_final(model, X, y, label_encoder):
    """Train on all data and print a full classification report."""
    model.fit(X, y)

    y_pred = model.predict(X)
    classes = label_encoder.classes_

    print("Training-set classification report (sanity check):")
    print(classification_report(y, y_pred, target_names=classes))

    print("Confusion matrix (rows=true, cols=predicted):")
    cm = confusion_matrix(y, y_pred, labels=classes)
    # Pretty-print the confusion matrix
    col_w = max(len(c) for c in classes) + 2
    header = " " * col_w + "".join(f"{c:>{col_w}}" for c in classes)
    print("  " + header)
    for i, row_label in enumerate(classes):
        row = f"  {row_label:<{col_w}}" + "".join(f"{cm[i,j]:>{col_w}}" for j in range(len(classes)))
        print(row)
    print()


# ── Save ───────────────────────────────────────────────────────────────────────

def save_model(model, label_encoder):
    with MODEL_PATH.open("wb") as f:
        pickle.dump({"model": model, "classes": label_encoder.classes_}, f)
    CLASSES_PATH.write_text("\n".join(label_encoder.classes_))
    print(f"✓ Model saved  → {MODEL_PATH}")
    print(f"✓ Classes saved→ {CLASSES_PATH}")
    print(f"  Classes: {list(label_encoder.classes_)}\n")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  Guitar Chord Classifier — Training")
    print("=" * 55 + "\n")

    X, y = load_data()

    # Encode string labels to integers (sklearn requirement)
    le = LabelEncoder()
    le.fit(y)

    # Check we have enough data for CV
    min_samples = min(Counter(y).values())
    if min_samples < 5:
        print(f"[WARN] Some chords have only {min_samples} samples — "
              "CV may be unreliable. Collect more data if accuracy is low.")

    candidates = build_candidates()
    best_name  = evaluate_candidates(candidates, X, y)
    best_model = candidates[best_name]

    train_final(best_model, X, y, le)
    save_model(best_model, le)

    print("Done! Run the pipeline normally — chord_mapper.py will")
    print("automatically use the trained model instead of the rule-based one.\n")


if __name__ == "__main__":
    main()
