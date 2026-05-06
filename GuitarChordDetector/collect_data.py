#!/usr/bin/env python3
# collect_data.py
# Scans every video in training_videos/, runs MediaPipe hand detection,
# and extracts NORMALISED landmark features into a labeled CSV file.
#
# Usage:
#   python3 collect_data.py
#
# Output:
#   training_data.csv  — one row per good frame, columns = 63 features + label

import cv2
import csv
import sys
import numpy as np
from pathlib import Path

# Bootstrap: make sure the project modules are importable
sys.path.insert(0, str(Path(__file__).parent))
from hand_detector import HandDetector, LM
from config import MOTION_THRESHOLD

# ── Settings ───────────────────────────────────────────────────────────────────
TRAINING_DIR   = Path("training_videos")   # folder with chord-labelled MP4s
OUTPUT_CSV     = Path("training_data.csv")
SAMPLES_PER_VIDEO = 120    # max landmark frames to extract per video
                           # (spread evenly across the video duration)
MIN_VELOCITY_STILL = 0.008 # only keep frames where hand is very still
                           # (tighter than the runtime threshold — training
                           #  data should be clean, held chord shapes only)


# ── Feature extraction ─────────────────────────────────────────────────────────

def normalise_landmarks(landmarks_norm: list) -> np.ndarray:
    """
    Convert 21 raw (x,y,z) landmarks into a 63-dim feature vector that is:
      • Translation-invariant  — wrist moved to origin
      • Scale-invariant        — divided by wrist→middle-MCP distance

    This means the model learns SHAPE, not position in frame.
    A C chord filmed close-up and far away will produce similar features.
    """
    lms = np.array(landmarks_norm, dtype=float)   # (21, 3)

    # Translate: put wrist at origin
    wrist = lms[LM.WRIST]
    lms  -= wrist

    # Scale: normalise by wrist-to-middle-MCP distance (hand size proxy)
    ref = np.linalg.norm(lms[LM.MIDDLE_MCP])
    if ref < 1e-6:
        return None   # degenerate detection, skip
    lms /= ref

    return lms.flatten()   # shape (63,)


def feature_columns() -> list:
    """Return the 63 column names for the CSV header."""
    cols = []
    for i in range(21):
        cols += [f"lm{i}_x", f"lm{i}_y", f"lm{i}_z"]
    return cols


# ── Per-video extraction ───────────────────────────────────────────────────────

def extract_from_video(video_path: Path, chord_label: str, detector: HandDetector) -> list:
    """
    Run MediaPipe on `video_path`, collect SAMPLES_PER_VIDEO good frames,
    and return a list of feature-vector dicts with the chord label attached.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  [WARN] Could not open {video_path.name}, skipping.")
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # Sample frames spread across the whole video
    sample_every = max(1, total_frames // (SAMPLES_PER_VIDEO * 3))

    rows = []
    frame_idx = 0

    print(f"  {chord_label:4}  {video_path.name}  "
          f"({total_frames} frames @ {fps:.1f}fps)")

    while cap.isOpened() and len(rows) < SAMPLES_PER_VIDEO:
        ret, frame = cap.read()
        if not ret:
            break

        # Only process every Nth frame to get spread across the video
        if frame_idx % sample_every != 0:
            frame_idx += 1
            continue

        hand_data = detector.detect(frame, frame_idx, fps)

        if hand_data is None:
            frame_idx += 1
            continue

        # Skip frames where hand is still moving (chord not fully formed)
        if hand_data.velocity > MIN_VELOCITY_STILL:
            frame_idx += 1
            continue

        features = normalise_landmarks(hand_data.landmarks_norm)
        if features is None:
            frame_idx += 1
            continue

        rows.append({
            "label":    chord_label,
            "source":   video_path.name,
            "frame":    frame_idx,
            "velocity": f"{hand_data.velocity:.4f}",
            **{col: f"{val:.6f}"
               for col, val in zip(feature_columns(), features)},
        })

        frame_idx += 1

    cap.release()
    print(f"         → collected {len(rows)} samples")
    return rows


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    if not TRAINING_DIR.exists():
        print(f"[ERROR] {TRAINING_DIR}/ not found.")
        print("  Run ./download_training_data.sh first.")
        sys.exit(1)

    # Find all MP4s in training_videos/ — filename (without extension) = chord label
    videos = sorted(TRAINING_DIR.glob("*.mp4"))
    if not videos:
        print(f"[ERROR] No .mp4 files found in {TRAINING_DIR}/")
        sys.exit(1)

    print(f"\nFound {len(videos)} training videos:\n")

    all_rows = []

    with HandDetector() as detector:
        for video_path in videos:
            chord_label = video_path.stem   # e.g. "Am", "G", "C"
            rows = extract_from_video(video_path, chord_label, detector)
            all_rows.extend(rows)

    if not all_rows:
        print("\n[ERROR] No usable frames extracted. "
              "Check that MediaPipe can detect hands in your videos.")
        sys.exit(1)

    # Write CSV
    cols = ["label", "source", "frame", "velocity"] + feature_columns()
    with OUTPUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(all_rows)

    # Summary
    print(f"\n{'─'*50}")
    print(f"Saved {len(all_rows)} samples → {OUTPUT_CSV}\n")

    from collections import Counter
    counts = Counter(r["label"] for r in all_rows)
    for chord, n in sorted(counts.items()):
        bar = "█" * (n // 2)
        print(f"  {chord:4}  {n:3} samples  {bar}")
    print()


if __name__ == "__main__":
    main()
