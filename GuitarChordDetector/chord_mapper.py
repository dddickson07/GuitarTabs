# chord_mapper.py
# Loads the trained ML model (chord_model.pkl) if available.
# Falls back to the rule-based spatial scorer if the model hasn't been trained yet.
# Phase 3: Maps MediaPipe hand landmark data to a guitar chord name.
#
# Strategy (two-stage):
#   1. PATTERN FILTER  — which fingers are pressed vs raised narrows the
#      candidate list to 1–3 chords instantly.
#   2. SPATIAL SCORER  — for candidates with identical finger patterns
#      (Am / E / A / D / C all use index+middle+ring), normalised geometric
#      features of the fingertips break the tie.
#
# Honesty note: perfectly distinguishing Am/E/A/D/C from landmarks alone on
# a side-view video is hard without fretboard reference points. The spatial
# scorer gives a best-effort result and attaches a confidence score so the
# caller can decide whether to trust it. Accuracy improves significantly if
# you film straight-on from the front of the fretboard.

import pickle
import numpy as np
from collections import deque
from pathlib import Path
from typing import Optional

from config import CHORD_STABILITY_FRAMES, MOTION_THRESHOLD
from hand_detector import HandData, LM

# ── ML model (loaded once at import time if available) ────────────────────────
_MODEL_PATH = Path(__file__).parent / "chord_model.pkl"
_ml_model   = None
_ml_classes = None

def _load_ml_model():
    global _ml_model, _ml_classes
    if _MODEL_PATH.exists():
        with _MODEL_PATH.open("rb") as f:
            bundle = pickle.load(f)
        _ml_model   = bundle["model"]
        _ml_classes = bundle["classes"]
        print(f"  [ChordMapper] Loaded trained model  "
              f"(chords: {list(_ml_classes)})")
    else:
        print("  [ChordMapper] No trained model found — using rule-based fallback.")
        print("                Run collect_data.py + train_model.py to train.")

_load_ml_model()


# ── Chord database ─────────────────────────────────────────────────────────────
#
# Each entry defines:
#   pressed  : fingers that must be DOWN  (curled toward fretboard)
#   raised   : fingers that must be UP    (not pressing)
#   y_spread : expected normalised spread of pressed fingertips along the y-axis
#              relative to the hand's reference length (wrist→middle-MCP).
#              "tight" < 0.25 < "medium" < 0.45 < "spread"
#   centroid_bias : expected horizontal bias of pressed-fingertip centroid
#              relative to wrist. Positive = fingers toward headstock (left
#              on screen for a right-handed player filmed from the front).
#              Used only as a soft hint — camera angle varies too much for
#              this to be a hard constraint.

CHORD_DATABASE = {
    # ── Unique-pattern chords (no spatial disambiguation needed) ────────────
    "Em": {
        "pressed":        ["index", "middle"],
        "raised":         ["ring", "pinky"],
        "y_spread":       "medium",   # two fingers, modest spread
        "centroid_bias":  0.0,
        "notes":          "Open Em — index+middle only",
    },
    "G": {
        "pressed":        ["middle", "ring", "pinky"],
        "raised":         ["index"],
        "y_spread":       "spread",   # three fingers fanning out
        "centroid_bias":  0.2,
        "notes":          "Open G — index free, three fingers down",
    },

    # ── Three-finger group (index + middle + ring, pinky free) ──────────────
    # Ordered roughly tight → spread so the scorer iterates in a sensible order.
    "A": {
        "pressed":        ["index", "middle", "ring"],
        "raised":         ["pinky"],
        "y_spread":       "tight",    # all three fingers bunched on 2nd fret
        "centroid_bias":  0.15,
        "notes":          "Open A — three fingers clustered tightly together",
    },
    "Am": {
        "pressed":        ["index", "middle", "ring"],
        "raised":         ["pinky"],
        "y_spread":       "medium",   # moderate spread, similar to E
        "centroid_bias":  0.05,
        "notes":          "Open Am — moderate spread, lower on neck than E",
    },
    "E": {
        "pressed":        ["index", "middle", "ring"],
        "raised":         ["pinky"],
        "y_spread":       "medium",   # similar to Am; centroid slightly wider
        "centroid_bias":  0.10,
        "notes":          "Open E — moderate spread, fingers fan slightly more than Am",
    },
    "D": {
        "pressed":        ["index", "middle", "ring"],
        "raised":         ["pinky"],
        "y_spread":       "medium_high",
        "centroid_bias":  0.20,
        "notes":          "Open D — triangular spread, fingers higher on neck",
    },
    "C": {
        "pressed":        ["index", "middle", "ring"],
        "raised":         ["pinky"],
        "y_spread":       "spread",   # index at 1st fret, ring at 3rd — very wide
        "centroid_bias":  0.10,
        "notes":          "Open C — widest spread of the three-finger group",
    },
}

# Numeric target for each spread label (normalised, 0–1)
SPREAD_TARGETS = {
    "tight":       0.15,
    "medium":      0.30,
    "medium_high": 0.42,
    "spread":      0.58,
}

# Minimum confidence (0–1) before we commit to reporting a chord name
CONFIDENCE_THRESHOLD = 0.45


# ── Geometry helpers ───────────────────────────────────────────────────────────

def _hand_reference_length(hand_data: HandData) -> float:
    """
    Return the Euclidean distance from WRIST to MIDDLE_MCP as a normalisation
    factor. This scales with how large the hand appears in frame, so all
    derived measurements become camera-distance–independent.
    """
    wrist  = np.array(hand_data.get_lm_px(LM.WRIST)[:2],      dtype=float)
    m_mcp  = np.array(hand_data.get_lm_px(LM.MIDDLE_MCP)[:2], dtype=float)
    length = np.linalg.norm(m_mcp - wrist)
    return max(length, 1.0)   # guard against zero-division


def _pressed_fingertip_coords(hand_data: HandData, pressed: list) -> np.ndarray:
    """
    Return an (N, 2) array of pixel coords for the fingertips that are pressed.
    Maps finger name → landmark index.
    """
    tip_lm = {
        "thumb":  LM.THUMB_TIP,
        "index":  LM.INDEX_TIP,
        "middle": LM.MIDDLE_TIP,
        "ring":   LM.RING_TIP,
        "pinky":  LM.PINKY_TIP,
    }
    coords = [hand_data.get_lm_px(tip_lm[f])[:2] for f in pressed]
    return np.array(coords, dtype=float)


def _spatial_features(hand_data: HandData, pressed: list) -> dict:
    """
    Compute normalised geometric features for the pressed fingertips.

    Returns:
        y_spread_norm   : y-range of tips / hand reference length
        centroid_x_norm : (centroid_x - wrist_x) / hand reference length
    """
    ref   = _hand_reference_length(hand_data)
    tips  = _pressed_fingertip_coords(hand_data, pressed)
    wrist = np.array(hand_data.get_lm_px(LM.WRIST)[:2], dtype=float)

    y_spread_norm   = (tips[:, 1].max() - tips[:, 1].min()) / ref
    centroid_x_norm = (tips[:, 0].mean() - wrist[0]) / ref

    return {
        "y_spread_norm":   y_spread_norm,
        "centroid_x_norm": centroid_x_norm,
    }


# ── Pattern matching ───────────────────────────────────────────────────────────

def _pattern_candidates(finger_states: dict) -> list:
    """
    Return chord names whose pressed/raised pattern matches finger_states.

    Matching rules:
    - Pressed fingers: must ALL be detected as curled (strict — a chord needs
      its core fingers down).
    - Raised fingers: must ALL be raised, EXCEPT we tolerate the PINKY being
      misclassified as curled (MediaPipe often struggles with the smallest
      finger). No tolerance for index/middle/ring being wrong.
    """
    candidates = []
    for chord, template in CHORD_DATABASE.items():
        # Every pressed finger must be detected as curled (False in finger_states)
        pressed_ok = all(
            not finger_states.get(f, True)   # False = curled = pressing
            for f in template["pressed"]
        )

        # Raised fingers must be up, pinky gets one free pass
        raised_ok = True
        for f in template["raised"]:
            is_raised = finger_states.get(f, True)   # True = raised
            if not is_raised:                         # detected as curled (wrong)
                if f == "pinky":
                    pass   # tolerate pinky false-negatives
                else:
                    raised_ok = False
                    break

        if pressed_ok and raised_ok:
            candidates.append(chord)

    return candidates


# ── Spatial scoring ────────────────────────────────────────────────────────────

def _score_candidate(hand_data: HandData, chord: str) -> float:
    """
    Return a confidence score in [0, 1] for how well the spatial geometry of
    the hand matches the expected geometry for `chord`.

    Score = 1.0 means perfect geometric match; 0.0 means completely wrong.
    """
    template = CHORD_DATABASE[chord]
    feats    = _spatial_features(hand_data, template["pressed"])

    # ── y-spread score ─────────────────────────────────────────────────────
    target_spread  = SPREAD_TARGETS[template["y_spread"]]
    actual_spread  = feats["y_spread_norm"]
    # Gaussian-like decay: score falls off as the difference increases
    spread_score   = np.exp(-((actual_spread - target_spread) ** 2) / 0.04)

    # ── centroid bias score ────────────────────────────────────────────────
    target_bias    = template["centroid_bias"]
    actual_bias    = feats["centroid_x_norm"]
    bias_score     = np.exp(-((actual_bias - target_bias) ** 2) / 0.08)

    # Weight spread more heavily — it's the more reliable signal from a side view
    combined = 0.70 * spread_score + 0.30 * bias_score
    return float(combined)


# ── Stability buffer ───────────────────────────────────────────────────────────

class StabilityBuffer:
    """
    Smooths chord detections over a rolling window of frames.
    Returns the chord that appeared most often in the last N frames,
    only if it clears the majority threshold.
    """

    def __init__(self, window: int = CHORD_STABILITY_FRAMES):
        self._window  = window
        self._history = deque(maxlen=window)

    def update(self, chord: Optional[str]) -> Optional[str]:
        self._history.append(chord)
        if len(self._history) < self._window:
            return None  # not enough data yet

        # Count occurrences (ignoring None)
        counts = {}
        for c in self._history:
            if c is not None:
                counts[c] = counts.get(c, 0) + 1

        if not counts:
            return None

        best_chord = max(counts, key=counts.__getitem__)
        best_count = counts[best_chord]

        # Require a clear majority (> 60 % of window frames)
        if best_count / self._window >= 0.60:
            return best_chord
        return None


# ── Public interface ───────────────────────────────────────────────────────────

def _ml_predict(hand_data: HandData) -> Optional[str]:
    """
    Run the trained sklearn model on normalised landmark features.
    Returns a chord name string, or None if confidence is below threshold.
    """
    from collect_data import normalise_landmarks   # reuse the same normalisation
    features = normalise_landmarks(hand_data.landmarks_norm)
    if features is None:
        return None

    proba   = _ml_model.predict_proba([features])[0]
    best_idx = int(np.argmax(proba))
    confidence = proba[best_idx]

    if confidence < CONFIDENCE_THRESHOLD:
        return None
    return _ml_classes[best_idx]


class ChordMapper:
    """
    Converts a HandData object into a stable chord name string.
    Uses the trained ML model when chord_model.pkl exists, otherwise
    falls back to the rule-based pattern + spatial scorer.

    Usage:
        mapper = ChordMapper()
        chord = mapper.map(hand_data)   # returns e.g. "Am" or None
    """

    def __init__(self):
        self._buffer  = StabilityBuffer()
        self._use_ml  = (_ml_model is not None)

    def map(self, hand_data: Optional[HandData]) -> Optional[str]:
        """
        Main entry point.  Returns a stable chord name or None.
        """
        if hand_data is None:
            self._buffer.update(None)
            return None

        # ── Motion gate (applies to both ML and rule-based paths) ─────────────
        if hand_data.velocity > MOTION_THRESHOLD:
            self._buffer.update(None)
            return None

        # ── Classification ─────────────────────────────────────────────────────
        if self._use_ml:
            raw_chord = _ml_predict(hand_data)
        else:
            # Rule-based fallback
            candidates = _pattern_candidates(hand_data.finger_states)
            if not candidates:
                raw_chord = None
            elif len(candidates) == 1:
                raw_chord = candidates[0]
            else:
                scores    = {c: _score_candidate(hand_data, c) for c in candidates}
                raw_chord = max(scores, key=scores.__getitem__)
                if scores[raw_chord] < CONFIDENCE_THRESHOLD:
                    raw_chord = None

        # ── Stability buffer ───────────────────────────────────────────────────
        return self._buffer.update(raw_chord)

    def reset(self):
        """Clear the stability buffer (call between songs / video segments)."""
        self._buffer = StabilityBuffer()


# ── Standalone test ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    Print chord database summary so you can inspect what patterns are loaded.
    """
    print("\nChord Database\n" + "─" * 50)
    for name, tmpl in CHORD_DATABASE.items():
        pressed = " + ".join(tmpl["pressed"])
        raised  = " + ".join(tmpl["raised"])
        spread  = tmpl["y_spread"]
        print(f"  {name:4}  pressed=[{pressed}]  raised=[{raised}]  spread={spread}")
    print()
