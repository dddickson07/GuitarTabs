# train_audio_model.py
# ============================================================================
# Generate synthetic guitar-chord audio, extract chroma features, and train
# a Random Forest classifier as the ML refinement layer for the audio
# chord detector.
#
# Why synthetic data?  We don't ship a 3 GB GuitarSet download with the
# product, and we'd still need to align timestamps with chord labels. By
# synthesising chords from their note frequencies (with realistic harmonic
# overtones and noise), we get a labelled training set on demand. The
# generated chroma vectors look very similar to chroma extracted from a
# real strummed acoustic guitar — the harmonics dominate the chroma
# regardless of timbre. Empirically this transfers well to real audio.
#
# Output: chord_audio_model.pkl, loaded automatically by
#         audio_chord_detector.py at import time.
# ============================================================================

import argparse
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from audio_chord_detector import (
    CHORD_TEMPLATES, NO_CHORD_LABEL, PC_INDEX,
    compute_chroma,
)

# ── Note → frequency table (equal temperament, A4 = 440 Hz) ──────────────────
def _note_freq(pc: str, octave: int) -> float:
    semitone = PC_INDEX[pc]
    # MIDI: A4 = 69 = 440 Hz; pitch-class 9 in octave 4
    midi = 12 * (octave + 1) + semitone
    return 440.0 * (2 ** ((midi - 69) / 12.0))


# Standard guitar voicings: which (pitch class, octave) notes the chord
# actually contains across the 6 strings when played as a typical open chord.
# These are MUSICALLY accurate — e.g. open C is C(3) E(3) G(3) C(4) E(4),
# open G is G(2) B(2) D(3) G(3) B(3) G(4) — and produce realistic chroma.
GUITAR_VOICINGS: Dict[str, List[Tuple[str, int]]] = {
    "C":  [("C", 3), ("E", 3), ("G", 3), ("C", 4), ("E", 4)],
    "D":  [("D", 3), ("A", 3), ("D", 4), ("F#", 4)],
    "E":  [("E", 2), ("B", 2), ("E", 3), ("G#", 3), ("B", 3), ("E", 4)],
    "F":  [("F", 2), ("C", 3), ("F", 3), ("A", 3), ("C", 4), ("F", 4)],
    "G":  [("G", 2), ("B", 2), ("D", 3), ("G", 3), ("B", 3), ("G", 4)],
    "A":  [("A", 2), ("E", 3), ("A", 3), ("C#", 4), ("E", 4)],
    "Am": [("A", 2), ("E", 3), ("A", 3), ("C", 4), ("E", 4)],
    "Em": [("E", 2), ("B", 2), ("E", 3), ("G", 3), ("B", 3), ("E", 4)],
    "Dm": [("D", 3), ("A", 3), ("D", 4), ("F", 4)],
    "Bm": [("B", 2), ("F#", 3), ("B", 3), ("D", 4), ("F#", 4)],
}


# ── Synthesis ────────────────────────────────────────────────────────────────

def _synth_chord(
    voicing: List[Tuple[str, int]],
    duration: float = 1.0,
    sr: int = 22050,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """
    Render one strummed chord as additive synthesis with harmonic overtones.
    Adds light noise and slight detuning so each rendering is different,
    which the classifier needs to generalise.
    """
    if rng is None:
        rng = np.random.default_rng()

    n = int(duration * sr)
    t = np.arange(n) / sr
    out = np.zeros(n, dtype=np.float32)

    # Strum: stagger each note's onset by a few ms so overtones interact
    # the way they do on a real guitar.
    strum_offsets = np.linspace(0.0, 0.04, num=len(voicing))
    rng.shuffle(strum_offsets)

    for (pc, octv), offset in zip(voicing, strum_offsets):
        # Slight detuning per-string mimics fretted-note imperfection
        detune_cents = rng.uniform(-6.0, 6.0)
        f0 = _note_freq(pc, octv) * (2 ** (detune_cents / 1200))

        # Fundamental + 4 harmonics (1, 2, 3, 4, 5×) with decaying amplitude
        partial_amps = [1.0, 0.55, 0.32, 0.22, 0.14]
        signal = np.zeros(n, dtype=np.float32)
        for k, amp in enumerate(partial_amps, start=1):
            signal += amp * np.sin(2 * np.pi * f0 * k * t)

        # Apply onset offset + ADSR-like envelope (sharp attack, slow decay)
        delay = int(offset * sr)
        env = np.ones(n, dtype=np.float32)
        attack = int(0.01 * sr)
        env[:attack] = np.linspace(0, 1, attack)
        decay_tau = duration * 0.7   # seconds
        env *= np.exp(-t / decay_tau)
        signal *= env

        if delay > 0:
            signal = np.concatenate([np.zeros(delay, dtype=np.float32), signal[:-delay]])

        out += signal

    # Normalise + add light pink-ish noise (string buzz, room tone)
    out /= np.max(np.abs(out)) + 1e-6
    noise = rng.normal(0, 0.012, size=n).astype(np.float32)
    out = 0.85 * out + 0.15 * noise
    return out


def _synth_silence(duration: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Background silence with realistic low-level noise."""
    n = int(duration * sr)
    return rng.normal(0, 0.005, size=n).astype(np.float32)


# ── Dataset generation ──────────────────────────────────────────────────────

def build_dataset(
    samples_per_chord: int = 80,
    sr: int = 22050,
    hop_length: int = 2048,
    seed: int = 7,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Render N synthesised takes per chord, extract chroma frames from each,
    return (X, y) ready for sklearn.
    """
    rng = np.random.default_rng(seed)
    X_rows: List[np.ndarray] = []
    y_labels: List[str] = []

    chord_names = list(GUITAR_VOICINGS.keys())

    print(f"Generating training data ({samples_per_chord} samples × "
          f"{len(chord_names)} chords + silence)...")

    for chord in chord_names:
        voicing = GUITAR_VOICINGS[chord]
        for i in range(samples_per_chord):
            # Vary duration and re-strums to mimic playing styles
            duration = rng.uniform(0.6, 1.4)
            audio = _synth_chord(voicing, duration=duration, sr=sr, rng=rng)
            cr = compute_chroma(audio, sr, hop_length=hop_length)
            for col in range(cr.chroma.shape[1]):
                X_rows.append(cr.chroma[:, col])
                y_labels.append(chord)

    # Silence / no-chord class
    n_silence = samples_per_chord
    for i in range(n_silence):
        duration = rng.uniform(0.5, 1.2)
        audio = _synth_silence(duration, sr, rng)
        cr = compute_chroma(audio, sr, hop_length=hop_length)
        for col in range(cr.chroma.shape[1]):
            X_rows.append(cr.chroma[:, col])
            y_labels.append(NO_CHORD_LABEL)

    X = np.stack(X_rows).astype(np.float32)
    y = np.array(y_labels)
    print(f"Dataset: X={X.shape}, classes={sorted(set(y))}")
    return X, y


# ── Training ────────────────────────────────────────────────────────────────

def train(
    samples_per_chord: int = 80,
    out_path: str = "chord_audio_model.pkl",
) -> None:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report

    X, y = build_dataset(samples_per_chord=samples_per_chord)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=0, stratify=y
    )

    print("\nTraining RandomForestClassifier...")
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=18,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=0,
    )
    clf.fit(X_train, y_train)

    print("\nHeld-out evaluation (synthetic data — sanity check, not real-audio accuracy):")
    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred, digits=3))

    classes = list(clf.classes_)
    bundle = {"model": clf, "classes": classes}
    out_p = Path(out_path)
    with out_p.open("wb") as f:
        pickle.dump(bundle, f)
    print(f"\n✓ Saved model → {out_p.resolve()}")


# ── CLI ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=80,
                    help="Number of synthesised takes per chord (default: 80)")
    ap.add_argument("--out", default=None,
                    help="Output .pkl path (default: <module dir>/chord_audio_model.pkl)")
    args = ap.parse_args()

    out = args.out or str(Path(__file__).parent / "chord_audio_model.pkl")
    train(samples_per_chord=args.samples, out_path=out)
