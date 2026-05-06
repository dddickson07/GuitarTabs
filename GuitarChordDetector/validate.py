# validate.py
# ============================================================================
# Quantitative validation of the audio chord detector.
#
# Methodology:
#   1. Take a set of REAL-SONG chord progressions whose chord sequences are
#      well-known and uncontroversial (e.g. Wonderwall intro, Let It Be).
#   2. Synthesise each progression as a continuous chord-per-bar audio
#      track using a DIFFERENT synthesis pipeline than the training script
#      uses (different harmonic profile, different envelope, different
#      noise). This decouples the test set from the training set so the
#      metrics aren't an overfitting artifact.
#   3. Run the full AudioChordDetector on each rendered track.
#   4. Compute:
#        - Frame-level accuracy: fraction of chroma frames whose detected
#          chord matches the ground-truth chord at that timestamp.
#        - Sequence-level accuracy: Levenshtein edit distance between
#          the detected and reference unique-chord sequences.
#        - Transition timing error: median |t_detected - t_truth|.
#   5. Print a summary report and return an aggregate score.
#
# Reference: this is a standard evaluation method used in the chord
# recognition literature (MIREX Audio Chord Estimation task).
# ============================================================================

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from audio_chord_detector import (
    AudioChordDetector, NO_CHORD_LABEL, PC_INDEX,
)
from train_audio_model import GUITAR_VOICINGS, _note_freq


# ── Test progressions (real songs, well-known chord charts) ──────────────────
@dataclass
class Progression:
    name: str
    chords: List[str]          # sequence; each plays for `seconds_per_chord`
    seconds_per_chord: float = 2.0


# These chord sequences are widely published and uncontroversial.
TEST_PROGRESSIONS: List[Progression] = [
    Progression("Wonderwall (intro, simplified)",
                ["Em", "G", "D", "A"], 2.0),
    Progression("Knockin' on Heaven's Door (verse)",
                ["G", "D", "Am", "G", "D", "C"], 2.0),
    Progression("Let It Be (verse)",
                ["C", "G", "Am", "F"], 2.0),
    Progression("Three Little Birds (verse)",
                ["A", "D", "A", "E"], 2.0),
    Progression("With or Without You (verse)",
                ["D", "A", "Bm", "G"], 2.0),
    Progression("Country Roads (chorus, simplified)",
                ["G", "D", "Em", "C", "G", "D", "C", "G"], 2.0),
    Progression("Free Fallin' (verse, simplified)",
                ["D", "G", "D", "A"], 2.5),
    Progression("Boulevard of Broken Dreams (intro)",
                ["Am", "F", "C", "G"], 2.0),
]


# ── Decoupled test synthesizer ───────────────────────────────────────────────
# Intentionally different from train_audio_model._synth_chord:
#   • Sawtooth-ish partial mix instead of pure-sine harmonics
#   • Different ADSR shape
#   • Different noise floor
# This keeps the validation set out-of-distribution from training.

def _synth_chord_test(
    voicing: List[Tuple[str, int]],
    duration: float,
    sr: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n = int(duration * sr)
    t = np.arange(n) / sr
    out = np.zeros(n, dtype=np.float32)

    # Strum stagger — slightly more spread than training
    strum_offsets = np.linspace(0.0, 0.06, num=len(voicing))
    rng.shuffle(strum_offsets)

    for (pc, octv), offset in zip(voicing, strum_offsets):
        detune_cents = rng.uniform(-8.0, 8.0)
        f0 = _note_freq(pc, octv) * (2 ** (detune_cents / 1200))

        # Sawtooth-like decreasing 1/k harmonic series (vs training's bespoke)
        signal = np.zeros(n, dtype=np.float32)
        for k in range(1, 9):
            signal += (1.0 / k) * np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 0.4))

        # Different envelope: short attack then plateau then exp decay
        attack = int(0.005 * sr)
        sustain_end = int(min(duration, 0.3) * sr)
        env = np.ones(n, dtype=np.float32)
        if attack > 0:
            env[:attack] = np.linspace(0, 1, attack)
        if sustain_end < n:
            decay = np.exp(-(t[sustain_end:] - t[sustain_end]) / (duration * 0.5))
            env[sustain_end:] = decay

        delay = int(offset * sr)
        signal *= env
        if delay > 0:
            signal = np.concatenate([np.zeros(delay, dtype=np.float32), signal[:-delay]])

        out += signal

    out /= np.max(np.abs(out)) + 1e-6
    # Bandpass-ish noise: lowpass random walk to mimic room ambience
    raw_noise = rng.normal(0, 1.0, size=n)
    smooth = np.convolve(raw_noise, np.ones(80) / 80, mode="same").astype(np.float32)
    smooth /= np.max(np.abs(smooth)) + 1e-6
    out = 0.82 * out + 0.18 * 0.04 * smooth
    return out


def synth_progression(
    prog: Progression,
    sr: int = 22050,
    rng: np.random.Generator = None,
) -> Tuple[np.ndarray, List[Tuple[float, float, str]]]:
    """
    Render the full progression as an audio array, plus a ground-truth
    list of (start_sec, end_sec, chord_name) segments.
    """
    if rng is None:
        rng = np.random.default_rng()

    audio_chunks: List[np.ndarray] = []
    truth: List[Tuple[float, float, str]] = []
    cursor = 0.0

    for chord in prog.chords:
        voicing = GUITAR_VOICINGS[chord]
        chunk = _synth_chord_test(
            voicing, duration=prog.seconds_per_chord, sr=sr, rng=rng,
        )
        audio_chunks.append(chunk)
        truth.append((cursor, cursor + prog.seconds_per_chord, chord))
        cursor += prog.seconds_per_chord

    audio = np.concatenate(audio_chunks).astype(np.float32)
    return audio, truth


# ── Metric computation ──────────────────────────────────────────────────────

def frame_level_accuracy(
    detected: List,
    truth: List[Tuple[float, float, str]],
    duration_sec: float,
    fps: float = 10.0,
) -> float:
    """Sample at fps Hz, compute per-sample agreement with ground truth."""
    correct = 0
    total   = 0
    for t in np.arange(0, duration_sec, 1.0 / fps):
        truth_chord = next(
            (c for (s, e, c) in truth if s <= t < e), None
        )
        det_chord = next(
            (s.chord for s in detected if s.start <= t < s.end), None
        )
        if truth_chord is None:
            continue
        # Treat detector's "N" (no-chord) as wrong here
        det_chord = None if det_chord in (None, NO_CHORD_LABEL) else det_chord
        total += 1
        if det_chord == truth_chord:
            correct += 1
    return correct / max(total, 1)


def levenshtein(a: List[str], b: List[str]) -> int:
    """Standard edit distance between two lists of strings."""
    n, m = len(a), len(b)
    if n == 0: return m
    if m == 0: return n
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i, j] = min(
                dp[i - 1, j] + 1,
                dp[i, j - 1] + 1,
                dp[i - 1, j - 1] + cost,
            )
    return int(dp[n, m])


def unique_chord_sequence(detected) -> List[str]:
    """
    Drop "N" segments and consecutive duplicates → return the chord story.
    """
    seq: List[str] = []
    for seg in detected:
        if seg.chord == NO_CHORD_LABEL:
            continue
        if not seq or seq[-1] != seg.chord:
            seq.append(seg.chord)
    return seq


def transition_time_error(
    detected,
    truth: List[Tuple[float, float, str]],
) -> float:
    """
    Median absolute time error between detected chord-change boundaries and
    the nearest ground-truth chord-change boundary.
    """
    truth_changes = [s for (s, _, _) in truth][1:]   # skip the very first
    det_changes   = [seg.start for seg in detected
                     if seg.chord != NO_CHORD_LABEL][1:]
    if not truth_changes or not det_changes:
        return float("nan")
    errs = []
    for tc in truth_changes:
        nearest = min(det_changes, key=lambda d: abs(d - tc))
        errs.append(abs(nearest - tc))
    return float(np.median(errs))


# ── Driver ──────────────────────────────────────────────────────────────────

def run_validation(seed: int = 0):
    rng = np.random.default_rng(seed)
    det = AudioChordDetector()
    print(f"\nML refinement layer: {'enabled' if det.use_ml else 'disabled'}\n")
    print(f"{'Progression':<48}{'frame-acc':>11}{'edit-dist':>11}{'time-err':>11}")
    print("─" * 81)

    frame_accs: List[float] = []
    edit_dists: List[int] = []
    time_errs: List[float] = []

    for prog in TEST_PROGRESSIONS:
        audio, truth = synth_progression(prog, rng=rng)
        duration = sum(e - s for (s, e, _) in truth)

        detected = det.detect_from_audio(audio, sr=22050)

        frame_acc = frame_level_accuracy(detected, truth, duration)
        edit_d    = levenshtein(unique_chord_sequence(detected), prog.chords)
        time_err  = transition_time_error(detected, truth)

        frame_accs.append(frame_acc)
        edit_dists.append(edit_d)
        if not np.isnan(time_err):
            time_errs.append(time_err)

        print(f"{prog.name:<48}{frame_acc * 100:>9.1f}%  "
              f"{edit_d:>9}  "
              f"{time_err:>9.2f}s" if not np.isnan(time_err)
              else f"{prog.name:<48}{frame_acc * 100:>9.1f}%  "
                   f"{edit_d:>9}  {'  n/a':>11}")

    print("─" * 81)
    mean_acc  = float(np.mean(frame_accs)) * 100
    mean_dist = float(np.mean(edit_dists))
    mean_terr = float(np.mean(time_errs)) if time_errs else float("nan")
    print(f"{'AGGREGATE':<48}{mean_acc:>9.1f}%  "
          f"{mean_dist:>9.2f}  "
          f"{mean_terr:>9.2f}s")
    print()

    print("Interpretation:")
    print("  frame-acc : per-100ms agreement with ground truth (target ≥ 80%)")
    print("  edit-dist : symbol-level errors in the unique chord sequence (target ≤ 1)")
    print("  time-err  : median chord-change timing error (target ≤ 0.4 s)")
    print()
    return {
        "mean_frame_accuracy":   mean_acc,
        "mean_edit_distance":    mean_dist,
        "mean_time_error_sec":   mean_terr,
    }


if __name__ == "__main__":
    run_validation()
