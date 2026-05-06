# tab_generator.py
# Phase 5: Converts a chord timeline into a human-readable guitar tab file.
#
# Output file contains three sections:
#
#   1. CHORD PROGRESSION — timestamped list of every chord change, e.g.:
#        [0:00]  G
#        [0:04]  C
#        [0:08]  Am
#
#   2. ASCII TAB — traditional 6-string tab grid with chord names below,
#      one column per detected chord (akin to Ultimate Guitar chord tabs):
#        e |--3---0---0---0---2--|
#        B |--0---1---1---1---3--|
#        G |--0---0---2---2---2--|
#        D |--0---2---2---2---0--|
#        A |--2---3---0---0---2--|
#        E |--3---x---x---0---x--|
#             G   C   Am  Em  D
#
#   3. CHORD GLOSSARY — diagram-style fret map for every chord used.

from pathlib import Path
from typing  import Optional

from config          import MIN_CHORD_DURATION, DEFAULT_TAB_PATH
from chord_renderer  import CHORD_SHAPES   # reuse the shape data from Phase 4


# ── String labels (low E → high e) ────────────────────────────────────────────
STRING_NAMES = ["E", "A", "D", "G", "B", "e"]

# Column width (characters) per chord in the ASCII tab grid
TAB_COL_W = 4


# ── Timeline processing ────────────────────────────────────────────────────────

def compress_timeline(
    chord_timeline: list,
    fps: float,
    min_duration: float = MIN_CHORD_DURATION,
) -> list:
    """
    Collapse a raw per-frame chord list into a list of chord *segments*.

    Each segment is a dict:
        { "chord": str, "start_sec": float, "end_sec": float, "duration": float }

    Consecutive frames with the same chord are merged into one segment.
    Segments shorter than `min_duration` seconds are dropped to remove flicker.

    chord_timeline : list of (frame_idx, chord_name) tuples
    fps            : frames per second of the source video
    """
    if not chord_timeline or fps <= 0:
        return []

    segments = []
    prev_chord  = chord_timeline[0][1]
    start_frame = chord_timeline[0][0]

    for frame_idx, chord in chord_timeline[1:]:
        if chord != prev_chord:
            # Flush the current segment
            end_frame = frame_idx - 1
            start_sec = start_frame / fps
            end_sec   = end_frame   / fps
            duration  = end_sec - start_sec

            if duration >= min_duration:
                segments.append({
                    "chord":      prev_chord,
                    "start_sec":  start_sec,
                    "end_sec":    end_sec,
                    "duration":   duration,
                })

            prev_chord  = chord
            start_frame = frame_idx

    # Flush the final segment
    if chord_timeline:
        last_frame = chord_timeline[-1][0]
        start_sec  = start_frame / fps
        end_sec    = last_frame  / fps
        duration   = end_sec - start_sec
        if duration >= min_duration:
            segments.append({
                "chord":     prev_chord,
                "start_sec": start_sec,
                "end_sec":   end_sec,
                "duration":  duration,
            })

    return segments


def _fmt_time(seconds: float) -> str:
    """Format seconds as M:SS (e.g. 73.4 → '1:13')."""
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m}:{s:02d}"


# ── Section 1: Chord progression chart ────────────────────────────────────────

def format_chord_progression(segments: list) -> str:
    """
    Return a timestamped, human-readable chord progression string.

    Example output:
        [0:00]  G        (4.2s)
        [0:04]  C        (4.0s)
        [0:08]  Am       (8.1s)
    """
    if not segments:
        return "  (no chords detected)\n"

    lines = []
    for seg in segments:
        ts       = _fmt_time(seg["start_sec"])
        chord    = seg["chord"]
        dur      = seg["duration"]
        lines.append(f"  [{ts:>4}]  {chord:<6}  ({dur:.1f}s)")

    return "\n".join(lines)


# ── Section 2: ASCII tab grid ──────────────────────────────────────────────────

def _fret_symbol(fret_val: int) -> str:
    """Convert a numeric fret value to its tab character representation."""
    if fret_val == -1:
        return "x"        # muted
    if fret_val == 0:
        return "0"        # open
    return str(fret_val)  # fret number


def format_ascii_tab(segments: list) -> str:
    """
    Build a 6-line ASCII tab grid with chord names underneath.

    Each chord in `segments` becomes one column. Repeating the same
    chord consecutively is collapsed to one column to save space.
    """
    if not segments:
        return "  (no chords detected)\n"

    # Deduplicate consecutive identical chords for display compactness
    display_chords = []
    for seg in segments:
        if not display_chords or seg["chord"] != display_chords[-1]:
            display_chords.append(seg["chord"])

    # Build one row per string (index 0 = low E, index 5 = high e)
    rows = [[] for _ in range(6)]
    for chord_name in display_chords:
        shape = CHORD_SHAPES.get(chord_name, [0, 0, 0, 0, 0, 0])
        for string_idx in range(6):
            sym = _fret_symbol(shape[string_idx])
            # Pad to column width with dashes
            cell = ("-" + sym).ljust(TAB_COL_W, "-")
            rows[string_idx].append(cell)

    # Format label row (chord names under the columns)
    label_row = []
    for chord_name in display_chords:
        label_row.append(chord_name.ljust(TAB_COL_W))

    # Render: high e first (reversed), then label row below
    lines = []
    for string_idx in reversed(range(6)):
        string_label = STRING_NAMES[string_idx]
        line = f"  {string_label} |" + "".join(rows[string_idx]) + "-|"
        lines.append(line)

    # Chord name labels under the tab
    label_prefix = "    " + " " * 1   # align with tab content
    lines.append(label_prefix + "".join(label_row))

    return "\n".join(lines)


# ── Section 3: Chord glossary ──────────────────────────────────────────────────

def format_chord_glossary(segments: list) -> str:
    """
    Render a compact text fret-map for every unique chord used in the video.

    Example for Am:
        Am  →  x 0 2 2 1 0
                E A D G B e
    """
    if not segments:
        return "  (no chords detected)\n"

    used_chords = sorted({seg["chord"] for seg in segments})
    lines = []

    for chord_name in used_chords:
        shape = CHORD_SHAPES.get(chord_name, [0, 0, 0, 0, 0, 0])
        fret_str  = " ".join(_fret_symbol(f).rjust(2) for f in shape)
        lines.append(f"  {chord_name:<5}  {fret_str}")

    # Column headers
    header = "         " + "  ".join(s.rjust(2) for s in STRING_NAMES)
    lines.insert(0, header)
    return "\n".join(lines)


# ── Writer ─────────────────────────────────────────────────────────────────────

def write_tab_file(
    chord_timeline: list,
    fps:            float,
    output_path:    str = DEFAULT_TAB_PATH,
    video_path:     Optional[str] = None,
) -> int:
    """
    Process the raw chord_timeline and write the full tab file.

    Returns the number of chord segments written (0 = nothing detected).
    """
    segments = compress_timeline(chord_timeline, fps)
    out_path = Path(output_path)

    # Unique chords for the summary line
    unique = sorted({s["chord"] for s in segments})
    progression_str = " - ".join(s["chord"] for s in segments) if segments else "(none)"

    with out_path.open("w", encoding="utf-8") as f:

        # ── Header ────────────────────────────────────────────────────────────
        f.write("=" * 60 + "\n")
        f.write("  GUITAR CHORD TAB — Generated by Guitar Chord Detector\n")
        f.write("=" * 60 + "\n")
        if video_path:
            f.write(f"  Source  : {video_path}\n")
        total_dur = segments[-1]["end_sec"] if segments else 0
        f.write(f"  Duration: {_fmt_time(total_dur)}\n")
        f.write(f"  Chords  : {', '.join(unique) if unique else 'none detected'}\n")
        f.write("\n")

        # ── Chord progression ──────────────────────────────────────────────────
        f.write("── CHORD PROGRESSION ──────────────────────────────────\n\n")
        f.write(format_chord_progression(segments))
        f.write("\n\n")

        # ── ASCII tab ──────────────────────────────────────────────────────────
        f.write("── GUITAR TAB ──────────────────────────────────────────\n\n")
        f.write(format_ascii_tab(segments))
        f.write("\n\n")

        # ── Chord glossary ─────────────────────────────────────────────────────
        f.write("── CHORD GLOSSARY ──────────────────────────────────────\n\n")
        f.write("  (strings: low-E  A  D  G  B  high-e  |  x=mute  0=open)\n\n")
        f.write(format_chord_glossary(segments))
        f.write("\n\n")

        # ── Full progression summary ───────────────────────────────────────────
        f.write("── FULL PROGRESSION ────────────────────────────────────\n\n")
        f.write(f"  {progression_str}\n\n")
        f.write("=" * 60 + "\n")

    return len(segments)
