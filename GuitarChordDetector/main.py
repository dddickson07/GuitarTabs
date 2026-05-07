# main.py
# ============================================================================
# Entry point for the Guitar Chord Detector (audio-driven).
#
# Pipeline (delegated to pipeline.render_video):
#   1. Resolve input (local file or YouTube URL).
#   2. Run the AudioChordDetector ONCE on the full audio track.
#   3. Walk the video frame-by-frame, overlaying the chord diagram for
#      whichever chord is active at that frame's timestamp.  The hand
#      skeleton from MediaPipe is drawn as a learning aid.
#   4. Emit a .txt tab file from the segment timeline.
# ============================================================================

import argparse
import sys

from config       import (
    DEFAULT_INPUT_PATH, DEFAULT_OUTPUT_PATH, DEFAULT_TAB_PATH,
)
from pipeline     import render_video
from video_io     import get_video_info
from video_source import resolve_input


# ── Pretty-printers ─────────────────────────────────────────────────────────

def _print_segments(segments) -> None:
    real = [s for s in segments if s.chord != "N"]
    print(f"\nDetected {len(real)} chord segments:")
    for s in real:
        print(f"  {s.start:6.2f}s → {s.end:6.2f}s  ({s.duration():4.1f}s)  {s.chord}")
    print()


def _print_info(info: dict) -> None:
    print("\n── Video info ───────────────────────────────")
    for k, v in info.items():
        print(f"  {k:10}: {v}")
    print("─────────────────────────────────────────────")


# ── Core pipeline ───────────────────────────────────────────────────────────

def run_pipeline(
    input_arg:    str,
    output_path:  str,
    tab_path:     str,
    skip_video:   bool = False,
    show_hands:   bool = True,
):
    print(f"Resolving input: {input_arg}")
    input_path = resolve_input(input_arg)
    print(f"  Working from: {input_path}")

    _print_info(get_video_info(input_path))

    # Lightweight CLI progress: print every 5%
    last_pct = [-1]
    def _progress(frac: float, desc: str) -> None:
        pct = int(frac * 100)
        if pct // 5 != last_pct[0] // 5:
            last_pct[0] = pct
            print(f"  {desc}  ({pct}%)")

    result = render_video(
        input_path   = input_path,
        output_path  = None if skip_video else output_path,
        tab_path     = tab_path,
        skip_video   = skip_video,
        show_hands   = show_hands,
        progress     = _progress,
        log          = print,
    )

    _print_segments(result.segments)
    if skip_video:
        print(f"✓ Tab file → {tab_path}  ({result.n_tab_segments} segments)\n")


# ── CLI ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Guitar Chord Detector — audio-based chord recognition with video overlay."
    )
    p.add_argument("-i", "--input", default=DEFAULT_INPUT_PATH,
                   help="Local video/audio path or YouTube URL.")
    p.add_argument("-o", "--output", default=DEFAULT_OUTPUT_PATH,
                   help="Annotated output video path.")
    p.add_argument("-t", "--tabs", default=DEFAULT_TAB_PATH,
                   help="Output tab file path.")
    p.add_argument("--skip-video", action="store_true",
                   help="Skip video rendering; only emit the tab file.")
    p.add_argument("--no-hands", action="store_true",
                   help="Skip MediaPipe hand-skeleton overlay (much faster).")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        args.input, args.output, args.tabs,
        skip_video=args.skip_video,
        show_hands=not args.no_hands,
    )
