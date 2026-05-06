# main.py
# ============================================================================
# Entry point for the Guitar Chord Detector (audio-driven).
#
# Pipeline:
#   1. Resolve input (local file or YouTube URL).
#   2. Run the AudioChordDetector ONCE on the full audio track. This
#      produces a list of (start_sec, end_sec, chord) segments.
#   3. Walk the video frame-by-frame and overlay the chord diagram for
#      whichever chord is active at that frame's timestamp. (Hand skeleton
#      from MediaPipe is still drawn as a learning aid, but is no longer
#      used to decide the chord — that was the unreliable part.)
#   4. Generate the .txt tab file from the segment timeline.
# ============================================================================

import argparse
import sys
from pathlib import Path

import cv2

from config import (
    DEFAULT_INPUT_PATH, DEFAULT_OUTPUT_PATH, DEFAULT_TAB_PATH,
)
from video_io        import VideoReader, VideoWriter, get_video_info
from hand_detector   import HandDetector
from chord_renderer  import ChordRenderer
from tab_generator   import write_tab_file
from video_source    import resolve_input
from audio_chord_detector import AudioChordDetector


# ── Helpers ──────────────────────────────────────────────────────────────────

def _segments_to_per_frame_timeline(segments, fps: float, frame_count: int):
    """
    Convert audio-detected (start, end, chord) segments into a
    list of (frame_idx, chord_name) tuples — one entry per frame —
    matching the format tab_generator.write_tab_file already expects.
    """
    if frame_count <= 0:
        return []

    timeline = []
    seg_idx  = 0
    for f in range(frame_count):
        t = f / fps if fps > 0 else 0.0
        while seg_idx < len(segments) and segments[seg_idx].end <= t:
            seg_idx += 1
        if seg_idx >= len(segments):
            break
        seg = segments[seg_idx]
        if seg.start <= t < seg.end and seg.chord != "N":
            timeline.append((f, seg.chord))
    return timeline


def _print_segments(segments):
    print(f"\nDetected {len(segments)} chord segments:")
    for s in segments:
        if s.chord == "N":
            continue
        print(f"  {s.start:6.2f}s → {s.end:6.2f}s  ({s.duration():4.1f}s)  {s.chord}")
    print()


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

    info = get_video_info(input_path)
    print("\n── Video info ───────────────────────────────")
    for k, v in info.items():
        print(f"  {k:10}: {v}")
    print("─────────────────────────────────────────────")

    print("\nRunning audio chord detection...")
    det = AudioChordDetector()
    segments = det.detect_from_video(input_path)
    _print_segments(segments)

    if skip_video:
        frame_count = info.get("frame_count", info.get("frames", 0))
        timeline = _segments_to_per_frame_timeline(
            segments, info["fps"], frame_count)
        n = write_tab_file(timeline, fps=info["fps"],
                           output_path=tab_path, video_path=input_path)
        print(f"✓ Tab file → {tab_path}  ({n} segments)\n")
        return

    renderer = ChordRenderer()
    timeline = []

    with HandDetector() as detector, \
         VideoReader(input_path) as reader, \
         VideoWriter(output_path, fps=reader.fps,
                     width=reader.width, height=reader.height) as writer:

        total = reader.frame_count
        seg_iter = iter(segments)
        cur_seg  = next(seg_iter, None)

        for frame_idx, frame in enumerate(reader):
            t = frame_idx / reader.fps if reader.fps > 0 else 0.0

            while cur_seg is not None and cur_seg.end <= t:
                cur_seg = next(seg_iter, None)

            chord_name = None
            if cur_seg is not None and cur_seg.start <= t < cur_seg.end:
                if cur_seg.chord != "N":
                    chord_name = cur_seg.chord

            if chord_name:
                timeline.append((frame_idx, chord_name))

            if show_hands:
                hand_data = detector.detect(frame, frame_idx, reader.fps)
                annotated = detector.draw(frame, hand_data)
            else:
                annotated = frame

            if chord_name:
                annotated = renderer.render(annotated, chord_name)
            else:
                annotated = renderer.render_no_detection(annotated)

            # Big chord-name banner at top-centre
            banner = chord_name if chord_name else "—"
            (tw, th), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
            cx = (annotated.shape[1] - tw) // 2
            cv2.rectangle(annotated, (cx - 14, 12),
                          (cx + tw + 14, 12 + th + 16),
                          (0, 0, 0), -1)
            cv2.putText(annotated, banner, (cx, 12 + th + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (50, 220, 50) if chord_name else (160, 160, 160),
                        3, cv2.LINE_AA)

            writer.write(annotated)

            if total > 0 and frame_idx % max(1, total // 20) == 0:
                pct = (frame_idx / total) * 100
                print(f"  Encoding... {pct:5.1f}%  (frame {frame_idx}/{total})")

    print(f"\n✓ Annotated video → {output_path}")

    n = write_tab_file(timeline, fps=info["fps"],
                       output_path=tab_path, video_path=input_path)
    if n:
        print(f"✓ Guitar tab     → {tab_path}  ({n} segments)\n")
    else:
        print("⚠  No chords detected — tab file not written.\n")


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
                   help="Skip MediaPipe hand-skeleton overlay.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        args.input, args.output, args.tabs,
        skip_video=args.skip_video,
        show_hands=not args.no_hands,
    )
