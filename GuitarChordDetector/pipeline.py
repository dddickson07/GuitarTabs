# pipeline.py
# ============================================================================
# Shared render pipeline used by both the CLI (main.py) and the Gradio UI
# (app.py).  Centralising it here means optimisations apply once everywhere.
#
# Hot-path notes:
#   • The frame returned by VideoReader is mutated IN PLACE.  No frame.copy()
#     in the inner loop — the chord overlay is composited via a precomputed
#     alpha mask, the hand skeleton is drawn directly onto the frame.
#   • The chord-name banner text size is cached per chord (it doesn't change
#     while the chord doesn't change).
#   • Optional output downscaling reduces encoder work proportionally on big
#     input.
# ============================================================================

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import cv2

from audio_chord_detector import AudioChordDetector, ChordSegment
from chord_renderer  import ChordRenderer
from hand_detector   import HandDetector
from tab_generator   import write_tab_file
from video_io        import (
    VideoReader, VideoWriter, get_video_info, output_dimensions,
)


# ── Result ──────────────────────────────────────────────────────────────────

@dataclass
class PipelineResult:
    segments:        List[ChordSegment]
    output_video:    Optional[str]
    tab_path:        Optional[str]
    n_tab_segments:  int
    info:            dict


# ── Helpers ─────────────────────────────────────────────────────────────────

def segments_to_per_frame_timeline(
    segments: List[ChordSegment],
    fps: float,
    frame_count: int,
) -> List[Tuple[int, str]]:
    """Convert (start, end, chord) segments into [(frame_idx, chord), …]."""
    if frame_count <= 0:
        return []
    timeline: List[Tuple[int, str]] = []
    seg_idx = 0
    n_segs = len(segments)
    inv_fps = 1.0 / fps if fps > 0 else 0.0
    for f in range(frame_count):
        t = f * inv_fps
        while seg_idx < n_segs and segments[seg_idx].end <= t:
            seg_idx += 1
        if seg_idx >= n_segs:
            break
        seg = segments[seg_idx]
        if seg.start <= t < seg.end and seg.chord != "N":
            timeline.append((f, seg.chord))
    return timeline


# ── Banner renderer (chord name, top-centre) ────────────────────────────────

class _BannerCache:
    """
    Drawing the chord-name banner used to call cv2.getTextSize and rebuild
    the rectangle dimensions every single frame.  Since the banner only
    changes when the chord changes, we cache the geometry per chord.
    """
    _FONT  = cv2.FONT_HERSHEY_SIMPLEX
    _SCALE = 1.2
    _THICK = 3

    def __init__(self):
        self._cache: dict = {}

    def _measure(self, text: str):
        cached = self._cache.get(text)
        if cached is None:
            (tw, th), _ = cv2.getTextSize(text, self._FONT, self._SCALE, self._THICK)
            cached = (tw, th)
            self._cache[text] = cached
        return cached

    def draw(self, frame, chord_name: Optional[str]) -> None:
        text   = chord_name if chord_name else "—"
        tw, th = self._measure(text)
        cx = (frame.shape[1] - tw) // 2
        cv2.rectangle(frame, (cx - 14, 12), (cx + tw + 14, 12 + th + 16),
                      (0, 0, 0), -1)
        colour = (50, 220, 50) if chord_name else (160, 160, 160)
        cv2.putText(frame, text, (cx, 12 + th + 6),
                    self._FONT, self._SCALE, colour, self._THICK, cv2.LINE_AA)


# ── Main render pipeline ────────────────────────────────────────────────────

ProgressCb = Callable[[float, str], None]


def _noop_progress(_frac: float, _desc: str) -> None:
    return


def render_video(
    input_path:   str,
    output_path:  Optional[str],
    tab_path:     Optional[str],
    *,
    skip_video:   bool = False,
    show_hands:   bool = True,
    progress:     ProgressCb = _noop_progress,
    log:          Callable[[str], None] = print,
) -> PipelineResult:
    """
    Run the full pipeline.

    Args:
        input_path:  local file path (already resolved — no URL handling here).
        output_path: where to write the annotated mp4 (skipped if skip_video).
        tab_path:    where to write the .txt tab file (skipped if None).
        skip_video:  emit only the tab file (much faster, no encode).
        show_hands:  draw the MediaPipe hand skeleton overlay.
        progress:    callback(frac in [0,1], desc) for UI progress bars.
        log:         line logger (defaults to `print`).
    """
    info = get_video_info(input_path)

    progress(0.02, "Detecting chords from audio…")
    log("Running audio chord detection...")
    det = AudioChordDetector()
    segments = det.detect_from_video(input_path)

    n_real = sum(1 for s in segments if s.chord != "N")
    log(f"  {n_real} chord segments found.")

    if skip_video:
        progress(0.9, "Writing tab file…")
        timeline = segments_to_per_frame_timeline(
            segments, info["fps"], info.get("frames", 0))
        n = 0
        if tab_path:
            n = write_tab_file(timeline, fps=info["fps"],
                               output_path=tab_path, video_path=input_path)
        progress(1.0, "Done")
        return PipelineResult(
            segments=segments, output_video=None, tab_path=tab_path,
            n_tab_segments=n, info=info,
        )

    if output_path is None:
        raise ValueError("output_path is required unless skip_video=True")

    progress(0.05, "Opening video…")
    timeline: List[Tuple[int, str]] = []
    banner   = _BannerCache()
    renderer = ChordRenderer()

    detector_cm = HandDetector() if show_hands else _NullDetector()

    with detector_cm as detector, \
         VideoReader(input_path) as reader:

        out_w, out_h, scale = output_dimensions(reader.width, reader.height)
        with VideoWriter(output_path, fps=reader.fps,
                         width=out_w, height=out_h) as writer:

            total = reader.frame_count or 0
            seg_iter = iter(segments)
            cur_seg  = next(seg_iter, None)

            inv_fps  = 1.0 / reader.fps if reader.fps > 0 else 0.0
            need_resize = scale != 1.0
            target_size = (out_w, out_h)
            progress_every = max(1, total // 50) if total else 50

            for frame_idx, frame in enumerate(reader):
                t = frame_idx * inv_fps

                while cur_seg is not None and cur_seg.end <= t:
                    cur_seg = next(seg_iter, None)

                chord_name = None
                if cur_seg is not None and cur_seg.start <= t < cur_seg.end:
                    if cur_seg.chord != "N":
                        chord_name = cur_seg.chord

                if chord_name:
                    timeline.append((frame_idx, chord_name))

                # Resize first so all subsequent draws are on the smaller buffer.
                if need_resize:
                    frame = cv2.resize(frame, target_size,
                                       interpolation=cv2.INTER_AREA)

                if show_hands:
                    hand_data = detector.detect(frame, frame_idx, reader.fps)
                    detector.draw_inplace(frame, hand_data)

                renderer.render(frame, chord_name)
                banner.draw(frame, chord_name)
                writer.write(frame)

                if total and frame_idx % progress_every == 0:
                    frac = 0.05 + 0.9 * (frame_idx / total)
                    progress(frac, f"Rendering frame {frame_idx}/{total}")

    log(f"✓ Annotated video → {output_path}")

    progress(0.97, "Writing tab file…")
    n = 0
    if tab_path:
        n = write_tab_file(timeline, fps=info["fps"],
                           output_path=tab_path, video_path=input_path)
        if n:
            log(f"✓ Guitar tab     → {tab_path}  ({n} segments)")
        else:
            log("⚠  No chords detected — tab file not written.")

    progress(1.0, "Done")
    return PipelineResult(
        segments=segments, output_video=output_path, tab_path=tab_path,
        n_tab_segments=n, info=info,
    )


# ── No-op detector for the show_hands=False path ────────────────────────────

class _NullDetector:
    """Drop-in stand-in for HandDetector when --no-hands is set."""
    def __enter__(self):
        return self
    def __exit__(self, *_):
        return False
    def detect(self, *_a, **_kw):
        return None
    def draw_inplace(self, frame, _data):
        return frame
