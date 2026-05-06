# app.py
# ============================================================================
# Gradio web UI for the Guitar Chord Detector.
#
# Drag-and-drop a video file (or paste a YouTube URL), pick a couple of
# options, and get back:
#   • an annotated video (chord diagram + hand skeleton overlay)
#   • a downloadable .txt tab file
#   • a chord timeline table
#
# Run locally:
#   source venv/bin/activate
#   python app.py
# Then open the printed http://127.0.0.1:7860 URL in your browser.
# ============================================================================

from __future__ import annotations

import os
import shutil
import tempfile
import uuid
import warnings
from pathlib import Path
from typing import Optional, Tuple

import gradio as gr

warnings.filterwarnings("ignore", category=UserWarning)

import cv2

from config            import OVERLAY_X, OVERLAY_Y, OVERLAY_WIDTH, OVERLAY_HEIGHT
from video_io          import VideoReader, VideoWriter, get_video_info
from hand_detector     import HandDetector
from chord_renderer    import ChordRenderer
from tab_generator     import write_tab_file
from video_source      import resolve_input, is_url
from audio_chord_detector import AudioChordDetector


# ── Output workspace ────────────────────────────────────────────────────────

OUT_ROOT = Path(tempfile.gettempdir()) / "guitar_chord_app_outputs"
OUT_ROOT.mkdir(parents=True, exist_ok=True)


def _new_job_dir() -> Path:
    d = OUT_ROOT / uuid.uuid4().hex[:8]
    d.mkdir(parents=True, exist_ok=True)
    return d


# ── Core processing (with Gradio progress) ──────────────────────────────────

def process(
    video_file: Optional[str],
    youtube_url: str,
    skip_video: bool,
    show_hands: bool,
    progress: gr.Progress = gr.Progress(track_tqdm=False),
) -> Tuple[Optional[str], Optional[str], str, str]:
    """
    Returns: (annotated_video_path or None,
              tab_file_path or None,
              chord_timeline_markdown,
              status_text)
    """
    # Resolve input
    src: Optional[str] = None
    if video_file:
        src = video_file
    elif youtube_url and youtube_url.strip():
        src = youtube_url.strip()
    else:
        return None, None, "", "Please upload a video or paste a YouTube URL."

    job_dir = _new_job_dir()
    out_video = str(job_dir / "annotated.mp4")
    out_tabs  = str(job_dir / "tabs.txt")

    try:
        progress(0.02, desc="Resolving input...")
        input_path = resolve_input(src)

        info = get_video_info(input_path)
        fps  = info["fps"]
        total_frames = info.get("frame_count", info.get("frames", 0)) or 0

        progress(0.05, desc="Running audio chord detection...")
        det = AudioChordDetector()
        segments = det.detect_from_video(input_path)

        # Build a markdown timeline early so we can return it even if skip_video
        timeline_md = _segments_to_markdown(segments)

        if skip_video:
            progress(0.9, desc="Writing tab file...")
            timeline = _segments_to_per_frame_timeline(segments, fps, total_frames)
            n = write_tab_file(timeline, fps=fps,
                               output_path=out_tabs, video_path=input_path)
            progress(1.0, desc="Done")
            status = (
                f"Detected {sum(1 for s in segments if s.chord != 'N')} chord segments. "
                f"Wrote {n} tab segment(s). (Video rendering skipped.)"
            )
            return None, out_tabs, timeline_md, status

        # Full video render
        renderer = ChordRenderer()
        timeline = []

        with HandDetector() as detector, \
             VideoReader(input_path) as reader, \
             VideoWriter(out_video, fps=reader.fps,
                         width=reader.width, height=reader.height) as writer:

            total = reader.frame_count or total_frames or 1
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

                # Progress bar: reserve 0.05–0.95 for the encode loop
                if total > 0 and frame_idx % max(1, total // 50) == 0:
                    frac = 0.05 + 0.9 * (frame_idx / total)
                    progress(frac, desc=f"Rendering frame {frame_idx}/{total}")

        progress(0.97, desc="Writing tab file...")
        n = write_tab_file(timeline, fps=fps,
                           output_path=out_tabs, video_path=input_path)

        progress(1.0, desc="Done")
        status = (
            f"Detected {sum(1 for s in segments if s.chord != 'N')} chord segments. "
            f"Wrote {n} tab segment(s) and annotated video."
        )
        return out_video, out_tabs, timeline_md, status

    except Exception as e:
        return None, None, "", f"Error: {type(e).__name__}: {e}"


# ── Helpers ─────────────────────────────────────────────────────────────────

def _segments_to_per_frame_timeline(segments, fps: float, frame_count: int):
    if frame_count <= 0:
        return []
    timeline = []
    seg_idx = 0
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


def _segments_to_markdown(segments) -> str:
    rows = [s for s in segments if s.chord != "N"]
    if not rows:
        return "_No chords detected._"
    lines = [
        "| # | Start | End | Duration | Chord |",
        "|---|-------|-----|----------|-------|",
    ]
    for i, s in enumerate(rows, 1):
        lines.append(
            f"| {i} | {s.start:6.2f}s | {s.end:6.2f}s | {s.duration():4.1f}s | **{s.chord}** |"
        )
    return "\n".join(lines)


# ── Gradio UI ───────────────────────────────────────────────────────────────

def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Guitar Chord Detector", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # Guitar Chord Detector
            Drop in a video of someone playing guitar — get back the same video
            annotated with chord diagrams, plus a `.txt` tab file.

            **Vocabulary:** G, C, D, Am, Em, E, A, Dm, F, Bm
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                video_in = gr.Video(label="Upload a video", sources=["upload"])
                yt_url   = gr.Textbox(
                    label="…or paste a YouTube URL",
                    placeholder="https://youtu.be/...",
                )
                with gr.Row():
                    skip_video = gr.Checkbox(label="Skip video render (tabs only — much faster)", value=False)
                    show_hands = gr.Checkbox(label="Show hand skeleton overlay", value=True)
                run_btn = gr.Button("Detect chords", variant="primary")
                status   = gr.Textbox(label="Status", interactive=False)

            with gr.Column(scale=1):
                video_out = gr.Video(label="Annotated video", interactive=False)
                tabs_out  = gr.File(label="Tab file (.txt)", interactive=False)
                timeline_out = gr.Markdown(label="Chord timeline")

        run_btn.click(
            process,
            inputs=[video_in, yt_url, skip_video, show_hands],
            outputs=[video_out, tabs_out, timeline_out, status],
        )

        gr.Markdown(
            """
            ---
            **Tips:**
            - First run on a clip downloads MediaPipe assets and warms caches; later runs are faster.
            - Audio quality matters more than video quality — chord detection is audio-driven.
            - Use **Skip video render** for a quick chords-only pass on long clips.
            """
        )

    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.queue(max_size=4).launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True,
        inbrowser=True,
    )
